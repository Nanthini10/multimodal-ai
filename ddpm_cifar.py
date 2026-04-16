"""
DDPM on CIFAR-10
Experiment 1: U-Net + linear schedule  (baseline)
Experiment 2: U-Net + cosine schedule  (swap scheduler)
Experiment 3: DiT   + cosine schedule  (swap architecture)

Run:
  pip install torch torchvision einops
  python ddpm_cifar.py --arch unet --schedule linear   # exp 1
  python ddpm_cifar.py --arch unet --schedule cosine   # exp 2
  python ddpm_cifar.py --arch dit  --schedule cosine   # exp 3
  python ddpm_cifar.py --arch unet --schedule cosine --cfg   # classifier-free guidance (saves grids per w)
"""

import argparse, math, os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils

from ddpm_diffusion import DiffusionSchedule, cosine_schedule, linear_schedule

# ───────────────────────────────────────────────
# 0. Config
# ───────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arch",     default="unet",   choices=["unet","dit"])
    p.add_argument("--schedule", default="linear", choices=["linear","cosine"])
    p.add_argument("--T",        type=int,   default=1000)
    p.add_argument("--epochs",   type=int,   default=100)
    p.add_argument("--batch",    type=int,   default=128)
    p.add_argument("--lr",       type=float, default=2e-4)
    p.add_argument("--device",   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--sample_every", type=int, default=10)  # epochs
    # Classifier-free guidance: train with random label dropout; sample with ε_u + w(ε_c - ε_u)
    p.add_argument("--cfg", action="store_true", help="class-conditional + CFG training/sampling")
    p.add_argument("--p_uncond", type=float, default=0.1, help="prob. of dropping to null class during training")
    p.add_argument("--sample_class", type=int, default=0, help="CIFAR class id 0..9 for conditional samples")
    p.add_argument("--cfg_w", type=float, nargs="+", default=None,
                   help="guidance weights to log each sample_every (default: 0 1 2 5 if --cfg)")
    return p.parse_args()

# ───────────────────────────────────────────────
# 1. U-Net
# ───────────────────────────────────────────────
class SinusoidalEmbedding(nn.Module):
    """
    Encode scalar timestep t into a vector.
    Uses sin/cos at different frequencies — same as transformer
    positional encodings but for a single integer.
    This lets one network handle all T noise levels.
    """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device) / (half - 1)
        )
        args = t[:, None].float() * freqs[None]  # (B, half)
        return torch.cat([args.sin(), args.cos()], dim=-1)  # (B, dim)


class ResBlock(nn.Module):
    """
    Basic ResNet block with:
      - two conv layers with GroupNorm + SiLU
      - time embedding injected between them (scale+shift via adaGN)
      - residual connection (1x1 conv if channel dim changes)
    """
    def __init__(self, in_ch, out_ch, t_dim, groups=8):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.act   = nn.SiLU()
        # projects time embedding to scale+shift for adaGN
        self.t_proj = nn.Sequential(nn.SiLU(), nn.Linear(t_dim, out_ch * 2))
        self.skip   = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.act(self.norm1(x))
        h = self.conv1(h)
        # inject time: split into scale (gamma) and shift (beta)
        t = self.t_proj(t_emb)[:, :, None, None]   # (B, 2*out_ch, 1, 1)
        gamma, beta = t.chunk(2, dim=1)
        h = self.norm2(h) * (1 + gamma) + beta      # adaptive group norm
        h = self.act(h)
        h = self.conv2(h)
        return h + self.skip(x)                      # residual add


class Attention(nn.Module):
    """Self-attention over spatial positions at a given resolution."""
    def __init__(self, ch, heads=4):
        super().__init__()
        self.heads = heads
        self.norm  = nn.GroupNorm(1, ch)
        self.qkv   = nn.Conv2d(ch, ch * 3, 1)
        self.proj  = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).reshape(B, 3, self.heads, C // self.heads, H * W)
        q, k, v = qkv.unbind(1)                      # each (B, heads, d, HW)
        # scaled dot-product attention
        scale = (C // self.heads) ** -0.5
        attn = torch.einsum("bhdi,bhdj->bhij", q, k) * scale
        attn = attn.softmax(dim=-1)
        out  = torch.einsum("bhij,bhdj->bhdi", attn, v)
        out  = out.reshape(B, C, H, W)
        return x + self.proj(out)                     # residual


class UNet(nn.Module):
    """
    Time-conditioned U-Net for CIFAR-10 (32x32 images).

    Architecture:
      Input (3, 32, 32)
        ↓ conv stem
      [64, 32x32]  ← encoder stage 1 (ResBlock x2)
        ↓ downsample
      [128, 16x16] ← encoder stage 2 (ResBlock x2)
        ↓ downsample
      [256, 8x8]   ← encoder stage 3 (ResBlock x2 + Attention)
        ↓ downsample
      [256, 4x4]   ← bottleneck (ResBlock + Attention + ResBlock)
        ↑ upsample
      [256, 8x8]   ← decoder stage 3 (skip from enc3, ResBlock x2 + Attention)
        ↑ upsample
      [128, 16x16] ← decoder stage 2 (skip from enc2, ResBlock x2)
        ↑ upsample
      [64, 32x32]  ← decoder stage 1 (skip from enc1, ResBlock x2)
        ↓ conv head
      Output (3, 32, 32)  ← predicted noise ε̂
    """
    def __init__(self, img_ch=3, base_ch=64, t_dim=256, num_classes=None):
        super().__init__()
        ch = base_ch
        self.t_dim = t_dim
        # num_classes=10 → embed 0..9 + one null index for CFG dropout / uncond branch
        self.num_classes = num_classes
        if num_classes is not None:
            self.null_class = num_classes
            self.class_emb = nn.Embedding(num_classes + 1, t_dim)
        else:
            self.class_emb = None
        # time embedding: sinusoidal -> two linear layers
        self.t_emb = nn.Sequential(
            SinusoidalEmbedding(ch),
            nn.Linear(ch, t_dim), nn.SiLU(),
            nn.Linear(t_dim, t_dim)
        )
        self.stem = nn.Conv2d(img_ch, ch, 3, padding=1)

        # encoder
        self.enc1 = nn.ModuleList([ResBlock(ch,   ch,   t_dim),
                                   ResBlock(ch,   ch,   t_dim)])
        self.down1 = nn.Conv2d(ch, ch, 4, 2, 1)          # 32->16

        self.enc2 = nn.ModuleList([ResBlock(ch,   ch*2, t_dim),
                                   ResBlock(ch*2, ch*2, t_dim)])
        self.down2 = nn.Conv2d(ch*2, ch*2, 4, 2, 1)      # 16->8

        self.enc3 = nn.ModuleList([ResBlock(ch*2, ch*4, t_dim),
                                   ResBlock(ch*4, ch*4, t_dim)])
        self.attn3 = Attention(ch*4)
        self.down3 = nn.Conv2d(ch*4, ch*4, 4, 2, 1)      # 8->4

        # bottleneck
        self.mid1  = ResBlock(ch*4, ch*4, t_dim)
        self.mid_a = Attention(ch*4)
        self.mid2  = ResBlock(ch*4, ch*4, t_dim)

        # decoder — concat skips doubles input channels
        self.up3   = nn.ConvTranspose2d(ch*4, ch*4, 4, 2, 1)  # 4->8
        self.dec3  = nn.ModuleList([ResBlock(ch*8, ch*4, t_dim),
                                    ResBlock(ch*4, ch*4, t_dim)])
        self.dattn3 = Attention(ch*4)

        self.up2   = nn.ConvTranspose2d(ch*4, ch*2, 4, 2, 1)  # 8->16
        self.dec2  = nn.ModuleList([ResBlock(ch*4, ch*2, t_dim),
                                    ResBlock(ch*2, ch*2, t_dim)])

        self.up1   = nn.ConvTranspose2d(ch*2, ch,   4, 2, 1)  # 16->32
        self.dec1  = nn.ModuleList([ResBlock(ch*2, ch, t_dim),
                                    ResBlock(ch,   ch, t_dim)])

        self.head  = nn.Sequential(
            nn.GroupNorm(8, ch), nn.SiLU(),
            nn.Conv2d(ch, img_ch, 1)               # output = predicted noise
        )

    def forward(self, x, t, y=None):
        t_emb = self.t_emb(t)
        if self.class_emb is not None:
            if y is None:
                y = torch.full((x.shape[0],), self.null_class, device=x.device, dtype=torch.long)
            t_emb = t_emb + self.class_emb(y)

        # encoder
        h = self.stem(x)
        h = s1 = self._run_blocks(self.enc1, h, t_emb)
        h = self.down1(h)
        h = s2 = self._run_blocks(self.enc2, h, t_emb)
        h = self.down2(h)
        h = self._run_blocks(self.enc3, h, t_emb)
        h = s3 = self.attn3(h)
        h = self.down3(h)

        # bottleneck
        h = self.mid1(h, t_emb)
        h = self.mid_a(h)
        h = self.mid2(h, t_emb)

        # decoder — concatenate skip connections along channel dim
        h = self.up3(h)
        h = torch.cat([h, s3], dim=1)             # skip 3
        h = self._run_blocks(self.dec3, h, t_emb)
        h = self.dattn3(h)

        h = self.up2(h)
        h = torch.cat([h, s2], dim=1)             # skip 2
        h = self._run_blocks(self.dec2, h, t_emb)

        h = self.up1(h)
        h = torch.cat([h, s1], dim=1)             # skip 1
        h = self._run_blocks(self.dec1, h, t_emb)

        return self.head(h)

    def _run_blocks(self, blocks, h, t_emb):
        for blk in blocks:
            h = blk(h, t_emb)
        return h


# ───────────────────────────────────────────────
# 3. DiT (Diffusion Transformer)
# ───────────────────────────────────────────────
class DiTBlock(nn.Module):
    """
    Single DiT block.
    Replaces U-Net ResBlock + Attention with a pure transformer block.
    Time (and optionally class) conditioning via adaLN-Zero:
      - predict 6 vectors from t_emb: alpha1, beta1, gamma1, alpha2, beta2, gamma2
      - modulate before attention and before FFN
      - initialise to zero so at the start the block is an identity
    """
    def __init__(self, dim, heads=4, mlp_ratio=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn  = nn.MultiheadAttention(dim, heads, batch_first=True)
        mlp_dim    = int(dim * mlp_ratio)
        self.ffn   = nn.Sequential(
            nn.Linear(dim, mlp_dim), nn.GELU(),
            nn.Linear(mlp_dim, dim)
        )
        # adaLN-Zero: 6 modulation params from t embedding
        # init to zero so initial output = identity (stable training start)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x, t_emb):
        # 6 modulation params: shift+scale for attn, shift+scale for ffn,
        # plus two gate scalars
        mods = self.adaLN(t_emb).chunk(6, dim=-1)
        s1, b1, g1, s2, b2, g2 = [m.unsqueeze(1) for m in mods]

        # attention sublayer with adaLN modulation
        h = self.norm1(x) * (1 + s1) + b1
        attn_out, _ = self.attn(h, h, h)
        x = x + g1 * attn_out

        # FFN sublayer with adaLN modulation
        h = self.norm2(x) * (1 + s2) + b2
        x = x + g2 * self.ffn(h)
        return x


class DiT(nn.Module):
    """
    Diffusion Transformer for CIFAR-10 (32x32).

    Architecture:
      1. Patchify: (3, 32, 32) -> (64, 192) tokens  [patch_size=4, 4x4x3=48 -> proj to dim=192]
      2. Add learnable positional embeddings
      3. Time embedding: sinusoidal -> MLP -> (B, dim)
      4. N DiT blocks (each: self-attention + FFN + adaLN conditioning)
      5. Final adaLN + linear head -> unpatchify -> (3, 32, 32) noise prediction

    Key difference from U-Net:
      - No spatial hierarchy (no encoder/decoder/skips)
      - All patches interact at every layer via full self-attention
      - Scales better: just add more blocks or increase dim
      - Loses the inductive spatial bias that U-Net gets from convolutions
    """
    def __init__(self, img_size=32, patch_size=4, in_ch=3,
                 dim=192, depth=12, heads=3, num_classes=None):
        super().__init__()
        assert img_size % patch_size == 0
        self.patch_size = patch_size
        self.n_patches  = (img_size // patch_size) ** 2
        patch_dim       = in_ch * patch_size * patch_size  # 3*4*4 = 48
        self.num_classes = num_classes
        if num_classes is not None:
            self.null_class = num_classes
            self.class_emb = nn.Embedding(num_classes + 1, dim)
        else:
            self.class_emb = None

        # patchify + linear projection
        self.patch_emb = nn.Linear(patch_dim, dim)
        self.pos_emb   = nn.Parameter(torch.randn(1, self.n_patches, dim) * 0.02)

        # time embedding
        self.t_emb = nn.Sequential(
            SinusoidalEmbedding(dim),
            nn.Linear(dim, dim * 4), nn.SiLU(),
            nn.Linear(dim * 4, dim)
        )

        self.blocks  = nn.ModuleList([DiTBlock(dim, heads) for _ in range(depth)])
        self.norm    = nn.LayerNorm(dim, elementwise_affine=False)

        # final adaLN conditioning before unpatchify
        self.adaLN_final = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        nn.init.zeros_(self.adaLN_final[-1].weight)
        nn.init.zeros_(self.adaLN_final[-1].bias)

        # project back to patch pixels
        self.head = nn.Linear(dim, patch_dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        self.img_size = img_size
        self.in_ch    = in_ch

    def patchify(self, x):
        """(B, C, H, W) -> (B, N, patch_dim)"""
        B, C, H, W = x.shape
        p = self.patch_size
        x = x.reshape(B, C, H//p, p, W//p, p)
        x = x.permute(0, 2, 4, 1, 3, 5)           # (B, H/p, W/p, C, p, p)
        return x.flatten(1, 2).flatten(2)           # (B, N, C*p*p)

    def unpatchify(self, x):
        """(B, N, patch_dim) -> (B, C, H, W)"""
        B, N, _ = x.shape
        p  = self.patch_size
        hw = int(N ** 0.5)
        x  = x.reshape(B, hw, hw, self.in_ch, p, p)
        x  = x.permute(0, 3, 1, 4, 2, 5)           # (B, C, hw, p, hw, p)
        return x.flatten(4, 5).flatten(2, 3)        # (B, C, H, W)

    def forward(self, x, t, y=None):
        t_emb = self.t_emb(t)
        if self.class_emb is not None:
            if y is None:
                y = torch.full((x.shape[0],), self.null_class, device=x.device, dtype=torch.long)
            t_emb = t_emb + self.class_emb(y)

        # patchify and embed
        tokens = self.patch_emb(self.patchify(x)) + self.pos_emb

        # transformer blocks
        for blk in self.blocks:
            tokens = blk(tokens, t_emb)

        # final norm with adaLN
        mods  = self.adaLN_final(t_emb).chunk(2, dim=-1)
        scale, shift = [m.unsqueeze(1) for m in mods]
        tokens = self.norm(tokens) * (1 + scale) + shift

        # project to pixel space and unpatchify
        tokens = self.head(tokens)
        return self.unpatchify(tokens)


# ───────────────────────────────────────────────
# 4. Training
# ───────────────────────────────────────────────
def get_data(batch_size):
    tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3),   # scale to [-1, 1]
    ])
    ds = datasets.CIFAR10("data", train=True, download=True, transform=tf)
    return DataLoader(ds, batch_size=batch_size, shuffle=True,
                      num_workers=4, pin_memory=True, drop_last=True)

def train(args):
    device = torch.device(args.device)

    # 1. noise schedule
    betas = (linear_schedule if args.schedule == "linear" else cosine_schedule)(args.T)
    sched = DiffusionSchedule(betas, device)

    # 2. model (10 CIFAR classes + null embedding when --cfg)
    num_classes = 10 if args.cfg else None
    if args.arch == "unet":
        model = UNet(num_classes=num_classes).to(device)
    else:
        model = DiT(num_classes=num_classes).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    tag = f"{args.arch} + {args.schedule}" + (" + CFG" if args.cfg else "")
    print(f"[{tag}]  params: {n_params:.1f}M")

    opt   = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched_lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    loader = get_data(args.batch)

    out_dir = Path(f"samples_{args.arch}_{args.schedule}" + ("_cfg" if args.cfg else ""))
    out_dir.mkdir(exist_ok=True)
    cfg_ws = args.cfg_w if args.cfg_w is not None else ([0.0, 1.0, 2.0, 5.0] if args.cfg else [1.0])

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0
        for x0, labels in loader:
            x0 = x0.to(device)                        # (B, 3, 32, 32)  in [-1,1]
            B  = x0.shape[0]

            # sample random timestep uniformly for each image in batch
            t = torch.randint(0, args.T, (B,), device=device)

            # corrupt x0 to x_t and get the true noise
            x_t, noise = sched.q_sample(x0, t)

            if args.cfg:
                y = labels.to(device).clone()
                drop = torch.rand(B, device=device) < args.p_uncond
                y[drop] = model.null_class
                eps_pred = model(x_t, t, y)
            else:
                eps_pred = model(x_t, t)

            # simplified DDPM loss: MSE between true and predicted noise
            loss = F.mse_loss(eps_pred, noise)

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            total_loss += loss.item()

        sched_lr.step()
        avg = total_loss / len(loader)
        print(f"epoch {epoch:4d} | loss {avg:.4f}")

        # generate and save sample grid(s)
        if epoch % args.sample_every == 0:
            model.eval()
            if args.cfg:
                # CFG: ε = ε_u + w (ε_c - ε_u); larger w → sharper / less diverse
                for w in cfg_ws:
                    def eps_fn(x, t_scalar, w=w):
                        tb = torch.full((x.shape[0],), t_scalar, device=x.device, dtype=torch.long)
                        y_u = torch.full((x.shape[0],), model.null_class, device=device, dtype=torch.long)
                        u = model(x, tb, y_u)
                        if w == 0.0:
                            return u
                        y_c = torch.full((x.shape[0],), args.sample_class, device=device, dtype=torch.long)
                        c = model(x, tb, y_c)
                        return u + w * (c - u)

                    samples = sched.sample_with_eps_fn(eps_fn, (16, 3, 32, 32))
                    samples = (samples.clamp(-1, 1) + 1) / 2
                    path = out_dir / f"epoch_{epoch:04d}_w{w:g}.png"
                    utils.save_image(samples, path, nrow=4, padding=2)
                    print(f"  → saved {path}")
            else:
                samples = sched.sample(model, (16, 3, 32, 32))
                samples = (samples.clamp(-1, 1) + 1) / 2
                utils.save_image(samples, out_dir / f"epoch_{epoch:04d}.png",
                                 nrow=4, padding=2)
                print(f"  → saved sample grid to {out_dir}/epoch_{epoch:04d}.png")

        # checkpoint
        if epoch % 20 == 0:
            torch.save(model.state_dict(),
                       out_dir / f"ckpt_epoch{epoch}.pt")

    print("Done.")


if __name__ == "__main__":
    train(get_args())
