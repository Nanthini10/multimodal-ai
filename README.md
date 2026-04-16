# Multimodal AI Experiments

A collection of experiments exploring diffusion models, transformers, and generative architectures for multimodal learning.

## Current Experiments

### DDPM on CIFAR-10 (`ddpm_cifar.py`)

Three progressively improved experiments training a denoising diffusion probabilistic model on CIFAR-10:

| Experiment | Architecture | Schedule | Notes |
|------------|-------------|----------|-------|
| 1 | U-Net | Linear | Ho et al. 2020 baseline |
| 2 | U-Net | Cosine | Nichol & Dhariwal 2021 improved schedule |
| 3 | DiT | Cosine | Transformer-based architecture (Peebles & Xie 2023) |

**Classifier-free guidance (CFG)** is implemented for class-conditional training: models get a null-class embedding; during training, labels are randomly dropped with probability `--p_uncond`; at sampling time, predicted noise is combined as `ε = ε_u + w * (ε_c - ε_u)` for guidance weight `w`. Enable with `--cfg` (works with both U-Net and DiT). Outputs go to `samples_{arch}_{schedule}_cfg/` with one PNG per `--cfg_w` value each `sample_every` epochs.

**Setup**
```bash
pip install torch torchvision einops
```

**Run**
```bash
python ddpm_cifar.py --arch unet --schedule linear   # exp 1
python ddpm_cifar.py --arch unet --schedule cosine   # exp 2
python ddpm_cifar.py --arch dit  --schedule cosine   # exp 3

# Classifier-free guidance (class-conditional + guided sampling)
python ddpm_cifar.py --arch unet --schedule cosine --cfg
python ddpm_cifar.py --arch dit  --schedule cosine --cfg
```

**Notebook (`compare_training_samples.ipynb`)**

Short training runs to compare sample quality over a few epochs without a full 100-epoch job: **U-Net + cosine** (unconditional) vs **DiT + cosine + CFG** (conditional grids for several guidance weights). Grids are written under `notebook_sample_runs/` (gitignored). Run the cells in order; adjust `EPOCHS` and `CFG_W` in the notebook as needed.

**Key flags**

| Flag | Default | Description |
|------|---------|-------------|
| `--arch` | `unet` | `unet` or `dit` |
| `--schedule` | `linear` | `linear` or `cosine` |
| `--T` | `1000` | Diffusion timesteps |
| `--epochs` | `100` | Training epochs |
| `--batch` | `128` | Batch size |
| `--lr` | `2e-4` | Learning rate |
| `--sample_every` | `10` | Save sample grid every N epochs |
| `--cfg` | off | Class-conditional training + classifier-free guidance at sampling |
| `--p_uncond` | `0.1` | Probability of dropping to the null class during training (CFG) |
| `--sample_class` | `0` | CIFAR class id `0..9` for conditional samples when using CFG |
| `--cfg_w` | `0 1 2 5` | Guidance weights `w` to log (space-separated; CFG only) |

Samples are saved to `samples_{arch}_{schedule}/` (or `samples_{arch}_{schedule}_cfg/` with `--cfg`) and checkpoints every 20 epochs.

## Roadmap

- [ ] Latent diffusion (LDM)
- [x] Classifier-free guidance
- [ ] Text-to-image conditioning
- [ ] Multimodal DiT variants
- [ ] Flow matching / rectified flow

## References

- [Ho et al. 2020 — Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- [Nichol & Dhariwal 2021 — Improved DDPM](https://arxiv.org/abs/2102.09672)
- [Peebles & Xie 2023 — Scalable Diffusion Models with Transformers (DiT)](https://arxiv.org/abs/2212.09748)
- [Ho & Salimans 2022 — Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598)
