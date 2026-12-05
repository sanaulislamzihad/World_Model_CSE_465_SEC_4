# World Models on CarRacing — CSE465 (Section 4)

A course project for **CSE465: Pattern Recognition and Neural Networks** that re-implements the core idea of
[*World Models*](https://arxiv.org/abs/1803.10122) (Ha & Schmidhuber, 2018) on the Gymnasium `CarRacing-v3`
environment.

The agent learns a compact model of its world from raw pixels:

- **V (Vision)** — a convolutional VAE that compresses each 64×64 frame into a 32-dimensional latent vector `z`.
- **M (Memory)** — an MDN-RNN (LSTM + mixture density head) that predicts the next latent state from `z` and the action.
- **C (Controller)** — a tiny linear policy trained with CMA-ES that drives the car using `z` (and the RNN hidden state `h`).

All code lives in a single Kaggle notebook: [`cse465-project.ipynb`](cse465-project.ipynb).

## Pipeline

```
 1. Collect data      1,000 random-policy episodes × 280 steps  →  281,000 frames (64×64 RGB)
 2. Train V (VAE)     frame → z (32-d)                            7 epochs
 3. Encode dataset    every frame → (μ, log σ²)
 4. Train M (MDN-RNN) (z_t, a_t) → p(z_{t+1})                     8 epochs, sequences of 20
 5. Train C (CMA-ES)  [z] or [z, h] → action                      30 generations × 12 candidates × 3 trials
 6. Evaluate          30 held-out seeds, up to 1,000 steps each
```

## Model details

| Component | Architecture | Parameters |
|---|---|---|
| **VAE** | 4 × Conv2d (32→64→128→256, k=4, s=2) → μ, log σ² (32-d) → 4 × ConvTranspose2d → Sigmoid | 4,348,547 |
| **MDN-RNN** | LSTM (input 32 + 3, hidden 256) → Gaussian mixture head (5 components per latent dim) | 423,392 |
| **Controller (VAE-only)** | `a = tanh(W·z + b)` | 99 |
| **Controller (Full World Model)** | `a = tanh(W·[z, h] + b)` | 867 |

The controller outputs `[steering, gas, brake]`; gas and brake are rescaled from `[-1, 1]` to `[0, 1]`.

## Configuration

| Setting | Value |
|---|---|
| Environment | `CarRacing-v3` (continuous actions) |
| Image size | 64 × 64 × 3 |
| Latent size `z` / RNN hidden `h` | 32 / 256 |
| Mixture components | 5 |
| Batch size | 128 (VAE), 64 (MDN-RNN) |
| Optimizer | Adam (VAE lr 1e-3, MDN-RNN lr 5e-4) |
| CMA-ES | 30 generations, population 12, 3 trials per candidate |
| Seed | 2026 |
| Hardware | Kaggle GPU (CUDA), PyTorch 2.11 |

## Vision model (VAE)

The raw 96×96 CarRacing observation is resized to 64×64 before it is fed to the VAE.

<p align="center">
  <img src="images/carracing_sample_frame.png" alt="Preprocessed CarRacing frame" width="280">
</p>

Top row: real frames. Bottom row: VAE reconstructions from the 32-d latent mean. The VAE keeps the road shape,
car position and dashboard bars, but blurs fine details such as grass tiles and red-white curbs.

![VAE reconstructions](images/vae_reconstructions.png)

## Training curves

| Model | Epoch 1 | Final epoch |
|---|---|---|
| VAE loss (recon + KL) | 52.39 | **29.11** (epoch 7) |
| MDN-RNN NLL | 40.13 | **34.91** (epoch 8) |

![VAE and MDN-RNN learning curves](images/learning_curves.png)
