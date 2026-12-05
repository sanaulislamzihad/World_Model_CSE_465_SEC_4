# World Models on CarRacing — CSE465 (Section 4)

A course project for **CSE465: Pattern Recognition and Neural Networks** that re-implements the core idea of
[*World Models*](https://arxiv.org/abs/1803.10122) (Ha & Schmidhuber, 2018) on the Gymnasium `CarRacing-v3`
environment.

The agent learns a compact model of its world from raw pixels:

- **V (Vision)** — a convolutional VAE that compresses each 64×64 frame into a 32-dimensional latent vector `z`.
- **M (Memory)** — an MDN-RNN (LSTM + mixture density head) that predicts the next latent state from `z` and the action.
- **C (Controller)** — a tiny linear policy trained with CMA-ES that drives the car using `z` (and the RNN hidden state `h`).

<p align="center">
  <img src="images/world_model_demo.gif" alt="Real environment vs VAE reconstruction vs MDN-RNN prediction" width="720">
</p>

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

## Controller training (CMA-ES)

Best training reward per generation. Both controllers are optimized in the real CarRacing environment.

![CMA-ES training](images/cma_es_training.png)

## Results

Evaluation on **30 held-out seeds** (up to 1,000 steps per episode), compared with the numbers reported in the paper:

| Method | Paper (CarRacing-v0) | Ours (CarRacing-v3) |
|---|---|---|
| VAE-only | 632 ± 251 | **450.9 ± 272.1** |
| VAE + hidden layer | 788 ± 141 | not run |
| Full World Model (VAE + MDN-RNN) | 906 ± 21 | **335.4 ± 188.7** |

Best single episodes: **382.0** (recorded GIF run) and **715.2** (500-frame demo video run) with the Full World Model controller.

Our scores are lower than the paper's because of a much smaller compute budget: 1,000 rollouts instead of 10,000,
only 7 / 8 epochs for V / M, and 30 CMA-ES generations with population 12 instead of a population of 64 trained for
hundreds of generations. With this short search, the larger 867-parameter controller has not yet caught up with the
99-parameter VAE-only controller on the held-out seeds.

## Visual demo: real vs reconstructed vs predicted

Each panel shows, side by side, the **real environment frame**, the **VAE reconstruction** of that frame, and the
**MDN-RNN one-step prediction** of the next latent state decoded back to pixels, while the trained Full World Model
controller drives.

![Real vs VAE reconstruction vs MDN-RNN prediction](images/real_vs_recon_vs_prediction.png)

The full 500-frame demo video is in [`videos/world_model_visual_demo_full.mp4`](videos/world_model_visual_demo_full.mp4).

Full World Model controller driving on an unseen track (episode reward 382.0):

<p align="center">
  <img src="images/full_model_gameplay.gif" alt="Full World Model gameplay" width="360">
</p>

## How to run

The notebook is written for **Kaggle** (a GPU is strongly recommended).

1. Upload `cse465-project.ipynb` to Kaggle and choose a **GPU** accelerator.
2. Turn **Internet on** — the first cells install `gymnasium[box2d]==1.3.0`, `cma`, `imageio` and `opencv-python-headless`.
3. Make sure there are several GB of free output storage (the frame memmap alone is about 3.3 GB).
4. Run all cells. Outputs go to `/kaggle/working/worldmodels_carracing_1000ep_v1/`.
5. If the session stops, rerun the notebook with the same output folder — data collection, VAE, MDN-RNN and CMA-ES
   all resume from their saved checkpoints.

The last cell writes a reproducibility manifest and a compact artifact ZIP (checkpoints, histories, plots,
evaluation results).

To run locally instead, use **Python 3.11** (Box2D wheels are not available for every newer Python version) and change
`ROOT` in the setup cell to a local folder:

```bash
pip install "gymnasium[box2d]==1.3.0" "cma>=4,<5" "imageio>=2.34" imageio-ffmpeg opencv-python-headless torch matplotlib pandas tqdm
```

## Repository structure

```
.
├── cse465-project.ipynb   # full pipeline: data collection, VAE, MDN-RNN, CMA-ES, evaluation, demo
├── images/                # figures and GIFs exported from the notebook outputs
└── videos/                # real vs reconstructed vs predicted demo video
```

## Limitations

- The controller is trained in the **real** environment, not inside the learned "dream" — dream training was out of scope.
- The MDN-RNN demo shows a **one-step** latent prediction, not a long multi-step rollout.
- The compute budget is far smaller than in the paper, so the scores are not directly comparable
  (`CarRacing-v3` also differs slightly from the paper's `CarRacing-v0`).

## References

- D. Ha and J. Schmidhuber, "World Models," 2018. [arXiv:1803.10122](https://arxiv.org/abs/1803.10122) · [worldmodels.github.io](https://worldmodels.github.io/)
- N. Hansen, "The CMA Evolution Strategy: A Tutorial," 2016. [arXiv:1604.00772](https://arxiv.org/abs/1604.00772)
- [Gymnasium CarRacing documentation](https://gymnasium.farama.org/environments/box2d/car_racing/)
