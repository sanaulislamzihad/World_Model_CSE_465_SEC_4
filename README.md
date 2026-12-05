# World Models on CarRacing — CSE465 (Section 4)

A course project for **CSE465: Pattern Recognition and Neural Networks** that re-implements the core idea of
[*World Models*](https://arxiv.org/abs/1803.10122) (Ha & Schmidhuber, 2018) on the Gymnasium `CarRacing-v3`
environment.

The agent learns a compact model of its world from raw pixels:

- **V (Vision)** — a convolutional VAE that compresses each 64×64 frame into a 32-dimensional latent vector `z`.
- **M (Memory)** — an MDN-RNN (LSTM + mixture density head) that predicts the next latent state from `z` and the action.
- **C (Controller)** — a tiny linear policy trained with CMA-ES that drives the car using `z` (and the RNN hidden state `h`).

> Work in progress — code, results and figures are added in the following commits.
