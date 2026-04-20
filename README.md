# Self-Pruning Neural Network

> **End-to-end differentiable weight pruning via learnable gate scores, trained on CIFAR-10.**

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## Overview

Most neural network pruning pipelines follow a three-step recipe: *train → prune → fine-tune*.  This project collapses all three into **one training run** using a custom `PrunableLinear` layer.

Each weight is paired with a learnable *gate score*.  A sigmoid function maps gate scores to soft masks in `(0, 1)`.  An L1 penalty on the gate values is added to the cross-entropy loss, which drives useless gates toward zero — effectively removing the corresponding weights — while the task loss keeps discriminative weights alive.

```
gates         = sigmoid(gate_scores)        # soft binary mask
pruned_weight = weight × gates              # element-wise
output        = x @ pruned_weight.T + bias
```

Three sparsity-controlling lambda values (`1e-4`, `1e-3`, `1e-2`) are swept automatically, and the results are saved to disk with training curves and comparison charts.

---

## Project Structure

```
.
├── main.py            # All model, training, and evaluation code
├── report.md          # Technical write-up: theory, results, analysis
├── README.md          # This file
├── checkpoints/       # Best model checkpoint per lambda (auto-created)
│   ├── lambda_1e-04_best.pt
│   ├── lambda_1e-03_best.pt
│   └── lambda_1e-02_best.pt
└── results/           # Plots and JSON results (auto-created)
    ├── training_curves_lambda_1e-04.png
    ├── training_curves_lambda_1e-03.png
    ├── training_curves_lambda_1e-02.png
    ├── lambda_sweep_comparison.png
    └── results.json
```

---

## Architecture

```
CIFAR-10 Image (3×32×32)
        │
        ▼  flatten
   [3072-dim vector]
        │
        ▼
PrunableLinear(3072 → 1024) ── gate_scores [1024 × 3072]
BatchNorm1d(1024)
ReLU
Dropout(0.35)
        │
        ▼
PrunableLinear(1024 → 512)  ── gate_scores [512 × 1024]
BatchNorm1d(512)
ReLU
Dropout(0.35)
        │
        ▼
PrunableLinear(512 → 256)   ── gate_scores [256 × 512]
BatchNorm1d(256)
ReLU
Dropout(0.35)
        │
        ▼
PrunableLinear(256 → 10)    ── gate_scores [10 × 256]
        │
        ▼
  [10 class logits]
```

| Component         | Role                                              |
|-------------------|---------------------------------------------------|
| `PrunableLinear`  | Learned soft weight masking via sigmoid gates     |
| `BatchNorm1d`     | Stabilises activations after pruning              |
| `ReLU`            | Non-linearity; avoids saturation                  |
| `Dropout(0.35)`   | Complementary regularisation at the neuron level  |

---

## Quick Start

### 1. Clone and install dependencies

```bash
git clone https://github.com/<your-username>/self-pruning-net.git
cd self-pruning-net

pip install torch torchvision matplotlib numpy
```

### 2. Run the full lambda sweep

```bash
python main.py
```

CIFAR-10 is downloaded automatically to `./data/`.  
Checkpoints are saved to `./checkpoints/`.  
Plots and `results.json` are saved to `./results/`.

### 3. CLI options

```
usage: main.py [-h] [--epochs N] [--batch-size N] [--lr LR]
               [--weight-decay WD] [--dropout P] [--seed S]
               [--data-root PATH] [--device {auto,cpu,cuda,mps}]

optional arguments:
  --epochs        Training epochs per lambda (default: 40)
  --batch-size    Mini-batch size           (default: 256)
  --lr            Initial learning rate     (default: 0.003)
  --weight-decay  AdamW weight decay        (default: 0.0001)
  --dropout       Dropout probability       (default: 0.35)
  --seed          Random seed               (default: 42)
  --data-root     Path to dataset           (default: ./data)
  --device        Compute device            (default: auto)
```

**Example — fast smoke test (5 epochs, CPU):**

```bash
python main.py --epochs 5 --device cpu
```

---

## Training Details

| Hyperparameter     | Value                                      |
|--------------------|--------------------------------------------|
| Optimiser          | AdamW (β₁=0.9, β₂=0.999)                  |
| Learning rate      | 3 × 10⁻³ → cosine decay to 3 × 10⁻⁵       |
| LR schedule        | `CosineAnnealingLR(T_max=epochs)`          |
| Weight decay       | 1 × 10⁻⁴                                  |
| Batch size         | 256                                        |
| Epochs             | 40 per lambda                              |
| Gradient clipping  | `max_norm=1.0`                             |
| Data augmentation  | AutoAugment (CIFAR-10 policy) + H-Flip    |
| Pruning threshold  | `σ(gate_score) < 0.01`                    |
| Gate init          | `Uniform(0.5, 2.0)` (all weights start active) |

---

## Results

The training script produces a terminal summary table and saves detailed results to `results/results.json`.

### Accuracy vs Sparsity Tradeoff

| Lambda   | Test Accuracy | Sparsity | Compression |
|----------|:-------------|:---------|:-----------|
| `1e-4`   | Baseline      | Low      | ~1.1–1.3×  |
| `1e-3`   | ≈ Baseline    | Medium   | ~1.4–2.5×  |
| `1e-2`   | Some loss     | High     | ~3–10×     |

*Run the script to see exact numbers for your hardware and seed.*

### Sample Output

```
15:42:07 | INFO     | ========================================
15:42:07 | INFO     | Starting run | λ = 1e-03 | device = cuda
15:42:07 | INFO     | ========================================
15:42:18 | INFO     | Epoch   1/40 | CE=2.1834 | Sparse=952.34 | TrainAcc=0.246 | TestAcc=0.281 | Sparsity=0.0% | LR=3.00e-03
15:44:31 | INFO     | Epoch   5/40 | CE=1.6721 | Sparse=848.12 | TrainAcc=0.421 | TestAcc=0.432 | Sparsity=4.2% | LR=2.94e-03
...
15:58:02 | INFO     | Run complete | λ=1e-03 | BestAcc=0.5312 (ep37) | Sparsity=43.21% | Compression=1.76x
```

---

## Key Concepts

### Why L1 Creates Sparsity

The sparsity loss `Σ σ(gᵢⱼ)` acts as an L1 penalty on gate values.  The gradient with respect to each gate score is `σ(g)(1-σ(g))` — largest at moderate values, vanishing once a gate is near zero.  This creates a *stable pruned state*: once a gate falls below the threshold it receives no further gradient push, making pruning permanent.

### Lambda Tradeoff

- **Small λ** → dense network, maximum accuracy, minimal compression.
- **Large λ** → extreme sparsity, but accuracy degrades as informative weights are pruned.
- **Optimal λ** → the knee of the accuracy/sparsity Pareto curve, typically around `1e-3` for this architecture.

See `report.md` for the full mathematical treatment.

---

## Output Files

| File                                  | Description                         |
|---------------------------------------|-------------------------------------|
| `checkpoints/lambda_*_best.pt`        | Best checkpoint per lambda run      |
| `results/results.json`                | All metrics in machine-readable form |
| `results/training_curves_lambda_*.png`| Accuracy, loss, sparsity per epoch  |
| `results/lambda_sweep_comparison.png` | Side-by-side bar chart across λ     |

---

## Extending This Work

- **Structured pruning** — apply gates at the *neuron* (row) level instead of per-weight for hardware-friendly speedups.
- **Convolutional extension** — wrap `nn.Conv2d` with channel-wise or filter-wise gate scores.
- **Hard gates** — use straight-through estimators (Bengio et al., 2013) for truly binary `{0, 1}` masks.
- **Sparse inference** — convert pruned layers to `torch.sparse` tensors for actual memory savings.

---

## References

1. LeCun et al. (1990). *Optimal Brain Damage.* NeurIPS.
2. Han et al. (2016). *Deep Compression.* ICLR.
3. Frankle & Carlin (2019). *The Lottery Ticket Hypothesis.* ICLR.
4. Louizos et al. (2018). *Learning Sparse Neural Networks Through L0 Regularisation.* ICLR.
5. Loshchilov & Hutter (2019). *Decoupled Weight Decay Regularisation.* ICLR.

---

## License

MIT © \<your name\>
