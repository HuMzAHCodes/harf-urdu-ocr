# Phase 2 log — Residual CNN and recurrent head (CRNN)

Companion log for `notebooks/p02_runner.ipynb`. Tracks what was built in Phase 2, Colab checks and runs, problems hit and fixed, and phase-close metrics.

---

## Goal

Build a stronger printed Urdu OCR model (`Residual CNN + BiLSTM + CTC`) backed by gradient evidence (`TC-18`, `TC-20`) and data augmentation (`TC-19`), beating Phase 1's `CNN+CTC` baseline (`UPTI` `2.30%` CER, `UTRSet-Real` `17.94%` CER).

## Status

In progress (Concept 10 built; Concepts 11 to 13 next).

---

## 1. Environment & checks

- **Colab commit (`P2-autopsy-01`):** `c3a6eb4`
- **Colab test suite:** **`110 passed in 25.25s`** (all CI + `raqm` + Concept 10 gradient-logging/residual tests passing)
- **Local SSD staging:** `/content/raw_local` (`UPTI.zip`, `UTRSet-Real.zip`)

---

## 2. Concepts built

### Concept 10: `residual-connections` (`FR-10`, `TC-18`, `TC-20`)

- **Files:**
  - `src/harf/training/gradient_logging.py` (`compute_layer_gradient_norms`, `find_non_finite_gradients`, `summarize_gradient_flow`, `compare_autopsy_ratios`).
  - `src/harf/models/residual_blocks.py` (`ResidualBlock`, `ResidualCnnLineEncoder(use_residual=True/False)`).
  - `tests/test_gradient_logging.py` (`7` tests covering `(B, 256, 4, W//4)` drop-in shape, stage norm extraction, NaN detection, and 24-layer plain-vs-residual gradient balance).
- **Decisions (`D-71` to `D-73`):** 4 stages × 2 two-conv residual blocks (`32 -> 64 -> 128 -> 256`, `16` conv layers) preserving height `4` and `4x` downsample; `1x1 Conv2d + BatchNorm2d` projection shortcut on channel changes; post-activation block with `use_residual` toggle for `TC-20`.
- **Colab `TC-20` Gradient Autopsy (`P2-autopsy-01`, `16` `UPTI` lines, `25` Adam steps, `lr=1e-3`, CPU runtime):**

| Variant | Parameters | Step 0 loss | Step 24 loss | Step 0 `stages.0` / `stages.3` norm | Step 24 `stages.0` / `stages.3` norm |
| --- | --- | --- | --- | --- | --- |
| Plain (`use_residual=False`) | `2,768,265` | `11.8443` | `1.5451` | `9.5622` / `20.5058` (`0.4663`) | `2.8658` / `1.6050` |
| Residual (`use_residual=True`) | `2,812,265` | `10.2685` | **`0.5265`** | `5.5001` / `23.0642` (`0.2385`) | `2.1021` / `1.3626` |

- **Observation:** Skip connections achieved **`2.93x` lower CTC loss (`0.5265` vs `1.5451`)** in 25 steps at virtually identical parameter count (`2.81M` vs `2.77M`). With `BatchNorm2d` active, step-0 early-stage gradient norms remain non-zero even in plain stacks, while residual shortcuts smooth optimisation markedly.

```python
# How to reproduce Concept 10 check:
# !pytest /content/harf-urdu-ocr/tests/test_gradient_logging.py -v
import torch
from harf.models.residual_blocks import ResidualCnnLineEncoder
from harf.training.gradient_logging import summarize_gradient_flow

encoder = ResidualCnnLineEncoder(use_residual=True)
encoder(torch.randn(2, 1, 64, 256)).pow(2).mean().backward()
summary = summarize_gradient_flow(encoder, group_prefix_depth=2, weight_only=True)
print({key: round(val, 4) for key, val in summary.group_norms.items()})
```

---

## 3. Next in Phase 2

- Concept 11: `recurrent-sequence-head` (`FR-08`, `FR-10`, `TC-20`, `TC-21`)
- Concept 12: `optimisers-and-learning-rate` (`FR-09`)
- Concept 13: `data-augmentation` (`FR-07`, `TC-19`)
