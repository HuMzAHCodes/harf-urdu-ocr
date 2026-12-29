# harf-urdu-ocr

Urdu Nastaliq OCR trained from scratch in PyTorch.

Harf builds an end-to-end Urdu line recognition pipeline cleanly in phases—covering Unicode canonicalisation, vocabulary construction, HarfBuzz/raqm synthetic line rendering, preprocessing and width bucketing, CTC/sequence/Transformer recognition, calibration, and selective prediction—without relying on pretrained OCR checkpoints.

---

## Results so far (Phase 1 baseline)

Evaluated with canonical Urdu normalisation and micro-averaged CER/WER (`src/harf/evaluation/metrics.py`) on fixed test splits (`UPTI test`: `2,010` lines; `UTRSet-Real test`: `2,096` lines):

| Model | Params | UPTI test CER | UPTI no-aerab CER | UPTI line acc | UTRSet-Real test CER | UTRSet-Real no-aerab CER |
| --- | --- | --- | --- | --- | --- | --- |
| Tesseract `5.3.4` (`urd`, `--psm 7`) | — | 30.33% | 30.26% | 0.00% | 54.75% | 54.59% |
| Phase 1 `CNN + CTC` (`p1_cnn_ctc.yaml`) | ~`0.41M` | **2.30%** | **2.24%** | **46.77%** | **17.94%** | **17.74%** |

---

## Repository structure

- `src/harf/data/`: Urdu text normalisation + `fold_table.json`, character vocabulary, synthetic Nastaliq renderer (`raqm`), preprocessing, JSONL manifests (`UPTI`, `UTRSet-Real`), `.tar` shards, and width bucketing.
- `src/harf/models/`: `CnnLineEncoder`, `CnnCtcModel`, and greedy CTC path decoder.
- `src/harf/training/`: deterministic seeding & RNG snapshots, CTC loss, atomic full-state checkpoints, and mixed-precision training loop.
- `src/harf/evaluation/`: micro-averaged `CER`, `no_aerab_cer`, `WER`, and exact line accuracy.
- `src/harf/tools/`: renderer QA/profiling helpers and Tesseract baseline runner.
- `configs/`: YAML experiment configurations (`configs/p1_cnn_ctc.yaml`).
- `notebooks/`: Colab runner notebook (`p01_runner.ipynb`) and public phase log (`p01_runner.md`).
- `tests/`: unit, contract, and repository hygiene test suite.

---

## Running checks locally

```powershell
uv sync --extra dev
uv run ruff check .
uv run pytest -m "not live"
```

Note: 3 `raqm` pixel-rendering tests in `tests/test_renderer.py` skip automatically on Windows when Pillow lacks `raqm`/HarfBuzz/FriBidi; all 103 tests run and pass on Linux/Colab.

## Training and evaluation entry points

```bash
python -m harf.train --config configs/p1_cnn_ctc.yaml
python -m harf.evaluate --config configs/p1_cnn_ctc.yaml
```
