# Phase 1 log — Thinnest end-to-end recogniser

Companion log for `notebooks/p01_runner.ipynb`. Tracks what was built in Phase 1, what ran on Colab, problems hit and fixed, and phase-close metrics.

---

## Goal

Deliver the thinnest end-to-end printed Urdu OCR pipeline (`synthetic line in -> text out`) with a CER number, unit tests, and CI from day one.

## Status

Complete (Setup and all 9 Phase 1 concepts built, Colab `CNN+CTC` + Tesseract baselines evaluated, Phase 1 closed).

---

## 1. Setup

- **Environment & tooling:** Project pinned to Python `3.13` with `uv` (`pyproject.toml`, `.python-version`, `uv.lock`); `ruff` configured (`E`, `W`, `F`, `I`, `B`, `UP`, `N`, `D` with Google docstrings); `nbstripout` enabled.
- **Repository guard (`TC-33`, `NFR-08`):** `tests/test_repo_guard.py` (5 tests) blocks tracked secrets, oversized files, forbidden extensions, `.env`, and private docs.
- **CI (`NFR-07`):** `.github/workflows/ci.yml` runs `ruff check .` and `pytest -m "not live"` on Linux CPU on every push and pull request.
- **Colab runner skeleton (`notebooks/p01_runner.ipynb`):** First run verified Python `3.13.16`, PyTorch `2.14.1` on a Tesla T4 GPU, package install from GitHub, and creation of the Google Drive folders under `MyDrive/harf/` (`data/raw`, `data/manifests`, `data/shards`, `fonts`, `checkpoints`, `eval`).

---

## 2. Concepts built

### Concept 1: `urdu-text-normalisation` (`FR-01`, `TC-01`, `TC-02`)

- **Files:**
  - `src/harf/data/fold_table.json` (version `2`: 17 single-character folds including Arabic look-alikes, Arabic-Indic digits, and high hamza `U+0674` -> `U+0654`, plus 1 sequence rule `ی` + hamza -> `ئ`).
  - `src/harf/data/normalisation.py` (`normalise_urdu_text`, `load_fold_table`, `read_tab_separated_labels`, `audit_normalisation_on_labels`).
  - `tests/test_normalisation.py` (22 unit tests covering every fold rule, double-NFC ordering, idempotence, NFKC bounds, invisible mark removal, punctuation preservation, digit folding, diacritic stripping preserving hamza/maddah, whitespace collapsing, and `gt.txt` audit helpers).
- **7-step pipeline order:**
  1. NFKC on letter presentation forms only (`U+FB50`–`U+FDCF`, `U+FE70`–`U+FEFE`; word ligatures such as `ﷺ` untouched).
  2. NFC (composes Arabic yeh + hamza before folding).
  3. Single-character folds from `fold_table.json`.
  4. NFC again (composes `ه` + hamza after `ه` -> `ہ`, and `و`/`ہ`/`ے` + folded high hamza).
  5. Sequence folds (`ی` + hamza -> `ئ`), plus optional diacritic stripping (`strip_diacritics=True` for secondary no-aerab CER, keeping hamza and maddah).
  6. Remove invisible marks, tatweel, ZWNJ, directional marks, BOM, and non-whitespace controls.
  7. Collapse whitespace runs to single spaces and trim ends.

#### Colab live check (`UPTI` and `UTRSet-Real`, `fold_table.json` v2)

| Dataset split | Total lines | Labels changed | Key steps & rules hit |
| --- | --- | --- | --- |
| `UPTI (train/data)` | 8,051 | 8,051 | `whitespace` 8,051; `U+0674->U+0654` 62 (all composed via `nfc_after_fold`); `U+0647->U+06C1` 18; `U+0629->U+06C3` 4 |
| `UPTI (valid)` | 2,010 | 2,008 | `whitespace` 2,008; `U+0674->U+0654` 20 (all composed via `nfc_after_fold`) |
| `UTRSet-Real (train)` | 9,065 | 817 | `whitespace` 473; `single_character_fold` 275 (`ه->ہ` 214, `ي->ی` 98, `ك->ک` 78, `ة->ۃ` 64, digits 40); `nfc_before_fold` 82; `یٔ->ئ` 1 |
| `UTRSet-Real (test)` | 2,096 | 166 | `whitespace` 127; `single_character_fold` 25 (`ه->ہ` 18, `ي->ی` 4, `ك->ک` 1, digits 6); `nfc_before_fold` 20; `nfc_after_fold` 1 |

Zero uncovered Arabic-script code points remained across all `21,222` lines.

#### Problems hit and solved in Concept 1

1. **Extracting 42,000+ loose dataset files onto Google Drive stalled Colab:** Extracting `UPTI.zip` (20,134 entries) and `UTRSet-Real.zip` (22,346 entries) straight onto `/content/drive/` took minutes due to per-file Drive mount syncs. *Lesson:* extract large file trees on Colab local `/content/` when inspecting, and skip `__MACOSX/` metadata entries.
2. **Space-separated rows in `UTRSet-Real/train/gt.txt`:** `18` of `9,065` lines separated the image filename from the Urdu label with spaces rather than `\t`. Updated `read_tab_separated_labels` to fall back to whitespace splitting when the first token ends with an image extension.
3. **High hamza (`U+0674`) in `UPTI`:** `82` labels (`83` occurrences: `79` after `و`, `4` after `ہ`) used standalone `U+0674` instead of combining hamza above `U+0654`, leaving `و + ٴ` uncomposed. Added `U+0674` -> `U+0654` in `fold_table.json` v2; all `82` labels composed cleanly in Step 4.

```python
# How to reproduce Concept 1 check (after Section 2 & 3 of p01_runner.ipynb):
from pathlib import Path
from harf.data.normalisation import audit_normalisation_on_labels, read_tab_separated_labels

labels = read_tab_separated_labels(Path("/content/drive/MyDrive/harf/data/raw/upti/UPTI/data/gt.txt"))
report = audit_normalisation_on_labels(labels)
```

### Concept 2: `character-vocabulary` (`FR-02`, `TC-03`)

- **Files:**
  - `src/harf/data/vocabulary.py` (`CharacterVocabulary`, `build_vocabulary`, `audit_vocabulary_coverage`, JSON `save`/`load`, `extend`).
  - `tests/test_vocabulary.py` (10 unit tests covering fixed special IDs `0..4`, code-point sorting, `TC-03` round trip, `encode` normalisation, `<eos>` stopping, `min_frequency` pruning with protected core Urdu letters, `\ufffd` for `<unk>`, JSON provenance persistence, and v2 append stability).

#### Colab live check (`UPTI` and `UTRSet-Real`, commit `0206300`)

Built a test vocabulary from `UPTI (train/data)` + `UTRSet-Real (train)` (`17,116` lines, `min_frequency=20`):

| Metric | Result |
| --- | --- |
| Vocabulary total size | `105` (`100` character tokens + `5` specials) |
| Training lines with pruned rare chars | `108 / 17,116` (`0.63%`; mostly ASCII Latin letters + `U+0652` jazm at `18`) |
| `UPTI (valid)` clean round-trip | `1,992 / 2,010` (`99.1%`; `18` lines with `<unk>`) |
| `UTRSet-Real (test)` clean round-trip | `2,093 / 2,096` (`99.86%`; `3` lines with `<unk>`: `2` `U+0652`, `1` `U+0657`) |

#### Notes from Concept 2

- On the `17k`-line subset, `U+0652` (jazm) appeared `18` times and fell just under `min_frequency=20`. Will re-check once the official v1 `vocab.json` is built on UrMonoCorp.

```python
# How to reproduce Concept 2 coverage check:
from harf.data.vocabulary import audit_vocabulary_coverage, build_vocabulary

vocab = build_vocabulary(train_labels, min_frequency=20)
total, with_unk, unseen = audit_vocabulary_coverage(vocab, valid_labels)
```

### Concept 3: `synthetic-line-rendering` (`FR-03`, `NFR-10`, `NFR-11`, `TC-04` to `TC-06`, `TC-16`, `TC-23`)

- **Files:**
  - `src/harf/data/corpus.py` (`read_corpus_lines`, `chunk_line_to_spans` 5–120 chars, `compute_text_hash`, `assign_split` 85/5/10 by `SHA-256`, `prepare_corpus_splits`).
  - `src/harf/data/renderer.py` (`RenderConfig`, `is_raqm_available`, `render_line` deterministic grayscale Pillow + `raqm` with `direction="rtl"`, `language="ur"`).
  - `src/harf/tools/render_qa_grid.py` (`build_qa_grid`, `save_qa_grid`).
  - `src/harf/tools/profile_renderer.py` (`profile_renderer`, `format_throughput_profile`).
  - `tests/fixtures/` (`NotoNastaliqUrdu.ttf` 690,304 bytes SIL OFL 1.1, `NotoNastaliqUrdu-OFL.txt`, `corpus_sample.txt`) and `tests/test_renderer.py`.

#### Colab live check (`raqm: True`, QA grid, and `TC-16` throughput)

- **Tests:** All `8` tests in `tests/test_renderer.py` passed on Colab with `raqm: True` (`TC-04`, `TC-05`, `TC-06`, `TC-23`). On Windows (`Pillow 13.0.0`, `raqm: False`), the 3 `raqm` pixel tests skip cleanly and the 5 corpus/guard tests pass.
- **Visual QA grid:** Saved `MyDrive/harf/eval/p01_qa_grid_noto_nastaliq.png` and inspected `NotoNastaliqUrdu.ttf` renders below real `UPTI` (`0.png`) and `UTRSet-Real` (`051_016_0.jpg`) lines — clean diagonal Nastaliq ligatures, proper `۴`, unclipped ascenders/descenders, and realistic ink/paper contrast.
- **Throughput (`TC-16`):** `CPU cores: 2 | NotoNastaliqUrdu.ttf: 200 lines in 28.99s -> 6.9 lines/s (144.95 ms/line)`.
- **Decision:** Because ~`14 lines/s` across Colab's 2 CPU cores would starve the T4 GPU, training uses pre-rendered synthetic shards on Drive/local cache while `render_line()` remains on-the-fly for tests, QA grids, and small mixed streams.

```python
# How to reproduce Concept 3 checks on Colab (raqm: True):
# !pytest /content/harf-urdu-ocr/tests/test_renderer.py -v
from pathlib import Path
from harf.data.corpus import read_corpus_lines
from harf.tools.profile_renderer import profile_renderer
from harf.tools.render_qa_grid import save_qa_grid

font_path = Path("/content/harf-urdu-ocr/tests/fixtures/NotoNastaliqUrdu.ttf")
sample_lines = list(read_corpus_lines(Path("/content/harf-urdu-ocr/tests/fixtures/corpus_sample.txt")))
profile = profile_renderer(sample_lines, font_path, num_lines=200)
save_qa_grid(Path("/content/drive/MyDrive/harf/eval/p01_qa_grid_noto_nastaliq.png"), sample_lines[:4], [font_path])
```

### Concept 4: `line-image-preprocessing` (`FR-04`, `TC-07`)

- **Files:**
  - `src/harf/data/preprocessing.py` (`PreprocessConfig`, `compute_scaled_width`, `align_width`, `preprocess_line_image`, `count_ctc_required_steps`, `is_ctc_feasible`).
  - `tests/test_preprocessing.py` (6 unit tests covering `(1, 64, W_pad)` output from RGB/RGBA, horizontal mirroring before white right-padding, `[-1.0, 1.0]` scaling, multiple-of-`4` alignment, `1600 px` cap, and repeat-aware CTC feasibility).

#### Colab live check (`UPTI` and `UTRSet-Real` samples)

| Sample (`100` lines each) | Preprocessed widths (`min / median / p95 / max`) | Capped at `1,600` | Pixel range | CTC feasible (`4x`) |
| --- | --- | --- | --- | --- |
| `UPTI` (`data`) | `80 / 584 / 724 / 864` | `0 / 100` | `[-1.000, 1.000]` | `100 / 100` |
| `UTRSet-Real` (`train`) | `160 / 628 / 1040 / 1160` | `0 / 100` | `[-0.906, 1.000]` | `100 / 100` |

```python
# How to reproduce Concept 4 check on Colab:
# !pytest /content/harf-urdu-ocr/tests/test_preprocessing.py -v
from PIL import Image
from harf.data.preprocessing import is_ctc_feasible, preprocess_line_image

tensor = preprocess_line_image(Image.open("/content/drive/MyDrive/harf/data/raw/upti/UPTI/data/test/0.png"))
print("shape:", tuple(tensor.shape), "range:", (float(tensor.min()), float(tensor.max())), "feasible:", is_ctc_feasible(tensor.shape[-1], [5, 6, 7]))
```

### Concept 5: `line-dataset-and-bucketing` (`FR-05`, `FR-06`, `NFR-11`, `TC-13`, `TC-14`, `TC-23`)

- **Files:**
  - `src/harf/data/manifest.py` (`ManifestEntry`, JSONL read/write, `compute_manifest_sha256`, `assert_no_text_leakage`, `filter_leaked_entries`).
  - `src/harf/data/loaders/__init__.py`, `upti.py`, `utrset.py` (`load_upti_manifests`, `load_utrset_manifests`).
  - `src/harf/data/shards.py` (`write_synthetic_shards`, `load_shard_image`, `.tar` WebDataset-style shards).
  - `src/harf/data/bucketing.py` (`DEFAULT_WIDTH_BUCKETS`, `assign_width_bucket`, `compute_padding_fraction`, `BucketBatchSampler`).
  - `src/harf/data/datasets.py` (`LineDataset`, `LineBatch`, `collate_line_batch`).
  - `tests/test_manifest.py` (`7` tests) and `tests/test_bucketing.py` (`5` tests).

#### Colab live check (canonical manifests, zero leakage, and width bucketing)

| Manifest | Lines | Short SHA-256 | Notes |
| --- | --- | --- | --- |
| `upti_train.jsonl` | 8,026 | `f3845b4c60c6` | `25` test-overlapping rows dropped |
| `upti_test.jsonl` | 2,010 | `d2732f0abfd5` | Fixed phase-run set |
| `utrset_real_train.jsonl` | 8,981 | `c812d2504abd` | `12` empty raw labels + `72` leaked rows dropped |
| `utrset_real_test.jsonl` | 2,096 | `d964a110de4f` | Fixed phase-run set |

- **Leakage check:** `0` shared `text_hash` values across combined train vs `UPTI test` + `UTRSet-Real test`.
- **Full-dataset bucketing (`21,113` lines):** Padding fraction = **`0.1030` (`10.30%`)** (down from `>60%` without bucketing); real eval batch `(1, 1, 64, 256)`.
- **Drive speed lesson:** Storing `UPTI.zip` and `UTRSet-Real.zip` on Drive and extracting onto `/content/raw_local/` builds all 4 manifests in seconds instead of stalling on 21k+ Drive FUSE metadata calls.

```python
# How to reproduce Concept 5 manifest check on Colab:
from pathlib import Path
from harf.data.bucketing import compute_padding_fraction
from harf.data.manifest import assert_no_text_leakage, read_manifest

manifests_dir = Path("/content/drive/MyDrive/harf/data/manifests")
train = [*read_manifest(manifests_dir / "upti_train.jsonl"), *read_manifest(manifests_dir / "utrset_real_train.jsonl")]
test = [*read_manifest(manifests_dir / "upti_test.jsonl"), *read_manifest(manifests_dir / "utrset_real_test.jsonl")]
assert_no_text_leakage(train, test)
print("padding:", round(compute_padding_fraction([e.scaled_width for e in [*train, *test] if e.scaled_width]), 4))
```

### Concept 6: `error-rate-metrics` (`FR-14`, `TC-08`)

- **Files:**
  - `src/harf/evaluation/metrics.py` (`ErrorRateReport`, `levenshtein_distance`, `compute_line_cer`, `compute_error_rates`).
  - `tests/test_metrics.py` (`10` unit tests covering `TC-08` known cases, corpus micro-averaging, Unicode variant equivalence, aerab-stripped CER preserving hamza/maddah, and empty-reference guards).
- **Decisions (`D-57` to `D-60`):** Report corpus micro-averaged `cer`, `cer_no_aerab`, `wer`, and `line_accuracy`; apply `normalise_urdu` (or explicit NFC/whitespace cleanup when disabled) before Levenshtein edit distance; strip only optional harakat/aerab (`U+064B..U+0652`, `U+0657`, `U+0670`) for `cer_no_aerab` while preserving hamza above (`U+0654`) and maddah (`U+0653`); reject empty reference strings explicitly.
- **Verification:** `pytest tests/test_metrics.py -v` -> `10 passed`.

```python
# How to reproduce Concept 6 check:
# !pytest /content/harf-urdu-ocr/tests/test_metrics.py -v
from harf.evaluation.metrics import compute_error_rates

report = compute_error_rates(
    references=["پشاور میں بارش", "کتاب ہے"],
    hypotheses=["پشاور مں بارش", "کتاب ہے"],
)
print(report)
```

### Concept 7: `cnn-line-encoder` (`FR-08`, `TC-10`)

- **Files:**
  - `src/harf/models/cnn_encoder.py` (`CnnLineEncoder`, `count_parameters`, `estimate_linear_baseline_parameters`, `compute_output_width`).
  - `src/harf/models/cnn_ctc.py` (`CnnCtcModel`, `compute_output_lengths`).
  - `tests/test_model_shapes.py` (`14` tests covering `TC-10` shapes across bucket widths, `Vocabulary.size` alignment, CNN vs MLP parameter budget, explicit He init + bias-free conv before BatchNorm, finite gradients).
- **Decisions (`D-61` to `D-63`):** Four `Conv2d(3x3, bias=False) -> BatchNorm2d -> ReLU` stages (`32 -> 64 -> 128 -> 256`) with asymmetric pooling `(2,2), (2,2), (2,1), (2,1)`, mean height collapse `mean(dim=2)` + `Linear(256, vocab_size)`, and explicit `kaiming_normal_(mode="fan_out", nonlinearity="relu")`.
- **Colab live check (Tesla T4, commit `fd5d5fc`):**
  - `pytest tests/test_model_shapes.py -v` → `14 passed in 4.03s`.
  - Real `UPTI` batch (`8` lines, `upti_train` vocab size `88`): `(8, 1, 64, 768)` → encoder `(8, 256, 4, 192)` → logits `(8, 192, 88)`, `410,936` total params (`1.5662%` of `26,237,272` MLP baseline), finite non-zero gradients across stage 1 and head.
  - Note: manifests store `image_path` relative to `/content/drive/MyDrive/harf/data/raw` (`upti/UPTI/...`).

```python
# How to reproduce Concept 7 check on Colab:
# !pytest /content/harf-urdu-ocr/tests/test_model_shapes.py -v
import torch
from harf.models.cnn_ctc import CnnCtcModel

model = CnnCtcModel(vocab_size=88)
logits = model(torch.randn(2, 1, 64, 512))
print("logits:", tuple(logits.shape))
```

### Concept 8: `ctc-loss` (`FR-08`, `TC-09`)

- **Files:**
  - `src/harf/training/losses.py` (`validate_ctc_inputs`, `compute_ctc_loss`, `CtcLossWrapper`).
  - `src/harf/models/decoding.py` (`collapse_ctc_tokens`, `greedy_ctc_token_sequences`, `greedy_ctc_decode`).
  - `tests/test_ctc.py` (`10` tests covering `TC-09` finite/falling loss, collapse rules, padded-frame masking, 2D target parity, length guards, and CE vs MSE gradients).
- **Decisions (`D-64` to `D-66`):** Pre-validate `input_lengths >= target_lengths` while using `nn.CTCLoss(blank=BLANK_ID, reduction="mean", zero_infinity=True)` in `float32`; mask padded right-margin frames during greedy decoding with `stop_at_eos=False`; keep `losses.py` focused on CTC.
- **Colab live check (Tesla T4, commit `29ac198`):**
  - `pytest tests/test_ctc.py -v` → `10 passed in 9.90s`.
  - Real `UPTI` mini-batch (`8` lines from local SSD `/content/raw_local`, `80` Adam steps, `lr=3e-3`): loss dropped `12.5260` (step `0`) → `1.7535` (step `39`) → `0.0611` (step `79`). Immediate `model.eval()` showed `CER = 1.4892` due to lagging early-step `BatchNorm2d` running stats (full overfit test `TC-11` belongs to Concept 9).

```python
# How to reproduce Concept 8 check on Colab:
# !pytest /content/harf-urdu-ocr/tests/test_ctc.py -v
import torch
from harf.models.cnn_ctc import CnnCtcModel
from harf.training.losses import compute_ctc_loss

model = CnnCtcModel(vocab_size=88)
logits = model(torch.randn(2, 1, 64, 256))
loss = compute_ctc_loss(logits, torch.tensor([5, 6, 7, 8, 9]), torch.tensor([64, 64]), torch.tensor([3, 2]))
print("ctc_loss:", round(float(loss.detach()), 4))
```

### Concept 9: `training-loop` (`FR-09`, `TC-11`, `TC-12`, `TC-15`, `TC-17`)

- **Files:**
  - `src/harf/training/seed.py` (`seed_everything`, `capture_rng_state`, `restore_rng_state`).
  - `src/harf/training/checkpoints.py` (`save_checkpoint`, `save_run_checkpoints`, `load_checkpoint`).
  - `src/harf/training/loop.py` (`MetricLogger`, `train_one_step`, `train_one_epoch`, `evaluate_model`, `overfit_one_batch`, `fit`).
  - `src/harf/config.py` + `configs/p1_cnn_ctc.yaml` (typed Pydantic YAML config + `${VAR:-default}` expansion).
  - `src/harf/train.py` & `src/harf/evaluate.py` (`python -m harf.train`, `python -m harf.evaluate`).
  - `src/harf/tools/tesseract_baseline.py` (`TC-15` Tesseract baseline CLI).
  - `tests/test_overfit_one_batch.py` (`3` tests, `TC-11` -> `eval_cer == 0.0` in `70` steps) & `tests/test_checkpoint_resume.py` (`3` tests, `TC-12` -> bit-exact `1e-7` stop/resume parity).
- **Decisions (`D-67` to `D-70`, settling `OI-02`):** JSONL history + Drive TensorBoard logs; atomic `.tmp` + `os.replace` full-state checkpoints (`last.pt`, `best.pt`) with RNG states; CUDA `float16` `autocast` + `GradScaler` with CPU `float32` fallback; YAML-driven `Adam` (`lr=1e-3`, grad norm clip `5.0`).

### Phase 1 Colab Run (`P1-tesseract-01` vs `P1-cnnctc-01`, Tesla T4)

- **Environment:** Python `3.13.18`, PyTorch `2.14.1+cu130`, CUDA `13.0`, Pillow `13.0.0`, Tesla T4 (`14.6 GB`).
- **Colab full test suite:** **`103 passed in 14.70s`** (all `raqm` shaping tests passing).
- **15-epoch training curve (`configs/p1_cnn_ctc.yaml`):**
  - `epoch=00`: `train_loss=1.9644 | val_loss=0.3404 | cer=0.0965 | wer=0.4696 | time=162.0s`
  - `epoch=14` (`best.pt`): `train_loss=0.2813 | val_loss=0.0751 | cer=0.0230 | no_aerab_cer=0.0224 | wer=0.1267 | time=54.9s`

| Model | `upti_test` CER (`2,010`) | `upti_test` line acc | `utrset_real_test` CER (`2,096`) | `utrset_real_test` line acc |
| --- | --- | --- | --- | --- |
| Tesseract `5.3.4` (`urd`, `--psm 7`) | 30.33% (`30.26%` no-aerab) | 0.00% | 54.75% (`54.59%` no-aerab) | 0.62% |
| Harf Phase 1 `CNN+CTC` (`best.pt`) | **2.30%** (`2.24%` no-aerab) | **46.77%** | **17.94%** (`17.74%` no-aerab) | **4.53%** |

- **Gap diagnosed for Phase 2:** On clean `UPTI` lines, all `5` displayed samples matched character-for-character (`2.30%` CER), whereas on degraded scanned book lines (`UTRSet-Real`) `17.94%` CER (e.g. `صحیح -> صحح`, `۸ -> م`) motivates Phase 2's deeper ResNet + BiLSTM sequence head and data augmentation.

```python
# How to reproduce Phase 1 training and evaluation on Colab:
# !PYTHONPATH=/content/harf-urdu-ocr/src python -m harf.train --config /content/harf-urdu-ocr/configs/p1_cnn_ctc.yaml
# !PYTHONPATH=/content/harf-urdu-ocr/src python -m harf.evaluate --config /content/harf-urdu-ocr/configs/p1_cnn_ctc.yaml
```

---

## 3. Next Phase

Phase 1 is closed (`tag phase-01`). Next: **Phase 2 — Residual CNN and recurrent head (CRNN)**, starting with Concept 10 (`residual-connections`).
