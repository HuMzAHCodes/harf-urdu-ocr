# CONCEPT: training-loop
"""Unit tests for TC-11 one-batch overfit, fit() epoch logging, and Phase 1 config.

Concept: training-loop. Requirements: FR-08, FR-09. Tests: TC-11, TC-17.
"""

import json
from pathlib import Path

import pytest
import torch

from harf.config import load_experiment_config
from harf.data.datasets import LineBatch, LineSample, collate_line_batch
from harf.data.vocabulary import SPECIAL_TOKENS, CharacterVocabulary
from harf.models.cnn_ctc import CnnCtcModel
from harf.models.cnn_encoder import CnnLineEncoder
from harf.training.loop import MetricLogger, fit, overfit_one_batch, train_one_step
from harf.training.losses import CtcLossWrapper
from harf.training.seed import seed_everything


def _make_synthetic_batch(vocabulary: CharacterVocabulary) -> LineBatch:
    # Distinct dark stroke bands on white (+1.0) background give BatchNorm + CNN crisp features.
    image_one = torch.ones((1, 64, 96), dtype=torch.float32)
    image_one[:, 16:48, 12:36] = -1.0
    image_one[:, 20:44, 52:76] = -1.0

    image_two = torch.ones((1, 64, 96), dtype=torch.float32)
    image_two[:, 12:28, 10:86] = -1.0
    image_two[:, 40:54, 24:70] = -1.0

    samples = [
        LineSample(
            image_tensor=image_one,
            target_ids=torch.tensor(vocabulary.encode("\u0627\u0628"), dtype=torch.long),
            text="\u0627\u0628",
            line_id="synth-1",
            scaled_width=96,
        ),
        LineSample(
            image_tensor=image_two,
            target_ids=torch.tensor(vocabulary.encode("\u0627\u0628\u062a"), dtype=torch.long),
            text="\u0627\u0628\u062a",
            line_id="synth-2",
            scaled_width=96,
        ),
    ]
    return collate_line_batch(samples, bucket_boundaries=(128,), pad_id=vocabulary.pad_id)


def test_overfit_one_batch_converges_loss_and_eval_cer() -> None:
    seed_everything(7)
    vocabulary = CharacterVocabulary((*SPECIAL_TOKENS, "\u0627", "\u0628", "\u062a"))
    batch = _make_synthetic_batch(vocabulary)

    model = CnnCtcModel(
        vocab_size=vocabulary.size,
        encoder=CnnLineEncoder(stage_channels=(16, 32, 64, 64)),
    )
    criterion = CtcLossWrapper()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    result = overfit_one_batch(
        model=model,
        batch=batch,
        vocabulary=vocabulary,
        criterion=criterion,
        optimizer=optimizer,
        device=torch.device("cpu"),
        num_steps=70,
        use_amp=False,
    )

    assert len(result.loss_history) == 70
    assert result.final_loss < result.initial_loss * 0.05
    assert result.final_loss < 0.1
    assert result.eval_cer == 0.0
    assert list(result.predictions) == ["\u0627\u0628", "\u0627\u0628\u062a"]


def test_fit_logs_jsonl_and_tracks_best_checkpoint(tmp_path: Path) -> None:
    seed_everything(11)
    vocabulary = CharacterVocabulary((*SPECIAL_TOKENS, "\u0627", "\u0628", "\u062a"))
    batch = _make_synthetic_batch(vocabulary)

    model = CnnCtcModel(
        vocab_size=vocabulary.size,
        encoder=CnnLineEncoder(stage_channels=(16, 32, 64, 64)),
    )
    criterion = CtcLossWrapper()
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)

    metrics_file = tmp_path / "metrics" / "metrics.jsonl"
    checkpoint_dir = tmp_path / "checkpoints"
    logger = MetricLogger(metrics_jsonl_path=metrics_file)

    try:
        history = fit(
            model=model,
            train_loader=[batch, batch],
            eval_loader=[batch],
            vocabulary=vocabulary,
            criterion=criterion,
            optimizer=optimizer,
            device=torch.device("cpu"),
            num_epochs=2,
            checkpoint_dir=checkpoint_dir,
            use_amp=False,
            logger=logger,
        )
    finally:
        logger.close()

    assert len(history) == 2
    assert [entry.epoch for entry in history] == [0, 1]
    assert [entry.global_step for entry in history] == [2, 4]
    assert (checkpoint_dir / "last.pt").exists()
    assert (checkpoint_dir / "best.pt").exists()

    jsonl_lines = [
        json.loads(line)
        for line in metrics_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(jsonl_lines) == 2
    assert jsonl_lines[-1]["global_step"] == 4

    with pytest.raises(ValueError, match="max_grad_norm"):
        train_one_step(
            model=model,
            batch=batch,
            criterion=criterion,
            optimizer=optimizer,
            device=torch.device("cpu"),
            max_grad_norm=0.0,
        )


def test_load_experiment_config_expands_env_and_validates() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    config_path = repo_root / "configs" / "p1_cnn_ctc.yaml"

    default_cfg = load_experiment_config(config_path, environ={})
    assert default_cfg.data.data_root == Path("/content/raw_local")
    assert default_cfg.output.checkpoint_dir == Path(
        "/content/drive/MyDrive/harf/checkpoints/p1_cnn_ctc"
    )

    custom_cfg = load_experiment_config(
        config_path,
        environ={
            "HARF_DATA_ROOT": "/tmp/harf_data",
            "HARF_OUTPUT_ROOT": "/tmp/harf_out",
        },
    )
    assert custom_cfg.data.data_root == Path("/tmp/harf_data")
    assert custom_cfg.output.metrics_dir == Path("/tmp/harf_out/eval/p1_cnn_ctc")
