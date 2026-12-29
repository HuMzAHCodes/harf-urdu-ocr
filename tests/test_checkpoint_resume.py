# CONCEPT: training-loop
"""Exact checkpoint save/resume, RNG restoration, and multi-epoch resume tests.

Concept: training-loop. Requirements: FR-09. Tests: TC-12.
"""

from pathlib import Path

import pytest
import torch

from harf.data.datasets import LineBatch, LineSample, collate_line_batch
from harf.data.vocabulary import SPECIAL_TOKENS, CharacterVocabulary
from harf.models.cnn_ctc import CnnCtcModel
from harf.models.cnn_encoder import CnnLineEncoder
from harf.training.checkpoints import load_checkpoint, save_checkpoint
from harf.training.loop import fit, train_one_step
from harf.training.losses import CtcLossWrapper
from harf.training.seed import seed_everything


def _sample_stochastic_batch(vocabulary: CharacterVocabulary) -> LineBatch:
    # Draw from active torch RNG so bit-exact resume proves torch RNG restoration (TC-12).
    image_one = torch.rand((1, 64, 96), dtype=torch.float32) * 2.0 - 1.0
    image_two = torch.rand((1, 64, 96), dtype=torch.float32) * 2.0 - 1.0
    samples = [
        LineSample(
            image_tensor=image_one,
            target_ids=torch.tensor(vocabulary.encode("\u0627\u0628"), dtype=torch.long),
            text="\u0627\u0628",
            line_id="rng-1",
            scaled_width=96,
        ),
        LineSample(
            image_tensor=image_two,
            target_ids=torch.tensor(vocabulary.encode("\u0627\u0628\u062a"), dtype=torch.long),
            text="\u0627\u0628\u062a",
            line_id="rng-2",
            scaled_width=96,
        ),
    ]
    return collate_line_batch(samples, bucket_boundaries=(128,), pad_id=vocabulary.pad_id)


def _make_tiny_model(vocab_size: int) -> CnnCtcModel:
    return CnnCtcModel(
        vocab_size=vocab_size,
        encoder=CnnLineEncoder(stage_channels=(16, 32, 64, 64)),
    )


def test_checkpoint_resume_matches_uninterrupted_training_bit_for_bit(tmp_path: Path) -> None:
    vocabulary = CharacterVocabulary((*SPECIAL_TOKENS, "\u0627", "\u0628", "\u062a"))
    criterion = CtcLossWrapper()
    device = torch.device("cpu")
    checkpoint_path = tmp_path / "checkpoints" / "step_3.pt"

    # Uninterrupted baseline run for 6 steps, checkpointing after step 3.
    seed_everything(99, deterministic=True)
    baseline_model = _make_tiny_model(vocabulary.size)
    baseline_optimizer = torch.optim.Adam(baseline_model.parameters(), lr=5e-3)

    uninterrupted_losses: list[float] = []
    for step_index in range(6):
        batch = _sample_stochastic_batch(vocabulary)
        step_loss, _norm = train_one_step(
            model=baseline_model,
            batch=batch,
            criterion=criterion,
            optimizer=baseline_optimizer,
            device=device,
            use_amp=False,
        )
        uninterrupted_losses.append(step_loss)
        if step_index == 2:
            save_checkpoint(
                checkpoint_path,
                model=baseline_model,
                optimizer=baseline_optimizer,
                epoch=0,
                global_step=3,
                best_val_cer=0.75,
                config={"lr": 5e-3},
                vocab_metadata={"size": vocabulary.size},
            )

    # Fresh model/optimizer starting from a conflicting seed, then restored from checkpoint.
    seed_everything(1234, deterministic=True)
    resumed_model = _make_tiny_model(vocabulary.size)
    resumed_optimizer = torch.optim.Adam(resumed_model.parameters(), lr=1e-1)
    metadata = load_checkpoint(
        checkpoint_path,
        model=resumed_model,
        optimizer=resumed_optimizer,
        restore_rng=True,
    )

    assert metadata.epoch == 0
    assert metadata.global_step == 3
    assert metadata.best_val_cer == pytest.approx(0.75)
    assert metadata.config == {"lr": 5e-3}
    assert metadata.vocab_metadata == {"size": vocabulary.size}

    resumed_losses: list[float] = []
    for _step_index in range(3):
        batch = _sample_stochastic_batch(vocabulary)
        step_loss, _norm = train_one_step(
            model=resumed_model,
            batch=batch,
            criterion=criterion,
            optimizer=resumed_optimizer,
            device=device,
            use_amp=False,
        )
        resumed_losses.append(step_loss)

    assert resumed_losses == pytest.approx(uninterrupted_losses[3:], abs=1e-7, rel=1e-7)
    for (name_a, param_a), (name_b, param_b) in zip(
        baseline_model.named_parameters(),
        resumed_model.named_parameters(),
        strict=True,
    ):
        assert name_a == name_b
        assert torch.allclose(param_a, param_b, atol=1e-7, rtol=0.0)


def test_fit_resume_continues_remaining_epochs_without_temp_files(tmp_path: Path) -> None:
    seed_everything(21)
    vocabulary = CharacterVocabulary((*SPECIAL_TOKENS, "\u0627", "\u0628", "\u062a"))
    fixed_batch = _sample_stochastic_batch(vocabulary)
    criterion = CtcLossWrapper()
    checkpoint_dir = tmp_path / "run_ckpts"
    device = torch.device("cpu")

    model_one = _make_tiny_model(vocabulary.size)
    optimizer_one = torch.optim.Adam(model_one.parameters(), lr=5e-3)
    phase_one_history = fit(
        model=model_one,
        train_loader=[fixed_batch, fixed_batch],
        eval_loader=[fixed_batch],
        vocabulary=vocabulary,
        criterion=criterion,
        optimizer=optimizer_one,
        device=device,
        num_epochs=2,
        checkpoint_dir=checkpoint_dir,
        use_amp=False,
    )
    assert [entry.epoch for entry in phase_one_history] == [0, 1]
    assert phase_one_history[-1].global_step == 4

    model_two = _make_tiny_model(vocabulary.size)
    optimizer_two = torch.optim.Adam(model_two.parameters(), lr=5e-3)
    phase_two_history = fit(
        model=model_two,
        train_loader=[fixed_batch, fixed_batch],
        eval_loader=[fixed_batch],
        vocabulary=vocabulary,
        criterion=criterion,
        optimizer=optimizer_two,
        device=device,
        num_epochs=4,
        checkpoint_dir=checkpoint_dir,
        resume_from=checkpoint_dir / "last.pt",
        use_amp=False,
    )

    assert [entry.epoch for entry in phase_two_history] == [2, 3]
    assert [entry.global_step for entry in phase_two_history] == [6, 8]
    assert list(checkpoint_dir.glob("*.tmp")) == []


def test_checkpoint_error_guards(tmp_path: Path) -> None:
    model = _make_tiny_model(10)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "missing.pt", model=model)

    with pytest.raises(ValueError, match="epoch must be >= 0"):
        save_checkpoint(
            tmp_path / "bad.pt",
            model=model,
            optimizer=optimizer,
            epoch=-1,
            global_step=0,
        )

    malformed_path = tmp_path / "malformed.pt"
    torch.save({"epoch": 0}, malformed_path)
    with pytest.raises(ValueError, match="Malformed checkpoint"):
        load_checkpoint(malformed_path, model=model)
