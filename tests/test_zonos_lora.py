import runpy
from pathlib import Path

import numpy as np
import pytest

lora = runpy.run_path(str(Path(__file__).parents[1] / "scripts/zonos_lora.py"))

N, PAD, EOA, TEXT_PAD, PREFILL = 3, 99, 98, 77, 2
SILENCE = np.array([5, 6, 7])


def prompt_with(prefill_rows):
    text = np.full((4, N + 1), PAD)
    text[:, N] = [1, 10, 11, 2]
    return np.concatenate([text, prefill_rows])


def silence_rows():
    rows = np.full((PREFILL, N + 1), TEXT_PAD)
    rows[:, :N] = lora["shear"](np.tile(SILENCE, (PREFILL, 1)), PAD, PREFILL)
    return rows


def test_shear_delays_codebook_j_by_j_rows():
    frames = np.array([[1, 2, 3], [4, 5, 6]])
    assert lora["shear"](frames, PAD, 4).tolist() == [
        [1, PAD, PAD],
        [4, 2, PAD],
        [PAD, 5, 3],
        [PAD, PAD, 6],
    ]


def test_targets_start_at_first_generated_row_and_end_with_diagonal_eoa():
    codes = np.array([[11, 12, 13], [21, 22, 23]])
    prompt = prompt_with(silence_rows())
    rows, targets = lora["target_rows"](
        prompt, codes, silence_frame=SILENCE, prefill=PREFILL, pad=PAD, eoa=EOA, text_pad=TEXT_PAD
    )
    assert np.array_equal(rows[: len(prompt)], prompt)
    first = len(prompt) - 1
    assert (targets[:first] == -100).all()  # never train on the prompt
    # Silence is frames 0-1, the codes are frames 2-3, EOA is frame 4. Row r column j
    # holds frame r - j, so the first predicted row holds frames 2, 1, 0.
    assert targets[first].tolist() == [11, 6, 7]
    eoa_cells = sorted(map(tuple, np.argwhere(targets == EOA)))
    assert [j for _, j in eoa_cells] == [0, 1, 2]
    assert [r for r, _ in eoa_cells] == list(range(eoa_cells[0][0], eoa_cells[0][0] + N))
    assert not (targets == PAD).any()
    assert (targets[-1] == -100).all()  # the last row has no next row
    assert (rows[len(prompt) :, N] == TEXT_PAD).all()


def test_mismatched_prompt_silence_is_rejected():
    wrong = silence_rows()
    wrong[0, 0] += 1
    with pytest.raises(ValueError, match="silence rows"):
        lora["target_rows"](
            prompt_with(wrong),
            np.array([[1, 2, 3]]),
            silence_frame=SILENCE,
            prefill=PREFILL,
            pad=PAD,
            eoa=EOA,
            text_pad=TEXT_PAD,
        )


def test_trim_keeps_margin_around_speech():
    rate = 1000
    x = np.concatenate([np.zeros(2000), np.sin(np.arange(1000)) * 0.5, np.zeros(2000)])
    x += np.random.default_rng(0).normal(0, 1e-5, len(x))
    cut = lora["trim"](x, rate, margin=0.2)
    assert len(cut) == 1400


def test_training_texts_reject_held_out_and_missing_transcripts(tmp_path):
    held = tmp_path / "held"
    held.mkdir()
    (held / "casual.txt").write_text("I said Tuesday, not Thursday.\n")
    train = tmp_path / "training"
    train.mkdir()
    (train / "001.wav").write_bytes(b"")
    (train / "001.txt").write_text("I finished the first draft.\n")
    assert list(lora["training_texts"](train, held).values()) == ["I finished the first draft."]
    (train / "002.wav").write_bytes(b"")
    with pytest.raises(ValueError, match="no transcript"):
        lora["training_texts"](train, held)
    (train / "002.txt").write_text("i said tuesday not thursday")
    with pytest.raises(ValueError, match="held-out"):
        lora["training_texts"](train, held)
