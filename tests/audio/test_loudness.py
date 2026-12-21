"""Tests for the reply-audio volume boost."""

import importlib.util
from pathlib import Path

import numpy as np


_MODULE_PATH = Path(__file__).parents[2] / "src" / "itai_conversation_app" / "audio" / "loudness.py"
_spec = importlib.util.spec_from_file_location("loudness_under_test", _MODULE_PATH)
assert _spec is not None and _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
apply_gain = _module.apply_gain


def test_unity_gain_returns_the_audio_unchanged() -> None:
    """A gain of 1 must not touch the samples."""
    audio = np.array([0, 100, -200, 32767, -32768], dtype=np.int16)
    assert apply_gain(audio, 1.0) is audio


def test_quiet_audio_is_scaled_exactly() -> None:
    """Samples that stay under the knee after the gain are simply multiplied."""
    audio = np.array([0, 100, -200, 4000, -5000], dtype=np.int16)
    assert np.array_equal(apply_gain(audio, 2.0), np.array([0, 200, -400, 8000, -10000], dtype=np.int16))


def test_loud_peaks_are_eased_not_wrapped_or_cut_flat() -> None:
    """Above the knee the output keeps rising with the input, stays in range and keeps its sign."""
    audio = np.array([12000, 14000, 16000, 18000, -18000, 32767, -32768], dtype=np.int16)
    boosted = apply_gain(audio, 2.5).astype(np.int64)

    assert boosted.max() <= 32767 and boosted.min() >= -32768
    assert list(boosted[:4]) == sorted(boosted[:4]) and len(set(boosted[:4])) == 4
    assert boosted[4] == -boosted[3]
    assert boosted[5] > boosted[3] and boosted[6] < boosted[4]


def test_speech_like_signal_gets_louder_by_about_the_gain() -> None:
    """A signal at the level OpenAI's voice arrives at comes out about 2.5 times louder."""
    rng = np.random.default_rng(3)
    audio = np.clip(rng.normal(0.0, 2200.0, 48000), -17000, 17000).astype(np.int16)
    boosted = apply_gain(audio, 2.5)

    ratio = boosted.astype(np.float64).std() / audio.astype(np.float64).std()
    assert 2.3 < ratio <= 2.5


def test_empty_audio() -> None:
    """Nothing in, nothing out."""
    assert apply_gain(np.zeros(0, dtype=np.int16), 2.5).size == 0
