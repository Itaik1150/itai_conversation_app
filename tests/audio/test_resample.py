"""Tests for the streaming sample-rate converter used with OpenAI's 24 kHz audio."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest


# Loaded by file path so the test needs numpy only, not the whole app's dependencies.
_MODULE_PATH = Path(__file__).parents[2] / "src" / "itai_conversation_app" / "audio" / "resample.py"
_spec = importlib.util.spec_from_file_location("resample_under_test", _MODULE_PATH)
assert _spec is not None and _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
StreamResampler = _module.StreamResampler


def _tone(frequency: float, rate: int, seconds: float, amplitude: float = 10000.0) -> np.ndarray:
    t = np.arange(int(rate * seconds)) / rate
    return (amplitude * np.sin(2 * np.pi * frequency * t)).astype(np.int16)


@pytest.mark.parametrize(("source", "target"), [(16000, 24000), (24000, 16000)])
def test_chunked_conversion_matches_one_pass(source: int, target: int) -> None:
    """Converting chunk by chunk must give exactly what one pass gives: no clicks at chunk edges."""
    signal = _tone(440.0, source, 1.0)
    whole = StreamResampler(source, target).process(signal)

    chunked = StreamResampler(source, target)
    pieces = []
    position = 0
    for size in [320, 317, 1, 480, 2, 999, 640] * 20:
        if position >= signal.size:
            break
        pieces.append(chunked.process(signal[position : position + size]))
        position += size
    joined = np.concatenate(pieces)

    assert np.array_equal(joined, whole)
    assert abs(whole.size - signal.size * target / source) <= 1


@pytest.mark.parametrize(("source", "target"), [(16000, 24000), (24000, 16000)])
def test_speech_band_tone_keeps_its_level_and_pitch(source: int, target: int) -> None:
    """A 1 kHz tone must come out at 1 kHz and at the same loudness."""
    converted = StreamResampler(source, target).process(_tone(1000.0, source, 1.0)).astype(np.float64)
    settled = converted[target // 10 : -target // 10]

    assert 0.97 < settled.std() / (10000.0 / np.sqrt(2)) < 1.03
    spectrum = np.abs(np.fft.rfft(settled * np.hanning(settled.size)))
    peak_hz = np.fft.rfftfreq(settled.size, 1 / target)[int(spectrum.argmax())]
    assert abs(peak_hz - 1000.0) < 5.0


def test_downsampling_removes_what_the_lower_rate_cannot_carry() -> None:
    """An 11 kHz tone cannot exist at 16 kHz; it must be filtered out, not folded into the speech band."""
    converted = StreamResampler(24000, 16000).process(_tone(11000.0, 24000, 0.5)).astype(np.float64)

    assert converted[1600:-1600].std() < 100.0


def test_empty_chunk_and_reset() -> None:
    """An empty chunk yields nothing, and reset starts a fresh stream."""
    resampler = StreamResampler(16000, 24000)
    assert resampler.process(np.zeros(0, dtype=np.int16)).size == 0

    signal = _tone(300.0, 16000, 0.1)
    first = resampler.process(signal)
    resampler.reset()
    assert np.array_equal(resampler.process(signal), first)


def test_same_rate_passes_audio_through() -> None:
    """No conversion is needed when both rates match."""
    signal = _tone(300.0, 16000, 0.05)
    assert np.array_equal(StreamResampler(16000, 16000).process(signal), signal)
