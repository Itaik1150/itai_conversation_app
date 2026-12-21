"""Streaming sample-rate conversion for mono int16 audio.

The robot records and plays at 16 kHz; OpenAI's hosted Realtime service only takes and
returns 24 kHz PCM. Audio arrives in small chunks, so the converter keeps its filter state
between calls: converting chunk by chunk gives the same samples as converting the whole
stream at once, with no click at the chunk edges.
"""

from math import gcd

import numpy as np
from numpy.typing import NDArray


# Filter length in input periods on each side of the centre tap. Eight keeps speech clean
# and costs well under a millisecond per 20 ms chunk on the robot.
_HALF_WIDTH_PERIODS = 8


class StreamResampler:
    """Convert a stream of int16 mono chunks from one sample rate to another."""

    def __init__(self, source_rate: int, target_rate: int) -> None:
        """Design the low-pass filter for ``source_rate`` to ``target_rate``."""
        if source_rate <= 0 or target_rate <= 0:
            raise ValueError(f"Sample rates must be positive, got {source_rate} -> {target_rate}")
        divisor = gcd(source_rate, target_rate)
        self.source_rate = source_rate
        self.target_rate = target_rate
        self._up = target_rate // divisor
        self._down = source_rate // divisor
        widest = max(self._up, self._down)
        taps = 2 * _HALF_WIDTH_PERIODS * widest + 1
        centre = (taps - 1) / 2
        positions = np.arange(taps, dtype=np.float64) - centre
        # Cut off at the lower of the two Nyquist limits, expressed at the upsampled rate.
        kernel = np.sinc(positions / widest) * np.kaiser(taps, 8.0)
        kernel *= self._up / kernel.sum()
        self._kernel = kernel.astype(np.float32)
        self._tail = np.zeros(taps - 1, dtype=np.float32)
        # How many upsampled samples have been produced so far, modulo the decimation step.
        self._produced = 0

    def reset(self) -> None:
        """Forget the filter state, for the start of a new stream."""
        self._tail[:] = 0.0
        self._produced = 0

    def process(self, chunk: NDArray[np.int16]) -> NDArray[np.int16]:
        """Return ``chunk`` converted to the target rate."""
        samples = np.asarray(chunk).reshape(-1)
        if samples.size == 0:
            return np.zeros(0, dtype=np.int16)
        if self._up == self._down:
            return samples.astype(np.int16, copy=True)

        upsampled = np.zeros(samples.size * self._up, dtype=np.float32)
        upsampled[:: self._up] = samples
        buffered = np.concatenate((self._tail, upsampled))
        filtered = np.convolve(buffered, self._kernel, mode="valid")
        self._tail = buffered[-self._tail.size :].copy()

        first = (-self._produced) % self._down
        self._produced = (self._produced + filtered.size) % self._down
        converted = filtered[first :: self._down]
        return np.clip(np.rint(converted), -32768, 32767).astype(np.int16)
