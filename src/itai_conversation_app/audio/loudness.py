"""Make quiet reply audio louder without the harsh distortion of plain clipping.

OpenAI's Realtime voices arrive well below full scale (measured 2026-12-11 on "marin": peaks at
13,700-17,700 of 32,767, RMS about 2,000-2,400), and the robot's speaker was already at 100%.
"""

import numpy as np
from numpy.typing import NDArray


# Below this fraction of full scale samples are scaled exactly; above it they are eased towards
# full scale, so a loud peak is rounded off rather than cut flat.
_KNEE = 0.7


def apply_gain(audio: NDArray[np.int16], gain: float) -> NDArray[np.int16]:
    """Return ``audio`` multiplied by ``gain``, with peaks eased into the int16 range."""
    if gain == 1.0 or audio.size == 0:
        return audio
    scaled = audio.astype(np.float32) * np.float32(gain / 32768.0)
    magnitude = np.abs(scaled)
    over = magnitude > _KNEE
    if over.any():
        headroom = 1.0 - _KNEE
        scaled[over] = np.sign(scaled[over]) * (_KNEE + headroom * np.tanh((magnitude[over] - _KNEE) / headroom))
    return np.clip(np.rint(scaled * 32767.0), -32768, 32767).astype(np.int16)
