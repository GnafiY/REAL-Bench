"""Check the acoustic pairing and the input actually delivered during pauses."""

import audioop

import numpy as np
import pytest
from office_pilot.ambient_noise import VentilationNoise


def test_noise_bed_is_reproducible_and_does_not_restart_between_ticks():
    pcm = np.rint(4000 * np.sin(np.arange(1600) * 0.2)).astype("<i2")
    speech = audioop.lin2ulaw(pcm.tobytes(), 2)
    silence = b"\xff" * 1600
    a = VentilationNoise([speech, silence], 8000, 15)
    b = VentilationNoise([speech, silence], 8000, 15)
    assert a.metadata == b.metadata
    assert 20 * np.log10(
        a.metadata["script_active_rms"] / a.metadata["noise_rms"]
    ) == pytest.approx(15)
    first = a.mix(silence)
    assert first != silence
    second = a.mix(silence)
    assert first != second
    assert first + second == b.mix(silence * 2)
