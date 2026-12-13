"""Reproducible ventilation-like noise at the office telephony input boundary."""

import audioop
import hashlib

import numpy as np


class VentilationNoise:
    """Mix a periodic filtered noise bed, calibrated to the scripted caller."""

    def __init__(self, turns, rate, snr_db):
        if not np.isfinite(snr_db) or not -20 <= snr_db <= 60:
            raise ValueError("Use a finite office noise SNR between -20 and 60 dB")
        frame = rate // 50
        energies = []
        for turn in turns:
            pcm = np.frombuffer(audioop.ulaw2lin(turn, 2), dtype="<i2").astype(float)
            padded = np.pad(pcm, (0, -len(pcm) % frame))
            energies.extend(np.mean(padded.reshape(-1, frame) ** 2, axis=1))
        energies = np.asarray(energies)
        active = energies[energies > energies.max() * 10 ** (-35 / 10)]
        if not len(active):
            raise ValueError("Cannot calibrate noise on a silent script")
        speech_rms = float(np.sqrt(active.mean()))
        seed = 20261213
        raw = np.random.default_rng(seed).standard_normal(rate * 32)
        freq = np.fft.rfftfreq(len(raw), 1 / rate)
        # Smooth low-frequency roll-off and motor-like hum; periodic at 32 s.
        shape = (freq / (freq + 60)) / (1 + (freq / 700) ** 2)
        bed = np.fft.irfft(np.fft.rfft(raw) * shape, n=len(raw))
        bed += 0.06 * np.sin(2 * np.pi * 120 * np.arange(len(raw)) / rate)
        self.bed = bed * (speech_rms / (10 ** (snr_db / 20) * np.sqrt(np.mean(bed**2))))
        self.index = 0
        self.clipped_samples = 0
        self.metadata = dict(
            kind="synthetic_ventilation_v1",
            seed=seed,
            period_seconds=32,
            sample_rate=rate,
            target_snr_db=snr_db,
            script_active_rms=speech_rms,
            active_frame_ms=20,
            threshold_db_relative_to_peak_frame=-35,
            noise_rms=float(np.sqrt(np.mean(self.bed**2))),
            bed_sha256=hashlib.sha256(
                np.rint(self.bed).astype("<i4").tobytes()
            ).hexdigest(),
        )

    def mix(self, tick):
        clean = np.frombuffer(audioop.ulaw2lin(tick, 2), dtype="<i2")
        offsets = (self.index + np.arange(len(clean))) % len(self.bed)
        mixed = np.rint(clean + self.bed[offsets])
        self.clipped_samples += int(
            np.count_nonzero((mixed < -32768) | (mixed > 32767))
        )
        self.index = (self.index + len(clean)) % len(self.bed)
        return audioop.lin2ulaw(mixed.clip(-32768, 32767).astype("<i2").tobytes(), 2)
