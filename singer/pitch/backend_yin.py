"""YIN pitch detector with a periodicity estimate of its own.

Why this exists rather than a call to ``librosa.yin``: that function returns a
frequency array and nothing else. It has no confidence output at all, and
``PitchFrame.confidence`` gates every downstream decision (Req 6.3, Req 7.2).
The probabilistic variant that does report confidence -- ``librosa.pyin`` --
decodes an HMM across the whole signal, which Req 6.9 forbids in the real-time
path.

So the algorithm is implemented directly. That costs about eighty lines and
buys three things: a confidence taken from the same computation as the pitch,
no dependency on librosa (and therefore on numba) in the real-time path, and a
window we choose ourselves instead of inheriting.

The confidence is ``1 - d'(tau_best)``, where ``d'`` is YIN's cumulative mean
normalised difference. That value is near zero for a strongly periodic window
and approaches one for noise, so the complement is a periodicity measure on
[0, 1] -- exactly what the gate wants, and derived from the same evidence that
produced the pitch rather than bolted on afterwards.

Reference: de Cheveigne & Kawahara, "YIN, a fundamental frequency estimator
for speech and music", JASA 111(4), 2002.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from singer.pitch.base import PitchFrame

_SILENCE_DB = -120.0  # math constant: dBFS floor for digital silence (10*log10 undistinguishable below)


def _rms_db(window: np.ndarray) -> float:
    """Level of a window in dBFS, floored so silence does not become -inf."""
    mean_square = float(np.mean(np.square(window, dtype=np.float64)))
    if mean_square <= 0.0:
        return _SILENCE_DB
    return max(_SILENCE_DB, 10.0 * np.log10(mean_square))  # math constant: 10*log10 = power-to-dB


class YinBackend:
    """Frame-wise YIN. Causal: one frame needs one window and nothing later."""

    name = "yin"
    realtime_capable = True

    def __init__(self, config: dict[str, Any], sample_rate: int = 16000) -> None:  # math constant: 16000 = pipeline-wide 16 kHz analysis rate
        pitch = config["pitch"]
        voicing = config["voicing"]

        self.sample_rate = int(sample_rate)
        self.frame_length = int(pitch["yin_frame_length"])
        self.hop_size = int(pitch["yin_hop_size"])
        self._threshold = float(pitch["yin_threshold"])
        self._f0_min = float(voicing["f0_min_hz"])
        self._f0_max = float(voicing["f0_max_hz"])

        # The integration window is half the frame; the other half provides the
        # lags. To resolve f0_min the window must span at least two of its
        # periods, otherwise the difference function has no trough to find.
        self._window = self.frame_length // 2
        min_period = self.sample_rate / self._f0_min
        if self._window < 2 * min_period:
            raise ValueError(
                f"yin_frame_length={self.frame_length} is too short for "
                f"f0_min_hz={self._f0_min}: the integration window holds "
                f"{self._window / min_period:.1f} periods, at least 2 are needed"
            )

        self._tau_min = max(2, int(np.floor(self.sample_rate / self._f0_max)))
        self._tau_max = min(self._window, int(np.ceil(min_period)) + 1)

    # ---- protocol ------------------------------------------------------

    @property
    def hop_ms(self) -> float:
        return 1000.0 * self.hop_size / self.sample_rate  # math constant: samples → ms

    @property
    def context_ms(self) -> float:
        return 1000.0 * self.frame_length / self.sample_rate  # math constant: samples → ms

    def reset(self) -> None:
        """YIN is memoryless: each window is analysed on its own."""

    def process_block(
        self, audio: np.ndarray, block_start_ms: float
    ) -> list[PitchFrame]:
        y = np.asarray(audio, dtype=np.float32).ravel()
        if y.size < self.frame_length:
            return []

        n_frames = 1 + (y.size - self.frame_length) // self.hop_size
        # block_start_ms is the time of audio[0]. The first window covers
        # samples [0, frame_length), so its CENTRE sits half a window later.
        # Getting this wrong shifts every frame by frame_length/2 -- tens of
        # milliseconds of constant bias that no test of the detector itself
        # would reveal.
        first_centre_ms = block_start_ms + 500.0 * self.frame_length / self.sample_rate  # math constant: half-window in ms (frame centre, not edge)

        frames: list[PitchFrame] = []
        for i in range(n_frames):
            start = i * self.hop_size
            window = y[start : start + self.frame_length]
            f0, confidence = self._estimate(window)
            frames.append(
                PitchFrame(
                    song_time_ms=first_centre_ms + i * self.hop_ms,
                    f0_hz=f0,
                    confidence=confidence,
                    rms_db=_rms_db(window),
                )
            )
        return frames

    # ---- the algorithm -------------------------------------------------

    def _difference(self, window: np.ndarray) -> np.ndarray:
        """YIN's difference function d(tau), computed through the FFT.

        d(tau) = sum_j (x[j] - x[j+tau])^2 expands into two power terms and a
        cross-correlation, which turns an O(W * tau_max) loop into one FFT.
        """
        w = self._window
        x = window.astype(np.float64)

        # Cross-correlation of the first half against the whole frame.
        size = int(1 << int(np.ceil(np.log2(len(x) + w))))
        spectrum = np.fft.rfft(x, size)
        head = np.fft.rfft(x[:w][::-1], size)
        correlation = np.fft.irfft(spectrum * head, size)[w - 1 : w - 1 + self._tau_max]

        # Power of the fixed head, and of the sliding window at each lag.
        cumulative = np.concatenate([[0.0], np.cumsum(x * x)])
        head_power = cumulative[w]
        lag_power = cumulative[w : w + self._tau_max] - cumulative[: self._tau_max]

        return head_power + lag_power - 2.0 * correlation

    def _estimate(self, window: np.ndarray) -> tuple[float, float]:
        """Return (f0_hz, confidence) for one window."""
        difference = self._difference(window)
        if difference.size <= self._tau_min:
            return 0.0, 0.0

        # Cumulative mean normalised difference: d(tau) divided by the running
        # mean of all smaller lags. This is what stops YIN from always picking
        # tau=0, and its value at the chosen lag is the aperiodicity.
        running = np.cumsum(difference[1:])
        taus = np.arange(1, difference.size, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            cmnd = np.where(running > 0.0, difference[1:] * taus / running, 1.0)
        cmnd = np.concatenate([[1.0], cmnd])

        search = cmnd[self._tau_min : self._tau_max]
        if search.size == 0:
            return 0.0, 0.0

        # Absolute threshold: the FIRST dip below it, not the global minimum.
        # Taking the global minimum is the classic way to land an octave low,
        # because a sub-harmonic often dips deeper than the true period.
        below = np.flatnonzero(search < self._threshold)
        if below.size > 0:
            local = int(below[0])
            # Walk down to the bottom of that dip.
            while local + 1 < search.size and search[local + 1] < search[local]:
                local += 1
        else:
            local = int(np.argmin(search))
        tau = local + self._tau_min

        aperiodicity = float(cmnd[tau])
        confidence = float(np.clip(1.0 - aperiodicity, 0.0, 1.0))

        period = self._parabolic(cmnd, tau)
        if period <= 0.0:
            return 0.0, confidence
        f0 = self.sample_rate / period
        if not (self._f0_min <= f0 <= self._f0_max):
            return 0.0, confidence
        return float(f0), confidence

    @staticmethod
    def _parabolic(values: np.ndarray, index: int) -> float:
        """Refine a minimum to sub-sample resolution.

        Without this the period is an integer number of samples, which at
        16 kHz costs several cents at low pitches and tens of cents high up --
        enough to matter for a scorer that judges by cents.
        """
        if index <= 0 or index >= values.size - 1:
            return float(index)
        left, centre, right = values[index - 1], values[index], values[index + 1]
        denominator = 2.0 * (2.0 * centre - left - right)
        if denominator == 0.0:
            return float(index)
        return float(index + (right - left) / denominator)
