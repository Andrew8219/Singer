"""Echo cancellation for singing with speakers (2026-09-27).

With speakers, the microphone hears the singer AND the track the app is
playing; the track's voice or melody then gets scored as the singer's.
The app knows exactly what it plays and when (the song clock), so it can
subtract it: an adaptive filter learns the path speakers -> room -> mic
and removes its estimate of the track from the mic signal.

Partitioned-block frequency-domain adaptive filter (overlap-save, NLMS
per bin), 16 kHz, blocks of BLOCK samples, FILTER_MS of echo tail.  The
reference runs PRE_MS ahead of the mic's song time, so the filter also
covers a latency calibration that is off (echo earlier than expected) by
up to that much.

Singing over the track (double talk) would pull a single adaptive filter
away from the room; the classic TWO-PATH scheme avoids it: a background
filter always adapts, the foreground filter (the one used for output)
takes the background's weights only while those cancel clearly better.

Output has a fixed delay (``delay_samples``: one block rounded up to the
pitch hop); the live session shifts its clock by exactly that, so frame
times stay exact and on the same grid.
Qt-free, numpy only.
"""

from __future__ import annotations

from collections import deque

import numpy as np

SR = 16000
BLOCK = 256                 # 16 ms
FILTER_MS = 256.0           # echo tail covered
PRE_MS = 64.0               # reference lead (latency calibration slack)
MU = 0.4                    # NLMS step (background filter)
COPY_RATIO = 0.7            # background error < this x foreground error -> copy
SMOOTH = 0.9                # error energy smoothing per block


class EchoCanceller:
    def __init__(self, reference: np.ndarray, *, sr: int = SR, block: int = BLOCK,
                 filter_ms: float = FILTER_MS, pre_ms: float = PRE_MS, mu: float = MU,
                 align: int = 1):
        """``reference``: the played track, mono float32 at ``sr``, index 0
        = song time 0."""
        if sr != SR:
            raise ValueError("EchoCanceller runs at 16 kHz")
        self.ref = np.asarray(reference, dtype=np.float32)
        self.N = int(block)
        self.P = max(1, int(round(filter_ms / 1000.0 * sr / self.N)))
        self.pre = int(round(pre_ms / 1000.0 * sr))
        self.mu = float(mu)
        # output delay: one block, rounded up to a multiple of ``align`` (the
        # pitch hop), so the shifted take clock keeps the same frame grid
        a = max(1, int(align))
        self._delay = -(-self.N // a) * a
        bins = self.N + 1
        self.Wb = np.zeros((self.P, bins), dtype=np.complex128)   # background
        self.Wf = np.zeros((self.P, bins), dtype=np.complex128)   # foreground
        self.pow = np.full(bins, 1e-6)
        self.eb = self.ef = self.ed = 1e-9
        self.copies = 0
        self.reset_stream()

    @property
    def delay_samples(self) -> int:
        return self._delay

    def reset_stream(self, song_ms: float | None = None) -> None:
        """New stream position (take start, seek, resume): the buffers go,
        the learned room stays."""
        self.X: deque[np.ndarray] = deque(
            [np.zeros(self.N + 1, dtype=np.complex128)] * self.P, maxlen=self.P)
        self.prev_ref = np.zeros(self.N, dtype=np.float64)
        self.mic_buf = np.zeros(0, dtype=np.float64)
        self.out_buf = np.zeros(self._delay, dtype=np.float64)  # the fixed delay
        self.ref_pos: int | None = None if song_ms is None else self._pos(song_ms)

    def _pos(self, song_ms: float) -> int:
        # the reference runs AHEAD of the mic by ``pre``: a filter tap j then
        # stands for an echo delay of j - pre, i.e. -PRE_MS .. FILTER_MS - PRE_MS
        return int(round(song_ms / 1000.0 * SR)) + self.pre

    def _ref_block(self) -> np.ndarray:
        a = self.ref_pos
        b = a + self.N
        out = np.zeros(self.N, dtype=np.float64)
        lo, hi = max(a, 0), min(b, self.ref.size)
        if hi > lo:
            out[lo - a:hi - a] = self.ref[lo:hi]
        self.ref_pos = b
        return out

    def process(self, mic: np.ndarray, song_ms: float) -> np.ndarray:
        """One mic block (any length) whose first sample is at ``song_ms``;
        returns the same number of cleaned samples, delayed by
        ``delay_samples``."""
        mic = np.asarray(mic, dtype=np.float64)
        if self.ref_pos is None:
            self.ref_pos = self._pos(song_ms)
        self.mic_buf = np.concatenate([self.mic_buf, mic])
        while self.mic_buf.size >= self.N:
            d, self.mic_buf = self.mic_buf[:self.N], self.mic_buf[self.N:]
            self.out_buf = np.concatenate([self.out_buf, self._step(d)])
        out, self.out_buf = self.out_buf[:mic.size], self.out_buf[mic.size:]
        return out.astype(np.float32)

    def _step(self, d: np.ndarray) -> np.ndarray:
        N = self.N
        x = self._ref_block()
        Xk = np.fft.rfft(np.concatenate([self.prev_ref, x]))
        self.prev_ref = x
        self.X.appendleft(Xk)
        Xs = np.array(self.X)                                   # (P, bins)
        yb = np.fft.irfft((self.Wb * Xs).sum(axis=0))[N:]
        yf = np.fft.irfft((self.Wf * Xs).sum(axis=0))[N:]
        e_b = d - yb
        e_f = d - yf
        # NLMS per bin on the background filter (constrained gradient)
        self.pow = 0.9 * self.pow + 0.1 * (np.abs(Xk) ** 2)
        E = np.fft.rfft(np.concatenate([np.zeros(N), e_b]))
        step = self.mu / (self.pow * self.P + 1e-6 * N)
        G = np.conj(Xs) * (E * step)
        g = np.fft.irfft(G, axis=1)[:, :N]
        self.Wb += np.fft.rfft(np.concatenate([g, np.zeros_like(g)], axis=1), axis=1)
        # two-path control
        self.eb = SMOOTH * self.eb + (1 - SMOOTH) * float(e_b @ e_b)
        self.ef = SMOOTH * self.ef + (1 - SMOOTH) * float(e_f @ e_f)
        self.ed = SMOOTH * self.ed + (1 - SMOOTH) * float(d @ d)
        if self.eb < COPY_RATIO * self.ef and self.eb < self.ed:
            self.Wf = self.Wb.copy()
            self.ef = self.eb
            self.copies += 1
        elif self.eb > 4.0 * self.ed and self.ed > 1e-9:
            self.Wb = self.Wf.copy()                            # diverged: start over from fg
            self.eb = self.ef
        return e_f


def reference_16k(data: np.ndarray, samplerate: int) -> np.ndarray:
    """The player's track as mono float32 at 16 kHz (linear resampling,
    whole song once per take)."""
    x = np.asarray(data, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if int(samplerate) == SR:
        return x.astype(np.float32)
    n_out = int(round(x.size * SR / float(samplerate)))
    pos = np.arange(n_out) * (float(samplerate) / SR)
    return np.interp(pos, np.arange(x.size), x).astype(np.float32)
