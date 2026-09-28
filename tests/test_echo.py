"""Echo cancelling for singing with speakers (singer/audio/echo.py, 2026-09-27)."""

from __future__ import annotations

import numpy as np
import pytest

from singer.audio.echo import EchoCanceller, reference_16k

SR = 16000


def _db(x):
    return 10 * np.log10(np.mean(np.asarray(x, np.float64) ** 2) + 1e-12)


def _room(seconds=10, voice_from=6.0, voice_to=8.0, seed=1):
    rng = np.random.default_rng(seed)
    T = seconds * SR
    t = np.arange(T) / SR
    ref = np.convolve(rng.standard_normal(T) * 0.1, np.ones(8) / 8, mode="same")
    ref += 0.2 * np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 0.5 * t) > 0)
    ref += 0.15 * np.sin(2 * np.pi * 330 * t)
    L, d0 = int(0.2 * SR), int(0.03 * SR)
    ir = np.zeros(L)
    ir[d0:] = rng.standard_normal(L - d0) * np.exp(-np.arange(L - d0) / (0.04 * SR)) * 0.3
    ir[d0] = 0.6
    echo = np.convolve(ref, ir)[:T]
    voice = np.zeros(T)
    a, b = int(voice_from * SR), int(voice_to * SR)
    voice[a:b] = 0.3 * np.sin(2 * np.pi * 196 * t[a:b])
    return ref.astype(np.float32), echo, voice


def _run(aec, mic, block=80):
    out = [aec.process(mic[o:o + block], o / 16.0) for o in range(0, mic.size, block)]
    return np.concatenate(out)


def test_cancels_the_track_and_keeps_the_voice():
    ref, echo, voice = _room()
    mic = echo + voice
    aec = EchoCanceller(ref)
    out = _run(aec, mic)
    D = aec.delay_samples
    out, mic_d, voice_d, echo_d = out[D:], mic[:-D], voice[:-D], echo[:-D]
    only = slice(3 * SR, 6 * SR)                           # track only, after learning
    assert _db(mic_d[only]) - _db(out[only]) > 12.0         # >12 dB less track
    talk = slice(int(6.5 * SR), 8 * SR)                     # singing over the track
    residual = out[talk] - voice_d[talk]
    assert _db(echo_d[talk]) - _db(residual) > 12.0          # the track still goes
    assert abs(_db(out[talk]) - _db(voice_d[talk])) < 2.5    # the voice stays
    assert aec.copies >= 1


def test_fixed_delay_and_nothing_to_cancel():
    """Silent reference: the output is the input, exactly delay_samples late."""
    rng = np.random.default_rng(2)
    mic = rng.standard_normal(SR).astype(np.float32) * 0.1
    aec = EchoCanceller(np.zeros(2 * SR, np.float32))
    out = _run(aec, mic, block=85)
    D = aec.delay_samples
    assert out.size == mic.size
    assert np.allclose(out[:D], 0.0) and np.allclose(out[D:], mic[:-D], atol=1e-6)


def test_reference_resampling():
    x = np.stack([np.ones(48000), -np.ones(48000)], axis=1)            # stereo, 1 s
    r = reference_16k(x, 48000)
    assert r.dtype == np.float32 and r.size == 16000 and np.allclose(r, 0.0)
    assert reference_16k(np.arange(10.0), 16000).size == 10


def test_live_session_with_echo_keeps_frame_times_exact(tmp_path):
    """The canceller delays the audio by a fixed block; the session shifts
    its clock by the same amount — with nothing to cancel the frames are
    those of a session without it."""
    from singer.config.store import ConfigStore
    from singer.engine import PerformanceEngine
    from tests.fixtures.singer import SyntheticSinger

    singer = SyntheticSinger.with_notes([(300, 800, 60), (1400, 800, 64)]).perfect()
    chart, wav = singer.render(tmp_path, stem="e")
    import soundfile as sf
    audio, _sr = sf.read(str(wav), dtype="float32")

    class _S:
        def start(self): pass
        def stop(self): pass

    def take(ref):
        sink = []
        s = PerformanceEngine(ConfigStore()).start_live(
            chart, on_frame=lambda t, f, v, k: sink.append((t, f, v)),
            stream_factory=lambda cb: _S(), db_path=tmp_path / "t.db",
            trace_dir=tmp_path / "tr", keep_audio=False, echo_reference=ref)
        for off in range(0, audio.size, 256):
            s.push_block(audio[off:off + 256], off / 16.0)
        s.stop()
        return {round(t, 6): (f, v) for t, f, v in sink}

    plain = take(None)
    cancelled = take(np.zeros(audio.size, np.float32))
    common = [t for t in plain if t in cancelled and t >= 150.0]
    assert len(common) > 150
    for t in common:
        assert cancelled[t][0] == pytest.approx(plain[t][0], abs=1e-3), t
