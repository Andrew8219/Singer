"""Seek-safe live takes (user, 2026-09-25): rewinding lets you sing again —
the ball works, but already sung ("painted") notes are neither repainted
nor re-scored; notes skipped by seeking ahead leave the score."""

from __future__ import annotations

import numpy as np
import pytest

from singer.config.store import ConfigStore
from singer.engine import PerformanceEngine
from singer.take_coverage import TakeCoverage

from tests.fixtures.singer import SyntheticSinger

BLOCK = 1600  # 100 ms @ 16 kHz


# ---- TakeCoverage ------------------------------------------------------------

def test_segments_and_counted_frames():
    c = TakeCoverage(jump_ms=250)
    assert all(c.feed(t) for t in range(0, 3000, 10))          # first pass
    assert c.segments == 1
    # rewind to 1000: practice until the painted end (2990), then counted again
    got = [c.feed(t) for t in range(1000, 4000, 10)]
    assert c.segments == 2
    assert not any(got[:200]) and all(got[200:])
    # jump ahead: new segment, counted
    assert c.feed(9000) and c.segments == 3
    assert c.intervals() == [(0, 3990), (9000, 9000)]


def test_note_counts_rules():
    c = TakeCoverage()
    for t in range(0, 3000, 10):
        c.feed(t)
    for t in range(6000, 7000, 10):    # skipped 3000..6000
        c.feed(t)
    assert c.note_counts(500, 1500)                       # painted in an earlier pass
    assert not c.note_counts(4000, 5000)                  # skipped by a seek
    assert c.note_counts(2900, 3300) is False             # mostly after the cut
    # current pass, live preview: only once its window has closed
    assert not c.note_counts(6200, 6800, now_ms=6850, tol_post_ms=150)
    assert c.note_counts(6200, 6800, now_ms=6950, tol_post_ms=150)
    assert c.note_counts(6200, 6800)                      # final: no "now"


def test_jitter_is_not_a_seek():
    c = TakeCoverage(jump_ms=250)
    for t in (0, 10, 20, 240, 250):                       # a 220 ms hiccup
        c.feed(t)
    assert c.segments == 1


# ---- the live session ----------------------------------------------------------

NOTES = [(500, 1000, 60), (2000, 1000, 64), (5000, 1000, 60), (8000, 1000, 64)]


def _render(tmp_path):
    singer = SyntheticSinger.with_notes(NOTES).perfect()
    chart, wav = singer.render(tmp_path, stem="seek")
    import soundfile as sf
    audio, sr = sf.read(str(wav), dtype="float32")
    assert sr == 16000
    return chart, audio


class _Stream:
    def start(self):
        pass

    def stop(self):
        pass


def _session(tmp_path, chart, name):
    sink = []
    engine = PerformanceEngine(ConfigStore())
    session = engine.start_live(
        chart, on_frame=lambda t, f, v, k: sink.append((t, f, v, k)),
        stream_factory=lambda cb: _Stream(),
        db_path=tmp_path / f"{name}.db", trace_dir=tmp_path / f"{name}_tr", keep_audio=False)
    return session, sink


def _push(session, audio, song_from_ms, song_to_ms, audio_from_ms=None):
    """Feed blocks whose song time runs song_from..song_to; the samples come
    from ``audio`` starting at audio_from_ms (default: the same time)."""
    a0 = int((song_from_ms if audio_from_ms is None else audio_from_ms) * 16)
    n = int((song_to_ms - song_from_ms) * 16)
    for off in range(0, n, BLOCK):
        chunk = audio[a0 + off:a0 + off + BLOCK]
        if chunk.size < BLOCK:
            chunk = np.pad(chunk, (0, BLOCK - chunk.size))
        session.push_block(chunk, song_from_ms + off / 16.0)


def _seek(session):
    """What the window does around player.seek / pause-play."""
    session.hold()
    session.release()


def _scored_notes(result):
    return sorted(idx for idx, _al, _ns in result.note_rows)


def test_rewind_resing_does_not_rescore_and_skipped_notes_leave_the_score(tmp_path):
    chart, audio = _render(tmp_path)

    # reference take: sing 0..6500 straight, then stop
    ref, _ = _session(tmp_path, chart, "ref")
    _push(ref, audio, 0, 6500)
    ref_res = ref.stop()

    s, sink = _session(tmp_path, chart, "seek")
    _push(s, audio, 0, 3500)
    # rewind to 400 and sing WRONG pitches there (note 2's audio under note 1)
    n_before = len(sink)
    _seek(s)
    _push(s, audio, 400, 3500, audio_from_ms=1900)
    practice = [t for t, _f, _v, _k in sink[n_before:]]
    assert practice and min(practice) < 700            # the ball got frames at the new place
    _push(s, audio, 3500, 6500)
    # jump ahead over note 4's start region and a bit of silence
    _seek(s)
    _push(s, audio, 9600, 10000)
    res = s.stop()

    # note 4 (8000-9000) was skipped: not in the score; notes 1-3 are
    assert _scored_notes(res) == [0, 1, 2]
    # the wrong re-singing changed nothing: same notes and scores as the straight take
    ref_rows = {i: ns.final_score for i, _a, ns in ref_res.note_rows}
    for i, _a, ns in res.note_rows:
        assert ns.final_score == pytest.approx(ref_rows[i])
    assert res.score.score == pytest.approx(ref_res.score.score)


def test_live_preview_keeps_painted_notes_after_a_rewind(tmp_path):
    chart, audio = _render(tmp_path)
    s, _ = _session(tmp_path, chart, "prev")
    _push(s, audio, 0, 3500)
    before = s.live_score(3400.0)
    _seek(s)
    _push(s, audio, 400, 1500, audio_from_ms=1900)   # rewound, song clock now ~1.5 s
    after = s.live_score(1500.0)
    assert before.score is not None
    assert after.score == pytest.approx(before.score)   # rewinding did not drop notes 1-2
    s.stop()


def test_seek_resyncs_frame_times(tmp_path):
    """Without the resync frames kept the old clock: after a rewind the
    ball got no frames (all "older" than the last one) or wrong times."""
    chart, audio = _render(tmp_path)
    s, sink = _session(tmp_path, chart, "sync")
    _push(s, audio, 0, 2000)
    n = len(sink)
    _seek(s)
    _push(s, audio, 5000, 6000)
    ts = [t for t, *_ in sink[n:]]
    assert ts and 5000 <= min(ts) and max(ts) <= 6000
    s.stop()


def _straight(tmp_path, chart, audio, name="straight"):
    ref, sink = _session(tmp_path, chart, name)
    _push(ref, audio, 0, 6500)
    return ref.stop(), sink


def test_worker_stall_is_not_a_seek(tmp_path):
    """User 2026-09-26: "scores wrong, the ball sometimes strange".  A GUI
    stall holding the GIL piles mic blocks up; they are read in a burst and
    all stamped with the read-time song position (up to hundreds of ms
    late, then early while catching up).  The old guess took that for a
    seek: frames jumped ahead, then back, and the stretch after the jump
    became practice — not painted, not scored.  The take clock is the
    sample count; only the window's hold/release moves it."""
    chart, audio = _render(tmp_path)
    ref_res, ref_sink = _straight(tmp_path, chart, audio)

    s, sink = _session(tmp_path, chart, "stall")
    a0 = 0
    n = int(6500 * 16)
    for off in range(0, n, BLOCK):
        chunk = audio[a0 + off:a0 + off + BLOCK]
        if chunk.size < BLOCK:
            chunk = np.pad(chunk, (0, BLOCK - chunk.size))
        t = off / 16.0
        # every ~1.5 s a 600 ms stall: stamps run late, then catch up
        phase = t % 1500.0
        late = 600.0 - phase if (phase < 600.0 and t >= 1500.0) else 0.0
        s.push_block(chunk, t + late)
    res = s.stop()
    assert [t for t, *_ in sink] == [t for t, *_ in ref_sink]
    assert _scored_notes(res) == _scored_notes(ref_res)
    assert res.score.score == pytest.approx(ref_res.score.score)


def test_pause_mid_take_changes_nothing(tmp_path):
    """Big button pause during a take: the song clock freezes.  The old
    guess re-anchored every 250 ms to the frozen position (segments, ball
    resets, practice frames after the resume).  Now mic blocks are dropped
    while held and the take resumes seamlessly: the same notes are scored."""
    chart, audio = _render(tmp_path)
    ref_res, _ = _straight(tmp_path, chart, audio)

    s, sink = _session(tmp_path, chart, "pause")
    _push(s, audio, 0, 1700)                   # paused between notes 1 and 2
    s.hold()
    # 3 s of pause: the frozen song clock, the room noise
    silence = np.zeros(3000 * 16, dtype=np.float32)
    for off in range(0, silence.size, BLOCK):
        s.push_block(silence[off:off + BLOCK], 1700.0)
    s.release()
    # the restarted output reports its start position for a while
    for _ in range(5):
        s.push_block(np.zeros(BLOCK, dtype=np.float32), 1700.0)
    _push(s, audio, 1700, 6500)
    res = s.stop()
    ts = [t for t, *_ in sink]
    assert ts == sorted(ts)                     # never went back: no new segment
    assert s._coverage.segments == 1
    assert _scored_notes(res) == _scored_notes(ref_res)
    assert res.score.score == pytest.approx(ref_res.score.score, abs=0.5)


def _drift_take(tmp_path, rate, seconds=60, stall=False):
    chart, audio = _render(tmp_path)
    s, sink = _session(tmp_path, chart, f"drift{rate}{stall}")
    n = int(seconds * 1000 * 16)
    silence = np.zeros(BLOCK, dtype=np.float32)
    for off in range(0, n, BLOCK):
        audio_ms = off / 16.0
        song = audio_ms * rate
        if stall and (audio_ms % 1500.0) < 600.0 and audio_ms > 1500.0:
            song += 600.0 - (audio_ms % 1500.0)          # late stamps of a stall
        chunk = audio[off:off + BLOCK] if off + BLOCK <= audio.size else silence
        s.push_block(chunk, song)
    return s, sink


def test_take_clock_follows_a_drifting_song_clock(tmp_path):
    """2026-09-27: mic and speakers are two clocks.  Song clock 0.2 % fast
    (12 ms/min): without following, frames trail the song by 120 ms after
    a minute; the take now follows within the deadband."""
    s, sink = _drift_take(tmp_path, 1.002)
    # song position minus take clock at the last block: 120 ms unfollowed
    assert abs(s._drift[-1][1]) < 35.0, s._drift[-1][1]
    assert s._drift_total_ms > 80.0
    ts = [t for t, *_ in sink]
    assert ts == sorted(ts)                   # small steps: never backwards, no segments
    assert s._coverage.segments == 1
    s.stop()


def test_no_drift_no_correction_even_with_stalls(tmp_path):
    s, _sink = _drift_take(tmp_path, 1.0, seconds=20, stall=True)
    assert s._drift_total_ms == 0.0
    s.stop()
