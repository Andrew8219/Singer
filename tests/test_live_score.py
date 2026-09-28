"""Task 18.3 — live score is the final pipeline on closed notes.

* The live number comes from ``_run_scoring_pipeline`` with
  ``skip_open_after_ms`` — the same phases as stop(), no parallel
  formula.  After the last window closes it must match stop() bitwise.
* A note whose window is still open is absent from the live score:
  its occupancy and duration are undefined mid-song.
* Tiles read ``PerformanceScore.dimension_means`` — exactly the four
  dimensions the engine scores.
"""

from __future__ import annotations

import struct
import types

from singer.chart.model import Note, NoteType
from singer.config.store import ConfigStore
from singer.engine import PerformanceEngine
from singer.scoring.aggregate import DIMENSION_FIELDS, dimension_means
from singer.scoring.note_score import NoteScore
from singer.ui import main_window as mw

from tests.fixtures.singer import SyntheticSinger
from tests.test_live import FakeStream, _blocks_from_wav

# Two one-note phrases: 500-1100 and 1200-1800 ms.  With tol_post=150 ms
# the windows close at 1250 and 1950 ms.
TWO_NOTES = [(500, 600, 60), (1200, 600, 64)]


def _live_session(tmp_path):
    singer = SyntheticSinger.with_notes(TWO_NOTES).perfect()
    chart, wav = singer.render(tmp_path, stem="livescore")
    engine = PerformanceEngine(ConfigStore())
    session = engine.start_live(
        chart,
        on_frame=lambda _t, _f, _v, _k: None,
        stream_factory=lambda cb: FakeStream(_blocks_from_wav(wav), cb),
        db_path=tmp_path / "takes.db",
        trace_dir=tmp_path / "traces",
        keep_audio=False,
    )
    return session, chart, wav


def _pack(score) -> bytes:
    total = score.score if score.score is not None else float("nan")
    finals = tuple(
        ns.final_score if ns.final_score is not None else float("nan")
        for ns in (score.note_scores or [])
    )
    return struct.pack(f"<d{len(finals)}d", total, *finals)


def test_open_note_absent_from_live_score(tmp_path):
    """At 1500 ms note 2 (window closes 1950) is not scored; note 1 is."""
    session, _chart, _wav = _live_session(tmp_path)
    early = session.live_score(1500.0)
    assert early.n_notes_total == 1, (
        f"expected only the closed note, got n_notes_total={early.n_notes_total}"
    )
    assert len(early.note_scores) == 1
    assert early.note_scores[0].pitch_score is not None
    assert early.note_scores[0].pitch_score > 90.0
    late = session.live_score(100000.0)
    assert late.n_notes_total == 2
    session.stop()


def test_closed_count_tracks_window_closes(tmp_path):
    """Recompute trigger: 0 before the song, 1 mid-way, all at the end."""
    session, _chart, _wav = _live_session(tmp_path)
    assert session.closed_count(0.0) == 0
    assert session.closed_count(1500.0) == 1
    assert session.closed_count(100000.0) == 2
    session.stop()


def test_previews_do_not_perturb_the_final(tmp_path):
    """Two previews then stop() still equals a fresh offline run.

    The preview pipeline re-derives every verdict on its own frame
    copies (deep snapshot under the session lock); the take's raw
    frames keep their objects, order and flags, so the final is
    exactly what it would be had no preview ever run.
    """
    session, chart, wav = _live_session(tmp_path)
    before = [id(f) for f in session._raw]
    session.live_score(1500.0)
    session.live_score(100000.0)
    assert [id(f) for f in session._raw] == before
    stopped = session.stop()
    offline = PerformanceEngine(ConfigStore()).run_offline(
        chart, wav, db_path=tmp_path / "off.db",
        trace_dir=tmp_path / "off_traces", keep_audio=False,
    )
    assert _pack(stopped.score) == _pack(offline.score)


def test_live_score_equals_stop_after_last_note(tmp_path):
    """Same frames, same phases → bitwise-identical totals and finals."""
    session, _chart, _wav = _live_session(tmp_path)
    preview = session.live_score(100000.0)
    final = session.stop()
    assert _pack(preview) == _pack(final.score), (
        f"live={preview.score} vs stop={final.score.score}"
    )


def _mk_note(start_ms: float, end_ms: float, golden: bool = False) -> Note:
    ntype = NoteType.GOLDEN if golden else NoteType.NORMAL
    return Note(
        type=ntype, start_beat=0, length_beats=1, pitch=9, text="ла",
        start_ms=start_ms, end_ms=end_ms, midi=69,
        is_scored=True, is_pitched=True, weight=end_ms - start_ms,
    )


def test_dimension_means_four_fields_same_weights():
    """Exactly pitch/rhythm/duration/stability, golden notes count double,
    None dimensions are excluded rather than zero-filled."""
    n1 = _mk_note(0.0, 600.0)
    n2 = _mk_note(600.0, 1200.0, golden=True)
    ns1 = NoteScore(pitch_score=80.0, rhythm_score=90.0, duration_score=70.0,
                    stability_score=60.0, final_score=75.0)
    ns2 = NoteScore(pitch_score=60.0, rhythm_score=90.0, duration_score=70.0,
                    stability_score=None, final_score=65.0)
    dims = dimension_means([[ns1], [ns2]], [[n1], [n2]], golden_weight=2.0)
    assert set(dims) == {"pitch", "rhythm", "duration", "stability"}
    assert dims["pitch"] == (80.0 * 600 + 60.0 * 1200) / (600 + 1200)
    assert dims["rhythm"] == 90.0
    assert dims["duration"] == 70.0
    assert dims["stability"] == 60.0
    empty = dimension_means([[ns1]], [[n1]], golden_weight=2.0)
    assert set(empty) == {"pitch", "rhythm", "duration", "stability"}
    assert all(v is not None for v in empty.values())


def _panel_stub():
    import queue
    import types

    texts: dict[str, str] = {}

    class _Label:
        def __init__(self, key: str):
            self._key = key

        def setText(self, text: str) -> None:
            texts[self._key] = text

    ns = types.SimpleNamespace(
        _live_session=None,
        _live_clock=None,
        _live_last_closed=-1,
        _live_take_seq=7,
        _live_score_busy=False,
        _live_score_inbox=queue.Queue(),
        _live_score_shown={
            "total": None, "pitch": None, "stability": None,
            "rhythm": None, "duration": None,
        },
        score_label=_Label("total"),
        _tile_labels={k: _Label(k) for k, _n in mw.TILE_DEFS},
    )
    ns._apply_live_score = lambda perf, closed: (
        mw.MainWindow._apply_live_score(ns, perf, closed)
    )
    return ns, texts


def test_background_result_applies_to_panels():
    """A finished worker job paints the score label and all four tiles."""
    self_ns, texts = _panel_stub()
    perf = _fake_perf(80.0, {"pitch": 70.0, "stability": 60.0,
                             "rhythm": 90.0, "duration": 50.0})
    mw.MainWindow._apply_live_score(self_ns, perf, 3)
    assert self_ns._live_last_closed == 3
    assert texts["total"] == "80.0 / 100"
    assert all(texts[k] != "" and "–" not in texts[k]
               for k in ("pitch", "stability", "rhythm", "duration"))


def test_stale_generation_result_is_dropped():
    """A job from a previous take (restart mid-flight) never paints."""
    self_ns, texts = _panel_stub()
    session = types.SimpleNamespace(
        closed_count=lambda now: 5,
        live_score=lambda now: _fake_perf(10.0, {}),
    )
    # Ran under seq 7, take restarted twice since.
    mw.MainWindow._score_live_in_background(self_ns, session, 5000.0, 5, 7)
    self_ns._live_take_seq = 9
    self_ns._live_session = None  # no new work may start either
    mw.MainWindow._update_live_score(self_ns)
    assert self_ns._live_last_closed == -1
    assert texts == {}


def test_cursor_follows_take_clock_without_playback():
    """A cappella the window must travel with the frames, not sit at 0.

    Regression: singing with no backing track froze the cursor while
    song-stamped frames sailed past it (arrived>0, in_window=0).
    """
    assert mw._live_cursor_ms(0.0, False, True, 150000.0) == 150000.0
    assert mw._live_cursor_ms(90000.0, True, True, 150000.0) == 90000.0
    assert mw._live_cursor_ms(0.0, False, False, 150000.0) == 0.0
    assert mw._live_cursor_ms(0.0, False, True, None) == 0.0


def test_tiles_are_exactly_the_four_scored_dimensions():
    """No breath tile, no intonation duplicate — keys match the engine."""
    assert {k for k, _name in mw.TILE_DEFS} == set(DIMENSION_FIELDS)
    assert len(mw.TILE_DEFS) == 4
    names = " ".join(name for _k, name in mw.TILE_DEFS)
    assert "дыхание" not in names.lower()
    assert "интонация" not in names.lower()


def _fake_perf(score, dims):
    return types.SimpleNamespace(score=score, dimension_means=dict(dims))


def test_live_numbers_smooth_toward_fresh_score():
    """EMA folds the fresh pipeline number in; None never clobbers."""
    shown = {"total": None, "pitch": None, "stability": None,
             "rhythm": None, "duration": None}
    first = mw._smooth_live_numbers(
        shown, _fake_perf(80.0, {"pitch": 70.0}), alpha=0.5)
    assert first["total"] == 80.0
    assert first["pitch"] == 70.0
    assert first["rhythm"] is None  # missing dimension stays a dash
    second = mw._smooth_live_numbers(
        first, _fake_perf(90.0, {"pitch": 80.0, "rhythm": 60.0}), alpha=0.5)
    assert second["total"] == 85.0
    assert second["pitch"] == 75.0
    assert second["rhythm"] == 60.0
    third = mw._smooth_live_numbers(
        second, _fake_perf(None, {}), alpha=0.5)
    assert third == second  # empty pipeline output changes nothing


def test_live_score_in_a_worker_process_is_bitwise_the_same(tmp_path):
    """2026-09-27: the window scores in a separate process.  The snapshot
    (live_score_inputs) pickles, and score_live_inputs there gives exactly
    session.live_score here — no parallel formula."""
    import multiprocessing as mp
    import pickle
    from concurrent.futures import ProcessPoolExecutor

    import numpy as np

    from singer.config.store import ConfigStore
    from singer.engine import PerformanceEngine
    from singer.live import score_live_inputs
    from tests.fixtures.singer import SyntheticSinger

    singer = SyntheticSinger.with_notes(
        [(500, 600, 60), (1400, 600, 64), (2300, 600, 62)]).perfect().offset_pitch(20.0)
    chart, wav = singer.render(tmp_path, stem="proc")
    import soundfile as sf
    audio, sr = sf.read(str(wav), dtype="float32")

    class _S:
        def start(self): pass
        def stop(self): pass

    eng = PerformanceEngine(ConfigStore(), level="amateur")
    session = eng.start_live(chart, stream_factory=lambda cb: _S(),
                             db_path=tmp_path / "t.db", trace_dir=tmp_path / "tr",
                             keep_audio=False)
    block = 1600
    for off in range(0, int(2300 * 16), block):
        session.push_block(audio[off:off + block], off / 16.0)
    here = session.live_score(2400.0)
    inputs = session.live_score_inputs(2400.0)
    pickle.loads(pickle.dumps((eng._config, chart, inputs)))
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as pool:
        there = pool.submit(score_live_inputs, eng._config, chart, inputs).result(timeout=120)
    assert here.score is not None
    assert np.float64(there.score).tobytes() == np.float64(here.score).tobytes()
    assert [ns.final_score for ns in there.note_scores] == [ns.final_score for ns in here.note_scores]
    session.stop()


def test_package_main_is_guarded_for_spawned_workers():
    """A spawned worker imports singer.__main__ as __mp_main__: it must not
    open the app (a second window per live-score process)."""
    import runpy
    import sys
    import types

    calls = []
    fake = types.ModuleType("singer.app")
    fake.main = lambda: calls.append("main") or 0
    real = sys.modules.get("singer.app")
    sys.modules["singer.app"] = fake
    try:
        runpy.run_module("singer.__main__", run_name="__mp_main__")
        assert calls == []
    finally:
        if real is not None:
            sys.modules["singer.app"] = real
        else:
            sys.modules.pop("singer.app", None)
