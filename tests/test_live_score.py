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
        on_frame=lambda _t, _f, _v: None,
        stream_factory=lambda cb: FakeStream(_blocks_from_wav(wav), cb),
        db_path=tmp_path / "takes.db",
        trace_dir=tmp_path / "traces",
        keep_audio=False,
    )
    return session


def _pack(score) -> bytes:
    total = score.score if score.score is not None else float("nan")
    finals = tuple(
        ns.final_score if ns.final_score is not None else float("nan")
        for ns in (score.note_scores or [])
    )
    return struct.pack(f"<d{len(finals)}d", total, *finals)


def test_open_note_absent_from_live_score(tmp_path):
    """At 1500 ms note 2 (window closes 1950) is not scored; note 1 is."""
    session = _live_session(tmp_path)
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
    session = _live_session(tmp_path)
    assert session.closed_count(0.0) == 0
    assert session.closed_count(1500.0) == 1
    assert session.closed_count(100000.0) == 2
    session.stop()


def test_live_score_equals_stop_after_last_note(tmp_path):
    """Same frames, same phases → bitwise-identical totals and finals."""
    session = _live_session(tmp_path)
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
