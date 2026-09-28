# Task 19: live k_phrase (octave display correction is dead in the live path)

## Bug, confirmed by direct code read

`engine.py::PerformanceEngine.start_live` already documents this as a known
gap (its own docstring, lines ~784-789):

> Display/scoring asymmetry (documented, not a defect): the live line shows
> gate-filtered RAW f0 with `k_phrase=0` ... An octave-down singer may see
> red live and still score high.

Tracing the plumbing end to end confirms it's not just "the UI holds one
global k" — **nothing in the live path ever computes k_phrase at all**:

- `LiveSession._emit_chunk` (engine.py:282) calls
  `self._on_frame(f.song_time_ms, f.f0_hz, bool(f.voiced))` — only 3 args.
- `on_frame`'s type is `Callable[[float, float, bool], None]`
  (engine.py:186, :752).
- `main_window.py:856`: `on_frame=lambda t, f, v: self._live_queue.put((t, f, v))`
  — matches the 3-arg signature, so no k ever enters the queue.
- `main_window.py:912` `on_live_frame(self, song_time_ms, f0_hz, voiced,
  k_phrase: int = 0)` DOES accept k_phrase and DOES feed it to
  `self.roll.set_live_k(k_phrase)` (line 951) — the pianoroll coloring
  consumes it correctly. But `_drain_live_queue` (line 908) calls
  `self.on_live_frame(float(t), float(f), bool(v))` — no 4th argument, so
  the default `k_phrase=0` is what actually reaches the piano roll on every
  single frame, for the whole song, always.

Net effect: a singer whose voice sits an octave away from the chart (very
common for a male voice on a chart charted from a female reference, or vice
versa) sees permanently wrong-colored live feedback, even though
`PerformanceEngine.run_offline`'s `phrase_transpose` step (and
`LiveSession.stop()`, which re-runs the same pipeline) score him correctly.
This is very likely a major contributor to "чувствую что неправильно
определяет ноту" — the *scoring* may be fine; the *screen* lies to him
during the take.

Confirmed via `tools/diag_mic_pitch.py`: raw YIN detection on his voice is
in fact good (the diagnostic's own steady-note segments show ±1-2 cent
frame-to-frame agreement at 0.98-0.99 confidence, consistent with the
Task 8.4 synthetic benchmark of ≤5 cents). So the pitch backend itself is
not the suspect; the live display pipeline is.

## What to build

Give `LiveSession` a real, incrementally-updated k_phrase, using the exact
same `PhraseOctaveNormalizer` scoring uses — not a parallel/approximate
formula (this repo's standing rule).

1. **Config plumbing.** `PhraseOctaveNormalizer` needs
   `hysteresis_semitones`, `accept_max_semitones` (from `config["transpose"]`)
   and `tol_pre_ms`/`tol_post_ms` (from `config["window"]`) — see
   `transpose.py:93-104`. Construct one instance in `LiveSession.__init__`
   (or `PerformanceEngine.start_live`, passed in) — same config source
   `run_offline` already uses for its own normalizer, do not hardcode a
   second copy of these numbers.

2. **Phrase tracking in `LiveSession`.** Frames arrive in
   `_emit_chunk` in monotonic `song_time_ms` order (kept-frame filtering at
   line 265 already guarantees this). Maintain:
   - `self._phrase_idx`: index into `self._chart.phrases` (sorted by
     `start_ms`, same order `run_offline` iterates at engine.py:536) of the
     phrase whose *own* frame buffer is currently being filled.
   - `self._phrase_buffer: list[PitchFrame]`: frames belonging to the
     current phrase's window (`phrase.start_ms - tol_pre_ms` to
     `phrase.end_ms + tol_post_ms` — same bounds `_collect_valid_pairs`
     uses in transpose.py:145, and the same `lo_ms`/`hi_ms` `run_offline`
     computes at engine.py:543-545).
   - `self._live_k: int = 0`: the k reported to the UI right now. Starts at
     0 (matches `PhraseOctaveNormalizer`'s own "no previous phrase yet"
     behavior — first phrase gets pure argmin with no hysteresis anyway
     once it resolves).

   On each frame `f` in the `for f in kept` loop (engine.py:281-282), before
   calling `self._on_frame`:
   - While `f.song_time_ms` has moved past the current phrase's window
     (`f.song_time_ms > phrase.end_ms + tol_post_ms`), **finalize** that
     phrase: call `self._phrase_normalizer.process_phrase(phrase,
     self._phrase_buffer)`; if the result's `k_semitones is not None`,
     set `self._live_k = int(result.k_semitones)` (if it's `None` — empty
     phrase, e.g. pure instrumental/rest — leave `self._live_k` unchanged,
     exactly like the offline normalizer's hysteresis treats empty phrases
     as transparent, transpose.py:106-112). Then advance `self._phrase_idx`
     and clear `self._phrase_buffer`, repeating while the frame is still
     past the (new) current phrase's window (handles skipped/instrumental
     phrases in one hop).
   - Append `f` to `self._phrase_buffer` if it falls in the current
     phrase's window.
   - Call `self._on_frame(f.song_time_ms, f.f0_hz, bool(f.voiced),
     self._live_k)`.

   This means: **the k shown for phrase N's own notes is committed only
   after phrase N has fully finished** (the normalizer needs the whole
   phrase's frames — it cannot know a phrase's own k mid-phrase any more
   than the offline pass could without seeing the phrase). What actually
   fixes the user's complaint is that phrase N+1 onward gets the correct,
   already-committed k the moment it starts — and since one singer's octave
   choice is essentially constant for an entire song, this means only the
   first phrase (a few seconds) shows uncorrected coloring; everything
   after locks onto the right octave and stays there for the whole take.
   Say this plainly in the PR/commit description; it is a real, bounded
   limitation, not swept under the rug.

3. **Signature changes** (ripple through, keep them mechanical):
   - `LiveSession.__init__`: `on_frame: Callable[[float, float, bool, int], None]`.
   - `PerformanceEngine.start_live`: same type change on its `on_frame` param
     and the default `lambda _t, _f, _v: None` → `lambda _t, _f, _v, _k: None`.
     Update the docstring at engine.py:784-789 — replace the "documented,
     not a defect" paragraph with an accurate description of the new
     one-phrase-lag behavior above. Don't leave the old paragraph in place;
     it will actively mislead the next person who reads it.
   - `main_window.py:856`: `on_frame=lambda t, f, v, k: self._live_queue.put((t, f, v, k))`.
   - `main_window.py:901-908` `_drain_live_queue`: unpack 4-tuple, pass
     `k` through: `self.on_live_frame(float(t), float(f), bool(v), int(k))`.
   - `on_live_frame`'s existing `k_phrase: int = 0` parameter and its use
     (lines 935, 951) need no change — it was already correct; it just
     never received real data.

4. **Tests** (new, in whatever test file already covers `LiveSession` —
   check for `test_engine_live*.py` first rather than guessing a new name):
   - Synthetic 2-phrase chart via `stream_factory` fake (there should
     already be a fake-stream fixture used by existing `start_live` tests —
     reuse it). Phrase 1 sung at the chart's own octave (k=0 expected).
     Phrase 2 sung one octave down (k=-12 expected). Assert:
     - During phrase 1's own frames, `on_frame` receives k=0 throughout
       (including its first frame — no phrase-0 lag since `_live_k` starts
       at 0 and phrase 1 IS at k=0 here; pick this case first because it's
       the unambiguous one).
     - During phrase 2's frames, `on_frame` receives k=-12 for ALL of
       phrase 2 (not just the tail) — because phrase 1 already committed a
       different k... wait: phrase 1 is at k=0 and phrase 2 is at k=-12, so
       phrase 2 starts with the carried-forward k=0 from phrase 1 for its
       own first frames, until phrase 1's finalization... no — phrase 1
       finalizes *before* phrase 2's frames start being buffered (that's
       the whole point of the boundary check happening on the first frame
       past phrase 1's window). So phrase 2 should show k=0 (wrong,
       inherited from phrase 1) for none of its frames if phrase 1
       finalizes exactly at its own boundary before phrase 2 frames arrive
       — verify this precisely against the actual boundary arithmetic
       rather than assuming; write the assertion to match whatever the
       real finalize-on-crossing logic produces, and if it's off by one
       phrase, that's the bounded lag to document, not a bug to hide.
     - A third phrase (silence/instrumental, no notes or no voiced frames)
       between two sung phrases: k must carry through unchanged (hysteresis
       transparency), matching `transpose.py`'s existing offline test for
       the same property if one exists (search `test_transpose.py` first).
   - A determinism/no-regression check: for a full synthetic take, the
     sequence of k values `on_frame` receives, once fully replayed, should
     equal per-phrase `k_semitones` from running the SAME frames through
     `run_offline`'s own `PhraseOctaveNormalizer` pass — i.e. live and
     offline converge to the same final per-phrase k. This is the test that
     actually proves "not a parallel/approximate formula".
   - Mutation-test per the repo's standing rule: break the boundary
     comparison (e.g. `>=` vs `>`, or forgetting `tol_post_ms`) and confirm
     at least one new test fails; revert.

## What NOT to do

- Do not compute k_phrase from a sliding window of raw frames independent
  of phrase boundaries — the whole reason `PhraseOctaveNormalizer` takes a
  `Phrase` is so it only compares against that phrase's own expected
  pitches; a windowed/phrase-unaware version is a second, different
  algorithm and is exactly the "parallel approximation" the spec forbids
  for the live score work (Task 18) and by the same logic here.
- Do not touch `run_offline`'s normalizer, `_run_scoring_pipeline`, or
  final scoring at all. This task is display-only; `LiveSession.stop()`
  must keep re-deriving everything from `self._raw` exactly as today.
- Do not guess at `test_engine_live*.py`'s existing fixtures/fakes — read
  the file first and reuse its `stream_factory` fake rather than writing a
  second one.

## Commit

One commit is fine for this (signature ripple + tracking logic + tests are
one coherent change, not the 4-way split `engine.py` needed for 15.1). If
the diff still feels large when you get there, split tracking-logic +
plumbing from tests instead of guessing — same rule as always: ask rather
than force it into one commit if it doesn't fit.
