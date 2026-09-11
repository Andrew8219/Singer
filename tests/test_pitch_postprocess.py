"""Voicing gate and octave correction."""

import itertools
from pathlib import Path

import numpy as np
import pytest
import yaml

from singer.pitch.base import PitchFrame
from singer.pitch.postprocess import (
    OctaveCorrector,
    StreamingOctaveCorrector,
    VoicingGate,
)

HOP_MS = 10.0


@pytest.fixture(scope="module")
def config():
    path = Path(__file__).resolve().parents[1] / "config" / "default.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def trace(specs, start_ms=0.0):
    """Build frames from (f0, confidence, rms_db) triples."""
    return [
        PitchFrame(song_time_ms=start_ms + i * HOP_MS, f0_hz=f0,
                   confidence=conf, rms_db=rms)
        for i, (f0, conf, rms) in enumerate(specs)
    ]


def silence(n, rms=-60.0):
    return [(0.0, 0.0, rms)] * n


def warmed_gate(config, floor_db=-60.0):
    """A gate whose noise floor has settled, plus the time the warm-up used.

    Returns the next timestamp so callers keep the timeline contiguous: the
    gate measures silence in frames, and a jump in timestamps is not silence.
    """
    gate = VoicingGate(config, hop_ms=HOP_MS)
    n = int(config["voicing"]["noise_floor_window_s"] * 1000 / HOP_MS) + 20
    gate(trace(silence(n, rms=floor_db)))
    return gate, n * HOP_MS


def after_attack(config, gate, specs, start_ms):
    """Feed a steady condition and return the frames past the attack skip.

    Every onset is suppressed for attack_skip_ms (Req 7.5), so a threshold has
    to be judged on a frame that is no longer inside that window.
    """
    skip = int(config["voicing"]["attack_skip_ms"] / HOP_MS)
    frames = trace(specs * (skip + 5), start_ms=start_ms)
    gate(frames)
    return frames[skip + 1:]


# ---- thresholds --------------------------------------------------------

@pytest.mark.parametrize("f0, expected", [(64.9, False), (65.0, True), (65.1, True)])
def test_f0_lower_bound(config, f0, expected):
    gate, t = warmed_gate(config)
    frames = after_attack(config, gate, [(f0, 1.0, -20.0)], t)
    assert frames[0].voiced is expected


@pytest.mark.parametrize("conf, expected", [(0.49, False), (0.5, True)])
def test_confidence_threshold(config, conf, expected):
    gate, t = warmed_gate(config)
    frames = after_attack(config, gate, [(220.0, conf, -20.0)], t)
    assert frames[0].voiced is expected


@pytest.mark.parametrize("rms, expected", [(-45.1, False), (-45.0, True)])
def test_snr_threshold(config, rms, expected):
    """Floor sits at -60 dB, min_snr_db is 15, so -45 is exactly the edge."""
    gate, t = warmed_gate(config, floor_db=-60.0)
    frames = after_attack(config, gate, [(220.0, 1.0, rms)], t)
    assert frames[0].voiced is expected


# ---- attack skip (Req 7.5) ---------------------------------------------

def test_attack_skip_follows_sound_not_notes(config):
    gate, t = warmed_gate(config)
    skip_frames = int(config["voicing"]["attack_skip_ms"] / HOP_MS)
    frames = trace([(440.0, 0.95, -20.0)] * 20, start_ms=t)
    gate(frames)
    assert all(f.voiced is False for f in frames[:skip_frames])
    assert all(f.voiced is True for f in frames[skip_frames:])


def test_no_second_attack_skip_inside_continuous_sound(config):
    """The skip belongs to the onset of sound; it must not fire mid-phrase."""
    gate, t = warmed_gate(config)
    frames = trace([(440.0, 0.95, -20.0)] * 100, start_ms=t)
    gate(frames)
    tail = frames[20:]
    assert all(f.voiced is True for f in tail)


# ---- Req 20.1 ----------------------------------------------------------

@pytest.mark.parametrize("spec", [
    (0.0, 1.0, -20.0),      # no pitch
    (1300.0, 1.0, -20.0),   # above f0_max
    (55.0, 1.0, -20.0),     # below f0_min
    (440.0, 0.1, -20.0),    # low confidence
    (440.0, 1.0, -59.0),    # below the SNR floor
])
def test_gate_never_destroys_the_raw_estimate(config, spec):
    """Req 20.1 keeps the raw trace so a better gate can re-score it later."""
    gate, t = warmed_gate(config)
    frames = trace([spec], start_ms=t)
    gate(frames)
    assert frames[0].voiced is False
    assert frames[0].f0_hz == pytest.approx(spec[0])
    assert frames[0].confidence == pytest.approx(spec[1])
    assert frames[0].rms_db == pytest.approx(spec[2])


# ---- determinism (Req 22.1) --------------------------------------------

def test_block_boundaries_do_not_change_the_verdict(config):
    """The same audio must score the same however the stream was chopped up."""
    specs = silence(400) + [(440.0, 0.9, -20.0)] * 60 + silence(40) + \
            [(220.0, 0.8, -25.0)] * 60
    whole = trace(specs)
    VoicingGate(config, hop_ms=HOP_MS)(whole)

    again = trace(specs)
    gate = VoicingGate(config, hop_ms=HOP_MS)
    index = 0
    for size in itertools.cycle((7, 13, 1, 64, 5)):   # deliberately uneven
        if index >= len(again):
            break
        gate(again[index:index + size])
        index += size

    assert [f.voiced for f in again] == [f.voiced for f in whole]


# ---- octave correction --------------------------------------------------

def voiced_trace(freqs, start_ms=0.0):
    frames = trace([(f, 0.95, -20.0) for f in freqs], start_ms=start_ms)
    for f in frames:
        f.voiced = True
    return frames


def test_steady_pitch_is_left_alone(config):
    frames = voiced_trace([220.0] * 60)
    assert np.allclose(OctaveCorrector(config).correct(frames), 220.0, atol=0.5)


def test_single_frame_slip_is_repaired(config):
    freqs = [220.0] * 30 + [440.0] + [220.0] * 30
    out = OctaveCorrector(config).correct(voiced_trace(freqs))
    assert out[30] == pytest.approx(220.0, abs=1.0)


@pytest.mark.parametrize("run, repaired", [(1, True), (6, True), (7, False), (20, False)])
def test_slip_length_boundary_matches_the_configured_limit(config, run, repaired):
    """Exactly the boundary in max_jump_duration_ms, from both sides.

    A tracker artefact is brief; a real octave leap by the singer is not. The
    limit is only meaningful if a run just under it is repaired and a run just
    over it is not -- checking one side alone passes for a corrector that
    repairs everything, and the other for one that repairs nothing.
    """
    limit_frames = int(config["octave"]["max_jump_duration_ms"] / HOP_MS)
    assert run != limit_frames + 0.5   # guard against a config that breaks the split
    freqs = [220.0] * 25 + [440.0] * run + [220.0] * 25
    out = OctaveCorrector(config).correct(voiced_trace(freqs))
    slipped = out[25 : 25 + run]
    if repaired:
        assert all(v == pytest.approx(220.0, abs=1.0) for v in slipped)
    else:
        assert all(v == pytest.approx(440.0, abs=1.0) for v in slipped)


def test_reference_window_outvotes_the_slip(config):
    """The neighbourhood must be wider than the longest repairable run.

    If it is not, the median inside a run follows the slip, the run stops
    looking like one, and max_jump_duration_ms silently means nothing.
    """
    corrector = OctaveCorrector(config)
    longest = int(np.ceil(corrector.max_jump_ms / HOP_MS))
    freqs = [220.0] * 25 + [440.0] * longest + [220.0] * 25
    out = corrector.correct(voiced_trace(freqs))
    assert out[25 + longest // 2] == pytest.approx(220.0, abs=1.0)


def test_correction_does_not_touch_the_frames(config):
    frames = voiced_trace([220.0] * 30 + [440.0] + [220.0] * 30)
    OctaveCorrector(config).correct(frames)
    assert frames[30].f0_hz == pytest.approx(440.0)


# ---- causality (Req 8.5) ------------------------------------------------

def test_streaming_corrector_never_answers_before_it_can(config):
    """Causality, stated as a property that a peeking implementation fails.

    A frame's verdict may only be emitted once the frames it depends on have
    been pushed. An implementation that quietly reads ahead would emit sooner
    and trip this.
    """
    streaming = StreamingOctaveCorrector(config)
    lookahead = streaming.delay_frames

    # A step to a pitch seven semitones away: outside the octave band, so the
    # corrector leaves every frame alone and the raw values survive as markers
    # of which frame each verdict belongs to. An octave-sized marker would be
    # repaired near the edges and could mask a one-frame shift.
    step_at = 30
    freqs = [220.0] * step_at + [330.0] * 30

    live: list[float] = []
    for i, frame in enumerate(voiced_trace(freqs)):
        for value in streaming.push(frame):
            index = len(live)
            live.append(value)
            assert index + lookahead <= i, (
                f"verdict for frame {index} came after only {i + 1} frames; "
                f"it depends on frame {index + lookahead}, which is not in yet"
            )
    live.extend(streaming.flush())

    # Alignment, not just count: a corrector that emits early would also shift
    # every verdict, and the repaired frame would land at the wrong index.
    assert len(live) == len(freqs)
    assert live[step_at - 1] == pytest.approx(220.0, abs=1.0), "verdicts shifted"
    assert live[step_at] == pytest.approx(330.0, abs=1.0), "verdicts shifted"


def test_streaming_matches_offline_on_short_slips(config):
    freqs = [220.0] * 30 + [440.0] + [220.0] * 30
    frames = voiced_trace(freqs)
    offline = OctaveCorrector(config).correct(frames)

    streaming = StreamingOctaveCorrector(config)
    live: list[float] = []
    for frame in voiced_trace(freqs):
        live.extend(streaming.push(frame))
    live.extend(streaming.flush())

    assert len(live) == len(offline)
    lookahead = streaming.delay_frames
    for i in range(lookahead, len(offline) - lookahead):
        assert live[i] == pytest.approx(offline[i], abs=1e-6), f"diverged at {i}"


def test_streaming_leaves_long_slips_to_the_offline_pass(config):
    """A bounded lookahead cannot measure a run longer than it can see.

    This asymmetry is deliberate and bounded; the offline pass repairs more.
    """
    freqs = [220.0] * 30 + [440.0] * 5 + [220.0] * 30
    streaming = StreamingOctaveCorrector(config)
    live: list[float] = []
    for frame in voiced_trace(freqs):
        live.extend(streaming.push(frame))
    live.extend(streaming.flush())
    assert live[32] == pytest.approx(440.0, abs=1.0)


# ---- Req 6.10 -----------------------------------------------------------

def test_gate_is_identical_across_backends(config):
    """Two backends producing the same numbers must produce the same verdicts."""
    specs = silence(400) + [
        (64.9, 1.0, -20.0), (65.0, 1.0, -20.0), (440.0, 0.49, -20.0),
        (440.0, 0.5, -20.0), (440.0, 1.0, -46.0), (1300.0, 1.0, -20.0),
    ]
    a, b = trace(specs), trace(specs)
    VoicingGate(config, hop_ms=HOP_MS)(a)
    VoicingGate(config, hop_ms=HOP_MS)(b)
    assert [f.voiced for f in a] == [f.voiced for f in b]


# ---- the noise floor at start-up ---------------------------------------

def test_startup_floor_ignores_the_frames_it_has_so_far(config):
    """Before the window has filled there is no percentile worth taking.

    A song that opens loudly would otherwise set the floor from its own first
    frames, and the gate would spend the opening phrase deaf.
    """
    gate = VoicingGate(config, hop_ms=HOP_MS)
    loud = trace([(440.0, 0.95, -12.0)] * 20)
    gate(loud)
    assert gate.noise_floor_db == pytest.approx(
        config["voicing"]["startup_threshold_db"]
    )
    # And the singing is heard rather than swallowed by a floor made of itself.
    skip = int(config["voicing"]["attack_skip_ms"] / HOP_MS)
    assert any(f.voiced for f in loud[skip + 1 :])


def test_sustained_loud_tone_never_raises_the_floor(config):
    """A held note must not deafen the gate to itself.

    The floor estimates the BACKGROUND, so voiced frames must not feed
    it: on a constant tone the old code let the 3 s percentile catch up
    with the tone level, and from ~3 s every frame failed the 15 dB SNR
    check (live line and score both went to zero on a flat 10 s tone).
    """
    gate, t = warmed_gate(config, floor_db=-60.0)
    frames = trace([(440.0, 0.95, -12.0)] * 600, start_ms=t)
    gate(frames)
    skip = int(config["voicing"]["attack_skip_ms"] / HOP_MS)
    assert all(f.voiced is True for f in frames[skip + 1 :]), (
        "sustained tone rejected mid-note — the floor learned the signal"
    )
    assert gate.noise_floor_db == pytest.approx(-60.0, abs=1.0)


def test_confidence_dip_mid_note_does_not_poison_the_floor(config):
    """A loud frame rejected for confidence is not background by level.

    Feeding every rejected frame would let a long tracker glitch fill
    the window with loud levels and lock out the notes that follow it.
    """
    gate, t = warmed_gate(config, floor_db=-60.0)
    glitch = trace([(440.0, 0.1, -12.0)] * 400, start_ms=t)
    gate(glitch)
    assert all(f.voiced is False for f in glitch)
    t2 = t + 400 * HOP_MS
    tail = trace([(440.0, 0.95, -12.0)] * 50, start_ms=t2)
    gate(tail)
    skip = int(config["voicing"]["attack_skip_ms"] / HOP_MS)
    assert all(f.voiced is True for f in tail[skip + 1 :])
    assert gate.noise_floor_db == pytest.approx(-60.0, abs=1.0)


def test_floor_settles_on_the_percentile_after_the_window_fills(config):
    gate = VoicingGate(config, hop_ms=HOP_MS)
    frames = int(config["voicing"]["noise_floor_window_s"] * 1000 / HOP_MS) + 10
    gate(trace(silence(frames, rms=-55.0)))
    assert gate.noise_floor_db == pytest.approx(-55.0, abs=0.5)


def test_floor_never_chases_digital_silence(config):
    """After true silence the percentile would drop onto quantisation noise."""
    gate = VoicingGate(config, hop_ms=HOP_MS)
    frames = int(config["voicing"]["noise_floor_window_s"] * 1000 / HOP_MS) + 10
    gate(trace(silence(frames, rms=-120.0)))
    assert gate.noise_floor_db == pytest.approx(
        config["voicing"]["noise_floor_min_db"]
    )
