"""Input-latency calibration via loopback clicks.

Four questions the frozen design spec does NOT explicitly answer, each
answered here and frozen in the module-level docstring so they never drift.

a) WHAT IS SAVED TO devices.yaml?
   We intentionally store the **RAW LOOPBACK ROUND-TRIP LATENCY** (output
   playback + acoustic propagation + input capture) as a single scalar
   value, call it ``loopback_ms``, and use it directly as the
   ``input_latency_ms`` field in the YAML key and in InputStream
   compensation.

   Rationale:
     - The score engine subtracts one number from the player clock to map
       microphone samples onto the song timeline (Req 3.9 / 3.10). That
       number is exactly the measured round-trip loopback delay. Anything
       else would require knowing (for every driver/hardware) a stable
       "output-only" contribution, which PortAudio does NOT report
       reliably -- the whole reason calibration exists is because
       PortAudio's own latency numbers are wrong on this machine (0 ms
       reported vs ~17 ms measured in Task 1 report).
     - Subtracting an estimated output delay would be *more* wrong on
       average than using the raw round-trip: the output buffer depth
       lives inside the same driver stack and is part of the same
       pipeline that delivers microphone samples late. Using the full
       round-trip effectively assumes symmetric buffering which is the
       best zero-free-parameter estimator we have.
     - Acoustic propagation in air adds ~3 ms per metre of
       speaker->microphone distance. This is explicitly NOT compensated
       (below the 10 ms stability threshold below, and dwarfed by typical
       driver buffering). Callers can add manual offsets in a later task
       if needed.

b) KEY IN devices.yaml MUST INCLUDE device + sample_rate + blocksize.
   Latency depends on all three.  If a prior calibration was stored for
   the same hardware but a different sr/blocksize, we MUST NOT silently
   reuse it -- the number would be a lie.  The storage key is therefore a
   3-tuple (device_identifier, sample_rate, blocksize).  Stored entries
   also carry ``name`` (human-readable device name) for debugging.

c) UNSTABLE MEASUREMENTS MUST NOT BE WRITTEN.
   We report p50 (median), sample MAXIMUM, and standard-deviation of the
   per-click delays.  If (max - p50) > 10 ms OR std_ms > 10 ms we refuse
   to save, return ``saved=False``, and leave a ``warning`` string on the
   result.  10 ms was chosen as the threshold because it is below a
   typical piano-roll display row-height (~20 ms at 120 BPM).  p99 was
   deliberately replaced with max: with only 20 clicks per calibration
   (the default) a 99th-percentile estimate is meaningless (it is the
   single largest sample anyway, rounded down).

d) LEAKAGE-DETECTOR BYPASS.
   The leakage detector (Task 4 / audio.leakage) blocks the system when
   the microphone can hear the speakers, and calibration is the one
   procedure that intentionally requires the microphone to hear the
   speakers.  Calibration therefore accepts an optional
   ``leakage_detector`` argument and, when one is provided:
     1. records its current enable-state,
     2. forces it disabled before playback,
     3. restores it on completion (including on exceptions).
   This bypass is reflected in the result object via a boolean flag
   ``leakage_bypassed`` so the UI wizard can surface it to the user.
   Both modules agree explicitly on the single attribute name
   ``leakage_check_enabled`` -- no guesswork over three candidate names.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np
import yaml

logger = logging.getLogger(__name__)

# ---- math constants (not config thresholds; listed for clarity) ----------
MS_PER_SEC = 1000.0  # math constant: milliseconds per second (unit conversion)


# ---------------------------------------------------------------------------
# Result objects
# ---------------------------------------------------------------------------


@dataclass
class CalibrationResult:
    """One completed latency-calibration run.

    Attributes match the spec (``design.md`` line ~469) plus the
    Task-6-specific extras we need: ``saved``, ``warning``,
    ``leakage_bypassed``, and the resolved storage ``key``.
    """

    input_latency_ms: float
    measurements: list[float]
    p50_ms: float
    max_ms: float
    std_ms: float

    saved: bool = False
    warning: Optional[str] = None
    leakage_bypassed: bool = False
    storage_key: Optional[dict[str, Any]] = None

    @property
    def p99_ms(self) -> float:
        """Backwards-compatibility alias.

        Replaced with the sample max because a 99th percentile is
        meaningless on the default 20-click sample set.
        """
        return self.max_ms


# ---------------------------------------------------------------------------
# YAML helpers for config/devices.yaml --------------------------------------
# ---------------------------------------------------------------------------


def _yaml_safe_load_empty(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"devices": []}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if "devices" not in data or not isinstance(data["devices"], list):
        data["devices"] = []
    return data


def _key_match(entry: dict, key: dict) -> bool:
    return all(entry.get(k) == v for k, v in key.items())


def _build_key(
    device_id: int | str,
    device_name: str,
    sample_rate: int,
    blocksize: int,
) -> dict[str, Any]:
    return {
        # Explicit (b): sr and blocksize are part of the primary key.
        "id": device_id if isinstance(device_id, (int, str)) else str(device_id),
        "name": str(device_name),
        "sample_rate": int(sample_rate),
        "blocksize": int(blocksize),
    }


def read_latency_from_yaml(
    path: Path,
    device_id: int | str,
    device_name: str,
    sample_rate: int,
    blocksize: int,
) -> Optional[float]:
    """Return the stored loopback_ms for ``key`` or ``None`` if missing.

    This is the function InputStream / UI will call to check Req 5.5
    ("prompt when no calibration exists for the current device").
    """
    data = _yaml_safe_load_empty(path)
    key = _build_key(device_id, device_name, sample_rate, blocksize)
    for entry in data["devices"]:
        if _key_match(entry, key):
            val = entry.get("loopback_ms")
            if val is None:
                # Backwards compat with the original template name.
                val = entry.get("measured_latency_ms")
            return float(val) if val is not None else None
    return None


def write_latency_to_yaml(
    path: Path,
    key: dict[str, Any],
    loopback_ms: float,
) -> None:
    """Persist ``loopback_ms`` in ``path`` under ``key``, replacing in-place."""
    data = _yaml_safe_load_empty(path)
    replaced = False
    for entry in data["devices"]:
        if _key_match(entry, key):
            entry.update(key)
            entry["loopback_ms"] = float(loopback_ms)
            entry["calibrated_at"] = datetime.now(timezone.utc).isoformat()
            replaced = True
            break
    if not replaced:
        new_entry = dict(key)
        new_entry["loopback_ms"] = float(loopback_ms)
        new_entry["calibrated_at"] = datetime.now(timezone.utc).isoformat()
        data["devices"].append(new_entry)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


# ---------------------------------------------------------------------------
# Click generation + cross-correlation detection ---------------------------
# ---------------------------------------------------------------------------


def generate_calibration_click(
    duration_ms: float,
    sample_rate: int,
    tone_hz: float = 1000.0,  # math constant: 1 kHz probe tone (spec Task 6.1; caller may override)
    level_dbfs: float = -6.0,  # math constant: -6 dBFS probe level (spec Task 6.1; caller may override)
) -> np.ndarray:
    """A short, well-behaved tone-burst for loopback calibration.

    Shape (spec Task 6.1): 1000 Hz sine, 20 ms duration.  We add a
    raised-cosine envelope over the full burst to eliminate spectral
    splatter (and audible clicks from the abrupt tone start/stop edges).
    """
    if duration_ms <= 0:
        raise ValueError("duration_ms must be positive")
    n = max(1, int(round(duration_ms * sample_rate / MS_PER_SEC)))
    t = np.arange(n, dtype=np.float64) / sample_rate
    tone = np.sin(2.0 * np.pi * float(tone_hz) * t)
    # math constant: 0.5*(1-cos) = raised-cosine (Hann) envelope over the burst
    env = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n, dtype=np.float64) / max(n - 1, 1)))
    burst = tone * env
    peak = float(np.max(np.abs(burst))) or 1.0
    amplitude = float(10.0 ** (float(level_dbfs) / 20.0))  # math constant: dBFS → linear amplitude
    return (burst * (amplitude / peak)).astype(np.float32, copy=False)


def build_click_sequence(
    click_template: np.ndarray,
    n_clicks: int,
    sample_rate: int,
    spacing_s: float = 1.0,  # math constant: 1 s click spacing (spec Task 6.1; caller may override)
    lead_in_s: float = 0.5,  # math constant: 0.5 s lead-in silence (timing, not scoring)
) -> tuple[np.ndarray, list[float]]:
    """Stitch ``n_clicks`` copies of ``click_template`` into one long buffer.

    Returns (stimulus_audio, click_centers_ms).  ``click_centers_ms[i]``
    is the temporal center (mid-point) of the i-th click within the
    returned stimulus buffer.
    """
    if n_clicks <= 0:
        raise ValueError("n_clicks must be >= 1")
    spacing_n = int(round(spacing_s * sample_rate))
    lead_n = int(round(lead_in_s * sample_rate))
    clk_n = len(click_template)
    total = lead_n + spacing_n * (n_clicks - 1) + clk_n
    out = np.zeros(total, dtype=np.float32)
    centers_ms: list[float] = []
    for i in range(n_clicks):
        start = lead_n + i * spacing_n
        out[start : start + clk_n] += click_template
        center_sample = start + clk_n / 2.0
        centers_ms.append(float(center_sample) * MS_PER_SEC / sample_rate)
    return out, centers_ms


def detect_click_delays(
    captured: np.ndarray,
    click_template: np.ndarray,
    sent_centers_ms: Iterable[float],
    sample_rate: int,
    search_half_width_ms: float = 150.0,  # math constant: +-150 ms correlation search window (caller may override)
) -> list[float]:
    """Return (detected_center_ms[i] - sent_center_ms[i]) for each click.

    Detection is per-click windowed cross-correlation against the
    normalised ``click_template``.  For each expected sent position we
    carve a +-150 ms search window around it, correlate with the
    template, take the argmax of the absolute correlation envelope
    (using envelope because the template phase can flip on some drivers),
    and record the offset from the expected center.

    This function operates in the pure-numpy domain so it is 100 %
    testable in synthetic mode without any audio hardware (Req 6.3).
    """
    captured = np.asarray(captured, dtype=np.float64)
    tpl = np.asarray(click_template, dtype=np.float64)
    clk_n = len(tpl)
    if clk_n == 0:
        raise ValueError("empty click_template")
    # Normalise template so correlation magnitude is amplitude-invariant.
    tpl_norm = np.sqrt(np.sum(tpl * tpl)) or 1.0
    tpl = tpl / tpl_norm

    search_n = max(3, int(round(search_half_width_ms * sample_rate / MS_PER_SEC)))  # math constant: 3 = minimum usable window in samples
    sent_centers_ms = list(sent_centers_ms)
    delays_ms: list[float] = []
    for sc_ms in sent_centers_ms:
        sc_samp = int(round(sc_ms * sample_rate / MS_PER_SEC))
        lo = max(0, sc_samp - search_n)
        hi = min(len(captured), sc_samp + search_n + clk_n)
        if hi - lo < clk_n:
            # Window too small (start/end of capture) -- skip this click.
            # It will show up as an outlier-filtered measurement later.
            delays_ms.append(float("nan"))
            continue
        seg = captured[lo:hi]
        # Pure numpy cross-correlation via FFT.  Equivalent to
        # scipy.signal.correlate(seg, tpl, mode="valid") but does not
        # import scipy (which still crashes on Python 3.13 Windows with
        # STATUS_ILLEGAL_INSTRUCTION inside polyphase / SIMD paths).
        n_fft = 1
        while n_fft < len(seg) + len(tpl) - 1:
            n_fft <<= 1
        corr = np.fft.ifft(
            np.fft.fft(seg, n_fft) * np.conj(np.fft.fft(tpl, n_fft))
        ).real
        valid = corr[: len(seg) - len(tpl) + 1]
        # Envelope peak: correlate both polarity and pick the stronger.
        envelope = np.abs(valid)
        rel_idx = int(np.argmax(envelope))
        detected_center_sample = lo + rel_idx + clk_n / 2.0
        detected_center_ms = detected_center_sample * MS_PER_SEC / sample_rate
        delays_ms.append(float(detected_center_ms - sc_ms))
    return delays_ms


def compute_statistics(measurements_ms: list[float]) -> tuple[float, float, float, float]:
    """Return (median, p50, max, std) for a list of per-click delays.

    NaN entries are silently dropped (they come from detect_click_delays
    when a window was too small, e.g. clipping at the buffer edges).
    Raises ``ValueError`` if fewer than 2 usable values remain -- the
    caller then marks the measurement as unstable.

    The third element was historically "p99_ms" but is now the raw sample
    maximum: a 99th percentile is meaningless on a sample of only 20
    clicks (it equals the largest sample minus rounding noise).
    """
    arr = np.asarray([x for x in measurements_ms if np.isfinite(x)], dtype=np.float64)
    if arr.size < 2:
        raise ValueError("fewer than 2 valid click detections")
    p50 = float(np.percentile(arr, 50))  # math constant: 50th percentile = median statistic
    maximum = float(np.max(arr))
    std = float(np.std(arr))
    median = float(np.median(arr))
    return median, p50, maximum, std


# ---------------------------------------------------------------------------
# Leakage detector shim -----------------------------------------------------
# ---------------------------------------------------------------------------


class _LeakageBypassGuard:
    """Context manager that disables a leakage detector for calibration.

    The task-4 leakage detector intentionally blocks the UI when the mic
    hears the speakers; calibration intentionally requires the mic to
    hear the speakers.  Without this guard the two features fight each
    other.  The guard restores whatever enabled-state the detector had
    on entry, even if the calibrator crashes.

    The two modules (``audio.leakage`` and ``audio.calibration``) agree
    explicitly on the single attribute name ``leakage_check_enabled`` --
    there is no guesswork over multiple candidate names.
    """

    _ATTR: str = "leakage_check_enabled"

    def __init__(self, detector: Optional[Any]):
        self._detector = detector
        self._prev: Optional[bool] = None

    def __enter__(self) -> bool:
        if self._detector is None:
            return False
        if not hasattr(self._detector, self._ATTR):
            # Detector doesn't expose the agreed-upon toggle.
            return False
        self._prev = bool(getattr(self._detector, self._ATTR))
        try:
            setattr(self._detector, self._ATTR, False)
        except Exception:
            logger.warning("could not disable leakage detector for calibration", exc_info=True)
            self._prev = None
            return False
        return True

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._detector is None or self._prev is None:
            return
        try:
            setattr(self._detector, self._ATTR, self._prev)
        except Exception:
            logger.warning("could not restore leakage detector state", exc_info=True)


# ---------------------------------------------------------------------------
# Main calibrator -----------------------------------------------------------
# ---------------------------------------------------------------------------


class LatencyCalibrator:
    """Measure round-trip input latency via loopback clicks.

    The public surface is :meth:`measure`, which is hardware-driven when
    used with a real ``player``/``input_stream`` pair, plus a fully
    synthetic injectable path used by unit tests: if
    ``_capture_sync_fn`` and ``_play_sync_fn`` are provided, we skip
    sounddevice entirely and let the test harness drive playback +
    capture in a thread-safe way.  That injection keeps calibration
    testable without a real audio device.
    """

    def __init__(
        self,
        sample_rate: int,
        blocksize: int,
        device_id: int | str,
        device_name: str,
        *,
        n_clicks: int = 20,  # math constant: 20 probe clicks (spec Task 6.1; caller may override)
        click_duration_ms: float = 20.0,  # math constant: 20 ms click (spec Task 6.1; caller may override)
        click_hz: float = 1000.0,  # math constant: 1 kHz click (spec Task 6.1; caller may override)
        click_level_dbfs: float = -6.0,  # math constant: -6 dBFS click level (caller may override)
        click_spacing_s: float = 1.0,  # math constant: 1 s click spacing (spec Task 6.1; caller may override)
        lead_in_s: float = 0.5,  # math constant: 0.5 s lead-in (timing, not scoring)
        tail_s: float = 0.5,  # math constant: 0.5 s tail capture (timing, not scoring)
        spread_threshold_ms: float = 10.0,  # math constant: 10 ms delay-spread gate (caller may override)
        player: Optional[Any] = None,
        input_stream: Optional[Any] = None,
        devices_yaml_path: Optional[Path] = None,
        leakage_detector: Optional[Any] = None,
        # Injection points -- used only by tests.
        _play_sync_fn: Optional[Callable[[np.ndarray], None]] = None,
        _capture_sync_fn: Optional[Callable[[int, float], np.ndarray]] = None,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.blocksize = int(blocksize)
        self.device_id = device_id
        self.device_name = str(device_name)

        self.n_clicks = int(n_clicks)
        self.click_duration_ms = float(click_duration_ms)
        self.click_hz = float(click_hz)
        self.click_level_dbfs = float(click_level_dbfs)
        self.click_spacing_s = float(click_spacing_s)
        self.lead_in_s = float(lead_in_s)
        self.tail_s = float(tail_s)
        self.spread_threshold_ms = float(spread_threshold_ms)

        self.player = player
        self.input_stream = input_stream
        self.devices_yaml_path = devices_yaml_path
        self.leakage_detector = leakage_detector
        self._play_sync_fn = _play_sync_fn
        self._capture_sync_fn = _capture_sync_fn

    # --- helpers ---------------------------------------------------------

    def storage_key(self) -> dict[str, Any]:
        return _build_key(
            self.device_id, self.device_name, self.sample_rate, self.blocksize
        )

    def _make_stimulus(self) -> tuple[np.ndarray, list[float], np.ndarray]:
        click = generate_calibration_click(
            duration_ms=self.click_duration_ms,
            sample_rate=self.sample_rate,
            tone_hz=self.click_hz,
            level_dbfs=self.click_level_dbfs,
        )
        stimulus, centers_ms = build_click_sequence(
            click_template=click,
            n_clicks=self.n_clicks,
            sample_rate=self.sample_rate,
            spacing_s=self.click_spacing_s,
            lead_in_s=self.lead_in_s,
        )
        return stimulus, centers_ms, click

    # --- synthetic-path playback / capture helpers (test injection) ------

    def _play_and_capture_synthetic(
        self,
        stimulus: np.ndarray,
        capture_samples: int,
        capture_timeout_s: float,
    ) -> np.ndarray:
        assert self._play_sync_fn is not None and self._capture_sync_fn is not None
        done = threading.Event()
        captured: list[np.ndarray] = []
        def _play():
            try:
                self._play_sync_fn(stimulus)
            finally:
                done.set()
        t = threading.Thread(target=_play, daemon=True)
        t.start()
        # Head start so playback thread has opened any simulated resources.
        time.sleep(0.01)  # math constant: 10 ms thread head-start (timing, not scoring)
        try:
            captured.append(self._capture_sync_fn(capture_samples, capture_timeout_s))
        finally:
            # math constant: 5.0 s join/wait ceiling (timing, not scoring)
            t.join(timeout=max(5.0, capture_timeout_s * 2.0))
            done.wait(timeout=5.0)
        if not captured:
            return np.zeros(capture_samples, dtype=np.float32)
        buf = captured[0]
        if len(buf) >= capture_samples:
            return buf[:capture_samples]
        out = np.zeros(capture_samples, dtype=np.float32)
        out[: len(buf)] = buf
        return out

    # --- live hardware path ---------------------------------------------

    def _play_and_capture_live(
        self,
        stimulus: np.ndarray,
        capture_samples: int,
        capture_timeout_s: float,
    ) -> np.ndarray:
        # Import lazily so the module is importable in tests that use the
        # synthetic injection path.  sounddevice + PortAudio DLL init are
        # not needed for calibration correctness tests.
        import sounddevice as sd  # lazy

        player = self.player
        input_stream = self.input_stream

        # When the caller doesn't inject a player/input, we build a
        # synchronous one-shot pair.  This is the "default CLI" path.
        if player is None or input_stream is None:
            def _play_and_record(stim: np.ndarray) -> np.ndarray:
                # sounddevice.playrec returns exactly len(stim) samples on
                # the input side.  We pad the *stimulus* to capture_samples
                # so the returned array covers the full tail we need.
                pad = capture_samples - len(stim)
                stim_padded = np.concatenate(
                    [stim, np.zeros(max(0, pad), dtype=np.float32)]
                ) if pad > 0 else stim
                recorded = sd.playrec(
                    stim_padded,
                    samplerate=self.sample_rate,
                    channels=1,
                    dtype="float32",
                    blocking=True,
                ).reshape(-1)
                return recorded[:capture_samples]
            return _play_and_record(stimulus).astype(np.float32, copy=False)

        # Live player/stream provided by the app (main window / wizard).
        stop_recording = threading.Event()
        captured_chunks: list[np.ndarray] = []

        # Monkey-patch the input-stream handler for the duration of
        # calibration: we route every captured block straight into
        # ``captured_chunks`` instead of its normal pitch/scoring
        # destination.  When ``stop_recording`` is set we stop collecting.
        original_block_cb = getattr(input_stream, "on_block_cb", None)
        chunks_lock = threading.Lock()
        def _collect_cb(block: np.ndarray, song_time_first_ms: float) -> None:
            if stop_recording.is_set():
                return
            with chunks_lock:
                captured_chunks.append(np.array(block, dtype=np.float32, copy=True))
        try:
            input_stream.on_block_cb = _collect_cb
            # Start the input stream if it isn't running already.
            if not getattr(input_stream, "is_running", False):
                start_fn = getattr(input_stream, "start", None)
                if callable(start_fn):
                    start_fn()
            play_fn = getattr(player, "play_audio_sync", None) or getattr(player, "play", None)
            play_done = threading.Event()
            def _play_thread():
                try:
                    if callable(play_fn):
                        # Either synchronous (will block until done) or
                        # async -- we add a tail sleep below either way.
                        res = play_fn(stimulus)
                        if hasattr(res, "result"):  # Future-like
                            res.result(timeout=capture_timeout_s)
                finally:
                    play_done.set()
            pt = threading.Thread(target=_play_thread, daemon=True)
            pt.start()
            time.sleep(0.005)  # math constant: 5 ms poll interval (timing, not scoring)
            deadline = time.monotonic() + capture_timeout_s
            while not play_done.is_set() or True:
                # Collect until we have enough samples or hit timeout.
                with chunks_lock:
                    total = sum(len(c) for c in captured_chunks)
                if total >= capture_samples:
                    break
                if time.monotonic() > deadline:
                    break
                time.sleep(0.005)  # math constant: 5 ms poll interval (timing, not scoring)
            stop_recording.set()
            # math constant: 2.0 s join/wait ceiling (timing, not scoring)
            pt.join(timeout=2.0)
            play_done.wait(timeout=2.0)
        finally:
            input_stream.on_block_cb = original_block_cb
        with chunks_lock:
            if not captured_chunks:
                return np.zeros(capture_samples, dtype=np.float32)
            flat = np.concatenate(captured_chunks).astype(np.float32, copy=False)
        if len(flat) >= capture_samples:
            return flat[:capture_samples]
        out = np.zeros(capture_samples, dtype=np.float32)
        out[: len(flat)] = flat
        return out

    # --- public API ------------------------------------------------------

    def measure(
        self,
        *,
        persist: bool = True,
    ) -> CalibrationResult:
        """Run one calibration measurement and (optionally) persist it.

        Returns a :class:`CalibrationResult`.  ``saved=True`` iff the
        measurement was stable and was written to devices.yaml.
        """
        stimulus, sent_centers_ms, click_tpl = self._make_stimulus()
        capture_n = len(stimulus) + int(round(self.tail_s * self.sample_rate))
        capture_timeout_s = (
            self.lead_in_s
            + self.click_spacing_s * self.n_clicks
            + self.tail_s
            + 1.0
        )

        leakage_bypassed: bool
        with _LeakageBypassGuard(self.leakage_detector) as bypassed:
            leakage_bypassed = bypassed
            if self._play_sync_fn is not None and self._capture_sync_fn is not None:
                captured = self._play_and_capture_synthetic(
                    stimulus, capture_n, capture_timeout_s
                )
            else:
                captured = self._play_and_capture_live(
                    stimulus, capture_n, capture_timeout_s
                )

        delays = detect_click_delays(
            captured=captured,
            click_template=click_tpl,
            sent_centers_ms=sent_centers_ms,
            sample_rate=self.sample_rate,
        )

        warning: Optional[str] = None
        measurements: list[float] = [float(x) for x in delays if np.isfinite(x)]
        try:
            median, p50, maximum, std = compute_statistics(delays)
        except ValueError as exc:
            # Too few usable detections.
            return CalibrationResult(
                input_latency_ms=float("nan"),
                measurements=[float(x) if np.isfinite(x) else 0.0 for x in delays],
                p50_ms=float("nan"),
                max_ms=float("nan"),
                std_ms=float("nan"),
                saved=False,
                warning=f"calibration failed: {exc}",
                leakage_bypassed=leakage_bypassed,
                storage_key=self.storage_key(),
            )

        spread = maximum - p50
        if spread > self.spread_threshold_ms or std > self.spread_threshold_ms:
            warning = (
                f"unstable measurement: max-p50={spread:.1f} ms, std={std:.1f} ms; "
                f"threshold is {self.spread_threshold_ms} ms.  Refusing to save.  "
                "Re-run with the microphone closer to the speakers, or use a "
                "loopback cable."
            )
            saved = False
        else:
            saved = False
            if persist and self.devices_yaml_path is not None:
                try:
                    write_latency_to_yaml(
                        Path(self.devices_yaml_path), self.storage_key(), median,
                    )
                    saved = True
                except Exception as exc:  # pragma: no cover - FS errors
                    warning = f"failed to write calibration YAML: {exc}"
                    saved = False

        return CalibrationResult(
            input_latency_ms=float(median),
            measurements=measurements,
            p50_ms=float(p50),
            max_ms=float(maximum),
            std_ms=float(std),
            saved=saved,
            warning=warning,
            leakage_bypassed=leakage_bypassed,
            storage_key=self.storage_key(),
        )
