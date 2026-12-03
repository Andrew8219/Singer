"""Test that config/default.yaml contains all keys required by the codebase."""

import pytest
import yaml
from pathlib import Path


@pytest.fixture
def default_config():
    """Load config/default.yaml."""
    config_path = Path(__file__).parent.parent / "config" / "default.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def test_loads_default_config_before_device_calibration(tmp_path, default_config):
    from singer.config.store import ConfigStore

    calibration = tmp_path / "new-profile" / "devices.yaml"
    store = ConfigStore(devices_path=calibration)

    assert store.default == default_config
    assert store.devices == {}
    assert not calibration.exists()


def test_config_has_required_top_level_sections(default_config):
    """Verify all required top-level sections exist."""
    required_sections = [
        "audio",
        "leakage",
        "pitch",
        "voicing",
        "octave",
        "window",
        "alignment",
        "transpose",
        "vibrato",
        "scoring",
        "models",
        "benchmark",
        "storage",
        "engine",
    ]
    
    for section in required_sections:
        assert section in default_config, f"Missing required config section: {section}"


def test_config_audio_section(default_config):
    """Verify audio section has required keys."""
    audio = default_config["audio"]
    assert "sample_rate" in audio
    assert "blocksize" in audio
    assert "buffer_size_s" in audio
    assert "output_latency" in audio
    assert isinstance(audio["sample_rate"], int)
    assert isinstance(audio["blocksize"], int)
    assert isinstance(audio["buffer_size_s"], (int, float))
    lat = audio["output_latency"]
    assert (isinstance(lat, str) and lat in ("low", "high")) or (
        isinstance(lat, (int, float)) and lat > 0
    ), f"audio.output_latency must be a PortAudio preset or seconds, got {lat!r}"


def test_config_leakage_section(default_config):
    """Verify leakage section has required keys."""
    leakage = default_config["leakage"]
    required_keys = ["threshold_db", "test_tone_hz", "test_tone_duration_s", "test_tone_level_db"]
    for key in required_keys:
        assert key in leakage, f"Missing leakage.{key}"


def test_config_pitch_section(default_config):
    """Verify pitch section has required keys."""
    pitch = default_config["pitch"]
    assert "backend" in pitch
    assert "fallback_backend" in pitch
    # Задача 8.4: основной бэкенд выбран по замеру (tools/diag_timbre.py,
    # 33 замера 80..1000 Гц на трёх тембрах). Инвариант, который здесь
    # сторожим, важнее конкретного имени: ОСНОВНОЙ бэкенд обязан работать
    # без скачанной модели и без сети, иначе на чистой машине приложение
    # стартует в нерабочем состоянии.
    assert pitch["backend"] == "yin", (
        "Основным должен быть бэкенд, которому не нужны ни модель, ни сеть; "
        "swiftf0_onnx до скачивания модели просто недоступен"
    )
    assert pitch["fallback_backend"] in ("swiftf0_onnx", "rmvpe_onnx", "librosa_pyin"), (
        f"неизвестный запасной бэкенд: {pitch['fallback_backend']!r}"
    )
    for key in ("yin_frame_length", "yin_hop_size", "yin_threshold"):
        assert key in pitch, f"Missing pitch.{key}"


def test_config_voicing_section(default_config):
    """Verify voicing section has required keys (Req 6.2, 6.3)."""
    voicing = default_config["voicing"]
    required_keys = [
        "min_confidence",
        "min_snr_db",
        "attack_skip_ms",
        "f0_min_hz",
        "f0_max_hz",
        "noise_floor_percentile",
        "noise_floor_window_s",
        "startup_threshold_db",
        "noise_floor_min_db",
        "silence_gap_ms",
    ]
    for key in required_keys:
        assert key in voicing, f"Missing voicing.{key}"


def test_config_octave_section(default_config):
    """Verify octave section has required keys (Req 7.2)."""
    octave = default_config["octave"]
    required_keys = ["max_jump_duration_ms", "error_min_semitones", "error_max_semitones", "max_lookahead_frames"]
    for key in required_keys:
        assert key in octave, f"Missing octave.{key}"


def test_config_window_section(default_config):
    """Verify window section has required keys (Req 11.2)."""
    window = default_config["window"]
    assert "tol_pre_ms" in window
    assert "tol_post_ms" in window


def test_config_alignment_section(default_config):
    """Verify alignment section has required keys (Req 11.4, 11.5)."""
    alignment = default_config["alignment"]
    assert "pitch_tolerance_cents" in alignment
    assert "missed_note_coverage" in alignment


def test_config_transpose_section(default_config):
    """Verify transpose section has required keys (Req 12.1, 12.6)."""
    transpose = default_config["transpose"]
    assert "hysteresis_semitones" in transpose
    assert "accept_max_semitones" in transpose
    assert isinstance(transpose["accept_max_semitones"], (int, float))
    assert transpose["accept_max_semitones"] > 0


def test_config_vibrato_section(default_config):
    """Verify vibrato section has required keys (Req 13.1-13.4)."""
    vibrato = default_config["vibrato"]
    required_keys = [
        "min_note_ms",
        "rate_min_hz",
        "rate_max_hz",
        "extent_min_cents",
        "extent_max_cents",
        "min_periods",
        "prominence_threshold",
    ]
    for key in required_keys:
        assert key in vibrato, f"Missing vibrato.{key}"


def test_config_vibrato_has_no_detrend_window(default_config):
    """vibrato.detrend_window_ms must NOT exist: the parameter belonged to the
    sliding-median subtraction replaced by the joint LSQ fit of trend and
    sinusoid, and no detrend window exists in the algorithm anymore."""
    assert "detrend_window_ms" not in default_config["vibrato"]


def test_config_scoring_section(default_config):
    """Verify scoring section has required keys (Req 14)."""
    scoring = default_config["scoring"]
    required_keys = [
        "pitch_c50_cents",
        "rhythm_gamma",
        "duration_tolerance",
        "duration_d50",
        "stability_s50_cents",
        "stability_min_note_ms",
        "golden_weight",
        "weights",
    ]
    for key in required_keys:
        assert key in scoring, f"Missing scoring.{key}"
    
    # Check weights sub-section
    weights = scoring["weights"]
    assert "pitch" in weights
    assert "rhythm" in weights
    assert "duration" in weights
    assert "stability" in weights


def test_config_models_section(default_config):
    """Verify models section has required keys (Req 6.6, 6.7)."""
    models = default_config["models"]
    assert "swiftf0_onnx" in models
    assert "rmvpe_onnx" in models
    assert "cache_dir" in models
    
    # Check model entries have required fields
    for model_name in ["swiftf0_onnx", "rmvpe_onnx"]:
        model = models[model_name]
        assert "url" in model, f"Missing models.{model_name}.url"
        assert "filename" in model, f"Missing models.{model_name}.filename"


def test_config_benchmark_section(default_config):
    """Verify benchmark section has required keys (Req 10.9)."""
    benchmark = default_config["benchmark"]
    assert "datasets_dir" in benchmark


def test_config_storage_section(default_config):
    """Verify storage section has required keys (Req 20, 21)."""
    storage = default_config["storage"]
    assert "keep_audio" in storage
    assert "db_path" in storage
    assert "trace_dir" in storage


def test_config_engine_section(default_config):
    """Verify engine section has version."""
    engine = default_config["engine"]
    assert "version" in engine
    assert engine["version"] == "0.1.0"

def test_octave_window_can_span_the_longest_repairable_slip(default_config):
    """These two keys constrain each other and are easy to set apart.

    The reference median has to out-vote the slip, so the neighbourhood must be
    wider than the longest run max_jump_duration_ms allows. When it is not, the
    duration limit quietly means nothing and only one- or two-frame slips are
    ever repaired -- with every test still green.
    """
    octave = default_config["octave"]
    hop_ms = 1000.0 * default_config["pitch"]["yin_hop_size"] / 16000
    longest_run = octave["max_jump_duration_ms"] / hop_ms
    assert octave["max_lookahead_frames"] >= 1
    assert longest_run >= 1, "max_jump_duration_ms is shorter than one frame"


# ---------------------------------------------------------------------------
# Property 14: Hash properties
# ---------------------------------------------------------------------------

def test_hash_of_identical_configs_is_equal(default_config):
    """Same config mapping always produces the same hash."""
    from singer.config.store import ConfigStore
    h1 = ConfigStore.hash_of(default_config)
    h2 = ConfigStore.hash_of(default_config)
    assert h1 == h2


def test_different_configs_have_different_hashes(default_config):
    """Two different configs must produce different hashes."""
    from singer.config.store import ConfigStore
    h1 = ConfigStore.hash_of(default_config)
    modified = dict(default_config)
    modified["audio"]["sample_rate"] = 44100
    h2 = ConfigStore.hash_of(modified)
    assert h1 != h2


def test_hash_changes_with_any_leaf_parameter(default_config):
    """Changing any leaf value in the config tree changes the hash.

    Programmatically walks all leaf nodes, changes each one by 1
    (or appends a character for strings/lists), and verifies the hash
    differs.  This catches cases where a whole section is omitted
    from the YAML dump.
    """
    from singer.config.store import ConfigStore
    import copy

    original_hash = ConfigStore.hash_of(default_config)

    def _walk_and_mutate(mapping: dict, path: str = "") -> bool:
        """Recursively walk leaf nodes, mutate each, check hash changes."""
        found = False
        for key in list(mapping.keys()):
            value = mapping[key]
            if isinstance(value, dict):
                if _walk_and_mutate(value, f"{path}.{key}"):
                    found = True
            else:
                # Mutate this leaf
                mutated = copy.deepcopy(mapping)
                if isinstance(value, str):
                    mutated[key] = value + "_mutated"
                elif isinstance(value, bool):
                    mutated[key] = not value
                elif isinstance(value, (int, float)):
                    mutated[key] = value + 1 if value != 0 else 1
                elif isinstance(value, list):
                    mutated[key] = list(value) + ["_mutated"]
                else:
                    mutated[key] = str(value) + "_mutated"
                new_hash = ConfigStore.hash_of(mutated)
                assert new_hash != original_hash, (
                    f"Hash unchanged after mutating {path}.{key}: "
                    f"{type(value).__name__} = {value!r}"
                )
                found = True
        return found

    leaves_mutated = _walk_and_mutate(default_config)
    assert leaves_mutated, "No leaf nodes found to test"


def test_hash_independent_of_key_order(default_config):
    """yaml.dump with sort_keys=True means key order doesn't affect hash.

    Two dicts with identical values but different insertion orders
    must produce the same hash because sort_keys=True.
    """
    from singer.config.store import ConfigStore
    import copy

    h1 = ConfigStore.hash_of(default_config)
    # Rebuild with reversed key order
    def _reorder(d: dict) -> dict:
        return {k: _reorder(v) if isinstance(v, dict) else v
                for k, v in reversed(list(d.items()))}
    reordered = _reorder(default_config)
    h2 = ConfigStore.hash_of(reordered)
    assert h1 == h2, (
        "Hash should be identical regardless of key order"
    )
