# Task 1: Project Scaffold and Configuration Infrastructure

## Completed Items

- ✅ Project structure created: singer/ with subpackages (chart/, audio/, pitch/, scoring/, storage/, ui/, config/)
- ✅ __init__.py files created in all subpackages
- ✅ pyproject.toml created with all dependencies
- ✅ config/default.yaml created with all parameters from design
- ✅ config/devices.yaml template created
- ✅ pytest configuration set up with property-based test markers
- ✅ .gitignore created for __pycache__, *.pyc, .pytest_cache, .venv/, *.npz
- ✅ Git repository initialized
- ✅ Python 3.13 venv created and activated
- ✅ singer/config/store.py implemented with ConfigStore class
- ✅ Module import verified: singer.config.store imports successfully

## Files Created

- C:\Users\Lord\Projects\Singer\.gitignore
- C:\Users\Lord\Projects\Singer\pyproject.toml
- C:\Users\Lord\Projects\Singer\config\default.yaml
- C:\Users\Lord\Projects\Singer\config\devices.yaml
- C:\Users\Lord\Projects\Singer\singer\config\store.py
- C:\Users\Lord\Projects\Singer\singer\__init__.py (and all subpackage __init__.py files)

## Python Environment

- Python version: **3.13.0**
- venv location: `.venv`
- Activation: `.\.venv\Scripts\Activate.ps1`

## Dependencies Installed

✅ **Core dependencies:**
- numpy 2.5.2
- scipy 1.18.1
- PySide6 6.11.2
- sounddevice 0.5.6
- soundfile 0.14.0
- librosa 1.0.0 (with numba 0.67.0)
- onnxruntime 1.29.0
- pyyaml 6.0.3

✅ **Dev dependencies:**
- pytest 9.1.1
- hypothesis 6.167.1

❌ **Optional benchmark dependency:**
- aubio 0.4.9 — Not installed (requires pkg-config + libaubio compilation on Windows)

## Pytest Output

```
============================= test session starts =============================
platform win32 -- Python 3.13.0, pytest-9.1.1, pluggy-1.6.0
rootdir: C:\Users\Lord\Projects\Singer
configfile: pyproject.toml
testpaths: tests
plugins: hypothesis-6.167.1
collected 0 items

============================ no tests ran in 0.54s ============================
```

## Spec Changes Applied

### Backend Change: aubio → swiftf0_onnx

Aubio could not be installed on Python 3.13/Windows due to:
- Missing pkg-config (not available on Windows without manual setup)
- Missing libaubio system library
- UnicodeDecodeError during C header parsing by MSVC compiler

**Approved spec changes (commit 85e16c6):**

1. **Req 25.1:** Python version restricted to 3.11–3.13 (3.13 verified)
2. **Req 25.6:** swiftf0_onnx is now the default real-time backend; aubio is optional benchmark-only backend
3. **Req 6.4:** Backend implementations updated: swiftf0_onnx, librosa_yin, librosa_pyin, rmvpe_onnx, aubio_yinfft (when installed)
4. **Req 6.11 (NEW):** librosa_yin added as fallback when swiftf0_onnx model unavailable
5. **config/default.yaml:** `backend: swiftf0_onnx`, `fallback_backend: librosa_yin`
6. **pyproject.toml:** aubio moved to `[project.optional-dependencies] benchmark`
7. **tasks.md 8.3:** Benchmark suite skips missing backends without aborting

## LATENCY BUDGET RISK ⚠️

**Critical risk identified:** Req 26 latency budget assumptions are NO LONGER VALIDATED.

The specification's latency budget was designed around aubio's C-based YIN implementation:
- **Pitch analysis window:** 20–30 ms (Req 26)
- **Inference time:** < 5 ms (Req 26)

**Changed implementation:**
- **New backend:** swiftf0_onnx (ONNX inference instead of native C)
- **Unknown context_ms:** SwiftF0 has its own analysis window size
- **Unknown inference latency:** ONNX runtime per-frame cost not measured

**Impact:**
- The 20–30 ms pitch window assumption may not hold for SwiftF0
- The < 5 ms inference budget may not hold for ONNX runtime on CPU
- Total system latency (Req 26: < 100 ms) cannot be confirmed until measured

**Mitigation plan:**
- This risk is documented in this task report
- **Task 17.1** (latency profiling) MUST measure actual SwiftF0 latency
- If measurements exceed Req 26 budget, either:
  1. Optimize ONNX inference (use ONNX Runtime optimizations, quantization)
  2. Switch to librosa_yin fallback (pure NumPy, faster but less accurate)
  3. Revise Req 26 latency budget with user approval

**Action required:** Validate latency on Task 17.1 before declaring Req 26 satisfied.

## Decisions Made

1. **Python version:** 3.13.0 selected (all dependencies except aubio install successfully)
2. **aubio handling:** Moved to optional `[project.optional-dependencies] benchmark` group
3. **Default pitch backend:** swiftf0_onnx (Req 25.6 updated with user approval)
4. **Fallback backend:** librosa_yin (no model download required, Req 6.11 added)
5. **Version constraint:** requires-python = ">=3.11,<3.14" (upper bound added for stack stability)

## Git Commit

- Commit hash: **85e16c6**
- Message: "spec: replace aubio with swiftf0_onnx as default realtime backend"
- Files changed:
  - .kiro/specs/singer-mvp-engine/requirements.md
  - .kiro/specs/singer-mvp-engine/tasks.md
  - pyproject.toml
  - config/default.yaml

## Next Steps

- Task 2.1: Implement chart/model.py (Note, Phrase, Chart dataclasses)
- Task 2.2: Implement chart/ultrastar.py (UltraStar parser)