from .base import PitchBackend, PitchFrame
from .backend_yin import YinBackend
from .postprocess import OctaveCorrector, VoicingGate

__all__ = [
    "PitchFrame",
    "PitchBackend",
    "YinBackend",
    "VoicingGate",
    "OctaveCorrector",
]

# ---------------------------------------------------------------------------
# NOTE: BenchmarkRunner / Swiftf0OnnxBackend / make_all_backends / ... are
# intentionally NOT re-exported at package level.  They pull ONNX / large
# optional deps and can break import-time on machines without them, or
# introduce import cycles (benchmark needs postprocess → base → tests).
#
# Users who need them MUST import explicitly:
#     from singer.pitch.benchmark import BenchmarkRunner
#     from singer.pitch.backend_extra import make_all_backends
# ---------------------------------------------------------------------------