"""Corpus validation test for UltraStar parser (Req 1.22)."""

import logging
from collections import defaultdict
from pathlib import Path

import pytest

from singer.chart.ultrastar import UltraStarParser, RelativeModeUnsupported, EncodingError


def test_corpus_validation():
    """
    Validate parser against real UltraStar charts corpus (Req 1.22).

    The corpus (tests/fixtures/charts/, 440+ community charts) holds
    third-party song lyrics, so it is not in the repository; put the charts
    there locally to run this test — without them it is skipped.
    
    Requirements:
    - Parse ≥50 real community charts without unhandled exceptions
    - Report all non-fatal issues (warnings)
    - Log files that fail to parse with reason
    """
    corpus_dir = Path(__file__).parent / "fixtures" / "charts"
    chart_files = list(corpus_dir.glob("*.txt"))
    
    if len(chart_files) < 50:
        pytest.skip(f"Corpus has only {len(chart_files)} files, need ≥50")
    
    print(f"\n=== Corpus Validation: {len(chart_files)} files ===\n")
    
    successful = []
    failed = []
    warnings_by_type = defaultdict(list)
    
    # Capture warnings
    log_capture = LogCapture()
    logging.getLogger('singer.chart.ultrastar').addHandler(log_capture)
    logging.getLogger('singer.chart.ultrastar').setLevel(logging.WARNING)
    
    for chart_file in chart_files:
        try:
            chart = UltraStarParser.parse(chart_file)
            successful.append(chart_file.name)
        except RelativeModeUnsupported as e:
            failed.append((chart_file.name, f"RELATIVE mode: {e}"))
        except EncodingError as e:
            failed.append((chart_file.name, f"Encoding error: {e}"))
        except ValueError as e:
            failed.append((chart_file.name, f"Validation error: {e}"))
        except Exception as e:
            failed.append((chart_file.name, f"Unhandled exception: {type(e).__name__}: {e}"))
    
    # Process warnings
    for record in log_capture.records:
        msg = record.getMessage()
        # Extract warning type
        if "tempo maps" in msg:
            warning_type = "Multiple BPM headers"
        elif "Multiplayer" in msg or "P2" in msg or "P3" in msg:
            warning_type = "Multiplayer notes"
        elif "Malformed note line" in msg:
            warning_type = "Malformed note"
        else:
            warning_type = "Other"
        warnings_by_type[warning_type].append(msg)
    
    # Report (ASCII only: cp1251 Windows console cannot encode emoji).
    print(f"OK parsed: {len(successful)}/{len(chart_files)} files")
    print(f"FAIL to parse: {len(failed)}/{len(chart_files)} files\n")

    if warnings_by_type:
        print("Warnings by type:")
        for warning_type, msgs in sorted(warnings_by_type.items()):
            print(f"  {warning_type}: {len(msgs)} occurrences")
            # Show first 3 examples
            for msg in msgs[:3]:
                print(f"    - {msg}")
            if len(msgs) > 3:
                print(f"    ... and {len(msgs) - 3} more")
        print()
    
    if failed:
        print("Failed files:")
        for filename, reason in failed[:10]:  # Show first 10
            print(f"  {filename}: {reason}")
        if len(failed) > 10:
            print(f"  ... and {len(failed) - 10} more")
        print()
    
    # Success criteria (Req 1.22)
    assert len(successful) >= 50, f"Must parse ≥50 charts, got {len(successful)}"
    
    # No unhandled exceptions allowed (Req 1.22)
    unhandled = [f for f, r in failed if "Unhandled exception" in r]
    assert len(unhandled) == 0, f"Unhandled exceptions in {len(unhandled)} files: {unhandled[:5]}"
    
    print(f"Corpus validation passed: {len(successful)} charts parsed successfully")


class LogCapture(logging.Handler):
    """Capture log records for analysis."""
    
    def __init__(self):
        super().__init__()
        self.records = []
    
    def emit(self, record):
        self.records.append(record)