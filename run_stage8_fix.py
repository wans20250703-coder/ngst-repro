#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NGST reproduction project
Stage 8 fix: correct the expected gate count and isolate Stage 7 re-run output.

Save as:
    run_stage8_fix.py

If GitHub Actions executes only run.py, save the identical content as run.py.

Required repository files:
    run_stage5.py
    run_stage6_fix.py
    run_stage6_fix2.py
    run_stage6_fix3.py
    run_stage7.py
    run_stage7_fix.py
    run_stage8.py

Verified cause
--------------
run_stage8.py executes exactly 14 gates:
    5 literature-acceptance gates (5 percent)
    6 cross-stage consistency gates (machine-precision class)
    3 completion / integrity gates
but declared EXPECTED_GATE_COUNT = 16, so it raised after all gates ran:
    RuntimeError: Internal gate-count error: expected 16, got 14

Secondary report-protocol defect
--------------------------------
The Stage 7 re-run printed its own GATES_PASSED / STAGE7_RESULT /
NEXT_AUTHORIZED_STAGE lines into reports/latest.txt before the Stage 8 lines.
This runner captures that output into reports/stage8_stage7_rerun.log and
prints a one-line summary that does not reuse the protocol keywords.

Unchanged: physics, matrices, covariance, SVD, literature targets,
tolerances, gate criteria, stage division.

Expected success:
    GATES_PASSED: 14/14
    STAGE8_RESULT: PASS_FINAL_ACCEPTANCE
    NEXT_AUTHORIZED_STAGE: NONE_ALL_STAGES_COMPLETE
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import traceback
from pathlib import Path
from typing import Any

import run_stage7 as s7
import run_stage8 as s8


# =============================================================================
# Paths and corrected bookkeeping
# =============================================================================

ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "reports"
METRICS_FILE = REPORT_DIR / "stage8_metrics.json"
STAGE7_RERUN_LOG = REPORT_DIR / "stage8_stage7_rerun.log"

SUGGESTED_FILENAME = "run_stage8_fix.py"
CORRECTED_EXPECTED_GATE_COUNT = 14

EXPECTED_GATE_NAMES = [
    # Literature acceptance (5 percent)
    "Dominant structural mode within 5% of 440 Hz",
    "Integrated RMS WFE within 5% of 250 nm",
    "Integrated RMS LOS within 5% of 28.2 mas",
    "SVD reduction factor within 5% of 25",
    "Published SVD speed ratio within 5% of 29.9",
    # Cross-stage consistency
    "Stage 5 and Stage 6 BPF RMS are identical",
    "Stage 6 and Stage 7 BPF RMS are identical",
    "BPF RMS matches established Stage 5 reference",
    "Full and SVD WFE RMS are numerically identical",
    "Full and SVD LOS RMS are numerically identical",
    "Balanced Lyapunov covariance residual is acceptable",
    # Completion and integrity
    "All stage scripts are present in the repository",
    "Stage 6 and Stage 7 metrics are both in passing states",
    "Paper sensitivity is reported and correctly excluded from acceptance",
]


# =============================================================================
# Stage 7 re-run output isolation
# =============================================================================

_ORIGINAL_STAGE7_MAIN = s7.main


def isolated_stage7_main() -> int:
    """
    Run the unchanged Stage 7 main function, capture its console output into
    a separate log, and print a summary line that does not contain the
    report-protocol keywords. Numerical behaviour is identical.
    """
    buffer = io.StringIO()

    with contextlib.redirect_stdout(buffer):
        exit_code = int(_ORIGINAL_STAGE7_MAIN())

    captured = buffer.getvalue()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    STAGE7_RERUN_LOG.write_text(captured, encoding="utf-8")

    gates_match = re.search(
        r"^GATES_PASSED:\s*(\S+)\s*$",
        captured,
        flags=re.MULTILINE,
    )
    result_match = re.search(
        r"^STAGE7_RESULT:\s*(\S+)\s*$",
        captured,
        flags=re.MULTILINE,
    )

    gates_text = gates_match.group(1) if gates_match else "unknown"
    result_text = result_match.group(1) if result_match else "unknown"

    print(
        "Stage 7 re-run (log: "
        f"{STAGE7_RERUN_LOG.relative_to(ROOT)}): "
        f"exit={exit_code}, gates={gates_text}, result={result_text}"
    )

    return exit_code


# =============================================================================
# Install correction
# =============================================================================

def install_stage8_fix() -> dict[str, Any]:
    documented = len(EXPECTED_GATE_NAMES)

    if documented != CORRECTED_EXPECTED_GATE_COUNT:
        raise RuntimeError(
            "Stage 8 fix internal audit failed: documented gate list "
            f"contains {documented} entries, expected "
            f"{CORRECTED_EXPECTED_GATE_COUNT}"
        )

    if len(set(EXPECTED_GATE_NAMES)) != documented:
        raise RuntimeError(
            "Stage 8 fix internal audit failed: duplicate gate names"
        )

    original_count = int(s8.EXPECTED_GATE_COUNT)

    # Correction 1: gate-count bookkeeping.
    s8.EXPECTED_GATE_COUNT = CORRECTED_EXPECTED_GATE_COUNT

    # Correction 2: isolate Stage 7 re-run console output.
    # s8.recompute_stage7 calls s7.main() through the shared module object.
    s7.main = isolated_stage7_main
    s8.s7.main = isolated_stage7_main

    s8.SUGGESTED_FILENAME = SUGGESTED_FILENAME

    return {
        "original_expected_gate_count": original_count,
        "corrected_expected_gate_count": s8.EXPECTED_GATE_COUNT,
        "documented_gate_name_count": documented,
        "numerical_logic_changed": False,
        "tolerances_changed": False,
        "gate_criteria_changed": False,
        "stage_division_changed": False,
    }


# =============================================================================
# Main
# =============================================================================

def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print()
    print("=" * 79)
    print("NGST REPRODUCTION: STAGE 8 FIX")
    print("=" * 79)
    print(f"Suggested filename: {SUGGESTED_FILENAME}")

    correction = install_stage8_fix()

    print(
        "Original expected gate count: "
        f"{correction['original_expected_gate_count']}"
    )
    print(
        "Corrected expected gate count: "
        f"{correction['corrected_expected_gate_count']}"
    )
    print("GATE_COUNT_PREFLIGHT: PASS")
    print("Numerical logic, tolerances and gate criteria: UNCHANGED")

    # Run the complete unchanged Stage 8 acceptance.
    return int(s8.main())


# =============================================================================
# Entrypoint
# =============================================================================

def exception_first_line(exc: BaseException) -> str:
    formatted = traceback.format_exception_only(type(exc), exc)

    if not formatted:
        return type(exc).__name__

    return formatted[0].strip().splitlines()[0]


if __name__ == "__main__":
    try:
        raise SystemExit(main())

    except SystemExit:
        raise

    except Exception as exc:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)

        first_line = exception_first_line(exc)

        METRICS_FILE.write_text(
            json.dumps(
                {
                    "stage": "8",
                    "stage_variant": "GATE_COUNT_FIX",
                    "suggested_filename": SUGGESTED_FILENAME,
                    "status": "ERROR",
                    "physical_model_failure": False,
                    "next_authorized_stage": "NONE",
                    "expected_gate_count": CORRECTED_EXPECTED_GATE_COUNT,
                    "exception_type": type(exc).__name__,
                    "exception": str(exc),
                    "error_first_line": first_line,
                    "traceback": traceback.format_exc(),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        print("UNHANDLED_EXCEPTION")
        traceback.print_exc()

        print(f"GATES_PASSED: 0/{CORRECTED_EXPECTED_GATE_COUNT}")
        print("STAGE8_RESULT: ERROR")
        print("NEXT_AUTHORIZED_STAGE: NONE")
        print("ERROR_FIRST_LINE: " + first_line)

        raise