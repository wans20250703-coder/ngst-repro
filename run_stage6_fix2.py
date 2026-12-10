#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NGST reproduction project
Stage 6 fix 2: restore the state-space direct-feedthrough matrix D.

Save as:
    run_stage6_fix2.py

If GitHub Actions executes only run.py, save the identical content as:
    run.py

Required files retained in the repository:
    run_stage5.py
    run_stage6_fix.py

Cause of the preceding ERROR
----------------------------
run_stage6_fix.as_siso() returned only A, B and C. The validated Stage 5
scaled_lyapunov_rms() routine requires the complete A/B/C/D state-space
dictionary and therefore raised:

    KeyError: 'D'

All systems used here are strictly proper. Their direct-feedthrough matrix
is therefore zero. This runner restores D with the correct output-by-input
shape whenever it is absent.

Scope
-----
This correction changes no physical parameter, state matrix, controller,
filter, disturbance definition, tolerance, gate or figure. It only restores
the state-space interface required by the validated Stage 5 numerical
routine, then runs the complete Stage 6 validation.

Expected success:
    GATES_PASSED: 18/18
    STAGE6_RESULT: PASS_CURVES_AND_RMS
    NEXT_AUTHORIZED_STAGE: STAGE7_LITERATURE_RECONCILIATION
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np

import run_stage5 as s5
import run_stage6_fix as s6


# =============================================================================
# Paths and identity
# =============================================================================

ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "reports"
METRICS_FILE = REPORT_DIR / "stage6_metrics.json"

SUGGESTED_FILENAME = "run_stage6_fix2.py"


# =============================================================================
# Complete state-space adapter
# =============================================================================

def complete_abcd(
    system: dict[str, Any],
) -> dict[str, np.ndarray]:
    """
    Return a validated continuous-time SISO state-space dictionary.

    Accepted input naming:
        A, B, C, D
    or:
        A, Bw, Cz

    If D is absent, a zero output-by-input direct-feedthrough matrix is
    inserted. This is physically correct for every plant, controller-
    integrated disturbance path and shaping filter used in Stage 6.
    """
    if "A" not in system:
        raise KeyError(
            "State-space system is missing required key 'A'."
        )

    if "B" in system:
        b_source = system["B"]
    elif "Bw" in system:
        b_source = system["Bw"]
    else:
        raise KeyError(
            "State-space system is missing both 'B' and 'Bw'."
        )

    if "C" in system:
        c_source = system["C"]
    elif "Cz" in system:
        c_source = system["Cz"]
    else:
        raise KeyError(
            "State-space system is missing both 'C' and 'Cz'."
        )

    a_matrix = np.asarray(
        system["A"],
        dtype=float,
    )
    b_matrix = np.asarray(
        b_source,
        dtype=float,
    )
    c_matrix = np.asarray(
        c_source,
        dtype=float,
    )

    if a_matrix.ndim != 2:
        raise ValueError(
            f"A must be two-dimensional; got shape {a_matrix.shape}."
        )

    state_rows, state_columns = a_matrix.shape

    if state_rows != state_columns:
        raise ValueError(
            "A must be square; got shape "
            f"{a_matrix.shape}."
        )

    if b_matrix.ndim == 1:
        b_matrix = b_matrix.reshape(-1, 1)

    if c_matrix.ndim == 1:
        c_matrix = c_matrix.reshape(1, -1)

    if b_matrix.ndim != 2:
        raise ValueError(
            f"B must be two-dimensional; got shape {b_matrix.shape}."
        )

    if c_matrix.ndim != 2:
        raise ValueError(
            f"C must be two-dimensional; got shape {c_matrix.shape}."
        )

    if b_matrix.shape[0] != state_rows:
        raise ValueError(
            "B row count must equal the state count: "
            f"A={a_matrix.shape}, B={b_matrix.shape}."
        )

    if c_matrix.shape[1] != state_rows:
        raise ValueError(
            "C column count must equal the state count: "
            f"A={a_matrix.shape}, C={c_matrix.shape}."
        )

    output_count = c_matrix.shape[0]
    input_count = b_matrix.shape[1]

    if "D" in system:
        d_matrix = np.asarray(
            system["D"],
            dtype=float,
        )

        if d_matrix.ndim == 0:
            d_matrix = d_matrix.reshape(1, 1)
        elif d_matrix.ndim == 1:
            d_matrix = d_matrix.reshape(
                output_count,
                input_count,
            )
    else:
        d_matrix = np.zeros(
            (output_count, input_count),
            dtype=float,
        )

    expected_d_shape = (
        output_count,
        input_count,
    )

    if d_matrix.shape != expected_d_shape:
        raise ValueError(
            "D must have output-by-input shape "
            f"{expected_d_shape}; got {d_matrix.shape}."
        )

    matrices = {
        "A": a_matrix,
        "B": b_matrix,
        "C": c_matrix,
        "D": d_matrix,
    }

    for name, matrix in matrices.items():
        if not np.all(np.isfinite(matrix)):
            raise FloatingPointError(
                f"Non-finite value found in state-space matrix {name}."
            )

    return matrices


# =============================================================================
# Compatibility patches applied before Stage 6 main()
# =============================================================================

_ORIGINAL_SCALED_LYAPUNOV_RMS = s5.scaled_lyapunov_rms


def corrected_scaled_lyapunov_rms(
    system: dict[str, Any],
) -> dict[str, Any]:
    """
    Preserve the validated Stage 5 algorithm while guaranteeing that its
    input contains the complete A/B/C/D interface it requires.
    """
    return _ORIGINAL_SCALED_LYAPUNOV_RMS(
        complete_abcd(system)
    )


def corrected_as_siso(
    system: dict[str, Any],
) -> dict[str, np.ndarray]:
    """
    Stage 6 adapter that retains D instead of dropping it.
    """
    return complete_abcd(system)


def install_correction() -> None:
    """
    Patch only the interface boundary. No computational routine, matrix,
    physical parameter, tolerance or gate is modified.
    """
    s5.scaled_lyapunov_rms = corrected_scaled_lyapunov_rms
    s6.s5.scaled_lyapunov_rms = corrected_scaled_lyapunov_rms
    s6.as_siso = corrected_as_siso

    # Ensure the report identifies the file actually executed.
    s6.SUGGESTED_FILENAME = SUGGESTED_FILENAME


# =============================================================================
# Preflight interface checks
# =============================================================================

def run_preflight() -> dict[str, Any]:
    """
    Exercise every system family passed to scaled_lyapunov_rms before the
    full frequency sweep begins. This catches any remaining state-space
    interface mismatch immediately.
    """
    nominal = s5.build_nominal_all_six()

    required_nominal_names = [
        "ozw",
        "czw",
        "lpf_czd",
        "bpf_czd",
    ]

    missing_names = [
        name
        for name in required_nominal_names
        if name not in nominal
    ]

    if missing_names:
        raise KeyError(
            "build_nominal_all_six() is missing systems: "
            + ", ".join(missing_names)
        )

    checked_systems: dict[str, Any] = {}

    for name in required_nominal_names:
        complete = complete_abcd(
            nominal[name]
        )

        checked_systems[name] = {
            "A_shape": list(complete["A"].shape),
            "B_shape": list(complete["B"].shape),
            "C_shape": list(complete["C"].shape),
            "D_shape": list(complete["D"].shape),
            "D_norm": float(
                np.linalg.norm(complete["D"])
            ),
        }

    plant = s5.build_open_plant(
        stiffness_scale=1.0
    )

    open_complete = complete_abcd(
        {
            "A": plant["A"],
            "B": plant["Bw"],
            "C": plant["Cz"],
        }
    )

    checked_systems["open_plant_sensitivity_case"] = {
        "A_shape": list(open_complete["A"].shape),
        "B_shape": list(open_complete["B"].shape),
        "C_shape": list(open_complete["C"].shape),
        "D_shape": list(open_complete["D"].shape),
        "D_norm": float(
            np.linalg.norm(open_complete["D"])
        ),
    }

    bpf_complete = complete_abcd(
        s5.build_bpf()
    )

    checked_systems["isolated_bpf"] = {
        "A_shape": list(bpf_complete["A"].shape),
        "B_shape": list(bpf_complete["B"].shape),
        "C_shape": list(bpf_complete["C"].shape),
        "D_shape": list(bpf_complete["D"].shape),
        "D_norm": float(
            np.linalg.norm(bpf_complete["D"])
        ),
    }

    if any(
        details["D_norm"] != 0.0
        for details in checked_systems.values()
    ):
        raise ValueError(
            "Stage 6 expected strictly proper systems, but a nonzero "
            "direct-feedthrough matrix was detected."
        )

    return {
        "status": "PASS",
        "correction": (
            "Complete A/B/C/D state-space interface restored"
        ),
        "systems": checked_systems,
    }


# =============================================================================
# Main
# =============================================================================

def main() -> int:
    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("=" * 79)
    print("NGST REPRODUCTION: STAGE 6 FIX 2")
    print("=" * 79)
    print(
        f"Suggested filename: {SUGGESTED_FILENAME}"
    )
    print(
        "Correction: restore zero direct-feedthrough matrix D"
    )

    install_correction()

    preflight = run_preflight()

    print("ABCD_PREFLIGHT: PASS")

    for name, details in preflight["systems"].items():
        print(
            f"  {name}: "
            f"A={details['A_shape']} "
            f"B={details['B_shape']} "
            f"C={details['C_shape']} "
            f"D={details['D_shape']} "
            f"||D||={details['D_norm']:.1e}"
        )

    # Run the complete Stage 6 calculation and all original 18 gates.
    return int(s6.main())


# =============================================================================
# Entrypoint
# =============================================================================

if __name__ == "__main__":
    try:
        raise SystemExit(main())

    except SystemExit:
        raise

    except Exception as exc:
        REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        failure_report = {
            "stage": "6",
            "stage_variant": "FIXED_R2_ABCD_INTERFACE",
            "suggested_filename": SUGGESTED_FILENAME,
            "status": "ERROR",
            "physical_model_failure": False,
            "next_authorized_stage": "NONE",
            "exception_type": type(exc).__name__,
            "exception": str(exc),
            "traceback": traceback.format_exc(),
        }

        METRICS_FILE.write_text(
            json.dumps(
                failure_report,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        print("UNHANDLED_EXCEPTION")
        traceback.print_exc()
        print("STAGE6_RESULT: ERROR")
        print("PHYSICAL_MODEL_FAILURE: NO")
        print("NEXT_AUTHORIZED_STAGE: NONE")
        raise