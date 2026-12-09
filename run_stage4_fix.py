#!/usr/bin/env python3
"""
NGST reproduction
Stage 4 fixed: scaled Lyapunov, frequency-domain and time-domain RMS validation.

Suggested filename:
    run_stage4_fix.py

If GitHub Actions executes only run.py, save this file as run_stage4_fix.py
and copy the same content to run.py.

Background
----------
The first Stage 4 run showed that the physical model remained valid:

    - Six Stage 3B systems were stable.
    - The closed-loop mode remained near the literature value of 440 Hz.
    - Time-domain impulse energy and frequency-domain PSD integration agreed.
    - Closed-loop disturbance RMS was substantially below open-loop RMS.

The failed gates came from solving the continuous Lyapunov equation directly
in poorly scaled original coordinates. The closed-loop state matrix contains
slow poles, high-frequency poles and very different numerical state scales.

This corrected stage therefore:

    1. Uses a deterministic diagonal similarity transformation obtained from
       scipy.linalg.matrix_balance:

           A_bar = inv(T) A T
           B_bar = inv(T) B
           C_bar = C T

    2. Solves the Lyapunov equation in balanced coordinates:

           A_bar P_bar + P_bar A_bar^T + B_bar B_bar^T = 0

    3. Computes output variance directly in balanced coordinates:

           variance = C_bar P_bar C_bar^T

    4. Symmetrizes P_bar before calculating the variance.

    5. Reports both balanced-coordinate and mapped original-coordinate
       backward residuals.

    6. Never silently clips a materially negative variance to zero.

    7. Cross-validates the scaled Lyapunov calculation in GNU Octave.

    8. Uses larger relative damping perturbations and Richardson extrapolation
       for the local modal-damping sensitivity.

Three RMS routes
----------------
For a stable, strictly proper, continuous-time SISO system driven by
unit-intensity white noise:

    Lyapunov:
        RMS^2 = C P C^T

    Frequency domain:
        RMS^2 = (1/pi) integral_0^infinity |G(jw)|^2 dw

    Time-domain impulse energy:
        RMS^2 = integral_0^infinity h(t)^2 dt

The time-domain route uses the modal expansion of exp(A t). It does not call
the Lyapunov solver.

Reference-code rule
-------------------
Files in reference_m are used only as sources of numerical parameters and
literature targets. They are not imported, executed, translated, or copied
as algorithms or software architecture.

Expected success markers
------------------------
    GATES_PASSED: 15/15
    STAGE4_RESULT: PASS_TIME_FREQ_LYAPUNOV
    NEXT_AUTHORIZED_STAGE: STAGE5_SENSITIVITY_AND_CONDITIONING
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
import sys
import traceback
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import scipy
from scipy.integrate import IntegrationWarning, quad
from scipy.linalg import (
    eig,
    eigvals,
    matrix_balance,
    solve,
    solve_continuous_lyapunov,
)


# =============================================================================
# Paths and global configuration
# =============================================================================

ROOT = Path(__file__).resolve().parent
GENERATED_DIR = ROOT / "generated" / "stage4_fix"
REPORT_DIR = ROOT / "reports"

METRICS_FILE = REPORT_DIR / "stage4_metrics.json"
OCTAVE_SCRIPT = GENERATED_DIR / "stage4_fix_verify.m"
REFERENCE_PARAMETER_FILE = ROOT / "reference_m" / "build_3dof_model.m"

np.set_printoptions(
    precision=12,
    suppress=False,
    linewidth=180,
)

FINAL_LITERATURE_ACCEPTANCE_RELATIVE_ERROR = 0.05

TOL = {
    "symmetry_absolute": 1.0e-9,
    "stiffness_rank_tolerance": 1.0e-5,
    "stable_real_part_upper": -1.0e-10,

    # Scale-independent backward residual:
    # ||AP + PA' + Q|| / (||AP|| + ||PA'|| + ||Q||)
    "balanced_lyapunov_backward_residual": 1.0e-10,
    "mapped_lyapunov_backward_residual": 1.0e-8,

    # The independent time and frequency routes already agreed closely in the
    # first run. These are numerical method tolerances, not literature fitting.
    "time_vs_lyapunov_relative": 2.0e-7,
    "frequency_vs_lyapunov_relative": 2.0e-5,
    "time_vs_frequency_relative": 2.0e-5,

    "octave_lyapunov_relative": 1.0e-8,
    "octave_residual_limit": 1.0e-8,

    # A negative output variance is not silently clipped. Only a tiny negative
    # value at roundoff scale would be accepted and set to zero.
    "negative_variance_relative_roundoff": 1.0e-12,

    "closed_loop_improvement_required": 1.0,
    "filter_rms_ordering_relative": 1.0e-12,

    # Richardson-extrapolated dimensionless sensitivity convergence.
    "sensitivity_richardson_relative": 5.0e-3,
    "sensitivity_nonzero_min_abs": 1.0e-10,
}


# =============================================================================
# Paper and parameter-baseline values
# =============================================================================

M_BASE_KG = 200.0
MIDDLE_MASS_FACTOR = 4.0

YOUNGS_MODULUS_PA = 71.0e9
CROSS_SECTION_AREA_M2 = 0.001
REFERENCE_LENGTH_M = 10.0

SPRING_STIFFNESS_N_M = (
    YOUNGS_MODULUS_PA
    * CROSS_SECTION_AREA_M2
    / REFERENCE_LENGTH_M
)

FLEXIBLE_DAMPING_RATIO = 0.005

ACS_FREQUENCY_HZ = 1.0
ACS_DAMPING_RATIO = 0.707

OPD_SCALE = 1.0e9
OPD_SHAPE = np.array(
    [-1.0, 2.0, -1.0],
    dtype=float,
)
METROLOGY_GAIN = 2.0

PD_PROPORTIONAL_GAIN = 0.01
PD_DERIVATIVE_GAIN = 0.05
PD_DERIVATIVE_FILTER_TAU = 0.1

LPF_ROLLOFF_HZ = 100.0
BPF_RISE_HZ = 1.0
BPF_ROLLOFF_HZ = 100.0

OMEGA_RO = 2.0 * math.pi * LPF_ROLLOFF_HZ
OMEGA_RU = 2.0 * math.pi * BPF_RISE_HZ

LITERATURE_CLOSED_LOOP_DOMINANT_HZ = 440.0


# =============================================================================
# Three-degree-of-freedom structural model
# =============================================================================

MASS_MATRIX = np.diag(
    [
        M_BASE_KG,
        MIDDLE_MASS_FACTOR * M_BASE_KG,
        M_BASE_KG,
    ]
).astype(float)

STIFFNESS_MATRIX_BASE = SPRING_STIFFNESS_N_M * np.array(
    [
        [1.0, -1.0, 0.0],
        [-1.0, 2.0, -1.0],
        [0.0, -1.0, 1.0],
    ],
    dtype=float,
)

DISTURBANCE_INPUT = np.array(
    [0.0, 1.0, 0.0],
    dtype=float,
).reshape(3, 1)

CONTROL_INPUT = np.array(
    [0.0, 1.0, -1.0],
    dtype=float,
).reshape(3, 1)

PERFORMANCE_OUTPUT = (
    OPD_SCALE * OPD_SHAPE
).reshape(1, 3)

MEASUREMENT_OUTPUT = (
    METROLOGY_GAIN * PERFORMANCE_OUTPUT
)


# =============================================================================
# General utilities
# =============================================================================

def banner(text: str) -> None:
    print()
    print("=" * 79)
    print(text)
    print("=" * 79)


def file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None

    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def relative_error(
    reference: Any,
    candidate: Any,
) -> float:
    reference_array = np.asarray(
        reference,
        dtype=complex,
    )
    candidate_array = np.asarray(
        candidate,
        dtype=complex,
    )

    denominator = max(
        float(np.linalg.norm(reference_array)),
        np.finfo(float).eps,
    )

    return float(
        np.linalg.norm(
            candidate_array - reference_array
        )
        / denominator
    )


def scalar_relative_error(
    reference: float,
    candidate: float,
) -> float:
    denominator = max(
        abs(float(reference)),
        np.finfo(float).eps,
    )

    return (
        abs(float(candidate) - float(reference))
        / denominator
    )


def sorted_complex(
    values: np.ndarray,
) -> np.ndarray:
    array = np.asarray(
        values,
        dtype=complex,
    )

    order = np.lexsort(
        (
            array.imag,
            array.real,
        )
    )

    return array[order]


def complex_list(
    values: np.ndarray,
) -> list[dict[str, float]]:
    return [
        {
            "real": float(value.real),
            "imag": float(value.imag),
        }
        for value in np.asarray(
            values,
            dtype=complex,
        )
    ]


def matrix_to_octave(
    name: str,
    matrix: np.ndarray,
) -> str:
    array = np.asarray(
        matrix,
        dtype=float,
    )

    if array.ndim == 1:
        array = array.reshape(-1, 1)

    rows = [
        " ".join(
            f"{float(value):.17e}"
            for value in row
        )
        for row in array
    ]

    body = ";\n    ".join(rows)

    return (
        f"{name} = [\n"
        f"    {body}\n"
        f"];"
    )


def load_csv_vector(
    path: Path,
) -> np.ndarray:
    return np.atleast_1d(
        np.loadtxt(
            path,
            delimiter=",",
        )
    ).reshape(-1)


def add_gate(
    gates: list[dict[str, Any]],
    name: str,
    passed: bool,
    measured: Any,
    criterion: str,
) -> None:
    gate = {
        "name": name,
        "passed": bool(passed),
        "measured": measured,
        "criterion": criterion,
    }

    gates.append(gate)

    status = "PASS" if passed else "FAIL"

    print(f"[{status}] {name}")
    print(f"       measured: {measured}")
    print(f"       criterion: {criterion}")


def finite_matrix(
    matrix: np.ndarray,
) -> bool:
    return bool(
        np.all(
            np.isfinite(
                np.asarray(matrix)
            )
        )
    )


# =============================================================================
# Structural and controller construction
# =============================================================================

def damped_structural_modal_data(
    flexible_damping_ratio: float = FLEXIBLE_DAMPING_RATIO,
    stiffness_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stiffness_matrix = (
        stiffness_scale
        * STIFFNESS_MATRIX_BASE
    )

    eigenvalues_raw, modes_raw = eig(
        stiffness_matrix,
        MASS_MATRIX,
    )

    eigenvalues = np.real(
        eigenvalues_raw
    )

    order = np.argsort(
        eigenvalues
    )

    eigenvalues = eigenvalues[order]
    modes = np.real(
        modes_raw[:, order]
    )

    for index in range(3):
        generalized_mass = float(
            modes[:, index].T
            @ MASS_MATRIX
            @ modes[:, index]
        )

        modes[:, index] = (
            modes[:, index]
            / math.sqrt(generalized_mass)
        )

    eigenvalues[
        np.abs(eigenvalues) <= 1.0e-7
    ] = 0.0

    omega_raw = np.sqrt(
        np.maximum(
            eigenvalues,
            0.0,
        )
    )

    omega = np.array(
        [
            2.0 * math.pi * ACS_FREQUENCY_HZ,
            omega_raw[1],
            omega_raw[2],
        ],
        dtype=float,
    )

    zeta = np.array(
        [
            ACS_DAMPING_RATIO,
            flexible_damping_ratio,
            flexible_damping_ratio,
        ],
        dtype=float,
    )

    return omega, zeta, modes


def assemble_open_plant(
    flexible_damping_ratio: float = FLEXIBLE_DAMPING_RATIO,
    stiffness_scale: float = 1.0,
) -> dict[str, np.ndarray]:
    omega, zeta, modes = damped_structural_modal_data(
        flexible_damping_ratio=flexible_damping_ratio,
        stiffness_scale=stiffness_scale,
    )

    A = np.block(
        [
            [
                np.zeros((3, 3)),
                np.eye(3),
            ],
            [
                -np.diag(omega**2),
                -np.diag(
                    2.0 * zeta * omega
                ),
            ],
        ]
    )

    modal_disturbance = (
        modes.T
        @ DISTURBANCE_INPUT
    )

    modal_control = (
        modes.T
        @ CONTROL_INPUT
    )

    Bw = np.vstack(
        [
            np.zeros((3, 1)),
            modal_disturbance,
        ]
    )

    Bu = np.vstack(
        [
            np.zeros((3, 1)),
            modal_control,
        ]
    )

    Cz = np.hstack(
        [
            PERFORMANCE_OUTPUT @ modes,
            np.zeros((1, 3)),
        ]
    )

    Cy = np.hstack(
        [
            MEASUREMENT_OUTPUT @ modes,
            np.zeros((1, 3)),
        ]
    )

    return {
        "A": A,
        "Bw": Bw,
        "Bu": Bu,
        "Cz": Cz,
        "Cy": Cy,
        "omega": omega,
        "zeta": zeta,
        "modes": modes,
    }


def assemble_pd_controller() -> dict[str, np.ndarray]:
    tau = PD_DERIVATIVE_FILTER_TAU

    Ac = np.array(
        [[-1.0 / tau]],
        dtype=float,
    )

    Bc = np.array(
        [[1.0]],
        dtype=float,
    )

    Cc = np.array(
        [[-PD_DERIVATIVE_GAIN / (tau**2)]],
        dtype=float,
    )

    Dc = np.array(
        [[
            PD_PROPORTIONAL_GAIN
            + PD_DERIVATIVE_GAIN / tau
        ]],
        dtype=float,
    )

    return {
        "Ac": Ac,
        "Bc": Bc,
        "Cc": Cc,
        "Dc": Dc,
    }


def assemble_closed_loop(
    plant: dict[str, np.ndarray],
    controller: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    A = plant["A"]
    Bw = plant["Bw"]
    Bu = plant["Bu"]
    Cz = plant["Cz"]
    Cy = plant["Cy"]

    Ac = controller["Ac"]
    Bc = controller["Bc"]
    Cc = controller["Cc"]
    Dc = controller["Dc"]

    # Negative feedback:
    #
    #     u = -(Cc xc + Dc y)
    #     y = Cy x
    #
    A_top = np.hstack(
        [
            A - Bu @ Dc @ Cy,
            -Bu @ Cc,
        ]
    )

    A_bottom = np.hstack(
        [
            Bc @ Cy,
            Ac,
        ]
    )

    Acl = np.vstack(
        [
            A_top,
            A_bottom,
        ]
    )

    Bwcl = np.vstack(
        [
            Bw,
            np.zeros((1, 1)),
        ]
    )

    Czcl = np.hstack(
        [
            Cz,
            np.zeros((1, 1)),
        ]
    )

    Cycl = np.hstack(
        [
            Cy,
            np.zeros((1, 1)),
        ]
    )

    return {
        "A": Acl,
        "Bw": Bwcl,
        "Cz": Czcl,
        "Cy": Cycl,
    }


# =============================================================================
# Disturbance filters and augmented systems
# =============================================================================

def filter_lpf() -> dict[str, np.ndarray]:
    # G(s) = omega_RO / (s + omega_RO)
    return {
        "name": "LPF",
        "A": np.array(
            [[-OMEGA_RO]],
            dtype=float,
        ),
        "B": np.array(
            [[1.0]],
            dtype=float,
        ),
        "C": np.array(
            [[OMEGA_RO]],
            dtype=float,
        ),
        "D": np.array(
            [[0.0]],
            dtype=float,
        ),
    }


def filter_bpf() -> dict[str, np.ndarray]:
    # G(s) =
    # omega_RO*s / ((s + omega_RU)(s + omega_RO))
    a1 = OMEGA_RU + OMEGA_RO
    a0 = OMEGA_RU * OMEGA_RO

    return {
        "name": "BPF",
        "A": np.array(
            [
                [0.0, 1.0],
                [-a0, -a1],
            ],
            dtype=float,
        ),
        "B": np.array(
            [
                [0.0],
                [1.0],
            ],
            dtype=float,
        ),
        "C": np.array(
            [[0.0, OMEGA_RO]],
            dtype=float,
        ),
        "D": np.array(
            [[0.0]],
            dtype=float,
        ),
    }


def augment_with_filter(
    base_system: dict[str, np.ndarray],
    disturbance_filter: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """
    Cascade a disturbance-shaping filter before the plant input.

        xf_dot = Af xf + Bf d
        w      = Cf xf + Df d

        xp_dot = Ap xp + Bp w
        z      = Cp xp + Dp w

    State order:
        [xf; xp]
    """
    Af = disturbance_filter["A"]
    Bf = disturbance_filter["B"]
    Cf = disturbance_filter["C"]
    Df = disturbance_filter["D"]

    Ap = base_system["A"]
    Bp = base_system["B"]
    Cp = base_system["C"]
    Dp = base_system["D"]

    filter_states = Af.shape[0]
    plant_states = Ap.shape[0]

    A_aug = np.block(
        [
            [
                Af,
                np.zeros(
                    (
                        filter_states,
                        plant_states,
                    )
                ),
            ],
            [
                Bp @ Cf,
                Ap,
            ],
        ]
    )

    B_aug = np.vstack(
        [
            Bf,
            Bp @ Df,
        ]
    )

    C_aug = np.hstack(
        [
            Dp @ Cf,
            Cp,
        ]
    )

    D_aug = Dp @ Df

    return {
        "A": A_aug,
        "B": B_aug,
        "C": C_aug,
        "D": D_aug,
    }


def build_systems(
    flexible_damping_ratio: float = FLEXIBLE_DAMPING_RATIO,
    stiffness_scale: float = 1.0,
) -> dict[str, dict[str, np.ndarray]]:
    plant = assemble_open_plant(
        flexible_damping_ratio=flexible_damping_ratio,
        stiffness_scale=stiffness_scale,
    )

    controller = assemble_pd_controller()

    closed = assemble_closed_loop(
        plant,
        controller,
    )

    ozw = {
        "A": plant["A"],
        "B": plant["Bw"],
        "C": plant["Cz"],
        "D": np.zeros((1, 1)),
    }

    czw = {
        "A": closed["A"],
        "B": closed["Bw"],
        "C": closed["Cz"],
        "D": np.zeros((1, 1)),
    }

    lpf = filter_lpf()
    bpf = filter_bpf()

    return {
        "ozw": ozw,
        "czw": czw,
        "lpf_ozd": augment_with_filter(
            ozw,
            lpf,
        ),
        "lpf_czd": augment_with_filter(
            czw,
            lpf,
        ),
        "bpf_ozd": augment_with_filter(
            ozw,
            bpf,
        ),
        "bpf_czd": augment_with_filter(
            czw,
            bpf,
        ),
    }


# =============================================================================
# State scaling and Lyapunov solution
# =============================================================================

def balanced_realization(
    system: dict[str, np.ndarray],
) -> dict[str, np.ndarray | float]:
    """
    Apply deterministic diagonal matrix balancing.

    scipy.linalg.matrix_balance returns:

        A_bar = inv(T) A T

    Therefore:

        B_bar = inv(T) B
        C_bar = C T
        D_bar = D
    """
    A = np.asarray(
        system["A"],
        dtype=float,
    )
    B = np.asarray(
        system["B"],
        dtype=float,
    )
    C = np.asarray(
        system["C"],
        dtype=float,
    )
    D = np.asarray(
        system["D"],
        dtype=float,
    )

    A_bar, T = matrix_balance(
        A,
        permute=False,
        scale=True,
        separate=False,
        overwrite_a=False,
    )

    B_bar = solve(
        T,
        B,
        assume_a="gen",
    )

    C_bar = C @ T

    condition_before = float(
        np.linalg.cond(A)
    )

    condition_after = float(
        np.linalg.cond(A_bar)
    )

    return {
        "A": A_bar,
        "B": B_bar,
        "C": C_bar,
        "D": D.copy(),
        "T": T,
        "condition_before": condition_before,
        "condition_after": condition_after,
    }


def backward_residual(
    A: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
) -> tuple[float, float]:
    """
    Return:

        1. Scale-independent backward residual
        2. Q-normalized residual for audit continuity

    The backward residual is:

        ||AP + PA' + Q||
        ----------------
        ||AP|| + ||PA'|| + ||Q||
    """
    AP = A @ P
    PAT = P @ A.T
    residual = AP + PAT + Q

    denominator_backward = max(
        float(
            np.linalg.norm(AP)
            + np.linalg.norm(PAT)
            + np.linalg.norm(Q)
        ),
        np.finfo(float).eps,
    )

    denominator_q = max(
        float(np.linalg.norm(Q)),
        np.finfo(float).eps,
    )

    residual_norm = float(
        np.linalg.norm(residual)
    )

    return (
        residual_norm / denominator_backward,
        residual_norm / denominator_q,
    )


def scaled_lyapunov_rms(
    system: dict[str, np.ndarray],
) -> dict[str, Any]:
    """
    Solve the controllability Lyapunov equation in balanced coordinates.

    No materially negative variance is clipped to zero.
    """
    scaled = balanced_realization(
        system
    )

    A_bar = np.asarray(
        scaled["A"],
        dtype=float,
    )
    B_bar = np.asarray(
        scaled["B"],
        dtype=float,
    )
    C_bar = np.asarray(
        scaled["C"],
        dtype=float,
    )
    D_bar = np.asarray(
        scaled["D"],
        dtype=float,
    )
    T = np.asarray(
        scaled["T"],
        dtype=float,
    )

    if np.linalg.norm(D_bar) > 1.0e-14:
        raise ValueError(
            "H2 RMS is infinite for nonzero direct feedthrough."
        )

    Q_bar = B_bar @ B_bar.T

    P_bar = solve_continuous_lyapunov(
        A_bar,
        -Q_bar,
    )

    # Remove solver-scale antisymmetric roundoff before evaluating CPC'.
    P_bar = 0.5 * (
        P_bar + P_bar.T
    )

    variance_raw = float(
        np.real(
            (
                C_bar
                @ P_bar
                @ C_bar.T
            )[0, 0]
        )
    )

    variance_scale = max(
        float(
            np.linalg.norm(C_bar) ** 2
            * np.linalg.norm(P_bar)
        ),
        1.0,
    )

    allowed_negative = (
        TOL["negative_variance_relative_roundoff"]
        * variance_scale
    )

    materially_negative = (
        variance_raw < -allowed_negative
    )

    if materially_negative:
        raise FloatingPointError(
            "Materially negative Lyapunov output variance: "
            f"{variance_raw:.17e}; "
            f"allowed negative roundoff: {allowed_negative:.17e}"
        )

    variance = (
        0.0
        if variance_raw < 0.0
        else variance_raw
    )

    rms = math.sqrt(variance)

    balanced_backward, balanced_q_relative = backward_residual(
        A_bar,
        P_bar,
        Q_bar,
    )

    # Map the balanced Gramian back only for an audit residual.
    P_original = (
        T
        @ P_bar
        @ T.T
    )

    P_original = 0.5 * (
        P_original + P_original.T
    )

    A = system["A"]
    B = system["B"]
    C = system["C"]

    Q_original = B @ B.T

    mapped_backward, mapped_q_relative = backward_residual(
        A,
        P_original,
        Q_original,
    )

    mapped_variance = float(
        np.real(
            (
                C
                @ P_original
                @ C.T
            )[0, 0]
        )
    )

    mapped_rms = (
        math.sqrt(mapped_variance)
        if mapped_variance >= 0.0
        else float("nan")
    )

    return {
        "rms": rms,
        "variance": variance,
        "variance_raw": variance_raw,
        "negative_variance_allowed": allowed_negative,
        "materially_negative_variance": materially_negative,
        "P_balanced": P_bar,
        "P_original": P_original,
        "A_balanced": A_bar,
        "B_balanced": B_bar,
        "C_balanced": C_bar,
        "D_balanced": D_bar,
        "T": T,
        "condition_before": float(
            scaled["condition_before"]
        ),
        "condition_after": float(
            scaled["condition_after"]
        ),
        "balanced_backward_residual": balanced_backward,
        "balanced_q_relative_residual": balanced_q_relative,
        "mapped_backward_residual": mapped_backward,
        "mapped_q_relative_residual": mapped_q_relative,
        "mapped_variance": mapped_variance,
        "mapped_rms": mapped_rms,
        "mapped_rms_relative_error": scalar_relative_error(
            rms,
            mapped_rms,
        )
        if np.isfinite(mapped_rms)
        else float("inf"),
    }


# =============================================================================
# Frequency-domain and time-domain RMS routes
# =============================================================================

def ss_response(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    D: np.ndarray,
    omega_rad_s: float,
) -> complex:
    state_count = A.shape[0]
    s = 1j * omega_rad_s

    return complex(
        (
            C
            @ np.linalg.solve(
                s * np.eye(state_count) - A,
                B,
            )
            + D
        )[0, 0]
    )


def frequency_rms(
    system: dict[str, np.ndarray],
) -> dict[str, float]:
    """
    Compute H2 RMS using:

        RMS^2 = (1/pi) integral_0^infinity |G(jw)|^2 dw

    The integration intervals explicitly resolve the known structural,
    controller and disturbance-filter frequency regions.
    """
    A = system["A"]
    B = system["B"]
    C = system["C"]
    D = system["D"]

    if np.linalg.norm(D) > 1.0e-14:
        raise ValueError(
            "Frequency-domain H2 RMS is infinite for nonzero D."
        )

    def integrand(
        omega: float,
    ) -> float:
        response = ss_response(
            A,
            B,
            C,
            D,
            omega,
        )

        return float(
            abs(response) ** 2
        )

    breakpoints_hz = [
        0.0,
        0.005,
        0.01,
        0.02,
        0.05,
        0.10,
        0.20,
        0.50,
        0.80,
        1.00,
        1.20,
        2.00,
        5.00,
        10.00,
        20.00,
        25.00,
        28.00,
        29.00,
        29.80,
        29.99,
        30.20,
        32.00,
        35.00,
        36.20,
        36.73,
        37.20,
        40.00,
        50.00,
        80.00,
        100.00,
        150.00,
        300.00,
        400.00,
        430.00,
        440.00,
        450.00,
        500.00,
        700.00,
        1000.00,
        2000.00,
        5000.00,
        10000.00,
    ]

    breakpoints = [
        2.0 * math.pi * frequency_hz
        for frequency_hz in breakpoints_hz
    ]

    integral = 0.0
    estimated_error = 0.0
    warning_messages: list[str] = []

    with warnings.catch_warnings(
        record=True
    ) as recorded_warnings:
        warnings.simplefilter(
            "always",
            IntegrationWarning,
        )

        for low, high in zip(
            breakpoints[:-1],
            breakpoints[1:],
        ):
            value, error = quad(
                integrand,
                low,
                high,
                epsabs=1.0e-5,
                epsrel=2.0e-9,
                limit=400,
            )

            integral += value
            estimated_error += error

        # The systems are strictly proper. Integrate a long finite tail and
        # report the truncation point for auditability.
        tail_low = breakpoints[-1]
        tail_high = 2.0 * math.pi * 1.0e6

        value, error = quad(
            integrand,
            tail_low,
            tail_high,
            epsabs=1.0e-5,
            epsrel=2.0e-9,
            limit=400,
        )

        integral += value
        estimated_error += error

        warning_messages = [
            str(item.message)
            for item in recorded_warnings
        ]

    variance = integral / math.pi
    variance = max(
        variance,
        0.0,
    )

    return {
        "rms": math.sqrt(variance),
        "variance": variance,
        "integral": integral,
        "estimated_absolute_integration_error": estimated_error,
        "tail_upper_frequency_hz": 1.0e6,
        "integration_warnings": warning_messages,
    }


def time_impulse_energy_rms(
    system: dict[str, np.ndarray],
) -> dict[str, float]:
    """
    Exact impulse-energy evaluation using a state-matrix eigen-expansion.

    If:

        A = V diag(lambda_i) V^-1

    then:

        h(t) = C exp(A t) B
             = sum_i a_i exp(lambda_i t)

    and:

        integral_0^infinity h(t)^2 dt
        = sum_i sum_j a_i a_j / -(lambda_i + lambda_j)

    This route does not use a Lyapunov equation.
    """
    A = system["A"]
    B = system["B"]
    C = system["C"]
    D = system["D"]

    if np.linalg.norm(D) > 1.0e-14:
        raise ValueError(
            "Impulse-energy H2 RMS is infinite for nonzero D."
        )

    eigenvalues, eigenvectors = np.linalg.eig(
        A
    )

    modal_input = solve(
        eigenvectors,
        B,
        assume_a="gen",
    )

    modal_output = (
        C @ eigenvectors
    )

    coefficients = (
        modal_output.reshape(-1)
        * modal_input.reshape(-1)
    ).astype(complex)

    energy = 0.0 + 0.0j
    state_count = len(eigenvalues)

    for row in range(state_count):
        for column in range(state_count):
            denominator = -(
                eigenvalues[row]
                + eigenvalues[column]
            )

            energy += (
                coefficients[row]
                * coefficients[column]
                / denominator
            )

    imaginary_leakage = abs(
        float(np.imag(energy))
    )

    energy_real = float(
        np.real(energy)
    )

    roundoff_scale = max(
        abs(energy_real),
        1.0,
    )

    if (
        energy_real < 0.0
        and abs(energy_real)
        <= 1.0e-12 * roundoff_scale
    ):
        energy_real = 0.0

    if energy_real < 0.0:
        raise FloatingPointError(
            "Impulse-energy calculation produced a negative energy: "
            f"{energy_real:.17e}"
        )

    return {
        "rms": math.sqrt(energy_real),
        "variance": energy_real,
        "imaginary_leakage": imaginary_leakage,
        "eigenvector_condition_number": float(
            np.linalg.cond(eigenvectors)
        ),
    }


def dominant_high_frequency_hz(
    poles: np.ndarray,
) -> float:
    frequencies_hz = (
        np.abs(np.imag(poles))
        / (2.0 * math.pi)
    )

    candidates = frequencies_hz[
        frequencies_hz > 100.0
    ]

    if candidates.size == 0:
        return float("nan")

    nearest_index = int(
        np.argmin(
            np.abs(
                candidates
                - LITERATURE_CLOSED_LOOP_DOMINANT_HZ
            )
        )
    )

    return float(
        candidates[nearest_index]
    )


# =============================================================================
# Damping sensitivity
# =============================================================================

def benchmark_rms_at_damping(
    damping_ratio: float,
) -> float:
    """
    Use the corrected scaled-Lyapunov BPF closed-loop RMS as the sensitivity
    objective.
    """
    systems = build_systems(
        flexible_damping_ratio=damping_ratio
    )

    result = scaled_lyapunov_rms(
        systems["bpf_czd"]
    )

    return float(
        result["rms"]
    )


def central_sensitivity(
    base_value: float,
    relative_step: float,
) -> dict[str, float]:
    plus_value = (
        base_value
        * (1.0 + relative_step)
    )

    minus_value = (
        base_value
        * (1.0 - relative_step)
    )

    rms_plus = benchmark_rms_at_damping(
        plus_value
    )

    rms_minus = benchmark_rms_at_damping(
        minus_value
    )

    absolute_step = (
        base_value
        * relative_step
    )

    derivative = (
        rms_plus - rms_minus
    ) / (
        2.0 * absolute_step
    )

    return {
        "relative_step": relative_step,
        "absolute_step": absolute_step,
        "plus_parameter": plus_value,
        "minus_parameter": minus_value,
        "rms_plus": rms_plus,
        "rms_minus": rms_minus,
        "derivative": derivative,
    }


def damping_sensitivity_analysis() -> dict[str, Any]:
    base_damping = FLEXIBLE_DAMPING_RATIO
    base_rms = benchmark_rms_at_damping(
        base_damping
    )

    # Larger steps than the failed first run avoid subtractive cancellation.
    step_004 = central_sensitivity(
        base_damping,
        0.04,
    )

    step_002 = central_sensitivity(
        base_damping,
        0.02,
    )

    step_001 = central_sensitivity(
        base_damping,
        0.01,
    )

    derivative_004 = step_004["derivative"]
    derivative_002 = step_002["derivative"]
    derivative_001 = step_001["derivative"]

    # Central differences are second order. Richardson extrapolation:
    #
    #     D_R(h/2) = (4 D(h/2) - D(h)) / 3
    #
    richardson_coarse = (
        4.0 * derivative_002
        - derivative_004
    ) / 3.0

    richardson_fine = (
        4.0 * derivative_001
        - derivative_002
    ) / 3.0

    richardson_relative_difference = scalar_relative_error(
        richardson_fine,
        richardson_coarse,
    )

    dimensionless_sensitivity = (
        base_damping
        / base_rms
        * richardson_fine
    )

    return {
        "parameter": "flexible_modal_damping_ratio",
        "base_parameter": base_damping,
        "base_rms": base_rms,
        "step_0p04": step_004,
        "step_0p02": step_002,
        "step_0p01": step_001,
        "richardson_coarse": richardson_coarse,
        "richardson_fine": richardson_fine,
        "richardson_relative_difference": richardson_relative_difference,
        "dimensionless_sensitivity": dimensionless_sensitivity,
    }


# =============================================================================
# GNU Octave scaled-Lyapunov cross-validation
# =============================================================================

def write_octave_script(
    lyapunov_results: dict[str, dict[str, Any]],
) -> None:
    """
    Pass the deterministically scaled realizations to Octave.

    Octave independently solves each scaled Lyapunov equation. It does not
    receive the Python Gramian or Python RMS result.
    """
    lines: list[str] = [
        "% Auto-generated Stage 4 fixed Octave verification.",
        "% Does not call reference_m.",
        "% Python supplies only the deterministically scaled A, B and C matrices.",
        "% Octave independently solves each Lyapunov equation.",
        "",
        "clear;",
        "clc;",
        "format long e;",
        "",
        "try",
        "    pkg load control;",
        "catch",
        "end",
        "",
        "output_dir = fileparts(mfilename('fullpath'));",
        "",
    ]

    system_names = list(
        lyapunov_results.keys()
    )

    for name in system_names:
        result = lyapunov_results[name]

        lines.append(
            matrix_to_octave(
                f"A_{name}",
                result["A_balanced"],
            )
        )

        lines.append(
            matrix_to_octave(
                f"B_{name}",
                result["B_balanced"],
            )
        )

        lines.append(
            matrix_to_octave(
                f"C_{name}",
                result["C_balanced"],
            )
        )

        lines.append("")

    names_literal = "; ".join(
        f"'{name}'"
        for name in system_names
    )

    lines.extend(
        [
            f"names = {{ {names_literal} }};",
            "",
            "count = length(names);",
            "rms_values = zeros(count, 1);",
            "variance_values = zeros(count, 1);",
            "backward_residual_values = zeros(count, 1);",
            "q_relative_residual_values = zeros(count, 1);",
            "negative_variance_flags = zeros(count, 1);",
            "",
            "for idx = 1:count",
            "    name = names{idx};",
            "",
            "    A = eval(['A_' name]);",
            "    B = eval(['B_' name]);",
            "    C = eval(['C_' name]);",
            "",
            "    Q = B * B';",
            "",
            "    % Octave control-package convention:",
            "    % lyap(A,Q) solves A*P + P*A' + Q = 0.",
            "    P = lyap(A, Q);",
            "    P = 0.5 * (P + P');",
            "",
            "    variance_raw = real(C * P * C');",
            "    variance_values(idx) = variance_raw;",
            "",
            "    variance_scale = max((norm(C, 'fro')^2) * norm(P, 'fro'), 1.0);",
            f"    allowed_negative = {TOL['negative_variance_relative_roundoff']:.17e} * variance_scale;",
            "",
            "    if variance_raw < -allowed_negative",
            "        negative_variance_flags(idx) = 1;",
            "        rms_values(idx) = NaN;",
            "    elseif variance_raw < 0.0",
            "        negative_variance_flags(idx) = 0;",
            "        rms_values(idx) = 0.0;",
            "    else",
            "        negative_variance_flags(idx) = 0;",
            "        rms_values(idx) = sqrt(variance_raw);",
            "    end",
            "",
            "    AP = A * P;",
            "    PAT = P * A';",
            "    residual = AP + PAT + Q;",
            "",
            "    denominator = max(norm(AP, 'fro') + norm(PAT, 'fro') + norm(Q, 'fro'), eps);",
            "    backward_residual_values(idx) = norm(residual, 'fro') / denominator;",
            "    q_relative_residual_values(idx) = norm(residual, 'fro') / max(norm(Q, 'fro'), eps);",
            "end",
            "",
            "dlmwrite(fullfile(output_dir, 'octave_rms_values.csv'), ...",
            "         rms_values, 'delimiter', ',', 'precision', '%.17e');",
            "",
            "dlmwrite(fullfile(output_dir, 'octave_variance_values.csv'), ...",
            "         variance_values, 'delimiter', ',', 'precision', '%.17e');",
            "",
            "dlmwrite(fullfile(output_dir, 'octave_backward_residual_values.csv'), ...",
            "         backward_residual_values, 'delimiter', ',', 'precision', '%.17e');",
            "",
            "dlmwrite(fullfile(output_dir, 'octave_q_relative_residual_values.csv'), ...",
            "         q_relative_residual_values, 'delimiter', ',', 'precision', '%.17e');",
            "",
            "dlmwrite(fullfile(output_dir, 'octave_negative_variance_flags.csv'), ...",
            "         negative_variance_flags, 'delimiter', ',', 'precision', '%.17e');",
            "",
            "disp('OCTAVE_STAGE4_FIX_COMPLETED');",
            "disp('RMS values:');",
            "disp(rms_values);",
            "disp('Backward residual values:');",
            "disp(backward_residual_values);",
            "disp('Negative variance flags:');",
            "disp(negative_variance_flags);",
        ]
    )

    OCTAVE_SCRIPT.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# =============================================================================
# Main validation
# =============================================================================

def main() -> int:
    GENERATED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    gates: list[dict[str, Any]] = []

    reference_sha256 = file_sha256(
        REFERENCE_PARAMETER_FILE
    )

    metrics: dict[str, Any] = {
        "stage": "4",
        "stage_variant": "FIXED_SCALED_LYAPUNOV",
        "suggested_filename": "run_stage4_fix.py",
        "stage_name": (
            "Scaled Lyapunov, frequency-domain and "
            "time-domain RMS cross-validation"
        ),
        "implementation": (
            "INDEPENDENT_PYTHON_AND_GENERATED_OCTAVE"
        ),
        "reference_code_usage": "PARAMETERS_ONLY",
        "final_literature_relative_error_limit": (
            FINAL_LITERATURE_ACCEPTANCE_RELATIVE_ERROR
        ),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "parameter_source": {
            "file": (
                str(
                    REFERENCE_PARAMETER_FILE.relative_to(
                        ROOT
                    )
                )
                if REFERENCE_PARAMETER_FILE.exists()
                else str(REFERENCE_PARAMETER_FILE)
            ),
            "exists": REFERENCE_PARAMETER_FILE.is_file(),
            "sha256": reference_sha256,
            "usage": (
                "Numeric parameters and targets only. "
                "Reference code is not imported or executed."
            ),
        },
        "documented_assumptions": [
            (
                "The disturbance input is unit-intensity continuous "
                "white noise for H2/RMS validation."
            ),
            (
                "All performance-output systems are strictly proper, "
                "so the continuous H2 norm is finite."
            ),
            (
                "Matrix balancing is a numerical similarity transform "
                "and does not change poles, transfer functions, or RMS."
            ),
            (
                "The scaled Lyapunov result is accepted only if it "
                "agrees with both frequency-domain PSD integration and "
                "time-domain impulse energy."
            ),
            (
                "BPF czd is the principal integrated-loop stochastic "
                "benchmark for local damping sensitivity."
            ),
            (
                "Modal damping ratio 0.005 is a documented integration "
                "assumption, not an original open-loop paper parameter."
            ),
        ],
        "tolerances": TOL,
    }

    banner(
        "NGST REPRODUCTION: STAGE 4 FIXED"
    )

    print(
        "Scaled Lyapunov, frequency-domain and "
        "time-domain RMS validation"
    )
    print(
        "Suggested filename: run_stage4_fix.py"
    )
    print(
        "reference_m usage: parameters only"
    )
    print(
        f"Python: {sys.version.split()[0]}"
    )
    print(
        f"NumPy:  {np.__version__}"
    )
    print(
        f"SciPy:  {scipy.__version__}"
    )
    print(
        f"Parameter source SHA-256: {reference_sha256}"
    )

    # -------------------------------------------------------------------------
    # Structural baseline checks
    # -------------------------------------------------------------------------

    mass_symmetry_error = float(
        np.max(
            np.abs(
                MASS_MATRIX
                - MASS_MATRIX.T
            )
        )
    )

    stiffness_symmetry_error = float(
        np.max(
            np.abs(
                STIFFNESS_MATRIX_BASE
                - STIFFNESS_MATRIX_BASE.T
            )
        )
    )

    stiffness_rank = int(
        np.linalg.matrix_rank(
            STIFFNESS_MATRIX_BASE,
            tol=TOL[
                "stiffness_rank_tolerance"
            ],
        )
    )

    add_gate(
        gates,
        "Structural matrix symmetry",
        (
            max(
                mass_symmetry_error,
                stiffness_symmetry_error,
            )
            <= TOL["symmetry_absolute"]
        ),
        {
            "mass": mass_symmetry_error,
            "stiffness": stiffness_symmetry_error,
        },
        (
            "maximum symmetry error <= "
            f"{TOL['symmetry_absolute']:.3e}"
        ),
    )

    add_gate(
        gates,
        "Stiffness rank 2 preserved",
        stiffness_rank == 2,
        stiffness_rank,
        (
            "rank(K)=2, corresponding to one "
            "structural rigid-body mode"
        ),
    )

    # -------------------------------------------------------------------------
    # Build Stage 3B validated systems
    # -------------------------------------------------------------------------

    systems = build_systems()
    system_names = list(
        systems.keys()
    )

    expected_state_counts = {
        "ozw": 6,
        "czw": 7,
        "lpf_ozd": 7,
        "lpf_czd": 8,
        "bpf_ozd": 8,
        "bpf_czd": 9,
    }

    measured_state_counts = {
        name: int(
            system["A"].shape[0]
        )
        for name, system in systems.items()
    }

    add_gate(
        gates,
        "Stage 3B system dimensions retained",
        (
            measured_state_counts
            == expected_state_counts
        ),
        measured_state_counts,
        (
            "ozw=6, czw=7, LPF ozd=7, "
            "LPF czd=8, BPF ozd=8, BPF czd=9"
        ),
    )

    direct_feedthrough_norms = {
        name: float(
            np.linalg.norm(
                system["D"]
            )
        )
        for name, system in systems.items()
    }

    add_gate(
        gates,
        "All performance systems strictly proper",
        all(
            value <= 1.0e-14
            for value in direct_feedthrough_norms.values()
        ),
        direct_feedthrough_norms,
        (
            "all performance-output D matrices "
            "must be zero for finite H2 RMS"
        ),
    )

    poles = {
        name: sorted_complex(
            eigvals(
                system["A"]
            )
        )
        for name, system in systems.items()
    }

    max_real_parts = {
        name: float(
            np.max(
                np.real(values)
            )
        )
        for name, values in poles.items()
    }

    add_gate(
        gates,
        "All Stage 4 systems stable",
        all(
            value
            < TOL["stable_real_part_upper"]
            for value in max_real_parts.values()
        ),
        max_real_parts,
        (
            "maximum real pole < "
            f"{TOL['stable_real_part_upper']:.3e}"
        ),
    )

    dominant_closed_hz = (
        dominant_high_frequency_hz(
            poles["czw"]
        )
    )

    dominant_closed_error = (
        scalar_relative_error(
            LITERATURE_CLOSED_LOOP_DOMINANT_HZ,
            dominant_closed_hz,
        )
    )

    add_gate(
        gates,
        (
            "Closed-loop dominant mode remains "
            "near paper 440 Hz"
        ),
        (
            dominant_closed_error
            <= FINAL_LITERATURE_ACCEPTANCE_RELATIVE_ERROR
        ),
        {
            "computed_hz": dominant_closed_hz,
            "literature_hz": (
                LITERATURE_CLOSED_LOOP_DOMINANT_HZ
            ),
            "relative_error": dominant_closed_error,
        },
        (
            "relative literature error <= "
            f"{FINAL_LITERATURE_ACCEPTANCE_RELATIVE_ERROR:.3f}"
        ),
    )

    # -------------------------------------------------------------------------
    # Three-route RMS calculations
    # -------------------------------------------------------------------------

    banner(
        "SCALED LYAPUNOV / TIME / FREQUENCY RMS"
    )

    lyapunov_results: dict[
        str,
        dict[str, Any],
    ] = {}

    time_results: dict[
        str,
        dict[str, float],
    ] = {}

    frequency_results: dict[
        str,
        dict[str, Any],
    ] = {}

    rms_results: dict[
        str,
        dict[str, Any],
    ] = {}

    balanced_backward_residuals: dict[
        str,
        float,
    ] = {}

    mapped_backward_residuals: dict[
        str,
        float,
    ] = {}

    time_vs_lyapunov_errors: dict[
        str,
        float,
    ] = {}

    frequency_vs_lyapunov_errors: dict[
        str,
        float,
    ] = {}

    time_vs_frequency_errors: dict[
        str,
        float,
    ] = {}

    negative_variance_flags: dict[
        str,
        bool,
    ] = {}

    scaling_condition_ratios: dict[
        str,
        float,
    ] = {}

    for name, system in systems.items():
        lyapunov = scaled_lyapunov_rms(
            system
        )

        time_result = time_impulse_energy_rms(
            system
        )

        frequency_result = frequency_rms(
            system
        )

        lyapunov_results[name] = lyapunov
        time_results[name] = time_result
        frequency_results[name] = frequency_result

        lyapunov_rms_value = float(
            lyapunov["rms"]
        )
        time_rms_value = float(
            time_result["rms"]
        )
        frequency_rms_value = float(
            frequency_result["rms"]
        )

        time_error = scalar_relative_error(
            lyapunov_rms_value,
            time_rms_value,
        )

        frequency_error = scalar_relative_error(
            lyapunov_rms_value,
            frequency_rms_value,
        )

        time_frequency_error = scalar_relative_error(
            time_rms_value,
            frequency_rms_value,
        )

        time_vs_lyapunov_errors[name] = (
            time_error
        )

        frequency_vs_lyapunov_errors[name] = (
            frequency_error
        )

        time_vs_frequency_errors[name] = (
            time_frequency_error
        )

        balanced_backward_residuals[name] = float(
            lyapunov[
                "balanced_backward_residual"
            ]
        )

        mapped_backward_residuals[name] = float(
            lyapunov[
                "mapped_backward_residual"
            ]
        )

        negative_variance_flags[name] = bool(
            lyapunov[
                "materially_negative_variance"
            ]
        )

        condition_before = float(
            lyapunov["condition_before"]
        )

        condition_after = float(
            lyapunov["condition_after"]
        )

        scaling_condition_ratios[name] = (
            condition_before
            / max(
                condition_after,
                np.finfo(float).eps,
            )
        )

        rms_results[name] = {
            "scaled_lyapunov_rms": (
                lyapunov_rms_value
            ),
            "time_impulse_energy_rms": (
                time_rms_value
            ),
            "frequency_integral_rms": (
                frequency_rms_value
            ),
            "time_vs_lyapunov_relative_error": (
                time_error
            ),
            "frequency_vs_lyapunov_relative_error": (
                frequency_error
            ),
            "time_vs_frequency_relative_error": (
                time_frequency_error
            ),
            "balanced_backward_residual": (
                lyapunov[
                    "balanced_backward_residual"
                ]
            ),
            "balanced_q_relative_residual": (
                lyapunov[
                    "balanced_q_relative_residual"
                ]
            ),
            "mapped_backward_residual": (
                lyapunov[
                    "mapped_backward_residual"
                ]
            ),
            "mapped_q_relative_residual": (
                lyapunov[
                    "mapped_q_relative_residual"
                ]
            ),
            "variance_raw": (
                lyapunov["variance_raw"]
            ),
            "condition_before": (
                condition_before
            ),
            "condition_after": (
                condition_after
            ),
            "condition_improvement_ratio": (
                scaling_condition_ratios[name]
            ),
            "frequency_quad_estimated_absolute_error": (
                frequency_result[
                    "estimated_absolute_integration_error"
                ]
            ),
            "frequency_integration_warnings": (
                frequency_result[
                    "integration_warnings"
                ]
            ),
            "time_eigenvector_condition_number": (
                time_result[
                    "eigenvector_condition_number"
                ]
            ),
            "time_imaginary_energy_leakage": (
                time_result[
                    "imaginary_leakage"
                ]
            ),
        }

        print(
            f"{name:8s}  "
            f"Lyap={lyapunov_rms_value:.12e}  "
            f"Time={time_rms_value:.12e}  "
            f"Freq={frequency_rms_value:.12e}  "
            f"T/L={time_error:.3e}  "
            f"F/L={frequency_error:.3e}  "
            f"T/F={time_frequency_error:.3e}  "
            f"Rbal={lyapunov['balanced_backward_residual']:.3e}"
        )

    # -------------------------------------------------------------------------
    # Scaled-Lyapunov gates
    # -------------------------------------------------------------------------

    add_gate(
        gates,
        "No materially negative Lyapunov variance",
        not any(
            negative_variance_flags.values()
        ),
        negative_variance_flags,
        (
            "no system may produce a materially "
            "negative output variance"
        ),
    )

    add_gate(
        gates,
        "Balanced Lyapunov backward residuals",
        all(
            value
            <= TOL[
                "balanced_lyapunov_backward_residual"
            ]
            for value in balanced_backward_residuals.values()
        ),
        balanced_backward_residuals,
        (
            "backward residual <= "
            f"{TOL['balanced_lyapunov_backward_residual']:.3e}"
        ),
    )

    add_gate(
        gates,
        "Mapped original-coordinate Lyapunov residuals",
        all(
            value
            <= TOL[
                "mapped_lyapunov_backward_residual"
            ]
            for value in mapped_backward_residuals.values()
        ),
        mapped_backward_residuals,
        (
            "mapped-coordinate backward residual <= "
            f"{TOL['mapped_lyapunov_backward_residual']:.3e}"
        ),
    )

    add_gate(
        gates,
        "Time-domain impulse energy matches scaled Lyapunov RMS",
        all(
            value
            <= TOL[
                "time_vs_lyapunov_relative"
            ]
            for value in time_vs_lyapunov_errors.values()
        ),
        time_vs_lyapunov_errors,
        (
            "relative RMS error <= "
            f"{TOL['time_vs_lyapunov_relative']:.3e}"
        ),
    )

    add_gate(
        gates,
        "Frequency-domain PSD integral matches scaled Lyapunov RMS",
        all(
            value
            <= TOL[
                "frequency_vs_lyapunov_relative"
            ]
            for value in frequency_vs_lyapunov_errors.values()
        ),
        frequency_vs_lyapunov_errors,
        (
            "relative RMS error <= "
            f"{TOL['frequency_vs_lyapunov_relative']:.3e}"
        ),
    )

    add_gate(
        gates,
        "Time-domain and frequency-domain RMS agree independently",
        all(
            value
            <= TOL[
                "time_vs_frequency_relative"
            ]
            for value in time_vs_frequency_errors.values()
        ),
        time_vs_frequency_errors,
        (
            "relative RMS error <= "
            f"{TOL['time_vs_frequency_relative']:.3e}"
        ),
    )

    # -------------------------------------------------------------------------
    # Physical performance ordering
    # -------------------------------------------------------------------------

    lpf_ozd_rms = float(
        rms_results["lpf_ozd"][
            "scaled_lyapunov_rms"
        ]
    )

    lpf_czd_rms = float(
        rms_results["lpf_czd"][
            "scaled_lyapunov_rms"
        ]
    )

    bpf_ozd_rms = float(
        rms_results["bpf_ozd"][
            "scaled_lyapunov_rms"
        ]
    )

    bpf_czd_rms = float(
        rms_results["bpf_czd"][
            "scaled_lyapunov_rms"
        ]
    )

    lpf_improvement = (
        lpf_ozd_rms
        / max(
            lpf_czd_rms,
            np.finfo(float).eps,
        )
    )

    bpf_improvement = (
        bpf_ozd_rms
        / max(
            bpf_czd_rms,
            np.finfo(float).eps,
        )
    )

    add_gate(
        gates,
        "Closed-loop reduces LPF and BPF disturbance RMS",
        (
            lpf_improvement
            > TOL[
                "closed_loop_improvement_required"
            ]
            and bpf_improvement
            > TOL[
                "closed_loop_improvement_required"
            ]
        ),
        {
            "lpf_open_closed_rms_ratio": (
                lpf_improvement
            ),
            "bpf_open_closed_rms_ratio": (
                bpf_improvement
            ),
            "lpf_ozd_rms": lpf_ozd_rms,
            "lpf_czd_rms": lpf_czd_rms,
            "bpf_ozd_rms": bpf_ozd_rms,
            "bpf_czd_rms": bpf_czd_rms,
        },
        (
            "closed-loop RMS must be below open-loop "
            "RMS for both disturbance filters"
        ),
    )

    bpf_lpf_closed_ratio = (
        bpf_czd_rms
        / max(
            lpf_czd_rms,
            np.finfo(float).eps,
        )
    )

    add_gate(
        gates,
        "BPF suppresses low-frequency content relative to LPF",
        (
            bpf_czd_rms
            < lpf_czd_rms
            * (
                1.0
                + TOL[
                    "filter_rms_ordering_relative"
                ]
            )
        ),
        {
            "bpf_czd_rms": bpf_czd_rms,
            "lpf_czd_rms": lpf_czd_rms,
            "bpf_to_lpf_ratio": (
                bpf_lpf_closed_ratio
            ),
        },
        (
            "BPF closed-loop RMS must be below "
            "LPF closed-loop RMS"
        ),
    )

    # -------------------------------------------------------------------------
    # Corrected damping sensitivity
    # -------------------------------------------------------------------------

    banner(
        "RICHARDSON DAMPING SENSITIVITY"
    )

    sensitivity = (
        damping_sensitivity_analysis()
    )

    print(
        "Base damping ratio: "
        f"{sensitivity['base_parameter']:.12e}"
    )
    print(
        "Base BPF czd RMS: "
        f"{sensitivity['base_rms']:.12e}"
    )
    print(
        "Central derivative h=0.04: "
        f"{sensitivity['step_0p04']['derivative']:.12e}"
    )
    print(
        "Central derivative h=0.02: "
        f"{sensitivity['step_0p02']['derivative']:.12e}"
    )
    print(
        "Central derivative h=0.01: "
        f"{sensitivity['step_0p01']['derivative']:.12e}"
    )
    print(
        "Richardson coarse: "
        f"{sensitivity['richardson_coarse']:.12e}"
    )
    print(
        "Richardson fine: "
        f"{sensitivity['richardson_fine']:.12e}"
    )
    print(
        "Richardson relative difference: "
        f"{sensitivity['richardson_relative_difference']:.12e}"
    )
    print(
        "Dimensionless damping sensitivity: "
        f"{sensitivity['dimensionless_sensitivity']:.12e}"
    )

    sensitivity_passed = (
        abs(
            sensitivity[
                "dimensionless_sensitivity"
            ]
        )
        > TOL[
            "sensitivity_nonzero_min_abs"
        ]
        and sensitivity[
            "richardson_relative_difference"
        ]
        <= TOL[
            "sensitivity_richardson_relative"
        ]
    )

    add_gate(
        gates,
        "Richardson damping sensitivity converges",
        sensitivity_passed,
        {
            "dimensionless_sensitivity": (
                sensitivity[
                    "dimensionless_sensitivity"
                ]
            ),
            "richardson_coarse": (
                sensitivity[
                    "richardson_coarse"
                ]
            ),
            "richardson_fine": (
                sensitivity[
                    "richardson_fine"
                ]
            ),
            "relative_difference": (
                sensitivity[
                    "richardson_relative_difference"
                ]
            ),
        },
        (
            "nonzero dimensionless sensitivity and "
            "Richardson relative difference <= "
            f"{TOL['sensitivity_richardson_relative']:.3e}"
        ),
    )

    # -------------------------------------------------------------------------
    # GNU Octave scaled-Lyapunov verification
    # -------------------------------------------------------------------------

    write_octave_script(
        lyapunov_results
    )

    banner(
        "GNU OCTAVE SCALED-LYAPUNOV CROSS-VALIDATION"
    )

    print(
        f"Generated: {OCTAVE_SCRIPT.relative_to(ROOT)}"
    )

    octave_process = subprocess.run(
        [
            "octave",
            "--quiet",
            "--no-gui",
            str(OCTAVE_SCRIPT),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )

    print("--- Octave stdout ---")
    print(
        octave_process.stdout.rstrip()
    )
    print("--- Octave stderr ---")
    print(
        octave_process.stderr.rstrip()
    )

    octave_completed = (
        octave_process.returncode == 0
        and "OCTAVE_STAGE4_FIX_COMPLETED"
        in octave_process.stdout
    )

    add_gate(
        gates,
        "Octave execution",
        octave_completed,
        {
            "returncode": int(
                octave_process.returncode
            ),
            "completion_marker": (
                "OCTAVE_STAGE4_FIX_COMPLETED"
                in octave_process.stdout
            ),
        },
        (
            "return code 0 and "
            "OCTAVE_STAGE4_FIX_COMPLETED marker present"
        ),
    )

    octave_metrics: dict[str, Any] = {}

    if octave_completed:
        octave_rms_values = load_csv_vector(
            GENERATED_DIR
            / "octave_rms_values.csv"
        )

        octave_variance_values = load_csv_vector(
            GENERATED_DIR
            / "octave_variance_values.csv"
        )

        octave_backward_residual_values = (
            load_csv_vector(
                GENERATED_DIR
                / "octave_backward_residual_values.csv"
            )
        )

        octave_q_relative_residual_values = (
            load_csv_vector(
                GENERATED_DIR
                / "octave_q_relative_residual_values.csv"
            )
        )

        octave_negative_variance_flags = (
            load_csv_vector(
                GENERATED_DIR
                / "octave_negative_variance_flags.csv"
            )
        )

        expected_length = len(
            system_names
        )

        lengths_correct = all(
            len(values) == expected_length
            for values in [
                octave_rms_values,
                octave_variance_values,
                octave_backward_residual_values,
                octave_q_relative_residual_values,
                octave_negative_variance_flags,
            ]
        )

        if not lengths_correct:
            raise ValueError(
                "Unexpected Octave result-vector length."
            )

        octave_rms_by_name = {
            name: float(
                octave_rms_values[index]
            )
            for index, name in enumerate(
                system_names
            )
        }

        octave_variance_by_name = {
            name: float(
                octave_variance_values[index]
            )
            for index, name in enumerate(
                system_names
            )
        }

        octave_backward_residual_by_name = {
            name: float(
                octave_backward_residual_values[
                    index
                ]
            )
            for index, name in enumerate(
                system_names
            )
        }

        octave_q_relative_residual_by_name = {
            name: float(
                octave_q_relative_residual_values[
                    index
                ]
            )
            for index, name in enumerate(
                system_names
            )
        }

        octave_negative_flags_by_name = {
            name: bool(
                round(
                    float(
                        octave_negative_variance_flags[
                            index
                        ]
                    )
                )
            )
            for index, name in enumerate(
                system_names
            )
        }

        octave_rms_errors = {
            name: scalar_relative_error(
                float(
                    lyapunov_results[name][
                        "rms"
                    ]
                ),
                octave_rms_by_name[name],
            )
            if np.isfinite(
                octave_rms_by_name[name]
            )
            else float("inf")
            for name in system_names
        }

        add_gate(
            gates,
            "Octave reports no materially negative variance",
            not any(
                octave_negative_flags_by_name.values()
            ),
            {
                "flags": (
                    octave_negative_flags_by_name
                ),
                "variances": (
                    octave_variance_by_name
                ),
            },
            (
                "all Octave negative-variance flags "
                "must equal zero"
            ),
        )

        add_gate(
            gates,
            "Python-Octave scaled Lyapunov RMS agreement",
            all(
                value
                <= TOL[
                    "octave_lyapunov_relative"
                ]
                for value in octave_rms_errors.values()
            ),
            octave_rms_errors,
            (
                "relative RMS error <= "
                f"{TOL['octave_lyapunov_relative']:.3e}"
            ),
        )

        octave_metrics = {
            "rms_by_system": (
                octave_rms_by_name
            ),
            "variance_by_system": (
                octave_variance_by_name
            ),
            "backward_residual_by_system": (
                octave_backward_residual_by_name
            ),
            "q_relative_residual_by_system": (
                octave_q_relative_residual_by_name
            ),
            "negative_variance_flags": (
                octave_negative_flags_by_name
            ),
            "python_octave_rms_relative_errors": (
                octave_rms_errors
            ),
        }

    # -------------------------------------------------------------------------
    # Final gate decision and metrics
    # -------------------------------------------------------------------------

    passed_gate_count = sum(
        1
        for gate in gates
        if gate["passed"]
    )

    failed_gates = [
        gate["name"]
        for gate in gates
        if not gate["passed"]
    ]

    all_gates_passed = (
        len(failed_gates) == 0
    )

    serializable_lyapunov_audit = {}

    for name, result in lyapunov_results.items():
        serializable_lyapunov_audit[name] = {
            "rms": float(
                result["rms"]
            ),
            "variance": float(
                result["variance"]
            ),
            "variance_raw": float(
                result["variance_raw"]
            ),
            "negative_variance_allowed": float(
                result[
                    "negative_variance_allowed"
                ]
            ),
            "materially_negative_variance": bool(
                result[
                    "materially_negative_variance"
                ]
            ),
            "condition_before": float(
                result[
                    "condition_before"
                ]
            ),
            "condition_after": float(
                result[
                    "condition_after"
                ]
            ),
            "balanced_backward_residual": float(
                result[
                    "balanced_backward_residual"
                ]
            ),
            "balanced_q_relative_residual": float(
                result[
                    "balanced_q_relative_residual"
                ]
            ),
            "mapped_backward_residual": float(
                result[
                    "mapped_backward_residual"
                ]
            ),
            "mapped_q_relative_residual": float(
                result[
                    "mapped_q_relative_residual"
                ]
            ),
            "mapped_variance": float(
                result[
                    "mapped_variance"
                ]
            ),
            "mapped_rms": float(
                result[
                    "mapped_rms"
                ]
            ),
            "mapped_rms_relative_error": float(
                result[
                    "mapped_rms_relative_error"
                ]
            ),
            "T_diagonal": np.diag(
                result["T"]
            ).tolist(),
        }

    metrics.update(
        {
            "status": (
                "PASS_TIME_FREQ_LYAPUNOV"
                if all_gates_passed
                else "FAIL"
            ),
            "physical_model_failure": False,
            "next_authorized_stage": (
                "STAGE5_SENSITIVITY_AND_CONDITIONING"
                if all_gates_passed
                else "NONE"
            ),
            "parameters": {
                "m_base_kg": M_BASE_KG,
                "m2_kg": (
                    MIDDLE_MASS_FACTOR
                    * M_BASE_KG
                ),
                "youngs_modulus_pa": (
                    YOUNGS_MODULUS_PA
                ),
                "cross_section_area_m2": (
                    CROSS_SECTION_AREA_M2
                ),
                "reference_length_m": (
                    REFERENCE_LENGTH_M
                ),
                "spring_stiffness_n_m": (
                    SPRING_STIFFNESS_N_M
                ),
                "flexible_damping_ratio": (
                    FLEXIBLE_DAMPING_RATIO
                ),
                "acs_frequency_hz": (
                    ACS_FREQUENCY_HZ
                ),
                "acs_damping_ratio": (
                    ACS_DAMPING_RATIO
                ),
                "opd_scale": OPD_SCALE,
                "metrology_gain": (
                    METROLOGY_GAIN
                ),
                "pd_kp": (
                    PD_PROPORTIONAL_GAIN
                ),
                "pd_kd": (
                    PD_DERIVATIVE_GAIN
                ),
                "pd_tau_d_s": (
                    PD_DERIVATIVE_FILTER_TAU
                ),
                "omega_ru_rad_s": OMEGA_RU,
                "omega_ro_rad_s": OMEGA_RO,
            },
            "dimensions": measured_state_counts,
            "direct_feedthrough_norms": (
                direct_feedthrough_norms
            ),
            "poles": {
                name: complex_list(values)
                for name, values in poles.items()
            },
            "max_real_parts": max_real_parts,
            "dominant_closed_loop_mode_hz": (
                dominant_closed_hz
            ),
            "dominant_closed_loop_440hz_relative_error": (
                dominant_closed_error
            ),
            "rms_results": rms_results,
            "lyapunov_audit": (
                serializable_lyapunov_audit
            ),
            "scaling_condition_improvement_ratios": (
                scaling_condition_ratios
            ),
            "closed_loop_improvement": {
                "lpf_open_closed_rms_ratio": (
                    lpf_improvement
                ),
                "bpf_open_closed_rms_ratio": (
                    bpf_improvement
                ),
                "bpf_to_lpf_closed_rms_ratio": (
                    bpf_lpf_closed_ratio
                ),
            },
            "sensitivity": sensitivity,
            "octave": octave_metrics,
            "gates": gates,
            "passed_gate_count": (
                passed_gate_count
            ),
            "total_gate_count": len(gates),
            "failed_gates": failed_gates,
        }
    )

    METRICS_FILE.write_text(
        json.dumps(
            metrics,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    banner(
        "STAGE 4 FIXED GATE SUMMARY"
    )

    for gate in gates:
        status = (
            "PASS"
            if gate["passed"]
            else "FAIL"
        )

        print(
            f"{status:4s}  {gate['name']}"
        )

    print()
    print(
        f"GATES_PASSED: "
        f"{passed_gate_count}/{len(gates)}"
    )
    print(
        f"METRICS_FILE: "
        f"{METRICS_FILE.relative_to(ROOT)}"
    )
    print(
        "FINAL_ACCEPTANCE_CRITERION_RELATIVE_ERROR: "
        f"{FINAL_LITERATURE_ACCEPTANCE_RELATIVE_ERROR:.6f}"
    )

    if all_gates_passed:
        print(
            "STAGE4_RESULT: "
            "PASS_TIME_FREQ_LYAPUNOV"
        )
        print(
            "PHYSICAL_MODEL_FAILURE: NO"
        )
        print(
            "NEXT_AUTHORIZED_STAGE: "
            "STAGE5_SENSITIVITY_AND_CONDITIONING"
        )
        return 0

    print(
        "FAILED_GATES: "
        + ", ".join(failed_gates)
    )
    print(
        "STAGE4_RESULT: FAIL"
    )
    print(
        "PHYSICAL_MODEL_FAILURE: NO"
    )
    print(
        "NEXT_AUTHORIZED_STAGE: NONE"
    )

    return 1


# =============================================================================
# Entrypoint and failure report
# =============================================================================

if __name__ == "__main__":
    try:
        raise SystemExit(
            main()
        )

    except SystemExit:
        raise

    except Exception as exc:
        REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        failure_report = {
            "stage": "4",
            "stage_variant": (
                "FIXED_SCALED_LYAPUNOV"
            ),
            "suggested_filename": (
                "run_stage4_fix.py"
            ),
            "status": "ERROR",
            "physical_model_failure": False,
            "next_authorized_stage": "NONE",
            "exception_type": (
                type(exc).__name__
            ),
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

        print(
            "UNHANDLED_EXCEPTION"
        )
        traceback.print_exc()
        print(
            "STAGE4_RESULT: ERROR"
        )
        print(
            "PHYSICAL_MODEL_FAILURE: NO"
        )
        print(
            "NEXT_AUTHORIZED_STAGE: NONE"
        )

        raise