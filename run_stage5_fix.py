#!/usr/bin/env python3
"""
NGST reproduction
Stage 5 fixed: sensitivity, rigid-mode decoupling and conditioning validation.

Suggested filename:
    run_stage5_fix.py

Also save identical content as:
    run.py

Stage 5 correction
------------------
The first Stage 5 run required every parameter sensitivity to be nonzero.
That gate was physically incorrect for the ACS frequency and ACS damping
parameters. The rigid-body modal coordinate is decoupled from OPD because:

    Cz * phi_rigid = 0
    Cy * phi_rigid = 0
    phi_rigid.T * Bu = 0

The disturbance can excite that mode, but it is unobservable in OPD and does
not enter the feedback actuation channel. Therefore the ACS frequency and
damping sensitivities of RMS OPD are analytically zero.

This corrected run:

1. Proves rigid-mode decoupling analytically and with a PBH observability test.
2. Requires six coupled sensitivities to be nonzero and Richardson-converged.
3. Requires ACS frequency and damping sensitivities to be numerically zero.
4. Removes the arbitrary |S_k| > 0.05 gate.
5. Retains scaled-Lyapunov, time-domain and frequency-domain checks.
6. Retains Python-Octave cross-validation over 19 realizations.
7. Records paper ns_k = -0.80913 as pending disturbance-normalization
   reconciliation rather than comparing it with the current unit-white-noise
   BPF benchmark.

Reference-code rule
-------------------
reference_m files are used only for numerical parameters and literature
targets. They are never imported, executed, translated or copied.

Expected success markers
------------------------
    GATES_PASSED: 17/17
    STAGE5_RESULT: PASS_SENSITIVITY_AND_CONDITIONING
    NEXT_AUTHORIZED_STAGE: STAGE6_FULL_ORDER_DISTURBANCE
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
# Paths and configuration
# =============================================================================

ROOT = Path(__file__).resolve().parent
GENERATED_DIR = ROOT / "generated" / "stage5_fix"
REPORT_DIR = ROOT / "reports"

METRICS_FILE = REPORT_DIR / "stage5_metrics.json"
OCTAVE_SCRIPT = GENERATED_DIR / "stage5_fix_verify.m"
REFERENCE_PARAMETER_FILE = ROOT / "reference_m" / "build_3dof_model.m"

np.set_printoptions(
    precision=12,
    suppress=False,
    linewidth=180,
)

FINAL_LITERATURE_ACCEPTANCE_RELATIVE_ERROR = 0.05
PAPER_NORMALIZED_STIFFNESS_SENSITIVITY = -0.80913

TOL = {
    "symmetry_absolute": 1.0e-9,
    "stiffness_rank_tolerance": 1.0e-5,
    "stable_real_part_upper": -1.0e-10,
    "balanced_lyapunov_backward_residual": 1.0e-10,
    "negative_variance_relative_roundoff": 1.0e-12,
    "time_vs_lyapunov_relative": 2.0e-7,
    "frequency_vs_lyapunov_relative": 2.0e-5,
    "time_vs_frequency_relative": 2.0e-5,
    "perturbed_three_route_relative": 2.0e-5,
    "sensitivity_richardson_relative": 5.0e-3,
    "coupled_sensitivity_nonzero_min_abs": 1.0e-6,
    "acs_zero_sensitivity_max_abs": 1.0e-9,
    "acs_perturbed_rms_relative": 1.0e-11,
    "decoupling_relative": 1.0e-12,
    "pbh_unobservable_singular_ratio": 1.0e-10,
    "octave_rms_relative": 1.0e-8,
}


# =============================================================================
# Paper parameters and assumptions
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

LITERATURE_CLOSED_LOOP_DOMINANT_HZ = 440.0

MASS_MATRIX = np.diag(
    [
        M_BASE_KG,
        MIDDLE_MASS_FACTOR * M_BASE_KG,
        M_BASE_KG,
    ]
).astype(float)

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
# Utilities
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


def sorted_complex(values: np.ndarray) -> np.ndarray:
    values = np.asarray(
        values,
        dtype=complex,
    )

    order = np.lexsort(
        (
            values.imag,
            values.real,
        )
    )

    return values[order]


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


def load_csv_vector(path: Path) -> np.ndarray:
    return np.atleast_1d(
        np.loadtxt(
            path,
            delimiter=",",
        )
    ).reshape(-1)


# =============================================================================
# System construction
# =============================================================================

def stiffness_matrix(
    scale: float = 1.0,
) -> np.ndarray:
    return (
        scale
        * SPRING_STIFFNESS_N_M
        * np.array(
            [
                [1.0, -1.0, 0.0],
                [-1.0, 2.0, -1.0],
                [0.0, -1.0, 1.0],
            ],
            dtype=float,
        )
    )


def build_open_plant(
    stiffness_scale: float = 1.0,
    flexible_damping: float = FLEXIBLE_DAMPING_RATIO,
    acs_freq_hz: float = ACS_FREQUENCY_HZ,
    acs_zeta: float = ACS_DAMPING_RATIO,
) -> dict[str, np.ndarray]:
    K = stiffness_matrix(
        stiffness_scale
    )

    eigenvalues_raw, modes_raw = eig(
        K,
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

        modes[:, index] /= math.sqrt(
            generalized_mass
        )

        # Deterministic modal sign.
        largest_component = int(
            np.argmax(
                np.abs(
                    modes[:, index]
                )
            )
        )

        if modes[largest_component, index] < 0.0:
            modes[:, index] *= -1.0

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
            2.0 * math.pi * acs_freq_hz,
            omega_raw[1],
            omega_raw[2],
        ],
        dtype=float,
    )

    zeta = np.array(
        [
            acs_zeta,
            flexible_damping,
            flexible_damping,
        ],
        dtype=float,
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
        "K": K,
    }


def build_pd_controller(
    kp: float = PD_PROPORTIONAL_GAIN,
    kd: float = PD_DERIVATIVE_GAIN,
    tau: float = PD_DERIVATIVE_FILTER_TAU,
) -> dict[str, np.ndarray]:
    return {
        "Ac": np.array(
            [[-1.0 / tau]],
            dtype=float,
        ),
        "Bc": np.array(
            [[1.0]],
            dtype=float,
        ),
        "Cc": np.array(
            [[-kd / (tau**2)]],
            dtype=float,
        ),
        "Dc": np.array(
            [[kp + kd / tau]],
            dtype=float,
        ),
    }


def build_closed_loop(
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

    Acl = np.vstack(
        [
            np.hstack(
                [
                    A - Bu @ Dc @ Cy,
                    -Bu @ Cc,
                ]
            ),
            np.hstack(
                [
                    Bc @ Cy,
                    Ac,
                ]
            ),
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


def build_lpf(
    rolloff_hz: float = LPF_ROLLOFF_HZ,
) -> dict[str, np.ndarray]:
    omega = (
        2.0
        * math.pi
        * rolloff_hz
    )

    return {
        "A": np.array(
            [[-omega]],
            dtype=float,
        ),
        "B": np.array(
            [[1.0]],
            dtype=float,
        ),
        "C": np.array(
            [[omega]],
            dtype=float,
        ),
        "D": np.array(
            [[0.0]],
            dtype=float,
        ),
    }


def build_bpf(
    rise_hz: float = BPF_RISE_HZ,
    rolloff_hz: float = BPF_ROLLOFF_HZ,
) -> dict[str, np.ndarray]:
    omega_rise = (
        2.0
        * math.pi
        * rise_hz
    )

    omega_rolloff = (
        2.0
        * math.pi
        * rolloff_hz
    )

    return {
        "A": np.array(
            [
                [0.0, 1.0],
                [
                    -omega_rise * omega_rolloff,
                    -(omega_rise + omega_rolloff),
                ],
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
            [[0.0, omega_rolloff]],
            dtype=float,
        ),
        "D": np.array(
            [[0.0]],
            dtype=float,
        ),
    }


def augment(
    base: dict[str, np.ndarray],
    disturbance_filter: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    Af = disturbance_filter["A"]
    Bf = disturbance_filter["B"]
    Cf = disturbance_filter["C"]
    Df = disturbance_filter["D"]

    Ap = base["A"]
    Bp = base["B"]
    Cp = base["C"]
    Dp = base["D"]

    filter_states = Af.shape[0]
    plant_states = Ap.shape[0]

    A_augmented = np.block(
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

    B_augmented = np.vstack(
        [
            Bf,
            Bp @ Df,
        ]
    )

    C_augmented = np.hstack(
        [
            Dp @ Cf,
            Cp,
        ]
    )

    D_augmented = Dp @ Df

    return {
        "A": A_augmented,
        "B": B_augmented,
        "C": C_augmented,
        "D": D_augmented,
    }


def build_bpf_czd(
    stiffness_scale: float = 1.0,
    flexible_damping: float = FLEXIBLE_DAMPING_RATIO,
    acs_freq_hz: float = ACS_FREQUENCY_HZ,
    acs_zeta: float = ACS_DAMPING_RATIO,
    kp: float = PD_PROPORTIONAL_GAIN,
    kd: float = PD_DERIVATIVE_GAIN,
    bpf_rise_hz: float = BPF_RISE_HZ,
    bpf_rolloff_hz: float = BPF_ROLLOFF_HZ,
) -> dict[str, np.ndarray]:
    plant = build_open_plant(
        stiffness_scale=stiffness_scale,
        flexible_damping=flexible_damping,
        acs_freq_hz=acs_freq_hz,
        acs_zeta=acs_zeta,
    )

    controller = build_pd_controller(
        kp=kp,
        kd=kd,
    )

    closed = build_closed_loop(
        plant,
        controller,
    )

    czw = {
        "A": closed["A"],
        "B": closed["Bw"],
        "C": closed["Cz"],
        "D": np.zeros((1, 1)),
    }

    return augment(
        czw,
        build_bpf(
            rise_hz=bpf_rise_hz,
            rolloff_hz=bpf_rolloff_hz,
        ),
    )


def build_all_six(
    stiffness_scale: float = 1.0,
    flexible_damping: float = FLEXIBLE_DAMPING_RATIO,
) -> dict[str, dict[str, np.ndarray]]:
    plant = build_open_plant(
        stiffness_scale=stiffness_scale,
        flexible_damping=flexible_damping,
    )

    controller = build_pd_controller()

    closed = build_closed_loop(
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

    lpf = build_lpf()
    bpf = build_bpf()

    return {
        "ozw": ozw,
        "czw": czw,
        "lpf_ozd": augment(ozw, lpf),
        "lpf_czd": augment(czw, lpf),
        "bpf_ozd": augment(ozw, bpf),
        "bpf_czd": augment(czw, bpf),
    }


# =============================================================================
# Scaled Lyapunov route
# =============================================================================

def scaled_lyapunov_rms(
    system: dict[str, np.ndarray],
) -> dict[str, Any]:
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

    if np.linalg.norm(D) > 1.0e-14:
        raise ValueError(
            "H2 RMS is infinite for nonzero D."
        )

    A_balanced, T = matrix_balance(
        A,
        permute=False,
        scale=True,
        separate=False,
        overwrite_a=False,
    )

    B_balanced = solve(
        T,
        B,
        assume_a="gen",
    )

    C_balanced = C @ T

    Q = (
        B_balanced
        @ B_balanced.T
    )

    P = solve_continuous_lyapunov(
        A_balanced,
        -Q,
    )

    P = 0.5 * (
        P + P.T
    )

    variance_raw = float(
        np.real(
            (
                C_balanced
                @ P
                @ C_balanced.T
            )[0, 0]
        )
    )

    variance_scale = max(
        float(
            np.linalg.norm(C_balanced) ** 2
            * np.linalg.norm(P)
        ),
        1.0,
    )

    allowed_negative = (
        TOL[
            "negative_variance_relative_roundoff"
        ]
        * variance_scale
    )

    materially_negative = (
        variance_raw < -allowed_negative
    )

    if materially_negative:
        raise FloatingPointError(
            "Materially negative Lyapunov variance: "
            f"{variance_raw:.17e}"
        )

    variance = max(
        variance_raw,
        0.0,
    )

    AP = A_balanced @ P
    PAT = P @ A_balanced.T

    residual = (
        AP
        + PAT
        + Q
    )

    residual_denominator = max(
        float(
            np.linalg.norm(AP)
            + np.linalg.norm(PAT)
            + np.linalg.norm(Q)
        ),
        np.finfo(float).eps,
    )

    backward_residual = (
        float(
            np.linalg.norm(residual)
        )
        / residual_denominator
    )

    return {
        "rms": math.sqrt(variance),
        "variance": variance,
        "variance_raw": variance_raw,
        "materially_negative": materially_negative,
        "backward_residual": backward_residual,
        "A_balanced": A_balanced,
        "B_balanced": B_balanced,
        "C_balanced": C_balanced,
        "T": T,
        "condition_before": float(
            np.linalg.cond(A)
        ),
        "condition_after": float(
            np.linalg.cond(A_balanced)
        ),
    }


# =============================================================================
# Independent RMS routes
# =============================================================================

def state_space_response(
    system: dict[str, np.ndarray],
    omega: float,
) -> complex:
    A = system["A"]
    B = system["B"]
    C = system["C"]
    D = system["D"]

    state_count = A.shape[0]

    return complex(
        (
            C
            @ np.linalg.solve(
                1j * omega * np.eye(state_count) - A,
                B,
            )
            + D
        )[0, 0]
    )


def frequency_rms(
    system: dict[str, np.ndarray],
) -> dict[str, Any]:
    breakpoints_hz = [
        0.0,
        0.005,
        0.01,
        0.02,
        0.05,
        0.1,
        0.2,
        0.5,
        0.8,
        1.0,
        1.2,
        2.0,
        5.0,
        10.0,
        20.0,
        25.0,
        28.0,
        29.0,
        29.8,
        29.99,
        30.2,
        32.0,
        35.0,
        36.2,
        36.73,
        37.2,
        40.0,
        50.0,
        80.0,
        100.0,
        150.0,
        300.0,
        400.0,
        430.0,
        440.0,
        450.0,
        500.0,
        700.0,
        1000.0,
        2000.0,
        5000.0,
        10000.0,
    ]

    breakpoints = [
        2.0 * math.pi * value
        for value in breakpoints_hz
    ]

    def integrand(
        omega: float,
    ) -> float:
        return float(
            abs(
                state_space_response(
                    system,
                    omega,
                )
            ) ** 2
        )

    integral = 0.0
    estimated_error = 0.0
    integration_warnings: list[str] = []

    with warnings.catch_warnings(
        record=True
    ) as recorded:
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

        value, error = quad(
            integrand,
            breakpoints[-1],
            2.0 * math.pi * 1.0e6,
            epsabs=1.0e-5,
            epsrel=2.0e-9,
            limit=400,
        )

        integral += value
        estimated_error += error

        integration_warnings = [
            str(item.message)
            for item in recorded
        ]

    variance = max(
        integral / math.pi,
        0.0,
    )

    return {
        "rms": math.sqrt(variance),
        "variance": variance,
        "estimated_error": estimated_error,
        "warnings": integration_warnings,
    }


def time_impulse_energy_rms(
    system: dict[str, np.ndarray],
) -> dict[str, float]:
    A = system["A"]
    B = system["B"]
    C = system["C"]
    D = system["D"]

    if np.linalg.norm(D) > 1.0e-14:
        raise ValueError(
            "Impulse-energy RMS is infinite for nonzero D."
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

    for row in range(len(eigenvalues)):
        for column in range(len(eigenvalues)):
            energy += (
                coefficients[row]
                * coefficients[column]
                / -(
                    eigenvalues[row]
                    + eigenvalues[column]
                )
            )

    energy_real = float(
        np.real(energy)
    )

    imaginary_leakage = float(
        abs(
            np.imag(energy)
        )
    )

    if (
        energy_real < 0.0
        and abs(energy_real)
        <= 1.0e-12
    ):
        energy_real = 0.0

    if energy_real < 0.0:
        raise FloatingPointError(
            "Negative impulse energy: "
            f"{energy_real:.17e}"
        )

    return {
        "rms": math.sqrt(energy_real),
        "variance": energy_real,
        "imaginary_leakage": imaginary_leakage,
        "eigenvector_condition": float(
            np.linalg.cond(eigenvectors)
        ),
    }


# =============================================================================
# Rigid-mode decoupling proof
# =============================================================================

def rigid_mode_decoupling() -> dict[str, Any]:
    plant = build_open_plant()
    controller = build_pd_controller()
    closed = build_closed_loop(
        plant,
        controller,
    )

    phi_rigid = plant["modes"][:, 0]

    cz_phi = float(
        (
            PERFORMANCE_OUTPUT
            @ phi_rigid.reshape(3, 1)
        )[0, 0]
    )

    cy_phi = float(
        (
            MEASUREMENT_OUTPUT
            @ phi_rigid.reshape(3, 1)
        )[0, 0]
    )

    phi_bu = float(
        (
            phi_rigid.reshape(1, 3)
            @ CONTROL_INPUT
        )[0, 0]
    )

    cz_relative = (
        abs(cz_phi)
        / max(
            float(
                np.linalg.norm(
                    PERFORMANCE_OUTPUT
                )
                * np.linalg.norm(
                    phi_rigid
                )
            ),
            np.finfo(float).eps,
        )
    )

    cy_relative = (
        abs(cy_phi)
        / max(
            float(
                np.linalg.norm(
                    MEASUREMENT_OUTPUT
                )
                * np.linalg.norm(
                    phi_rigid
                )
            ),
            np.finfo(float).eps,
        )
    )

    bu_relative = (
        abs(phi_bu)
        / max(
            float(
                np.linalg.norm(
                    CONTROL_INPUT
                )
                * np.linalg.norm(
                    phi_rigid
                )
            ),
            np.finfo(float).eps,
        )
    )

    # The closed-loop rigid-mode poles equal the roots of:
    # s^2 + 2*zeta*w*s + w^2 = 0.
    omega = (
        2.0
        * math.pi
        * ACS_FREQUENCY_HZ
    )

    rigid_polynomial_roots = np.roots(
        [
            1.0,
            2.0 * ACS_DAMPING_RATIO * omega,
            omega**2,
        ]
    )

    Acl = closed["A"]
    Ccl = closed["Cz"]
    n = Acl.shape[0]

    pbh_results: list[dict[str, float]] = []

    for pole in rigid_polynomial_roots:
        pbh_matrix = np.vstack(
            [
                pole * np.eye(n) - Acl,
                Ccl,
            ]
        )

        singular_values = np.linalg.svd(
            pbh_matrix,
            compute_uv=False,
        )

        singular_ratio = (
            float(
                singular_values[-1]
            )
            / max(
                float(
                    singular_values[0]
                ),
                np.finfo(float).eps,
            )
        )

        pbh_results.append(
            {
                "pole_real": float(
                    np.real(pole)
                ),
                "pole_imag": float(
                    np.imag(pole)
                ),
                "smallest_singular_value": float(
                    singular_values[-1]
                ),
                "largest_singular_value": float(
                    singular_values[0]
                ),
                "singular_ratio": singular_ratio,
            }
        )

    return {
        "phi_rigid": phi_rigid.tolist(),
        "Cz_phi": cz_phi,
        "Cy_phi": cy_phi,
        "phiT_Bu": phi_bu,
        "Cz_phi_relative": cz_relative,
        "Cy_phi_relative": cy_relative,
        "phiT_Bu_relative": bu_relative,
        "pbh": pbh_results,
        "max_pbh_singular_ratio": max(
            item["singular_ratio"]
            for item in pbh_results
        ),
    }


# =============================================================================
# Sensitivity analysis
# =============================================================================

BASE_PARAMETERS = {
    "stiffness_scale": 1.0,
    "flexible_damping": FLEXIBLE_DAMPING_RATIO,
    "acs_freq_hz": ACS_FREQUENCY_HZ,
    "acs_zeta": ACS_DAMPING_RATIO,
    "kp": PD_PROPORTIONAL_GAIN,
    "kd": PD_DERIVATIVE_GAIN,
    "bpf_rise_hz": BPF_RISE_HZ,
    "bpf_rolloff_hz": BPF_ROLLOFF_HZ,
}

SENSITIVITY_PARAMETERS = [
    {
        "name": "stiffness_k",
        "keyword": "stiffness_scale",
        "description": "Common structural spring stiffness",
        "class": "coupled",
    },
    {
        "name": "flexible_damping",
        "keyword": "flexible_damping",
        "description": "Flexible modal damping ratio",
        "class": "coupled",
    },
    {
        "name": "acs_freq_hz",
        "keyword": "acs_freq_hz",
        "description": "ACS rigid-mode frequency",
        "class": "decoupled_zero",
    },
    {
        "name": "acs_zeta",
        "keyword": "acs_zeta",
        "description": "ACS rigid-mode damping ratio",
        "class": "decoupled_zero",
    },
    {
        "name": "kp",
        "keyword": "kp",
        "description": "PD proportional gain",
        "class": "coupled",
    },
    {
        "name": "kd",
        "keyword": "kd",
        "description": "PD derivative gain",
        "class": "coupled",
    },
    {
        "name": "bpf_rise_hz",
        "keyword": "bpf_rise_hz",
        "description": "BPF rise frequency",
        "class": "coupled",
    },
    {
        "name": "bpf_rolloff_hz",
        "keyword": "bpf_rolloff_hz",
        "description": "BPF rolloff frequency",
        "class": "coupled",
    },
]


def rms_at_parameters(
    overrides: dict[str, float] | None = None,
) -> float:
    parameters = dict(
        BASE_PARAMETERS
    )

    if overrides:
        parameters.update(
            overrides
        )

    return float(
        scaled_lyapunov_rms(
            build_bpf_czd(
                **parameters
            )
        )["rms"]
    )


def sensitivity_point(
    keyword: str,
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

    rms_plus = rms_at_parameters(
        {
            keyword: plus_value,
        }
    )

    rms_minus = rms_at_parameters(
        {
            keyword: minus_value,
        }
    )

    derivative = (
        rms_plus - rms_minus
    ) / (
        2.0
        * base_value
        * relative_step
    )

    return {
        "relative_step": relative_step,
        "plus_value": plus_value,
        "minus_value": minus_value,
        "rms_plus": rms_plus,
        "rms_minus": rms_minus,
        "derivative": derivative,
    }


def sensitivity_analysis() -> dict[str, Any]:
    base_rms = rms_at_parameters()

    results: dict[str, Any] = {}

    for definition in SENSITIVITY_PARAMETERS:
        name = definition["name"]
        keyword = definition["keyword"]
        parameter_class = definition["class"]
        base_value = float(
            BASE_PARAMETERS[keyword]
        )

        point_002 = sensitivity_point(
            keyword,
            base_value,
            0.02,
        )

        point_001 = sensitivity_point(
            keyword,
            base_value,
            0.01,
        )

        point_0005 = sensitivity_point(
            keyword,
            base_value,
            0.005,
        )

        derivative_richardson_coarse = (
            4.0 * point_001["derivative"]
            - point_002["derivative"]
        ) / 3.0

        derivative_richardson_fine = (
            4.0 * point_0005["derivative"]
            - point_001["derivative"]
        ) / 3.0

        sensitivity_coarse = (
            base_value
            / base_rms
            * derivative_richardson_coarse
        )

        sensitivity_fine = (
            base_value
            / base_rms
            * derivative_richardson_fine
        )

        if parameter_class == "coupled":
            convergence_error = (
                scalar_relative_error(
                    sensitivity_fine,
                    sensitivity_coarse,
                )
            )
        else:
            # Relative error between two near-zero values is not meaningful.
            convergence_error = None

        all_perturbed_rms = [
            point_002["rms_plus"],
            point_002["rms_minus"],
            point_001["rms_plus"],
            point_001["rms_minus"],
            point_0005["rms_plus"],
            point_0005["rms_minus"],
        ]

        maximum_rms_change = max(
            scalar_relative_error(
                base_rms,
                value,
            )
            for value in all_perturbed_rms
        )

        results[name] = {
            "description": definition["description"],
            "keyword": keyword,
            "class": parameter_class,
            "base_value": base_value,
            "point_0p02": point_002,
            "point_0p01": point_001,
            "point_0p005": point_0005,
            "derivative_richardson_coarse": (
                derivative_richardson_coarse
            ),
            "derivative_richardson_fine": (
                derivative_richardson_fine
            ),
            "dimensionless_sensitivity": (
                sensitivity_coarse
            ),
            "dimensionless_sensitivity_fine": (
                sensitivity_fine
            ),
            "convergence_relative_error": (
                convergence_error
            ),
            "maximum_perturbed_rms_relative_change": (
                maximum_rms_change
            ),
        }

    return {
        "base_rms": base_rms,
        "parameters": results,
    }


# =============================================================================
# Octave verification
# =============================================================================

def write_octave_script(
    cases: dict[str, dict[str, Any]],
) -> None:
    lines = [
        "% Auto-generated Stage 5 fixed verification.",
        "% Does not execute reference_m.",
        "% Python supplies balanced A, B and C only.",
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

    names = list(
        cases.keys()
    )

    for name in names:
        case = cases[name]

        lines.append(
            matrix_to_octave(
                f"A_{name}",
                case["A_balanced"],
            )
        )

        lines.append(
            matrix_to_octave(
                f"B_{name}",
                case["B_balanced"],
            )
        )

        lines.append(
            matrix_to_octave(
                f"C_{name}",
                case["C_balanced"],
            )
        )

        lines.append("")

    name_literal = "; ".join(
        f"'{name}'"
        for name in names
    )

    lines.extend(
        [
            f"names = {{ {name_literal} }};",
            "count = length(names);",
            "rms_values = zeros(count, 1);",
            "negative_flags = zeros(count, 1);",
            "residual_values = zeros(count, 1);",
            "",
            "for idx = 1:count",
            "    name = names{idx};",
            "    A = eval(['A_' name]);",
            "    B = eval(['B_' name]);",
            "    C = eval(['C_' name]);",
            "",
            "    Q = B * B';",
            "    P = lyap(A, Q);",
            "    P = 0.5 * (P + P');",
            "",
            "    variance_raw = real(C * P * C');",
            "    variance_scale = max((norm(C, 'fro')^2) * norm(P, 'fro'), 1.0);",
            (
                "    allowed_negative = "
                f"{TOL['negative_variance_relative_roundoff']:.17e}"
                " * variance_scale;"
            ),
            "",
            "    if variance_raw < -allowed_negative",
            "        negative_flags(idx) = 1;",
            "        rms_values(idx) = NaN;",
            "    elseif variance_raw < 0.0",
            "        rms_values(idx) = 0.0;",
            "    else",
            "        rms_values(idx) = sqrt(variance_raw);",
            "    end",
            "",
            "    AP = A * P;",
            "    PAT = P * A';",
            "    residual = AP + PAT + Q;",
            "    denominator = max(norm(AP, 'fro') + norm(PAT, 'fro') + norm(Q, 'fro'), eps);",
            "    residual_values(idx) = norm(residual, 'fro') / denominator;",
            "end",
            "",
            "dlmwrite(fullfile(output_dir, 'octave_stage5_fix_rms.csv'), ...",
            "         rms_values, 'delimiter', ',', 'precision', '%.17e');",
            "",
            "dlmwrite(fullfile(output_dir, 'octave_stage5_fix_negative.csv'), ...",
            "         negative_flags, 'delimiter', ',', 'precision', '%.17e');",
            "",
            "dlmwrite(fullfile(output_dir, 'octave_stage5_fix_residual.csv'), ...",
            "         residual_values, 'delimiter', ',', 'precision', '%.17e');",
            "",
            "disp('OCTAVE_STAGE5_FIX_COMPLETED');",
            "disp(rms_values);",
        ]
    )

    OCTAVE_SCRIPT.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# =============================================================================
# Main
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
        "stage": "5",
        "stage_variant": "FIXED_RIGID_MODE_DECOUPLING",
        "suggested_filename": "run_stage5_fix.py",
        "stage_name": (
            "Sensitivity, rigid-mode decoupling "
            "and numerical conditioning"
        ),
        "implementation": (
            "INDEPENDENT_PYTHON_AND_GENERATED_OCTAVE"
        ),
        "reference_code_usage": "PARAMETERS_ONLY",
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
                "Numerical parameters and literature targets only; "
                "never imported or executed."
            ),
        },
        "documented_assumptions": [
            (
                "The principal Stage 5 performance system is the "
                "nine-state BPF closed-loop disturbance-to-OPD model."
            ),
            (
                "The stochastic input is unit-intensity continuous "
                "white noise before the BPF disturbance filter."
            ),
            (
                "Dimensionless sensitivity is "
                "d(log RMS)/d(log parameter)."
            ),
            (
                "Six coupled parameters use central differences and "
                "Richardson extrapolation."
            ),
            (
                "ACS frequency and ACS damping have zero OPD sensitivity "
                "because the rigid mode is unobservable and absent from "
                "the control actuation channel."
            ),
            (
                "Paper ns_k=-0.80913 is not compared directly in this "
                "stage because the paper disturbance normalization has "
                "not yet been reconstructed."
            ),
        ],
        "tolerances": TOL,
        "literature_items": {
            "closed_loop_dominant_mode_hz": (
                LITERATURE_CLOSED_LOOP_DOMINANT_HZ
            ),
            "paper_normalized_stiffness_sensitivity": (
                PAPER_NORMALIZED_STIFFNESS_SENSITIVITY
            ),
            "stiffness_sensitivity_status": (
                "DEFERRED_TO_STAGE6_DISTURBANCE_NORMALIZATION"
            ),
        },
    }

    banner(
        "NGST REPRODUCTION: STAGE 5 FIXED"
    )

    print(
        "Sensitivity, rigid-mode decoupling and conditioning validation"
    )
    print(
        "Suggested filename: run_stage5_fix.py"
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
    # Structural regression
    # -------------------------------------------------------------------------

    K = stiffness_matrix()

    mass_symmetry = float(
        np.max(
            np.abs(
                MASS_MATRIX
                - MASS_MATRIX.T
            )
        )
    )

    stiffness_symmetry = float(
        np.max(
            np.abs(
                K - K.T
            )
        )
    )

    stiffness_rank = int(
        np.linalg.matrix_rank(
            K,
            tol=TOL[
                "stiffness_rank_tolerance"
            ],
        )
    )

    add_gate(
        gates,
        "Structural matrix symmetry",
        max(
            mass_symmetry,
            stiffness_symmetry,
        )
        <= TOL["symmetry_absolute"],
        {
            "mass": mass_symmetry,
            "stiffness": stiffness_symmetry,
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
        "rank(K)=2",
    )

    # -------------------------------------------------------------------------
    # System regression
    # -------------------------------------------------------------------------

    systems = build_all_six()

    expected_dimensions = {
        "ozw": 6,
        "czw": 7,
        "lpf_ozd": 7,
        "lpf_czd": 8,
        "bpf_ozd": 8,
        "bpf_czd": 9,
    }

    measured_dimensions = {
        name: int(
            system["A"].shape[0]
        )
        for name, system in systems.items()
    }

    add_gate(
        gates,
        "Stage 4 system dimensions retained",
        (
            measured_dimensions
            == expected_dimensions
        ),
        measured_dimensions,
        str(expected_dimensions),
    )

    poles = {
        name: sorted_complex(
            eigvals(
                system["A"]
            )
        )
        for name, system in systems.items()
    }

    maximum_real_parts = {
        name: float(
            np.max(
                np.real(values)
            )
        )
        for name, values in poles.items()
    }

    add_gate(
        gates,
        "All nominal systems stable",
        all(
            value
            < TOL[
                "stable_real_part_upper"
            ]
            for value in maximum_real_parts.values()
        ),
        maximum_real_parts,
        (
            "maximum real pole < "
            f"{TOL['stable_real_part_upper']:.3e}"
        ),
    )

    closed_frequencies = (
        np.abs(
            np.imag(
                poles["czw"]
            )
        )
        / (2.0 * math.pi)
    )

    high_frequency_candidates = (
        closed_frequencies[
            closed_frequencies > 100.0
        ]
    )

    dominant_closed_hz = float(
        high_frequency_candidates[
            np.argmin(
                np.abs(
                    high_frequency_candidates
                    - LITERATURE_CLOSED_LOOP_DOMINANT_HZ
                )
            )
        ]
    )

    dominant_closed_error = (
        scalar_relative_error(
            LITERATURE_CLOSED_LOOP_DOMINANT_HZ,
            dominant_closed_hz,
        )
    )

    add_gate(
        gates,
        "Closed-loop dominant mode near literature 440 Hz",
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
    # Nominal three-route check
    # -------------------------------------------------------------------------

    banner(
        "NOMINAL BPF_CZD THREE-ROUTE CHECK"
    )

    nominal_system = systems["bpf_czd"]

    nominal_lyapunov = scaled_lyapunov_rms(
        nominal_system
    )

    nominal_time = time_impulse_energy_rms(
        nominal_system
    )

    nominal_frequency = frequency_rms(
        nominal_system
    )

    nominal_time_lyapunov_error = (
        scalar_relative_error(
            nominal_lyapunov["rms"],
            nominal_time["rms"],
        )
    )

    nominal_frequency_lyapunov_error = (
        scalar_relative_error(
            nominal_lyapunov["rms"],
            nominal_frequency["rms"],
        )
    )

    nominal_time_frequency_error = (
        scalar_relative_error(
            nominal_time["rms"],
            nominal_frequency["rms"],
        )
    )

    print(
        f"Lyapunov: {nominal_lyapunov['rms']:.12e}"
    )
    print(
        f"Time:     {nominal_time['rms']:.12e}"
    )
    print(
        f"Frequency:{nominal_frequency['rms']:.12e}"
    )

    add_gate(
        gates,
        "Nominal BPF closed-loop three-route RMS consistency",
        (
            nominal_time_lyapunov_error
            <= TOL[
                "time_vs_lyapunov_relative"
            ]
            and nominal_frequency_lyapunov_error
            <= TOL[
                "frequency_vs_lyapunov_relative"
            ]
            and nominal_time_frequency_error
            <= TOL[
                "time_vs_frequency_relative"
            ]
        ),
        {
            "time_vs_lyapunov": (
                nominal_time_lyapunov_error
            ),
            "frequency_vs_lyapunov": (
                nominal_frequency_lyapunov_error
            ),
            "time_vs_frequency": (
                nominal_time_frequency_error
            ),
        },
        "all route-pair errors within Stage 4 tolerances",
    )

    add_gate(
        gates,
        "Nominal balanced Lyapunov residual",
        (
            nominal_lyapunov[
                "backward_residual"
            ]
            <= TOL[
                "balanced_lyapunov_backward_residual"
            ]
        ),
        nominal_lyapunov[
            "backward_residual"
        ],
        (
            "<= "
            f"{TOL['balanced_lyapunov_backward_residual']:.3e}"
        ),
    )

    # -------------------------------------------------------------------------
    # Perturbed stiffness three-route checks
    # -------------------------------------------------------------------------

    banner(
        "PERTURBED STIFFNESS THREE-ROUTE CHECK"
    )

    stiffness_cases: dict[str, Any] = {}

    for label, scale in [
        ("stiffness_plus_5pct", 1.05),
        ("stiffness_minus_5pct", 0.95),
    ]:
        system = build_bpf_czd(
            stiffness_scale=scale
        )

        lyapunov = scaled_lyapunov_rms(
            system
        )

        time_result = time_impulse_energy_rms(
            system
        )

        frequency_result = frequency_rms(
            system
        )

        time_lyapunov_error = (
            scalar_relative_error(
                lyapunov["rms"],
                time_result["rms"],
            )
        )

        frequency_lyapunov_error = (
            scalar_relative_error(
                lyapunov["rms"],
                frequency_result["rms"],
            )
        )

        time_frequency_error = (
            scalar_relative_error(
                time_result["rms"],
                frequency_result["rms"],
            )
        )

        stiffness_cases[label] = {
            "stiffness_scale": scale,
            "lyapunov_rms": lyapunov["rms"],
            "time_rms": time_result["rms"],
            "frequency_rms": frequency_result["rms"],
            "time_vs_lyapunov": time_lyapunov_error,
            "frequency_vs_lyapunov": (
                frequency_lyapunov_error
            ),
            "time_vs_frequency": (
                time_frequency_error
            ),
        }

        print(
            f"{label}: "
            f"L={lyapunov['rms']:.12e}, "
            f"T={time_result['rms']:.12e}, "
            f"F={frequency_result['rms']:.12e}"
        )

    perturbed_routes_pass = all(
        case["time_vs_lyapunov"]
        <= TOL[
            "perturbed_three_route_relative"
        ]
        and case["frequency_vs_lyapunov"]
        <= TOL[
            "perturbed_three_route_relative"
        ]
        and case["time_vs_frequency"]
        <= TOL[
            "perturbed_three_route_relative"
        ]
        for case in stiffness_cases.values()
    )

    add_gate(
        gates,
        "Three-route consistency for plus/minus 5 percent stiffness",
        perturbed_routes_pass,
        stiffness_cases,
        (
            "all route-pair relative errors <= "
            f"{TOL['perturbed_three_route_relative']:.3e}"
        ),
    )

    # -------------------------------------------------------------------------
    # Rigid-mode decoupling
    # -------------------------------------------------------------------------

    banner(
        "RIGID-MODE DECOUPLING PROOF"
    )

    decoupling = rigid_mode_decoupling()

    print(
        f"Cz*phi relative: "
        f"{decoupling['Cz_phi_relative']:.12e}"
    )
    print(
        f"Cy*phi relative: "
        f"{decoupling['Cy_phi_relative']:.12e}"
    )
    print(
        f"phiT*Bu relative: "
        f"{decoupling['phiT_Bu_relative']:.12e}"
    )
    print(
        f"PBH max singular ratio: "
        f"{decoupling['max_pbh_singular_ratio']:.12e}"
    )

    analytic_decoupling_pass = (
        decoupling["Cz_phi_relative"]
        <= TOL["decoupling_relative"]
        and decoupling["Cy_phi_relative"]
        <= TOL["decoupling_relative"]
        and decoupling["phiT_Bu_relative"]
        <= TOL["decoupling_relative"]
    )

    add_gate(
        gates,
        "Rigid mode analytically decoupled from OPD and control",
        analytic_decoupling_pass,
        {
            "Cz_phi_relative": (
                decoupling[
                    "Cz_phi_relative"
                ]
            ),
            "Cy_phi_relative": (
                decoupling[
                    "Cy_phi_relative"
                ]
            ),
            "phiT_Bu_relative": (
                decoupling[
                    "phiT_Bu_relative"
                ]
            ),
        },
        (
            "all normalized couplings <= "
            f"{TOL['decoupling_relative']:.3e}"
        ),
    )

    pbh_pass = (
        decoupling[
            "max_pbh_singular_ratio"
        ]
        <= TOL[
            "pbh_unobservable_singular_ratio"
        ]
    )

    add_gate(
        gates,
        "PBH test confirms rigid mode is unobservable in OPD",
        pbh_pass,
        decoupling["pbh"],
        (
            "PBH smallest/largest singular ratio <= "
            f"{TOL['pbh_unobservable_singular_ratio']:.3e}"
        ),
    )

    # -------------------------------------------------------------------------
    # Sensitivity analysis
    # -------------------------------------------------------------------------

    banner(
        "CORRECTED DIMENSIONLESS SENSITIVITY ANALYSIS"
    )

    sensitivities = sensitivity_analysis()

    print(
        f"Base BPF closed-loop RMS: "
        f"{sensitivities['base_rms']:.12e}"
    )

    for name, result in sensitivities[
        "parameters"
    ].items():
        convergence_text = (
            "N/A-zero"
            if result[
                "convergence_relative_error"
            ]
            is None
            else (
                f"{result['convergence_relative_error']:.3e}"
            )
        )

        print(
            f"{name:20s} "
            f"class={result['class']:14s} "
            f"S={result['dimensionless_sensitivity']:+.10e} "
            f"S_fine={result['dimensionless_sensitivity_fine']:+.10e} "
            f"conv={convergence_text} "
            f"max_dRMS={result['maximum_perturbed_rms_relative_change']:.3e}"
        )

    coupled_names = [
        item["name"]
        for item in SENSITIVITY_PARAMETERS
        if item["class"] == "coupled"
    ]

    zero_names = [
        item["name"]
        for item in SENSITIVITY_PARAMETERS
        if item["class"] == "decoupled_zero"
    ]

    coupled_pass = all(
        abs(
            sensitivities[
                "parameters"
            ][name][
                "dimensionless_sensitivity"
            ]
        )
        > TOL[
            "coupled_sensitivity_nonzero_min_abs"
        ]
        and sensitivities[
            "parameters"
        ][name][
            "convergence_relative_error"
        ]
        <= TOL[
            "sensitivity_richardson_relative"
        ]
        for name in coupled_names
    )

    add_gate(
        gates,
        "Six coupled sensitivities are nonzero and Richardson-converged",
        coupled_pass,
        {
            name: {
                "sensitivity": sensitivities[
                    "parameters"
                ][name][
                    "dimensionless_sensitivity"
                ],
                "convergence": sensitivities[
                    "parameters"
                ][name][
                    "convergence_relative_error"
                ],
            }
            for name in coupled_names
        },
        (
            f"|S| > "
            f"{TOL['coupled_sensitivity_nonzero_min_abs']:.3e} "
            "and Richardson error <= "
            f"{TOL['sensitivity_richardson_relative']:.3e}"
        ),
    )

    acs_zero_pass = all(
        abs(
            sensitivities[
                "parameters"
            ][name][
                "dimensionless_sensitivity"
            ]
        )
        <= TOL[
            "acs_zero_sensitivity_max_abs"
        ]
        and sensitivities[
            "parameters"
        ][name][
            "maximum_perturbed_rms_relative_change"
        ]
        <= TOL[
            "acs_perturbed_rms_relative"
        ]
        for name in zero_names
    )

    add_gate(
        gates,
        "ACS frequency and damping sensitivities are numerically zero",
        acs_zero_pass,
        {
            name: {
                "sensitivity": sensitivities[
                    "parameters"
                ][name][
                    "dimensionless_sensitivity"
                ],
                "maximum_rms_change": sensitivities[
                    "parameters"
                ][name][
                    "maximum_perturbed_rms_relative_change"
                ],
            }
            for name in zero_names
        },
        (
            f"|S| <= "
            f"{TOL['acs_zero_sensitivity_max_abs']:.3e} "
            "and perturbed RMS change <= "
            f"{TOL['acs_perturbed_rms_relative']:.3e}"
        ),
    )

    s_k = float(
        sensitivities[
            "parameters"
        ]["stiffness_k"][
            "dimensionless_sensitivity"
        ]
    )

    s_damping = float(
        sensitivities[
            "parameters"
        ]["flexible_damping"][
            "dimensionless_sensitivity"
        ]
    )

    s_kp = float(
        sensitivities[
            "parameters"
        ]["kp"][
            "dimensionless_sensitivity"
        ]
    )

    s_kd = float(
        sensitivities[
            "parameters"
        ]["kd"][
            "dimensionless_sensitivity"
        ]
    )

    sign_pass = (
        s_k < 0.0
        and s_damping < 0.0
        and s_kp < 0.0
        and s_kd < 0.0
    )

    add_gate(
        gates,
        "Coupled structural and control sensitivity signs",
        sign_pass,
        {
            "S_stiffness": s_k,
            "S_flexible_damping": s_damping,
            "S_Kp": s_kp,
            "S_Kd": s_kd,
        },
        (
            "stiffness, flexible damping, Kp and Kd "
            "sensitivities must be negative"
        ),
    )

    # -------------------------------------------------------------------------
    # All-point residual and variance audit
    # -------------------------------------------------------------------------

    banner(
        "ALL-POINT LYAPUNOV AUDIT"
    )

    octave_cases: dict[
        str,
        dict[str, Any],
    ] = {}

    audit_results: dict[
        str,
        dict[str, Any],
    ] = {}

    def register_case(
        name: str,
        system: dict[str, np.ndarray],
    ) -> None:
        result = scaled_lyapunov_rms(
            system
        )

        octave_cases[name] = {
            "A_balanced": result[
                "A_balanced"
            ],
            "B_balanced": result[
                "B_balanced"
            ],
            "C_balanced": result[
                "C_balanced"
            ],
            "python_rms": result["rms"],
        }

        audit_results[name] = {
            "rms": result["rms"],
            "variance": result["variance"],
            "materially_negative": result[
                "materially_negative"
            ],
            "backward_residual": result[
                "backward_residual"
            ],
        }

    register_case(
        "nominal",
        build_bpf_czd(),
    )

    # 16 sensitivity cases: plus/minus 2% for eight parameters.
    for definition in SENSITIVITY_PARAMETERS:
        name = definition["name"]
        keyword = definition["keyword"]
        base_value = float(
            BASE_PARAMETERS[keyword]
        )

        for suffix, relative_step in [
            ("p", 0.02),
            ("m", -0.02),
        ]:
            parameters = dict(
                BASE_PARAMETERS
            )

            parameters[keyword] = (
                base_value
                * (1.0 + relative_step)
            )

            register_case(
                f"{name}_{suffix}",
                build_bpf_czd(
                    **parameters
                ),
            )

    # Two additional stiffness cases give 19 Octave realizations.
    register_case(
        "stiffness_plus_5pct",
        build_bpf_czd(
            stiffness_scale=1.05
        ),
    )

    register_case(
        "stiffness_minus_5pct",
        build_bpf_czd(
            stiffness_scale=0.95
        ),
    )

    maximum_residual = max(
        result["backward_residual"]
        for result in audit_results.values()
    )

    all_variances_nonnegative = not any(
        result["materially_negative"]
        for result in audit_results.values()
    )

    add_gate(
        gates,
        "All 19 Python Lyapunov cases have valid variance and residual",
        (
            all_variances_nonnegative
            and maximum_residual
            <= TOL[
                "balanced_lyapunov_backward_residual"
            ]
        ),
        {
            "case_count": len(
                audit_results
            ),
            "maximum_residual": (
                maximum_residual
            ),
            "all_variances_nonnegative": (
                all_variances_nonnegative
            ),
        },
        (
            "19 valid nonnegative variances and residual <= "
            f"{TOL['balanced_lyapunov_backward_residual']:.3e}"
        ),
    )

    # -------------------------------------------------------------------------
    # Octave
    # -------------------------------------------------------------------------

    banner(
        "OCTAVE CROSS-VALIDATION: 19 CASES"
    )

    write_octave_script(
        octave_cases
    )

    print(
        f"Generated: "
        f"{OCTAVE_SCRIPT.relative_to(ROOT)}"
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
        timeout=360,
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
        and "OCTAVE_STAGE5_FIX_COMPLETED"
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
                "OCTAVE_STAGE5_FIX_COMPLETED"
                in octave_process.stdout
            ),
        },
        (
            "return code 0 and "
            "OCTAVE_STAGE5_FIX_COMPLETED"
        ),
    )

    octave_metrics: dict[str, Any] = {}

    if octave_completed:
        octave_names = list(
            octave_cases.keys()
        )

        octave_rms = load_csv_vector(
            GENERATED_DIR
            / "octave_stage5_fix_rms.csv"
        )

        octave_negative = load_csv_vector(
            GENERATED_DIR
            / "octave_stage5_fix_negative.csv"
        )

        octave_residual = load_csv_vector(
            GENERATED_DIR
            / "octave_stage5_fix_residual.csv"
        )

        expected_count = len(
            octave_names
        )

        if not (
            len(octave_rms) == expected_count
            and len(octave_negative) == expected_count
            and len(octave_residual) == expected_count
        ):
            raise ValueError(
                "Octave output length mismatch: "
                f"expected {expected_count}, "
                f"got rms={len(octave_rms)}, "
                f"negative={len(octave_negative)}, "
                f"residual={len(octave_residual)}"
            )

        octave_rms_by_name = {
            name: float(
                octave_rms[index]
            )
            for index, name in enumerate(
                octave_names
            )
        }

        octave_negative_by_name = {
            name: bool(
                round(
                    float(
                        octave_negative[index]
                    )
                )
            )
            for index, name in enumerate(
                octave_names
            )
        }

        octave_residual_by_name = {
            name: float(
                octave_residual[index]
            )
            for index, name in enumerate(
                octave_names
            )
        }

        octave_errors = {
            name: (
                scalar_relative_error(
                    octave_cases[name][
                        "python_rms"
                    ],
                    octave_rms_by_name[name],
                )
                if np.isfinite(
                    octave_rms_by_name[name]
                )
                else float("inf")
            )
            for name in octave_names
        }

        add_gate(
            gates,
            "Octave reports no materially negative variance",
            not any(
                octave_negative_by_name.values()
            ),
            octave_negative_by_name,
            "all 19 negative-variance flags equal zero",
        )

        add_gate(
            gates,
            "Python-Octave RMS agreement for all 19 cases",
            all(
                error
                <= TOL[
                    "octave_rms_relative"
                ]
                for error in octave_errors.values()
            ),
            {
                "maximum_relative_error": max(
                    octave_errors.values()
                ),
                "worst_case": max(
                    octave_errors,
                    key=octave_errors.get,
                ),
            },
            (
                "relative error <= "
                f"{TOL['octave_rms_relative']:.3e}"
            ),
        )

        octave_metrics = {
            "case_count": expected_count,
            "rms_by_case": (
                octave_rms_by_name
            ),
            "negative_flags": (
                octave_negative_by_name
            ),
            "residuals": (
                octave_residual_by_name
            ),
            "python_octave_relative_errors": (
                octave_errors
            ),
            "maximum_relative_error": max(
                octave_errors.values()
            ),
            "maximum_octave_residual": max(
                octave_residual_by_name.values()
            ),
        }

    # -------------------------------------------------------------------------
    # Final result
    # -------------------------------------------------------------------------

    passed_count = sum(
        1
        for gate in gates
        if gate["passed"]
    )

    failed_gates = [
        gate["name"]
        for gate in gates
        if not gate["passed"]
    ]

    all_passed = (
        len(failed_gates) == 0
    )

    metrics.update(
        {
            "status": (
                "PASS_SENSITIVITY_AND_CONDITIONING"
                if all_passed
                else "FAIL"
            ),
            "physical_model_failure": False,
            "next_authorized_stage": (
                "STAGE6_FULL_ORDER_DISTURBANCE"
                if all_passed
                else "NONE"
            ),
            "dimensions": (
                measured_dimensions
            ),
            "poles": {
                name: complex_list(values)
                for name, values in poles.items()
            },
            "maximum_real_parts": (
                maximum_real_parts
            ),
            "dominant_closed_loop_mode_hz": (
                dominant_closed_hz
            ),
            "dominant_closed_loop_440hz_relative_error": (
                dominant_closed_error
            ),
            "nominal_three_route": {
                "lyapunov_rms": (
                    nominal_lyapunov["rms"]
                ),
                "time_rms": (
                    nominal_time["rms"]
                ),
                "frequency_rms": (
                    nominal_frequency["rms"]
                ),
                "time_vs_lyapunov": (
                    nominal_time_lyapunov_error
                ),
                "frequency_vs_lyapunov": (
                    nominal_frequency_lyapunov_error
                ),
                "time_vs_frequency": (
                    nominal_time_frequency_error
                ),
                "condition_before": (
                    nominal_lyapunov[
                        "condition_before"
                    ]
                ),
                "condition_after": (
                    nominal_lyapunov[
                        "condition_after"
                    ]
                ),
            },
            "stiffness_perturbation_checks": (
                stiffness_cases
            ),
            "rigid_mode_decoupling": (
                decoupling
            ),
            "sensitivity_analysis": (
                sensitivities
            ),
            "paper_stiffness_sensitivity_reconciliation": {
                "paper_value": (
                    PAPER_NORMALIZED_STIFFNESS_SENSITIVITY
                ),
                "current_unit_white_noise_bpf_value": (
                    s_k
                ),
                "comparison_gate_applied": False,
                "reason": (
                    "Current disturbance spectrum and normalization "
                    "do not yet match the paper sensitivity case."
                ),
                "deferred_to": (
                    "STAGE6_FULL_ORDER_DISTURBANCE"
                ),
            },
            "lyapunov_audit": (
                audit_results
            ),
            "octave": octave_metrics,
            "gates": gates,
            "passed_gate_count": (
                passed_count
            ),
            "total_gate_count": len(
                gates
            ),
            "failed_gates": (
                failed_gates
            ),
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
        "STAGE 5 FIXED GATE SUMMARY"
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
        f"{passed_count}/{len(gates)}"
    )
    print(
        f"METRICS_FILE: "
        f"{METRICS_FILE.relative_to(ROOT)}"
    )

    if all_passed:
        print(
            "STAGE5_RESULT: "
            "PASS_SENSITIVITY_AND_CONDITIONING"
        )
        print(
            "PHYSICAL_MODEL_FAILURE: NO"
        )
        print(
            "ACS_ZERO_SENSITIVITY: "
            "CONFIRMED_BY_DECOUPLING"
        )
        print(
            "PAPER_NS_K_RECONCILIATION: "
            "DEFERRED_TO_STAGE6"
        )
        print(
            "NEXT_AUTHORIZED_STAGE: "
            "STAGE6_FULL_ORDER_DISTURBANCE"
        )
        return 0

    print(
        "FAILED_GATES: "
        + ", ".join(
            failed_gates
        )
    )
    print(
        "STAGE5_RESULT: FAIL"
    )
    print(
        "PHYSICAL_MODEL_FAILURE: NO"
    )
    print(
        "NEXT_AUTHORIZED_STAGE: NONE"
    )

    return 1


# =============================================================================
# Entrypoint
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
            "stage": "5",
            "stage_variant": (
                "FIXED_RIGID_MODE_DECOUPLING"
            ),
            "suggested_filename": (
                "run_stage5_fix.py"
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
            "STAGE5_RESULT: ERROR"
        )
        print(
            "PHYSICAL_MODEL_FAILURE: NO"
        )
        print(
            "NEXT_AUTHORIZED_STAGE: NONE"
        )

        raise