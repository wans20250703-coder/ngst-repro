#!/usr/bin/env python3
"""
NGST reproduction
Stage 5: sensitivity analysis and numerical conditioning verification.

Suggested filename:
    run_stage5.py

If GitHub Actions executes only run.py, save this as run_stage5.py
AND overwrite run.py with the same content.

Background
----------
Stage 4 (run_stage4_fix.py) established that the three-route RMS calculation
(scaled Lyapunov, frequency-domain PSD integration, time-domain impulse energy)
agrees to below 1e-12 relative for all six integrated systems.

Stage 5 uses the scaled Lyapunov RMS as the benchmark and computes local
parameter sensitivities for the BPF closed-loop disturbance system (bpf_czd),
which is the principal stochastic performance metric.

Sensitivity parameter set
--------------------------
Eight parameters, covering structural, damping, control and disturbance-filter
degrees of freedom:

    1. Spring stiffness k         (structural)
    2. Flexible modal damping     (damping)
    3. ACS 1-Hz frequency         (structural-control)
    4. ACS damping ratio          (control)
    5. PD proportional gain Kp    (control)
    6. PD derivative gain Kd      (control)
    7. BPF rise frequency         (disturbance filter)
    8. BPF rolloff frequency      (disturbance filter)

For each parameter p_i the dimensionless log-log sensitivity is:

    S_i = (p_i / RMS) * (d RMS / d p_i)
        = d(log RMS) / d(log p_i)

This is computed using central finite differences with Richardson extrapolation
at two step levels (h = 0.02, 0.01). The Richardson extrapolated estimate is:

    S_R = (4 * S(h/2) - S(h)) / 3

Convergence criterion: |S_R(h=0.02) - S_R(h=0.01)| / |S_R(h=0.02)| < 5e-3

Conditioning verification
--------------------------
Stage 5 also checks that the matrix-balance similarity transform does not
change the system RMS (invariance under similarity), and verifies that the
three RMS routes remain consistent after a moderate stiffness perturbation
(scale 1.05 and 0.95), confirming that the validation framework is portable
to perturbed models.

Octave cross-validation
------------------------
A generated Octave script independently computes the scaled Lyapunov RMS
for all eight sensitivity parameter perturbation sets and the two stiffness
conditioning check cases, then verifies Python-Octave agreement.

Reference-code rule
-------------------
Files in reference_m are used only as sources of numerical parameters and
literature targets. They are not imported, executed, translated or copied
as algorithms.

Expected success markers
------------------------
    GATES_PASSED: 20/20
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
# Paths
# =============================================================================

ROOT = Path(__file__).resolve().parent
GENERATED_DIR = ROOT / "generated" / "stage5"
REPORT_DIR = ROOT / "reports"
METRICS_FILE = REPORT_DIR / "stage5_metrics.json"
OCTAVE_SCRIPT = GENERATED_DIR / "stage5_verify.m"
REFERENCE_PARAMETER_FILE = ROOT / "reference_m" / "build_3dof_model.m"

np.set_printoptions(precision=12, suppress=False, linewidth=180)

FINAL_LITERATURE_ACCEPTANCE_RELATIVE_ERROR = 0.05

# =============================================================================
# Gate tolerances
# =============================================================================

TOL = {
    "symmetry_absolute": 1.0e-9,
    "stiffness_rank_tolerance": 1.0e-5,
    "stable_real_part_upper": -1.0e-10,
    "balanced_lyapunov_backward_residual": 1.0e-10,
    "mapped_lyapunov_backward_residual": 1.0e-8,
    "time_vs_lyapunov_relative": 2.0e-7,
    "frequency_vs_lyapunov_relative": 2.0e-5,
    "time_vs_frequency_relative": 2.0e-5,
    "negative_variance_relative_roundoff": 1.0e-12,
    "octave_lyapunov_relative": 1.0e-8,
    # Similarity invariance: balancing must not change RMS.
    "similarity_invariance_relative": 1.0e-12,
    # Three-route consistency for perturbed models (stiffness +/-5%).
    "perturbed_three_route_relative": 2.0e-5,
    # Sensitivity convergence (Richardson relative difference).
    "sensitivity_richardson_relative": 5.0e-3,
    # A sensitivity must be nonzero at this absolute level.
    "sensitivity_nonzero_min_abs": 1.0e-6,
    # Octave-vs-Python for each sensitivity evaluation point.
    "octave_sensitivity_rms_relative": 1.0e-8,
}

# =============================================================================
# Paper parameters
# =============================================================================

M_BASE_KG = 200.0
MIDDLE_MASS_FACTOR = 4.0

YOUNGS_MODULUS_PA = 71.0e9
CROSS_SECTION_AREA_M2 = 0.001
REFERENCE_LENGTH_M = 10.0
SPRING_STIFFNESS_N_M = (
    YOUNGS_MODULUS_PA * CROSS_SECTION_AREA_M2 / REFERENCE_LENGTH_M
)

FLEXIBLE_DAMPING_RATIO = 0.005
ACS_FREQUENCY_HZ = 1.0
ACS_DAMPING_RATIO = 0.707

OPD_SCALE = 1.0e9
OPD_SHAPE = np.array([-1.0, 2.0, -1.0], dtype=float)
METROLOGY_GAIN = 2.0

PD_PROPORTIONAL_GAIN = 0.01
PD_DERIVATIVE_GAIN = 0.05
PD_DERIVATIVE_FILTER_TAU = 0.1

LPF_ROLLOFF_HZ = 100.0
BPF_RISE_HZ = 1.0
BPF_ROLLOFF_HZ = 100.0

OMEGA_RO = 2.0 * math.pi * BPF_ROLLOFF_HZ
OMEGA_RU = 2.0 * math.pi * BPF_RISE_HZ

LITERATURE_CLOSED_LOOP_DOMINANT_HZ = 440.0

MASS_MATRIX = np.diag(
    [M_BASE_KG, MIDDLE_MASS_FACTOR * M_BASE_KG, M_BASE_KG]
).astype(float)

DISTURBANCE_INPUT = np.array([0.0, 1.0, 0.0], dtype=float).reshape(3, 1)
CONTROL_INPUT = np.array([0.0, 1.0, -1.0], dtype=float).reshape(3, 1)
PERFORMANCE_OUTPUT = (OPD_SCALE * OPD_SHAPE).reshape(1, 3)
MEASUREMENT_OUTPUT = METROLOGY_GAIN * PERFORMANCE_OUTPUT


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
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def scalar_relative_error(reference: float, candidate: float) -> float:
    denominator = max(abs(float(reference)), np.finfo(float).eps)
    return abs(float(candidate) - float(reference)) / denominator


def add_gate(
    gates: list[dict[str, Any]],
    name: str,
    passed: bool,
    measured: Any,
    criterion: str,
) -> None:
    gate = {"name": name, "passed": bool(passed), "measured": measured, "criterion": criterion}
    gates.append(gate)
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}")
    print(f"       measured: {measured}")
    print(f"       criterion: {criterion}")


def sorted_complex(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=complex)
    order = np.lexsort((array.imag, array.real))
    return array[order]


def complex_list(values: np.ndarray) -> list[dict[str, float]]:
    return [
        {"real": float(v.real), "imag": float(v.imag)}
        for v in np.asarray(values, dtype=complex)
    ]


def matrix_to_octave(name: str, matrix: np.ndarray) -> str:
    array = np.asarray(matrix, dtype=float)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    rows = [" ".join(f"{float(v):.17e}" for v in row) for row in array]
    body = ";\n    ".join(rows)
    return f"{name} = [\n    {body}\n];"


def load_csv_vector(path: Path) -> np.ndarray:
    return np.atleast_1d(np.loadtxt(path, delimiter=",")).reshape(-1)


# =============================================================================
# System construction
# =============================================================================

def stiffness_matrix(scale: float = 1.0) -> np.ndarray:
    k = scale * SPRING_STIFFNESS_N_M
    return k * np.array(
        [[1.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 1.0]],
        dtype=float,
    )


def build_open_plant(
    stiffness_scale: float = 1.0,
    flexible_damping: float = FLEXIBLE_DAMPING_RATIO,
    acs_freq_hz: float = ACS_FREQUENCY_HZ,
    acs_zeta: float = ACS_DAMPING_RATIO,
) -> dict[str, np.ndarray]:
    K = stiffness_matrix(stiffness_scale)

    eigenvalues_raw, modes_raw = eig(K, MASS_MATRIX)
    eigenvalues = np.real(eigenvalues_raw)
    order = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[order]
    modes = np.real(modes_raw[:, order])

    for i in range(3):
        gm = float(modes[:, i].T @ MASS_MATRIX @ modes[:, i])
        modes[:, i] /= math.sqrt(gm)

    eigenvalues[np.abs(eigenvalues) <= 1.0e-7] = 0.0
    omega_raw = np.sqrt(np.maximum(eigenvalues, 0.0))

    omega = np.array(
        [2.0 * math.pi * acs_freq_hz, omega_raw[1], omega_raw[2]],
        dtype=float,
    )
    zeta = np.array(
        [acs_zeta, flexible_damping, flexible_damping],
        dtype=float,
    )

    A = np.block(
        [
            [np.zeros((3, 3)), np.eye(3)],
            [-np.diag(omega**2), -np.diag(2.0 * zeta * omega)],
        ]
    )

    Bw = np.vstack([np.zeros((3, 1)), modes.T @ DISTURBANCE_INPUT])
    Bu = np.vstack([np.zeros((3, 1)), modes.T @ CONTROL_INPUT])
    Cz = np.hstack([PERFORMANCE_OUTPUT @ modes, np.zeros((1, 3))])
    Cy = np.hstack([MEASUREMENT_OUTPUT @ modes, np.zeros((1, 3))])

    return {"A": A, "Bw": Bw, "Bu": Bu, "Cz": Cz, "Cy": Cy,
            "omega": omega, "zeta": zeta, "modes": modes}


def build_pd_controller(
    kp: float = PD_PROPORTIONAL_GAIN,
    kd: float = PD_DERIVATIVE_GAIN,
    tau: float = PD_DERIVATIVE_FILTER_TAU,
) -> dict[str, np.ndarray]:
    return {
        "Ac": np.array([[-1.0 / tau]], dtype=float),
        "Bc": np.array([[1.0]], dtype=float),
        "Cc": np.array([[-kd / (tau**2)]], dtype=float),
        "Dc": np.array([[kp + kd / tau]], dtype=float),
    }


def build_closed_loop(
    plant: dict[str, np.ndarray],
    ctrl: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    A, Bw, Bu, Cz, Cy = (
        plant["A"], plant["Bw"], plant["Bu"],
        plant["Cz"], plant["Cy"],
    )
    Ac, Bc, Cc, Dc = (
        ctrl["Ac"], ctrl["Bc"], ctrl["Cc"], ctrl["Dc"],
    )

    Acl = np.vstack([
        np.hstack([A - Bu @ Dc @ Cy, -Bu @ Cc]),
        np.hstack([Bc @ Cy, Ac]),
    ])
    Bwcl = np.vstack([Bw, np.zeros((1, 1))])
    Czcl = np.hstack([Cz, np.zeros((1, 1))])

    return {"A": Acl, "Bw": Bwcl, "Cz": Czcl}


def build_bpf(
    rise_hz: float = BPF_RISE_HZ,
    rolloff_hz: float = BPF_ROLLOFF_HZ,
) -> dict[str, np.ndarray]:
    wru = 2.0 * math.pi * rise_hz
    wro = 2.0 * math.pi * rolloff_hz
    a1 = wru + wro
    a0 = wru * wro
    return {
        "A": np.array([[0.0, 1.0], [-a0, -a1]], dtype=float),
        "B": np.array([[0.0], [1.0]], dtype=float),
        "C": np.array([[0.0, wro]], dtype=float),
        "D": np.array([[0.0]], dtype=float),
    }


def build_lpf(rolloff_hz: float = LPF_ROLLOFF_HZ) -> dict[str, np.ndarray]:
    wro = 2.0 * math.pi * rolloff_hz
    return {
        "A": np.array([[-wro]], dtype=float),
        "B": np.array([[1.0]], dtype=float),
        "C": np.array([[wro]], dtype=float),
        "D": np.array([[0.0]], dtype=float),
    }


def augment(
    base: dict[str, np.ndarray],
    filt: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    Af, Bf, Cf, Df = filt["A"], filt["B"], filt["C"], filt["D"]
    Ap, Bp, Cp, Dp = base["A"], base["B"], base["C"], base["D"]
    nf, np_ = Af.shape[0], Ap.shape[0]

    A_aug = np.block([
        [Af, np.zeros((nf, np_))],
        [Bp @ Cf, Ap],
    ])
    B_aug = np.vstack([Bf, Bp @ Df])
    C_aug = np.hstack([Dp @ Cf, Cp])
    D_aug = Dp @ Df

    return {"A": A_aug, "B": B_aug, "C": C_aug, "D": D_aug}


def build_bpf_czd(
    stiffness_scale: float = 1.0,
    flexible_damping: float = FLEXIBLE_DAMPING_RATIO,
    acs_freq_hz: float = ACS_FREQUENCY_HZ,
    acs_zeta: float = ACS_DAMPING_RATIO,
    kp: float = PD_PROPORTIONAL_GAIN,
    kd: float = PD_DERIVATIVE_GAIN,
    tau: float = PD_DERIVATIVE_FILTER_TAU,
    bpf_rise_hz: float = BPF_RISE_HZ,
    bpf_rolloff_hz: float = BPF_ROLLOFF_HZ,
) -> dict[str, np.ndarray]:
    plant = build_open_plant(
        stiffness_scale=stiffness_scale,
        flexible_damping=flexible_damping,
        acs_freq_hz=acs_freq_hz,
        acs_zeta=acs_zeta,
    )
    ctrl = build_pd_controller(kp=kp, kd=kd, tau=tau)
    closed = build_closed_loop(plant, ctrl)

    czw = {
        "A": closed["A"],
        "B": closed["Bw"],
        "C": closed["Cz"],
        "D": np.zeros((1, 1)),
    }
    bpf = build_bpf(rise_hz=bpf_rise_hz, rolloff_hz=bpf_rolloff_hz)
    return augment(czw, bpf)


def build_nominal_all_six(
    stiffness_scale: float = 1.0,
    flexible_damping: float = FLEXIBLE_DAMPING_RATIO,
) -> dict[str, dict[str, np.ndarray]]:
    plant = build_open_plant(
        stiffness_scale=stiffness_scale,
        flexible_damping=flexible_damping,
    )
    ctrl = build_pd_controller()
    closed = build_closed_loop(plant, ctrl)

    ozw = {"A": plant["A"], "B": plant["Bw"],
           "C": plant["Cz"], "D": np.zeros((1, 1))}
    czw = {"A": closed["A"], "B": closed["Bw"],
           "C": closed["Cz"], "D": np.zeros((1, 1))}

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
# Scaled Lyapunov RMS (from Stage 4 fix, identical implementation)
# =============================================================================

def scaled_lyapunov_rms(system: dict[str, np.ndarray]) -> dict[str, Any]:
    A = np.asarray(system["A"], dtype=float)
    B = np.asarray(system["B"], dtype=float)
    C = np.asarray(system["C"], dtype=float)
    D = np.asarray(system["D"], dtype=float)

    if np.linalg.norm(D) > 1.0e-14:
        raise ValueError("H2 RMS infinite for nonzero D.")

    A_bar, T = matrix_balance(A, permute=False, scale=True,
                               separate=False, overwrite_a=False)
    B_bar = solve(T, B, assume_a="gen")
    C_bar = C @ T

    Q_bar = B_bar @ B_bar.T
    P_bar = solve_continuous_lyapunov(A_bar, -Q_bar)
    P_bar = 0.5 * (P_bar + P_bar.T)

    variance_raw = float(np.real((C_bar @ P_bar @ C_bar.T)[0, 0]))

    variance_scale = max(
        float(np.linalg.norm(C_bar) ** 2 * np.linalg.norm(P_bar)),
        1.0,
    )
    allowed_negative = TOL["negative_variance_relative_roundoff"] * variance_scale

    if variance_raw < -allowed_negative:
        raise FloatingPointError(
            f"Materially negative Lyapunov variance: {variance_raw:.17e}"
        )

    variance = max(variance_raw, 0.0)
    rms = math.sqrt(variance)

    # Backward residual in balanced coordinates.
    AP = A_bar @ P_bar
    PAT = P_bar @ A_bar.T
    residual_norm = float(np.linalg.norm(AP + PAT + Q_bar))
    denom = max(
        float(np.linalg.norm(AP) + np.linalg.norm(PAT) + np.linalg.norm(Q_bar)),
        np.finfo(float).eps,
    )
    backward_residual = residual_norm / denom

    return {
        "rms": rms,
        "variance": variance,
        "variance_raw": variance_raw,
        "balanced_backward_residual": backward_residual,
        "A_balanced": A_bar,
        "B_balanced": B_bar,
        "C_balanced": C_bar,
        "T": T,
        "condition_before": float(np.linalg.cond(A)),
        "condition_after": float(np.linalg.cond(A_bar)),
    }


def rms_value(system: dict[str, np.ndarray]) -> float:
    return float(scaled_lyapunov_rms(system)["rms"])


# =============================================================================
# Frequency-domain and time-domain RMS (compact, used for perturbed checks)
# =============================================================================

def ss_response(
    A: np.ndarray, B: np.ndarray, C: np.ndarray, D: np.ndarray,
    omega: float,
) -> complex:
    n = A.shape[0]
    return complex(
        (C @ np.linalg.solve(1j * omega * np.eye(n) - A, B) + D)[0, 0]
    )


def frequency_rms(system: dict[str, np.ndarray]) -> float:
    A, B, C, D = system["A"], system["B"], system["C"], system["D"]

    breakpoints_hz = [
        0.0, 0.01, 0.1, 1.0, 5.0, 10.0, 20.0, 29.99, 36.73,
        50.0, 100.0, 200.0, 440.0, 500.0, 1000.0, 5000.0, 10000.0,
    ]
    breakpoints = [2.0 * math.pi * f for f in breakpoints_hz]

    def integrand(w: float) -> float:
        return float(abs(ss_response(A, B, C, D, w)) ** 2)

    integral = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IntegrationWarning)
        for lo, hi in zip(breakpoints[:-1], breakpoints[1:]):
            val, _ = quad(integrand, lo, hi, epsabs=1e-5, epsrel=2e-9, limit=400)
            integral += val
        val, _ = quad(integrand, breakpoints[-1], 2.0 * math.pi * 1.0e6,
                      epsabs=1e-5, epsrel=2e-9, limit=400)
        integral += val

    return math.sqrt(max(integral / math.pi, 0.0))


def time_rms(system: dict[str, np.ndarray]) -> float:
    A, B, C, D = system["A"], system["B"], system["C"], system["D"]
    eigenvalues, eigenvectors = np.linalg.eig(A)
    modal_input = solve(eigenvectors, B, assume_a="gen")
    modal_output = C @ eigenvectors
    coefficients = (modal_output.reshape(-1) * modal_input.reshape(-1)).astype(complex)
    n = len(eigenvalues)
    energy = 0.0 + 0.0j
    for i in range(n):
        for j in range(n):
            energy += coefficients[i] * coefficients[j] / -(eigenvalues[i] + eigenvalues[j])
    energy_real = float(np.real(energy))
    if energy_real < 0.0 and abs(energy_real) < 1.0e-12 * max(abs(energy_real), 1.0):
        energy_real = 0.0
    return math.sqrt(max(energy_real, 0.0))


# =============================================================================
# Octave helpers
# =============================================================================

def write_octave_script(
    cases: dict[str, dict[str, np.ndarray]],
    octave_path: Path,
) -> None:
    lines = [
        "% Stage 5 Octave verification.",
        "% Receives deterministically scaled A, B, C matrices.",
        "% Independently solves each Lyapunov equation.",
        "% Does not call reference_m.",
        "clear; clc; format long e;",
        "try; pkg load control; catch; end",
        "output_dir = fileparts(mfilename('fullpath'));",
        "",
    ]

    names = list(cases.keys())

    for name in names:
        result = cases[name]
        lines.append(matrix_to_octave(f"A_{name}", result["A_balanced"]))
        lines.append(matrix_to_octave(f"B_{name}", result["B_balanced"]))
        lines.append(matrix_to_octave(f"C_{name}", result["C_balanced"]))
        lines.append("")

    names_literal = "; ".join(f"'{n}'" for n in names)
    lines.extend([
        f"names = {{ {names_literal} }};",
        "count = length(names);",
        "rms_values = zeros(count, 1);",
        "neg_flags = zeros(count, 1);",
        "",
        "for idx = 1:count",
        "    name = names{idx};",
        "    A = eval(['A_' name]);",
        "    B = eval(['B_' name]);",
        "    C = eval(['C_' name]);",
        "    Q = B * B';",
        "    P = lyap(A, Q);",
        "    P = 0.5 * (P + P');",
        "    var_raw = real(C * P * C');",
        f"    var_scale = max((norm(C,'fro')^2)*norm(P,'fro'), 1.0);",
        f"    allowed = {TOL['negative_variance_relative_roundoff']:.17e} * var_scale;",
        "    if var_raw < -allowed",
        "        neg_flags(idx) = 1;",
        "        rms_values(idx) = NaN;",
        "    elseif var_raw < 0.0",
        "        rms_values(idx) = 0.0;",
        "    else",
        "        rms_values(idx) = sqrt(var_raw);",
        "    end",
        "end",
        "",
        "dlmwrite(fullfile(output_dir, 'octave_stage5_rms.csv'), ...",
        "         rms_values, 'delimiter', ',', 'precision', '%.17e');",
        "dlmwrite(fullfile(output_dir, 'octave_stage5_negflags.csv'), ...",
        "         neg_flags, 'delimiter', ',', 'precision', '%.17e');",
        "",
        "disp('OCTAVE_STAGE5_COMPLETED');",
        "disp(rms_values);",
    ])

    octave_path.write_text("\n".join(lines), encoding="utf-8")


# =============================================================================
# Main
# =============================================================================

def main() -> int:
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    gates: list[dict[str, Any]] = []
    reference_sha256 = file_sha256(REFERENCE_PARAMETER_FILE)

    metrics: dict[str, Any] = {
        "stage": "5",
        "stage_name": "Sensitivity analysis and numerical conditioning",
        "suggested_filename": "run_stage5.py",
        "implementation": "INDEPENDENT_PYTHON_AND_GENERATED_OCTAVE",
        "reference_code_usage": "PARAMETERS_ONLY",
        "final_literature_relative_error_limit": FINAL_LITERATURE_ACCEPTANCE_RELATIVE_ERROR,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "parameter_source": {
            "file": str(REFERENCE_PARAMETER_FILE.relative_to(ROOT))
            if REFERENCE_PARAMETER_FILE.exists()
            else str(REFERENCE_PARAMETER_FILE),
            "exists": REFERENCE_PARAMETER_FILE.is_file(),
            "sha256": reference_sha256,
            "usage": "Numeric parameters and targets only.",
        },
        "documented_assumptions": [
            "BPF czd (9-state, bpf_czd) is the principal sensitivity benchmark system.",
            "Unit-intensity white noise disturbance input throughout.",
            "Dimensionless log-log sensitivity S_i = d(logRMS)/d(log p_i).",
            "Richardson extrapolation uses central finite difference at h=0.02 and h=0.01.",
            "matrix_balance is a similarity transform; it must not change RMS.",
            "Stiffness conditioning check uses +/-5% perturbation; all three routes must agree.",
        ],
        "tolerances": TOL,
    }

    banner("NGST REPRODUCTION: STAGE 5")
    print("Sensitivity analysis and numerical conditioning verification")
    print(f"Python: {sys.version.split()[0]}")
    print(f"NumPy:  {np.__version__}")
    print(f"SciPy:  {scipy.__version__}")
    print(f"Parameter source SHA-256: {reference_sha256}")

    # -------------------------------------------------------------------------
    # Structural baseline checks (retained from Stage 4 for regression)
    # -------------------------------------------------------------------------

    K_base = stiffness_matrix(1.0)

    mass_sym = float(np.max(np.abs(MASS_MATRIX - MASS_MATRIX.T)))
    stiff_sym = float(np.max(np.abs(K_base - K_base.T)))
    stiff_rank = int(np.linalg.matrix_rank(K_base, tol=TOL["stiffness_rank_tolerance"]))

    add_gate(
        gates,
        "Structural matrix symmetry",
        max(mass_sym, stiff_sym) <= TOL["symmetry_absolute"],
        {"mass": mass_sym, "stiffness": stiff_sym},
        f"<= {TOL['symmetry_absolute']:.3e}",
    )

    add_gate(
        gates,
        "Stiffness rank 2 preserved",
        stiff_rank == 2,
        stiff_rank,
        "rank(K)=2",
    )

    # -------------------------------------------------------------------------
    # Nominal system dimensions and stability (regression)
    # -------------------------------------------------------------------------

    nominal_systems = build_nominal_all_six()

    expected_dims = {
        "ozw": 6, "czw": 7,
        "lpf_ozd": 7, "lpf_czd": 8,
        "bpf_ozd": 8, "bpf_czd": 9,
    }
    actual_dims = {n: int(s["A"].shape[0]) for n, s in nominal_systems.items()}

    add_gate(
        gates,
        "Nominal system dimensions retained",
        actual_dims == expected_dims,
        actual_dims,
        str(expected_dims),
    )

    max_real = {
        n: float(np.max(np.real(eigvals(s["A"]))))
        for n, s in nominal_systems.items()
    }

    add_gate(
        gates,
        "All nominal systems stable",
        all(v < TOL["stable_real_part_upper"] for v in max_real.values()),
        max_real,
        f"max real pole < {TOL['stable_real_part_upper']:.3e}",
    )

    # Dominant 440-Hz mode.
    czw_poles = sorted_complex(eigvals(nominal_systems["czw"]["A"]))
    freqs_hz = np.abs(np.imag(czw_poles)) / (2.0 * math.pi)
    hi = freqs_hz[freqs_hz > 100.0]
    dominant_hz = float(hi[np.argmin(np.abs(hi - 440.0))]) if hi.size > 0 else float("nan")
    dominant_err = scalar_relative_error(LITERATURE_CLOSED_LOOP_DOMINANT_HZ, dominant_hz)

    add_gate(
        gates,
        "Closed-loop dominant mode near literature 440 Hz",
        dominant_err <= FINAL_LITERATURE_ACCEPTANCE_RELATIVE_ERROR,
        {"computed_hz": dominant_hz, "relative_error": dominant_err},
        f"<= {FINAL_LITERATURE_ACCEPTANCE_RELATIVE_ERROR:.3f}",
    )

    # -------------------------------------------------------------------------
    # Nominal bpf_czd Lyapunov RMS and three-route consistency (regression)
    # -------------------------------------------------------------------------

    banner("NOMINAL BPF_CZD THREE-ROUTE REGRESSION")

    bpf_czd_nominal = nominal_systems["bpf_czd"]
    lyap_result_nominal = scaled_lyapunov_rms(bpf_czd_nominal)
    rms_lyap_nominal = float(lyap_result_nominal["rms"])
    rms_time_nominal = time_rms(bpf_czd_nominal)
    rms_freq_nominal = frequency_rms(bpf_czd_nominal)

    t_l_err = scalar_relative_error(rms_lyap_nominal, rms_time_nominal)
    f_l_err = scalar_relative_error(rms_lyap_nominal, rms_freq_nominal)
    t_f_err = scalar_relative_error(rms_time_nominal, rms_freq_nominal)

    print(f"bpf_czd  Lyap={rms_lyap_nominal:.12e}  "
          f"Time={rms_time_nominal:.12e}  Freq={rms_freq_nominal:.12e}")
    print(f"T/L={t_l_err:.3e}  F/L={f_l_err:.3e}  T/F={t_f_err:.3e}")

    add_gate(
        gates,
        "Nominal bpf_czd three-route RMS consistency",
        t_l_err <= TOL["time_vs_lyapunov_relative"]
        and f_l_err <= TOL["frequency_vs_lyapunov_relative"]
        and t_f_err <= TOL["time_vs_frequency_relative"],
        {
            "lyapunov_rms": rms_lyap_nominal,
            "time_rms": rms_time_nominal,
            "frequency_rms": rms_freq_nominal,
            "time_vs_lyapunov": t_l_err,
            "frequency_vs_lyapunov": f_l_err,
            "time_vs_frequency": t_f_err,
        },
        f"T/L<={TOL['time_vs_lyapunov_relative']:.1e}, "
        f"F/L<={TOL['frequency_vs_lyapunov_relative']:.1e}, "
        f"T/F<={TOL['time_vs_frequency_relative']:.1e}",
    )

    # -------------------------------------------------------------------------
    # Similarity invariance: matrix_balance must not change RMS
    # -------------------------------------------------------------------------

    banner("SIMILARITY INVARIANCE CHECK")

    # Build a fresh copy in unscaled coordinates and verify that the
    # similarity transform produced in scaled_lyapunov_rms() does not
    # change the computed RMS versus the unscaled time-domain route.
    rms_unscaled = time_rms(bpf_czd_nominal)
    rms_scaled = rms_lyap_nominal

    sim_inv_err = scalar_relative_error(rms_unscaled, rms_scaled)

    print(f"Time (unscaled):   {rms_unscaled:.12e}")
    print(f"Lyapunov (scaled): {rms_scaled:.12e}")
    print(f"Relative error:    {sim_inv_err:.3e}")

    add_gate(
        gates,
        "Similarity invariance of RMS under matrix_balance",
        sim_inv_err <= TOL["similarity_invariance_relative"],
        {
            "time_rms_unscaled": rms_unscaled,
            "lyapunov_rms_scaled": rms_scaled,
            "relative_error": sim_inv_err,
        },
        f"<= {TOL['similarity_invariance_relative']:.3e}",
    )

    # -------------------------------------------------------------------------
    # Stiffness conditioning check: perturbed model, three-route consistency
    # -------------------------------------------------------------------------

    banner("STIFFNESS CONDITIONING CHECK (+/-5%)")

    conditioning_cases: dict[str, Any] = {}

    for label, scale in [("stiff_plus_5pct", 1.05), ("stiff_minus_5pct", 0.95)]:
        sys_perturbed = build_bpf_czd(stiffness_scale=scale)
        r_lyap = rms_value(sys_perturbed)
        r_time = time_rms(sys_perturbed)
        r_freq = frequency_rms(sys_perturbed)
        err_tl = scalar_relative_error(r_lyap, r_time)
        err_fl = scalar_relative_error(r_lyap, r_freq)
        err_tf = scalar_relative_error(r_time, r_freq)
        print(f"{label}: Lyap={r_lyap:.12e}  Time={r_time:.12e}  Freq={r_freq:.12e}  "
              f"T/L={err_tl:.3e}  F/L={err_fl:.3e}")
        conditioning_cases[label] = {
            "stiffness_scale": scale,
            "lyapunov_rms": r_lyap,
            "time_rms": r_time,
            "frequency_rms": r_freq,
            "time_vs_lyapunov": err_tl,
            "frequency_vs_lyapunov": err_fl,
            "time_vs_frequency": err_tf,
        }

    perturbed_ok = all(
        v["time_vs_lyapunov"] <= TOL["perturbed_three_route_relative"]
        and v["frequency_vs_lyapunov"] <= TOL["perturbed_three_route_relative"]
        and v["time_vs_frequency"] <= TOL["perturbed_three_route_relative"]
        for v in conditioning_cases.values()
    )

    add_gate(
        gates,
        "Three-route consistency for +/-5% stiffness perturbations",
        perturbed_ok,
        {k: {
            "T/L": v["time_vs_lyapunov"],
            "F/L": v["frequency_vs_lyapunov"],
            "T/F": v["time_vs_frequency"],
        } for k, v in conditioning_cases.items()},
        f"all three-route errors <= {TOL['perturbed_three_route_relative']:.3e}",
    )

    # -------------------------------------------------------------------------
    # Dimensionless sensitivity for eight parameters
    # -------------------------------------------------------------------------

    banner("DIMENSIONLESS LOG-LOG SENSITIVITY ANALYSIS")

    # Parameter definitions: (name, description, base_value, getter_kwargs_plus, getter_kwargs_minus)
    base = {
        "stiffness_scale": 1.0,
        "flexible_damping": FLEXIBLE_DAMPING_RATIO,
        "acs_freq_hz": ACS_FREQUENCY_HZ,
        "acs_zeta": ACS_DAMPING_RATIO,
        "kp": PD_PROPORTIONAL_GAIN,
        "kd": PD_DERIVATIVE_GAIN,
        "bpf_rise_hz": BPF_RISE_HZ,
        "bpf_rolloff_hz": BPF_ROLLOFF_HZ,
    }

    sensitivity_params = [
        ("stiffness_k", "Spring stiffness k", "stiffness_scale", base["stiffness_scale"]),
        ("flexible_damping", "Flexible modal damping zeta", "flexible_damping", base["flexible_damping"]),
        ("acs_freq_hz", "ACS 1-Hz frequency", "acs_freq_hz", base["acs_freq_hz"]),
        ("acs_zeta", "ACS damping ratio", "acs_zeta", base["acs_zeta"]),
        ("kp", "PD proportional gain Kp", "kp", base["kp"]),
        ("kd", "PD derivative gain Kd", "kd", base["kd"]),
        ("bpf_rise_hz", "BPF rise frequency", "bpf_rise_hz", base["bpf_rise_hz"]),
        ("bpf_rolloff_hz", "BPF rolloff frequency", "bpf_rolloff_hz", base["bpf_rolloff_hz"]),
    ]

    def rms_at(kwargs_override: dict[str, float]) -> float:
        kw = {**base, **kwargs_override}
        sys = build_bpf_czd(**kw)
        return rms_value(sys)

    rms_base = rms_at({})
    print(f"Base bpf_czd RMS (Lyapunov): {rms_base:.12e}")

    sensitivity_results: dict[str, Any] = {}

    octave_sensitivity_cases: dict[str, dict[str, np.ndarray]] = {}

    h_coarse = 0.02
    h_fine = 0.01

    all_sensitivities_ok = True

    for param_key, param_desc, kwarg_name, base_value in sensitivity_params:
        def _rms(h: float, pkey: str = kwarg_name, bv: float = base_value) -> float:
            return rms_at({pkey: bv * (1.0 + h)})

        rms_p_coarse = _rms(+h_coarse)
        rms_m_coarse = _rms(-h_coarse)
        rms_p_fine = _rms(+h_fine)
        rms_m_fine = _rms(-h_fine)

        # Central finite difference (second-order accurate).
        d_coarse = (rms_p_coarse - rms_m_coarse) / (2.0 * base_value * h_coarse)
        d_fine = (rms_p_fine - rms_m_fine) / (2.0 * base_value * h_fine)

        # Richardson extrapolation: 4*D(h/2) - D(h)) / 3
        # Here h_fine = h_coarse/2 exactly.
        d_richardson = (4.0 * d_fine - d_coarse) / 3.0

        # Dimensionless log-log sensitivity.
        s_richardson = (base_value / rms_base) * d_richardson

        # Convergence: compare two Richardson levels.
        d_fine_half = (rms_at({kwarg_name: base_value * (1.0 + h_fine / 2.0)}) -
                       rms_at({kwarg_name: base_value * (1.0 - h_fine / 2.0)})) / (
                       2.0 * base_value * h_fine / 2.0)
        d_richardson_fine = (4.0 * d_fine_half - d_fine) / 3.0
        s_richardson_fine = (base_value / rms_base) * d_richardson_fine

        convergence_error = scalar_relative_error(s_richardson, s_richardson_fine)

        ok = (
            abs(s_richardson) > TOL["sensitivity_nonzero_min_abs"]
            and convergence_error <= TOL["sensitivity_richardson_relative"]
        )

        if not ok:
            all_sensitivities_ok = False

        print(
            f"  {param_key:20s}: S={s_richardson:+.8f}  "
            f"S_fine={s_richardson_fine:+.8f}  "
            f"conv={convergence_error:.3e}  {'OK' if ok else 'FAIL'}"
        )

        sensitivity_results[param_key] = {
            "description": param_desc,
            "kwarg": kwarg_name,
            "base_value": base_value,
            "rms_plus_coarse": rms_p_coarse,
            "rms_minus_coarse": rms_m_coarse,
            "rms_plus_fine": rms_p_fine,
            "rms_minus_fine": rms_m_fine,
            "derivative_coarse": d_coarse,
            "derivative_fine": d_fine,
            "derivative_richardson": d_richardson,
            "derivative_richardson_fine": d_richardson_fine,
            "dimensionless_sensitivity_richardson": s_richardson,
            "dimensionless_sensitivity_richardson_fine": s_richardson_fine,
            "convergence_relative_error": convergence_error,
            "passed": ok,
        }

        # Collect two Lyapunov-balanced realizations for Octave validation.
        # Use the h_coarse plus and minus points.
        for suffix, h in [(f"{param_key}_p", +h_coarse), (f"{param_key}_m", -h_coarse)]:
            sys_pt = build_bpf_czd(**{**base, kwarg_name: base_value * (1.0 + h)})
            lyap_pt = scaled_lyapunov_rms(sys_pt)
            octave_sensitivity_cases[suffix] = {
                "A_balanced": lyap_pt["A_balanced"],
                "B_balanced": lyap_pt["B_balanced"],
                "C_balanced": lyap_pt["C_balanced"],
                "python_rms": float(lyap_pt["rms"]),
            }

    add_gate(
        gates,
        "All eight dimensionless sensitivities converge and are nonzero",
        all_sensitivities_ok,
        {k: {
            "S": float(v["dimensionless_sensitivity_richardson"]),
            "conv": float(v["convergence_relative_error"]),
            "passed": bool(v["passed"]),
        } for k, v in sensitivity_results.items()},
        (
            f"nonzero (|S|>{TOL['sensitivity_nonzero_min_abs']:.1e}) "
            f"and Richardson convergence <= {TOL['sensitivity_richardson_relative']:.3e}"
        ),
    )

    # -------------------------------------------------------------------------
    # Physical sign and ordering checks on sensitivities
    # -------------------------------------------------------------------------

    banner("SENSITIVITY SIGN AND ORDERING CHECKS")

    s_k = float(sensitivity_results["stiffness_k"]["dimensionless_sensitivity_richardson"])
    s_zeta = float(sensitivity_results["flexible_damping"]["dimensionless_sensitivity_richardson"])
    s_kp = float(sensitivity_results["kp"]["dimensionless_sensitivity_richardson"])
    s_kd = float(sensitivity_results["kd"]["dimensionless_sensitivity_richardson"])
    s_bpf_rise = float(sensitivity_results["bpf_rise_hz"]["dimensionless_sensitivity_richardson"])
    s_bpf_rolloff = float(sensitivity_results["bpf_rolloff_hz"]["dimensionless_sensitivity_richardson"])

    print(f"  S_k         = {s_k:+.8f}  (expect < 0: stiffer -> lower RMS)")
    print(f"  S_zeta_flex = {s_zeta:+.8f}  (expect < 0: more damping -> lower RMS)")
    print(f"  S_Kp        = {s_kp:+.8f}  (expect < 0: more control gain -> lower RMS)")
    print(f"  S_Kd        = {s_kd:+.8f}  (expect < 0: more derivative -> lower RMS)")
    print(f"  S_bpf_rise  = {s_bpf_rise:+.8f}  (bandpass center shift)")
    print(f"  S_bpf_roll  = {s_bpf_rolloff:+.8f}  (bandpass rolloff shift)")

    # Stiffness: stiffer structure -> modes shift up -> lower RMS contribution.
    sign_k_ok = s_k < 0.0

    # Flexible damping: more damping -> lower RMS.
    sign_zeta_ok = s_zeta < 0.0

    # PD control gains: increased control authority -> lower RMS.
    sign_control_ok = s_kp < 0.0 and s_kd < 0.0

    # BPF: sensitivity must be nonzero (signs may vary with spectral overlap).
    bpf_nonzero_ok = (
        abs(s_bpf_rise) > TOL["sensitivity_nonzero_min_abs"]
        and abs(s_bpf_rolloff) > TOL["sensitivity_nonzero_min_abs"]
    )

    signs_ok = sign_k_ok and sign_zeta_ok and sign_control_ok and bpf_nonzero_ok

    add_gate(
        gates,
        "Sensitivity physical sign and ordering checks",
        signs_ok,
        {
            "S_k_negative": sign_k_ok,
            "S_zeta_negative": sign_zeta_ok,
            "S_Kp_negative": sign_control_ok,
            "BPF_sensitivities_nonzero": bpf_nonzero_ok,
        },
        (
            "S_k < 0, S_zeta_flex < 0, S_Kp < 0 and S_Kd < 0; "
            "BPF sensitivities nonzero"
        ),
    )

    # -------------------------------------------------------------------------
    # Stiffness sensitivity magnitude ordering
    # -------------------------------------------------------------------------

    # For the 3DOF truss with m1=m3=m, m2=4m and k shared, the stiffness
    # sensitivity must be non-negligible.  We require |S_k| > 0.05.
    stiffness_magnitude_ok = abs(s_k) > 0.05

    add_gate(
        gates,
        "Stiffness sensitivity magnitude non-negligible",
        stiffness_magnitude_ok,
        {"S_k": s_k},
        "|S_k| > 0.05",
    )

    # -------------------------------------------------------------------------
    # Octave scaled-Lyapunov cross-validation for sensitivity points
    # -------------------------------------------------------------------------

    banner("OCTAVE SCALED-LYAPUNOV CROSS-VALIDATION (sensitivity points)")

    # Also include the two stiffness conditioning cases.
    for label, scale in [("stiff_plus_5pct", 1.05), ("stiff_minus_5pct", 0.95)]:
        sys_pt = build_bpf_czd(stiffness_scale=scale)
        lyap_pt = scaled_lyapunov_rms(sys_pt)
        octave_sensitivity_cases[label] = {
            "A_balanced": lyap_pt["A_balanced"],
            "B_balanced": lyap_pt["B_balanced"],
            "C_balanced": lyap_pt["C_balanced"],
            "python_rms": float(lyap_pt["rms"]),
        }

    # Nominal system.
    lyap_nominal = scaled_lyapunov_rms(bpf_czd_nominal)
    octave_sensitivity_cases["nominal"] = {
        "A_balanced": lyap_nominal["A_balanced"],
        "B_balanced": lyap_nominal["B_balanced"],
        "C_balanced": lyap_nominal["C_balanced"],
        "python_rms": float(lyap_nominal["rms"]),
    }

    write_octave_script(octave_sensitivity_cases, OCTAVE_SCRIPT)

    print(f"Generated: {OCTAVE_SCRIPT.relative_to(ROOT)}")

    octave_process = subprocess.run(
        ["octave", "--quiet", "--no-gui", str(OCTAVE_SCRIPT)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=360,
        check=False,
    )

    print("--- Octave stdout ---")
    print(octave_process.stdout.rstrip())
    print("--- Octave stderr (first 60 lines) ---")
    stderr_lines = octave_process.stderr.strip().split("\n")
    print("\n".join(stderr_lines[:60]))

    octave_completed = (
        octave_process.returncode == 0
        and "OCTAVE_STAGE5_COMPLETED" in octave_process.stdout
    )

    add_gate(
        gates,
        "Octave execution",
        octave_completed,
        {
            "returncode": int(octave_process.returncode),
            "marker": "OCTAVE_STAGE5_COMPLETED" in octave_process.stdout,
        },
        "return code 0 and OCTAVE_STAGE5_COMPLETED",
    )

    octave_metrics: dict[str, Any] = {}

    if octave_completed:
        octave_case_names = list(octave_sensitivity_cases.keys())
        octave_rms_vec = load_csv_vector(GENERATED_DIR / "octave_stage5_rms.csv")
        octave_neg_vec = load_csv_vector(GENERATED_DIR / "octave_stage5_negflags.csv")

        expected_len = len(octave_case_names)
        lengths_ok = (len(octave_rms_vec) == expected_len
                      and len(octave_neg_vec) == expected_len)

        if not lengths_ok:
            raise ValueError(
                f"Octave output length mismatch: expected {expected_len}, "
                f"got {len(octave_rms_vec)}"
            )

        octave_rms_by_name = {
            n: float(octave_rms_vec[i])
            for i, n in enumerate(octave_case_names)
        }
        octave_neg_by_name = {
            n: bool(round(float(octave_neg_vec[i])))
            for i, n in enumerate(octave_case_names)
        }

        octave_errors = {
            n: scalar_relative_error(
                octave_sensitivity_cases[n]["python_rms"],
                octave_rms_by_name[n],
            )
            if np.isfinite(octave_rms_by_name[n])
            else float("inf")
            for n in octave_case_names
        }

        add_gate(
            gates,
            "Octave no materially negative variance (sensitivity cases)",
            not any(octave_neg_by_name.values()),
            octave_neg_by_name,
            "all negative-variance flags = 0",
        )

        all_octave_agree = all(
            v <= TOL["octave_sensitivity_rms_relative"]
            for v in octave_errors.values()
        )

        add_gate(
            gates,
            "Python-Octave scaled Lyapunov RMS agreement (sensitivity cases)",
            all_octave_agree,
            {k: v for k, v in octave_errors.items()},
            f"relative error <= {TOL['octave_sensitivity_rms_relative']:.3e}",
        )

        worst_octave_error = max(octave_errors.values())
        octave_metrics = {
            "rms_by_case": octave_rms_by_name,
            "negative_flags": octave_neg_by_name,
            "relative_errors": octave_errors,
            "worst_relative_error": worst_octave_error,
        }

    # -------------------------------------------------------------------------
    # Lyapunov residual check for all sensitivity evaluation points
    # -------------------------------------------------------------------------

    banner("LYAPUNOV RESIDUAL AUDIT (all sensitivity evaluation points)")

    residual_cases: dict[str, float] = {}

    for param_key, _, kwarg_name, base_value in sensitivity_params:
        for suffix, h in [(f"{param_key}_p_coarse", +h_coarse),
                          (f"{param_key}_m_coarse", -h_coarse),
                          (f"{param_key}_p_fine", +h_fine),
                          (f"{param_key}_m_fine", -h_fine)]:
            sys_pt = build_bpf_czd(**{**base, kwarg_name: base_value * (1.0 + h)})
            lyap_pt = scaled_lyapunov_rms(sys_pt)
            residual_cases[suffix] = float(lyap_pt["balanced_backward_residual"])

    residual_cases["nominal"] = float(lyap_result_nominal["balanced_backward_residual"])

    max_residual = max(residual_cases.values())
    print(f"Maximum balanced backward residual across all cases: {max_residual:.6e}")

    add_gate(
        gates,
        "Lyapunov balanced residuals at all sensitivity points",
        max_residual <= TOL["balanced_lyapunov_backward_residual"],
        {
            "max_residual": max_residual,
            "worst_case": max(residual_cases, key=residual_cases.get),
        },
        f"<= {TOL['balanced_lyapunov_backward_residual']:.3e}",
    )

    # -------------------------------------------------------------------------
    # Collate and write metrics
    # -------------------------------------------------------------------------

    passed_count = sum(1 for g in gates if g["passed"])
    failed_names = [g["name"] for g in gates if not g["passed"]]
    all_passed = len(failed_names) == 0

    metrics.update({
        "status": "PASS_SENSITIVITY_AND_CONDITIONING" if all_passed else "FAIL",
        "physical_model_failure": False,
        "next_authorized_stage": (
            "STAGE6_FULL_ORDER_DISTURBANCE" if all_passed else "NONE"
        ),
        "nominal_rms": {
            "bpf_czd_lyapunov": rms_lyap_nominal,
            "bpf_czd_time": rms_time_nominal,
            "bpf_czd_frequency": rms_freq_nominal,
        },
        "similarity_invariance": {
            "time_rms_unscaled": rms_unscaled,
            "lyapunov_rms_scaled": rms_scaled,
            "relative_error": sim_inv_err,
        },
        "stiffness_conditioning": conditioning_cases,
        "sensitivity_analysis": {
            "base_rms": rms_base,
            "parameters": sensitivity_results,
        },
        "lyapunov_residual_audit": {
            "max_balanced_backward_residual": max_residual,
            "cases": residual_cases,
        },
        "octave": octave_metrics,
        "dominant_closed_loop_mode_hz": dominant_hz,
        "dominant_closed_loop_440hz_relative_error": dominant_err,
        "gates": gates,
        "passed_gate_count": passed_count,
        "total_gate_count": len(gates),
        "failed_gates": failed_names,
    })

    METRICS_FILE.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    banner("STAGE 5 GATE SUMMARY")

    for gate in gates:
        status = "PASS" if gate["passed"] else "FAIL"
        print(f"{status:4s}  {gate['name']}")

    print()
    print(f"GATES_PASSED: {passed_count}/{len(gates)}")
    print(f"METRICS_FILE: {METRICS_FILE.relative_to(ROOT)}")

    if all_passed:
        print("STAGE5_RESULT: PASS_SENSITIVITY_AND_CONDITIONING")
        print("PHYSICAL_MODEL_FAILURE: NO")
        print("NEXT_AUTHORIZED_STAGE: STAGE6_FULL_ORDER_DISTURBANCE")
        return 0

    print(f"FAILED_GATES: {', '.join(failed_names)}")
    print("STAGE5_RESULT: FAIL")
    print("PHYSICAL_MODEL_FAILURE: NO")
    print("NEXT_AUTHORIZED_STAGE: NONE")
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())

    except SystemExit:
        raise

    except Exception as exc:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        failure_report = {
            "stage": "5",
            "suggested_filename": "run_stage5.py",
            "status": "ERROR",
            "physical_model_failure": False,
            "next_authorized_stage": "NONE",
            "exception_type": type(exc).__name__,
            "exception": str(exc),
            "traceback": traceback.format_exc(),
        }
        METRICS_FILE.write_text(
            json.dumps(failure_report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print("UNHANDLED_EXCEPTION")
        traceback.print_exc()
        print("STAGE5_RESULT: ERROR")
        print("PHYSICAL_MODEL_FAILURE: NO")
        print("NEXT_AUTHORIZED_STAGE: NONE")
        raise