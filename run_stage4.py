#!/usr/bin/env python3
"""
NGST reproduction
Stage 4: time-domain, frequency-domain and Lyapunov RMS cross-validation.

This stage starts from the Stage 3B validated 3DOF integrated systems:
    ozw       open-loop plant, shaped force input w -> OPD-like output z
    czw       closed-loop plant, shaped force input w -> z
    lpf_ozd   LPF disturbance source d -> open-loop z
    lpf_czd   LPF disturbance source d -> closed-loop z
    bpf_ozd   BPF disturbance source d -> open-loop z
    bpf_czd   BPF disturbance source d -> closed-loop z

Stage 4 validates the stochastic performance calculation using three
independent numerical routes:

    1. Continuous Lyapunov covariance:
           A P + P A^T + B B^T = 0
           RMS = sqrt(C P C^T)

    2. Frequency-domain PSD / H2 integral:
           RMS^2 = (1/pi) * integral_0^infinity |G(jw)|^2 dw

    3. Time-domain impulse-energy identity:
           RMS^2 = integral_0^infinity h(t)^2 dt
                 = sum_ij a_i a_j / -(lambda_i + lambda_j)

For a stable strictly proper SISO continuous-time system driven by unit-intensity
white noise, all three values should agree.

The stage also performs:
    - Python-Octave Lyapunov RMS cross-check.
    - Disturbance-filter effect checks.
    - A local finite-difference sensitivity convergence check for modal damping.

Independent implementation rule:
    reference_m files are used only as parameter sources / targets. They are not
    imported, executed, translated, or copied as algorithms.

Expected terminal markers if successful:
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
from pathlib import Path
from typing import Any

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.linalg import eig, eigvals, solve, solve_continuous_lyapunov


ROOT = Path(__file__).resolve().parent
GENERATED_DIR = ROOT / "generated" / "stage4"
REPORT_DIR = ROOT / "reports"
METRICS_FILE = REPORT_DIR / "stage4_metrics.json"
OCTAVE_SCRIPT = GENERATED_DIR / "stage4_verify.m"
REFERENCE_PARAMETER_FILE = ROOT / "reference_m" / "build_3dof_model.m"

np.set_printoptions(precision=12, suppress=False, linewidth=180)

FINAL_LITERATURE_RELATIVE_ERROR = 0.05

TOL = {
    "symmetry_absolute": 1.0e-9,
    "stiffness_rank_tolerance": 1.0e-5,
    "stable_real_part_upper": -1.0e-10,
    "lyapunov_residual_relative": 1.0e-8,
    "time_vs_lyapunov_relative": 1.0e-8,
    "frequency_vs_lyapunov_relative": 2.0e-5,
    "octave_lyapunov_relative": 1.0e-8,
    "filter_rms_ordering_relative": 1.0e-12,
    "closed_loop_improvement_required": 1.0,
    "sensitivity_convergence_relative": 5.0e-3,
    "sensitivity_nonzero_min_abs": 1.0e-12,
}

M_BASE_KG = 200.0
MIDDLE_MASS_FACTOR = 4.0
YOUNGS_MODULUS_PA = 71.0e9
CROSS_SECTION_AREA_M2 = 0.001
REFERENCE_LENGTH_M = 10.0
SPRING_STIFFNESS_N_M = YOUNGS_MODULUS_PA * CROSS_SECTION_AREA_M2 / REFERENCE_LENGTH_M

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
OMEGA_RO = 2.0 * math.pi * LPF_ROLLOFF_HZ
OMEGA_RU = 2.0 * math.pi * BPF_RISE_HZ

LITERATURE_CLOSED_LOOP_DOMINANT_HZ = 440.0

MASS_MATRIX = np.diag([M_BASE_KG, MIDDLE_MASS_FACTOR * M_BASE_KG, M_BASE_KG]).astype(float)

STIFFNESS_MATRIX_BASE = SPRING_STIFFNESS_N_M * np.array(
    [[1.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 1.0]],
    dtype=float,
)

DISTURBANCE_INPUT = np.array([0.0, 1.0, 0.0], dtype=float).reshape(3, 1)
CONTROL_INPUT = np.array([0.0, 1.0, -1.0], dtype=float).reshape(3, 1)
PERFORMANCE_OUTPUT = (OPD_SCALE * OPD_SHAPE).reshape(1, 3)
MEASUREMENT_OUTPUT = METROLOGY_GAIN * PERFORMANCE_OUTPUT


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


def relative_error(reference: Any, candidate: Any) -> float:
    reference_array = np.asarray(reference, dtype=complex)
    candidate_array = np.asarray(candidate, dtype=complex)
    denominator = max(float(np.linalg.norm(reference_array)), np.finfo(float).eps)
    return float(np.linalg.norm(candidate_array - reference_array) / denominator)


def scalar_relative_error(reference: float, candidate: float) -> float:
    denominator = max(abs(float(reference)), np.finfo(float).eps)
    return abs(float(candidate) - float(reference)) / denominator


def sorted_complex(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=complex)
    order = np.lexsort((array.imag, array.real))
    return array[order]


def complex_list(values: np.ndarray) -> list[dict[str, float]]:
    return [{"real": float(value.real), "imag": float(value.imag)} for value in np.asarray(values, dtype=complex)]


def matrix_to_octave(name: str, matrix: np.ndarray) -> str:
    array = np.asarray(matrix, dtype=float)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    rows = [" ".join(f"{float(value):.17e}" for value in row) for row in array]
    body = ";\n    ".join(rows)
    return f"{name} = [\n    {body}\n];"


def load_csv_vector(path: Path) -> np.ndarray:
    return np.atleast_1d(np.loadtxt(path, delimiter=",")).reshape(-1)


def add_gate(gates: list[dict[str, Any]], name: str, passed: bool, measured: Any, criterion: str) -> None:
    gate = {"name": name, "passed": bool(passed), "measured": measured, "criterion": criterion}
    gates.append(gate)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}")
    print(f"       measured: {measured}")
    print(f"       criterion: {criterion}")


def damped_structural_modal_data(
    flexible_damping_ratio: float = FLEXIBLE_DAMPING_RATIO,
    stiffness_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stiffness_matrix = stiffness_scale * STIFFNESS_MATRIX_BASE

    eigenvalues_raw, modes_raw = eig(stiffness_matrix, MASS_MATRIX)
    eigenvalues = np.real(eigenvalues_raw)
    order = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[order]
    modes = np.real(modes_raw[:, order])

    for index in range(3):
        generalized_mass = modes[:, index].T @ MASS_MATRIX @ modes[:, index]
        modes[:, index] = modes[:, index] / math.sqrt(generalized_mass)

    eigenvalues[np.abs(eigenvalues) <= 1.0e-7] = 0.0
    omega_raw = np.sqrt(np.maximum(eigenvalues, 0.0))

    omega = np.array(
        [2.0 * math.pi * ACS_FREQUENCY_HZ, omega_raw[1], omega_raw[2]],
        dtype=float,
    )
    zeta = np.array(
        [ACS_DAMPING_RATIO, flexible_damping_ratio, flexible_damping_ratio],
        dtype=float,
    )
    return omega, zeta, modes


def assemble_open_plant(
    flexible_damping_ratio: float = FLEXIBLE_DAMPING_RATIO,
    stiffness_scale: float = 1.0,
) -> dict[str, np.ndarray]:
    omega, zeta, modes = damped_structural_modal_data(flexible_damping_ratio, stiffness_scale)

    A = np.block(
        [
            [np.zeros((3, 3)), np.eye(3)],
            [-np.diag(omega**2), -np.diag(2.0 * zeta * omega)],
        ]
    )

    modal_disturbance = modes.T @ DISTURBANCE_INPUT
    modal_control = modes.T @ CONTROL_INPUT

    Bw = np.vstack([np.zeros((3, 1)), modal_disturbance])
    Bu = np.vstack([np.zeros((3, 1)), modal_control])
    Cz = np.hstack([PERFORMANCE_OUTPUT @ modes, np.zeros((1, 3))])
    Cy = np.hstack([MEASUREMENT_OUTPUT @ modes, np.zeros((1, 3))])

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
    Ac = np.array([[-1.0 / tau]], dtype=float)
    Bc = np.array([[1.0]], dtype=float)
    Cc = np.array([[-PD_DERIVATIVE_GAIN / (tau**2)]], dtype=float)
    Dc = np.array([[PD_PROPORTIONAL_GAIN + PD_DERIVATIVE_GAIN / tau]], dtype=float)
    return {"Ac": Ac, "Bc": Bc, "Cc": Cc, "Dc": Dc}


def assemble_closed_loop(plant: dict[str, np.ndarray], controller: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    A = plant["A"]
    Bw = plant["Bw"]
    Bu = plant["Bu"]
    Cz = plant["Cz"]
    Cy = plant["Cy"]

    Ac = controller["Ac"]
    Bc = controller["Bc"]
    Cc = controller["Cc"]
    Dc = controller["Dc"]

    A_top = np.hstack([A - Bu @ Dc @ Cy, -Bu @ Cc])
    A_bottom = np.hstack([Bc @ Cy, Ac])
    Acl = np.vstack([A_top, A_bottom])

    Bwcl = np.vstack([Bw, np.zeros((1, 1))])
    Czcl = np.hstack([Cz, np.zeros((1, 1))])
    Cycl = np.hstack([Cy, np.zeros((1, 1))])

    return {"A": Acl, "Bw": Bwcl, "Cz": Czcl, "Cy": Cycl}


def filter_lpf() -> dict[str, np.ndarray]:
    return {
        "name": "LPF",
        "A": np.array([[-OMEGA_RO]], dtype=float),
        "B": np.array([[1.0]], dtype=float),
        "C": np.array([[OMEGA_RO]], dtype=float),
        "D": np.array([[0.0]], dtype=float),
    }


def filter_bpf() -> dict[str, np.ndarray]:
    a1 = OMEGA_RU + OMEGA_RO
    a0 = OMEGA_RU * OMEGA_RO
    return {
        "name": "BPF",
        "A": np.array([[0.0, 1.0], [-a0, -a1]], dtype=float),
        "B": np.array([[0.0], [1.0]], dtype=float),
        "C": np.array([[0.0, OMEGA_RO]], dtype=float),
        "D": np.array([[0.0]], dtype=float),
    }


def augment_with_filter(base_system: dict[str, np.ndarray], disturbance_filter: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    Af = disturbance_filter["A"]
    Bf = disturbance_filter["B"]
    Cf = disturbance_filter["C"]
    Df = disturbance_filter["D"]

    Ap = base_system["A"]
    Bp = base_system["B"]
    Cp = base_system["C"]
    Dp = base_system["D"]

    nf = Af.shape[0]
    np_ = Ap.shape[0]

    A_aug = np.block(
        [
            [Af, np.zeros((nf, np_))],
            [Bp @ Cf, Ap],
        ]
    )
    B_aug = np.vstack([Bf, Bp @ Df])
    C_aug = np.hstack([Dp @ Cf, Cp])
    D_aug = Dp @ Df

    return {"A": A_aug, "B": B_aug, "C": C_aug, "D": D_aug}


def build_systems(
    flexible_damping_ratio: float = FLEXIBLE_DAMPING_RATIO,
    stiffness_scale: float = 1.0,
) -> dict[str, dict[str, np.ndarray]]:
    plant = assemble_open_plant(flexible_damping_ratio, stiffness_scale)
    controller = assemble_pd_controller()
    closed = assemble_closed_loop(plant, controller)

    ozw = {"A": plant["A"], "B": plant["Bw"], "C": plant["Cz"], "D": np.zeros((1, 1))}
    czw = {"A": closed["A"], "B": closed["Bw"], "C": closed["Cz"], "D": np.zeros((1, 1))}

    lpf = filter_lpf()
    bpf = filter_bpf()

    return {
        "ozw": ozw,
        "czw": czw,
        "lpf_ozd": augment_with_filter(ozw, lpf),
        "lpf_czd": augment_with_filter(czw, lpf),
        "bpf_ozd": augment_with_filter(ozw, bpf),
        "bpf_czd": augment_with_filter(czw, bpf),
    }


def ss_response(A: np.ndarray, B: np.ndarray, C: np.ndarray, D: np.ndarray, omega_rad_s: float) -> complex:
    n = A.shape[0]
    s = 1j * omega_rad_s
    return complex((C @ np.linalg.solve(s * np.eye(n) - A, B) + D)[0, 0])


def lyapunov_rms(system: dict[str, np.ndarray]) -> tuple[float, float, np.ndarray]:
    A = system["A"]
    B = system["B"]
    C = system["C"]
    D = system["D"]

    if np.linalg.norm(D) > 1.0e-14:
        raise ValueError("H2/Lyapunov RMS is infinite for nonzero direct feedthrough.")

    P = solve_continuous_lyapunov(A, -(B @ B.T))
    variance = float((C @ P @ C.T)[0, 0])
    variance = max(variance, 0.0)
    rms = math.sqrt(variance)

    residual = A @ P + P @ A.T + B @ B.T
    residual_relative = float(np.linalg.norm(residual) / max(np.linalg.norm(B @ B.T), np.finfo(float).eps))

    return rms, residual_relative, P


def frequency_rms(system: dict[str, np.ndarray]) -> tuple[float, float]:
    A = system["A"]
    B = system["B"]
    C = system["C"]
    D = system["D"]

    if np.linalg.norm(D) > 1.0e-14:
        raise ValueError("Frequency H2 RMS is infinite for nonzero direct feedthrough.")

    def integrand(omega: float) -> float:
        value = ss_response(A, B, C, D, omega)
        return float(abs(value) ** 2)

    breakpoints_hz = [
        0.0,
        0.02,
        0.05,
        0.10,
        0.20,
        0.50,
        1.0,
        2.0,
        5.0,
        10.0,
        20.0,
        29.99,
        36.73,
        50.0,
        80.0,
        100.0,
        150.0,
        300.0,
        440.0,
        700.0,
        1000.0,
        2000.0,
        5000.0,
        10000.0,
    ]
    breakpoints = [2.0 * math.pi * f for f in breakpoints_hz]

    integral = 0.0
    estimated_error = 0.0

    for low, high in zip(breakpoints[:-1], breakpoints[1:]):
        value, error = quad(
            integrand,
            low,
            high,
            epsabs=1.0e-4,
            epsrel=1.0e-8,
            limit=300,
        )
        integral += value
        estimated_error += error

    tail_low = breakpoints[-1]
    tail_high = 2.0 * math.pi * 1.0e6
    value, error = quad(
        integrand,
        tail_low,
        tail_high,
        epsabs=1.0e-4,
        epsrel=1.0e-8,
        limit=300,
    )
    integral += value
    estimated_error += error

    variance = integral / math.pi
    rms = math.sqrt(max(variance, 0.0))
    return rms, estimated_error


def time_impulse_energy_rms(system: dict[str, np.ndarray]) -> float:
    """
    Exact time-domain impulse-energy calculation using the eigen-expansion of
    h(t) = C exp(A t) B.

    If A = V diag(lambda) V^-1, then:
        h(t) = sum_i a_i exp(lambda_i t)
        integral h(t)^2 dt = sum_ij a_i a_j / -(lambda_i + lambda_j)

    This is a time-domain impulse response identity, not a Lyapunov solve.
    """
    A = system["A"]
    B = system["B"]
    C = system["C"]
    D = system["D"]

    if np.linalg.norm(D) > 1.0e-14:
        raise ValueError("Time impulse-energy RMS is infinite for nonzero direct feedthrough.")

    eigenvalues, eigenvectors = np.linalg.eig(A)
    left_input = solve(eigenvectors, B)
    right_output = C @ eigenvectors
    coefficients = (right_output.reshape(-1) * left_input.reshape(-1)).astype(complex)

    energy = 0.0 + 0.0j
    n = len(eigenvalues)

    for i in range(n):
        for j in range(n):
            denominator = -(eigenvalues[i] + eigenvalues[j])
            energy += coefficients[i] * coefficients[j] / denominator

    energy_real = float(np.real_if_close(energy, tol=1000).real)
    if energy_real < 0.0 and abs(energy_real) < 1.0e-8:
        energy_real = 0.0

    return math.sqrt(max(energy_real, 0.0))


def dominant_high_frequency_hz(poles: np.ndarray) -> float:
    frequencies_hz = np.abs(np.imag(poles)) / (2.0 * math.pi)
    candidates = frequencies_hz[frequencies_hz > 100.0]
    if candidates.size == 0:
        return float("nan")
    return float(candidates[np.argmin(np.abs(candidates - LITERATURE_CLOSED_LOOP_DOMINANT_HZ))])


def write_octave_script(systems: dict[str, dict[str, np.ndarray]]) -> None:
    lines = [
        "% Auto-generated Stage 4 Octave verification.",
        "% Does not call reference_m.",
        "clear;",
        "clc;",
        "format long e;",
        "try",
        "  pkg load control;",
        "catch",
        "end",
        "output_dir = fileparts(mfilename('fullpath'));",
    ]

    for name, system in systems.items():
        lines.append(matrix_to_octave(f"A_{name}", system["A"]))
        lines.append(matrix_to_octave(f"B_{name}", system["B"]))
        lines.append(matrix_to_octave(f"C_{name}", system["C"]))

    octave_names = " ".join([f"'{name}'" for name in systems.keys()])
    lines.append(f"names = {{ {octave_names} }};")
    lines.append(
        """
rms_values = zeros(length(names), 1);
residual_values = zeros(length(names), 1);

for idx = 1:length(names)
    name = names{idx};
    A = eval(['A_' name]);
    B = eval(['B_' name]);
    C = eval(['C_' name]);

    Q = B * B';
    P = lyap(A, Q);
    variance = C * P * C';
    rms_values(idx) = sqrt(max(real(variance), 0.0));
    residual = A * P + P * A' + Q;
    residual_values(idx) = norm(residual, 'fro') / max(norm(Q, 'fro'), eps);
end

dlmwrite(fullfile(output_dir, 'octave_rms_values.csv'), rms_values, 'delimiter', ',', 'precision', '%.17e');
dlmwrite(fullfile(output_dir, 'octave_residual_values.csv'), residual_values, 'delimiter', ',', 'precision', '%.17e');

disp('OCTAVE_STAGE4_COMPLETED');
disp(rms_values);
"""
    )

    OCTAVE_SCRIPT.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    gates: list[dict[str, Any]] = []
    reference_sha256 = file_sha256(REFERENCE_PARAMETER_FILE)

    metrics: dict[str, Any] = {
        "stage": "4",
        "stage_name": "Time-domain, frequency-domain and Lyapunov RMS validation",
        "implementation": "INDEPENDENT_PYTHON_AND_GENERATED_OCTAVE",
        "reference_code_usage": "PARAMETERS_ONLY",
        "final_literature_relative_error_limit": FINAL_LITERATURE_RELATIVE_ERROR,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "parameter_source": {
            "file": str(REFERENCE_PARAMETER_FILE.relative_to(ROOT)) if REFERENCE_PARAMETER_FILE.exists() else str(REFERENCE_PARAMETER_FILE),
            "exists": REFERENCE_PARAMETER_FILE.is_file(),
            "sha256": reference_sha256,
            "usage": "Numeric parameters and targets only. Reference code is not imported or executed.",
        },
        "documented_assumptions": [
            "Disturbance input d/w is unit-intensity continuous white noise for RMS/H2 validation.",
            "All six systems are strictly proper at the performance output z, so the H2 RMS is finite.",
            "Frequency-domain RMS uses RMS^2=(1/pi)*integral_0^infinity |G(jw)|^2 dw.",
            "Time-domain RMS uses the impulse-response energy integral, not a random Monte-Carlo draw.",
            "BPF czd remains the principal Stage 4 stochastic integrated-loop benchmark.",
        ],
        "tolerances": TOL,
    }

    banner("NGST REPRODUCTION: STAGE 4")
    print("Time-domain, frequency-domain and Lyapunov RMS validation")
    print("Suggested filename: run_stage4.py")
    print("reference_m usage: parameters only")
    print(f"Python: {sys.version.split()[0]}")
    print(f"NumPy:  {np.__version__}")
    print(f"SciPy:  {scipy.__version__}")
    print(f"Parameter source SHA-256: {reference_sha256}")

    mass_symmetry_error = float(np.max(np.abs(MASS_MATRIX - MASS_MATRIX.T)))
    stiffness_symmetry_error = float(np.max(np.abs(STIFFNESS_MATRIX_BASE - STIFFNESS_MATRIX_BASE.T)))
    stiffness_rank = int(np.linalg.matrix_rank(STIFFNESS_MATRIX_BASE, tol=TOL["stiffness_rank_tolerance"]))

    add_gate(
        gates,
        "Structural matrix symmetry",
        max(mass_symmetry_error, stiffness_symmetry_error) <= TOL["symmetry_absolute"],
        {"mass": mass_symmetry_error, "stiffness": stiffness_symmetry_error},
        f"max symmetry error <= {TOL['symmetry_absolute']:.3e}",
    )

    add_gate(
        gates,
        "Stiffness rank 2 preserved",
        stiffness_rank == 2,
        stiffness_rank,
        "rank(K)=2",
    )

    systems = build_systems()
    system_names = list(systems.keys())

    expected_state_counts = {
        "ozw": 6,
        "czw": 7,
        "lpf_ozd": 7,
        "lpf_czd": 8,
        "bpf_ozd": 8,
        "bpf_czd": 9,
    }
    measured_state_counts = {name: int(system["A"].shape[0]) for name, system in systems.items()}

    add_gate(
        gates,
        "Stage 3B system dimensions retained",
        measured_state_counts == expected_state_counts,
        measured_state_counts,
        "ozw=6, czw=7, LPF ozd=7, LPF czd=8, BPF ozd=8, BPF czd=9",
    )

    poles = {name: sorted_complex(eigvals(system["A"])) for name, system in systems.items()}
    max_real_parts = {name: float(np.max(np.real(values))) for name, values in poles.items()}

    add_gate(
        gates,
        "All Stage 4 systems stable",
        all(value < TOL["stable_real_part_upper"] for value in max_real_parts.values()),
        max_real_parts,
        f"max real pole < {TOL['stable_real_part_upper']:.3e}",
    )

    dominant_closed_hz = dominant_high_frequency_hz(poles["czw"])
    dominant_closed_error = scalar_relative_error(LITERATURE_CLOSED_LOOP_DOMINANT_HZ, dominant_closed_hz)

    add_gate(
        gates,
        "Closed-loop dominant mode remains near paper 440 Hz",
        dominant_closed_error <= FINAL_LITERATURE_RELATIVE_ERROR,
        {
            "computed_hz": dominant_closed_hz,
            "literature_hz": LITERATURE_CLOSED_LOOP_DOMINANT_HZ,
            "relative_error": dominant_closed_error,
        },
        f"relative error <= {FINAL_LITERATURE_RELATIVE_ERROR:.3f}",
    )

    banner("LYAPUNOV / FREQUENCY / TIME RMS")
    rms_results: dict[str, Any] = {}

    lyapunov_residuals = {}
    time_errors = {}
    frequency_errors = {}

    for name, system in systems.items():
        lyap_rms, lyap_residual, _ = lyapunov_rms(system)
        time_rms = time_impulse_energy_rms(system)
        freq_rms, freq_quad_error = frequency_rms(system)

        time_error = scalar_relative_error(lyap_rms, time_rms)
        freq_error = scalar_relative_error(lyap_rms, freq_rms)

        lyapunov_residuals[name] = lyap_residual
        time_errors[name] = time_error
        frequency_errors[name] = freq_error

        rms_results[name] = {
            "lyapunov_rms": lyap_rms,
            "time_impulse_energy_rms": time_rms,
            "frequency_integral_rms": freq_rms,
            "lyapunov_residual_relative": lyap_residual,
            "time_vs_lyapunov_relative_error": time_error,
            "frequency_vs_lyapunov_relative_error": freq_error,
            "frequency_quad_estimated_absolute_error": freq_quad_error,
        }

        print(
            f"{name:8s}  "
            f"Lyap={lyap_rms:.12e}  "
            f"Time={time_rms:.12e}  "
            f"Freq={freq_rms:.12e}  "
            f"time_err={time_error:.3e}  "
            f"freq_err={freq_error:.3e}"
        )

    add_gate(
        gates,
        "Lyapunov residuals",
        all(value <= TOL["lyapunov_residual_relative"] for value in lyapunov_residuals.values()),
        lyapunov_residuals,
        f"relative residual <= {TOL['lyapunov_residual_relative']:.3e}",
    )

    add_gate(
        gates,
        "Time-domain impulse energy matches Lyapunov RMS",
        all(value <= TOL["time_vs_lyapunov_relative"] for value in time_errors.values()),
        time_errors,
        f"relative error <= {TOL['time_vs_lyapunov_relative']:.3e}",
    )

    add_gate(
        gates,
        "Frequency-domain PSD integral matches Lyapunov RMS",
        all(value <= TOL["frequency_vs_lyapunov_relative"] for value in frequency_errors.values()),
        frequency_errors,
        f"relative error <= {TOL['frequency_vs_lyapunov_relative']:.3e}",
    )

    lpf_ozd_rms = rms_results["lpf_ozd"]["lyapunov_rms"]
    lpf_czd_rms = rms_results["lpf_czd"]["lyapunov_rms"]
    bpf_ozd_rms = rms_results["bpf_ozd"]["lyapunov_rms"]
    bpf_czd_rms = rms_results["bpf_czd"]["lyapunov_rms"]

    lpf_improvement = lpf_ozd_rms / max(lpf_czd_rms, np.finfo(float).eps)
    bpf_improvement = bpf_ozd_rms / max(bpf_czd_rms, np.finfo(float).eps)

    add_gate(
        gates,
        "Closed-loop reduces LPF and BPF disturbance RMS",
        lpf_improvement > TOL["closed_loop_improvement_required"] and bpf_improvement > TOL["closed_loop_improvement_required"],
        {
            "lpf_open_closed_rms_ratio": lpf_improvement,
            "bpf_open_closed_rms_ratio": bpf_improvement,
            "lpf_ozd_rms": lpf_ozd_rms,
            "lpf_czd_rms": lpf_czd_rms,
            "bpf_ozd_rms": bpf_ozd_rms,
            "bpf_czd_rms": bpf_czd_rms,
        },
        "closed-loop RMS must be lower than open-loop RMS for both shaped disturbances",
    )

    add_gate(
        gates,
        "BPF suppresses lower-frequency DC content relative to LPF",
        bpf_czd_rms < lpf_czd_rms * (1.0 + TOL["filter_rms_ordering_relative"]),
        {
            "bpf_czd_rms": bpf_czd_rms,
            "lpf_czd_rms": lpf_czd_rms,
            "ratio_bpf_to_lpf": bpf_czd_rms / max(lpf_czd_rms, np.finfo(float).eps),
        },
        "BPF czd RMS should be below LPF czd RMS for this low-frequency-sensitive 3DOF benchmark",
    )

    banner("LOCAL DAMPING SENSITIVITY CHECK")
    base_zeta = FLEXIBLE_DAMPING_RATIO
    eps1 = 1.0e-3
    eps2 = 5.0e-4

    def bpf_czd_lyap_rms_at_zeta(zeta_value: float) -> float:
        return lyapunov_rms(build_systems(flexible_damping_ratio=zeta_value)["bpf_czd"])[0]

    rms_plus_1 = bpf_czd_lyap_rms_at_zeta(base_zeta * (1.0 + eps1))
    rms_minus_1 = bpf_czd_lyap_rms_at_zeta(base_zeta * (1.0 - eps1))
    rms_plus_2 = bpf_czd_lyap_rms_at_zeta(base_zeta * (1.0 + eps2))
    rms_minus_2 = bpf_czd_lyap_rms_at_zeta(base_zeta * (1.0 - eps2))

    sensitivity_1 = (rms_plus_1 - rms_minus_1) / (2.0 * base_zeta * eps1)
    sensitivity_2 = (rms_plus_2 - rms_minus_2) / (2.0 * base_zeta * eps2)
    sensitivity_convergence_error = scalar_relative_error(sensitivity_1, sensitivity_2)

    print(f"base zeta = {base_zeta:.12e}")
    print(f"sensitivity eps={eps1:.1e}: {sensitivity_1:.12e}")
    print(f"sensitivity eps={eps2:.1e}: {sensitivity_2:.12e}")
    print(f"relative convergence error: {sensitivity_convergence_error:.12e}")

    add_gate(
        gates,
        "Finite-difference damping sensitivity converges",
        abs(sensitivity_2) > TOL["sensitivity_nonzero_min_abs"]
        and sensitivity_convergence_error <= TOL["sensitivity_convergence_relative"],
        {
            "base_zeta": base_zeta,
            "sensitivity_eps_1e_3": sensitivity_1,
            "sensitivity_eps_5e_4": sensitivity_2,
            "relative_convergence_error": sensitivity_convergence_error,
        },
        f"nonzero sensitivity and relative convergence <= {TOL['sensitivity_convergence_relative']:.3e}",
    )

    write_octave_script(systems)

    banner("GNU OCTAVE LYAPUNOV CROSS-VALIDATION")
    print(f"Generated: {OCTAVE_SCRIPT.relative_to(ROOT)}")

    octave_process = subprocess.run(
        ["octave", "--quiet", "--no-gui", str(OCTAVE_SCRIPT)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )

    print("--- Octave stdout ---")
    print(octave_process.stdout.rstrip())
    print("--- Octave stderr ---")
    print(octave_process.stderr.rstrip())

    octave_completed = octave_process.returncode == 0 and "OCTAVE_STAGE4_COMPLETED" in octave_process.stdout

    add_gate(
        gates,
        "Octave execution",
        octave_completed,
        {"returncode": int(octave_process.returncode), "completion_marker": "OCTAVE_STAGE4_COMPLETED" in octave_process.stdout},
        "return code 0 and completion marker present",
    )

    octave_metrics: dict[str, Any] = {}

    if octave_completed:
        octave_rms_values = load_csv_vector(GENERATED_DIR / "octave_rms_values.csv")
        octave_residual_values = load_csv_vector(GENERATED_DIR / "octave_residual_values.csv")

        octave_rms_by_name = {name: float(octave_rms_values[index]) for index, name in enumerate(system_names)}
        octave_residual_by_name = {name: float(octave_residual_values[index]) for index, name in enumerate(system_names)}
        octave_errors = {
            name: scalar_relative_error(rms_results[name]["lyapunov_rms"], octave_rms_by_name[name])
            for name in system_names
        }

        add_gate(
            gates,
            "Python-Octave Lyapunov RMS agreement",
            all(value <= TOL["octave_lyapunov_relative"] for value in octave_errors.values()),
            octave_errors,
            f"relative RMS error <= {TOL['octave_lyapunov_relative']:.3e}",
        )

        octave_metrics = {
            "rms_by_system": octave_rms_by_name,
            "residual_by_system": octave_residual_by_name,
            "relative_errors": octave_errors,
        }

    passed_gate_count = sum(1 for gate in gates if gate["passed"])
    failed_gates = [gate["name"] for gate in gates if not gate["passed"]]
    all_gates_passed = len(failed_gates) == 0

    metrics.update(
        {
            "status": "PASS_TIME_FREQ_LYAPUNOV" if all_gates_passed else "FAIL",
            "next_authorized_stage": "STAGE5_SENSITIVITY_AND_CONDITIONING" if all_gates_passed else "NONE",
            "parameters": {
                "m_base_kg": M_BASE_KG,
                "m2_kg": MIDDLE_MASS_FACTOR * M_BASE_KG,
                "spring_stiffness_n_m": SPRING_STIFFNESS_N_M,
                "flexible_damping_ratio": FLEXIBLE_DAMPING_RATIO,
                "acs_frequency_hz": ACS_FREQUENCY_HZ,
                "acs_damping_ratio": ACS_DAMPING_RATIO,
                "opd_scale": OPD_SCALE,
                "metrology_gain": METROLOGY_GAIN,
                "pd_kp": PD_PROPORTIONAL_GAIN,
                "pd_kd": PD_DERIVATIVE_GAIN,
                "pd_tau_d_s": PD_DERIVATIVE_FILTER_TAU,
                "omega_ru_rad_s": OMEGA_RU,
                "omega_ro_rad_s": OMEGA_RO,
            },
            "dimensions": measured_state_counts,
            "poles": {name: complex_list(values) for name, values in poles.items()},
            "max_real_parts": max_real_parts,
            "dominant_closed_loop_mode_hz": dominant_closed_hz,
            "dominant_closed_loop_440hz_relative_error": dominant_closed_error,
            "rms_results": rms_results,
            "closed_loop_improvement": {
                "lpf_open_closed_rms_ratio": lpf_improvement,
                "bpf_open_closed_rms_ratio": bpf_improvement,
            },
            "sensitivity": {
                "parameter": "flexible_modal_damping_ratio",
                "base_value": base_zeta,
                "bpf_czd_rms_plus_eps1": rms_plus_1,
                "bpf_czd_rms_minus_eps1": rms_minus_1,
                "bpf_czd_rms_plus_eps2": rms_plus_2,
                "bpf_czd_rms_minus_eps2": rms_minus_2,
                "sensitivity_eps_1e_3": sensitivity_1,
                "sensitivity_eps_5e_4": sensitivity_2,
                "relative_convergence_error": sensitivity_convergence_error,
            },
            "octave": octave_metrics,
            "gates": gates,
            "passed_gate_count": passed_gate_count,
            "total_gate_count": len(gates),
            "failed_gates": failed_gates,
        }
    )

    METRICS_FILE.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    banner("STAGE 4 GATE SUMMARY")
    for gate in gates:
        print(f"{'PASS' if gate['passed'] else 'FAIL':4s}  {gate['name']}")

    print()
    print(f"GATES_PASSED: {passed_gate_count}/{len(gates)}")
    print(f"METRICS_FILE: {METRICS_FILE.relative_to(ROOT)}")
    print(f"FINAL_ACCEPTANCE_CRITERION_RELATIVE_ERROR: {FINAL_LITERATURE_RELATIVE_ERROR:.6f}")

    if all_gates_passed:
        print("STAGE4_RESULT: PASS_TIME_FREQ_LYAPUNOV")
        print("NEXT_AUTHORIZED_STAGE: STAGE5_SENSITIVITY_AND_CONDITIONING")
        return 0

    print("FAILED_GATES: " + ", ".join(failed_gates))
    print("STAGE4_RESULT: FAIL")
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
            "stage": "4",
            "status": "ERROR",
            "exception_type": type(exc).__name__,
            "exception": str(exc),
            "traceback": traceback.format_exc(),
        }

        METRICS_FILE.write_text(json.dumps(failure_report, indent=2, ensure_ascii=False), encoding="utf-8")

        print("UNHANDLED_EXCEPTION")
        traceback.print_exc()
        print("STAGE4_RESULT: ERROR")
        print("NEXT_AUTHORIZED_STAGE: NONE")
        raise