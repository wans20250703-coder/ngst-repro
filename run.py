#!/usr/bin/env python3
"""
NGST reproduction project
Stage 2A: 3DOF structural dynamics and modal-analysis verification.

Scope of this run.py
--------------------
This stage verifies the numerical and software foundation for the 3DOF
structural dynamics part of the NGST reproduction:
  1. Build a symmetric positive-definite 3DOF second-order structural model.
  2. Solve K phi = lambda M phi in Python.
  3. Check modal mass normalization, orthogonality, eigenpair residuals.
  4. Add Rayleigh damping and verify damped first-order stability.
  5. Cross-check static response and frequency response.
  6. Generate MATLAB R2015a-compatible Octave code and compare Python vs Octave.
  7. Write detailed metrics to reports/stage2_metrics.json.

Important status note
---------------------
The 3DOF numerical matrices in this file are a provisional benchmark model.
They are not claimed to be the paper's exact 3DOF parameters. The source
material available in the current conversation confirms the methodology:
the thesis uses a simple 3DOF sample problem before applying the equations
to the full NGST model, assembles structural/disturbance/optics/control
sub-models into a state-space system, and uses y as measured outputs and z
as performance outputs. However, the exact 3DOF numeric parameters are not
present in the available excerpts.

Final project acceptance criterion from WAN:
  final reproduced indicators must be within 5 percent of literature values.

For this Stage 2A gate, the acceptance is numerical self-consistency and
Python-Octave agreement, not yet paper-value agreement.
"""

from __future__ import annotations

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
from scipy.linalg import eigh, eigvals


ROOT = Path(__file__).resolve().parent
GENERATED_DIR = ROOT / "generated" / "stage2"
REPORT_DIR = ROOT / "reports"
METRICS_FILE = REPORT_DIR / "stage2_metrics.json"
OCTAVE_SCRIPT = GENERATED_DIR / "stage2_verify.m"

np.set_printoptions(precision=12, suppress=False, linewidth=160)


FINAL_LITERATURE_ACCEPTANCE_RELATIVE_ERROR = 0.05

TOL = {
    "symmetry_abs": 1.0e-12,
    "positive_eigenvalue": 1.0e-12,
    "mass_orthogonality_abs": 1.0e-10,
    "stiffness_orthogonality_relative": 1.0e-9,
    "eigenpair_relative_residual": 1.0e-11,
    "rayleigh_target_abs": 1.0e-10,
    "state_space_max_real_part_upper_bound": -1.0e-12,
    "static_modal_relative_error": 1.0e-11,
    "octave_frequency_relative_error": 1.0e-8,
    "octave_mac_minimum": 1.0 - 1.0e-8,
    "octave_static_relative_error": 1.0e-8,
    "octave_frf_relative_error": 1.0e-7,
}


# ---------------------------------------------------------------------------
# Provisional 3DOF benchmark model
# ---------------------------------------------------------------------------
# The physical topology is the standard aerospace/precision-structure benchmark:
# three coupled generalized coordinates with symmetric M and K, light
# proportional damping, a disturbance force vector, and a scalar optical-like
# performance readout vector.
#
# The values are deliberately well-conditioned. They are not tuned to the
# literature, because exact 3DOF table values are not in the currently available
# source excerpts.
M = np.array(
    [
        [12.0, 0.40, 0.20],
        [0.40, 9.00, 0.30],
        [0.20, 0.30, 6.50],
    ],
    dtype=float,
)

K = np.array(
    [
        [210.0, -90.0, 0.0],
        [-90.0, 160.0, -70.0],
        [0.0, -70.0, 120.0],
    ],
    dtype=float,
)

FORCE_VECTOR = np.array([1.0, 0.20, -0.10], dtype=float)
OUTPUT_VECTOR = np.array([0.30, -0.40, 1.00], dtype=float)

TARGET_ZETA_MODE_1 = 0.005
TARGET_ZETA_MODE_3 = 0.005

FRF_FREQUENCIES_HZ = np.array(
    [0.05, 0.10, 0.20, 0.35, 0.55, 0.80, 1.10, 1.50],
    dtype=float,
)


def banner(text: str) -> None:
    print()
    print("=" * 78)
    print(text)
    print("=" * 78)


def as_float(value: Any) -> float:
    return float(np.asarray(value))


def matrix_to_octave(name: str, matrix: np.ndarray) -> str:
    array = np.asarray(matrix)
    if array.ndim == 1:
        array = array.reshape(-1, 1)

    rows = []
    for row in array:
        rows.append(" ".join(f"{float(value):.17e}" for value in row))

    body = ";\n    ".join(rows)
    return f"{name} = [\n    {body}\n];"


def relative_error(reference: np.ndarray, candidate: np.ndarray) -> float:
    reference = np.asarray(reference)
    candidate = np.asarray(candidate)
    denominator = max(float(np.linalg.norm(reference)), np.finfo(float).eps)
    return float(np.linalg.norm(candidate - reference) / denominator)


def max_off_diagonal_abs(matrix: np.ndarray) -> float:
    matrix = np.asarray(matrix)
    return float(np.max(np.abs(matrix - np.diag(np.diag(matrix)))))


def scalar_mac(phi_a: np.ndarray, phi_b: np.ndarray, mass: np.ndarray) -> float:
    numerator = abs(phi_a.T @ mass @ phi_b) ** 2
    denominator = abs(phi_a.T @ mass @ phi_a) * abs(phi_b.T @ mass @ phi_b)
    return float(numerator / denominator)


def compute_frf(
    mass: np.ndarray,
    damping: np.ndarray,
    stiffness: np.ndarray,
    force: np.ndarray,
    output: np.ndarray,
    frequencies_hz: np.ndarray,
) -> np.ndarray:
    response = np.zeros(len(frequencies_hz), dtype=complex)

    for index, frequency_hz in enumerate(frequencies_hz):
        omega = 2.0 * math.pi * frequency_hz
        dynamic_stiffness = stiffness + 1j * omega * damping - omega**2 * mass
        displacement = np.linalg.solve(dynamic_stiffness, force)
        response[index] = output @ displacement

    return response


def write_octave_script(
    mass: np.ndarray,
    damping: np.ndarray,
    stiffness: np.ndarray,
    force: np.ndarray,
    output: np.ndarray,
    frequencies_hz: np.ndarray,
) -> None:
    """
    Generate MATLAB R2015a-compatible Octave script.

    Avoided deliberately:
      - string objects
      - table
      - jsonencode
      - implicit expansion
      - local functions inside script
    """
    octave_text = f"""% Auto-generated by run.py.
% NGST reproduction, Stage 2A.
% MATLAB R2015a-compatible syntax.

clear;
clc;
format long e;

output_dir = fileparts(mfilename('fullpath'));

{matrix_to_octave("M", mass)}

{matrix_to_octave("C", damping)}

{matrix_to_octave("K", stiffness)}

{matrix_to_octave("force_vector", force)}

{matrix_to_octave("output_vector", output)}

{matrix_to_octave("frf_frequencies_hz", frequencies_hz)}

[phi, lambda_matrix] = eig(K, M);
lambda = real(diag(lambda_matrix));
[lambda, order] = sort(lambda, 'ascend');
phi = real(phi(:, order));

for mode_index = 1:size(phi, 2)
    generalized_mass = phi(:, mode_index)' * M * phi(:, mode_index);
    phi(:, mode_index) = phi(:, mode_index) / sqrt(generalized_mass);

    [unused_value, largest_index] = max(abs(phi(:, mode_index)));
    if phi(largest_index, mode_index) < 0
        phi(:, mode_index) = -phi(:, mode_index);
    end
end

omega_n = sqrt(lambda);
frequency_hz = omega_n / (2.0 * pi);

static_displacement = K \\ force_vector;

number_of_frequencies = length(frf_frequencies_hz);
frf_real = zeros(number_of_frequencies, 1);
frf_imag = zeros(number_of_frequencies, 1);

for frequency_index = 1:number_of_frequencies
    omega = 2.0 * pi * frf_frequencies_hz(frequency_index);
    dynamic_stiffness = K + 1i * omega * C - omega^2 * M;
    displacement = dynamic_stiffness \\ force_vector;
    response = output_vector' * displacement;
    frf_real(frequency_index) = real(response);
    frf_imag(frequency_index) = imag(response);
end

modal_mass = phi' * M * phi;
modal_stiffness = phi' * K * phi;

dlmwrite(fullfile(output_dir, 'octave_lambda.csv'), ...
         lambda, 'delimiter', ',', 'precision', '%.17e');
dlmwrite(fullfile(output_dir, 'octave_omega.csv'), ...
         omega_n, 'delimiter', ',', 'precision', '%.17e');
dlmwrite(fullfile(output_dir, 'octave_frequency_hz.csv'), ...
         frequency_hz, 'delimiter', ',', 'precision', '%.17e');
dlmwrite(fullfile(output_dir, 'octave_modes.csv'), ...
         phi, 'delimiter', ',', 'precision', '%.17e');
dlmwrite(fullfile(output_dir, 'octave_modal_mass.csv'), ...
         modal_mass, 'delimiter', ',', 'precision', '%.17e');
dlmwrite(fullfile(output_dir, 'octave_modal_stiffness.csv'), ...
         modal_stiffness, 'delimiter', ',', 'precision', '%.17e');
dlmwrite(fullfile(output_dir, 'octave_static.csv'), ...
         static_displacement, 'delimiter', ',', 'precision', '%.17e');
dlmwrite(fullfile(output_dir, 'octave_frf_real.csv'), ...
         frf_real, 'delimiter', ',', 'precision', '%.17e');
dlmwrite(fullfile(output_dir, 'octave_frf_imag.csv'), ...
         frf_imag, 'delimiter', ',', 'precision', '%.17e');

disp('OCTAVE_STAGE2_COMPLETED');
disp('Natural frequencies in Hz:');
disp(frequency_hz);
"""
    OCTAVE_SCRIPT.write_text(octave_text, encoding="utf-8")


def load_csv_vector(path: Path) -> np.ndarray:
    return np.atleast_1d(np.loadtxt(path, delimiter=",")).reshape(-1)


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


def main() -> int:
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    gates: list[dict[str, Any]] = []

    metrics: dict[str, Any] = {
        "stage": "2A",
        "stage_name": "3DOF structural dynamics and modal verification",
        "status": "RUNNING",
        "model_status": "PROVISIONAL_BENCHMARK_NOT_PAPER_NUMERIC_MATCH",
        "final_literature_acceptance_relative_error": FINAL_LITERATURE_ACCEPTANCE_RELATIVE_ERROR,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "tolerances": TOL,
        "source_basis": {
            "available_in_conversation": [
                "The thesis develops a simple 3DOF sample problem before applying the equations to the full NGST observatory.",
                "The integrated model comprises disturbance sources, structures, optics and control systems.",
                "The sample problem assembles sub-models into an overall state-space system and analyzes stability.",
                "The optics/performance model is represented by a linear sensitivity relationship from structural displacement to OPD-like performance.",
                "Measured outputs y and performance outputs z are distinct.",
            ],
            "missing_for_this_stage": [
                "Exact 3DOF mass values from the paper.",
                "Exact 3DOF stiffness values from the paper.",
                "Exact damping assumptions for the 3DOF example, if numerically specified.",
                "Exact disturbance and optics sensitivity vectors for the 3DOF example.",
            ],
            "assumption_policy": "Use standard aerospace-domain assumptions when paper details are absent, document them, and only block uncertainties that materially affect literature-value comparison.",
        },
    }

    banner("NGST REPRODUCTION: STAGE 2A")
    print("Purpose: 3DOF structural dynamics and modal-analysis verification")
    print("Model status: PROVISIONAL benchmark; exact paper numeric parameters not yet verified")
    print(f"Final project acceptance: <= {100.0 * FINAL_LITERATURE_ACCEPTANCE_RELATIVE_ERROR:.1f}% error vs literature values")
    print(f"Python: {sys.version.split()[0]}")
    print(f"NumPy:  {np.__version__}")
    print(f"SciPy:  {scipy.__version__}")

    banner("MODEL MATRICES")
    print("M =")
    print(M)
    print("K =")
    print(K)
    print("force_vector =")
    print(FORCE_VECTOR)
    print("output_vector =")
    print(OUTPUT_VECTOR)

    mass_symmetry_error = float(np.max(np.abs(M - M.T)))
    stiffness_symmetry_error = float(np.max(np.abs(K - K.T)))
    mass_eigenvalues = np.linalg.eigvalsh(M)
    stiffness_eigenvalues = np.linalg.eigvalsh(K)

    add_gate(
        gates,
        "Mass matrix symmetry",
        mass_symmetry_error <= TOL["symmetry_abs"],
        mass_symmetry_error,
        f"max|M-M^T| <= {TOL['symmetry_abs']:.3e}",
    )
    add_gate(
        gates,
        "Stiffness matrix symmetry",
        stiffness_symmetry_error <= TOL["symmetry_abs"],
        stiffness_symmetry_error,
        f"max|K-K^T| <= {TOL['symmetry_abs']:.3e}",
    )
    add_gate(
        gates,
        "Mass matrix positive definiteness",
        float(np.min(mass_eigenvalues)) > TOL["positive_eigenvalue"],
        mass_eigenvalues.tolist(),
        f"min eig(M) > {TOL['positive_eigenvalue']:.3e}",
    )
    add_gate(
        gates,
        "Stiffness matrix positive definiteness",
        float(np.min(stiffness_eigenvalues)) > TOL["positive_eigenvalue"],
        stiffness_eigenvalues.tolist(),
        f"min eig(K) > {TOL['positive_eigenvalue']:.3e}",
    )

    eigenvalues, modes = eigh(K, M)
    omega_n = np.sqrt(eigenvalues)
    natural_frequencies_hz = omega_n / (2.0 * math.pi)

    for index in range(modes.shape[1]):
        largest_index = int(np.argmax(np.abs(modes[:, index])))
        if modes[largest_index, index] < 0.0:
            modes[:, index] *= -1.0

    modal_mass = modes.T @ M @ modes
    modal_stiffness = modes.T @ K @ modes

    mass_identity_error = float(np.max(np.abs(modal_mass - np.eye(3))))
    stiffness_offdiag_abs = max_off_diagonal_abs(modal_stiffness)
    stiffness_offdiag_relative = stiffness_offdiag_abs / max(
        float(np.max(np.abs(np.diag(modal_stiffness)))),
        np.finfo(float).eps,
    )

    eigenpair_residuals = []
    for index in range(3):
        vector = modes[:, index]
        value = eigenvalues[index]
        residual = K @ vector - value * (M @ vector)
        scale = np.linalg.norm(K @ vector) + abs(value) * np.linalg.norm(M @ vector)
        eigenpair_residuals.append(float(np.linalg.norm(residual) / max(scale, np.finfo(float).eps)))

    banner("PYTHON MODAL SOLUTION")
    print("Generalized eigenvalues lambda =")
    print(eigenvalues)
    print("Natural angular frequencies, rad/s =")
    print(omega_n)
    print("Natural frequencies, Hz =")
    print(natural_frequencies_hz)
    print("Mass-normalized mode matrix Phi =")
    print(modes)
    print("Phi^T M Phi =")
    print(modal_mass)
    print("Phi^T K Phi =")
    print(modal_stiffness)

    add_gate(
        gates,
        "Positive generalized eigenvalues",
        float(np.min(eigenvalues)) > TOL["positive_eigenvalue"],
        eigenvalues.tolist(),
        f"all lambda > {TOL['positive_eigenvalue']:.3e}",
    )
    add_gate(
        gates,
        "Mass normalization and orthogonality",
        mass_identity_error <= TOL["mass_orthogonality_abs"],
        mass_identity_error,
        f"max|Phi^T M Phi-I| <= {TOL['mass_orthogonality_abs']:.3e}",
    )
    add_gate(
        gates,
        "Stiffness modal orthogonality",
        stiffness_offdiag_relative <= TOL["stiffness_orthogonality_relative"],
        stiffness_offdiag_relative,
        f"relative max offdiag(Phi^T K Phi) <= {TOL['stiffness_orthogonality_relative']:.3e}",
    )
    add_gate(
        gates,
        "Generalized eigenpair residuals",
        max(eigenpair_residuals) <= TOL["eigenpair_relative_residual"],
        eigenpair_residuals,
        f"maximum normalized residual <= {TOL['eigenpair_relative_residual']:.3e}",
    )

    rayleigh_system = np.array(
        [
            [1.0 / (2.0 * omega_n[0]), omega_n[0] / 2.0],
            [1.0 / (2.0 * omega_n[2]), omega_n[2] / 2.0],
        ],
        dtype=float,
    )
    rayleigh_targets = np.array([TARGET_ZETA_MODE_1, TARGET_ZETA_MODE_3], dtype=float)
    rayleigh_alpha, rayleigh_beta = np.linalg.solve(rayleigh_system, rayleigh_targets)

    C = rayleigh_alpha * M + rayleigh_beta * K
    modal_damping = modes.T @ C @ modes
    modal_damping_ratios = np.diag(modal_damping) / (2.0 * omega_n)

    target_damping_error = max(
        abs(modal_damping_ratios[0] - TARGET_ZETA_MODE_1),
        abs(modal_damping_ratios[2] - TARGET_ZETA_MODE_3),
    )

    banner("PROPORTIONAL DAMPING")
    print(f"Rayleigh alpha = {rayleigh_alpha:.17e}")
    print(f"Rayleigh beta  = {rayleigh_beta:.17e}")
    print("C =")
    print(C)
    print("Phi^T C Phi =")
    print(modal_damping)
    print("Modal damping ratios =")
    print(modal_damping_ratios)

    add_gate(
        gates,
        "Positive Rayleigh coefficients",
        rayleigh_alpha > 0.0 and rayleigh_beta > 0.0,
        {"alpha": float(rayleigh_alpha), "beta": float(rayleigh_beta)},
        "alpha > 0 and beta > 0",
    )
    add_gate(
        gates,
        "Rayleigh target damping",
        target_damping_error <= TOL["rayleigh_target_abs"],
        float(target_damping_error),
        f"mode 1 and mode 3 damping-ratio absolute error <= {TOL['rayleigh_target_abs']:.3e}",
    )

    zero = np.zeros((3, 3), dtype=float)
    identity = np.eye(3, dtype=float)
    state_matrix = np.block(
        [
            [zero, identity],
            [-np.linalg.solve(M, K), -np.linalg.solve(M, C)],
        ]
    )
    state_eigenvalues = eigvals(state_matrix)
    maximum_state_real_part = float(np.max(np.real(state_eigenvalues)))

    banner("STATE-SPACE CHECK")
    print("State eigenvalues =")
    print(state_eigenvalues)

    add_gate(
        gates,
        "Damped state-space asymptotic stability",
        maximum_state_real_part < TOL["state_space_max_real_part_upper_bound"],
        maximum_state_real_part,
        f"max real(eig(A)) < {TOL['state_space_max_real_part_upper_bound']:.3e}",
    )

    static_direct = np.linalg.solve(K, FORCE_VECTOR)
    static_modal = modes @ np.diag(1.0 / eigenvalues) @ modes.T @ FORCE_VECTOR
    static_modal_error = relative_error(static_direct, static_modal)

    banner("STATIC RESPONSE")
    print("Direct static displacement =")
    print(static_direct)
    print("Complete modal displacement =")
    print(static_modal)
    print(f"Relative error = {static_modal_error:.17e}")

    add_gate(
        gates,
        "Complete modal static reconstruction",
        static_modal_error <= TOL["static_modal_relative_error"],
        static_modal_error,
        f"relative direct/modal error <= {TOL['static_modal_relative_error']:.3e}",
    )

    python_frf = compute_frf(M, C, K, FORCE_VECTOR, OUTPUT_VECTOR, FRF_FREQUENCIES_HZ)

    banner("PYTHON FREQUENCY RESPONSE")
    for frequency_hz, value in zip(FRF_FREQUENCIES_HZ, python_frf):
        print(
            f"{frequency_hz:9.4f} Hz  "
            f"real={value.real:+.12e}  "
            f"imag={value.imag:+.12e}  "
            f"abs={abs(value):.12e}"
        )

    write_octave_script(M, C, K, FORCE_VECTOR, OUTPUT_VECTOR, FRF_FREQUENCIES_HZ)

    banner("OCTAVE CROSS-VALIDATION")
    print(f"Generated: {OCTAVE_SCRIPT.relative_to(ROOT)}")

    octave_process = subprocess.run(
        ["octave", "--quiet", "--no-gui", str(OCTAVE_SCRIPT)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    print("--- Octave stdout ---")
    print(octave_process.stdout.rstrip())
    print("--- Octave stderr ---")
    print(octave_process.stderr.rstrip())

    octave_completed = octave_process.returncode == 0 and "OCTAVE_STAGE2_COMPLETED" in octave_process.stdout

    add_gate(
        gates,
        "Octave execution",
        octave_completed,
        {
            "returncode": int(octave_process.returncode),
            "completion_marker": "OCTAVE_STAGE2_COMPLETED" in octave_process.stdout,
        },
        "return code 0 and completion marker present",
    )

    octave_metrics: dict[str, Any] = {}

    if octave_completed:
        octave_lambda = load_csv_vector(GENERATED_DIR / "octave_lambda.csv")
        octave_omega = load_csv_vector(GENERATED_DIR / "octave_omega.csv")
        octave_frequency_hz = load_csv_vector(GENERATED_DIR / "octave_frequency_hz.csv")
        octave_modes = np.loadtxt(GENERATED_DIR / "octave_modes.csv", delimiter=",")
        octave_modal_mass = np.loadtxt(GENERATED_DIR / "octave_modal_mass.csv", delimiter=",")
        octave_modal_stiffness = np.loadtxt(GENERATED_DIR / "octave_modal_stiffness.csv", delimiter=",")
        octave_static = load_csv_vector(GENERATED_DIR / "octave_static.csv")
        octave_frf_real = load_csv_vector(GENERATED_DIR / "octave_frf_real.csv")
        octave_frf_imag = load_csv_vector(GENERATED_DIR / "octave_frf_imag.csv")
        octave_frf = octave_frf_real + 1j * octave_frf_imag

        frequency_relative_error = relative_error(natural_frequencies_hz, octave_frequency_hz)

        mac_matrix = np.zeros((3, 3), dtype=float)
        for row in range(3):
            for column in range(3):
                mac_matrix[row, column] = scalar_mac(modes[:, row], octave_modes[:, column], M)

        diagonal_mac = np.diag(mac_matrix)
        minimum_diagonal_mac = float(np.min(diagonal_mac))
        static_octave_error = relative_error(static_direct, octave_static)
        frf_octave_error = relative_error(python_frf, octave_frf)

        print("Octave generalized eigenvalues =")
        print(octave_lambda)
        print("Octave natural frequencies, Hz =")
        print(octave_frequency_hz)
        print("Frequency relative error =")
        print(frequency_relative_error)
        print("Mass-weighted MAC matrix =")
        print(mac_matrix)
        print("Octave Phi^T M Phi =")
        print(octave_modal_mass)
        print("Octave Phi^T K Phi =")
        print(octave_modal_stiffness)
        print("Octave static displacement =")
        print(octave_static)
        print("Static relative error =")
        print(static_octave_error)
        print("FRF relative error =")
        print(frf_octave_error)

        add_gate(
            gates,
            "Python-Octave natural-frequency agreement",
            frequency_relative_error <= TOL["octave_frequency_relative_error"],
            frequency_relative_error,
            f"relative frequency-vector error <= {TOL['octave_frequency_relative_error']:.3e}",
        )
        add_gate(
            gates,
            "Python-Octave mode-shape MAC",
            minimum_diagonal_mac >= TOL["octave_mac_minimum"],
            diagonal_mac.tolist(),
            f"minimum paired mass-weighted MAC >= {TOL['octave_mac_minimum']:.12f}",
        )
        add_gate(
            gates,
            "Python-Octave static-response agreement",
            static_octave_error <= TOL["octave_static_relative_error"],
            static_octave_error,
            f"relative static-response error <= {TOL['octave_static_relative_error']:.3e}",
        )
        add_gate(
            gates,
            "Python-Octave FRF agreement",
            frf_octave_error <= TOL["octave_frf_relative_error"],
            frf_octave_error,
            f"relative complex FRF error <= {TOL['octave_frf_relative_error']:.3e}",
        )

        octave_metrics = {
            "generalized_eigenvalues": octave_lambda.tolist(),
            "omega_rad_s": octave_omega.tolist(),
            "natural_frequencies_hz": octave_frequency_hz.tolist(),
            "modes": octave_modes.tolist(),
            "modal_mass": octave_modal_mass.tolist(),
            "modal_stiffness": octave_modal_stiffness.tolist(),
            "frequency_relative_error": frequency_relative_error,
            "mac_matrix": mac_matrix.tolist(),
            "minimum_diagonal_mac": minimum_diagonal_mac,
            "static_displacement": octave_static.tolist(),
            "static_relative_error": static_octave_error,
            "frf_real": octave_frf_real.tolist(),
            "frf_imag": octave_frf_imag.tolist(),
            "frf_relative_error": frf_octave_error,
        }

    passed_count = sum(1 for gate in gates if gate["passed"])
    failed_gates = [gate["name"] for gate in gates if not gate["passed"]]
    numerical_pass = len(failed_gates) == 0

    paper_parameter_gate = {
        "status": "BLOCKED_FOR_NUMERIC_PAPER_MATCH",
        "reason": (
            "Available source excerpts describe the 3DOF methodology, state-space assembly, "
            "and output/performance definitions, but do not include the exact numeric 3DOF "
            "M, C, K, disturbance, sensor, or optics sensitivity values. Therefore this stage "
            "can validate the numerical machinery but cannot yet claim <=5% agreement against "
            "literature values."
        ),
        "next_required_action": (
            "Extract exact values from full PDF pages covering Sections 2.1.1, 2.2.1, "
            "2.3.1, 2.4.1 and related figures/tables; then replace or calibrate the provisional "
            "matrices and compare natural frequencies, mode shapes, static response, FRFs, "
            "and RMS performance values against the paper."
        ),
    }

    metrics.update(
        {
            "status": "PASS_PROVISIONAL" if numerical_pass else "FAIL",
            "paper_parameter_gate": paper_parameter_gate,
            "mass_matrix": M.tolist(),
            "damping_matrix": C.tolist(),
            "stiffness_matrix": K.tolist(),
            "force_vector": FORCE_VECTOR.tolist(),
            "output_vector": OUTPUT_VECTOR.tolist(),
            "mass_matrix_eigenvalues": mass_eigenvalues.tolist(),
            "stiffness_matrix_eigenvalues": stiffness_eigenvalues.tolist(),
            "generalized_eigenvalues": eigenvalues.tolist(),
            "omega_rad_s": omega_n.tolist(),
            "natural_frequencies_hz": natural_frequencies_hz.tolist(),
            "mass_normalized_modes": modes.tolist(),
            "modal_mass_matrix": modal_mass.tolist(),
            "modal_stiffness_matrix": modal_stiffness.tolist(),
            "eigenpair_relative_residuals": eigenpair_residuals,
            "rayleigh_alpha": float(rayleigh_alpha),
            "rayleigh_beta": float(rayleigh_beta),
            "modal_damping_matrix": modal_damping.tolist(),
            "modal_damping_ratios": modal_damping_ratios.tolist(),
            "state_eigenvalues": [
                {"real": float(value.real), "imag": float(value.imag)}
                for value in state_eigenvalues
            ],
            "static_direct": static_direct.tolist(),
            "static_modal": static_modal.tolist(),
            "static_modal_relative_error": static_modal_error,
            "frf_frequencies_hz": FRF_FREQUENCIES_HZ.tolist(),
            "python_frf": [
                {
                    "real": float(value.real),
                    "imag": float(value.imag),
                    "magnitude": float(abs(value)),
                }
                for value in python_frf
            ],
            "octave": octave_metrics,
            "gates": gates,
            "passed_gate_count": passed_count,
            "total_gate_count": len(gates),
            "failed_gates": failed_gates,
        }
    )

    METRICS_FILE.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    banner("STAGE 2A GATE SUMMARY")
    for gate in gates:
        status = "PASS" if gate["passed"] else "FAIL"
        print(f"{status:4s}  {gate['name']}")

    print()
    print(f"GATES_PASSED: {passed_count}/{len(gates)}")
    print(f"METRICS_FILE: {METRICS_FILE.relative_to(ROOT)}")
    print(f"FINAL_ACCEPTANCE_CRITERION_RELATIVE_ERROR: {FINAL_LITERATURE_ACCEPTANCE_RELATIVE_ERROR:.6f}")

    if numerical_pass:
        print("STAGE2_RESULT: PASS_PROVISIONAL")
        print("PAPER_PARAMETER_GATE: BLOCKED_FOR_NUMERIC_PAPER_MATCH")
        print("PAPER_PARAMETER_GATE_REASON: exact paper 3DOF numeric parameters are not in the available excerpts")
        return 0

    print("FAILED_GATES: " + ", ".join(failed_gates))
    print("STAGE2_RESULT: FAIL")
    print("PAPER_PARAMETER_GATE: BLOCKED_FOR_NUMERIC_PAPER_MATCH")
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception as exc:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        failure = {
            "stage": "2A",
            "status": "ERROR",
            "exception_type": type(exc).__name__,
            "exception": str(exc),
            "traceback": traceback.format_exc(),
        }
        METRICS_FILE.write_text(json.dumps(failure, indent=2, ensure_ascii=False), encoding="utf-8")
        print("UNHANDLED_EXCEPTION")
        traceback.print_exc()
        print("STAGE2_RESULT: ERROR")
        print("PAPER_PARAMETER_GATE: BLOCKED_FOR_NUMERIC_PAPER_MATCH")
        raise
