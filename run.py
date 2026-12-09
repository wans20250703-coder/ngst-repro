#!/usr/bin/env python3
"""
NGST reproduction
Stage 2B: paper-parameter 3DOF structural benchmark validation.

This implementation is independently written in Python. The files under
reference_m are used only as a parameter and literature-target source.
Their software architecture, function layout and algorithms are not reused.

Parameter sources used in this stage
------------------------------------
MIT SSL #5-99 / supplied reference parameter files:

    m1 = m3 = m = 200 kg
    m2 = 4m = 800 kg
    E = 71e9 N/m^2
    A = 0.001 m^2
    l0 = 10 m
    k = E*A/l0 = 7.1e6 N/m

Raw analytical mode shapes:

    phi1 = [1,  1,  1]^T
    phi2 = [1,  0, -1]^T
    phi3 = [2, -1,  2]^T

Literature structural targets:

    generalized eigenvalues = [0, 35500, 53250] rad^2/s^2
    frequencies             = [0, 29.99, 36.73] Hz
    modal masses            = [1200, 400, 2400] kg

Additional 3DOF integration parameters, retained for later stages:

    flexible-mode damping ratio = 0.005
    simulated ACS rigid-mode frequency = 1 Hz
    simulated ACS rigid-mode damping ratio = 0.707

Stage 2B acceptance
-------------------
1. Paper-parameter provenance and internal dimensional identities.
2. Positive-definite mass matrix.
3. Symmetric positive-semidefinite stiffness matrix of rank two.
4. Exactly one structural rigid-body mode.
5. Analytical and numerical generalized eigenvalues agree.
6. Flexible frequencies agree with reported literature values within 5%.
7. Mode shapes agree by mass-weighted MAC.
8. Modal masses agree with reported values within 5%.
9. Undamped/free rigid mode and damped flexible modes are represented correctly.
10. Simulated ACS stabilization produces an asymptotically stable state matrix.
11. Stabilized state-matrix condition number agrees with 5.4583e4 within 5%.
12. Independent Python and GNU Octave calculations agree.

The final project-level literature acceptance threshold remains 5%.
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
from scipy.linalg import eigh, eigvals


# =============================================================================
# Paths and global configuration
# =============================================================================

ROOT = Path(__file__).resolve().parent
GENERATED_DIR = ROOT / "generated" / "stage2b"
REPORT_DIR = ROOT / "reports"

METRICS_FILE = REPORT_DIR / "stage2b_metrics.json"
OCTAVE_SCRIPT = GENERATED_DIR / "stage2b_verify.m"
REFERENCE_PARAMETER_FILE = ROOT / "reference_m" / "build_3dof_model.m"

np.set_printoptions(
    precision=12,
    suppress=False,
    linewidth=160,
)

FINAL_LITERATURE_RELATIVE_ERROR = 0.05

TOL = {
    "parameter_identity_relative": 1.0e-14,
    "symmetry_absolute": 1.0e-9,
    "positive_mass_eigenvalue": 1.0e-10,
    "stiffness_psd_scaled": 1.0e-12,
    "stiffness_rank_tolerance": 1.0e-5,
    "rigid_eigenvalue_absolute": 1.0e-7,
    "analytic_spectrum_relative": 1.0e-11,
    "raw_mode_residual_relative": 1.0e-13,
    "modal_mass_relative": 1.0e-12,
    "mass_orthogonality_absolute": 1.0e-10,
    "modal_stiffness_relative": 1.0e-10,
    "mac_diagonal_minimum": 1.0 - 1.0e-10,
    "mac_off_diagonal_maximum": 1.0e-10,
    "modal_damping_relative": 1.0e-10,
    "unstabilized_zero_eigenvalue_absolute": 1.0e-8,
    "stabilized_real_part_upper_bound": -1.0e-10,
    "octave_spectrum_relative": 1.0e-9,
    "octave_frequency_relative": 1.0e-9,
    "octave_mode_mac_minimum": 1.0 - 1.0e-8,
    "octave_condition_relative": 1.0e-8,
}


# =============================================================================
# Paper/reference parameters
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

LITERATURE_FREQUENCIES_HZ = np.array(
    [0.0, 29.99, 36.73],
    dtype=float,
)

LITERATURE_MODAL_MASSES_KG = np.array(
    [1200.0, 400.0, 2400.0],
    dtype=float,
)

LITERATURE_STABILIZED_CONDITION_NUMBER = 5.4583e4


# =============================================================================
# Independently constructed 3DOF structural model
# =============================================================================

MASS_MATRIX = np.diag(
    [
        M_BASE_KG,
        MIDDLE_MASS_FACTOR * M_BASE_KG,
        M_BASE_KG,
    ]
).astype(float)

STIFFNESS_MATRIX = SPRING_STIFFNESS_N_M * np.array(
    [
        [1.0, -1.0, 0.0],
        [-1.0, 2.0, -1.0],
        [0.0, -1.0, 1.0],
    ],
    dtype=float,
)

RAW_MODE_MATRIX = np.array(
    [
        [1.0, 1.0, 2.0],
        [1.0, 0.0, -1.0],
        [1.0, -1.0, 2.0],
    ],
    dtype=float,
)

ANALYTIC_EIGENVALUES = np.array(
    [
        0.0,
        SPRING_STIFFNESS_N_M / M_BASE_KG,
        3.0 * SPRING_STIFFNESS_N_M / (2.0 * M_BASE_KG),
    ],
    dtype=float,
)

ANALYTIC_FREQUENCIES_HZ = (
    np.sqrt(ANALYTIC_EIGENVALUES) / (2.0 * math.pi)
)


# =============================================================================
# Utility functions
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
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def relative_error(reference: np.ndarray, candidate: np.ndarray) -> float:
    reference_array = np.asarray(reference, dtype=float)
    candidate_array = np.asarray(candidate, dtype=float)

    denominator = max(
        float(np.linalg.norm(reference_array)),
        np.finfo(float).eps,
    )

    return float(
        np.linalg.norm(candidate_array - reference_array) / denominator
    )


def scalar_relative_error(reference: float, candidate: float) -> float:
    denominator = max(abs(float(reference)), np.finfo(float).eps)
    return abs(float(candidate) - float(reference)) / denominator


def max_off_diagonal_absolute(matrix: np.ndarray) -> float:
    array = np.asarray(matrix)
    diagonal = np.diag(np.diag(array))
    return float(np.max(np.abs(array - diagonal)))


def mass_weighted_mac(
    vector_a: np.ndarray,
    vector_b: np.ndarray,
    mass_matrix: np.ndarray,
) -> float:
    vector_a = np.asarray(vector_a, dtype=float).reshape(-1)
    vector_b = np.asarray(vector_b, dtype=float).reshape(-1)

    numerator = abs(vector_a.T @ mass_matrix @ vector_b) ** 2
    denominator = (
        abs(vector_a.T @ mass_matrix @ vector_a)
        * abs(vector_b.T @ mass_matrix @ vector_b)
    )

    return float(numerator / denominator)


def normalize_raw_modes(
    raw_modes: np.ndarray,
    mass_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    modal_mass_matrix = raw_modes.T @ mass_matrix @ raw_modes
    modal_masses = np.diag(modal_mass_matrix)

    normalized_modes = raw_modes @ np.diag(
        1.0 / np.sqrt(modal_masses)
    )

    return normalized_modes, modal_mass_matrix


def sanitize_eigenvalues(
    eigenvalues: np.ndarray,
    zero_tolerance: float,
) -> np.ndarray:
    result = np.real(np.asarray(eigenvalues, dtype=float)).copy()
    result[np.abs(result) <= zero_tolerance] = 0.0
    return result


def generalized_eigenpair_residual(
    stiffness_matrix: np.ndarray,
    mass_matrix: np.ndarray,
    eigenvalue: float,
    eigenvector: np.ndarray,
) -> float:
    eigenvector = np.asarray(eigenvector, dtype=float)

    residual = (
        stiffness_matrix @ eigenvector
        - eigenvalue * mass_matrix @ eigenvector
    )

    scale = (
        np.linalg.norm(stiffness_matrix, ord=2)
        + max(abs(float(eigenvalue)), 1.0)
        * np.linalg.norm(mass_matrix, ord=2)
    ) * max(np.linalg.norm(eigenvector), np.finfo(float).eps)

    return float(np.linalg.norm(residual) / max(scale, np.finfo(float).eps))


def matrix_to_octave(name: str, matrix: np.ndarray) -> str:
    array = np.asarray(matrix, dtype=float)

    if array.ndim == 1:
        array = array.reshape(-1, 1)

    rows = []
    for row in array:
        rows.append(
            " ".join(f"{float(value):.17e}" for value in row)
        )

    body = ";\n    ".join(rows)
    return f"{name} = [\n    {body}\n];"


def load_csv_vector(path: Path) -> np.ndarray:
    return np.atleast_1d(
        np.loadtxt(path, delimiter=",")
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


# =============================================================================
# MATLAB R2015a / GNU Octave independent cross-check
# =============================================================================

def write_octave_script() -> None:
    octave_text = f"""% Auto-generated independent Stage 2B verification.
% MATLAB R2015a-compatible syntax.
%
% This script receives explicit numerical matrices from run.py and performs
% an independent generalized eigensolution. It does not call reference_m.

clear;
clc;
format long e;

output_dir = fileparts(mfilename('fullpath'));

{matrix_to_octave("M", MASS_MATRIX)}

{matrix_to_octave("K", STIFFNESS_MATRIX)}

{matrix_to_octave("phi_target_raw", RAW_MODE_MATRIX)}

zeta_flex = {FLEXIBLE_DAMPING_RATIO:.17e};
f_acs_hz = {ACS_FREQUENCY_HZ:.17e};
zeta_acs = {ACS_DAMPING_RATIO:.17e};

[phi, lambda_matrix] = eig(K, M);
lambda = real(diag(lambda_matrix));
[lambda, order] = sort(lambda, 'ascend');
phi = real(phi(:, order));

zero_threshold = 1.0e-7;
for eigen_index = 1:length(lambda)
    if abs(lambda(eigen_index)) <= zero_threshold
        lambda(eigen_index) = 0.0;
    end
end

modal_mass_target = phi_target_raw' * M * phi_target_raw;
phi_target = phi_target_raw ...
    * diag(1.0 ./ sqrt(diag(modal_mass_target)));

for mode_index = 1:size(phi, 2)
    generalized_mass = phi(:, mode_index)' * M * phi(:, mode_index);
    phi(:, mode_index) = phi(:, mode_index) / sqrt(generalized_mass);

    alignment = phi(:, mode_index)' * M * phi_target(:, mode_index);
    if alignment < 0.0
        phi(:, mode_index) = -phi(:, mode_index);
    end
end

lambda_nonnegative = max(lambda, zeros(size(lambda)));
omega_raw = sqrt(lambda_nonnegative);
frequency_hz = omega_raw / (2.0 * pi);

modal_mass_numeric = phi' * M * phi;
modal_stiffness_numeric = phi' * K * phi;

omega_stabilized = [2.0*pi*f_acs_hz; omega_raw(2); omega_raw(3)];
zeta_stabilized = [zeta_acs; zeta_flex; zeta_flex];

A_stabilized = [zeros(3, 3), eye(3);
                -diag(omega_stabilized.^2), ...
                -2.0*diag(zeta_stabilized .* omega_stabilized)];

condition_stabilized = cond(A_stabilized);
state_eigenvalues = eig(A_stabilized);

dlmwrite(fullfile(output_dir, 'octave_eigenvalues.csv'), ...
         lambda, 'delimiter', ',', 'precision', '%.17e');

dlmwrite(fullfile(output_dir, 'octave_omega_raw.csv'), ...
         omega_raw, 'delimiter', ',', 'precision', '%.17e');

dlmwrite(fullfile(output_dir, 'octave_frequency_hz.csv'), ...
         frequency_hz, 'delimiter', ',', 'precision', '%.17e');

dlmwrite(fullfile(output_dir, 'octave_modes.csv'), ...
         phi, 'delimiter', ',', 'precision', '%.17e');

dlmwrite(fullfile(output_dir, 'octave_target_modal_mass.csv'), ...
         modal_mass_target, 'delimiter', ',', 'precision', '%.17e');

dlmwrite(fullfile(output_dir, 'octave_numeric_modal_mass.csv'), ...
         modal_mass_numeric, 'delimiter', ',', 'precision', '%.17e');

dlmwrite(fullfile(output_dir, 'octave_numeric_modal_stiffness.csv'), ...
         modal_stiffness_numeric, 'delimiter', ',', 'precision', '%.17e');

dlmwrite(fullfile(output_dir, 'octave_condition_stabilized.csv'), ...
         condition_stabilized, 'delimiter', ',', 'precision', '%.17e');

dlmwrite(fullfile(output_dir, 'octave_state_eigenvalues_real.csv'), ...
         real(state_eigenvalues), 'delimiter', ',', 'precision', '%.17e');

dlmwrite(fullfile(output_dir, 'octave_state_eigenvalues_imag.csv'), ...
         imag(state_eigenvalues), 'delimiter', ',', 'precision', '%.17e');

disp('OCTAVE_STAGE2B_COMPLETED');
disp('Generalized eigenvalues:');
disp(lambda);
disp('Natural frequencies in Hz:');
disp(frequency_hz);
disp('Stabilized state-matrix condition number:');
disp(condition_stabilized);
"""

    OCTAVE_SCRIPT.write_text(octave_text, encoding="utf-8")


# =============================================================================
# Main Stage 2B verification
# =============================================================================

def main() -> int:
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    gates: list[dict[str, Any]] = []

    reference_sha256 = file_sha256(REFERENCE_PARAMETER_FILE)

    metrics: dict[str, Any] = {
        "stage": "2B",
        "stage_name": "Paper-parameter 3DOF structural benchmark",
        "status": "RUNNING",
        "implementation": "INDEPENDENT_PYTHON_AND_GENERATED_OCTAVE",
        "reference_code_usage": "PARAMETERS_ONLY",
        "final_literature_relative_error_limit": (
            FINAL_LITERATURE_RELATIVE_ERROR
        ),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "parameter_source": {
            "file": str(
                REFERENCE_PARAMETER_FILE.relative_to(ROOT)
            )
            if REFERENCE_PARAMETER_FILE.exists()
            else str(REFERENCE_PARAMETER_FILE),
            "exists": REFERENCE_PARAMETER_FILE.is_file(),
            "sha256": reference_sha256,
            "usage": (
                "Numeric parameters and literature targets only; "
                "reference implementation was not executed or imported."
            ),
        },
        "tolerances": TOL,
    }

    banner("NGST REPRODUCTION: STAGE 2B")
    print("Paper-parameter 3DOF structural benchmark")
    print("Implementation: independently written Python and Octave")
    print("reference_m usage: numeric parameters and targets only")
    print(
        "Final literature acceptance threshold: "
        f"{100.0 * FINAL_LITERATURE_RELATIVE_ERROR:.1f}%"
    )
    print(f"Python: {sys.version.split()[0]}")
    print(f"NumPy:  {np.__version__}")
    print(f"SciPy:  {scipy.__version__}")
    print(
        "Parameter source present: "
        f"{REFERENCE_PARAMETER_FILE.is_file()}"
    )
    print(f"Parameter source SHA-256: {reference_sha256}")

    # -------------------------------------------------------------------------
    # 1. Parameter identities
    # -------------------------------------------------------------------------

    banner("PAPER PARAMETERS")

    reconstructed_stiffness = (
        YOUNGS_MODULUS_PA
        * CROSS_SECTION_AREA_M2
        / REFERENCE_LENGTH_M
    )

    stiffness_identity_error = scalar_relative_error(
        SPRING_STIFFNESS_N_M,
        reconstructed_stiffness,
    )

    print(f"m                 = {M_BASE_KG:.6f} kg")
    print(
        f"m2                = "
        f"{MIDDLE_MASS_FACTOR * M_BASE_KG:.6f} kg"
    )
    print(f"E                 = {YOUNGS_MODULUS_PA:.12e} Pa")
    print(f"A                 = {CROSS_SECTION_AREA_M2:.12e} m^2")
    print(f"l0                = {REFERENCE_LENGTH_M:.12e} m")
    print(f"k = E*A/l0        = {SPRING_STIFFNESS_N_M:.12e} N/m")
    print(f"zeta_flex         = {FLEXIBLE_DAMPING_RATIO:.8f}")
    print(f"ACS frequency     = {ACS_FREQUENCY_HZ:.8f} Hz")
    print(f"ACS damping ratio = {ACS_DAMPING_RATIO:.8f}")

    add_gate(
        gates,
        "Parameter identity k = E*A/l0",
        stiffness_identity_error
        <= TOL["parameter_identity_relative"],
        stiffness_identity_error,
        (
            "relative error <= "
            f"{TOL['parameter_identity_relative']:.3e}"
        ),
    )

    # -------------------------------------------------------------------------
    # 2. Physical matrix properties
    # -------------------------------------------------------------------------

    banner("PHYSICAL MASS AND STIFFNESS MATRICES")
    print("M =")
    print(MASS_MATRIX)
    print("K =")
    print(STIFFNESS_MATRIX)

    mass_symmetry_error = float(
        np.max(np.abs(MASS_MATRIX - MASS_MATRIX.T))
    )
    stiffness_symmetry_error = float(
        np.max(np.abs(STIFFNESS_MATRIX - STIFFNESS_MATRIX.T))
    )

    mass_matrix_eigenvalues = np.linalg.eigvalsh(MASS_MATRIX)
    stiffness_matrix_eigenvalues = np.linalg.eigvalsh(
        STIFFNESS_MATRIX
    )

    stiffness_scale = max(
        float(np.linalg.norm(STIFFNESS_MATRIX, ord=2)),
        1.0,
    )
    stiffness_psd_lower_bound = (
        -TOL["stiffness_psd_scaled"] * stiffness_scale
    )

    stiffness_rank = int(
        np.linalg.matrix_rank(
            STIFFNESS_MATRIX,
            tol=TOL["stiffness_rank_tolerance"],
        )
    )

    add_gate(
        gates,
        "Mass matrix symmetry",
        mass_symmetry_error <= TOL["symmetry_absolute"],
        mass_symmetry_error,
        (
            "max|M-M^T| <= "
            f"{TOL['symmetry_absolute']:.3e}"
        ),
    )

    add_gate(
        gates,
        "Stiffness matrix symmetry",
        stiffness_symmetry_error <= TOL["symmetry_absolute"],
        stiffness_symmetry_error,
        (
            "max|K-K^T| <= "
            f"{TOL['symmetry_absolute']:.3e}"
        ),
    )

    add_gate(
        gates,
        "Mass matrix positive definiteness",
        float(np.min(mass_matrix_eigenvalues))
        > TOL["positive_mass_eigenvalue"],
        mass_matrix_eigenvalues.tolist(),
        (
            "minimum eig(M) > "
            f"{TOL['positive_mass_eigenvalue']:.3e}"
        ),
    )

    add_gate(
        gates,
        "Stiffness matrix positive semidefiniteness",
        float(np.min(stiffness_matrix_eigenvalues))
        >= stiffness_psd_lower_bound,
        {
            "eigenvalues": stiffness_matrix_eigenvalues.tolist(),
            "lower_bound": stiffness_psd_lower_bound,
        },
        "minimum eig(K) is nonnegative within scaled roundoff",
    )

    add_gate(
        gates,
        "Stiffness matrix rank",
        stiffness_rank == 2,
        stiffness_rank,
        "rank(K) = 2 for one rigid translational mode",
    )

    # -------------------------------------------------------------------------
    # 3. Analytical raw modes and modal masses
    # -------------------------------------------------------------------------

    target_modes_normalized, raw_modal_mass_matrix = (
        normalize_raw_modes(
            RAW_MODE_MATRIX,
            MASS_MATRIX,
        )
    )

    raw_modal_masses = np.diag(raw_modal_mass_matrix)
    raw_modal_mass_error = relative_error(
        LITERATURE_MODAL_MASSES_KG,
        raw_modal_masses,
    )

    raw_mode_residuals = []
    for mode_index in range(3):
        raw_mode_residuals.append(
            generalized_eigenpair_residual(
                STIFFNESS_MATRIX,
                MASS_MATRIX,
                ANALYTIC_EIGENVALUES[mode_index],
                RAW_MODE_MATRIX[:, mode_index],
            )
        )

    maximum_raw_mode_residual = max(raw_mode_residuals)

    banner("ANALYTICAL PAPER MODES")
    print("Raw mode matrix =")
    print(RAW_MODE_MATRIX)
    print("Raw modal mass matrix Phi_raw^T M Phi_raw =")
    print(raw_modal_mass_matrix)
    print("Raw modal masses =")
    print(raw_modal_masses)
    print("Analytical generalized eigenvalues =")
    print(ANALYTIC_EIGENVALUES)
    print("Analytical natural frequencies, Hz =")
    print(ANALYTIC_FREQUENCIES_HZ)
    print("Raw-mode normalized residuals =")
    print(raw_mode_residuals)

    add_gate(
        gates,
        "Raw analytical mode residuals",
        maximum_raw_mode_residual
        <= TOL["raw_mode_residual_relative"],
        raw_mode_residuals,
        (
            "maximum normalized residual <= "
            f"{TOL['raw_mode_residual_relative']:.3e}"
        ),
    )

    add_gate(
        gates,
        "Paper modal masses",
        raw_modal_mass_error
        <= FINAL_LITERATURE_RELATIVE_ERROR,
        {
            "computed_kg": raw_modal_masses.tolist(),
            "literature_kg": LITERATURE_MODAL_MASSES_KG.tolist(),
            "relative_error": raw_modal_mass_error,
        },
        (
            "vector relative error <= "
            f"{FINAL_LITERATURE_RELATIVE_ERROR:.3f}"
        ),
    )

    # -------------------------------------------------------------------------
    # 4. Independent numerical generalized eigensolution
    # -------------------------------------------------------------------------

    numerical_eigenvalues_raw, numerical_modes = eigh(
        STIFFNESS_MATRIX,
        MASS_MATRIX,
    )

    numerical_eigenvalues = sanitize_eigenvalues(
        numerical_eigenvalues_raw,
        TOL["rigid_eigenvalue_absolute"],
    )

    if np.any(
        numerical_eigenvalues
        < -TOL["rigid_eigenvalue_absolute"]
    ):
        numerical_frequencies_hz = np.full(3, np.nan)
    else:
        numerical_frequencies_hz = (
            np.sqrt(np.maximum(numerical_eigenvalues, 0.0))
            / (2.0 * math.pi)
        )

    # Align signs to the analytical target modes. The sign of an eigenvector
    # is arbitrary and has no physical significance.
    for mode_index in range(3):
        alignment = (
            numerical_modes[:, mode_index].T
            @ MASS_MATRIX
            @ target_modes_normalized[:, mode_index]
        )
        if alignment < 0.0:
            numerical_modes[:, mode_index] *= -1.0

    numerical_modal_mass = (
        numerical_modes.T
        @ MASS_MATRIX
        @ numerical_modes
    )

    numerical_modal_stiffness = (
        numerical_modes.T
        @ STIFFNESS_MATRIX
        @ numerical_modes
    )

    spectrum_relative_error = relative_error(
        ANALYTIC_EIGENVALUES,
        numerical_eigenvalues,
    )

    rigid_eigenvalue_absolute = abs(
        float(numerical_eigenvalues_raw[0])
    )

    flexible_frequency_errors = np.abs(
        numerical_frequencies_hz[1:]
        - LITERATURE_FREQUENCIES_HZ[1:]
    ) / LITERATURE_FREQUENCIES_HZ[1:]

    maximum_literature_frequency_error = float(
        np.max(flexible_frequency_errors)
    )

    mass_orthogonality_error = float(
        np.max(
            np.abs(
                numerical_modal_mass - np.eye(3)
            )
        )
    )

    modal_stiffness_off_diagonal = (
        max_off_diagonal_absolute(
            numerical_modal_stiffness
        )
    )

    modal_stiffness_relative = (
        modal_stiffness_off_diagonal
        / max(
            float(
                np.max(
                    np.abs(
                        np.diag(numerical_modal_stiffness)
                    )
                )
            ),
            1.0,
        )
    )

    numerical_residuals = []
    for mode_index in range(3):
        numerical_residuals.append(
            generalized_eigenpair_residual(
                STIFFNESS_MATRIX,
                MASS_MATRIX,
                numerical_eigenvalues[mode_index],
                numerical_modes[:, mode_index],
            )
        )

    mac_matrix = np.zeros((3, 3), dtype=float)
    for target_index in range(3):
        for numerical_index in range(3):
            mac_matrix[target_index, numerical_index] = (
                mass_weighted_mac(
                    target_modes_normalized[:, target_index],
                    numerical_modes[:, numerical_index],
                    MASS_MATRIX,
                )
            )

    diagonal_mac = np.diag(mac_matrix)
    minimum_diagonal_mac = float(np.min(diagonal_mac))

    off_diagonal_mac_matrix = (
        mac_matrix - np.diag(np.diag(mac_matrix))
    )
    maximum_off_diagonal_mac = float(
        np.max(np.abs(off_diagonal_mac_matrix))
    )

    banner("NUMERICAL GENERALIZED EIGENSOLUTION")
    print("Raw numerical generalized eigenvalues =")
    print(numerical_eigenvalues_raw)
    print("Sanitized generalized eigenvalues =")
    print(numerical_eigenvalues)
    print("Natural frequencies, Hz =")
    print(numerical_frequencies_hz)
    print("Mass-normalized numerical modes =")
    print(numerical_modes)
    print("Numerical Phi^T M Phi =")
    print(numerical_modal_mass)
    print("Numerical Phi^T K Phi =")
    print(numerical_modal_stiffness)
    print("Target-to-numerical mass-weighted MAC =")
    print(mac_matrix)
    print("Numerical eigenpair residuals =")
    print(numerical_residuals)

    add_gate(
        gates,
        "Exactly one structural rigid-body mode",
        (
            rigid_eigenvalue_absolute
            <= TOL["rigid_eigenvalue_absolute"]
            and np.count_nonzero(
                np.abs(numerical_eigenvalues)
                <= TOL["rigid_eigenvalue_absolute"]
            ) == 1
        ),
        {
            "raw_rigid_eigenvalue": float(
                numerical_eigenvalues_raw[0]
            ),
            "zero_mode_count": int(
                np.count_nonzero(
                    np.abs(numerical_eigenvalues)
                    <= TOL["rigid_eigenvalue_absolute"]
                )
            ),
        },
        "one and only one generalized structural eigenvalue is zero",
    )

    add_gate(
        gates,
        "Analytical-numerical generalized spectrum",
        spectrum_relative_error
        <= TOL["analytic_spectrum_relative"],
        spectrum_relative_error,
        (
            "relative eigenvalue-vector error <= "
            f"{TOL['analytic_spectrum_relative']:.3e}"
        ),
    )

    add_gate(
        gates,
        "Literature flexible frequencies",
        maximum_literature_frequency_error
        <= FINAL_LITERATURE_RELATIVE_ERROR,
        {
            "computed_hz": numerical_frequencies_hz[1:].tolist(),
            "literature_hz": LITERATURE_FREQUENCIES_HZ[1:].tolist(),
            "individual_relative_errors": (
                flexible_frequency_errors.tolist()
            ),
            "maximum_relative_error": (
                maximum_literature_frequency_error
            ),
        },
        (
            "each flexible frequency relative error <= "
            f"{FINAL_LITERATURE_RELATIVE_ERROR:.3f}"
        ),
    )

    add_gate(
        gates,
        "Numerical eigenpair residuals",
        max(numerical_residuals)
        <= TOL["raw_mode_residual_relative"],
        numerical_residuals,
        (
            "maximum normalized residual <= "
            f"{TOL['raw_mode_residual_relative']:.3e}"
        ),
    )

    add_gate(
        gates,
        "Numerical modal mass orthonormality",
        mass_orthogonality_error
        <= TOL["mass_orthogonality_absolute"],
        mass_orthogonality_error,
        (
            "max|Phi^T M Phi-I| <= "
            f"{TOL['mass_orthogonality_absolute']:.3e}"
        ),
    )

    add_gate(
        gates,
        "Numerical modal stiffness diagonalization",
        modal_stiffness_relative
        <= TOL["modal_stiffness_relative"],
        modal_stiffness_relative,
        (
            "relative maximum off-diagonal term <= "
            f"{TOL['modal_stiffness_relative']:.3e}"
        ),
    )

    add_gate(
        gates,
        "Paper-to-numerical mode-shape MAC",
        (
            minimum_diagonal_mac
            >= TOL["mac_diagonal_minimum"]
            and maximum_off_diagonal_mac
            <= TOL["mac_off_diagonal_maximum"]
        ),
        {
            "diagonal": diagonal_mac.tolist(),
            "minimum_diagonal": minimum_diagonal_mac,
            "maximum_off_diagonal": maximum_off_diagonal_mac,
        },
        (
            "paired MAC >= "
            f"{TOL['mac_diagonal_minimum']:.12f} and "
            "cross-mode MAC <= "
            f"{TOL['mac_off_diagonal_maximum']:.3e}"
        ),
    )

    # -------------------------------------------------------------------------
    # 5. Flexible damping and free rigid mode
    # -------------------------------------------------------------------------

    omega_raw = np.sqrt(
        np.maximum(numerical_eigenvalues, 0.0)
    )

    raw_damping_ratios = np.array(
        [
            0.0,
            FLEXIBLE_DAMPING_RATIO,
            FLEXIBLE_DAMPING_RATIO,
        ],
        dtype=float,
    )

    modal_damping_coefficients = (
        2.0 * raw_damping_ratios * omega_raw
    )

    modal_damping_matrix = np.diag(
        modal_damping_coefficients
    )

    # Convert the independently specified modal damping to a physical
    # coordinate damping matrix. For mass-normalized Phi:
    #
    #     C_physical = M Phi C_modal Phi^T M
    #
    # This gives Phi^T C_physical Phi = C_modal.
    physical_damping_matrix = (
        MASS_MATRIX
        @ numerical_modes
        @ modal_damping_matrix
        @ numerical_modes.T
        @ MASS_MATRIX
    )

    reconstructed_modal_damping = (
        numerical_modes.T
        @ physical_damping_matrix
        @ numerical_modes
    )

    damping_reconstruction_error = relative_error(
        modal_damping_matrix,
        reconstructed_modal_damping,
    )

    zero3 = np.zeros((3, 3), dtype=float)
    identity3 = np.eye(3, dtype=float)

    unstabilized_state_matrix = np.block(
        [
            [zero3, identity3],
            [
                -np.diag(omega_raw**2),
                -modal_damping_matrix,
            ],
        ]
    )

    unstabilized_state_eigenvalues = eigvals(
        unstabilized_state_matrix
    )

    unstabilized_zero_state_count = int(
        np.count_nonzero(
            np.abs(unstabilized_state_eigenvalues)
            <= TOL[
                "unstabilized_zero_eigenvalue_absolute"
            ]
        )
    )

    banner("UNSTABILIZED MODAL DYNAMICS")
    print("Raw angular frequencies, rad/s =")
    print(omega_raw)
    print("Raw modal damping ratios =")
    print(raw_damping_ratios)
    print("Modal damping coefficients 2*zeta*omega =")
    print(modal_damping_coefficients)
    print("Physical damping matrix =")
    print(physical_damping_matrix)
    print("Unstabilized state eigenvalues =")
    print(unstabilized_state_eigenvalues)

    add_gate(
        gates,
        "Modal damping reconstruction",
        damping_reconstruction_error
        <= TOL["modal_damping_relative"],
        damping_reconstruction_error,
        (
            "relative damping reconstruction error <= "
            f"{TOL['modal_damping_relative']:.3e}"
        ),
    )

    add_gate(
        gates,
        "Free rigid-body state pair",
        unstabilized_zero_state_count == 2,
        {
            "zero_state_eigenvalue_count": (
                unstabilized_zero_state_count
            ),
            "state_eigenvalues": [
                {
                    "real": float(value.real),
                    "imag": float(value.imag),
                }
                for value in unstabilized_state_eigenvalues
            ],
        },
        (
            "a second-order free rigid coordinate gives exactly "
            "two zero state eigenvalues"
        ),
    )

    # -------------------------------------------------------------------------
    # 6. Simulated ACS rigid-mode stabilization
    # -------------------------------------------------------------------------

    stabilized_omega = np.array(
        [
            2.0 * math.pi * ACS_FREQUENCY_HZ,
            omega_raw[1],
            omega_raw[2],
        ],
        dtype=float,
    )

    stabilized_damping_ratios = np.array(
        [
            ACS_DAMPING_RATIO,
            FLEXIBLE_DAMPING_RATIO,
            FLEXIBLE_DAMPING_RATIO,
        ],
        dtype=float,
    )

    stabilized_modal_damping = np.diag(
        2.0
        * stabilized_damping_ratios
        * stabilized_omega
    )

    stabilized_state_matrix = np.block(
        [
            [zero3, identity3],
            [
                -np.diag(stabilized_omega**2),
                -stabilized_modal_damping,
            ],
        ]
    )

    stabilized_state_eigenvalues = eigvals(
        stabilized_state_matrix
    )

    maximum_stabilized_real_part = float(
        np.max(np.real(stabilized_state_eigenvalues))
    )

    stabilized_condition_number = float(
        np.linalg.cond(stabilized_state_matrix)
    )

    condition_literature_error = scalar_relative_error(
        LITERATURE_STABILIZED_CONDITION_NUMBER,
        stabilized_condition_number,
    )

    banner("SIMULATED ACS STABILIZATION")
    print("Stabilized modal angular frequencies, rad/s =")
    print(stabilized_omega)
    print("Stabilized modal damping ratios =")
    print(stabilized_damping_ratios)
    print("Stabilized state eigenvalues =")
    print(stabilized_state_eigenvalues)
    print(
        "cond(A_stabilized) = "
        f"{stabilized_condition_number:.12e}"
    )
    print(
        "Literature condition number = "
        f"{LITERATURE_STABILIZED_CONDITION_NUMBER:.12e}"
    )
    print(
        "Condition-number relative error = "
        f"{condition_literature_error:.12e}"
    )

    add_gate(
        gates,
        "ACS-stabilized state asymptotic stability",
        maximum_stabilized_real_part
        < TOL["stabilized_real_part_upper_bound"],
        maximum_stabilized_real_part,
        (
            "max real(eig(A_stabilized)) < "
            f"{TOL['stabilized_real_part_upper_bound']:.3e}"
        ),
    )

    add_gate(
        gates,
        "Literature stabilized condition number",
        condition_literature_error
        <= FINAL_LITERATURE_RELATIVE_ERROR,
        {
            "computed": stabilized_condition_number,
            "literature": (
                LITERATURE_STABILIZED_CONDITION_NUMBER
            ),
            "relative_error": condition_literature_error,
        },
        (
            "relative error <= "
            f"{FINAL_LITERATURE_RELATIVE_ERROR:.3f}"
        ),
    )

    # -------------------------------------------------------------------------
    # 7. Octave cross-validation
    # -------------------------------------------------------------------------

    write_octave_script()

    banner("GNU OCTAVE CROSS-VALIDATION")
    print(f"Generated: {OCTAVE_SCRIPT.relative_to(ROOT)}")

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
        timeout=120,
        check=False,
    )

    print("--- Octave stdout ---")
    print(octave_process.stdout.rstrip())
    print("--- Octave stderr ---")
    print(octave_process.stderr.rstrip())

    octave_completed = (
        octave_process.returncode == 0
        and "OCTAVE_STAGE2B_COMPLETED"
        in octave_process.stdout
    )

    add_gate(
        gates,
        "Octave execution",
        octave_completed,
        {
            "returncode": int(octave_process.returncode),
            "completion_marker": (
                "OCTAVE_STAGE2B_COMPLETED"
                in octave_process.stdout
            ),
        },
        "return code 0 and completion marker present",
    )

    octave_metrics: dict[str, Any] = {}

    if octave_completed:
        octave_eigenvalues = load_csv_vector(
            GENERATED_DIR / "octave_eigenvalues.csv"
        )

        octave_omega_raw = load_csv_vector(
            GENERATED_DIR / "octave_omega_raw.csv"
        )

        octave_frequencies_hz = load_csv_vector(
            GENERATED_DIR / "octave_frequency_hz.csv"
        )

        octave_modes = np.loadtxt(
            GENERATED_DIR / "octave_modes.csv",
            delimiter=",",
        )

        octave_target_modal_mass = np.loadtxt(
            GENERATED_DIR
            / "octave_target_modal_mass.csv",
            delimiter=",",
        )

        octave_numeric_modal_mass = np.loadtxt(
            GENERATED_DIR
            / "octave_numeric_modal_mass.csv",
            delimiter=",",
        )

        octave_numeric_modal_stiffness = np.loadtxt(
            GENERATED_DIR
            / "octave_numeric_modal_stiffness.csv",
            delimiter=",",
        )

        octave_condition = float(
            load_csv_vector(
                GENERATED_DIR
                / "octave_condition_stabilized.csv"
            )[0]
        )

        octave_state_real = load_csv_vector(
            GENERATED_DIR
            / "octave_state_eigenvalues_real.csv"
        )

        octave_state_imag = load_csv_vector(
            GENERATED_DIR
            / "octave_state_eigenvalues_imag.csv"
        )

        octave_spectrum_error = relative_error(
            numerical_eigenvalues,
            octave_eigenvalues,
        )

        octave_frequency_error = relative_error(
            numerical_frequencies_hz,
            octave_frequencies_hz,
        )

        python_octave_mac = np.zeros((3, 3), dtype=float)
        for python_index in range(3):
            for octave_index in range(3):
                python_octave_mac[
                    python_index,
                    octave_index,
                ] = mass_weighted_mac(
                    numerical_modes[:, python_index],
                    octave_modes[:, octave_index],
                    MASS_MATRIX,
                )

        python_octave_mac_diagonal = np.diag(
            python_octave_mac
        )

        minimum_python_octave_mac = float(
            np.min(python_octave_mac_diagonal)
        )

        octave_condition_error = scalar_relative_error(
            stabilized_condition_number,
            octave_condition,
        )

        print("Octave generalized eigenvalues =")
        print(octave_eigenvalues)
        print("Octave frequencies, Hz =")
        print(octave_frequencies_hz)
        print("Python-Octave spectrum relative error =")
        print(octave_spectrum_error)
        print("Python-Octave frequency relative error =")
        print(octave_frequency_error)
        print("Python-Octave mass-weighted MAC =")
        print(python_octave_mac)
        print("Octave target raw modal mass matrix =")
        print(octave_target_modal_mass)
        print("Octave numerical modal mass matrix =")
        print(octave_numeric_modal_mass)
        print("Octave numerical modal stiffness matrix =")
        print(octave_numeric_modal_stiffness)
        print("Octave stabilized condition number =")
        print(octave_condition)
        print("Python-Octave condition relative error =")
        print(octave_condition_error)

        add_gate(
            gates,
            "Python-Octave generalized spectrum",
            octave_spectrum_error
            <= TOL["octave_spectrum_relative"],
            octave_spectrum_error,
            (
                "relative spectrum error <= "
                f"{TOL['octave_spectrum_relative']:.3e}"
            ),
        )

        add_gate(
            gates,
            "Python-Octave natural frequencies",
            octave_frequency_error
            <= TOL["octave_frequency_relative"],
            octave_frequency_error,
            (
                "relative frequency-vector error <= "
                f"{TOL['octave_frequency_relative']:.3e}"
            ),
        )

        add_gate(
            gates,
            "Python-Octave mode-shape MAC",
            minimum_python_octave_mac
            >= TOL["octave_mode_mac_minimum"],
            python_octave_mac_diagonal.tolist(),
            (
                "minimum paired MAC >= "
                f"{TOL['octave_mode_mac_minimum']:.12f}"
            ),
        )

        add_gate(
            gates,
            "Python-Octave stabilized condition number",
            octave_condition_error
            <= TOL["octave_condition_relative"],
            octave_condition_error,
            (
                "relative condition-number error <= "
                f"{TOL['octave_condition_relative']:.3e}"
            ),
        )

        octave_metrics = {
            "eigenvalues": octave_eigenvalues.tolist(),
            "omega_raw_rad_s": octave_omega_raw.tolist(),
            "frequencies_hz": octave_frequencies_hz.tolist(),
            "modes": octave_modes.tolist(),
            "target_raw_modal_mass": (
                octave_target_modal_mass.tolist()
            ),
            "numeric_modal_mass": (
                octave_numeric_modal_mass.tolist()
            ),
            "numeric_modal_stiffness": (
                octave_numeric_modal_stiffness.tolist()
            ),
            "python_octave_spectrum_relative_error": (
                octave_spectrum_error
            ),
            "python_octave_frequency_relative_error": (
                octave_frequency_error
            ),
            "python_octave_mac": (
                python_octave_mac.tolist()
            ),
            "condition_number": octave_condition,
            "python_octave_condition_relative_error": (
                octave_condition_error
            ),
            "state_eigenvalues": [
                {
                    "real": float(real_part),
                    "imag": float(imag_part),
                }
                for real_part, imag_part in zip(
                    octave_state_real,
                    octave_state_imag,
                )
            ],
        }

    # -------------------------------------------------------------------------
    # 8. Final gate decision and report
    # -------------------------------------------------------------------------

    passed_gate_count = sum(
        1 for gate in gates if gate["passed"]
    )

    failed_gates = [
        gate["name"]
        for gate in gates
        if not gate["passed"]
    ]

    all_gates_passed = len(failed_gates) == 0

    paper_parameter_gate = (
        "PASS_FOR_STRUCTURAL_MODEL"
        if all_gates_passed
        else "FAIL_FOR_STRUCTURAL_MODEL"
    )

    metrics.update(
        {
            "status": (
                "PASS_PAPER_VALIDATED"
                if all_gates_passed
                else "FAIL"
            ),
            "paper_parameter_gate": (
                paper_parameter_gate
            ),
            "next_authorized_stage": (
                "STAGE3_3DOF_INTEGRATED_LOOP"
                if all_gates_passed
                else "NONE"
            ),
            "parameters": {
                "base_mass_kg": M_BASE_KG,
                "middle_mass_factor": (
                    MIDDLE_MASS_FACTOR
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
            },
            "literature_targets": {
                "frequencies_hz": (
                    LITERATURE_FREQUENCIES_HZ.tolist()
                ),
                "modal_masses_kg": (
                    LITERATURE_MODAL_MASSES_KG.tolist()
                ),
                "stabilized_condition_number": (
                    LITERATURE_STABILIZED_CONDITION_NUMBER
                ),
            },
            "mass_matrix": MASS_MATRIX.tolist(),
            "stiffness_matrix": (
                STIFFNESS_MATRIX.tolist()
            ),
            "raw_mode_matrix": (
                RAW_MODE_MATRIX.tolist()
            ),
            "raw_modal_mass_matrix": (
                raw_modal_mass_matrix.tolist()
            ),
            "raw_modal_masses_kg": (
                raw_modal_masses.tolist()
            ),
            "target_mass_normalized_modes": (
                target_modes_normalized.tolist()
            ),
            "analytic_eigenvalues": (
                ANALYTIC_EIGENVALUES.tolist()
            ),
            "analytic_frequencies_hz": (
                ANALYTIC_FREQUENCIES_HZ.tolist()
            ),
            "numeric_eigenvalues_raw": (
                numerical_eigenvalues_raw.tolist()
            ),
            "numeric_eigenvalues": (
                numerical_eigenvalues.tolist()
            ),
            "numeric_frequencies_hz": (
                numerical_frequencies_hz.tolist()
            ),
            "numeric_mass_normalized_modes": (
                numerical_modes.tolist()
            ),
            "numeric_modal_mass": (
                numerical_modal_mass.tolist()
            ),
            "numeric_modal_stiffness": (
                numerical_modal_stiffness.tolist()
            ),
            "paper_numeric_mac": (
                mac_matrix.tolist()
            ),
            "flexible_frequency_relative_errors": (
                flexible_frequency_errors.tolist()
            ),
            "physical_damping_matrix": (
                physical_damping_matrix.tolist()
            ),
            "modal_damping_matrix": (
                modal_damping_matrix.tolist()
            ),
            "unstabilized_state_eigenvalues": [
                {
                    "real": float(value.real),
                    "imag": float(value.imag),
                }
                for value in unstabilized_state_eigenvalues
            ],
            "stabilized_state_matrix": (
                stabilized_state_matrix.tolist()
            ),
            "stabilized_state_eigenvalues": [
                {
                    "real": float(value.real),
                    "imag": float(value.imag),
                }
                for value in stabilized_state_eigenvalues
            ],
            "stabilized_condition_number": (
                stabilized_condition_number
            ),
            "condition_number_literature_relative_error": (
                condition_literature_error
            ),
            "octave": octave_metrics,
            "gates": gates,
            "passed_gate_count": passed_gate_count,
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

    banner("STAGE 2B GATE SUMMARY")

    for gate in gates:
        status = "PASS" if gate["passed"] else "FAIL"
        print(f"{status:4s}  {gate['name']}")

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
        f"{FINAL_LITERATURE_RELATIVE_ERROR:.6f}"
    )

    if all_gates_passed:
        print("STAGE2_RESULT: PASS_PAPER_VALIDATED")
        print(
            "PAPER_PARAMETER_GATE: "
            "PASS_FOR_STRUCTURAL_MODEL"
        )
        print(
            "NEXT_AUTHORIZED_STAGE: "
            "STAGE3_3DOF_INTEGRATED_LOOP"
        )
        return 0

    print("FAILED_GATES: " + ", ".join(failed_gates))
    print("STAGE2_RESULT: FAIL")
    print(
        "PAPER_PARAMETER_GATE: "
        "FAIL_FOR_STRUCTURAL_MODEL"
    )
    print("NEXT_AUTHORIZED_STAGE: NONE")
    return 1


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
            "stage": "2B",
            "status": "ERROR",
            "paper_parameter_gate": (
                "FAIL_FOR_STRUCTURAL_MODEL"
            ),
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
        print("STAGE2_RESULT: ERROR")
        print(
            "PAPER_PARAMETER_GATE: "
            "FAIL_FOR_STRUCTURAL_MODEL"
        )
        print("NEXT_AUTHORIZED_STAGE: NONE")
        raise
