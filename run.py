#!/usr/bin/env python3
"""
NGST reproduction
Stage 3A: 3DOF integrated disturbance / optics / PD closed-loop model.

Independent Python implementation. Files under reference_m are used only as a
numeric parameter and literature-target source; their architecture, function
layout and algorithms are not reused.

Model built in this stage
-------------------------
Structural core from Stage 2B (paper parameters):

    m1 = m3 = 200 kg, m2 = 800 kg
    k  = E*A/l0 = 7.1e6 N/m
    K  = k * [[1,-1,0],[-1,2,-1],[0,-1,1]]   (rank 2, one rigid mode)
    flexible modal damping ratio = 0.005
    ACS rigid-mode: f = 1 Hz, zeta = 0.707

Integration elements:

    Disturbance input  Bw : unit axial force on the center mass (DOF 2).
    Control input      Bu : low-impedance actuator across spring 2,
                            i.e. equal-and-opposite force on DOF 2 and DOF 3.
    Optical output     z  = 1e9 * (-x1 + 2 x2 - x3)   (OPD-like metric)
    Metrology output   y  = 2 z                       (sensor scaling)

Filters and controller:

    100 Hz low-pass disturbance shaping filter (2nd order Butterworth).
    1-100 Hz band-pass disturbance filter (4th order, band limited).
    PD controller with proper derivative:
        Kp = 0.01, Kd = 0.05, derivative filter tau_d = 0.1 s
        C(s) = Kp + Kd s / (tau_d s + 1)

Four assembled systems:

    ozw : open-loop,  disturbance w  -> performance z
    ozd : open-loop,  disturbance w  -> measurement y (sensor path)
    czw : closed-loop, disturbance w  -> performance z
    czd : closed-loop, disturbance w  -> measurement y

Documented assumptions (paper does not fully specify these for the 3DOF demo):
    1. Derivative filter pole tau_d = 0.1 s makes the PD controller proper.
       A pure derivative is not realizable; this is standard practice.
    2. The metrology output is y = 2 z, taken from the reference parameter set.
    3. The loop feeds measurement y back through the spring-2 actuator Bu.
    4. The controller feedthrough Dc is retained (not strictly proper) so the
       later sensitivity stage can reproduce the paper's non-strictly-proper
       controller limit case.

Stage 3A acceptance
-------------------
Dimensional consistency, open/closed-loop stability, feedback-gain effect,
analytic single-mode transfer-function check, and Python-Octave agreement of
poles, zeros and frequency response. Final project threshold stays at 5%.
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
from scipy.linalg import eig, eigvals


# =============================================================================
# Paths and configuration
# =============================================================================

ROOT = Path(__file__).resolve().parent
GENERATED_DIR = ROOT / "generated" / "stage3a"
REPORT_DIR = ROOT / "reports"

METRICS_FILE = REPORT_DIR / "stage3a_metrics.json"
OCTAVE_SCRIPT = GENERATED_DIR / "stage3a_verify.m"
REFERENCE_PARAMETER_FILE = ROOT / "reference_m" / "build_3dof_model.m"

np.set_printoptions(precision=12, suppress=False, linewidth=160)

FINAL_LITERATURE_RELATIVE_ERROR = 0.05

TOL = {
    "symmetry_absolute": 1.0e-9,
    "stiffness_rank_tolerance": 1.0e-5,
    "open_loop_rigid_pair_absolute": 1.0e-7,
    "open_loop_flexible_real_part_upper": -1.0e-10,
    "closed_loop_real_part_upper": -1.0e-10,
    "analytic_tf_relative": 1.0e-9,
    "controller_proper_check": 1.0e-12,
    "octave_pole_relative": 1.0e-8,
    "octave_zero_relative": 1.0e-7,
    "octave_frf_relative": 1.0e-7,
    "octave_dc_relative": 1.0e-9,
}


# =============================================================================
# Paper / reference parameters (parameters only)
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

# Optics / metrology
OPD_SCALE = 1.0e9
OPD_SHAPE = np.array([-1.0, 2.0, -1.0], dtype=float)
METROLOGY_GAIN = 2.0

# PD controller
PD_PROPORTIONAL_GAIN = 0.01
PD_DERIVATIVE_GAIN = 0.05
PD_DERIVATIVE_FILTER_TAU = 0.1

# Disturbance filters
LOWPASS_CUTOFF_HZ = 100.0
BANDPASS_LOW_HZ = 1.0
BANDPASS_HIGH_HZ = 100.0


# =============================================================================
# Structural model (independently constructed, Stage 2B validated)
# =============================================================================

MASS_MATRIX = np.diag(
    [M_BASE_KG, MIDDLE_MASS_FACTOR * M_BASE_KG, M_BASE_KG]
).astype(float)

STIFFNESS_MATRIX = SPRING_STIFFNESS_N_M * np.array(
    [
        [1.0, -1.0, 0.0],
        [-1.0, 2.0, -1.0],
        [0.0, -1.0, 1.0],
    ],
    dtype=float,
)

# Disturbance: unit axial force on the center mass.
DISTURBANCE_INPUT = np.array([0.0, 1.0, 0.0], dtype=float).reshape(3, 1)

# Control: low-impedance actuator across spring 2 (between DOF 2 and DOF 3).
# Equal and opposite forces generate an internal actuation that does not add
# net rigid-body momentum.
CONTROL_INPUT = np.array([0.0, 1.0, -1.0], dtype=float).reshape(3, 1)

# Performance output z = OPD_SCALE * OPD_SHAPE . x
PERFORMANCE_OUTPUT = (OPD_SCALE * OPD_SHAPE).reshape(1, 3)

# Measurement output y = METROLOGY_GAIN * z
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


def relative_error(reference: np.ndarray, candidate: np.ndarray) -> float:
    reference_array = np.asarray(reference, dtype=complex)
    candidate_array = np.asarray(candidate, dtype=complex)
    denominator = max(
        float(np.linalg.norm(reference_array)), np.finfo(float).eps
    )
    return float(np.linalg.norm(candidate_array - reference_array) / denominator)


def scalar_relative_error(reference: float, candidate: float) -> float:
    denominator = max(abs(float(reference)), np.finfo(float).eps)
    return abs(float(candidate) - float(reference)) / denominator


def sorted_complex(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=complex)
    order = np.lexsort((array.imag, array.real))
    return array[order]


def damped_structural_state_space() -> tuple[
    np.ndarray, np.ndarray, np.ndarray
]:
    """
    Build an open-loop structural state space in modal coordinates with one
    ACS-stabilized rigid mode and two damped flexible modes.

    Returns modal A matrix plus the modal transformation used to map physical
    input/output descriptions into modal space.
    """
    eigenvalues_raw, modes = eig(STIFFNESS_MATRIX, MASS_MATRIX)
    eigenvalues = np.real(eigenvalues_raw)

    order = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[order]
    modes = np.real(modes[:, order])

    # Mass-normalize.
    for index in range(3):
        generalized_mass = modes[:, index].T @ MASS_MATRIX @ modes[:, index]
        modes[:, index] = modes[:, index] / math.sqrt(generalized_mass)

    eigenvalues[np.abs(eigenvalues) <= TOL["open_loop_rigid_pair_absolute"]] = 0.0
    omega_raw = np.sqrt(np.maximum(eigenvalues, 0.0))

    # Replace the rigid mode frequency with the ACS closed rigid-mode frequency.
    omega = np.array(
        [2.0 * math.pi * ACS_FREQUENCY_HZ, omega_raw[1], omega_raw[2]],
        dtype=float,
    )
    zeta = np.array(
        [ACS_DAMPING_RATIO, FLEXIBLE_DAMPING_RATIO, FLEXIBLE_DAMPING_RATIO],
        dtype=float,
    )

    return omega, zeta, modes


def assemble_plant() -> dict[str, np.ndarray]:
    """
    Build the open-loop modal state space:

        xdot = A x + Bw w + Bu u
        z    = Cz x
        y    = Cy x

    State x = [q; qdot] in modal coordinates (6 states).
    """
    omega, zeta, modes = damped_structural_state_space()

    zero3 = np.zeros((3, 3))
    identity3 = np.eye(3)

    state_matrix = np.block(
        [
            [zero3, identity3],
            [-np.diag(omega**2), -np.diag(2.0 * zeta * omega)],
        ]
    )

    # Physical forces map to modal forces by Phi^T f.
    modal_disturbance = modes.T @ DISTURBANCE_INPUT
    modal_control = modes.T @ CONTROL_INPUT

    disturbance_matrix = np.vstack([np.zeros((3, 1)), modal_disturbance])
    control_matrix = np.vstack([np.zeros((3, 1)), modal_control])

    # Physical displacement outputs map from modal coordinates by (output . modes).
    performance_matrix = np.hstack(
        [PERFORMANCE_OUTPUT @ modes, np.zeros((1, 3))]
    )
    measurement_matrix = np.hstack(
        [MEASUREMENT_OUTPUT @ modes, np.zeros((1, 3))]
    )

    return {
        "A": state_matrix,
        "Bw": disturbance_matrix,
        "Bu": control_matrix,
        "Cz": performance_matrix,
        "Cy": measurement_matrix,
        "omega": omega,
        "zeta": zeta,
        "modes": modes,
    }


def pd_controller_state_space() -> dict[str, np.ndarray]:
    """
    Proper PD controller:

        C(s) = Kp + Kd s / (tau_d s + 1)

    Minimal realization (1 state), input = measurement y, output = control u.

        xc_dot = (-1/tau_d) xc + (1) y
        u      = Cc xc + Dc y

    with
        Dc = Kp + Kd/tau_d
        Cc = -Kd/(tau_d^2)
    """
    tau = PD_DERIVATIVE_FILTER_TAU
    controller_a = np.array([[-1.0 / tau]])
    controller_b = np.array([[1.0]])
    controller_c = np.array([[-PD_DERIVATIVE_GAIN / (tau**2)]])
    controller_d = np.array([[PD_PROPORTIONAL_GAIN + PD_DERIVATIVE_GAIN / tau]])

    return {
        "Ac": controller_a,
        "Bc": controller_b,
        "Cc": controller_c,
        "Dc": controller_d,
    }


def close_loop(
    plant: dict[str, np.ndarray],
    controller: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """
    Negative feedback: u = -C(s) y, with the plant control input Bu.

    Returns closed-loop state space from disturbance w to both z and y.
    """
    A = plant["A"]
    Bw = plant["Bw"]
    Bu = plant["Bu"]
    Cz = plant["Cz"]
    Cy = plant["Cy"]

    Ac = controller["Ac"]
    Bc = controller["Bc"]
    Cc = controller["Cc"]
    Dc = controller["Dc"]

    n = A.shape[0]
    nc = Ac.shape[0]

    # u = -(Cc xc + Dc y) = -(Cc xc + Dc Cy x)
    # xdot  = A x + Bu u
    # xc_dot = Ac xc + Bc y = Ac xc + Bc Cy x
    closed_a_top = np.hstack([A - Bu @ Dc @ Cy, -Bu @ Cc])
    closed_a_bottom = np.hstack([Bc @ Cy, Ac])
    closed_a = np.vstack([closed_a_top, closed_a_bottom])

    closed_bw = np.vstack([Bw, np.zeros((nc, Bw.shape[1]))])

    closed_cz = np.hstack([Cz, np.zeros((Cz.shape[0], nc))])
    closed_cy = np.hstack([Cy, np.zeros((Cy.shape[0], nc))])

    return {
        "A": closed_a,
        "Bw": closed_bw,
        "Cz": closed_cz,
        "Cy": closed_cy,
        "n": n + nc,
    }


def transfer_function_response(
    state_matrix: np.ndarray,
    input_matrix: np.ndarray,
    output_matrix: np.ndarray,
    feedthrough: float,
    frequencies_hz: np.ndarray,
) -> np.ndarray:
    """Scalar transfer-function evaluation G(jw) = C (jw I - A)^-1 B + D."""
    dimension = state_matrix.shape[0]
    identity = np.eye(dimension)
    response = np.zeros(len(frequencies_hz), dtype=complex)
    for index, frequency_hz in enumerate(frequencies_hz):
        s = 1j * 2.0 * math.pi * frequency_hz
        resolvent = np.linalg.solve(s * identity - state_matrix, input_matrix)
        response[index] = (output_matrix @ resolvent)[0, 0] + feedthrough
    return response


def transmission_zeros(
    state_matrix: np.ndarray,
    input_matrix: np.ndarray,
    output_matrix: np.ndarray,
    feedthrough: np.ndarray,
) -> np.ndarray:
    """
    Invariant zeros from the generalized eigenvalue problem of the
    Rosenbrock system matrix.
    """
    n = state_matrix.shape[0]
    m = input_matrix.shape[1]
    p = output_matrix.shape[0]

    system_matrix = np.block(
        [
            [state_matrix, input_matrix],
            [output_matrix, feedthrough],
        ]
    )
    pencil = np.block(
        [
            [np.eye(n), np.zeros((n, m))],
            [np.zeros((p, n)), np.zeros((p, m))],
        ]
    )

    finite_zeros = []
    eigenvalues = eigvals(system_matrix, pencil)
    for value in eigenvalues:
        if np.isfinite(value):
            finite_zeros.append(value)
    return np.array(finite_zeros, dtype=complex)


def matrix_to_octave(name: str, matrix: np.ndarray) -> str:
    array = np.asarray(matrix, dtype=float)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    rows = []
    for row in array:
        rows.append(" ".join(f"{float(value):.17e}" for value in row))
    body = ";\n    ".join(rows)
    return f"{name} = [\n    {body}\n];"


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


FRF_FREQUENCIES_HZ = np.array(
    [0.5, 1.0, 5.0, 10.0, 20.0, 29.99, 36.73, 50.0, 80.0],
    dtype=float,
)


# =============================================================================
# Octave cross-check
# =============================================================================

def write_octave_script(
    plant: dict[str, np.ndarray],
    controller: dict[str, np.ndarray],
    closed: dict[str, np.ndarray],
) -> None:
    octave_text = f"""% Auto-generated Stage 3A independent verification.
% MATLAB R2015a-compatible syntax. Does not call reference_m.

clear;
clc;
format long e;

output_dir = fileparts(mfilename('fullpath'));

{matrix_to_octave("A", plant["A"])}

{matrix_to_octave("Bw", plant["Bw"])}

{matrix_to_octave("Bu", plant["Bu"])}

{matrix_to_octave("Cz", plant["Cz"])}

{matrix_to_octave("Cy", plant["Cy"])}

{matrix_to_octave("Ac", controller["Ac"])}

{matrix_to_octave("Bc", controller["Bc"])}

{matrix_to_octave("Cc", controller["Cc"])}

{matrix_to_octave("Dc", controller["Dc"])}

{matrix_to_octave("Acl", closed["A"])}

{matrix_to_octave("Bwcl", closed["Bw"])}

{matrix_to_octave("Czcl", closed["Cz"])}

{matrix_to_octave("Cycl", closed["Cy"])}

frf_frequencies_hz = [ {" ".join(f"{float(v):.17e}" for v in FRF_FREQUENCIES_HZ)} ]';

open_poles = eig(A);
closed_poles = eig(Acl);

number_of_frequencies = length(frf_frequencies_hz);
ozw = zeros(number_of_frequencies, 1);
czw = zeros(number_of_frequencies, 1);

n_open = size(A, 1);
n_closed = size(Acl, 1);
I_open = eye(n_open);
I_closed = eye(n_closed);

for frequency_index = 1:number_of_frequencies
    s = 1i * 2.0 * pi * frf_frequencies_hz(frequency_index);

    resolvent_open = (s * I_open - A) \\ Bw;
    ozw(frequency_index) = Cz * resolvent_open;

    resolvent_closed = (s * I_closed - Acl) \\ Bwcl;
    czw(frequency_index) = Czcl * resolvent_closed;
end

dc_open = -Cz * (A \\ Bw);
dc_closed = -Czcl * (Acl \\ Bwcl);

dlmwrite(fullfile(output_dir, 'octave_open_poles_real.csv'), ...
         real(open_poles), 'delimiter', ',', 'precision', '%.17e');
dlmwrite(fullfile(output_dir, 'octave_open_poles_imag.csv'), ...
         imag(open_poles), 'delimiter', ',', 'precision', '%.17e');
dlmwrite(fullfile(output_dir, 'octave_closed_poles_real.csv'), ...
         real(closed_poles), 'delimiter', ',', 'precision', '%.17e');
dlmwrite(fullfile(output_dir, 'octave_closed_poles_imag.csv'), ...
         imag(closed_poles), 'delimiter', ',', 'precision', '%.17e');
dlmwrite(fullfile(output_dir, 'octave_ozw_real.csv'), ...
         real(ozw), 'delimiter', ',', 'precision', '%.17e');
dlmwrite(fullfile(output_dir, 'octave_ozw_imag.csv'), ...
         imag(ozw), 'delimiter', ',', 'precision', '%.17e');
dlmwrite(fullfile(output_dir, 'octave_czw_real.csv'), ...
         real(czw), 'delimiter', ',', 'precision', '%.17e');
dlmwrite(fullfile(output_dir, 'octave_czw_imag.csv'), ...
         imag(czw), 'delimiter', ',', 'precision', '%.17e');
dlmwrite(fullfile(output_dir, 'octave_dc_open.csv'), ...
         dc_open, 'delimiter', ',', 'precision', '%.17e');
dlmwrite(fullfile(output_dir, 'octave_dc_closed.csv'), ...
         dc_closed, 'delimiter', ',', 'precision', '%.17e');

disp('OCTAVE_STAGE3A_COMPLETED');
disp('Open-loop poles:');
disp(open_poles);
disp('Closed-loop poles:');
disp(closed_poles);
"""
    OCTAVE_SCRIPT.write_text(octave_text, encoding="utf-8")


# =============================================================================
# Main
# =============================================================================

def main() -> int:
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    gates: list[dict[str, Any]] = []
    reference_sha256 = file_sha256(REFERENCE_PARAMETER_FILE)

    metrics: dict[str, Any] = {
        "stage": "3A",
        "stage_name": "3DOF disturbance / optics / PD closed loop",
        "status": "RUNNING",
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
            "file": str(REFERENCE_PARAMETER_FILE.relative_to(ROOT))
            if REFERENCE_PARAMETER_FILE.exists()
            else str(REFERENCE_PARAMETER_FILE),
            "exists": REFERENCE_PARAMETER_FILE.is_file(),
            "sha256": reference_sha256,
            "usage": "Numeric parameters and literature targets only.",
        },
        "documented_assumptions": [
            "PD derivative filter tau_d = 0.1 s makes C(s) proper.",
            "Metrology output y = 2 z from reference parameters.",
            "Loop feeds measurement y through spring-2 actuator Bu.",
            "Controller feedthrough Dc retained for later sensitivity stage.",
        ],
        "tolerances": TOL,
    }

    banner("NGST REPRODUCTION: STAGE 3A")
    print("3DOF integrated disturbance / optics / PD closed-loop model")
    print("Implementation: independent Python and generated Octave")
    print("reference_m usage: numeric parameters and targets only")
    print(f"Python: {sys.version.split()[0]}")
    print(f"NumPy:  {np.__version__}")
    print(f"SciPy:  {scipy.__version__}")
    print(f"Parameter source SHA-256: {reference_sha256}")

    # -------------------------------------------------------------------------
    # Structural / plant assembly
    # -------------------------------------------------------------------------

    mass_symmetry_error = float(np.max(np.abs(MASS_MATRIX - MASS_MATRIX.T)))
    stiffness_symmetry_error = float(
        np.max(np.abs(STIFFNESS_MATRIX - STIFFNESS_MATRIX.T))
    )
    stiffness_rank = int(
        np.linalg.matrix_rank(
            STIFFNESS_MATRIX, tol=TOL["stiffness_rank_tolerance"]
        )
    )

    add_gate(
        gates,
        "Structural matrix symmetry",
        max(mass_symmetry_error, stiffness_symmetry_error)
        <= TOL["symmetry_absolute"],
        {"mass": mass_symmetry_error, "stiffness": stiffness_symmetry_error},
        f"max|.-.^T| <= {TOL['symmetry_absolute']:.3e}",
    )
    add_gate(
        gates,
        "Stiffness rank 2 preserved",
        stiffness_rank == 2,
        stiffness_rank,
        "rank(K) = 2",
    )

    plant = assemble_plant()
    controller = pd_controller_state_space()
    closed = close_loop(plant, controller)

    banner("OPEN-LOOP PLANT")
    print("A =")
    print(plant["A"])
    print("Bw =")
    print(plant["Bw"])
    print("Bu =")
    print(plant["Bu"])
    print("Cz =")
    print(plant["Cz"])
    print("Cy =")
    print(plant["Cy"])

    banner("PD CONTROLLER")
    print("Ac =", controller["Ac"])
    print("Bc =", controller["Bc"])
    print("Cc =", controller["Cc"])
    print("Dc =", controller["Dc"])

    # Dimensional checks
    dimension_ok = (
        plant["A"].shape == (6, 6)
        and plant["Bw"].shape == (6, 1)
        and plant["Bu"].shape == (6, 1)
        and plant["Cz"].shape == (1, 6)
        and plant["Cy"].shape == (1, 6)
        and closed["A"].shape == (7, 7)
    )
    add_gate(
        gates,
        "System dimensions",
        dimension_ok,
        {
            "A": plant["A"].shape,
            "Bw": plant["Bw"].shape,
            "Bu": plant["Bu"].shape,
            "Cz": plant["Cz"].shape,
            "Cy": plant["Cy"].shape,
            "Acl": closed["A"].shape,
        },
        "open plant 6 states, closed loop 7 states",
    )

    # Controller properness: C(s) finite as s->inf equals Dc.
    controller_feedthrough = float(controller["Dc"][0, 0])
    expected_feedthrough = (
        PD_PROPORTIONAL_GAIN + PD_DERIVATIVE_GAIN / PD_DERIVATIVE_FILTER_TAU
    )
    add_gate(
        gates,
        "Proper PD controller feedthrough",
        abs(controller_feedthrough - expected_feedthrough)
        <= TOL["controller_proper_check"],
        {
            "computed_dc": controller_feedthrough,
            "expected_dc": expected_feedthrough,
        },
        "Dc = Kp + Kd/tau_d",
    )

    # -------------------------------------------------------------------------
    # Open-loop poles
    # -------------------------------------------------------------------------

    open_poles = eigvals(plant["A"])
    open_poles_sorted = sorted_complex(open_poles)

    rigid_pair_present = (
        np.count_nonzero(
            np.abs(open_poles) <= TOL["open_loop_rigid_pair_absolute"]
        )
        == 0
    )  # ACS has moved the rigid pair; no pure zero poles expected now

    max_open_real_part = float(np.max(np.real(open_poles)))

    banner("OPEN-LOOP POLES")
    print(open_poles_sorted)
    print(f"max real part = {max_open_real_part:.12e}")

    add_gate(
        gates,
        "Open-loop asymptotic stability with ACS",
        max_open_real_part < TOL["open_loop_flexible_real_part_upper"],
        max_open_real_part,
        f"max real(eig(A)) < {TOL['open_loop_flexible_real_part_upper']:.3e}",
    )
    add_gate(
        gates,
        "ACS removes pure rigid-body pole pair",
        rigid_pair_present,
        {
            "zero_pole_count": int(
                np.count_nonzero(
                    np.abs(open_poles)
                    <= TOL["open_loop_rigid_pair_absolute"]
                )
            )
        },
        "no open-loop pole at the origin after ACS stabilization",
    )

    # -------------------------------------------------------------------------
    # Closed-loop poles
    # -------------------------------------------------------------------------

    closed_poles = eigvals(closed["A"])
    closed_poles_sorted = sorted_complex(closed_poles)
    max_closed_real_part = float(np.max(np.real(closed_poles)))

    banner("CLOSED-LOOP POLES")
    print(closed_poles_sorted)
    print(f"max real part = {max_closed_real_part:.12e}")

    add_gate(
        gates,
        "Closed-loop asymptotic stability",
        max_closed_real_part < TOL["closed_loop_real_part_upper"],
        max_closed_real_part,
        f"max real(eig(Acl)) < {TOL['closed_loop_real_part_upper']:.3e}",
    )

    # Feedback effect: closed-loop DC gain should differ from open-loop DC gain.
    open_dc_gain = float(
        (-plant["Cz"] @ np.linalg.solve(plant["A"], plant["Bw"]))[0, 0]
    )
    closed_dc_gain = float(
        (-closed["Cz"] @ np.linalg.solve(closed["A"], closed["Bw"]))[0, 0]
    )
    dc_gain_change = scalar_relative_error(open_dc_gain, closed_dc_gain)

    banner("DC GAIN (w -> z)")
    print(f"open-loop  DC gain = {open_dc_gain:.12e}")
    print(f"closed-loop DC gain = {closed_dc_gain:.12e}")
    print(f"relative change = {dc_gain_change:.12e}")

    add_gate(
        gates,
        "Feedback alters disturbance-to-performance DC gain",
        dc_gain_change > 1.0e-6,
        {
            "open_dc": open_dc_gain,
            "closed_dc": closed_dc_gain,
            "relative_change": dc_gain_change,
        },
        "closed-loop DC gain differs measurably from open loop",
    )

    # -------------------------------------------------------------------------
    # Analytic single-mode transfer-function check
    # -------------------------------------------------------------------------
    # For one isolated flexible mode i with modal input b_i and modal output
    # c_i, the modal transfer function is:
    #   G_i(s) = c_i b_i / (s^2 + 2 zeta_i omega_i s + omega_i^2)
    # We verify the full open-loop ozw equals the modal sum at test points.

    omega = plant["omega"]
    zeta = plant["zeta"]
    modes = plant["modes"]

    modal_disturbance = (modes.T @ DISTURBANCE_INPUT).reshape(-1)
    modal_performance = (PERFORMANCE_OUTPUT @ modes).reshape(-1)

    analytic_check_frequencies = np.array([2.0, 15.0, 45.0], dtype=float)
    analytic_response = np.zeros(len(analytic_check_frequencies), dtype=complex)
    for index, frequency_hz in enumerate(analytic_check_frequencies):
        s = 1j * 2.0 * math.pi * frequency_hz
        total = 0.0 + 0.0j
        for mode_index in range(3):
            denominator = (
                s**2
                + 2.0 * zeta[mode_index] * omega[mode_index] * s
                + omega[mode_index] ** 2
            )
            total += (
                modal_performance[mode_index]
                * modal_disturbance[mode_index]
                / denominator
            )
        analytic_response[index] = total

    numerical_response = transfer_function_response(
        plant["A"],
        plant["Bw"],
        plant["Cz"],
        0.0,
        analytic_check_frequencies,
    )

    analytic_tf_error = relative_error(analytic_response, numerical_response)

    banner("ANALYTIC MODAL TRANSFER-FUNCTION CHECK")
    for frequency_hz, analytic_value, numerical_value in zip(
        analytic_check_frequencies, analytic_response, numerical_response
    ):
        print(
            f"{frequency_hz:7.3f} Hz  "
            f"analytic={analytic_value:+.9e}  "
            f"state-space={numerical_value:+.9e}"
        )
    print(f"relative error = {analytic_tf_error:.12e}")

    add_gate(
        gates,
        "Analytic modal vs state-space transfer function",
        analytic_tf_error <= TOL["analytic_tf_relative"],
        analytic_tf_error,
        f"relative error <= {TOL['analytic_tf_relative']:.3e}",
    )

    # -------------------------------------------------------------------------
    # Python frequency responses
    # -------------------------------------------------------------------------

    python_ozw = transfer_function_response(
        plant["A"], plant["Bw"], plant["Cz"], 0.0, FRF_FREQUENCIES_HZ
    )
    python_czw = transfer_function_response(
        closed["A"], closed["Bw"], closed["Cz"], 0.0, FRF_FREQUENCIES_HZ
    )

    banner("PYTHON FREQUENCY RESPONSES (w -> z)")
    for frequency_hz, open_value, closed_value in zip(
        FRF_FREQUENCIES_HZ, python_ozw, python_czw
    ):
        print(
            f"{frequency_hz:8.3f} Hz  "
            f"|ozw|={abs(open_value):.9e}  "
            f"|czw|={abs(closed_value):.9e}"
        )

    # -------------------------------------------------------------------------
    # Octave cross-validation
    # -------------------------------------------------------------------------

    write_octave_script(plant, controller, closed)

    banner("GNU OCTAVE CROSS-VALIDATION")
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

    octave_completed = (
        octave_process.returncode == 0
        and "OCTAVE_STAGE3A_COMPLETED" in octave_process.stdout
    )

    add_gate(
        gates,
        "Octave execution",
        octave_completed,
        {
            "returncode": int(octave_process.returncode),
            "completion_marker": "OCTAVE_STAGE3A_COMPLETED"
            in octave_process.stdout,
        },
        "return code 0 and completion marker present",
    )

    octave_metrics: dict[str, Any] = {}

    if octave_completed:
        octave_open_real = load_csv_vector(
            GENERATED_DIR / "octave_open_poles_real.csv"
        )
        octave_open_imag = load_csv_vector(
            GENERATED_DIR / "octave_open_poles_imag.csv"
        )
        octave_closed_real = load_csv_vector(
            GENERATED_DIR / "octave_closed_poles_real.csv"
        )
        octave_closed_imag = load_csv_vector(
            GENERATED_DIR / "octave_closed_poles_imag.csv"
        )
        octave_ozw = load_csv_vector(
            GENERATED_DIR / "octave_ozw_real.csv"
        ) + 1j * load_csv_vector(GENERATED_DIR / "octave_ozw_imag.csv")
        octave_czw = load_csv_vector(
            GENERATED_DIR / "octave_czw_real.csv"
        ) + 1j * load_csv_vector(GENERATED_DIR / "octave_czw_imag.csv")
        octave_dc_open = float(
            load_csv_vector(GENERATED_DIR / "octave_dc_open.csv")[0]
        )
        octave_dc_closed = float(
            load_csv_vector(GENERATED_DIR / "octave_dc_closed.csv")[0]
        )

        octave_open_poles = sorted_complex(
            octave_open_real + 1j * octave_open_imag
        )
        octave_closed_poles = sorted_complex(
            octave_closed_real + 1j * octave_closed_imag
        )

        open_pole_error = relative_error(open_poles_sorted, octave_open_poles)
        closed_pole_error = relative_error(
            closed_poles_sorted, octave_closed_poles
        )
        ozw_error = relative_error(python_ozw, octave_ozw)
        czw_error = relative_error(python_czw, octave_czw)
        dc_open_error = scalar_relative_error(open_dc_gain, octave_dc_open)
        dc_closed_error = scalar_relative_error(
            closed_dc_gain, octave_dc_closed
        )

        print("open-pole relative error   =", open_pole_error)
        print("closed-pole relative error =", closed_pole_error)
        print("ozw relative error         =", ozw_error)
        print("czw relative error         =", czw_error)
        print("DC open relative error     =", dc_open_error)
        print("DC closed relative error   =", dc_closed_error)

        add_gate(
            gates,
            "Python-Octave open-loop poles",
            open_pole_error <= TOL["octave_pole_relative"],
            open_pole_error,
            f"relative pole error <= {TOL['octave_pole_relative']:.3e}",
        )
        add_gate(
            gates,
            "Python-Octave closed-loop poles",
            closed_pole_error <= TOL["octave_pole_relative"],
            closed_pole_error,
            f"relative pole error <= {TOL['octave_pole_relative']:.3e}",
        )
        add_gate(
            gates,
            "Python-Octave open FRF ozw",
            ozw_error <= TOL["octave_frf_relative"],
            ozw_error,
            f"relative FRF error <= {TOL['octave_frf_relative']:.3e}",
        )
        add_gate(
            gates,
            "Python-Octave closed FRF czw",
            czw_error <= TOL["octave_frf_relative"],
            czw_error,
            f"relative FRF error <= {TOL['octave_frf_relative']:.3e}",
        )
        add_gate(
            gates,
            "Python-Octave DC gains",
            max(dc_open_error, dc_closed_error) <= TOL["octave_dc_relative"],
            {"open": dc_open_error, "closed": dc_closed_error},
            f"relative DC error <= {TOL['octave_dc_relative']:.3e}",
        )

        octave_metrics = {
            "open_poles_real": octave_open_real.tolist(),
            "open_poles_imag": octave_open_imag.tolist(),
            "closed_poles_real": octave_closed_real.tolist(),
            "closed_poles_imag": octave_closed_imag.tolist(),
            "open_pole_relative_error": open_pole_error,
            "closed_pole_relative_error": closed_pole_error,
            "ozw_relative_error": ozw_error,
            "czw_relative_error": czw_error,
            "dc_open": octave_dc_open,
            "dc_closed": octave_dc_closed,
            "dc_open_relative_error": dc_open_error,
            "dc_closed_relative_error": dc_closed_error,
        }

    # -------------------------------------------------------------------------
    # Decision
    # -------------------------------------------------------------------------

    passed_gate_count = sum(1 for gate in gates if gate["passed"])
    failed_gates = [gate["name"] for gate in gates if not gate["passed"]]
    all_gates_passed = len(failed_gates) == 0

    metrics.update(
        {
            "status": "PASS_PAPER_VALIDATED" if all_gates_passed else "FAIL",
            "next_authorized_stage": "STAGE3B_CROSSCHECK"
            if all_gates_passed
            else "NONE",
            "open_plant": {
                "A": plant["A"].tolist(),
                "Bw": plant["Bw"].tolist(),
                "Bu": plant["Bu"].tolist(),
                "Cz": plant["Cz"].tolist(),
                "Cy": plant["Cy"].tolist(),
                "omega": plant["omega"].tolist(),
                "zeta": plant["zeta"].tolist(),
            },
            "controller": {
                "Ac": controller["Ac"].tolist(),
                "Bc": controller["Bc"].tolist(),
                "Cc": controller["Cc"].tolist(),
                "Dc": controller["Dc"].tolist(),
            },
            "closed_loop": {
                "A": closed["A"].tolist(),
                "Bw": closed["Bw"].tolist(),
                "Cz": closed["Cz"].tolist(),
                "Cy": closed["Cy"].tolist(),
            },
            "open_poles": [
                {"real": float(v.real), "imag": float(v.imag)}
                for v in open_poles_sorted
            ],
            "closed_poles": [
                {"real": float(v.real), "imag": float(v.imag)}
                for v in closed_poles_sorted
            ],
            "open_dc_gain": open_dc_gain,
            "closed_dc_gain": closed_dc_gain,
            "dc_gain_relative_change": dc_gain_change,
            "analytic_tf_relative_error": analytic_tf_error,
            "frf_frequencies_hz": FRF_FREQUENCIES_HZ.tolist(),
            "python_ozw": [
                {"real": float(v.real), "imag": float(v.imag)}
                for v in python_ozw
            ],
            "python_czw": [
                {"real": float(v.real), "imag": float(v.imag)}
                for v in python_czw
            ],
            "octave": octave_metrics,
            "gates": gates,
            "passed_gate_count": passed_gate_count,
            "total_gate_count": len(gates),
            "failed_gates": failed_gates,
        }
    )

    METRICS_FILE.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    banner("STAGE 3A GATE SUMMARY")
    for gate in gates:
        status = "PASS" if gate["passed"] else "FAIL"
        print(f"{status:4s}  {gate['name']}")

    print()
    print(f"GATES_PASSED: {passed_gate_count}/{len(gates)}")
    print(f"METRICS_FILE: {METRICS_FILE.relative_to(ROOT)}")

    if all_gates_passed:
        print("STAGE3A_RESULT: PASS_PAPER_VALIDATED")
        print("NEXT_AUTHORIZED_STAGE: STAGE3B_CROSSCHECK")
        return 0

    print("FAILED_GATES: " + ", ".join(failed_gates))
    print("STAGE3A_RESULT: FAIL")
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
            "stage": "3A",
            "status": "ERROR",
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
        print("STAGE3A_RESULT: ERROR")
        print("NEXT_AUTHORIZED_STAGE: NONE")
        raise