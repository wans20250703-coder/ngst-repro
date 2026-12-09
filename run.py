#!/usr/bin/env python3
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

ROOT = Path(__file__).resolve().parent
GENERATED_DIR = ROOT / "generated" / "stage3b"
REPORT_DIR = ROOT / "reports"
METRICS_FILE = REPORT_DIR / "stage3b_metrics.json"
OCTAVE_SCRIPT = GENERATED_DIR / "stage3b_verify.m"
REFERENCE_PARAMETER_FILE = ROOT / "reference_m" / "build_3dof_model.m"

np.set_printoptions(precision=12, suppress=False, linewidth=180)

FINAL_LITERATURE_RELATIVE_ERROR = 0.05

TOL = {
    "symmetry_absolute": 1.0e-9,
    "stiffness_rank_tolerance": 1.0e-5,
    "stable_real_part_upper": -1.0e-10,
    "filter_pole_relative": 1.0e-12,
    "filter_frf_relative": 1.0e-12,
    "cascade_relative": 1.0e-9,
    "pole_union_relative": 1.0e-8,
    "octave_pole_relative": 1.0e-8,
    "octave_frf_relative": 1.0e-7,
    "analytic_modal_relative": 1.0e-9,
    "closed_loop_440hz_relative": FINAL_LITERATURE_RELATIVE_ERROR,
    "controller_proper_check": 1.0e-12,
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

STIFFNESS_MATRIX = SPRING_STIFFNESS_N_M * np.array(
    [[1.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 1.0]],
    dtype=float,
)

DISTURBANCE_INPUT = np.array([0.0, 1.0, 0.0], dtype=float).reshape(3, 1)
CONTROL_INPUT = np.array([0.0, 1.0, -1.0], dtype=float).reshape(3, 1)
PERFORMANCE_OUTPUT = (OPD_SCALE * OPD_SHAPE).reshape(1, 3)
MEASUREMENT_OUTPUT = METROLOGY_GAIN * PERFORMANCE_OUTPUT

FRF_FREQUENCIES_HZ = np.array(
    [0.05, 0.10, 0.20, 0.50, 1.00, 2.00, 5.00, 10.00, 20.00, 29.99, 36.73, 50.00, 80.00, 100.00, 150.00, 300.00, 440.00, 600.00],
    dtype=float,
)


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


def damped_structural_modal_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eigenvalues_raw, modes_raw = eig(STIFFNESS_MATRIX, MASS_MATRIX)
    eigenvalues = np.real(eigenvalues_raw)
    order = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[order]
    modes = np.real(modes_raw[:, order])

    for index in range(3):
        generalized_mass = modes[:, index].T @ MASS_MATRIX @ modes[:, index]
        modes[:, index] = modes[:, index] / math.sqrt(generalized_mass)

    eigenvalues[np.abs(eigenvalues) <= 1.0e-7] = 0.0
    omega_raw = np.sqrt(np.maximum(eigenvalues, 0.0))

    omega = np.array([2.0 * math.pi * ACS_FREQUENCY_HZ, omega_raw[1], omega_raw[2]], dtype=float)
    zeta = np.array([ACS_DAMPING_RATIO, FLEXIBLE_DAMPING_RATIO, FLEXIBLE_DAMPING_RATIO], dtype=float)
    return omega, zeta, modes


def assemble_open_plant() -> dict[str, np.ndarray]:
    omega, zeta, modes = damped_structural_modal_data()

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

    return {"A": A, "Bw": Bw, "Bu": Bu, "Cz": Cz, "Cy": Cy, "omega": omega, "zeta": zeta, "modes": modes}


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
        "expected_poles": np.array([-OMEGA_RO], dtype=complex),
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
        "expected_poles": np.array([-OMEGA_RO, -OMEGA_RU], dtype=complex),
    }


def augment_with_filter(base_system: dict[str, np.ndarray], disturbance_filter: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """
    Correct Stage 3B augmentation.

    base_system uses normalized keys:
        A, B, C, D

    Previous failed version used base_system["Bw"], which only exists in the
    internal plant dictionary, not in the normalized ozw/czw system dictionaries.
    """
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


def ss_response(A: np.ndarray, B: np.ndarray, C: np.ndarray, D: np.ndarray, frequencies_hz: np.ndarray) -> np.ndarray:
    n = A.shape[0]
    I = np.eye(n)
    out = np.zeros(len(frequencies_hz), dtype=complex)

    for index, frequency_hz in enumerate(frequencies_hz):
        s = 1j * 2.0 * math.pi * frequency_hz
        out[index] = (C @ np.linalg.solve(s * I - A, B) + D)[0, 0]

    return out


def filter_analytic_response(filter_name: str, frequencies_hz: np.ndarray) -> np.ndarray:
    out = np.zeros(len(frequencies_hz), dtype=complex)

    for index, frequency_hz in enumerate(frequencies_hz):
        s = 1j * 2.0 * math.pi * frequency_hz

        if filter_name == "LPF":
            out[index] = OMEGA_RO / (s + OMEGA_RO)
        elif filter_name == "BPF":
            out[index] = OMEGA_RO * s / ((s + OMEGA_RU) * (s + OMEGA_RO))
        else:
            raise ValueError(f"Unknown filter name: {filter_name}")

    return out


def pole_union_error(base_poles: np.ndarray, filter_poles: np.ndarray, augmented_poles: np.ndarray) -> float:
    expected = sorted_complex(np.concatenate([base_poles, filter_poles]))
    measured = sorted_complex(augmented_poles)
    return relative_error(expected, measured)


def dominant_high_frequency_hz(poles: np.ndarray) -> float:
    frequencies_hz = np.abs(np.imag(poles)) / (2.0 * math.pi)
    candidates = frequencies_hz[frequencies_hz > 100.0]
    if candidates.size == 0:
        return float("nan")
    return float(candidates[np.argmin(np.abs(candidates - LITERATURE_CLOSED_LOOP_DOMINANT_HZ))])


def write_octave_script(systems: dict[str, dict[str, np.ndarray]]) -> None:
    text = f"""% Auto-generated Stage 3B independent Octave verification.
% MATLAB R2015a-compatible syntax. Does not call reference_m.

clear;
clc;
format long e;

output_dir = fileparts(mfilename('fullpath'));

frf_hz = [ {" ".join(f"{float(v):.17e}" for v in FRF_FREQUENCIES_HZ)} ]';

{matrix_to_octave("A_ozw", systems["ozw"]["A"])}
{matrix_to_octave("B_ozw", systems["ozw"]["B"])}
{matrix_to_octave("C_ozw", systems["ozw"]["C"])}
{matrix_to_octave("D_ozw", systems["ozw"]["D"])}

{matrix_to_octave("A_czw", systems["czw"]["A"])}
{matrix_to_octave("B_czw", systems["czw"]["B"])}
{matrix_to_octave("C_czw", systems["czw"]["C"])}
{matrix_to_octave("D_czw", systems["czw"]["D"])}

{matrix_to_octave("A_lpf_ozd", systems["lpf_ozd"]["A"])}
{matrix_to_octave("B_lpf_ozd", systems["lpf_ozd"]["B"])}
{matrix_to_octave("C_lpf_ozd", systems["lpf_ozd"]["C"])}
{matrix_to_octave("D_lpf_ozd", systems["lpf_ozd"]["D"])}

{matrix_to_octave("A_lpf_czd", systems["lpf_czd"]["A"])}
{matrix_to_octave("B_lpf_czd", systems["lpf_czd"]["B"])}
{matrix_to_octave("C_lpf_czd", systems["lpf_czd"]["C"])}
{matrix_to_octave("D_lpf_czd", systems["lpf_czd"]["D"])}

{matrix_to_octave("A_bpf_ozd", systems["bpf_ozd"]["A"])}
{matrix_to_octave("B_bpf_ozd", systems["bpf_ozd"]["B"])}
{matrix_to_octave("C_bpf_ozd", systems["bpf_ozd"]["C"])}
{matrix_to_octave("D_bpf_ozd", systems["bpf_ozd"]["D"])}

{matrix_to_octave("A_bpf_czd", systems["bpf_czd"]["A"])}
{matrix_to_octave("B_bpf_czd", systems["bpf_czd"]["B"])}
{matrix_to_octave("C_bpf_czd", systems["bpf_czd"]["C"])}
{matrix_to_octave("D_bpf_czd", systems["bpf_czd"]["D"])}

names = {{
    'ozw';
    'czw';
    'lpf_ozd';
    'lpf_czd';
    'bpf_ozd';
    'bpf_czd'
}};

for system_index = 1:length(names)
    name = names{{system_index}};

    A = eval(['A_' name]);
    B = eval(['B_' name]);
    C = eval(['C_' name]);
    D = eval(['D_' name]);

    poles = eig(A);
    n = size(A, 1);
    I = eye(n);
    response = zeros(length(frf_hz), 1);

    for frequency_index = 1:length(frf_hz)
        s = 1i * 2.0 * pi * frf_hz(frequency_index);
        response(frequency_index) = C * ((s * I - A) \\ B) + D;
    end

    dlmwrite(fullfile(output_dir, [name '_poles_real.csv']), real(poles), 'delimiter', ',', 'precision', '%.17e');
    dlmwrite(fullfile(output_dir, [name '_poles_imag.csv']), imag(poles), 'delimiter', ',', 'precision', '%.17e');
    dlmwrite(fullfile(output_dir, [name '_frf_real.csv']), real(response), 'delimiter', ',', 'precision', '%.17e');
    dlmwrite(fullfile(output_dir, [name '_frf_imag.csv']), imag(response), 'delimiter', ',', 'precision', '%.17e');
end

disp('OCTAVE_STAGE3B_COMPLETED');
"""
    OCTAVE_SCRIPT.write_text(text, encoding="utf-8")


def main() -> int:
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    gates: list[dict[str, Any]] = []
    reference_sha256 = file_sha256(REFERENCE_PARAMETER_FILE)

    metrics: dict[str, Any] = {
        "stage": "3B",
        "stage_name": "3DOF disturbance-filter augmentation",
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
            "usage": "Numeric parameters only. Reference code is not imported or executed.",
        },
        "documented_assumptions": [
            "PD controller remains proper through tau_d = 0.1 s.",
            "LPF is first order: Gwd(s)=omega_RO/(s+omega_RO).",
            "BPF is second order: Gwd(s)=omega_RO*s/((s+omega_RU)(s+omega_RO)).",
            "d is the raw stochastic input to the shaping filter; w is the shaped force input.",
            "y remains the metrology output and is not the same as d.",
        ],
        "tolerances": TOL,
    }

    banner("NGST REPRODUCTION: STAGE 3B FIXED")
    print("3DOF disturbance-filter augmentation and four-system validation")
    print("reference_m usage: parameters only")
    print(f"Python: {sys.version.split()[0]}")
    print(f"NumPy:  {np.__version__}")
    print(f"SciPy:  {scipy.__version__}")
    print(f"Parameter source SHA-256: {reference_sha256}")

    mass_symmetry_error = float(np.max(np.abs(MASS_MATRIX - MASS_MATRIX.T)))
    stiffness_symmetry_error = float(np.max(np.abs(STIFFNESS_MATRIX - STIFFNESS_MATRIX.T)))
    stiffness_rank = int(np.linalg.matrix_rank(STIFFNESS_MATRIX, tol=TOL["stiffness_rank_tolerance"]))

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
        "rank(K)=2 for one structural rigid mode before ACS stabilization",
    )

    plant = assemble_open_plant()
    controller = assemble_pd_controller()
    closed = assemble_closed_loop(plant, controller)

    ozw = {"A": plant["A"], "B": plant["Bw"], "C": plant["Cz"], "D": np.zeros((1, 1))}
    czw = {"A": closed["A"], "B": closed["Bw"], "C": closed["Cz"], "D": np.zeros((1, 1))}

    lpf = filter_lpf()
    bpf = filter_bpf()

    lpf_ozd = augment_with_filter(ozw, lpf)
    lpf_czd = augment_with_filter(czw, lpf)
    bpf_ozd = augment_with_filter(ozw, bpf)
    bpf_czd = augment_with_filter(czw, bpf)

    systems = {
        "ozw": ozw,
        "czw": czw,
        "lpf_ozd": lpf_ozd,
        "lpf_czd": lpf_czd,
        "bpf_ozd": bpf_ozd,
        "bpf_czd": bpf_czd,
    }

    measured_state_counts = {name: int(system["A"].shape[0]) for name, system in systems.items()}
    expected_state_counts = {"ozw": 6, "czw": 7, "lpf_ozd": 7, "lpf_czd": 8, "bpf_ozd": 8, "bpf_czd": 9}

    add_gate(
        gates,
        "Base and augmented state counts",
        measured_state_counts == expected_state_counts,
        measured_state_counts,
        "ozw=6, czw=7, LPF ozd=7, LPF czd=8, BPF ozd=8, BPF czd=9",
    )

    expected_dc = PD_PROPORTIONAL_GAIN + PD_DERIVATIVE_GAIN / PD_DERIVATIVE_FILTER_TAU
    measured_dc = float(controller["Dc"][0, 0])

    add_gate(
        gates,
        "Proper PD feedthrough retained",
        abs(measured_dc - expected_dc) <= TOL["controller_proper_check"],
        {"computed": measured_dc, "expected": expected_dc},
        "Dc = Kp + Kd/tau_d",
    )

    lpf_poles = sorted_complex(eigvals(lpf["A"]))
    bpf_poles = sorted_complex(eigvals(bpf["A"]))
    lpf_expected_poles = sorted_complex(lpf["expected_poles"])
    bpf_expected_poles = sorted_complex(bpf["expected_poles"])

    lpf_pole_error = relative_error(lpf_expected_poles, lpf_poles)
    bpf_pole_error = relative_error(bpf_expected_poles, bpf_poles)

    add_gate(
        gates,
        "LPF pole",
        lpf_pole_error <= TOL["filter_pole_relative"],
        {"computed": complex_list(lpf_poles), "expected": complex_list(lpf_expected_poles), "relative_error": lpf_pole_error},
        f"relative pole error <= {TOL['filter_pole_relative']:.3e}",
    )

    add_gate(
        gates,
        "BPF poles",
        bpf_pole_error <= TOL["filter_pole_relative"],
        {"computed": complex_list(bpf_poles), "expected": complex_list(bpf_expected_poles), "relative_error": bpf_pole_error},
        f"relative pole error <= {TOL['filter_pole_relative']:.3e}",
    )

    filter_check_frequencies = np.array([0.01, 0.1, 1.0, 10.0, 100.0, 1000.0], dtype=float)

    lpf_ss = ss_response(lpf["A"], lpf["B"], lpf["C"], lpf["D"], filter_check_frequencies)
    bpf_ss = ss_response(bpf["A"], bpf["B"], bpf["C"], bpf["D"], filter_check_frequencies)
    lpf_analytic = filter_analytic_response("LPF", filter_check_frequencies)
    bpf_analytic = filter_analytic_response("BPF", filter_check_frequencies)

    lpf_filter_error = relative_error(lpf_analytic, lpf_ss)
    bpf_filter_error = relative_error(bpf_analytic, bpf_ss)

    add_gate(
        gates,
        "LPF analytic transfer function",
        lpf_filter_error <= TOL["filter_frf_relative"],
        lpf_filter_error,
        f"relative FRF error <= {TOL['filter_frf_relative']:.3e}",
    )

    add_gate(
        gates,
        "BPF analytic transfer function",
        bpf_filter_error <= TOL["filter_frf_relative"],
        bpf_filter_error,
        f"relative FRF error <= {TOL['filter_frf_relative']:.3e}",
    )

    lpf_dc_mag = abs(filter_analytic_response("LPF", np.array([0.0]))[0])
    lpf_cutoff_mag = abs(filter_analytic_response("LPF", np.array([LPF_ROLLOFF_HZ]))[0])
    bpf_dc_mag = abs(filter_analytic_response("BPF", np.array([0.0]))[0])
    bpf_low_mag = abs(filter_analytic_response("BPF", np.array([0.01]))[0])
    bpf_high_mag = abs(filter_analytic_response("BPF", np.array([10000.0]))[0])

    add_gate(
        gates,
        "LPF low-pass asymptotes",
        abs(lpf_dc_mag - 1.0) <= 1.0e-12 and abs(lpf_cutoff_mag - (1.0 / math.sqrt(2.0))) <= 1.0e-12,
        {"dc_magnitude": lpf_dc_mag, "cutoff_magnitude": lpf_cutoff_mag},
        "LPF has unit DC gain and 1/sqrt(2) magnitude at 100 Hz",
    )

    add_gate(
        gates,
        "BPF band-pass asymptotes",
        bpf_dc_mag <= 1.0e-14 and bpf_low_mag < 0.02 and bpf_high_mag < 0.02,
        {"dc_magnitude": bpf_dc_mag, "0.01Hz_magnitude": bpf_low_mag, "10000Hz_magnitude": bpf_high_mag},
        "BPF suppresses DC and high frequency while passing the 1-100 Hz band",
    )

    poles = {name: sorted_complex(eigvals(system["A"])) for name, system in systems.items()}
    max_real_parts = {name: float(np.max(np.real(values))) for name, values in poles.items()}

    add_gate(
        gates,
        "All base and augmented systems stable",
        all(value < TOL["stable_real_part_upper"] for value in max_real_parts.values()),
        max_real_parts,
        f"max real pole < {TOL['stable_real_part_upper']:.3e} for all systems",
    )

    pole_union_errors = {
        "lpf_ozd": pole_union_error(poles["ozw"], lpf_poles, poles["lpf_ozd"]),
        "lpf_czd": pole_union_error(poles["czw"], lpf_poles, poles["lpf_czd"]),
        "bpf_ozd": pole_union_error(poles["ozw"], bpf_poles, poles["bpf_ozd"]),
        "bpf_czd": pole_union_error(poles["czw"], bpf_poles, poles["bpf_czd"]),
    }

    add_gate(
        gates,
        "Augmented poles equal base poles plus filter poles",
        all(value <= TOL["pole_union_relative"] for value in pole_union_errors.values()),
        pole_union_errors,
        f"relative pole-union error <= {TOL['pole_union_relative']:.3e}",
    )

    dominant_closed_hz = dominant_high_frequency_hz(poles["czw"])
    dominant_closed_error = scalar_relative_error(LITERATURE_CLOSED_LOOP_DOMINANT_HZ, dominant_closed_hz)

    add_gate(
        gates,
        "Closed-loop dominant mode near paper 440 Hz",
        dominant_closed_error <= TOL["closed_loop_440hz_relative"],
        {"computed_hz": dominant_closed_hz, "literature_hz": LITERATURE_CLOSED_LOOP_DOMINANT_HZ, "relative_error": dominant_closed_error},
        f"relative error <= {TOL['closed_loop_440hz_relative']:.3f}",
    )

    base_ozw_frf = ss_response(ozw["A"], ozw["B"], ozw["C"], ozw["D"], FRF_FREQUENCIES_HZ)
    base_czw_frf = ss_response(czw["A"], czw["B"], czw["C"], czw["D"], FRF_FREQUENCIES_HZ)

    lpf_response = filter_analytic_response("LPF", FRF_FREQUENCIES_HZ)
    bpf_response = filter_analytic_response("BPF", FRF_FREQUENCIES_HZ)

    lpf_ozd_frf = ss_response(lpf_ozd["A"], lpf_ozd["B"], lpf_ozd["C"], lpf_ozd["D"], FRF_FREQUENCIES_HZ)
    lpf_czd_frf = ss_response(lpf_czd["A"], lpf_czd["B"], lpf_czd["C"], lpf_czd["D"], FRF_FREQUENCIES_HZ)
    bpf_ozd_frf = ss_response(bpf_ozd["A"], bpf_ozd["B"], bpf_ozd["C"], bpf_ozd["D"], FRF_FREQUENCIES_HZ)
    bpf_czd_frf = ss_response(bpf_czd["A"], bpf_czd["B"], bpf_czd["C"], bpf_czd["D"], FRF_FREQUENCIES_HZ)

    cascade_errors = {
        "lpf_ozd": relative_error(lpf_response * base_ozw_frf, lpf_ozd_frf),
        "lpf_czd": relative_error(lpf_response * base_czw_frf, lpf_czd_frf),
        "bpf_ozd": relative_error(bpf_response * base_ozw_frf, bpf_ozd_frf),
        "bpf_czd": relative_error(bpf_response * base_czw_frf, bpf_czd_frf),
    }

    add_gate(
        gates,
        "Filter cascade identities",
        all(value <= TOL["cascade_relative"] for value in cascade_errors.values()),
        cascade_errors,
        f"augmented d->z FRF equals filter*dynamics product within {TOL['cascade_relative']:.3e}",
    )

    analytic_check_frequencies = np.array([2.0, 15.0, 45.0], dtype=float)
    omega = plant["omega"]
    zeta = plant["zeta"]
    modes = plant["modes"]
    modal_disturbance = (modes.T @ DISTURBANCE_INPUT).reshape(-1)
    modal_performance = (PERFORMANCE_OUTPUT @ modes).reshape(-1)

    analytic_ozw = np.zeros(len(analytic_check_frequencies), dtype=complex)
    for index, frequency_hz in enumerate(analytic_check_frequencies):
        s = 1j * 2.0 * math.pi * frequency_hz
        total = 0.0 + 0.0j
        for mode_index in range(3):
            denominator = s**2 + 2.0 * zeta[mode_index] * omega[mode_index] * s + omega[mode_index] ** 2
            total += modal_performance[mode_index] * modal_disturbance[mode_index] / denominator
        analytic_ozw[index] = total

    numeric_ozw = ss_response(ozw["A"], ozw["B"], ozw["C"], ozw["D"], analytic_check_frequencies)
    analytic_modal_error = relative_error(analytic_ozw, numeric_ozw)

    add_gate(
        gates,
        "Analytic modal ozw transfer function",
        analytic_modal_error <= TOL["analytic_modal_relative"],
        analytic_modal_error,
        f"relative error <= {TOL['analytic_modal_relative']:.3e}",
    )

    write_octave_script(systems)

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

    octave_completed = octave_process.returncode == 0 and "OCTAVE_STAGE3B_COMPLETED" in octave_process.stdout

    add_gate(
        gates,
        "Octave execution",
        octave_completed,
        {"returncode": int(octave_process.returncode), "completion_marker": "OCTAVE_STAGE3B_COMPLETED" in octave_process.stdout},
        "return code 0 and completion marker present",
    )

    octave_metrics: dict[str, Any] = {}

    if octave_completed:
        python_frf_by_name = {
            "ozw": base_ozw_frf,
            "czw": base_czw_frf,
            "lpf_ozd": lpf_ozd_frf,
            "lpf_czd": lpf_czd_frf,
            "bpf_ozd": bpf_ozd_frf,
            "bpf_czd": bpf_czd_frf,
        }

        octave_pole_errors: dict[str, float] = {}
        octave_frf_errors: dict[str, float] = {}
        octave_metrics_by_system: dict[str, Any] = {}

        for name in systems.keys():
            real_poles = load_csv_vector(GENERATED_DIR / f"{name}_poles_real.csv")
            imag_poles = load_csv_vector(GENERATED_DIR / f"{name}_poles_imag.csv")
            octave_poles = sorted_complex(real_poles + 1j * imag_poles)

            real_frf = load_csv_vector(GENERATED_DIR / f"{name}_frf_real.csv")
            imag_frf = load_csv_vector(GENERATED_DIR / f"{name}_frf_imag.csv")
            octave_frf = real_frf + 1j * imag_frf

            pole_error = relative_error(poles[name], octave_poles)
            frf_error = relative_error(python_frf_by_name[name], octave_frf)

            octave_pole_errors[name] = pole_error
            octave_frf_errors[name] = frf_error

            octave_metrics_by_system[name] = {
                "poles": complex_list(octave_poles),
                "pole_relative_error": pole_error,
                "frf_relative_error": frf_error,
            }

        add_gate(
            gates,
            "Python-Octave poles for all systems",
            all(value <= TOL["octave_pole_relative"] for value in octave_pole_errors.values()),
            octave_pole_errors,
            f"relative pole error <= {TOL['octave_pole_relative']:.3e}",
        )

        add_gate(
            gates,
            "Python-Octave FRFs for all systems",
            all(value <= TOL["octave_frf_relative"] for value in octave_frf_errors.values()),
            octave_frf_errors,
            f"relative FRF error <= {TOL['octave_frf_relative']:.3e}",
        )

        octave_metrics = octave_metrics_by_system

    passed_gate_count = sum(1 for gate in gates if gate["passed"])
    failed_gates = [gate["name"] for gate in gates if not gate["passed"]]
    all_gates_passed = len(failed_gates) == 0

    metrics.update(
        {
            "status": "PASS_DISTURBANCE_AUGMENTED" if all_gates_passed else "FAIL",
            "stage3_status": "PASS_PAPER_VALIDATED" if all_gates_passed else "OPEN",
            "next_authorized_stage": "STAGE4_TIME_FREQ_LYAPUNOV" if all_gates_passed else "NONE",
            "parameters": {
                "m_base_kg": M_BASE_KG,
                "m2_kg": MIDDLE_MASS_FACTOR * M_BASE_KG,
                "youngs_modulus_pa": YOUNGS_MODULUS_PA,
                "area_m2": CROSS_SECTION_AREA_M2,
                "length_m": REFERENCE_LENGTH_M,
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
            "systems": {
                name: {
                    "A": system["A"].tolist(),
                    "B": system["B"].tolist(),
                    "C": system["C"].tolist(),
                    "D": system["D"].tolist(),
                    "poles": complex_list(poles[name]),
                    "max_real_pole": max_real_parts[name],
                }
                for name, system in systems.items()
            },
            "filters": {
                "lpf": {
                    "A": lpf["A"].tolist(),
                    "B": lpf["B"].tolist(),
                    "C": lpf["C"].tolist(),
                    "D": lpf["D"].tolist(),
                    "poles": complex_list(lpf_poles),
                    "pole_relative_error": lpf_pole_error,
                    "analytic_frf_relative_error": lpf_filter_error,
                    "dc_magnitude": lpf_dc_mag,
                    "cutoff_magnitude": lpf_cutoff_mag,
                },
                "bpf": {
                    "A": bpf["A"].tolist(),
                    "B": bpf["B"].tolist(),
                    "C": bpf["C"].tolist(),
                    "D": bpf["D"].tolist(),
                    "poles": complex_list(bpf_poles),
                    "pole_relative_error": bpf_pole_error,
                    "analytic_frf_relative_error": bpf_filter_error,
                    "dc_magnitude": bpf_dc_mag,
                    "low_magnitude_0p01hz": bpf_low_mag,
                    "high_magnitude_10000hz": bpf_high_mag,
                },
            },
            "dominant_closed_loop_mode_hz": dominant_closed_hz,
            "dominant_closed_loop_440hz_relative_error": dominant_closed_error,
            "cascade_errors": cascade_errors,
            "pole_union_errors": pole_union_errors,
            "analytic_modal_ozw_relative_error": analytic_modal_error,
            "frf_frequencies_hz": FRF_FREQUENCIES_HZ.tolist(),
            "frf": {
                "ozw": complex_list(base_ozw_frf),
                "czw": complex_list(base_czw_frf),
                "lpf_ozd": complex_list(lpf_ozd_frf),
                "lpf_czd": complex_list(lpf_czd_frf),
                "bpf_ozd": complex_list(bpf_ozd_frf),
                "bpf_czd": complex_list(bpf_czd_frf),
            },
            "octave": octave_metrics,
            "gates": gates,
            "passed_gate_count": passed_gate_count,
            "total_gate_count": len(gates),
            "failed_gates": failed_gates,
        }
    )

    METRICS_FILE.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    banner("STAGE 3B GATE SUMMARY")
    for gate in gates:
        print(f"{'PASS' if gate['passed'] else 'FAIL':4s}  {gate['name']}")

    print()
    print(f"GATES_PASSED: {passed_gate_count}/{len(gates)}")
    print(f"METRICS_FILE: {METRICS_FILE.relative_to(ROOT)}")
    print(f"FINAL_ACCEPTANCE_CRITERION_RELATIVE_ERROR: {FINAL_LITERATURE_RELATIVE_ERROR:.6f}")

    if all_gates_passed:
        print("STAGE3B_RESULT: PASS_DISTURBANCE_AUGMENTED")
        print("STAGE3_RESULT: PASS_PAPER_VALIDATED")
        print("NEXT_AUTHORIZED_STAGE: STAGE4_TIME_FREQ_LYAPUNOV")
        return 0

    print("FAILED_GATES: " + ", ".join(failed_gates))
    print("STAGE3B_RESULT: FAIL")
    print("STAGE3_RESULT: OPEN")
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
            "stage": "3B",
            "status": "ERROR",
            "stage3_status": "OPEN",
            "exception_type": type(exc).__name__,
            "exception": str(exc),
            "traceback": traceback.format_exc(),
        }

        METRICS_FILE.write_text(json.dumps(failure_report, indent=2, ensure_ascii=False), encoding="utf-8")

        print("UNHANDLED_EXCEPTION")
        traceback.print_exc()
        print("STAGE3B_RESULT: ERROR")
        print("STAGE3_RESULT: OPEN")
        print("NEXT_AUTHORIZED_STAGE: NONE")
        raise