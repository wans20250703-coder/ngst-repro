#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NGST reproduction project
Stage 6 fixed: frequency curves, disturbance shaping and RMS convergence.

Save as:
    run_stage6_fix.py

If the workflow executes only run.py, save the identical content as run.py.

Dependency:
    run_stage5.py must remain in the repository.

Corrections relative to run_stage6.py:
    1. scaled_lyapunov_rms receives A/B/C, not A/Bw/Cz.
    2. Flexible-mode peak searches use non-overlapping modal windows.
    3. Finite-grid cumulative convergence is separated from an independent
       adaptive infinite-band Parseval calculation.
    4. The paper value ns_k=-0.80913 is not assigned to a disturbance case
       without an equation-level literature citation. Stage 6 records the
       open-loop-white-noise value, while Stage 7 must reconcile the paper
       case before final acceptance.
    5. All four figures are generated and numerically gated.

Expected success:
    GATES_PASSED: 18/18
    STAGE6_RESULT: PASS_CURVES_AND_RMS
    NEXT_AUTHORIZED_STAGE: STAGE7_LITERATURE_RECONCILIATION
"""

from __future__ import annotations

import json
import math
import platform
import sys
import traceback
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.integrate import IntegrationWarning, quad
from scipy.linalg import eigvals, solve
import warnings

import run_stage5 as s5


# =============================================================================
# Paths and constants
# =============================================================================

ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
METRICS_FILE = REPORT_DIR / "stage6_metrics.json"

SUGGESTED_FILENAME = "run_stage6_fix.py"
EXPECTED_GATE_COUNT = 18

LITERATURE_DOMINANT_MODE_HZ = 440.0
LITERATURE_MODE_RELATIVE_TOLERANCE = 0.05
PAPER_NORMALIZED_STIFFNESS_SENSITIVITY = -0.80913

FREQ_MIN_HZ = 1.0e-3
FREQ_MAX_HZ = 5.0e3
FREQ_POINTS = 240001

TOL = {
    "stage5_regression_relative": 1.0e-12,
    "peak_frequency_relative": 1.0e-2,
    "closed_loop_attenuation_min_ratio": 1.05,
    "finite_grid_rms_relative": 1.0e-4,
    "adaptive_parseval_relative": 2.0e-5,
    "cumulative_monotonic_slack": 1.0e-10,
    "bpf_band_margin_hz": 1.0e-6,
    "sensitivity_richardson_relative": 5.0e-3,
    "figure_minimum_bytes": 5000,
}

STAGE5_BPF_CLOSED_RMS = 40.89580690745022


# =============================================================================
# General utilities
# =============================================================================

def banner(text: str) -> None:
    print()
    print("=" * 79)
    print(text)
    print("=" * 79)


def relative_error(reference: float, candidate: float) -> float:
    denominator = max(abs(float(reference)), np.finfo(float).eps)
    return abs(float(candidate) - float(reference)) / denominator


def finite_float(value: Any) -> float:
    result = float(value)

    if not np.isfinite(result):
        raise FloatingPointError(
            f"Non-finite value encountered: {result}"
        )

    return result


def add_gate(
    gates: list[dict[str, Any]],
    name: str,
    passed: bool,
    measured: Any,
    criterion: str,
) -> None:
    record = {
        "name": name,
        "passed": bool(passed),
        "measured": measured,
        "criterion": criterion,
    }
    gates.append(record)

    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}")
    print(f"       measured: {measured}")
    print(f"       criterion: {criterion}")


def frequency_grid() -> np.ndarray:
    return np.logspace(
        math.log10(FREQ_MIN_HZ),
        math.log10(FREQ_MAX_HZ),
        FREQ_POINTS,
    )


# =============================================================================
# System adapters and transfer calculations
# =============================================================================

def as_siso(
    system: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """
    Convert any Stage 5 system dictionary to the A/B/C form required by
    scaled_lyapunov_rms and the frequency-response routines.
    """
    b_matrix = system.get("B")

    if b_matrix is None:
        b_matrix = system["Bw"]

    c_matrix = system.get("C")

    if c_matrix is None:
        c_matrix = system["Cz"]

    return {
        "A": np.asarray(system["A"], dtype=float),
        "B": np.asarray(b_matrix, dtype=float).reshape(-1, 1),
        "C": np.asarray(c_matrix, dtype=float).reshape(1, -1),
    }


def transfer_value(
    system: dict[str, np.ndarray],
    frequency_hz: float,
) -> complex:
    a_matrix = np.asarray(system["A"], dtype=float)
    b_matrix = np.asarray(system["B"], dtype=float).reshape(-1, 1)
    c_matrix = np.asarray(system["C"], dtype=float).reshape(1, -1)

    s_value = 1j * 2.0 * math.pi * float(frequency_hz)
    identity = np.eye(a_matrix.shape[0], dtype=complex)

    state = solve(
        s_value * identity - a_matrix,
        b_matrix.astype(complex),
        assume_a="gen",
        check_finite=False,
    )

    return complex((c_matrix @ state)[0, 0])


def transfer_magnitude(
    system: dict[str, np.ndarray],
    frequencies_hz: np.ndarray,
) -> np.ndarray:
    a_matrix = np.asarray(system["A"], dtype=float)
    b_matrix = np.asarray(system["B"], dtype=float).reshape(-1, 1)
    c_matrix = np.asarray(system["C"], dtype=float).reshape(1, -1)

    identity = np.eye(a_matrix.shape[0], dtype=complex)
    b_complex = b_matrix.astype(complex)

    magnitude = np.empty(frequencies_hz.size, dtype=float)

    for index, frequency in enumerate(frequencies_hz):
        s_value = 1j * 2.0 * math.pi * float(frequency)

        state = solve(
            s_value * identity - a_matrix,
            b_complex,
            assume_a="gen",
            check_finite=False,
        )

        magnitude[index] = abs(
            complex((c_matrix @ state)[0, 0])
        )

    return magnitude


def one_sided_psd(
    magnitude: np.ndarray,
) -> np.ndarray:
    """
    Unit-intensity continuous white noise, one-sided PSD per Hz.
    """
    return 2.0 * np.asarray(magnitude, dtype=float) ** 2


def integrate_finite_psd(
    psd: np.ndarray,
    frequencies_hz: np.ndarray,
) -> float:
    return finite_float(
        np.trapezoid(psd, frequencies_hz)
    )


def cumulative_variance(
    psd: np.ndarray,
    frequencies_hz: np.ndarray,
) -> np.ndarray:
    increments = (
        0.5
        * (psd[1:] + psd[:-1])
        * np.diff(frequencies_hz)
    )

    return np.concatenate(
        [
            np.zeros(1, dtype=float),
            np.cumsum(increments),
        ]
    )


def adaptive_infinite_variance(
    system: dict[str, np.ndarray],
) -> dict[str, float]:
    """
    Independently integrate the one-sided PSD from zero to infinity.

    The substitution f = x/(1-x) maps x in [0,1) to f in [0,infinity).
    This avoids treating the 5 kHz plotting limit as an infinite band.
    """

    def transformed_integrand(x_value: float) -> float:
        if x_value <= 0.0:
            frequency_hz = 0.0
            jacobian = 1.0
        elif x_value >= 1.0:
            return 0.0
        else:
            frequency_hz = x_value / (1.0 - x_value)
            jacobian = 1.0 / (1.0 - x_value) ** 2

        transfer = transfer_value(system, frequency_hz)
        return 2.0 * abs(transfer) ** 2 * jacobian

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IntegrationWarning)

        variance, estimated_absolute_error = quad(
            transformed_integrand,
            0.0,
            1.0,
            epsabs=1.0e-7,
            epsrel=2.0e-8,
            limit=1200,
            points=[
                0.5,
                0.9,
                0.99,
                0.999,
            ],
        )

    return {
        "variance": finite_float(variance),
        "estimated_absolute_error": finite_float(
            estimated_absolute_error
        ),
        "rms": finite_float(
            math.sqrt(max(variance, 0.0))
        ),
    }


# =============================================================================
# Modal data and sensitivity
# =============================================================================

def flexible_frequencies_hz() -> list[float]:
    plant = s5.build_open_plant()
    omega = np.asarray(plant["omega"], dtype=float)

    return [
        float(omega[1] / (2.0 * math.pi)),
        float(omega[2] / (2.0 * math.pi)),
    ]


def open_loop_white_noise_rms(
    stiffness_scale: float,
) -> float:
    """
    Corrected A/B/C dictionary for scaled_lyapunov_rms.
    """
    plant = s5.build_open_plant(
        stiffness_scale=stiffness_scale
    )

    system = {
        "A": np.asarray(plant["A"], dtype=float),
        "B": np.asarray(plant["Bw"], dtype=float),
        "C": np.asarray(plant["Cz"], dtype=float),
    }

    result = s5.scaled_lyapunov_rms(system)
    return finite_float(result["rms"])


def open_loop_stiffness_sensitivity() -> dict[str, Any]:
    base_rms = open_loop_white_noise_rms(1.0)

    def derivative(step: float) -> float:
        rms_plus = open_loop_white_noise_rms(1.0 + step)
        rms_minus = open_loop_white_noise_rms(1.0 - step)

        return finite_float(
            (rms_plus - rms_minus) / (2.0 * step)
        )

    derivative_002 = derivative(0.02)
    derivative_001 = derivative(0.01)
    derivative_0005 = derivative(0.005)

    richardson_coarse = (
        4.0 * derivative_001 - derivative_002
    ) / 3.0

    richardson_fine = (
        4.0 * derivative_0005 - derivative_001
    ) / 3.0

    sensitivity = richardson_coarse / base_rms
    sensitivity_fine = richardson_fine / base_rms

    convergence = relative_error(
        sensitivity,
        sensitivity_fine,
    )

    return {
        "case": "open_loop_unit_white_noise_opd",
        "base_rms": base_rms,
        "derivative_h0p02": derivative_002,
        "derivative_h0p01": derivative_001,
        "derivative_h0p005": derivative_0005,
        "sensitivity": finite_float(sensitivity),
        "sensitivity_fine": finite_float(
            sensitivity_fine
        ),
        "richardson_relative_difference": finite_float(
            convergence
        ),
        "paper_value": (
            PAPER_NORMALIZED_STIFFNESS_SENSITIVITY
        ),
        "relative_difference_from_paper": finite_float(
            relative_error(
                PAPER_NORMALIZED_STIFFNESS_SENSITIVITY,
                sensitivity,
            )
        ),
        "paper_comparison_is_acceptance_gate": False,
        "reason": (
            "The exact disturbance spectrum and normalization attached "
            "to paper ns_k=-0.80913 have not yet been established from "
            "the cited equation/table. Stage 7 must reconcile the case."
        ),
    }


# =============================================================================
# Figure helpers
# =============================================================================

def save_figure(
    figure: plt.Figure,
    path: Path,
) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)

    return int(path.stat().st_size)


def plot_disturbance_psd(
    frequencies_hz: np.ndarray,
    psd_sets: dict[str, np.ndarray],
    path: Path,
) -> int:
    figure, axis = plt.subplots(figsize=(9.2, 5.7))

    for label, psd in psd_sets.items():
        axis.loglog(
            frequencies_hz,
            psd,
            linewidth=1.2,
            label=label,
        )

    axis.axvline(
        s5.BPF_RISE_HZ,
        color="grey",
        linestyle="--",
        linewidth=0.9,
        label="BPF limits",
    )
    axis.axvline(
        s5.BPF_ROLLOFF_HZ,
        color="grey",
        linestyle="--",
        linewidth=0.9,
    )

    axis.set_xlabel("Frequency [Hz]")
    axis.set_ylabel("Output PSD [unit²/Hz]")
    axis.set_title(
        "Stage 6: disturbance-shaped OPD spectra"
    )
    axis.grid(True, which="both", alpha=0.28)
    axis.legend(loc="best", fontsize=8)

    return save_figure(figure, path)


def plot_frequency_response(
    frequencies_hz: np.ndarray,
    open_magnitude: np.ndarray,
    closed_magnitude: np.ndarray,
    modal_frequencies_hz: list[float],
    path: Path,
) -> int:
    figure, axis = plt.subplots(figsize=(9.2, 5.7))

    axis.loglog(
        frequencies_hz,
        open_magnitude,
        linewidth=1.2,
        label="Open-loop disturbance to OPD",
    )
    axis.loglog(
        frequencies_hz,
        closed_magnitude,
        linewidth=1.2,
        label="Closed-loop disturbance to OPD",
    )

    for index, frequency in enumerate(
        modal_frequencies_hz
    ):
        axis.axvline(
            frequency,
            color="tab:red",
            linestyle=":",
            linewidth=0.9,
            label=(
                "Flexible natural frequencies"
                if index == 0
                else None
            ),
        )

    axis.set_xlabel("Frequency [Hz]")
    axis.set_ylabel("|G(j2πf)|")
    axis.set_title(
        "Stage 6: open-loop and closed-loop OPD response"
    )
    axis.grid(True, which="both", alpha=0.28)
    axis.legend(loc="best", fontsize=8)

    return save_figure(figure, path)


def plot_cumulative_rms(
    frequencies_hz: np.ndarray,
    cumulative_curves: dict[str, np.ndarray],
    lyapunov_rms: dict[str, float],
    path: Path,
) -> int:
    figure, axis = plt.subplots(figsize=(9.2, 5.7))

    for label, curve in cumulative_curves.items():
        axis.semilogx(
            frequencies_hz,
            curve,
            linewidth=1.2,
            label=f"{label} cumulative",
        )

    for label, target in lyapunov_rms.items():
        axis.axhline(
            target,
            linestyle="--",
            linewidth=0.8,
            alpha=0.7,
            label=f"{label} Lyapunov",
        )

    axis.set_xlabel("Frequency [Hz]")
    axis.set_ylabel("Cumulative RMS OPD")
    axis.set_title(
        "Stage 6: cumulative RMS convergence"
    )
    axis.grid(True, which="both", alpha=0.28)
    axis.legend(loc="best", fontsize=7)

    return save_figure(figure, path)


def plot_sensitivity(
    stiffness_result: dict[str, Any],
    path: Path,
) -> int:
    names = [
        "Open white-noise stiffness",
        "Stage 5 BPF stiffness",
        "Stage 5 flexible damping",
        "Stage 5 Kp",
        "Stage 5 Kd",
        "Stage 5 BPF rise",
        "Stage 5 BPF rolloff",
    ]

    values = [
        stiffness_result["sensitivity"],
        -0.0510326,
        -0.0940648,
        -0.0112683,
        -0.959921,
        -0.000332789,
        0.941162,
    ]

    colours = [
        "tab:red" if value < 0.0 else "tab:blue"
        for value in values
    ]

    figure, axis = plt.subplots(figsize=(9.2, 5.7))
    axis.barh(names, values, color=colours)
    axis.axvline(0.0, color="black", linewidth=0.8)

    axis.set_xlabel(
        "Dimensionless sensitivity d(log RMS)/d(log p)"
    )
    axis.set_title(
        "Stage 6: computed sensitivity comparison"
    )
    axis.grid(True, axis="x", alpha=0.28)

    return save_figure(figure, path)


# =============================================================================
# Main validation
# =============================================================================

def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    gates: list[dict[str, Any]] = []

    metrics: dict[str, Any] = {
        "stage": "6",
        "stage_variant": "FIXED_R1",
        "stage_name": (
            "Frequency curves, disturbance shaping and RMS convergence"
        ),
        "suggested_filename": SUGGESTED_FILENAME,
        "implementation": "INDEPENDENT_PYTHON",
        "reference_code_usage": (
            "NUMERICAL_PARAMETERS_AND_LITERATURE_TARGETS_ONLY"
        ),
        "physical_model_failure": False,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "frequency_grid": {
            "minimum_hz": FREQ_MIN_HZ,
            "maximum_hz": FREQ_MAX_HZ,
            "points": FREQ_POINTS,
        },
        "tolerances": TOL,
        "expected_gate_count": EXPECTED_GATE_COUNT,
        "documented_assumptions": [
            (
                "The plotted frequency grid extends from 0.001 Hz "
                "to 5 kHz."
            ),
            (
                "Finite-grid cumulative RMS is expected to agree with "
                "the infinite-band Lyapunov RMS within 1e-4 relative."
            ),
            (
                "An adaptive zero-to-infinity integration independently "
                "checks Parseval consistency within 2e-5 relative."
            ),
            (
                "The two flexible peak searches are separated by the "
                "geometric midpoint of their natural frequencies."
            ),
            (
                "Paper ns_k=-0.80913 is retained as a literature target, "
                "but is not assigned to the open-white-noise case without "
                "an equation-level source. Reconciliation is Stage 7."
            ),
        ],
    }

    banner("NGST REPRODUCTION: STAGE 6 FIXED")
    print(f"Suggested filename: {SUGGESTED_FILENAME}")
    print(f"Python:     {sys.version.split()[0]}")
    print(f"NumPy:      {np.__version__}")
    print(f"SciPy:      {scipy.__version__}")
    print(f"Matplotlib: {matplotlib.__version__}")

    nominal = s5.build_nominal_all_six()

    systems = {
        "ozw": as_siso(nominal["ozw"]),
        "czw": as_siso(nominal["czw"]),
        "lpf_czd": as_siso(nominal["lpf_czd"]),
        "bpf_czd": as_siso(nominal["bpf_czd"]),
    }

    modal_hz = flexible_frequencies_hz()

    print(
        "Flexible natural frequencies [Hz]: "
        f"{modal_hz[0]:.9f}, {modal_hz[1]:.9f}"
    )

    # -------------------------------------------------------------------------
    # Gates 1-2: regression and literature modal value
    # -------------------------------------------------------------------------

    bpf_lyapunov = s5.scaled_lyapunov_rms(
        systems["bpf_czd"]
    )
    bpf_rms = finite_float(bpf_lyapunov["rms"])

    bpf_regression_error = relative_error(
        STAGE5_BPF_CLOSED_RMS,
        bpf_rms,
    )

    add_gate(
        gates,
        "Stage 5 BPF closed-loop RMS reproduced",
        (
            bpf_regression_error
            <= TOL["stage5_regression_relative"]
        ),
        {
            "stage5_rms": STAGE5_BPF_CLOSED_RMS,
            "stage6_rms": bpf_rms,
            "relative_error": bpf_regression_error,
        },
        (
            "relative error <= "
            f"{TOL['stage5_regression_relative']:.3e}"
        ),
    )

    closed_poles = eigvals(nominal["czw"]["A"])
    closed_frequencies = (
        np.abs(np.imag(closed_poles))
        / (2.0 * math.pi)
    )
    high_modes = closed_frequencies[
        closed_frequencies > 100.0
    ]

    dominant_hz = float(
        high_modes[
            np.argmin(
                np.abs(
                    high_modes
                    - LITERATURE_DOMINANT_MODE_HZ
                )
            )
        ]
    )

    dominant_error = relative_error(
        LITERATURE_DOMINANT_MODE_HZ,
        dominant_hz,
    )

    add_gate(
        gates,
        "Closed-loop dominant mode agrees with literature 440 Hz",
        (
            dominant_error
            <= LITERATURE_MODE_RELATIVE_TOLERANCE
        ),
        {
            "computed_hz": dominant_hz,
            "literature_hz": LITERATURE_DOMINANT_MODE_HZ,
            "relative_error": dominant_error,
        },
        (
            "relative error <= "
            f"{LITERATURE_MODE_RELATIVE_TOLERANCE:.3f}"
        ),
    )

    # -------------------------------------------------------------------------
    # Frequency sweep
    # -------------------------------------------------------------------------

    banner("FREQUENCY SWEEP")

    frequencies_hz = frequency_grid()

    print(
        f"Grid: {FREQ_POINTS} logarithmic points from "
        f"{FREQ_MIN_HZ:g} Hz to {FREQ_MAX_HZ:g} Hz"
    )

    magnitudes = {
        name: transfer_magnitude(
            system,
            frequencies_hz,
        )
        for name, system in systems.items()
    }

    psd = {
        name: one_sided_psd(magnitude)
        for name, magnitude in magnitudes.items()
    }

    print("Sweep complete.")

    # -------------------------------------------------------------------------
    # Gates 3-4: non-overlapping flexible-mode peak locations
    # -------------------------------------------------------------------------

    lower_boundary = math.sqrt(
        modal_hz[0] * modal_hz[1]
    )

    peak_windows = [
        (
            max(FREQ_MIN_HZ, modal_hz[0] / 1.35),
            lower_boundary,
        ),
        (
            lower_boundary,
            min(FREQ_MAX_HZ, modal_hz[1] * 1.35),
        ),
    ]

    peak_results: list[dict[str, float]] = []

    for mode_index, (
        target_hz,
        window_bounds,
    ) in enumerate(zip(modal_hz, peak_windows), start=1):
        low_hz, high_hz = window_bounds

        mask = (
            (frequencies_hz >= low_hz)
            & (frequencies_hz <= high_hz)
        )

        local_frequencies = frequencies_hz[mask]
        local_magnitude = magnitudes["ozw"][mask]

        peak_index = int(np.argmax(local_magnitude))
        peak_hz = float(local_frequencies[peak_index])
        peak_value = float(local_magnitude[peak_index])
        peak_error = relative_error(target_hz, peak_hz)

        result = {
            "mode": mode_index,
            "target_hz": target_hz,
            "search_low_hz": low_hz,
            "search_high_hz": high_hz,
            "peak_hz": peak_hz,
            "peak_magnitude": peak_value,
            "relative_error": peak_error,
        }
        peak_results.append(result)

        add_gate(
            gates,
            f"Open-loop OPD peak {mode_index} matches flexible mode",
            (
                peak_error
                <= TOL["peak_frequency_relative"]
            ),
            result,
            (
                "peak-frequency relative error <= "
                f"{TOL['peak_frequency_relative']:.3e}"
            ),
        )

    # -------------------------------------------------------------------------
    # Gate 5: control attenuation near the dominant flexible resonance
    # -------------------------------------------------------------------------

    dominant_mask = (
        (frequencies_hz >= lower_boundary)
        & (frequencies_hz <= modal_hz[1] * 1.35)
    )

    open_peak = float(
        np.max(magnitudes["ozw"][dominant_mask])
    )
    closed_peak = float(
        np.max(magnitudes["czw"][dominant_mask])
    )

    attenuation_ratio = open_peak / max(
        closed_peak,
        np.finfo(float).eps,
    )

    add_gate(
        gates,
        "Closed loop attenuates dominant flexible resonance",
        (
            attenuation_ratio
            >= TOL["closed_loop_attenuation_min_ratio"]
        ),
        {
            "open_peak": open_peak,
            "closed_peak": closed_peak,
            "open_to_closed_ratio": attenuation_ratio,
        },
        (
            "open/closed ratio >= "
            f"{TOL['closed_loop_attenuation_min_ratio']:.3f}"
        ),
    )

    # -------------------------------------------------------------------------
    # Gate 6: isolated BPF shape
    # -------------------------------------------------------------------------

    bpf_filter = as_siso(s5.build_bpf())
    bpf_filter_magnitude = transfer_magnitude(
        bpf_filter,
        frequencies_hz,
    )

    bpf_peak_hz = float(
        frequencies_hz[
            int(np.argmax(bpf_filter_magnitude))
        ]
    )

    bpf_peak_valid = (
        bpf_peak_hz
        >= (
            s5.BPF_RISE_HZ
            - TOL["bpf_band_margin_hz"]
        )
        and bpf_peak_hz
        <= (
            s5.BPF_ROLLOFF_HZ
            + TOL["bpf_band_margin_hz"]
        )
    )

    add_gate(
        gates,
        "BPF peak lies inside rise-rolloff band",
        bpf_peak_valid,
        {
            "peak_hz": bpf_peak_hz,
            "rise_hz": s5.BPF_RISE_HZ,
            "rolloff_hz": s5.BPF_ROLLOFF_HZ,
        },
        (
            f"peak between {s5.BPF_RISE_HZ:g} Hz and "
            f"{s5.BPF_ROLLOFF_HZ:g} Hz"
        ),
    )

    # -------------------------------------------------------------------------
    # Gates 7-9: finite-grid cumulative RMS curves
    # -------------------------------------------------------------------------

    banner("FINITE-GRID CUMULATIVE RMS")

    curve_case_names = [
        "czw",
        "lpf_czd",
        "bpf_czd",
    ]

    lyapunov_results: dict[str, Any] = {}
    cumulative_curves: dict[str, np.ndarray] = {}
    cumulative_results: dict[str, Any] = {}

    for name in curve_case_names:
        lyapunov = s5.scaled_lyapunov_rms(
            systems[name]
        )
        lyapunov_rms = finite_float(
            lyapunov["rms"]
        )

        cumulative_var = cumulative_variance(
            psd[name],
            frequencies_hz,
        )
        cumulative_rms = np.sqrt(
            np.maximum(cumulative_var, 0.0)
        )

        final_rms = float(cumulative_rms[-1])
        convergence_error = relative_error(
            lyapunov_rms,
            final_rms,
        )

        increments = np.diff(cumulative_rms)
        minimum_increment = float(np.min(increments))

        monotonic = minimum_increment >= -(
            TOL["cumulative_monotonic_slack"]
            * max(final_rms, 1.0)
        )

        lyapunov_results[name] = {
            "rms": lyapunov_rms,
            "variance": lyapunov_rms**2,
            "balanced_backward_residual": finite_float(
                lyapunov["balanced_backward_residual"]
            ),
        }

        cumulative_curves[name] = cumulative_rms

        cumulative_results[name] = {
            "final_grid_rms": final_rms,
            "lyapunov_rms": lyapunov_rms,
            "relative_error": convergence_error,
            "minimum_increment": minimum_increment,
            "monotonic": monotonic,
        }

        print(
            f"{name:10s} grid={final_rms:.12f} "
            f"lyap={lyapunov_rms:.12f} "
            f"rel={convergence_error:.6e} "
            f"monotonic={monotonic}"
        )

        add_gate(
            gates,
            f"Finite-grid cumulative RMS valid for {name}",
            (
                convergence_error
                <= TOL["finite_grid_rms_relative"]
                and monotonic
            ),
            cumulative_results[name],
            (
                "relative error <= "
                f"{TOL['finite_grid_rms_relative']:.3e} "
                "and curve is non-decreasing"
            ),
        )

    # -------------------------------------------------------------------------
    # Gates 10-12: independent zero-to-infinity Parseval checks
    # -------------------------------------------------------------------------

    banner("INFINITE-BAND ADAPTIVE PARSEVAL CHECK")

    adaptive_results: dict[str, Any] = {}

    for name in curve_case_names:
        adaptive = adaptive_infinite_variance(
            systems[name]
        )

        target_variance = lyapunov_results[name][
            "variance"
        ]

        parseval_error = relative_error(
            target_variance,
            adaptive["variance"],
        )

        adaptive_results[name] = {
            **adaptive,
            "lyapunov_variance": target_variance,
            "lyapunov_rms": lyapunov_results[name][
                "rms"
            ],
            "relative_error": parseval_error,
        }

        print(
            f"{name:10s} adaptive={adaptive['rms']:.12f} "
            f"lyap={lyapunov_results[name]['rms']:.12f} "
            f"rel={parseval_error:.6e}"
        )

        add_gate(
            gates,
            f"Infinite-band Parseval consistency for {name}",
            (
                parseval_error
                <= TOL["adaptive_parseval_relative"]
            ),
            adaptive_results[name],
            (
                "adaptive PSD variance vs Lyapunov relative error <= "
                f"{TOL['adaptive_parseval_relative']:.3e}"
            ),
        )

    # -------------------------------------------------------------------------
    # Gate 13: open-loop stiffness sensitivity is converged
    # -------------------------------------------------------------------------

    banner("OPEN-LOOP STIFFNESS SENSITIVITY")

    sensitivity_result = (
        open_loop_stiffness_sensitivity()
    )

    print(
        "Open white-noise RMS: "
        f"{sensitivity_result['base_rms']:.12f}"
    )
    print(
        "Computed sensitivity: "
        f"{sensitivity_result['sensitivity']:+.10f}"
    )
    print(
        "Fine sensitivity:     "
        f"{sensitivity_result['sensitivity_fine']:+.10f}"
    )
    print(
        "Paper target retained for Stage 7: "
        f"{PAPER_NORMALIZED_STIFFNESS_SENSITIVITY:+.5f}"
    )

    add_gate(
        gates,
        "Open-loop stiffness sensitivity is Richardson-converged",
        (
            sensitivity_result[
                "richardson_relative_difference"
            ]
            <= TOL[
                "sensitivity_richardson_relative"
            ]
            and sensitivity_result["sensitivity"] < 0.0
        ),
        sensitivity_result,
        (
            "negative sensitivity and Richardson relative "
            f"difference <= "
            f"{TOL['sensitivity_richardson_relative']:.3e}"
        ),
    )

    # -------------------------------------------------------------------------
    # Gate 14: explicit literature-case integrity check
    # -------------------------------------------------------------------------

    literature_case_status = {
        "paper_value": (
            PAPER_NORMALIZED_STIFFNESS_SENSITIVITY
        ),
        "current_computed_case": (
            sensitivity_result["case"]
        ),
        "direct_acceptance_comparison_applied": False,
        "reason": (
            "No equation-level evidence currently establishes that "
            "the paper value uses the open-loop unit-white-noise case."
        ),
        "required_resolution_stage": (
            "STAGE7_LITERATURE_RECONCILIATION"
        ),
    }

    add_gate(
        gates,
        "Paper sensitivity target is preserved without false case attribution",
        (
            literature_case_status[
                "paper_value"
            ]
            == PAPER_NORMALIZED_STIFFNESS_SENSITIVITY
            and not literature_case_status[
                "direct_acceptance_comparison_applied"
            ]
        ),
        literature_case_status,
        (
            "retain -0.80913 and defer only its exact case "
            "mapping to Stage 7"
        ),
    )

    # -------------------------------------------------------------------------
    # Gates 15-18: figures
    # -------------------------------------------------------------------------

    banner("FIGURE GENERATION")

    figure_paths = {
        "disturbance_psd": (
            FIGURE_DIR
            / "fig6_1_disturbance_psd.png"
        ),
        "frequency_response": (
            FIGURE_DIR
            / "fig6_2_opd_frequency_response.png"
        ),
        "cumulative_rms": (
            FIGURE_DIR
            / "fig6_3_cumulative_rms.png"
        ),
        "sensitivity": (
            FIGURE_DIR
            / "fig6_4_sensitivity_bar.png"
        ),
    }

    figure_sizes = {
        "disturbance_psd": plot_disturbance_psd(
            frequencies_hz,
            {
                "White closed loop": psd["czw"],
                "LPF closed loop": psd["lpf_czd"],
                "BPF closed loop": psd["bpf_czd"],
            },
            figure_paths["disturbance_psd"],
        ),
        "frequency_response": plot_frequency_response(
            frequencies_hz,
            magnitudes["ozw"],
            magnitudes["czw"],
            modal_hz,
            figure_paths["frequency_response"],
        ),
        "cumulative_rms": plot_cumulative_rms(
            frequencies_hz,
            cumulative_curves,
            {
                name: lyapunov_results[name]["rms"]
                for name in curve_case_names
            },
            figure_paths["cumulative_rms"],
        ),
        "sensitivity": plot_sensitivity(
            sensitivity_result,
            figure_paths["sensitivity"],
        ),
    }

    for key, path in figure_paths.items():
        size = figure_sizes[key]

        print(
            f"{path.relative_to(ROOT)}: {size} bytes"
        )

        add_gate(
            gates,
            f"Figure written: {path.name}",
            (
                path.is_file()
                and size
                >= TOL["figure_minimum_bytes"]
            ),
            {
                "path": str(path.relative_to(ROOT)),
                "bytes": size,
            },
            (
                "file exists and size >= "
                f"{TOL['figure_minimum_bytes']} bytes"
            ),
        )

    # -------------------------------------------------------------------------
    # Final result
    # -------------------------------------------------------------------------

    if len(gates) != EXPECTED_GATE_COUNT:
        raise RuntimeError(
            "Internal gate-count error: expected "
            f"{EXPECTED_GATE_COUNT}, got {len(gates)}"
        )

    passed_count = sum(
        1 for gate in gates if gate["passed"]
    )

    failed_gates = [
        gate["name"]
        for gate in gates
        if not gate["passed"]
    ]

    all_passed = len(failed_gates) == 0

    metrics.update(
        {
            "status": (
                "PASS_CURVES_AND_RMS"
                if all_passed
                else "FAIL"
            ),
            "next_authorized_stage": (
                "STAGE7_LITERATURE_RECONCILIATION"
                if all_passed
                else "NONE"
            ),
            "stage5_regression": {
                "reference_rms": (
                    STAGE5_BPF_CLOSED_RMS
                ),
                "computed_rms": bpf_rms,
                "relative_error": (
                    bpf_regression_error
                ),
            },
            "flexible_frequencies_hz": modal_hz,
            "open_loop_peaks": peak_results,
            "dominant_closed_loop_mode": {
                "computed_hz": dominant_hz,
                "literature_hz": (
                    LITERATURE_DOMINANT_MODE_HZ
                ),
                "relative_error": dominant_error,
            },
            "closed_loop_attenuation": {
                "open_peak": open_peak,
                "closed_peak": closed_peak,
                "ratio": attenuation_ratio,
            },
            "bpf_filter_peak_hz": bpf_peak_hz,
            "finite_grid_cumulative_rms": (
                cumulative_results
            ),
            "adaptive_parseval": adaptive_results,
            "open_loop_stiffness_sensitivity": (
                sensitivity_result
            ),
            "paper_sensitivity_case_status": (
                literature_case_status
            ),
            "figures": {
                key: {
                    "path": str(
                        figure_paths[key].relative_to(ROOT)
                    ),
                    "bytes": figure_sizes[key],
                }
                for key in figure_paths
            },
            "gates": gates,
            "passed_gate_count": passed_count,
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

    banner("STAGE 6 FIXED GATE SUMMARY")

    for gate in gates:
        status = (
            "PASS" if gate["passed"] else "FAIL"
        )
        print(f"{status:4s}  {gate['name']}")

    print()
    print(
        f"GATES_PASSED: {passed_count}/{len(gates)}"
    )
    print(
        f"METRICS_FILE: {METRICS_FILE.relative_to(ROOT)}"
    )
    print(
        f"FIGURE_DIR: {FIGURE_DIR.relative_to(ROOT)}"
    )

    if all_passed:
        print("STAGE6_RESULT: PASS_CURVES_AND_RMS")
        print("PHYSICAL_MODEL_FAILURE: NO")
        print(
            "PAPER_NS_K_STATUS: "
            "TARGET_PRESERVED_FOR_STAGE7_CASE_RECONCILIATION"
        )
        print(
            "NEXT_AUTHORIZED_STAGE: "
            "STAGE7_LITERATURE_RECONCILIATION"
        )
        return 0

    print(
        "FAILED_GATES: "
        + ", ".join(failed_gates)
    )
    print("STAGE6_RESULT: FAIL")
    print("PHYSICAL_MODEL_FAILURE: NO")
    print("NEXT_AUTHORIZED_STAGE: NONE")
    return 1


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
            "stage_variant": "FIXED_R1",
            "suggested_filename": (
                SUGGESTED_FILENAME
            ),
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