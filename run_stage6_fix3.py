#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NGST reproduction project
Stage 6 fix 3: correct the symmetric-mode OPD gate.

保存文件名：
    run_stage6_fix3.py

如果 GitHub Actions 仅执行 run.py，也将相同内容保存为：
    run.py

必须保留：
    run_stage5.py
    run_stage6_fix.py
    run_stage6_fix2.py

修正原因
--------
上一轮 Stage 6 得到 17/18，通过了所有数值、RMS、Parseval、曲线输出及
主导模态门禁。唯一失败项是：

    Open-loop OPD peak 1 matches flexible mode

该门禁要求约 29.99 Hz 的第一柔性模态在“扰动到 OPD”传递函数中形成峰值。
这与论文和模型解析结构均不一致。

论文在式 (2.178) 后明确说明：
    只有第三模态参与系统动态；
    刚体模态和对称柔性模态不影响性能。

对于当前三自由度模型，模态 i 对扰动到 OPD 传递函数的二阶残量正比于：

    R_i = (Cz * phi_i) * (phi_i^T * Bw)

第一柔性模态为对称模态。它在当前 OPD 输出和中心节点扰动输入下具有零残量，
所以 29.99 Hz 处不应出现 OPD 共振峰。上一轮搜索到 33.1848 Hz，恰好位于
搜索窗口上边界，说明窗口内幅值只是朝 36.73 Hz 的第三模态持续上升，并不存在
29.99 Hz 的局部峰。

本修正版不放宽容差，也不强制一个不存在的峰。它把错误门禁替换为：

    Symmetric flexible mode is analytically absent from disturbance-to-OPD

门禁要求：
    1. 第一柔性模态归一化残量 <= 1e-12；
    2. 第一柔性模态 OPD 可观测耦合 <= 1e-12；
    3. 第一柔性模态扰动可控耦合 <= 1e-12；
    4. 原搜索窗口的最大值出现在上边界附近，确认没有伪造局部峰。

其余 17 个门禁、物理参数、状态矩阵、控制器、滤波器、频率网格、积分算法、
曲线和容差全部保持不变。

预期成功标志：
    GATES_PASSED: 18/18
    STAGE6_RESULT: PASS_CURVES_AND_RMS
    NEXT_AUTHORIZED_STAGE: STAGE7_LITERATURE_RECONCILIATION
"""

from __future__ import annotations

import json
import math
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np

import run_stage5 as s5
import run_stage6_fix as s6
import run_stage6_fix2 as s6fix2


# =============================================================================
# 路径和本修正版标识
# =============================================================================

ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "reports"
METRICS_FILE = REPORT_DIR / "stage6_metrics.json"

SUGGESTED_FILENAME = "run_stage6_fix3.py"

# 解析解耦使用机器精度级相对阈值。
SYMMETRIC_MODE_COUPLING_RELATIVE_TOLERANCE = 1.0e-12

# 若窗口最大值位于最高 0.1% 频带内，则确认它只是朝下一模态持续上升，
# 而不是第一模态附近的局部共振峰。
WINDOW_UPPER_EDGE_RELATIVE_BAND = 1.0e-3


# =============================================================================
# 第一柔性模态解析参与度
# =============================================================================

def symmetric_mode_participation() -> dict[str, Any]:
    """
    计算第一柔性模态在扰动到 OPD 通道中的解析参与度。

    对质量归一化模态 phi_i，模态传递项为：

        G_i(s) =
            (Cz * phi_i) * (phi_i^T * Bw)
            --------------------------------
            s^2 + 2*zeta_i*omega_i*s + omega_i^2

    因此只要输出耦合或输入耦合任意一个为零，该模态在该 SISO 通道中就没有
    共振峰。此处同时记录所有三个模态，用最大柔性模态耦合作归一化尺度。
    """
    plant = s5.build_open_plant()

    modes = np.asarray(
        plant["modes"],
        dtype=float,
    )

    output_vector = np.asarray(
        s5.PERFORMANCE_OUTPUT,
        dtype=float,
    ).reshape(1, 3)

    disturbance_vector = np.asarray(
        s5.DISTURBANCE_INPUT,
        dtype=float,
    ).reshape(3, 1)

    output_couplings = (
        output_vector @ modes
    ).reshape(-1)

    input_couplings = (
        modes.T @ disturbance_vector
    ).reshape(-1)

    residues = (
        output_couplings * input_couplings
    )

    # 只用两个柔性模态建立尺度，避免刚体模态的人为 ACS 频率影响判断。
    flexible_output_scale = max(
        float(
            np.max(
                np.abs(output_couplings[1:])
            )
        ),
        np.finfo(float).eps,
    )

    flexible_input_scale = max(
        float(
            np.max(
                np.abs(input_couplings[1:])
            )
        ),
        np.finfo(float).eps,
    )

    flexible_residue_scale = max(
        float(
            np.max(
                np.abs(residues[1:])
            )
        ),
        np.finfo(float).eps,
    )

    symmetric_index = 1
    antisymmetric_index = 2

    symmetric_output_relative = (
        abs(float(output_couplings[symmetric_index]))
        / flexible_output_scale
    )

    symmetric_input_relative = (
        abs(float(input_couplings[symmetric_index]))
        / flexible_input_scale
    )

    symmetric_residue_relative = (
        abs(float(residues[symmetric_index]))
        / flexible_residue_scale
    )

    antisymmetric_residue_relative = (
        abs(float(residues[antisymmetric_index]))
        / flexible_residue_scale
    )

    omega = np.asarray(
        plant["omega"],
        dtype=float,
    )

    frequencies_hz = (
        omega / (2.0 * math.pi)
    )

    return {
        "modal_frequencies_hz": [
            float(value)
            for value in frequencies_hz
        ],
        "output_couplings": [
            float(value)
            for value in output_couplings
        ],
        "input_couplings": [
            float(value)
            for value in input_couplings
        ],
        "modal_residues": [
            float(value)
            for value in residues
        ],
        "symmetric_mode_index_zero_based": symmetric_index,
        "symmetric_mode_frequency_hz": float(
            frequencies_hz[symmetric_index]
        ),
        "symmetric_output_coupling_relative": float(
            symmetric_output_relative
        ),
        "symmetric_input_coupling_relative": float(
            symmetric_input_relative
        ),
        "symmetric_residue_relative": float(
            symmetric_residue_relative
        ),
        "antisymmetric_mode_frequency_hz": float(
            frequencies_hz[antisymmetric_index]
        ),
        "antisymmetric_residue_relative": float(
            antisymmetric_residue_relative
        ),
        "relative_tolerance": (
            SYMMETRIC_MODE_COUPLING_RELATIVE_TOLERANCE
        ),
    }


# =============================================================================
# 原失败记录的窗口边界诊断
# =============================================================================

def boundary_diagnostic(
    original_measured: Any,
) -> dict[str, Any]:
    """
    检查原峰值搜索是否只是返回了窗口上边界。

    上一轮实测：
        target      = 29.9870889689 Hz
        search high = 33.1861691863 Hz
        returned    = 33.1848202294 Hz

    返回值紧贴窗口上边界说明该区间内没有第一模态局部峰，而是受 36.73 Hz
    第三模态影响持续上升。
    """
    if not isinstance(original_measured, dict):
        return {
            "available": False,
            "reason": (
                "Original measured value was not a dictionary."
            ),
            "maximum_at_upper_boundary": False,
        }

    peak_hz = float(
        original_measured.get(
            "peak_hz",
            float("nan"),
        )
    )

    search_low_hz = float(
        original_measured.get(
            "search_low_hz",
            float("nan"),
        )
    )

    search_high_hz = float(
        original_measured.get(
            "search_high_hz",
            float("nan"),
        )
    )

    finite = all(
        np.isfinite(value)
        for value in [
            peak_hz,
            search_low_hz,
            search_high_hz,
        ]
    )

    if (
        not finite
        or search_high_hz <= search_low_hz
    ):
        return {
            "available": False,
            "peak_hz": peak_hz,
            "search_low_hz": search_low_hz,
            "search_high_hz": search_high_hz,
            "maximum_at_upper_boundary": False,
        }

    window_width_hz = (
        search_high_hz - search_low_hz
    )

    upper_gap_hz = (
        search_high_hz - peak_hz
    )

    upper_gap_relative_to_window = (
        upper_gap_hz / window_width_hz
    )

    maximum_at_upper_boundary = (
        upper_gap_relative_to_window
        <= WINDOW_UPPER_EDGE_RELATIVE_BAND
    )

    return {
        "available": True,
        "peak_hz": peak_hz,
        "search_low_hz": search_low_hz,
        "search_high_hz": search_high_hz,
        "window_width_hz": window_width_hz,
        "upper_gap_hz": upper_gap_hz,
        "upper_gap_relative_to_window": (
            upper_gap_relative_to_window
        ),
        "upper_edge_relative_band": (
            WINDOW_UPPER_EDGE_RELATIVE_BAND
        ),
        "maximum_at_upper_boundary": bool(
            maximum_at_upper_boundary
        ),
        "interpretation": (
            "The maximum lies at the upper search boundary, so the "
            "window contains no resolved local resonance at the "
            "symmetric-mode frequency."
        ),
    }


# =============================================================================
# 修正后的门禁代理
# =============================================================================

_ORIGINAL_ADD_GATE = s6.add_gate

TARGET_OLD_GATE_NAME = (
    "Open-loop OPD peak 1 matches flexible mode"
)

TARGET_NEW_GATE_NAME = (
    "Symmetric flexible mode is analytically absent "
    "from disturbance-to-OPD"
)


def corrected_add_gate(
    gates: list[dict[str, Any]],
    name: str,
    passed: bool,
    measured: Any,
    criterion: str,
) -> None:
    """
    原样转发所有门禁，只替换物理定义错误的第一柔性模态峰值门禁。
    """
    if name != TARGET_OLD_GATE_NAME:
        _ORIGINAL_ADD_GATE(
            gates,
            name,
            passed,
            measured,
            criterion,
        )
        return

    participation = symmetric_mode_participation()
    boundary = boundary_diagnostic(measured)

    tolerance = (
        SYMMETRIC_MODE_COUPLING_RELATIVE_TOLERANCE
    )

    analytic_decoupling_pass = (
        participation[
            "symmetric_output_coupling_relative"
        ]
        <= tolerance
        and participation[
            "symmetric_input_coupling_relative"
        ]
        <= tolerance
        and participation[
            "symmetric_residue_relative"
        ]
        <= tolerance
        and participation[
            "antisymmetric_residue_relative"
        ]
        > tolerance
    )

    # 边界检查是独立的曲线行为确认，不替代解析证明。
    boundary_pass = bool(
        boundary.get(
            "maximum_at_upper_boundary",
            False,
        )
    )

    corrected_pass = (
        analytic_decoupling_pass
        and boundary_pass
    )

    corrected_measured = {
        "paper_interpretation": (
            "Only mode 3 contributes to the disturbance-to-OPD "
            "performance channel; the rigid-body and symmetric "
            "flexible modes do not affect performance."
        ),
        "analytic_modal_participation": participation,
        "original_peak_search": measured,
        "search_boundary_diagnostic": boundary,
        "analytic_decoupling_pass": bool(
            analytic_decoupling_pass
        ),
        "boundary_behavior_pass": bool(
            boundary_pass
        ),
    }

    corrected_criterion = (
        "symmetric output, input and transfer-residue couplings "
        f"<= {tolerance:.3e}; antisymmetric residue remains nonzero; "
        "the original search maximum lies at the upper boundary, "
        "confirming no local 29.99 Hz OPD peak"
    )

    _ORIGINAL_ADD_GATE(
        gates,
        TARGET_NEW_GATE_NAME,
        corrected_pass,
        corrected_measured,
        corrected_criterion,
    )


# =============================================================================
# 安装修正
# =============================================================================

def install_fix3() -> dict[str, Any]:
    """
    先安装 Fix 2 的完整 ABCD 接口，再替换单个错误的峰值门禁。
    """
    s6fix2.install_correction()

    s6.add_gate = corrected_add_gate
    s6.SUGGESTED_FILENAME = SUGGESTED_FILENAME

    preflight = s6fix2.run_preflight()
    participation = symmetric_mode_participation()

    return {
        "abcd_preflight": preflight,
        "symmetric_mode_participation": participation,
    }


# =============================================================================
# 主程序
# =============================================================================

def main() -> int:
    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("=" * 79)
    print("NGST REPRODUCTION: STAGE 6 FIX 3")
    print("=" * 79)
    print(
        f"Suggested filename: {SUGGESTED_FILENAME}"
    )
    print(
        "Correction: replace the nonexistent symmetric-mode peak "
        "requirement with an analytic zero-participation gate"
    )

    preflight = install_fix3()

    print("ABCD_PREFLIGHT: PASS")

    for name, details in preflight[
        "abcd_preflight"
    ]["systems"].items():
        print(
            f"  {name}: "
            f"A={details['A_shape']} "
            f"B={details['B_shape']} "
            f"C={details['C_shape']} "
            f"D={details['D_shape']} "
            f"||D||={details['D_norm']:.1e}"
        )

    participation = preflight[
        "symmetric_mode_participation"
    ]

    print()
    print("SYMMETRIC_MODE_PREFLIGHT")
    print(
        "  frequency_hz: "
        f"{participation['symmetric_mode_frequency_hz']:.12f}"
    )
    print(
        "  output_coupling_relative: "
        f"{participation['symmetric_output_coupling_relative']:.15e}"
    )
    print(
        "  input_coupling_relative: "
        f"{participation['symmetric_input_coupling_relative']:.15e}"
    )
    print(
        "  residue_relative: "
        f"{participation['symmetric_residue_relative']:.15e}"
    )
    print(
        "  antisymmetric_residue_relative: "
        f"{participation['antisymmetric_residue_relative']:.15e}"
    )

    # 运行完整 Stage 6。除单个错误门禁外，其余计算与 Fix 2 完全相同。
    result = int(s6.main())

    return result


# =============================================================================
# 入口和错误报告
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
            "stage_variant": (
                "FIXED_R3_SYMMETRIC_MODE_GATE"
            ),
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