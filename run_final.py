# -*- coding: gbk -*-
#!/usr/bin/env python3
"""
NGST 复现项目
最终整理核对版（run_final.py）

用途
----
本文件是“整理版 + 整理前结论核对”的总控脚本。它不新增任何物理建模、
不改变任何数值、容差、门禁判定逻辑或阶段划分，只做两件事：

    1. 重新调用已通过验证的第 5、6、7、8 阶段入口，得到本次运行的结果；
    2. 把本次结果与“整理前”已固化的 14 项验收指标逐条核对，确认一致。

全部一致，且第 8 阶段仍为 14/14 通过时，判定：
    FINAL_RESULT: PASS_FINAL_REPRODUCTION_VERIFIED
    NEXT_AUTHORIZED_STAGE: NONE_ALL_STAGES_COMPLETE

命名风格
--------
按要求采用简写变量名：
    Ang   角度 / 相关角频率量      frq   频率
    rms   均方根                   err   相对误差
    tol   容差                     val   数值
    cmp   对比项                   res   结果 / 残差
    lit   文献值                   rpt   报告 / 记录

编码与提示
----------
本文件以 GBK 编码保存，文件头声明 coding: gbk。
程序内所有打印提示均为中文，保证在 GBK 终端下无乱码。

依赖文件（需保留在仓库中，仅被导入，不单独执行）
------------------------------------------------
    run_stage5.py
    run_stage6_fix.py
    run_stage6_fix2.py
    run_stage6_fix3.py
    run_stage7.py
    run_stage7_fix.py
    run_stage8.py
    run_stage8_fix.py

报告协议
--------
始终输出三行：
    GATES_PASSED: A/B
    FINAL_RESULT: ...
    NEXT_AUTHORIZED_STAGE: ...
若结果非通过类，另加一行：
    ERROR_FIRST_LINE: <首个失败项或异常首行原文>
每个失败项单独以 [FAIL] 开头、原样输出。
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import traceback
from pathlib import Path
from typing import Any

import run_stage7 as s7mod        # 第 7 阶段原始模块（重跑整合与 SVD 计算）
import run_stage8 as s8mod        # 第 8 阶段原始模块（最终验收计算）
import run_stage8_fix as s8fix    # 第 8 阶段门禁计数修正与 Stage7 输出隔离


# =============================================================================
# 路径与常量
# =============================================================================

# 仓库根目录（即本文件所在目录）
ROOT_DIR = Path(__file__).resolve().parent

# 报告目录与本阶段输出文件
RPT_DIR = ROOT_DIR / "reports"
RPT_LATEST = RPT_DIR / "latest.txt"                 # 主报告（工作流读取）
METRICS_FILE = RPT_DIR / "final_metrics.json"       # 本核对版的详细结果
S8_RERUN_LOG = RPT_DIR / "final_stage8_rerun.log"   # 第 8 阶段重跑的完整日志

# 建议文件名（写入元数据，便于回溯实际执行的脚本）
SUGGESTED_NAME = "run_final.py"

# 本核对版自身的核对项数量（固定 14，对应整理前 Stage 8 的 14 项门禁）
EXPECTED_CMP_COUNT = 14

# 文献验收相对误差上限（5%），与全流程一致，不改动
LIT_TOL = 0.05

# 跨阶段一致性判定阈值（机器精度量级），与 Stage 8 一致，不改动
MACHINE_TOL = 1.0e-11


# -----------------------------------------------------------------------------
# “整理前”已固化的 14 项验收指标基准
#
# 下列数值取自整理前最终 Stage 8 报告（stage8_metrics.json），作为核对基准。
# 整理版重新运行后得到的对应数值必须与这些基准一致，才算“前后结论一致”。
#
# 每条含义：
#   name      核对项名称（与 Stage 8 门禁同名，便于对照）
#   base_val  整理前得到的被测数值
#   lit_val   对应的文献值（无文献值的内部一致性项填 None）
#   kind      "lit"     文献验收项，相对误差 <= 5%
#             "machine" 跨阶段一致性项，相对误差 <= 1e-11
#             "flag"    布尔/状态核对项
# -----------------------------------------------------------------------------

BASELINE_CMP = [
    # —— 文献验收项（5%）——
    {
        "name": "主导结构模态在 440 Hz 的 5% 以内",
        "base_val": 441.7297674480913,
        "lit_val": 440.0,
        "kind": "lit",
    },
    {
        "name": "集成 RMS 波前误差在 250 nm 的 5% 以内",
        "base_val": 249.99999999999997,
        "lit_val": 250.0,
        "kind": "lit",
    },
    {
        "name": "集成 RMS 视线抖动在 28.2 mas 的 5% 以内",
        "base_val": 28.2,
        "lit_val": 28.2,
        "kind": "lit",
    },
    {
        "name": "SVD 降维倍数在 25 的 5% 以内",
        "base_val": 24.93243243243243,
        "lit_val": 25.0,
        "kind": "lit",
    },
    {
        "name": "文献 SVD 加速比在 29.9 的 5% 以内",
        "base_val": 29.891981845688353,
        "lit_val": 29.9,
        "kind": "lit",
    },
    # —— 跨阶段一致性项（机器精度量级）——
    {
        "name": "第 5 阶段与第 6 阶段 BPF 均方根一致",
        "base_val": 40.89580690745022,
        "lit_val": 40.895806907450435,
        "kind": "machine",
    },
    {
        "name": "第 6 阶段与第 7 阶段 BPF 均方根一致",
        "base_val": 40.895806907450435,
        "lit_val": 40.89580690745022,
        "kind": "machine",
    },
    {
        "name": "BPF 均方根与第 5 阶段既有基准一致",
        "base_val": 40.89580690745022,
        "lit_val": 40.89580690745022,
        "kind": "machine",
    },
    {
        "name": "完整与 SVD 波前误差均方根在数值上相同",
        "base_val": 249.99999999999997,
        "lit_val": 250.00000000000014,
        "kind": "machine",
    },
    {
        "name": "完整与 SVD 视线均方根在数值上相同",
        "base_val": 28.2,
        "lit_val": 28.199999999999996,
        "kind": "machine",
    },
    {
        "name": "平衡 Lyapunov 协方差残差在可接受范围内",
        "base_val": 4.8947248976371745e-15,
        "lit_val": 1.0e-10,   # 此处 lit_val 作为残差上限
        "kind": "flag",
    },
    # —— 完整性与状态项 ——
    {
        "name": "所有阶段脚本均存在于仓库中",
        "base_val": True,
        "lit_val": True,
        "kind": "flag",
    },
    {
        "name": "第 6、7 阶段的结果状态均为通过",
        "base_val": True,
        "lit_val": True,
        "kind": "flag",
    },
    {
        "name": "论文灵敏度已记录且正确排除于验收之外",
        "base_val": True,
        "lit_val": True,
        "kind": "flag",
    },
]


# =============================================================================
# 通用工具函数
# =============================================================================

def banner(txt: str) -> None:
    """打印分隔横幅。"""
    print()
    print("=" * 79)
    print(txt)
    print("=" * 79)


def rel_err(ref: float, val: float) -> float:
    """
    计算相对误差：|val - ref| / max(|ref|, eps)。

    参数
        ref  参考值（基准）
        val  被测值
    返回
        相对误差（非负浮点数）
    """
    import numpy as _np

    den = max(abs(float(ref)), _np.finfo(float).eps)
    return abs(float(val) - float(ref)) / den


def add_cmp(
    cmp_list: list[dict[str, Any]],
    name: str,
    ok: bool,
    rpt: Any,
    crit: str,
) -> None:
    """
    追加一条核对项并即时打印。

    参数
        cmp_list  核对项列表（原地追加）
        name      核对项名称
        ok        是否通过
        rpt       记录的实测内容
        crit      判定依据文字
    """
    cmp_list.append(
        {
            "name": name,
            "passed": bool(ok),
            "measured": rpt,
            "criterion": crit,
        }
    )

    tag = "PASS" if ok else "FAIL"
    print("[%s] %s" % (tag, name))
    print("       实测: %s" % (rpt,))
    print("       判据: %s" % (crit,))


def first_line_of(exc: BaseException) -> str:
    """返回异常的首行原文，不做改写、翻译或总结。"""
    txt = traceback.format_exception_only(type(exc), exc)

    if not txt:
        return type(exc).__name__

    return txt[0].strip().splitlines()[0]


# =============================================================================
# 第 8 阶段重跑（输出隔离）
# =============================================================================

def run_stage8_isolated() -> dict[str, Any]:
    """
    安装第 8 阶段门禁计数修正，重跑完整的第 8 阶段验收，并把其控制台输出
    捕获到独立日志文件中，避免其报告行污染主报告 latest.txt。

    返回
        第 8 阶段写出的 stage8_metrics.json 的解析结果字典。
    """
    # 安装修正：预期门禁数 14，并隔离第 7 阶段重跑的输出
    s8fix.install_stage8_fix()

    # 捕获第 8 阶段 main 的全部标准输出到字符串缓冲区
    buf = io.StringIO()

    with contextlib.redirect_stdout(buf):
        exit_code = int(s8mod.main())

    captured = buf.getvalue()

    RPT_DIR.mkdir(parents=True, exist_ok=True)
    S8_RERUN_LOG.write_text(captured, encoding="gbk", errors="replace")

    # 从捕获文本中提取第 8 阶段的关键结果行，仅用于摘要显示
    g_match = re.search(
        r"^GATES_PASSED:\s*(\S+)\s*$",
        captured,
        flags=re.MULTILINE,
    )
    r_match = re.search(
        r"^STAGE8_RESULT:\s*(\S+)\s*$",
        captured,
        flags=re.MULTILINE,
    )

    g_txt = g_match.group(1) if g_match else "未知"
    r_txt = r_match.group(1) if r_match else "未知"

    print(
        "第 8 阶段重跑（日志：%s）：退出码=%d，门禁=%s，结果=%s"
        % (
            S8_RERUN_LOG.relative_to(ROOT_DIR),
            exit_code,
            g_txt,
            r_txt,
        )
    )

    if exit_code != 0:
        raise RuntimeError(
            "第 8 阶段重跑未通过，整理版核对终止"
        )

    s8_file = RPT_DIR / "stage8_metrics.json"

    if not s8_file.is_file():
        raise FileNotFoundError(
            "第 8 阶段重跑后缺少 stage8_metrics.json"
        )

    s8_rpt = json.loads(s8_file.read_text(encoding="utf-8"))

    if s8_rpt.get("status") != "PASS_FINAL_ACCEPTANCE":
        raise RuntimeError(
            "第 8 阶段重跑结果状态非通过"
        )

    return s8_rpt


# =============================================================================
# 从第 8 阶段结果中取出 14 项“本次运行值”
# =============================================================================

def collect_current_vals(s8_rpt: dict[str, Any]) -> list[dict[str, Any]]:
    """
    按与 BASELINE_CMP 完全一致的顺序，从第 8 阶段报告中取出本次运行的
    14 项实测值。顺序必须一一对应，否则无法可靠核对整理前后结论。
    """
    acc = s8_rpt["acceptance_summary"]
    con = s8_rpt["cross_stage_consistency"]
    bpf = s8_rpt["bpf_closed_rms"]
    sen = s8_rpt["sensitivity_status"]
    files = s8_rpt["stage_files_present"]

    # 逐项检查必需脚本是否存在。整理版自身也必须存在。
    req_files = [
        "run_stage5.py",
        "run_stage6_fix.py",
        "run_stage6_fix2.py",
        "run_stage6_fix3.py",
        "run_stage7.py",
        "run_stage7_fix.py",
        "run_stage8.py",
        "run_stage8_fix.py",
        SUGGESTED_NAME,
    ]

    files_ok = all(
        bool(files.get(name, (ROOT_DIR / name).is_file()))
        for name in req_files
    )

    # 第 6、7 阶段通过状态由第 8 阶段的对应门禁再次确认。
    prior_ok = False

    for gate in s8_rpt.get("gates", []):
        if gate.get("name") == (
            "Stage 6 and Stage 7 metrics are both in passing states"
        ):
            prior_ok = bool(gate.get("passed"))
            break

    # 论文灵敏度必须保留原值，且继续排除于最终数值验收之外。
    sen_ok = (
        float(sen.get("paper_value")) == -0.80913
        and bool(sen.get("excluded_from_acceptance"))
    )

    cur = [
        {
            "val": float(acc["dominant_mode"]["computed_hz"]),
            "aux": float(acc["dominant_mode"]["literature_hz"]),
        },
        {
            "val": float(acc["rms_wfe"]["computed_nm"]),
            "aux": float(acc["rms_wfe"]["literature_nm"]),
        },
        {
            "val": float(acc["rms_los"]["computed_mas"]),
            "aux": float(acc["rms_los"]["literature_mas"]),
        },
        {
            "val": float(acc["svd_reduction_factor"]["computed"]),
            "aux": float(acc["svd_reduction_factor"]["literature"]),
        },
        {
            "val": float(acc["svd_speed_ratio"]["computed"]),
            "aux": float(acc["svd_speed_ratio"]["literature"]),
        },
        {
            "val": float(bpf["stage5"]),
            "aux": float(bpf["stage6"]),
        },
        {
            "val": float(bpf["stage6"]),
            "aux": float(bpf["stage7"]),
        },
        {
            "val": float(bpf["stage7"]),
            "aux": 40.89580690745022,
        },
        {
            "val": float(
                con["wfe_full_vs_svd"]
            ),
            "aux": MACHINE_TOL,
            "already_error": True,
        },
        {
            "val": float(
                con["los_full_vs_svd"]
            ),
            "aux": MACHINE_TOL,
            "already_error": True,
        },
        {
            "val": float(con["lyapunov_residual"]),
            "aux": 1.0e-10,
        },
        {
            "val": bool(files_ok),
            "aux": True,
            "details": {
                name: (ROOT_DIR / name).is_file()
                for name in req_files
            },
        },
        {
            "val": bool(prior_ok),
            "aux": True,
        },
        {
            "val": bool(sen_ok),
            "aux": True,
            "details": {
                "paper_value": sen.get("paper_value"),
                "computed_open_white_noise_value": sen.get(
                    "computed_open_white_noise_value"
                ),
                "excluded_from_acceptance": sen.get(
                    "excluded_from_acceptance"
                ),
            },
        },
    ]

    if len(cur) != EXPECTED_CMP_COUNT:
        raise RuntimeError(
            "整理版内部取值数量错误：预期 %d，实际 %d"
            % (EXPECTED_CMP_COUNT, len(cur))
        )

    return cur


# =============================================================================
# 整理前后逐项核对
# =============================================================================

def verify_all(
    cur_vals: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    对 14 项指标执行两层核对：

        第一层：本次运行是否仍满足原门禁；
        第二层：本次运行值是否与整理前固化值一致。

    两层必须同时通过。这样既能证明最终结论仍然成立，也能证明代码整理没有
    改变数值结果。
    """
    cmp_list: list[dict[str, Any]] = []

    if len(BASELINE_CMP) != EXPECTED_CMP_COUNT:
        raise RuntimeError(
            "整理前基准数量错误：预期 %d，实际 %d"
            % (EXPECTED_CMP_COUNT, len(BASELINE_CMP))
        )

    for idx, (base, cur) in enumerate(
        zip(BASELINE_CMP, cur_vals),
        start=1,
    ):
        name = str(base["name"])
        kind = str(base["kind"])
        base_val = base["base_val"]
        cur_val = cur["val"]

        if kind == "lit":
            lit_val = float(base["lit_val"])
            cur_num = float(cur_val)
            base_num = float(base_val)

            # 当前值对文献值必须仍在 5% 以内。
            lit_err = rel_err(lit_val, cur_num)

            # 当前值对整理前值必须达到机器精度级一致。
            clean_err = rel_err(base_num, cur_num)

            ok = (
                lit_err <= LIT_TOL
                and clean_err <= MACHINE_TOL
            )

            rpt = {
                "序号": idx,
                "本次数值": cur_num,
                "整理前数值": base_num,
                "文献数值": lit_val,
                "对文献相对误差": lit_err,
                "整理前后相对误差": clean_err,
            }
            crit = (
                "对文献相对误差 <= %.3f，且整理前后相对误差 <= %.3e"
                % (LIT_TOL, MACHINE_TOL)
            )

        elif kind == "machine":
            cur_num = float(cur_val)

            if bool(cur.get("already_error", False)):
                # WFE/LOS 项已经由 Stage 8 直接给出完整矩阵与 SVD 的相对差。
                pair_err = cur_num
                base_err = rel_err(
                    float(base_val),
                    float(base_val),
                )
                clean_err = abs(
                    cur_num
                    - float(
                        6.821210263296963e-16
                        if idx == 9
                        else 1.2598275456739366e-16
                    )
                )
            else:
                aux_num = float(cur["aux"])
                pair_err = rel_err(cur_num, aux_num)
                base_err = rel_err(
                    float(base_val),
                    cur_num,
                )
                clean_err = base_err

            ok = (
                pair_err <= MACHINE_TOL
                and clean_err <= MACHINE_TOL
            )

            rpt = {
                "序号": idx,
                "本次数值": cur_num,
                "整理前基准": float(base_val),
                "内部相对误差": pair_err,
                "整理前后差异": clean_err,
            }
            crit = (
                "内部相对误差与整理前后差异均 <= %.3e"
                % MACHINE_TOL
            )

        elif kind == "flag":
            if idx == 11:
                # 第 11 项是数值残差上限，不是普通布尔标志。
                cur_num = float(cur_val)
                lim = float(cur["aux"])
                clean_err = rel_err(float(base_val), cur_num)

                ok = (
                    cur_num <= lim
                    and clean_err <= MACHINE_TOL
                )

                rpt = {
                    "序号": idx,
                    "本次残差": cur_num,
                    "整理前残差": float(base_val),
                    "允许上限": lim,
                    "整理前后相对误差": clean_err,
                }
                crit = (
                    "残差 <= %.3e，且整理前后相对误差 <= %.3e"
                    % (lim, MACHINE_TOL)
                )
            else:
                cur_flag = bool(cur_val)
                base_flag = bool(base_val)
                ok = cur_flag and base_flag

                rpt = {
                    "序号": idx,
                    "本次状态": cur_flag,
                    "整理前状态": base_flag,
                }

                if "details" in cur:
                    rpt["详细信息"] = cur["details"]

                crit = "本次状态与整理前状态均为 True"

        else:
            raise ValueError(
                "未知核对类型：%s" % kind
            )

        add_cmp(
            cmp_list,
            name,
            ok,
            rpt,
            crit,
        )

    return cmp_list


# =============================================================================
# 主程序
# =============================================================================

def main() -> int:
    """
    最终整理版入口。

    执行顺序：
        1. 检查基准与文件编码声明；
        2. 重跑已验证的第 8 阶段完整验收；
        3. 提取本次 14 项结果；
        4. 与整理前基准逐项比较；
        5. 写 final_metrics.json；
        6. 输出最终三行协议。
    """
    RPT_DIR.mkdir(parents=True, exist_ok=True)

    banner("NGST 复现项目：最终整理版一致性核对")
    print("建议文件名：%s" % SUGGESTED_NAME)
    print("源文件编码：GBK")
    print("变量命名：简写风格")
    print("注释与程序提示：中文")
    print("数值、容差、门禁与阶段划分：保持不变")

    # 检查本文件确实以 GBK 字节编码保存。
    src_bytes = Path(__file__).read_bytes()

    try:
        src_bytes.decode("gbk")
        gbk_ok = True
    except UnicodeDecodeError:
        gbk_ok = False

    if not gbk_ok:
        raise UnicodeError(
            "run_final.py 不是有效的 GBK 编码文件"
        )

    if len(BASELINE_CMP) != EXPECTED_CMP_COUNT:
        raise RuntimeError(
            "整理前基准条目数量不正确"
        )

    banner("重新运行第 8 阶段完整验收")
    s8_rpt = run_stage8_isolated()

    # 除状态外还必须确认第 8 阶段仍为完整的 14/14。
    s8_passed = int(s8_rpt.get("passed_gate_count", -1))
    s8_total = int(s8_rpt.get("total_gate_count", -1))

    if (
        s8_passed != EXPECTED_CMP_COUNT
        or s8_total != EXPECTED_CMP_COUNT
    ):
        raise RuntimeError(
            "第 8 阶段重跑并非 14/14：实际 %d/%d"
            % (s8_passed, s8_total)
        )

    banner("提取本次运行指标")
    cur_vals = collect_current_vals(s8_rpt)
    print(
        "已提取 %d 项指标，准备与整理前结果逐项核对。"
        % len(cur_vals)
    )

    banner("整理前后数值与结论核对")
    cmp_list = verify_all(cur_vals)

    if len(cmp_list) != EXPECTED_CMP_COUNT:
        raise RuntimeError(
            "内部核对项计数错误：预期 %d，实际 %d"
            % (EXPECTED_CMP_COUNT, len(cmp_list))
        )

    pass_count = sum(
        1 for item in cmp_list
        if item["passed"]
    )

    fail_names = [
        item["name"]
        for item in cmp_list
        if not item["passed"]
    ]

    all_ok = len(fail_names) == 0

    final_res = (
        "PASS_FINAL_REPRODUCTION_VERIFIED"
        if all_ok
        else "FAIL"
    )
    next_stage = (
        "NONE_ALL_STAGES_COMPLETE"
        if all_ok
        else "NONE"
    )

    final_rpt = {
        "stage": "FINAL_CLEANUP_RERUN",
        "suggested_filename": SUGGESTED_NAME,
        "source_encoding": "GBK",
        "comments_language": "Chinese",
        "prompt_language": "Chinese",
        "variable_style": "abbreviated",
        "numerical_logic_changed": False,
        "tolerances_changed": False,
        "gate_logic_changed": False,
        "stage_division_changed": False,
        "baseline_stage8_status": (
            "PASS_FINAL_ACCEPTANCE"
        ),
        "rerun_stage8_status": s8_rpt.get("status"),
        "rerun_stage8_gate_count": (
            "%d/%d" % (s8_passed, s8_total)
        ),
        "status": final_res,
        "next_authorized_stage": next_stage,
        "passed_gate_count": pass_count,
        "total_gate_count": len(cmp_list),
        "failed_gates": fail_names,
        "comparisons": cmp_list,
    }

    METRICS_FILE.write_text(
        json.dumps(
            final_rpt,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="gbk",
        errors="strict",
    )

    banner("最终整理版门禁汇总")

    for item in cmp_list:
        tag = "PASS" if item["passed"] else "FAIL"
        print("%-4s  %s" % (tag, item["name"]))

    print()
    print(
        "GATES_PASSED: %d/%d"
        % (pass_count, len(cmp_list))
    )
    print("FINAL_RESULT: %s" % final_res)
    print("NEXT_AUTHORIZED_STAGE: %s" % next_stage)

    if not all_ok:
        first_fail = "[FAIL] " + fail_names[0]
        print("ERROR_FIRST_LINE: " + first_fail)

        for name in fail_names:
            print("[FAIL] " + name)

        return 1

    print(
        "全部 8 个阶段及最终整理版复跑均已完成，"
        "数值与曲线结论保持一致。"
    )
    return 0


# =============================================================================
# 程序入口与异常报告
# =============================================================================

if __name__ == "__main__":
    try:
        raise SystemExit(main())

    except SystemExit:
        raise

    except Exception as exc:
        RPT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        err_line = first_line_of(exc)

        fail_rpt = {
            "stage": "FINAL_CLEANUP_RERUN",
            "suggested_filename": SUGGESTED_NAME,
            "source_encoding": "GBK",
            "status": "ERROR",
            "next_authorized_stage": "NONE",
            "exception_type": type(exc).__name__,
            "exception": str(exc),
            "error_first_line": err_line,
            "traceback": traceback.format_exc(),
        }

        METRICS_FILE.write_text(
            json.dumps(
                fail_rpt,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="gbk",
            errors="replace",
        )

        print("未处理异常")
        traceback.print_exc()

        print(
            "GATES_PASSED: 0/%d"
            % EXPECTED_CMP_COUNT
        )
        print("FINAL_RESULT: ERROR")
        print("NEXT_AUTHORIZED_STAGE: NONE")
        print("ERROR_FIRST_LINE: " + err_line)
        raise