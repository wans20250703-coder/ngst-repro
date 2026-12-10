# -*- coding: gbk -*-
#!/usr/bin/env python3
"""
NGST 复现项目最终整理版启动入口。

本文件只解决 GitHub Actions 的文件匹配和执行顺序问题，不包含也不修改
任何物理计算、数值、容差、门禁判定或阶段划分。

工作流当前只响应 run_stage*.py，并执行按文件名排序后的最后一个文件。
本文件名 run_stage8_zzfinal.py：

    1. 能匹配 run_stage*.py 的推送触发规则；
    2. 按文件名排序位于 run_stage8_fix.py 之后；
    3. 被工作流选中后，原样执行 run_final.py；
    4. run_final.py 仍是最终整理版的唯一实现文件。

两个文件均应保留：
    run_final.py
    run_stage8_zzfinal.py

本文件必须以 GBK 编码保存。
"""

from __future__ import annotations

import runpy
import traceback
from pathlib import Path


# 仓库根目录，即本启动文件所在目录。
根目录 = Path(__file__).resolve().parent

# 最终整理版主程序。该文件内容保持不变。
整理版文件 = 根目录 / "run_final.py"


def main() -> int:
    """
    检查最终整理版是否存在，然后以主程序方式原样执行。

    run_name="__main__" 可确保 run_final.py 的程序入口正常运行，
    与直接执行 python run_final.py 的行为一致。
    """
    print("=" * 79)
    print("NGST 复现项目：启动最终整理版复跑")
    print("=" * 79)
    print("工作流入口文件：run_stage8_zzfinal.py")
    print("实际执行文件：run_final.py")
    print("整理版代码、数值、容差和门禁逻辑均未修改。")

    if not 整理版文件.is_file():
        raise FileNotFoundError(
            "缺少最终整理版文件：run_final.py"
        )

    # 直接执行现有整理版，不复制、不改写其中任何内容。
    runpy.run_path(
        str(整理版文件),
        run_name="__main__",
    )

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())

    except SystemExit:
        # 保留 run_final.py 的原始退出码和成功/失败结论。
        raise

    except Exception as 异常:
        # 启动入口自身发生异常时保留原始异常首行。
        异常首行 = traceback.format_exception_only(
            type(异常),
            异常,
        )[0].strip().splitlines()[0]

        print("未处理异常")
        traceback.print_exc()
        print("GATES_PASSED: 0/14")
        print("FINAL_RESULT: ERROR")
        print("NEXT_AUTHORIZED_STAGE: NONE")
        print("ERROR_FIRST_LINE: " + 异常首行)
        raise