# NGST 复现工程 — Batch 1（3-DOF 光机基准全链路 · MATLAB R2015a 原生版）

## 1. 运行方式（Windows 11 / MATLAB R2015a）
1. 解压至本地任意英文路径，例如 `D:\ngst_matlab_r2015a\`。
2. 在 MATLAB R2015a 命令行切换至该目录并运行：
   ```matlab
   p01_bench_3dof
   ```
3. 可选运行（需 Symbolic Math Toolbox / Simulink）：
   ```matlab
   addpath(genpath(pwd));
   verify_3dof_symbolic      % 符号闭式推导验证（式 3.10, 5.9, 5.21）
   build_3dof_simulink       % 自动生成论文图 3.1 Simulink 模型 sim_3dof_closed_loop.slx
   ```

## 2. 目录清单
- `p01_bench_3dof.m`：批次一主验收程序（复现 Ch. 2–6 全部 3-DOF 算例、12 项硬性断言与出图）
- `dof3/build_3dof_model.m`：3-DOF 结构、LPF/BPF 扰动、PD+延迟控制（含严格真化选项）及 4 构型装配
- `dof3/verify_3dof_symbolic.m`：MATLAB Symbolic 闭式验证
- `dof3/build_3dof_simulink.m`：Simulink 框图自动生成脚本
- `solvers/solve_lyap_rms.m`：稳态连续 Lyapunov 求解器
- `solvers/solve_freq_psd.m`：Schur 加速 + 共振峰自适应加密频域 PSD 求解器（单边 Hz 标准）
- `solvers/solve_time_ode.m`：带限白噪声精确 ZOH 离散推进时域求解器
- `sensitivity/solve_modal_sensitivity.m`：双 Lyapunov 伴随模态参数灵敏度
- `sensitivity/solve_phys_sensitivity.m`：物理参数 (`k, m`) 与控制增益 (`Kd`) 灵敏度
- `utils/is_octave.m`, `utils/check_conditioning.m`：跨环境兼容与条件数自检工具
