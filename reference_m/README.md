# NGST 集成建模与动力学仿真全文复现工程（MATLAB R2015a 终版）

本工程完整复现 Olivier L. de Weck & David W. Miller（MIT Space Systems Laboratory Report SSL#5-99, June 1999）221 页硕士论文《Integrated Modeling and Dynamics Simulation for the Next Generation Space Telescope》的全部核心仿真内容，严格遵循 **MATLAB R2015a** 语法规范，并在 GNU Octave 7.3.0 下通过全部 6 批次硬性数值门禁回归。

## 1. 一键运行（Windows 11 / MATLAB R2015a）
1. 解压至本地任意英文路径（如 `D:\ngst_matlab_r2015a\`）。
2. 打开 MATLAB R2015a，将当前路径切换至该目录：
   - **一键跑完全部 6 批次与全部图表**：
     ```matlab
     run_all
     ```
   - **按批次单独运行**：
     ```matlab
     p01_bench_3dof           % Batch 1: 3-DOF 闭式全链路 (Ch. 2-6)
     p02_disturbances         % Batch 2: 102 状态 / 12 路独立扰动总装 (Ch. 2.3, 4.1)
     p03_04_fem_optics_check  % Batch 3+4: 109 节点 FEM x 1845 光线 LOM/SVD 交叉联检
     p05_ngst_assess_sens     % Batch 5: 基准评估、出瞳云图、伴随灵敏度与阻尼扫描 (Ch. 3, 5)
     p06_cst_improve          % Batch 6a: 四轮对比、1-20 Hz 隔振扫参与表 6.4 综合改进 (Ch. 6)
     p07_nsim_hybrid          % Batch 6b: NSIM 离散-连续非线性混合验证与 ZVD 机动整形
     ```
   - **MATLAB R2015a 专属符号推导与 Simulink 自动建图**：
     ```matlab
     addpath(genpath(pwd));
     verify_3dof_symbolic                         % 3-DOF Symbolic Math 闭式推导
     build_3dof_simulink('sim_3dof_closed_loop')  % 生成图 3.1 Simulink 模型 (.slx)
     build_fgs_simulink('sim_fgs_noise', 0.030)   % 生成图 2.37 FGS Simulink 模型 (.slx)
     build_ngst_simulink('sim_ngst_closed_loop')  % 生成图 2.53 全阶闭环 Simulink 模型 (.slx)
     ```

## 2. 工程目录总览
- `utils/`：跨环境检测 `is_octave.m`、条件数与稳定性自检 `check_conditioning.m`
- `dof3/`：3-DOF 建模、符号校验与 Simulink 建图脚本
- `solvers/`：带平衡变换的稳态 Lyapunov、Schur 加速加密频域 PSD、ZOH 精确离散时域求解器
- `disturbances/`：BAe 80K 制冷机（64 状态）、4 轮金字塔 RWA + 级联宽带滤波（36 状态）+ Kistler 辨识、FGS 导星噪声（2 状态）
- `fem/`：109 节点 8 单元组 `ngst810` 等效有限元、Gram-Schmidt 刚体正交分离、MAC 与分组应变能
- `optics/`：Korsch TMA 1845 光线追迹差分（`K1/K3`）与 `K3̄(74×74)` SVD 无损代理降阶
- `controls/`：一阶同位无源 0.025 Hz ADCS（3 状态，全阻尼区间零溢出）、6 状态 FSM 视轴控制、12 状态 6 轴隔振器
- `assembly/`：6 构型闭环集成总装器（`ozw/ozd/c1zw/c1zd/c2zw/c2zd`）
- `sensitivity/`：3-DOF 模态/物理/控制灵敏度、NGST 双 Lyapunov 伴随灵敏度与全局阻尼扫描
- `nsim_hybrid/`：NSIM 等效离散-连续非线性混合时域验证器、全阶 Simulink 自动建图与 ZVD 机动整形
- `results_batch1/` ~ `results_batch6/`：全套高分辨率复现图与 `.mat` 归档矩阵
