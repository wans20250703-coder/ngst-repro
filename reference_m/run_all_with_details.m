% =========================================================================
% 文件名称: run_all_with_details.m
% 功能简述: NGST 全文复现完整过程版一键总控脚本（核心 8 图 + 过程 11 图 = 19 图）
% 论文出处: de Weck & Miller (1999), MIT SSL#5-99, Ch. 1 - Ch. 7 全流程
% 执行顺序:
%   1. p01_bench_3dof.m            -> 3-DOF 基准核心验证 (2 图)
%   2. p02_disturbances.m          -> 多源扰动总装与 Fig. 3.7 (1 图)
%   3. p02b_dist_step_by_step.m    -> 第 2.3 节扰动逐步建模过程 (3 图)
%   4. p03_04_fem_optics_check.m   -> FEM 与光学核心校验 (1 图)
%   5. p03b_fem_optics_details.m   -> 第 2.2/2.4 节 3D FEM/振型/光学 SVD (3 图)
%   6. p04_controls_bode_iso.m     -> 第 2.5/3.1 节控制 Bode/隔振器/3-DOF 时域 (2 图)
%   7. p05_ngst_assess_sens.m      -> 全阶基准评估、阻尼扫参与 WFE 灵敏度 (1 图)
%   8. p05b_ch3_ch6_psd_cumrms.m   -> 第 3.3/5.3/6.2.3 节全阶 PSD/累计 RMS 诊断 (3 图)
%   9. p06_cst_improve.m           -> 第 6.2 节飞轮权衡、隔振扫参与表 6.4 改进 (2 图)
%  10. p07_nsim_hybrid.m           -> NSIM 非线性混合时域与 ZVD 机动整形 (1 图)
% 兼容声明: 严格兼容 MATLAB R2015a (GBK 编码) 及 GNU Octave 7.3+
% =========================================================================

clear; clc; close all;
setappdata(0, 'NGST_RUN_ALL', true);

fprintf('#########################################################################\n');
fprintf('#   NGST (de Weck & Miller 1999) 全文逐步过程复现总控 (10 脚本 / 19 图)   #\n');
fprintf('#########################################################################\n\n');

run('p01_bench_3dof.m');
run('p02_disturbances.m');
run('p02b_dist_step_by_step.m');
run('p03_04_fem_optics_check.m');
run('p03b_fem_optics_details.m');
run('p04_controls_bode_iso.m');
run('p05_ngst_assess_sens.m');
run('p05b_ch3_ch6_psd_cumrms.m');
run('p06_cst_improve.m');
run('p07_nsim_hybrid.m');

if isappdata(0, 'NGST_RUN_ALL')
    rmappdata(0, 'NGST_RUN_ALL');
end

fprintf('\n#########################################################################\n');
fprintf('#  [ALL 10 SCRIPTS / 19 FIGURES PASSED] 全文核心与过程仿真 100%% 完成！   #\n');
fprintf('#########################################################################\n');
