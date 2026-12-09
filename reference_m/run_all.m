% RUN_ALL NGST 集成建模与动力学仿真全文复现 (MIT SSL#5-99) 全仓一键回归总控脚本
%
% 论文章节覆盖:
%   - Batch 1   (p01_bench_3dof):          Ch. 2-6 3-DOF 基准全链路闭式校验
%   - Batch 2   (p02_disturbances):        Ch. 2.2 / Ch. 3.3 102 状态三源扰动模型与图 3.7
%   - Batch 3+4 (p03_04_fem_optics_check): Ch. 2.3-2.4 ngst810 109 节点 FEM 与 1845 光线 LOM/SVD
%   - Batch 5   (p05_ngst_assess_sens):    Ch. 2.6, Ch. 3.3, Ch. 5.3 全阶闭环评估、出瞳云图与伴随灵敏度
%   - Batch 6a  (p06_cst_improve):         Ch. 6.2 四轮对比、1-20 Hz 隔振扫参与表 6.4 综合改进
%   - Batch 6b  (p07_nsim_hybrid):         Ch. 1.2/1.4.4, Ch. 6.2.3 NSIM 非线性混合时域验证与 ZVD 机动整形
%
% 严格兼容 MATLAB R2015a 与 GNU Octave 7.3+ (纯脚本，无局部函数)。

clear; clc; close all;
setappdata(0, 'NGST_RUN_ALL', true);

fprintf('#########################################################################\n');
fprintf('#  NGST 集成建模与动力学仿真全文复现 — 全仓 6 批次一键回归总控 (R2015a)  #\n');
fprintf('#########################################################################\n\n');

run('p01_bench_3dof.m');
run('p02_disturbances.m');
run('p03_04_fem_optics_check.m');
run('p05_ngst_assess_sens.m');
run('p06_cst_improve.m');
run('p07_nsim_hybrid.m');
if isappdata(0, 'NGST_RUN_ALL')
    rmappdata(0, 'NGST_RUN_ALL');
end

fprintf('\n#########################################################################\n');
fprintf('#  [ALL 6 BATCHES PASSED] NGST 全文复现全部程序与硬性门禁 100%% 通过！     #\n');
fprintf('#########################################################################\n');
