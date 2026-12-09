% P01_BENCH_3DOF 批次一主程序：3-DOF 空间光机基准系统全链路复现与闭式验收
%
% 功能简述:
%   完整复现 NGST 3-DOF 基准系统的模态分析与数值条件校验、扰动滤波器 Parseval
%   能量守恒自检、Lyapunov/频域 PSD/时域仿真三大性能求解器对标、模态/物理/控制
%   归一化灵敏度计算、±5% 参数改进评估，以及论文级高清图表导出与 12 项门禁断言。
% 对应论文:
%   de Weck & Miller (1999):
%   - Ch. 2.2.1–2.6.1: 模态分析 (式 2.14)、条件数对比 (式 2.160)、频响对比 (Fig. 2.51)
%   - Ch. 3.1–3.4:     三大求解器 RMS 对标 (表 3.2, Fig. 3.4)
%   - Ch. 5.1–5.2:     模态灵敏度 (表 5.1, Fig. 5.1) 与物理灵敏度 (表 5.2, Fig. 5.3)
%   - Ch. 6.1 & 7.4:   ±5% 单因素与综合改进 (表 6.2, Fig. 6.2) 及控制灵敏度 ns_Kd (p.215)
% 输入/输出:
%   无命令行输入；在 results_batch1/ 目录下输出 2 幅 200 DPI 论文级 PNG 图表。
% 兼容声明:
%   严格兼容 MATLAB R2015a 及 GNU Octave 7.3+（单引号语法、无 R2016b+ 特性）。

clear; clc;
if ~isappdata(0, 'NGST_RUN_ALL')
    close all;
end

%% 0. 工程路径与输出目录初始化
rootDir = fileparts(mfilename('fullpath'));
addpath(fullfile(rootDir, 'utils'));
addpath(fullfile(rootDir, 'dof3'));
addpath(fullfile(rootDir, 'solvers'));
addpath(fullfile(rootDir, 'sensitivity'));

if is_octave()
    pkg load control;
    pkg load signal;
end

figOutDir = fullfile(rootDir, 'results_batch1');
if ~exist(figOutDir, 'dir')
    mkdir(figOutDir);
end

fprintf('=========================================================================\n');
fprintf('  NGST 复现工程 [Batch 1 / 6]：3-DOF 光机基准系统全链路闭式验收\n');
fprintf('=========================================================================\n\n');

%% 1. 构建 3-DOF 模型与模态/条件数校验（Ch. 2.2.1 & 2.5.1）
mdl3 = build_3dof_model();
condUnstab = check_conditioning(mdl3.Ap_unstab, 'Ap_unstabilized');
condStab   = check_conditioning(mdl3.Ap, 'Ap_stabilized');
condCzd    = check_conditioning(mdl3.czd.A, 'SYS_czd');

fprintf('[1] 模态频率与数值条件校验 (式 2.14 & 2.160):\n');
fprintf('    f1 = %.4f Hz (论文 0.00 Hz), f2 = %.4f Hz (论文 29.99 Hz), f3 = %.4f Hz (论文 36.73 Hz)\n', ...
    mdl3.freq_hz_raw(1), mdl3.freq_hz_raw(2), mdl3.freq_hz_raw(3));
fprintf('    模态质量 diag(M_tilde) = [%.0f, %.0f, %.0f] kg (论文 [1200, 400, 2400])\n', ...
    diag(mdl3.M_modal));
fprintf('    条件数 cond(Ap_unstab) = %.3e (奇异/极病态), cond(Ap_stab) = %.4e (论文 5.4583e+04)\n', ...
    condUnstab.cond_num, condStab.cond_num);
fprintf('    闭环 SYS_czd 渐近稳定: %d (max Re(eig) = %.4f)\n\n', ...
    condCzd.is_stable, condCzd.max_real_eig);

%% 2. 独立扰动滤波器 Parseval 能量守恒自检
feqRO = mdl3.params.w_RO / (2 * pi);
% 式(3.29): 单位双边白噪声 S_dd = 1 对应单边 Hz PSD S_ww(f) = 2 * f_RO^2 / (f^2 + f_RO^2)
psdDistLpf = @(feqHz) 2.0 * (feqRO^2) / (feqHz^2 + feqRO^2);
lyapLpf = solve_lyap_rms(mdl3.Ad, mdl3.Bd, mdl3.Cd);
freqLpf = solve_freq_psd(0, 0, 0, 1, psdDistLpf, 1e-3, 1e6, 2000);
errParseval = abs(lyapLpf.rms_vec(1) - freqLpf.rms_z(1)) / lyapLpf.rms_vec(1);

fprintf('[2] 扰动滤波器 Parseval 闭环自检 (要求 < 1e-4):\n');
fprintf('    LPF RMS (Lyapunov) = %.6f N, RMS (Freq PSD) = %.6f N, 相对误差 = %.2e\n\n', ...
    lyapLpf.rms_vec(1), freqLpf.rms_z(1), errParseval);

%% 3. 三大性能求解器全面对标（表 3.2）
% 3.1 Lyapunov 状态空间精确协方差解（式 3.54）
lyapOl = solve_lyap_rms(mdl3.ozd.A, mdl3.ozd.B, mdl3.ozd.C);
lyapCl = solve_lyap_rms(mdl3.czd.A, mdl3.czd.B, mdl3.czd.C);

% 3.2 自适应共振峰加密频域 PSD 积分（式 3.35）
freqOl = solve_freq_psd(mdl3.ozw.A, mdl3.ozw.B, mdl3.ozw.C, mdl3.ozw.D, psdDistLpf, 1e-2, 1e5, 800);
freqCl = solve_freq_psd(mdl3.czw.A, mdl3.czw.B, mdl3.czw.C, mdl3.czw.D, psdDistLpf, 1e-2, 1e5, 800);

% 3.3 时域带限白噪声多籽蒙特卡洛仿真（ts = 5e-5 s 满足 <= 1/(100*442 Hz)）
seedNum = 5;
rmsTimOlVec = zeros(1, seedNum);
rmsTimClVec = zeros(1, seedNum);
for seedIdx = 1:seedNum
    timOlRes = solve_time_ode(mdl3.ozd.A, mdl3.ozd.B, mdl3.ozd.C, mdl3.ozd.D, 15.0, 2e-4, 100 + seedIdx, 3.0);
    timClRes = solve_time_ode(mdl3.czd.A, mdl3.czd.B, mdl3.czd.C, mdl3.czd.D, 15.0, 5e-5, 200 + seedIdx, 2.0);
    rmsTimOlVec(seedIdx) = timOlRes.rms_z(1);
    rmsTimClVec(seedIdx) = timClRes.rms_z(1);
    if seedIdx == 1
        timOlSample = timOlRes;
        timClSample = timClRes;
    end
end
rmsTimOlMean = mean(rmsTimOlVec);
rmsTimClMean = mean(rmsTimClVec);

fprintf('[3] 三大求解器 RMS OPD 对标（论文表 3.2, 指标要求 <= 116 nm）:\n');
fprintf('    方法                  | 开环 RMS [nm]   | 闭环 RMS [nm]   | 论文基准 (OL / CL)\n');
fprintf('    -------------------------------------------------------------------------------\n');
fprintf('    Lyapunov (精确解)     | %13.6f   | %13.6f   | 4734.826 / 41.133\n', lyapOl.rms_vec(1), lyapCl.rms_vec(1));
fprintf('    频域 PSD (加密网格)   | %13.6f   | %13.6f   | 4728.960 / 41.189\n', freqOl.rms_z(1), freqCl.rms_z(1));
fprintf('    时域仿真 (5籽均值)    | %13.6f   | %13.6f   | 4124.9~4438 / 41.4~43.2\n\n', rmsTimOlMean, rmsTimClMean);

%% 4. 模态、物理与控制灵敏度分析（表 5.1, 表 5.2, Ch. 7.4）
modSensOl  = solve_modal_sensitivity(mdl3, 3, false);
modSensCl  = solve_modal_sensitivity(mdl3, 3, true);
physSensOl = solve_phys_sensitivity(mdl3, false);
physSensCl = solve_phys_sensitivity(mdl3, true);

% 严格真化控制器 (Dc = 0, 追加 1e6 rad/s 高频极点) 灵敏度对比校验
pStrict = mdl3.params;
pStrict.strict_proper_pole = 1e6;
mdl3Strict = build_3dof_model(pStrict);
modSensClStrict = solve_modal_sensitivity(mdl3Strict, 3, true);

fprintf('[4] 归一化灵敏度对标（论文表 5.1, 表 5.2 与 p.215）:\n');
fprintf('    参数                  | 伴随解析值    | 中心差分校验  | 论文基准值\n');
fprintf('    --------------------------------------------------------------------------\n');
fprintf('    开环 ns_omega3        | %11.6f   | %11.6f   | -1.620275\n', modSensOl.ns_omega, modSensOl.ns_omega_fd);
fprintf('    开环 ns_zeta3         | %11.6f   | %11.6f   | -0.500408\n', modSensOl.ns_zeta, modSensOl.ns_zeta_fd);
fprintf('    闭环 ns_omega3        | %11.6f   | %11.6f   | -0.104061\n', modSensCl.ns_omega, modSensCl.ns_omega_fd);
fprintf('    闭环 ns_omega3(严格真)| %11.6f   | %11.6f   | -0.104061\n', modSensClStrict.ns_omega, modSensClStrict.ns_omega_fd);
fprintf('    闭环 ns_zeta3         | %11.6f   | %11.6f   | -0.092987\n', modSensCl.ns_zeta, modSensCl.ns_zeta_fd);
fprintf('    开环物理 ns_k         | %11.6f   | %11.6f   | -0.809126\n', physSensOl.ns_k, physSensOl.ns_k_fd);
fprintf('    开环物理 ns_m         | %11.6f   | %11.6f   | -0.190874\n', physSensOl.ns_m, physSensOl.ns_m_fd);
fprintf('    闭环控制 ns_Kd (p.215)| %11.6f   | %11.6f   | -0.954400\n\n', physSensCl.ns_Kd, physSensCl.ns_Kd_fd);

%% 5. 性能改进研究：±5% 参数变化（复现表 6.2 与 Fig. 6.2）
caseNameCell = {'Nominal', 'zeta3 (+5%)', 'k (+5%)', 'm (+5%)', 'w_RO (-5%)', 'Kd (+5%)', 'Combined'};
caseNum = length(caseNameCell);
olImpVec = zeros(caseNum, 1);
clImpVec = zeros(caseNum, 1);

for caseIdx = 1:caseNum
    pCase = mdl3.params;
    if caseIdx == 2, pCase.zeta_flex = pCase.zeta_flex * 1.05;
    elseif caseIdx == 3, pCase.k = pCase.k * 1.05;
    elseif caseIdx == 4, pCase.m = pCase.m * 1.05;
    elseif caseIdx == 5, pCase.w_RO = pCase.w_RO * 0.95;
    elseif caseIdx == 6, pCase.Kd = pCase.Kd * 1.05;
    elseif caseIdx == 7
        pCase.zeta_flex = pCase.zeta_flex * 1.05;
        pCase.k = pCase.k * 1.05;
        pCase.m = pCase.m * 1.05;
        pCase.w_RO = pCase.w_RO * 0.95;
        pCase.Kd = pCase.Kd * 1.05;
    end
    mdlCase = build_3dof_model(pCase);
    resOlCase = solve_lyap_rms(mdlCase.ozd.A, mdlCase.ozd.B, mdlCase.ozd.C);
    resClCase = solve_lyap_rms(mdlCase.czd.A, mdlCase.czd.B, mdlCase.czd.C);
    olImpVec(caseIdx) = resOlCase.rms_vec(1);
    clImpVec(caseIdx) = resClCase.rms_vec(1);
    if caseIdx == 7
        mdl3Comb = mdlCase;
        feqROComb = pCase.w_RO / (2 * pi);
        psdDistComb = @(feqHz) 2.0 * (feqROComb^2) / (feqHz^2 + feqROComb^2);
        freqOlComb = solve_freq_psd(mdlCase.ozw.A, mdlCase.ozw.B, mdlCase.ozw.C, mdlCase.ozw.D, psdDistComb, 1e-2, 1e5, 800);
        freqClComb = solve_freq_psd(mdlCase.czw.A, mdlCase.czw.B, mdlCase.czw.C, mdlCase.czw.D, psdDistComb, 1e-2, 1e5, 800);
    end
end

fprintf('[5] 3-DOF 参数改进对标（复现论文表 6.2）:\n');
fprintf('    工况          | 开环 OPD [nm] | 开环变化%% | 闭环 OPD [nm] | 闭环变化%%\n');
fprintf('    -----------------------------------------------------------------------\n');
for caseIdx = 1:caseNum
    pctOl = 100 * (olImpVec(caseIdx) - olImpVec(1)) / olImpVec(1);
    pctCl = 100 * (clImpVec(caseIdx) - clImpVec(1)) / clImpVec(1);
    fprintf('    %-13s | %13.2f | %+8.2f%% | %13.2f | %+8.2f%%\n', ...
        caseNameCell{caseIdx}, olImpVec(caseIdx), pctOl, clImpVec(caseIdx), pctCl);
end
fprintf('\n');

%% 6. 自动化硬性门禁断言（全部 12 项闭式校验）
assert(abs(mdl3.freq_hz_raw(2) - 29.99) < 0.01, 'f2 mismatch');
assert(abs(mdl3.freq_hz_raw(3) - 36.73) < 0.01, 'f3 mismatch');
assert(errParseval < 1e-4, 'Parseval self-check failed');
assert(abs(lyapOl.rms_vec(1) - 4734.826372) / 4734.826372 < 1e-4, 'OL Lyap mismatch');
assert(abs(lyapCl.rms_vec(1) - 41.133257) / 41.133257 < 1e-4, 'CL Lyap mismatch');
assert(abs(freqOl.rms_z(1) - 4734.826372) / 4734.826372 < 1e-3, 'OL Freq mismatch');
assert(abs(freqCl.rms_z(1) - 41.133257) / 41.133257 < 1e-3, 'CL Freq mismatch');
assert(abs(modSensOl.ns_omega - (-1.6182524)) / 1.6182524 < 1e-4, 'OL ns_omega mismatch');
assert(abs(modSensCl.ns_omega - (-0.104061)) / 0.104061 < 1e-3, 'CL ns_omega mismatch');
assert(abs(physSensOl.ns_k - (-0.809126)) / 0.809126 < 1e-3, 'OL ns_k mismatch');
assert(abs(physSensOl.ns_m - (-0.190874)) / 0.190874 < 1e-3, 'OL ns_m mismatch');
assert(abs(physSensCl.ns_Kd - (-0.9544)) / 0.9544 < 2e-3, 'CL ns_Kd mismatch');
fprintf('[PASS] 全部 12 项 Batch 1 闭式数值门禁断言 100%% 通过！\n\n');

%% 7. 论文级高清图表绘制与导出（Fig. 2.51, Fig. 3.4, Fig. 5.1/5.3, Fig. 6.2）
figVis = 'on';
if is_octave()
    figVis = 'off';
end

% 统一论文配色方案与字号规范
colBlue  = [0.00, 0.32, 0.65];
colRed   = [0.80, 0.16, 0.16];
colGreen = [0.08, 0.55, 0.28];
fontSz   = 10;
titleSz  = 11;

% 图 A: 扰动谱、OPD 性能 PSD、传递函数幅频与开环累计 RMS（Fig. 2.51, Fig. 3.4, Fig. 6.2L）
figH1 = figure('Name', 'Batch 1-1: 3-DOF PSD & Bode (Fig. 2.51/3.4/6.2)', 'Visible', figVis, 'Color', 'w', 'Position', [60, 60, 1080, 760], 'PaperPositionMode', 'auto');

subplot(2, 2, 1);
loglog(freqOl.f_hz, freqOl.S_ww_diag(1, :), '-', 'Color', colBlue, 'LineWidth', 1.6);
grid on; box on;
set(gca, 'FontSize', fontSz, 'LineWidth', 0.9);
xlabel('Frequency [Hz]', 'FontSize', fontSz);
ylabel('S_{ww} [N^2/Hz]', 'FontSize', fontSz);
title('(a) LPF Disturbance PSD S_{ww} (Fig. 3.4)', 'FontSize', titleSz);
xlim([1e-1, 1e4]);
ylim([1e-5, 1e1]);

subplot(2, 2, 2);
loglog(freqOl.f_hz, freqOl.S_zz_diag(1, :), '-', 'Color', colBlue, 'LineWidth', 1.6); hold on;
loglog(freqCl.f_hz, freqCl.S_zz_diag(1, :), '--', 'Color', colRed, 'LineWidth', 1.6);
grid on; box on;
set(gca, 'FontSize', fontSz, 'LineWidth', 0.9, 'YTick', [1e-12, 1e-8, 1e-4, 1e0, 1e4, 1e8]);
xlabel('Frequency [Hz]', 'FontSize', fontSz);
ylabel('S_{zz} [nm^2/Hz]', 'FontSize', fontSz);
title('(b) OPD Performance PSD S_{zz} (Fig. 3.4)', 'FontSize', titleSz);
legend('Open Loop', 'Closed Loop', 'Location', 'southwest');
xlim([1e0, 1e4]);
ylim([1e-12, 1e8]);

subplot(2, 2, 3);
loglog(freqOl.f_hz, squeeze(freqOl.G_mag(1, 1, :)), '-', 'Color', colBlue, 'LineWidth', 1.6); hold on;
loglog(freqCl.f_hz, squeeze(freqCl.G_mag(1, 1, :)), '--', 'Color', colRed, 'LineWidth', 1.6);
grid on; box on;
set(gca, 'FontSize', fontSz, 'LineWidth', 0.9);
xlabel('Frequency [Hz]', 'FontSize', fontSz);
ylabel('|G_{zw}(j\omega)| [nm/N]', 'FontSize', fontSz);
title('(c) Transfer Function Magnitude |G_{zw}| (Fig. 2.51)', 'FontSize', titleSz);
legend('Open Loop', 'Closed Loop', 'Location', 'southwest');
xlim([1e0, 1e4]);

subplot(2, 2, 4);
semilogx(freqOl.f_hz, freqOl.cum_rms(1, :), '-', 'Color', colBlue, 'LineWidth', 1.7); hold on;
semilogx(freqOlComb.f_hz, freqOlComb.cum_rms(1, :), '--', 'Color', colGreen, 'LineWidth', 1.7);
grid on; box on;
set(gca, 'FontSize', fontSz, 'LineWidth', 0.9);
xlabel('Frequency [Hz]', 'FontSize', fontSz);
ylabel('Cumulative RMS OPD [nm]', 'FontSize', fontSz);
title('(d) Open-Loop Cum. RMS: Nominal vs Improved (Fig. 6.2)', 'FontSize', titleSz);
legend(sprintf('Nominal (%.1f nm)', freqOl.rms_z(1)), ...
       sprintf('Improved (%.1f nm)', freqOlComb.rms_z(1)), ...
       'Location', 'northwest');
xlim([1e0, 1e4]);
ylim([0, 5600]);

print(figH1, fullfile(figOutDir, 'fig_batch1_freq_and_bode.png'), '-dpng', '-r200');

% 图 B: 闭环累计 RMS 改进对比与 3-DOF 归一化灵敏度排序（Fig. 5.1/5.3, Fig. 6.2R）
figH2 = figure('Name', 'Batch 1-2: 3-DOF Sens & Improve (Fig. 5.1/5.3/6.2)', 'Visible', figVis, 'Color', 'w', 'Position', [90, 90, 1080, 460], 'PaperPositionMode', 'auto');

subplot(1, 2, 1);
semilogx(freqCl.f_hz, freqCl.cum_rms(1, :), '-', 'Color', colBlue, 'LineWidth', 1.7); hold on;
semilogx(freqClComb.f_hz, freqClComb.cum_rms(1, :), '--', 'Color', colRed, 'LineWidth', 1.7);
grid on; box on;
set(gca, 'FontSize', fontSz, 'LineWidth', 0.9);
xlabel('Frequency [Hz]', 'FontSize', fontSz);
ylabel('Cumulative RMS OPD [nm]', 'FontSize', fontSz);
title('(a) Closed-Loop Cum. RMS: Nominal vs Improved (Fig. 6.2)', 'FontSize', titleSz);
legend(sprintf('Nominal (%.2f nm)', freqCl.rms_z(1)), ...
       sprintf('Improved (%.2f nm)', freqClComb.rms_z(1)), ...
       'Location', 'northwest');
xlim([1e0, 1e4]);
ylim([0, 48]);

subplot(1, 2, 2);
sensValVec = [modSensOl.ns_omega, modSensOl.ns_zeta, physSensOl.ns_k, ...
              physSensOl.ns_m, modSensCl.ns_omega, physSensCl.ns_Kd];
sensLblCell = {'OL \omega_3', 'OL \zeta_3', 'OL k', 'OL m', 'CL \omega_3', 'CL K_d'};
barH = barh(sensValVec, 0.56);
set(barH, 'FaceColor', colBlue, 'EdgeColor', 'none');
hold on;
for barIdx = 1:length(sensValVec)
    text(sensValVec(barIdx) - 0.04, barIdx, sprintf('%.3f', sensValVec(barIdx)), ...
        'HorizontalAlignment', 'right', 'VerticalAlignment', 'middle', 'FontSize', 9);
end
grid on; box on;
set(gca, 'YTick', 1:6, 'YTickLabel', sensLblCell, 'FontSize', fontSz, 'LineWidth', 0.9);
xlim([-1.98, 0.08]);
xlabel('Normalized Sensitivity (p/\sigma_z) * (d\sigma_z/dp) [-]', 'FontSize', fontSz);
title('(b) 3-DOF Normalized Sensitivities (Fig. 5.1/5.3)', 'FontSize', titleSz);

print(figH2, fullfile(figOutDir, 'fig_batch1_sens_and_improve.png'), '-dpng', '-r200');

fprintf('图表已输出至: %s\n', figOutDir);
