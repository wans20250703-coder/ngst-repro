% P02B_DIST_STEP_BY_STEP 补充包 A: 第 2.3 节多源动态扰动逐步建模过程图
%
% 功能简述:
%   复现 NGST 第 2.3 节三类星上微振动与传感器扰动的逐步建模过程，完全复用
%   disturbances/ 与 solvers/ 已有核心模块，生成 3 张论文级高清过程图至
%   results_details/ 目录:
%     1. fig_d01_cryo_step.png - BAe 80K 制冷机 8 阶谐波窄带 PSD 与合成时域脉冲
%     2. fig_d02_rwa_step.png  - RWA 加速 Campbell 图、金字塔 PSD、6 阶拟合与条件数
%     3. fig_d03_fgs_step.png  - FGS 一阶低通滤波频响与 4 s 双轴质心噪声轨迹
%
% 论文章节与公式出处:
%   de Weck & Miller (1999), Ch. 2.3.2-2.3.6 & Ch. 4.1:
%   - Cryo: 式(2.62)/(2.68)/(2.71)/(2.72), 图 2.14-2.16, 表 6.4
%   - RWA : 表 2.3/2.5, 式(2.80)-(2.88)/(2.92)/(2.100)-(2.118), 图 2.23/2.28/2.34,
%           Ch. 4.1 式(4.4)-(4.5) 级联降条件数分解
%   - FGS : 式(2.121)/(2.127)/(2.129)-(2.130), 图 2.36-2.38
%
% 兼容声明:
%   严格兼容 MATLAB R2015a (GBK/CP936 编码、单引号、无链式索引、无 R2016b+ 新接口)
%   与 GNU Octave 7.3+。严禁修改任何已有工程模块文件。

clear; clc;
if ~isappdata(0, 'NGST_RUN_ALL')
    close all;
end

rootDir = fileparts(mfilename('fullpath'));
if isempty(rootDir)
    rootDir = pwd;
end
addpath(fullfile(rootDir, 'utils'));
addpath(fullfile(rootDir, 'solvers'));
addpath(fullfile(rootDir, 'disturbances'));

if is_octave()
    pkg load control;
    pkg load signal;
end

outDir = fullfile(rootDir, 'results_details');
if ~exist(outDir, 'dir')
    mkdir(outDir);
end

figVis = 'on';
if is_octave()
    figVis = 'off';
end

% 统一论文级学术配色（RGB 三元组，严格兼容 MATLAB R2015a）
colRed    = [0.80, 0.14, 0.16];
colBlue   = [0.00, 0.35, 0.68];
colTeal   = [0.10, 0.58, 0.52];
colOrange = [0.88, 0.45, 0.10];
colPurple = [0.46, 0.30, 0.68];
colGreen  = [0.12, 0.54, 0.26];
colGray   = [0.45, 0.45, 0.45];

fprintf('=========================================================================\n');
fprintf('  NGST 补充包 A: 第 2.3 节多源动态扰动逐步建模过程图生成\n');
fprintf('=========================================================================\n\n');

%% ========================================================================
%% 1. 图 D01: BAe 80K 制冷机 8 阶谐波窄带 PSD 与合成时域脉动力 (Fig. 2.14/2.16)
%% ========================================================================
fprintf('[1/3] 正在计算 BAe 80K 制冷机基准与 100x 隔振改进模型...\n');

% 式(2.68)/(2.71): 构建基准 (atten_axial=0.1) 与表 6.4 改进 (atten_axial=0.001) 模型
cryoBase = build_cryo_model();
prmCryoImp = struct();
prmCryoImp.atten_axial   = 0.001;
prmCryoImp.atten_lateral = 1.0;
cryoImp = build_cryo_model(prmCryoImp);

lyapCryoBase = solve_lyap_rms(cryoBase.A_d1, cryoBase.B_d1, cryoBase.C_d1, eye(4));
lyapCryoImp  = solve_lyap_rms(cryoImp.A_d1,  cryoImp.B_d1,  cryoImp.C_d1,  eye(4));

rmsCryoBase = lyapCryoBase.rms_vec;
rmsCryoImp  = lyapCryoImp.rms_vec;
fprintf('    基准 RMS: Fx=%.4f N, Fy=%.4f N, Fz=%.4f N, Mz=%.5f Nm\n', ...
    rmsCryoBase(1), rmsCryoBase(2), rmsCryoBase(3), rmsCryoBase(4));
fprintf('    改进 RMS: Fz=%.6f N (衰减比 = %.1fx)\n', ...
    rmsCryoImp(3), rmsCryoBase(3) / rmsCryoImp(3));

% 在 8 阶谐波峰值 40..320 Hz 周围局部加密频率网格以精确刻画窄带尖峰
feqCryoLin = linspace(10.0, 360.0, 1200);
feqCryoPk  = [];
harmFeqVec = cryoBase.harm_freqs;
dampHarm   = cryoBase.params.zeta_h;
for harmIdx = 1:length(harmFeqVec)
    feqCur = harmFeqVec(harmIdx);
    bwHalf = feqCur * dampHarm;
    feqLoc = feqCur + bwHalf * linspace(-12.0, 12.0, 41);
    feqCryoPk = [feqCryoPk, feqLoc]; %#ok<AGROW>
end
feqCryoVec = unique(sort([feqCryoLin, feqCryoPk]));
numFeqCryo = length(feqCryoVec);

psdCryoBaseMat = zeros(4, numFeqCryo);
psdCryoImpMat  = zeros(4, numFeqCryo);
for feqIdx = 1:numFeqCryo
    feqCur = feqCryoVec(feqIdx);
    psdMatB = cryoBase.S_ww_one_handle(feqCur);
    psdMatI = cryoImp.S_ww_one_handle(feqCur);
    psdCryoBaseMat(:, feqIdx) = max(1e-18, real(diag(psdMatB)));
    psdCryoImpMat(:, feqIdx)  = max(1e-18, real(diag(psdMatI)));
end

% 式(2.62)/(2.71): 由各阶模态稳态方差 sigma_nj = C_nj * sqrt(zeta_h * w_n) 计算单阶 RMS 与合成脉动波形
omgHarmVec   = 2.0 * pi * harmFeqVec(:);
sclHarmVec   = sqrt(dampHarm * omgHarmVec);
rmsHarmBaseM = bsxfun(@times, cryoBase.C_table, sclHarmVec);
rmsHarmImpM  = bsxfun(@times, cryoImp.C_table,  sclHarmVec);

% 合成 0-0.25 s (10 个 40 Hz 周期) 时域脉动力波形 Fz(t) = sum_n sqrt(2)*sigma_n*cos(2*pi*n*f_d*t + phi_n)
timCryoVec  = linspace(0.0, 0.25, 2501);
phiHarmVec  = [0.0, -0.35, 0.25, -0.50, 0.15, -0.30, 0.20, -0.10];
frcZBaseTim = zeros(size(timCryoVec));
frcZImpTim  = zeros(size(timCryoVec));
frcZFundTim = zeros(size(timCryoVec));
for harmIdx = 1:length(harmFeqVec)
    ampBaseCur  = sqrt(2.0) * rmsHarmBaseM(harmIdx, 3);
    ampImpCur   = sqrt(2.0) * rmsHarmImpM(harmIdx, 3);
    cosCur      = cos(2.0 * pi * harmFeqVec(harmIdx) * timCryoVec + phiHarmVec(harmIdx));
    frcZBaseTim = frcZBaseTim + ampBaseCur * cosCur;
    frcZImpTim  = frcZImpTim  + ampImpCur  * cosCur;
    if harmIdx == 1
        frcZFundTim = ampBaseCur * cosCur;
    end
end

% 绘制图 D01 (2x2 布局)
hFig1 = figure('Name', 'Detail 2.3-1: Cryocooler Harmonics & Time Pulse (Fig. 2.14/2.16)', ...
    'Visible', figVis, 'Color', 'w', 'Position', [80, 60, 1260, 820]);
set(hFig1, 'PaperPositionMode', 'auto');

% (a) 8 阶谐波窄带 PSD 对比
ax1a = subplot(2, 2, 1);
semilogy(feqCryoVec, psdCryoBaseMat(3, :), '-',  'Color', colRed,    'LineWidth', 1.4); hold on;
semilogy(feqCryoVec, psdCryoBaseMat(1, :), '-',  'Color', colBlue,   'LineWidth', 1.1);
semilogy(feqCryoVec, psdCryoBaseMat(2, :), '--', 'Color', colTeal,   'LineWidth', 1.0);
semilogy(feqCryoVec, psdCryoImpMat(3, :),  '-',  'Color', colOrange, 'LineWidth', 1.2);
grid on; box on;
set(ax1a, 'FontSize', 10, 'LineWidth', 0.9, 'TickDir', 'out', 'Color', 'w', ...
    'XTick', 0:40:360, 'YTick', 10 .^ (-12:3:3));
xlim([0, 360]);
ylim([1e-12, 1e3]);
xlabel('Frequency [Hz]', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('One-Sided Force PSD [N^2/Hz]', 'FontSize', 10, 'FontWeight', 'bold');
title('(a) BAe 80K 8-Harmonic Narrowband PSD (Fig. 2.14/2.16)', 'FontSize', 10.5, 'FontWeight', 'bold');
hLeg1a = legend(sprintf('Base Fz (atten=0.1, %.3f N)', rmsCryoBase(3)), ...
                sprintf('Base Fx (atten=1.0, %.3f N)', rmsCryoBase(1)), ...
                sprintf('Base Fy (atten=1.0, %.3f N)', rmsCryoBase(2)), ...
                sprintf('Impr Fz (100x, %.4f N)', rmsCryoImp(3)), ...
                'Location', 'northeast');
set(hLeg1a, 'FontSize', 8.2, 'Box', 'on', 'Color', 'w');

% (b) 0-0.25 s 合成时域脉动力波形（基准 vs 100x 隔振后幅值对比）
ax1b = subplot(2, 2, 2);
plot(timCryoVec * 1e3, frcZBaseTim, '-',  'Color', colRed,    'LineWidth', 1.3); hold on;
plot(timCryoVec * 1e3, frcZFundTim, ':',  'Color', colGray,   'LineWidth', 1.1);
plot(timCryoVec * 1e3, frcZImpTim,  '-',  'Color', colOrange, 'LineWidth', 1.7);
grid on; box on;
set(ax1b, 'FontSize', 10, 'LineWidth', 0.9, 'TickDir', 'out', 'Color', 'w');
xlim([0, 250]);
ylim([-0.95, 1.95]);
xlabel('Time [ms] (0 - 0.25 s, 10 Cycles at 40 Hz)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('Axial Pulse Force F_z(t) [N]', 'FontSize', 10, 'FontWeight', 'bold');
title('(b) Synthetic Time-Domain Pulse Force: Base vs 100x Iso', 'FontSize', 10.5, 'FontWeight', 'bold');
hLeg1b = legend('Baseline Fz (8 Harmonics, 0.530 N RMS)', ...
                '40 Hz Fundamental Only', ...
                '100x Atten Fz (0.0053 N RMS)', ...
                'Location', 'northeast');
set(hLeg1b, 'FontSize', 8.2, 'Box', 'on', 'Color', 'w');

% (c) 各阶谐波 RMS 能量分布（对数纵轴，清晰呈现 8 阶衰减梯度）
ax1c = subplot(2, 2, 3);
harmOrdVec = 1:8;
semilogy(harmOrdVec, rmsHarmBaseM(:, 3), '-o', 'Color', colRed,    'LineWidth', 1.5, 'MarkerFaceColor', colRed,    'MarkerSize', 5.5); hold on;
semilogy(harmOrdVec, rmsHarmBaseM(:, 1), '-s', 'Color', colBlue,   'LineWidth', 1.3, 'MarkerFaceColor', colBlue,   'MarkerSize', 5.0);
semilogy(harmOrdVec, rmsHarmBaseM(:, 2), '--^','Color', colTeal,   'LineWidth', 1.2, 'MarkerFaceColor', colTeal,   'MarkerSize', 4.8);
semilogy(harmOrdVec, rmsHarmImpM(:, 3),  '-d', 'Color', colOrange, 'LineWidth', 1.4, 'MarkerFaceColor', colOrange, 'MarkerSize', 5.2);
grid on; box on;
set(ax1c, 'FontSize', 10, 'LineWidth', 0.9, 'TickDir', 'out', 'Color', 'w', ...
    'XTick', 1:8, 'XTickLabel', {'40','80','120','160','200','240','280','320'});
xlim([0.6, 8.4]);
ylim([1e-5, 2.5]);
xlabel('Harmonic Frequency n * f_d [Hz] (n = 1..8)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('Per-Harmonic RMS Force [N]', 'FontSize', 10, 'FontWeight', 'bold');
title('(c) Modal RMS Distribution Across 8 Harmonics (Table 6.4)', 'FontSize', 10.5, 'FontWeight', 'bold');
text(1.3, 0.95, '40 Hz Dominant (0.486 N)', 'FontSize', 8.5, 'Color', colRed, 'FontWeight', 'bold');
text(4.3, 4.5e-5, '100x Axial Reduction (-40 dB)', 'FontSize', 8.5, 'Color', colOrange, 'FontWeight', 'bold');
hLeg1c = legend('Base Fz', 'Base Fx', 'Base Fy', 'Impr Fz (100x)', 'Location', 'southwest');
set(hLeg1c, 'FontSize', 8.2, 'Box', 'on', 'Color', 'w');

% (d) 局部 2 周期波形放大（0-50 ms）对比 40 Hz 基频与高次谐波叠加及 100x 衰减 [mN]
ax1d = subplot(2, 2, 4);
zoomMask = (timCryoVec <= 0.050);
plot(timCryoVec(zoomMask) * 1e3, frcZBaseTim(zoomMask) * 1e3, '-',  'Color', colRed,    'LineWidth', 1.5); hold on;
plot(timCryoVec(zoomMask) * 1e3, frcZFundTim(zoomMask) * 1e3, '--', 'Color', colGray,   'LineWidth', 1.2);
plot(timCryoVec(zoomMask) * 1e3, frcZImpTim(zoomMask)  * 1e3, '-',  'Color', colOrange, 'LineWidth', 1.8);
plot(timCryoVec(zoomMask) * 1e3, frcZImpTim(zoomMask)  * 1e3 * 50.0, '-.', 'Color', colBlue, 'LineWidth', 1.1);
grid on; box on;
set(ax1d, 'FontSize', 10, 'LineWidth', 0.9, 'TickDir', 'out', 'Color', 'w');
xlim([0, 50]);
ylim([-950, 2050]);
xlabel('Time [ms] (Zoomed 2 Cycles: 0 - 0.05 s)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('Axial Force F_z(t) [mN]', 'FontSize', 10, 'FontWeight', 'bold');
title('(d) 2-Cycle Harmonic Superposition and 100x Isolation Detail', 'FontSize', 10.5, 'FontWeight', 'bold');
hLeg1d = legend('Base Fz (8-Harm Peak 1.25 N)', ...
                '40 Hz Fundamental', ...
                '100x Iso Fz (Peak 12.5 mN)', ...
                '100x Iso Fz (x50 for Shape)', ...
                'Location', 'northeast');
set(hLeg1d, 'FontSize', 8.0, 'Box', 'on', 'Color', 'w');

outPng1 = fullfile(outDir, 'fig_d01_cryo_step.png');
print(hFig1, outPng1, '-dpng', '-r200');
if is_octave()
    close(hFig1);
end
fprintf('    [OK] 已保存: %s\n\n', outPng1);

%% ========================================================================
%% 2. 图 D02: RWA 加速 Campbell 图、金字塔 PSD、6 阶拟合与条件数 (Fig. 2.23/2.28/2.34)
%% ========================================================================
fprintf('[2/3] 正在运行 Kistler 辨识、金字塔 PSD 对比与 6 阶级联宽带拟合...\n');

% 表 2.3: 读取 ITHACO E-Wheel 谐波表
rwaTbl = get_rwa_harmonics('E-Wheel', 1.0);

% 式(2.80)-(2.85), (2.92): 运行 Kistler 8 通道测力台合成加速辨识
kistRes = simulate_kistler_pipeline();
fprintf('    Kistler 辨识: 窗口数=%d, 转速 RMSE=%.3f RPM, 最大 C1 误差=%.3f%%\n', ...
    kistRes.n_windows_used, kistRes.speed_rmse_rpm, 100.0 * kistRes.max_C1_rel_err);

% 式(2.100)-(2.117): 构建 3 种金字塔宽带 PSD 对比工况
optUni = struct('wheel_type', 'E-Wheel', 'imbalance_scale', 1.0, ...
                'd', 0.5, 'R0', 1000.0, 'dR', 1000.0, ...
                'speed_pdf', 'uniform', 'include_csd', false);
psdUni = build_rwa_psd(optUni);

optGau = optUni;
optGau.speed_pdf = 'gaussian';
psdGau = build_rwa_psd(optGau);

optNoRxF = optUni;
optNoRxF.d = 0.0; % 忽略 r x F 交叉力矩项 (d = 0 m)
psdNoRxF = build_rwa_psd(optNoRxF);

% 式(2.118), 式(4.4)-(4.5): 6 阶宽带过包络拟合与级联降条件数装配
fitRwa = fit_rwa_wideband(psdUni);
fprintf('    金字塔 PSD: c_rxF = %.4f, Mx(含 r x F)=%.4f Nm vs Mx(忽略 r x F)=%.4f Nm\n', ...
    psdUni.c_rxF, psdUni.rms_analytic(4), psdNoRxF.rms_analytic(4));
fprintf('    6 阶拟合误差: Fx=%.4f%%, Mx=%.4f%% | cond_unf=%.3e -> cond_casc=%.2f\n', ...
    100.0 * fitRwa.rms_rel_err(1), 100.0 * fitRwa.rms_rel_err(4), ...
    fitRwa.cond_unfactored, fitRwa.cond_cascaded);

% 在锯齿截断边处加密频率网格用于 PSD 曲线绘制
harmAllVec = unique([rwaTbl.F_rad.h, rwaTbl.F_axi.h, rwaTbl.M_tor.h]);
feqWhlMax  = (optUni.R0 + optUni.dR) / 60.0;
feqRwaEdge = [harmAllVec * feqWhlMax - 1e-2, harmAllVec * feqWhlMax, harmAllVec * feqWhlMax + 1e-2];
feqRwaVec  = unique(sort([logspace(0, log10(350.0), 600), feqRwaEdge]));
feqRwaVec  = feqRwaVec(feqRwaVec >= 1.0 & feqRwaVec <= 350.0);
numFeqRwa  = length(feqRwaVec);

psdUniMat   = zeros(6, numFeqRwa);
psdGauMat   = zeros(6, numFeqRwa);
psdNoRxFMat = zeros(6, numFeqRwa);
psdFitMat   = zeros(6, numFeqRwa);
for feqIdx = 1:numFeqRwa
    feqCur = feqRwaVec(feqIdx);
    mU = psdUni.S_ww_one_handle(feqCur);
    mG = psdGau.S_ww_one_handle(feqCur);
    mN = psdNoRxF.S_ww_one_handle(feqCur);
    mF = fitRwa.S_fit_one_handle(feqCur);
    psdUniMat(:, feqIdx)   = max(1e-16, real(diag(mU)));
    psdGauMat(:, feqIdx)   = max(1e-16, real(diag(mG)));
    psdNoRxFMat(:, feqIdx) = max(1e-16, real(diag(mN)));
    psdFitMat(:, feqIdx)   = max(1e-16, real(diag(mF)));
end

% 绘制图 D02 (2x2 布局)
hFig2 = figure('Name', 'Detail 2.3-2: RWA Campbell, Pyramid PSD & 6th-Ord Fit (Fig. 2.23/2.28/2.34)', ...
    'Visible', figVis, 'Color', 'w', 'Position', [80, 50, 1280, 860]);
set(hFig2, 'PaperPositionMode', 'auto');

% (a) 合成加速 Campbell 谐波射线图 (0-2400 RPM vs 0-250 Hz, 复现 Kistler 辨识原理)
ax2a = subplot(2, 2, 1);
rpmLineVec = linspace(0.0, 2400.0, 120);
harmRadH   = rwaTbl.F_rad.h;
harmRadC   = rwaTbl.F_rad.C_rpm;
harmAxiH   = rwaTbl.F_axi.h;
harmAxiC   = rwaTbl.F_axi.C_rpm;
cMaxRad    = max(harmRadC);

% 按强->中->弱->轴向->Kistler 固定顺序绘制，确保图例颜色与顺序严格一致
hLegStrong = [];
for harmIdx = 1:length(harmRadH)
    if (harmRadC(harmIdx) / cMaxRad) >= 0.35
        feqRay = harmRadH(harmIdx) * rpmLineVec / 60.0;
        hPlt = plot(rpmLineVec, feqRay, '-', 'Color', colRed, 'LineWidth', 2.3); hold on;
        if isempty(hLegStrong), hLegStrong = hPlt; else set(hPlt, 'HandleVisibility', 'off'); end
    end
end
hLegMed = [];
for harmIdx = 1:length(harmRadH)
    cRatio = harmRadC(harmIdx) / cMaxRad;
    if cRatio >= 0.14 && cRatio < 0.35
        feqRay = harmRadH(harmIdx) * rpmLineVec / 60.0;
        hPlt = plot(rpmLineVec, feqRay, '-', 'Color', colOrange, 'LineWidth', 1.6); hold on;
        if isempty(hLegMed), hLegMed = hPlt; else set(hPlt, 'HandleVisibility', 'off'); end
    end
end
hLegWeak = [];
for harmIdx = 1:length(harmRadH)
    if (harmRadC(harmIdx) / cMaxRad) < 0.14
        feqRay = harmRadH(harmIdx) * rpmLineVec / 60.0;
        hPlt = plot(rpmLineVec, feqRay, '-', 'Color', [0.55, 0.65, 0.78], 'LineWidth', 0.9); hold on;
        if isempty(hLegWeak), hLegWeak = hPlt; else set(hPlt, 'HandleVisibility', 'off'); end
    end
end
hLegAxi = [];
for harmIdx = 1:length(harmAxiH)
    if harmAxiC(harmIdx) >= 0.20e-7 && harmAxiH(harmIdx) > 1.5
        feqRay = harmAxiH(harmIdx) * rpmLineVec / 60.0;
        hPlt = plot(rpmLineVec, feqRay, '--', 'Color', colPurple, 'LineWidth', 1.4); hold on;
        if isempty(hLegAxi), hLegAxi = hPlt; else set(hPlt, 'HandleVisibility', 'off'); end
    end
end
% 叠加 Kistler 8 通道测力台盲搜重构基频轨迹点
rpmEstPlot = kistRes.omega_rpm_est(1:4:end);
hLegKist   = plot(rpmEstPlot, rpmEstPlot / 60.0, 'o', 'Color', colBlue, ...
    'MarkerFaceColor', colBlue, 'MarkerSize', 4.0);
% 标注工作转速上界 2000 RPM
plot([2000.0, 2000.0], [0.0, 250.0], ':', 'Color', colGray, 'LineWidth', 1.2, 'HandleVisibility', 'off');
text(2030.0, 12.0, '2000 RPM', 'FontSize', 8.2, 'Color', colGray, 'FontWeight', 'bold');

% 标注代表性谐波阶次（错开坐标避免重叠）
text(2150.0, 1.0 * 2150.0 / 60.0 + 9.0,  'h=1.0',  'FontSize', 8.2, 'Color', colRed,    'FontWeight', 'bold');
text(2150.0, 2.0 * 2150.0 / 60.0 + 9.0,  'h=2.0',  'FontSize', 8.2, 'Color', colRed,    'FontWeight', 'bold');
text(2130.0, 4.43 * 2130.0 / 60.0 - 9.0, 'h=4.43', 'FontSize', 8.0, 'Color', colOrange, 'FontWeight', 'bold');
text(2050.0, 5.40 * 2050.0 / 60.0 - 9.0, 'h=5.40 (Axi)', 'FontSize', 8.0, 'Color', colPurple, 'FontWeight', 'bold');
text(2060.0, 5.60 * 2060.0 / 60.0 + 9.0, 'h=5.60', 'FontSize', 8.0, 'Color', colOrange, 'FontWeight', 'bold');
text(1620.0, 6.39 * 1620.0 / 60.0 + 11.0,'h=6.39', 'FontSize', 8.0, 'Color', [0.35, 0.45, 0.60]);

grid on; box on;
set(ax2a, 'FontSize', 10, 'LineWidth', 0.9, 'TickDir', 'out', 'Color', 'w');
xlim([0, 2400]);
ylim([0, 250]);
xlabel('Wheel Speed \Omega [RPM]', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('Harmonic Frequency f = h_i \Omega / 60 [Hz]', 'FontSize', 10, 'FontWeight', 'bold');
title('(a) E-Wheel Campbell Rays and Kistler ID (Fig. 2.23, Table 2.3)', 'FontSize', 10.5, 'FontWeight', 'bold');
hLeg2a = legend('Strong Rad (C_i/C_1 >= 0.35)', ...
                'Medium Rad (0.14 - 0.35)', ...
                'Minor Rad (< 0.14)', ...
                'Dominant Axial (h=4.29, 5.40)', ...
                sprintf('Kistler Tracked h=1 (C1 err %.2f%%)', 100.0 * kistRes.max_C1_rel_err), ...
                'Location', 'northwest');
set(hLeg2a, 'FontSize', 7.8, 'Box', 'on', 'Color', 'w');

% (b) 4 轮金字塔星体合成宽带 PSD 对比: Uniform vs Gaussian & 含/忽略 r x F
ax2b = subplot(2, 2, 2);
loglog(feqRwaVec, psdUniMat(1, :),   '-',  'Color', colBlue,   'LineWidth', 1.6); hold on;
loglog(feqRwaVec, psdGauMat(1, :),   '--', 'Color', colTeal,   'LineWidth', 1.4);
loglog(feqRwaVec, psdUniMat(4, :),   '-',  'Color', colRed,    'LineWidth', 1.6);
loglog(feqRwaVec, psdGauMat(4, :),   '--', 'Color', colOrange, 'LineWidth', 1.3);
loglog(feqRwaVec, psdNoRxFMat(4, :), '-.', 'Color', colPurple, 'LineWidth', 1.4);
grid on; box on;
set(ax2b, 'FontSize', 10, 'LineWidth', 0.9, 'TickDir', 'out', 'Color', 'w');
xlim([1, 350]);
ylim([1e-11, 1e-2]);
xlabel('Frequency [Hz]', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('One-Sided PSD [N^2/Hz, (Nm)^2/Hz]', 'FontSize', 10, 'FontWeight', 'bold');
title('(b) 4-Wheel Pyramid PSD: PDF and r x F Effect (Fig. 2.28)', 'FontSize', 10.5, 'FontWeight', 'bold');
text(1.4, 3e-10, sprintf('c_{r x F} = U_s d / U_d = %.2f (d=0.5 m)', psdUni.c_rxF), ...
    'FontSize', 8.6, 'Color', colRed, 'FontWeight', 'bold', 'BackgroundColor', 'w');
hLeg2b = legend(sprintf('Fx Uniform [0,2000] (%.3f N)', psdUni.rms_analytic(1)), ...
                sprintf('Fx Gaussian (%.3f N)', psdGau.rms_analytic(1)), ...
                sprintf('Mx Uniform w/ r x F (%.3f Nm)', psdUni.rms_analytic(4)), ...
                sprintf('Mx Gaussian w/ r x F (%.3f Nm)', psdGau.rms_analytic(4)), ...
                sprintf('Mx Uniform no r x F (%.3f Nm)', psdNoRxF.rms_analytic(4)), ...
                'Location', 'northwest');
set(hLeg2b, 'FontSize', 7.8, 'Box', 'on', 'Color', 'w');

% (c) 6 阶过包络宽带滤波器拟合对比 (Fx 与 Mx 通道)
ax2c = subplot(2, 2, 3);
loglog(feqRwaVec, psdUniMat(1, :), '-',  'Color', colBlue,   'LineWidth', 1.5); hold on;
loglog(feqRwaVec, psdFitMat(1, :), '--', 'Color', colTeal,   'LineWidth', 1.7);
loglog(feqRwaVec, psdUniMat(4, :), '-',  'Color', colRed,    'LineWidth', 1.5);
loglog(feqRwaVec, psdFitMat(4, :), '--', 'Color', colOrange, 'LineWidth', 1.7);
grid on; box on;
set(ax2c, 'FontSize', 10, 'LineWidth', 0.9, 'TickDir', 'out', 'Color', 'w');
xlim([1, 350]);
ylim([1e-11, 1e-2]);
xlabel('Frequency [Hz]', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('One-Sided PSD [N^2/Hz, (Nm)^2/Hz]', 'FontSize', 10, 'FontWeight', 'bold');
title('(c) 6th-Order Over-Envelope Wideband Fit (Fig. 2.34, Eq. 2.118)', 'FontSize', 10.5, 'FontWeight', 'bold');
text(1.4, 2.5e-10, sprintf('RMS Err: Fx = %.3f%%, Mx = %.3f%% (<0.1%%)', ...
    100.0 * fitRwa.rms_rel_err(1), 100.0 * fitRwa.rms_rel_err(4)), ...
    'FontSize', 8.5, 'Color', colBlue, 'FontWeight', 'bold', 'BackgroundColor', 'w');
hLeg2c = legend(sprintf('Fx Empirical (%.4f N)', fitRwa.rms_emp(1)), ...
                sprintf('Fx 6th-Ord Fit (f_l=%.1f, f_h=%.0f Hz)', fitRwa.f_l_hz(1), fitRwa.f_h_hz(1)), ...
                sprintf('Mx Empirical (%.4f Nm)', fitRwa.rms_emp(4)), ...
                sprintf('Mx 6th-Ord Fit (f_l=%.1f, f_h=%.0f Hz)', fitRwa.f_l_hz(4), fitRwa.f_h_hz(4)), ...
                'Location', 'northwest');
set(hLeg2c, 'FontSize', 7.8, 'Box', 'on', 'Color', 'w');

% (d) Ch. 4.1 式(4.4)-(4.5) 数值条件数改善柱状图 (对数纵轴，使用 patch 兼容 Octave/MATLAB)
ax2d = subplot(2, 2, 4);
condUnfVal  = fitRwa.cond_unfactored;
condCascVal = fitRwa.cond_cascaded;
barW = 0.24;
patch([1 - barW, 1 + barW, 1 + barW, 1 - barW], [1.0, 1.0, condUnfVal, condUnfVal], ...
    colRed, 'EdgeColor', 'k', 'LineWidth', 0.9); hold on;
patch([2 - barW, 2 + barW, 2 + barW, 2 - barW], [1.0, 1.0, condCascVal, condCascVal], ...
    colGreen, 'EdgeColor', 'k', 'LineWidth', 0.9);
plot([0.4, 2.6], [1e8, 1e8], '--', 'Color', colOrange, 'LineWidth', 1.4);
plot([0.4, 2.6], [1e15, 1e15], ':', 'Color', colRed, 'LineWidth', 1.3);
set(ax2d, 'YScale', 'log', 'FontSize', 10, 'LineWidth', 0.9, 'TickDir', 'out', 'Color', 'w', ...
    'XTick', [1, 2], 'XTickLabel', {'Unfactored 6th-Ord', 'Cascaded Dual 3rd-Ord'}, ...
    'YTick', 10 .^ (0:3:18));
grid on; box on;
xlim([0.4, 2.6]);
ylim([1, 1e19]);
ylabel('Condition Number cond(A_{d2}) [-]', 'FontSize', 10, 'FontWeight', 'bold');
title('(d) Numerical Conditioning Improvement (Ch. 4.1 Eq. 4.4-4.5)', 'FontSize', 10.5, 'FontWeight', 'bold');
text(1.0, condUnfVal * 4.0, sprintf('%.2e', condUnfVal), ...
    'HorizontalAlignment', 'center', 'FontSize', 9.5, 'FontWeight', 'bold', 'Color', colRed);
text(2.0, condCascVal * 5.0, sprintf('%.2f', condCascVal), ...
    'HorizontalAlignment', 'center', 'FontSize', 9.5, 'FontWeight', 'bold', 'Color', colGreen);
text(2.55, 1e8 * 3.5, 'Safe Limit (10^8)', 'HorizontalAlignment', 'right', ...
    'FontSize', 8.5, 'Color', colOrange, 'FontWeight', 'bold');
text(2.55, 1e15 * 0.25, 'Double-Prec Limit (10^{15})', 'HorizontalAlignment', 'right', ...
    'FontSize', 8.2, 'Color', colRed);
text(1.85, 2e11, sprintf('Reduction: %.1e x', condUnfVal / condCascVal), ...
    'HorizontalAlignment', 'center', 'FontSize', 9.0, 'FontWeight', 'bold', ...
    'Color', colBlue);

outPng2 = fullfile(outDir, 'fig_d02_rwa_step.png');
print(hFig2, outPng2, '-dpng', '-r200');
if is_octave()
    close(hFig2);
end
fprintf('    [OK] 已保存: %s\n\n', outPng2);

%% ========================================================================
%% 3. 图 D03: FGS 一阶低通滤波频响与 4 s 双轴质心噪声轨迹 (Fig. 2.36-2.38)
%% ========================================================================
fprintf('[3/3] 正在计算 FGS 30 ms 与 20 ms 频响及 4 s 时域双轴轨迹...\n');

% 式(2.121)/(2.129): 构建 30 ms 基准与 20 ms 改进 FGS 模型
fgs30 = build_fgs_model(0.030);
fgs20 = build_fgs_model(0.020);

feqNyq30 = 0.5 / fgs30.T_int; % 16.67 Hz
feqNyq20 = 0.5 / fgs20.T_int; % 25.00 Hz
fprintf('    FGS 30 ms: fc(Nyq)=%.2f Hz, f_pole=%.2f Hz, NEA=%.4f mas\n', ...
    feqNyq30, fgs30.f_FGS, fgs30.sigma_NEA_mas);
fprintf('    FGS 20 ms: fc(Nyq)=%.2f Hz, f_pole=%.2f Hz, NEA=%.4f mas\n', ...
    feqNyq20, fgs20.f_FGS, fgs20.sigma_NEA_mas);

% 计算一阶低通成型滤波器单边 PSD [mas^2/Hz]
feqFgsVec  = logspace(-1, 3, 600);
numFeqFgs  = length(feqFgsVec);
psdFgs30   = zeros(1, numFeqFgs);
psdFgs20   = zeros(1, numFeqFgs);
for feqIdx = 1:numFeqFgs
    feqCur = feqFgsVec(feqIdx);
    m30 = fgs30.S_ww_one_mas(feqCur);
    m20 = fgs20.S_ww_one_mas(feqCur);
    psdFgs30(feqIdx) = real(m30(1, 1));
    psdFgs20(feqIdx) = real(m20(1, 1));
end

% 式(2.129)-(2.130): 4 s 时域双轴质心噪声仿真 (solve_time_ode, 复现图 2.38)
timFgsTot   = 4.0;
timFgsStep  = 1e-4;
timFgsTrans = 0.2;
tdFgs30 = solve_time_ode(fgs30.A_d3, fgs30.B_d3, fgs30.C_d3_mas, fgs30.D_d3, ...
    timFgsTot, timFgsStep, 42, timFgsTrans);
tdFgs20 = solve_time_ode(fgs20.A_d3, fgs20.B_d3, fgs20.C_d3_mas, fgs20.D_d3, ...
    timFgsTot, timFgsStep, 77, timFgsTrans);

fprintf('    4 s 时域统计: 30 ms RMS=[%.3f, %.3f] mas | 20 ms RMS=[%.3f, %.3f] mas\n', ...
    tdFgs30.rms_z(1), tdFgs30.rms_z(2), tdFgs20.rms_z(1), tdFgs20.rms_z(2));

% 稳态段降采样用于清晰绘制散点与时域波形
ssIdx30   = find(tdFgs30.t >= timFgsTrans);
ssIdx20   = find(tdFgs20.t >= timFgsTrans);
dsIdx30   = ssIdx30(1:20:end);
dsIdx20   = ssIdx20(1:20:end);
angCirVec = linspace(0.0, 2.0 * pi, 200);

% 绘制图 D03 (1x2 主布局: 左图 (a) Bode/PSD，右列上下组合 (b1) 双轴散点+1-sigma 圆与 (b2) 4 s 时域波形)
hFig3 = figure('Name', 'Detail 2.3-3: FGS Filter Bode & 2-Axis Noise (Fig. 2.36-2.38)', ...
    'Visible', figVis, 'Color', 'w', 'Position', [80, 80, 1280, 620]);
set(hFig3, 'PaperPositionMode', 'auto');

% (a) 左半栏: FGS 一阶低通成型滤波器幅频 PSD 对比
ax3a = axes('Position', [0.07, 0.12, 0.40, 0.78]);
loglog(feqFgsVec, psdFgs30, '-',  'Color', colBlue, 'LineWidth', 1.8); hold on;
loglog(feqFgsVec, psdFgs20, '--', 'Color', colRed,  'LineWidth', 1.8);
m30Nyq = fgs30.S_ww_one_mas(feqNyq30);
m20Nyq = fgs20.S_ww_one_mas(feqNyq20);
loglog(feqNyq30, real(m30Nyq(1, 1)), 'o', 'Color', colBlue, 'MarkerFaceColor', colBlue, 'MarkerSize', 6.5);
loglog(feqNyq20, real(m20Nyq(1, 1)), 's', 'Color', colRed,  'MarkerFaceColor', colRed,  'MarkerSize', 6.5);
plot([feqNyq30, feqNyq30], [1e-4, real(m30Nyq(1, 1))], ':', 'Color', colBlue, 'LineWidth', 1.1, 'HandleVisibility', 'off');
plot([feqNyq20, feqNyq20], [1e-4, real(m20Nyq(1, 1))], ':', 'Color', colRed,  'LineWidth', 1.1, 'HandleVisibility', 'off');

text(feqNyq30 * 0.88, 1.8e-1, 'f_c=16.67 Hz', 'HorizontalAlignment', 'right', ...
    'FontSize', 8.5, 'Color', colBlue, 'FontWeight', 'bold');
text(feqNyq20 * 1.15, 1.8e-1, 'f_c=25.0 Hz', 'HorizontalAlignment', 'left', ...
    'FontSize', 8.5, 'Color', colRed, 'FontWeight', 'bold');
text(145.0, 2.8e-2, '-20 dB/dec', 'FontSize', 9.0, 'Color', colGray, 'FontWeight', 'bold');

grid on; box on;
set(ax3a, 'FontSize', 10, 'LineWidth', 0.9, 'TickDir', 'out', 'Color', 'w');
xlim([1e-1, 1e3]);
ylim([1e-4, 1e0]);
xlabel('Frequency [Hz]', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('One-Sided Angle PSD [mas^2/Hz]', 'FontSize', 10, 'FontWeight', 'bold');
title('(a) FGS 1st-Order LP Shaping Filter PSD / Bode (Fig. 2.36-2.37)', 'FontSize', 10.5, 'FontWeight', 'bold');
hLeg3a = legend(sprintf('Baseline 30 ms (f_c=%.2f Hz, %.2f mas)', feqNyq30, fgs30.sigma_NEA_mas), ...
                sprintf('Improved 20 ms (f_c=%.1f Hz, %.2f mas)', feqNyq20, fgs20.sigma_NEA_mas), ...
                'f_c = 16.67 Hz (33.3 Hz Sample)', ...
                'f_c = 25.00 Hz (50.0 Hz Sample)', ...
                'Location', 'southwest');
set(hLeg3a, 'FontSize', 8.2, 'Box', 'on', 'Color', 'w');

% (b2) 右下: 4 s 时域波形对比 (先于等比例散点图绘制，避免 gnuplot 全局纵横比串扰)
ax3b2 = axes('Position', [0.55, 0.12, 0.41, 0.25]);
dsTimIdx = 1:10:length(tdFgs30.t);
plot(tdFgs20.t(dsTimIdx), tdFgs20.z(1, dsTimIdx), '-', 'Color', [0.90, 0.45, 0.45], 'LineWidth', 0.7); hold on;
plot(tdFgs30.t(dsTimIdx), tdFgs30.z(1, dsTimIdx), '-', 'Color', colBlue, 'LineWidth', 0.8);
plot([0, 4], [ fgs30.sigma_NEA_mas,  fgs30.sigma_NEA_mas], '--', 'Color', colBlue, 'LineWidth', 1.1, 'HandleVisibility', 'off');
plot([0, 4], [-fgs30.sigma_NEA_mas, -fgs30.sigma_NEA_mas], '--', 'Color', colBlue, 'LineWidth', 1.1, 'HandleVisibility', 'off');
grid on; box on;
axis normal;
set(ax3b2, 'FontSize', 9.5, 'LineWidth', 0.9, 'TickDir', 'out', 'Color', 'w');
xlim([0, 4.0]);
ylim([-10.5, 15.5]);
xlabel('Time [s] (4 s Simulation, Fig. 2.38)', 'FontSize', 9.5, 'FontWeight', 'bold');
ylabel('X-Axis Noise [mas]', 'FontSize', 9.5, 'FontWeight', 'bold');
title('(b2) 4 s Time-Domain Centroid Noise Waveform (X-Axis)', 'FontSize', 10.2, 'FontWeight', 'bold');
hLeg3b2 = legend(sprintf('20 ms (RMS %.2f mas)', tdFgs20.rms_z(1)), ...
                 sprintf('30 ms (RMS %.2f mas)', tdFgs30.rms_z(1)), ...
                 'Location', 'northeast');
set(hLeg3b2, 'FontSize', 8.0, 'Box', 'on', 'Color', 'w');

% (b1) 右上: 双轴 X/Y 质心噪声散点与 1-sigma 统计圆（等比例方形区域，图例放右侧空白区）
ax3b1 = axes('Position', [0.55, 0.47, 0.24, 0.43]);
plot(tdFgs20.z(1, dsIdx20), tdFgs20.z(2, dsIdx20), '.', 'Color', [0.94, 0.62, 0.62], 'MarkerSize', 3.5); hold on;
plot(tdFgs30.z(1, dsIdx30), tdFgs30.z(2, dsIdx30), '.', 'Color', [0.55, 0.76, 0.95], 'MarkerSize', 3.5);
plot(fgs20.sigma_NEA_mas * cos(angCirVec), fgs20.sigma_NEA_mas * sin(angCirVec), '--', 'Color', colRed,  'LineWidth', 1.9);
plot(fgs30.sigma_NEA_mas * cos(angCirVec), fgs30.sigma_NEA_mas * sin(angCirVec), '-',  'Color', colBlue, 'LineWidth', 1.9);
grid on; box on;
axis equal;
set(ax3b1, 'FontSize', 9.5, 'LineWidth', 0.9, 'TickDir', 'out', 'Color', 'w');
xlim([-10.5, 10.5]);
ylim([-10.5, 10.5]);
xlabel('FGS X-Axis Centroid Noise [mas]', 'FontSize', 9.5, 'FontWeight', 'bold');
ylabel('FGS Y-Axis Noise [mas]', 'FontSize', 9.5, 'FontWeight', 'bold');
title('(b1) 2-Axis Scatter and 1-\sigma Circles (4 s)', 'FontSize', 10.2, 'FontWeight', 'bold');
hLeg3b1 = legend('20 ms Samples', '30 ms Samples', ...
    sprintf('20 ms 1-\\sigma (%.2f mas)', fgs20.sigma_NEA_mas), ...
    sprintf('30 ms 1-\\sigma (%.2f mas)', fgs30.sigma_NEA_mas), ...
    'Location', 'northeastoutside');
set(hLeg3b1, 'FontSize', 8.0, 'Box', 'on', 'Color', 'w');

outPng3 = fullfile(outDir, 'fig_d03_fgs_step.png');
print(hFig3, outPng3, '-dpng', '-r200');
if is_octave()
    close(hFig3);
end
fprintf('    [OK] 已保存: %s\n\n', outPng3);

fprintf('=========================================================================\n');
fprintf('  [ALL DONE] 补充包 A 全部 3 张论文级高清过程图已生成至: %s\n', outDir);
fprintf('=========================================================================\n');
