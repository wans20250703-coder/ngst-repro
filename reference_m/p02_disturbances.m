% P02_DISTURBANCES 分区 2 主程序: NGST 多源动态扰动库统一集成与论文级可视化
%
% 论文章节与公式出处:
%   de Weck & Miller (1999), Ch. 2.3.2-2.3.6, Ch. 3.2 (图 3.7), Ch. 4.1 (式 4.4-4.5)
%   - SYS_d1 (Cryo): BAe 80K 制冷机 (64 状态, 4 路独立白噪声 -> Fx, Fy, Fz, Mz), 式(2.68)/(2.71)
%   - SYS_d2 (RWA) : 4 轮金字塔飞轮组 (36 状态级联良态, 6 路独立白噪声 -> Fx..Mz), 式(2.100)/(2.118)/(4.4)
%   - SYS_d3 (FGS) : 精细导星传感器噪声 (2 状态, 2 路独立白噪声 -> X, Y [焦面 m]), 式(2.121)/(2.129)
%   - 总装模型 SYS_d_all: 102 状态, 12 路统计独立单位白噪声, 12 维扰动输出
%
% 严格兼容 MATLAB R2015a 与 GNU Octave 7.3+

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

outFigDir = fullfile(rootDir, 'results_batch2');
if ~exist(outFigDir, 'dir')
    mkdir(outFigDir);
end

fprintf('=========================================================================\n');
fprintf('  NGST 复现工程 [分区 2 / 6]: 多源动态扰动库统一集成与总师验收\n');
fprintf('=========================================================================\n\n');

%% 1. 构建三类基准扰动子系统（Ch. 2.3.2-2.3.6, Ch. 4.1）
cryo   = build_cryo_model();
rwaPsd = build_rwa_psd();
rwaWb  = fit_rwa_wideband(rwaPsd);
fgs    = build_fgs_model();

%% 2. 装配 102 状态 / 12 路独立输入总扰动块 SYS_d_all（供后续分区直接加载）
A_d = blkdiag(cryo.A_d1, rwaWb.A_d2, fgs.A_d3);
B_d = blkdiag(cryo.B_d1, rwaWb.B_d2, fgs.B_d3);
C_d = blkdiag(cryo.C_d1, rwaWb.C_d2, fgs.C_d3_m); % FGS 输出单位为焦面位移 [m]
D_d = zeros(12, 12);

condAll = check_conditioning(A_d, 'SYS_d_all (102 states)');
lyapAll = solve_lyap_rms(A_d, B_d, C_d);

assert(size(A_d, 1) == 102 && size(B_d, 2) == 12 && size(C_d, 1) == 12, 'SYS_d_all dim mismatch');
assert(condAll.is_stable, 'SYS_d_all unstable');
assert(condAll.cond_num < 1e4, 'SYS_d_all ill-conditioned');

% 验证 12 路输出协方差矩阵严格对角（三源 12 通道完全统计独立）
offCovMat = lyapAll.Sigma_z - diag(diag(lyapAll.Sigma_z));
assert(norm(offCovMat, 'fro') < 1e-12, 'Disturbance channels unexpectedly correlated!');

fprintf('[1] 102 状态总扰动块 SYS_d_all 集成检验:\n');
fprintf('    维度: A_d = %dx%d, B_d = %dx%d, C_d = %dx%d\n', ...
    size(A_d, 1), size(A_d, 2), size(B_d, 1), size(B_d, 2), size(C_d, 1), size(C_d, 2));
fprintf('    稳定性: %d (max Re(eig) = %.4e), 总条件数 cond(A_d) = %.2f\n', ...
    condAll.is_stable, condAll.max_real_eig, condAll.cond_num);
fprintf('    非对角互协方差范数: %.3e (严格不相关)\n\n', norm(offCovMat, 'fro'));

chLabelCell = {'CRYO Fx [N]', 'CRYO Fy [N]', 'CRYO Fz [N]', 'CRYO Mz [Nm]', ...
               'RWA Fx [N]',  'RWA Fy [N]',  'RWA Fz [N]',  'RWA Mx [Nm]', 'RWA My [Nm]', 'RWA Mz [Nm]', ...
               'FGS X [m]',   'FGS Y [m]'};
fprintf('[2] 12 通道基准扰动 Lyapunov RMS 汇总:\n');
for chIdx = 1:12
    fprintf('    %2d. %-14s : %.6e\n', chIdx, chLabelCell{chIdx}, lyapAll.rms_vec(chIdx));
end
fprintf('\n');

%% 3. 计算高分辨率频率网格 PSD 与累计 RMS 曲线（在谐波峰与截断边处加密）
feqBaseGrid = logspace(-2, 3, 1400);
% 在 Cryo 8 阶谐波峰值周围局部加密以准确刻画窄带尖峰与累计能量台阶
feqCryoRef = [];
for harmIdx = 1:length(cryo.harm_freqs)
    feqPk      = cryo.harm_freqs(harmIdx);
    bwHalf     = feqPk * cryo.params.zeta_h;
    feqLoc     = feqPk + bwHalf * linspace(-8.0, 8.0, 25);
    feqCryoRef = [feqCryoRef, feqLoc]; %#ok<AGROW>
end
% 在 RWA 锯齿截断台阶附近加密
harmRwaAll = unique([rwaPsd.rwa.F_rad.h, rwaPsd.rwa.F_axi.h, rwaPsd.rwa.M_tor.h]);
feqRwaMax  = (rwaPsd.opts.R0 + rwaPsd.opts.dR) / 60.0;
feqRwaEdge = [harmRwaAll * feqRwaMax - 1e-3, harmRwaAll * feqRwaMax, harmRwaAll * feqRwaMax + 1e-3];

feqPlotVec = unique(sort([feqBaseGrid, feqCryoRef, feqRwaEdge]));
feqPlotVec = feqPlotVec(feqPlotVec >= 1e-2 & feqPlotVec <= 1e3);
numFeqPlot = length(feqPlotVec);

psdCryoMat   = zeros(4, numFeqPlot);
psdRwaEmpMat = zeros(6, numFeqPlot);
psdRwaFitMat = zeros(6, numFeqPlot);
psdFgsMat    = zeros(2, numFeqPlot);

for feqIdx = 1:numFeqPlot
    feqCur = feqPlotVec(feqIdx);
    psdCryoMat(:, feqIdx)   = real(diag(cryo.S_ww_one_handle(feqCur)));
    psdRwaEmpMat(:, feqIdx) = real(diag(rwaPsd.S_ww_one_handle(feqCur)));
    psdRwaFitMat(:, feqIdx) = real(diag(rwaWb.S_fit_one_handle(feqCur)));
    psdFgsMat(:, feqIdx)    = real(diag(fgs.S_ww_one_m(feqCur)));
end

% 计算归一化累计 RMS 贡献率 [%] (用于下部左图)
cumCryoFz = sqrt(cumtrapz(feqPlotVec, psdCryoMat(3, :)))   / lyapAll.rms_vec(3)  * 100.0;
cumRwaFx  = sqrt(cumtrapz(feqPlotVec, psdRwaEmpMat(1, :))) / rwaPsd.rms_analytic(1) * 100.0;
cumRwaFit = sqrt(cumtrapz(feqPlotVec, psdRwaFitMat(1, :))) / lyapAll.rms_vec(5)  * 100.0;
cumFgsX   = sqrt(cumtrapz(feqPlotVec, psdFgsMat(1, :)))    / lyapAll.rms_vec(11) * 100.0;

% 计算 FGS 图 2.36 曲线: NEA [mas] vs T_int [ms] (用于下部右图)
timFgsMsVec = linspace(5.0, 50.0, 200);
neaFgsCurve = fgs.eval_nea_mas(timFgsMsVec * 1e-3);
neaAt30Ms   = fgs.eval_nea_mas(0.030);
neaAt20Ms   = fgs.eval_nea_mas(0.020);

%% 4. 论文级三分区组合图表（复现图 3.7 + 累计 RMS + 图 2.36，白底，-r200 高清导出）
figVis = 'on';
if is_octave()
    figVis = 'off';
end

% 论文级学术配色（RGB 三元组，严格兼容 MATLAB R2015a）
colCryoFz  = [0.80, 0.14, 0.16];  % 深红: Cryo 轴向主扰动 Fz
colCryoLat = [0.92, 0.56, 0.50];  % 浅红: Cryo 侧向 Fx/Fy/Mz
colRwaEmp  = [0.00, 0.32, 0.65];  % 深蓝: RWA 经验锯齿宽带 Fx
colRwaFit  = [0.12, 0.60, 0.80];  % 青蓝: RWA 6 阶级联过包络拟合
colRwaMx   = [0.42, 0.35, 0.72];  % 紫蓝: RWA 合成力矩 Mx (含 r x F)
colFgs     = [0.10, 0.55, 0.28];  % 森林绿: FGS 焦面一阶低通噪声

hFig = figure('Name', 'Batch 2: NGST 12-Ch Disturbances PSD (Fig. 3.7/2.36)', 'Visible', figVis, 'Color', 'w', 'Position', [120, 60, 1120, 780]);
set(hFig, 'PaperPositionMode', 'auto');

% --- 上部主图: 12 通道综合扰动单边 PSD (复现论文图 3.7) ---
axTop = subplot(2, 1, 1);
loglog(feqPlotVec, max(1e-22, psdCryoMat(3, :)),   '-',  'Color', colCryoFz,  'LineWidth', 1.4); hold on;
loglog(feqPlotVec, max(1e-22, psdCryoMat(1, :)),   '-',  'Color', colCryoLat, 'LineWidth', 0.9);
loglog(feqPlotVec, max(1e-22, psdRwaEmpMat(1, :)), '-',  'Color', colRwaEmp,  'LineWidth', 1.5);
loglog(feqPlotVec, max(1e-22, psdRwaFitMat(1, :)), '--', 'Color', colRwaFit,  'LineWidth', 1.3);
loglog(feqPlotVec, max(1e-22, psdRwaEmpMat(4, :)), '-.', 'Color', colRwaMx,   'LineWidth', 1.2);
loglog(feqPlotVec, max(1e-22, psdFgsMat(1, :)),    '-',  'Color', colFgs,     'LineWidth', 1.6);
% 叠加其余次要通道（不重复入图例）
loglog(feqPlotVec, max(1e-22, psdCryoMat(4, :)),   ':',  'Color', colCryoLat, 'LineWidth', 0.8, 'HandleVisibility', 'off');
loglog(feqPlotVec, max(1e-22, psdRwaEmpMat(2, :)), ':',  'Color', colRwaEmp,  'LineWidth', 0.8, 'HandleVisibility', 'off');

grid on; box on;
set(axTop, 'FontSize', 10, 'LineWidth', 0.9, 'TickDir', 'out', 'Color', 'w', ...
    'YTick', 10 .^ (-16:3:2));
xlim([1e-2, 1e3]);
ylim([1e-17, 1e4]);
xlabel('Frequency [Hz]', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('One-Sided PSD [N^2/Hz, (Nm)^2/Hz, m^2/Hz]', 'FontSize', 10, 'FontWeight', 'bold');
title('NGST 12-Channel Onboard Disturbance PSDs (Thesis Fig. 3.7: Cryo Narrowband / RWA Sawtooth / FGS Low-Pass)', ...
    'FontSize', 11, 'FontWeight', 'bold');
hLegTop = legend('CRYO Fz (BAe 80K, 0.530 N)', ...
                 'CRYO Fx (Lateral, 0.050 N)', ...
                 'RWA Fx (4-Whl Sawtooth, 0.208 N)', ...
                 'RWA Fx Fit (6th-Ord Cascaded)', ...
                 'RWA Mx (w/ r x F, 0.129 Nm)', ...
                 'FGS X/Y (Focal Plane, 2.19 \mum)', ...
                 'Location', 'northwest');
set(hLegTop, 'FontSize', 8.5, 'Box', 'on', 'Color', 'w');

% --- 下部左图: 三类扰动归一化累计 RMS 能量分布 ---
axBotL = subplot(2, 2, 3);
semilogx(feqPlotVec, cumCryoFz, '-',  'Color', colCryoFz, 'LineWidth', 1.5); hold on;
semilogx(feqPlotVec, cumRwaFx,  '-',  'Color', colRwaEmp, 'LineWidth', 1.5);
semilogx(feqPlotVec, cumRwaFit, '--', 'Color', colRwaFit, 'LineWidth', 1.3);
semilogx(feqPlotVec, cumFgsX,   '-',  'Color', colFgs,    'LineWidth', 1.5);
grid on; box on;
set(axBotL, 'FontSize', 9.5, 'LineWidth', 0.9, 'TickDir', 'out', 'Color', 'w');
xlim([1e-1, 1e3]);
ylim([0, 105]);
xlabel('Frequency [Hz]', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('Cumulative RMS [% of Total]', 'FontSize', 10, 'FontWeight', 'bold');
title('Normalized Cumulative RMS Energy Contribution', 'FontSize', 10.5, 'FontWeight', 'bold');
hLegBotL = legend('CRYO Fz (40-320 Hz)', ...
                  'RWA Fx (Empirical)', ...
                  'RWA Fx (6th-Ord Fit)', ...
                  'FGS X (30 ms LP)', ...
                  'Location', 'northwest');
set(hLegBotL, 'FontSize', 8.5, 'Box', 'on', 'Color', 'w');

% --- 下部右图: FGS 噪声等效角 NEA vs 积分时间 (复现论文图 2.36) ---
axBotR = subplot(2, 2, 4);
plot(timFgsMsVec, neaFgsCurve, '-', 'Color', colFgs, 'LineWidth', 1.8); hold on;
plot(30.0, neaAt30Ms, 'o', 'Color', colCryoFz, 'MarkerFaceColor', colCryoFz, 'MarkerSize', 6.5);
plot(20.0, neaAt20Ms, 's', 'Color', colRwaEmp, 'MarkerFaceColor', colRwaEmp, 'MarkerSize', 6.5);
text(31.2, neaAt30Ms + 0.35, sprintf('Nominal: 30 ms, %.2f mas', neaAt30Ms), ...
    'FontSize', 8.5, 'Color', colCryoFz, 'FontWeight', 'bold');
text(21.2, neaAt20Ms + 0.40, sprintf('Improved: 20 ms, %.2f mas', neaAt20Ms), ...
    'FontSize', 8.5, 'Color', colRwaEmp, 'FontWeight', 'bold');
grid on; box on;
set(axBotR, 'FontSize', 9.5, 'LineWidth', 0.9, 'TickDir', 'out', 'Color', 'w');
xlim([5, 50]);
ylim([1.5, 6.8]);
xlabel('FGS Integration Time T_{int} [ms]', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('Noise Equivalent Angle NEA [mas]', 'FontSize', 10, 'FontWeight', 'bold');
title('FGS Photon and Readout Noise Curve (Thesis Fig. 2.36)', 'FontSize', 10.5, 'FontWeight', 'bold');
hLegBotR = legend('FGS NEA (M_K=16.5, D=8 m)', ...
                  'Baseline (33.3 Hz)', ...
                  'Improved (50.0 Hz)', ...
                  'Location', 'northeast');
set(hLegBotR, 'FontSize', 8.5, 'Box', 'on', 'Color', 'w');

outPngPath = fullfile(outFigDir, 'fig_batch2_all_disturbances_psd.png');
print(hFig, outPngPath, '-dpng', '-r200');

% 保存扰动总装矩阵供后续 Batch 5/6 直接加载（变量名保持严格不变）
save(fullfile(outFigDir, 'ngst_disturbances_nominal.mat'), 'A_d', 'B_d', 'C_d', 'D_d');
fprintf('[PASS] 分区 2 统一集成验收全部通过！高清图 (-r200) 与 .mat 已保存至: %s\n', outFigDir);
