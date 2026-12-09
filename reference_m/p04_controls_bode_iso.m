% P04_CONTROLS_BODE_ISO 补充包 C：控制系统 Bode、隔振器传递率与 3-DOF 极零点/时域过程图
%
% 功能简述:
%   复用 controls/、dof3/、fem/ 与 solvers/ 现有模块，采用纯矩阵频响公式
%   (j*w*I - A)\B 计算并绘制 NGST 低带宽 ADCS 姿态开环伯德图、高带宽 FSM
%   灵敏度/互补灵敏度伯德图、6 轴二阶 RWA 隔振器传递率族，以及 3-DOF 光机
%   基准系统开/闭环极零点分布、5 s 时域随机响应波形与归一化滑动 RMS 收敛曲线。
% 对应论文:
%   de Weck & Miller (1999):
%   - Ch. 2.5.2 (p.110-111, 图 2.54) & Ch. 5.3 (图 5.11): ADCS 无源滚降姿控环
%   - Ch. 2.5.3 (p.112-115, 图 2.47-2.50, 式 2.161-2.163): FSM 灵敏度 S/T 特性
%   - Ch. 6.2.2 (p.176-178, 图 6.6, 式 6.3): 6 轴二阶 RWA 隔振器传递率族
%   - Ch. 2.6.1 & Ch. 3.1 (图 3.5, 表 3.2, 式 3.1-3.8): 3-DOF 极零点与时域仿真
% 输入/输出:
%   无命令行输入；在 results_details/ 目录下输出 2 幅 200 DPI 论文级 PNG 过程图:
%   1) results_details/fig_d07_controls_bode_iso.png
%   2) results_details/fig_d08_3dof_pz_time.png
% 兼容声明:
%   严格兼容 MATLAB R2015a 与 GNU Octave 7.3+（纯脚本、单引号、无链式索引、GBK 编码）。

clear; clc;
if ~isappdata(0, 'NGST_RUN_ALL')
    close all;
end

%% 0. 工程路径与输出目录初始化
rootDir = fileparts(mfilename('fullpath'));
addpath(fullfile(rootDir, 'utils'));
addpath(fullfile(rootDir, 'solvers'));
addpath(fullfile(rootDir, 'fem'));
addpath(fullfile(rootDir, 'controls'));
addpath(fullfile(rootDir, 'dof3'));

if is_octave()
    pkg load control;
end

figOutDir = fullfile(rootDir, 'results_details');
if ~exist(figOutDir, 'dir')
    mkdir(figOutDir);
end

fprintf('=========================================================================\n');
fprintf('  NGST 复现工程 [补充包 C]：控制系统 Bode、隔振器传递率与 3-DOF 过程图\n');
fprintf('=========================================================================\n\n');

%% 1. 加载 NGST 有限元模型并构建 ADCS 低带宽姿控开环频响 (Ch. 2.5.2, 式 2.155-2.158)
fem = build_ngst810_fem();
modOpts = struct();
modOpts.n_modes       = 150;
modOpts.zeta_global   = 0.001;
modOpts.drop_trans_rb = true;
modOpts.compute_mac   = false;
modesRed = solve_ngst_modes(fem, modOpts);

adcs = build_adcs_controller(modesRed);
adcsStNum   = adcs.n_states;
eyeAdcsMat  = eye(adcsStNum);
invInertMat = adcs.G_rb;

% 纯矩阵公式计算 ADCS 刚体单轴开环传递函数 L_ADCS(jw) = K(jw) * G_rb(jw) (0.001-10 Hz)
adcsFeqVec  = logspace(-3, 1, 2000);
adcsRadVec  = 2.0 * pi * adcsFeqVec;
adcsFeqNum  = length(adcsFeqVec);
adcsLoopVec = zeros(1, adcsFeqNum);

for idxF = 1:adcsFeqNum
    sVal    = 1i * adcsRadVec(idxF);
    kFrfMat = adcs.C_k * ((sVal * eyeAdcsMat - adcs.A_k) \ adcs.B_k);
    gRbMat  = [invInertMat / (sVal^2); invInertMat / sVal];
    lMat    = kFrfMat * gRbMat;
    adcsLoopVec(idxF) = lMat(1, 1);
end

adcsMagDbVec = 20.0 * log10(abs(adcsLoopVec));
adcsPhDegVec = unwrap(angle(adcsLoopVec)) * (180.0 / pi);
while adcsPhDegVec(1) > -90.0
    adcsPhDegVec = adcsPhDegVec - 360.0;
end

% 提取剪切频率 f_gc 与相角裕度 PM
gcIdx       = find(adcsMagDbVec <= 0.0, 1, 'first');
adcsFgcHz   = adcsFeqVec(gcIdx);
adcsPhGc    = adcsPhDegVec(gcIdx);
adcsPmDeg   = 180.0 + adcsPhGc;
adcsRoHz    = adcs.params.f_rolloff_hz;
[~, roIdx]  = min(abs(adcsFeqVec - adcsRoHz));
adcsRoMagDb = adcsMagDbVec(roIdx);

fprintf('[1] ADCS 姿态控制环频响特征 (式 2.155-2.158):\n');
fprintf('    f_gc = %.4f Hz, f_rolloff = %.2f Hz, PM = %.2f deg, min(phase) = %.2f deg\n\n', ...
    adcsFgcHz, adcsRoHz, adcsPmDeg, min(adcsPhDegVec));

%% 2. 构建 FSM 高带宽视轴控制器并计算闭环 S(jw) 与 T(jw) (Ch. 2.5.3, 式 2.161-2.163)
fsm = build_fsm_controller();
eye6Mat = eye(fsm.n_states);
eye2Mat = eye(2);

% 纯矩阵公式计算 S(jw) = (I + G_c(jw))^-1 与 T(jw) = S(jw) * G_c(jw) (0.01-200 Hz)
fsmFeqVec = logspace(-2, log10(200.0), 2500);
fsmRadVec = 2.0 * pi * fsmFeqVec;
fsmFeqNum = length(fsmFeqVec);
fsmSMagDb = zeros(1, fsmFeqNum);
fsmTMagDb = zeros(1, fsmFeqNum);

for idxF = 1:fsmFeqNum
    sVal  = 1i * fsmRadVec(idxF);
    gcMat = fsm.C_l * ((sVal * eye6Mat - fsm.A_l) \ fsm.B_l);
    sMat  = (eye2Mat + gcMat) \ eye2Mat;
    tMat  = sMat * gcMat;
    fsmSMagDb(idxF) = 20.0 * log10(abs(sMat(1, 1)));
    fsmTMagDb(idxF) = 20.0 * log10(abs(tMat(1, 1)));
end

% 提取关键指标点
s001Db = fsmSMagDb(1);
[sPkDb, sPkIdx] = max(fsmSMagDb);
sPkFeq = fsmFeqVec(sPkIdx);

sbwIdx   = find(fsmSMagDb >= -3.0, 1, 'first');
fsmSbwHz = fsmFeqVec(sbwIdx);
tbwIdx   = find(fsmTMagDb >= -3.0, 1, 'last');
fsmTbwHz = fsmFeqVec(tbwIdx);

fprintf('[2] FSM 精细指向闭环 S/T 频响特征 (式 2.161-2.163):\n');
fprintf('    |S(0.01 Hz)| = %.2f dB, S -3dB = %.2f Hz, Peak |S| = %+.2f dB @ %.2f Hz, T -3dB = %.2f Hz\n\n', ...
    s001Db, fsmSbwHz, sPkDb, sPkFeq, fsmTbwHz);

%% 3. 构建 RWA 6 轴二阶隔振器传递率族 (Ch. 6.2.2, 式 6.3)
isoFeqList  = [1.0, 2.0, 5.0, 10.0, 15.0];
isoDampVal  = 0.20;
isoNum      = length(isoFeqList);
isoFeqVec   = logspace(log10(0.2), log10(200.0), 1000);
isoRadVec   = 2.0 * pi * isoFeqVec;
isoFeqNum   = length(isoFeqVec);
isoMagDbMat = zeros(isoNum, isoFeqNum);
eye12Mat    = eye(12);

for idxIso = 1:isoNum
    isoSys = build_rwa_isolator(isoFeqList(idxIso), isoDampVal);
    for idxF = 1:isoFeqNum
        sVal = 1i * isoRadVec(idxF);
        % 纯矩阵公式评估单轴传递率 G_iso(jw) = C_iso * (jw*I - A_iso)\B_iso
        gIsoMat = isoSys.C_iso * ((sVal * eye12Mat - isoSys.A_iso) \ isoSys.B_iso);
        isoMagDbMat(idxIso, idxF) = 20.0 * log10(abs(gIsoMat(1, 1)));
    end
end

[iso15PkDb, iso15PkIdx] = max(isoMagDbMat(isoNum, :));
iso15PkFeq = isoFeqVec(iso15PkIdx);

fprintf('[3] RWA 6 轴二阶隔振器传递率族 (式 6.3, zeta_iso = %.2f):\n', isoDampVal);
fprintf('    f_iso = [1, 2, 5, 10, 15] Hz, 15 Hz 共振峰 = %+.2f dB @ %.2f Hz\n\n', ...
    iso15PkDb, iso15PkFeq);

%% 4. 3-DOF 基准模型极零点分析与时域随机响应仿真 (Ch. 2.6.1 & Ch. 3.1)
mdl3 = build_3dof_model();

% 4.1 极点与传输零点 (Rosenbrock 广义特征值法，无工具箱依赖)
polOlVec = eig(mdl3.ozw.A);
polClVec = eig(mdl3.czw.A);

nOlSt    = size(mdl3.ozw.A, 1);
rosOlA   = [mdl3.ozw.A, mdl3.ozw.B; mdl3.ozw.C, mdl3.ozw.D];
rosOlB   = [eye(nOlSt), zeros(nOlSt, 1); zeros(1, nOlSt), 0.0];
zerOlRaw = eig(rosOlA, rosOlB);
zerOlVec = zerOlRaw(isfinite(zerOlRaw) & abs(zerOlRaw) < 1e6);

nClSt    = size(mdl3.czw.A, 1);
rosClA   = [mdl3.czw.A, mdl3.czw.B; mdl3.czw.C, mdl3.czw.D];
rosClB   = [eye(nClSt), zeros(nClSt, 1); zeros(1, nClSt), 0.0];
zerClRaw = eig(rosClA, rosClB);
zerClVec = zerClRaw(isfinite(zerClRaw) & abs(zerClRaw) < 1e6);

% 4.2 Lyapunov 精确解 (表 3.2 基准)
lyapOl    = solve_lyap_rms(mdl3.ozd.A, mdl3.ozd.B, mdl3.ozd.C);
lyapCl    = solve_lyap_rms(mdl3.czd.A, mdl3.czd.B, mdl3.czd.C);
rmsLyapOl = lyapOl.rms_vec(1);
rmsLyapCl = lyapCl.rms_vec(1);

% 4.3 时域带限白噪声随机响应仿真 (总时长 15 s，取稳态 [5, 10] s 展示 5 s 窗口)
timTotSec = 15.0;
timTrnSec = 2.0;
timOlRes  = solve_time_ode(mdl3.ozd.A, mdl3.ozd.B, mdl3.ozd.C, mdl3.ozd.D, timTotSec, 2e-4, 102, timTrnSec);
timClRes  = solve_time_ode(mdl3.czd.A, mdl3.czd.B, mdl3.czd.C, mdl3.czd.D, timTotSec, 5e-5, 201, timTrnSec);

% 4.4 计算归一化累积滑动 RMS 收敛曲线 RMS(t) / RMS_Lyap
zOlVec   = timOlRes.z(1, :);
timOlVec = timOlRes.t;
cntOlVec = 1:length(zOlVec);
runRmsOl = sqrt(cumsum(zOlVec.^2) ./ cntOlVec) / rmsLyapOl;

zClVec   = timClRes.z(1, :);
timClVec = timClRes.t;
cntClVec = 1:length(zClVec);
runRmsCl = sqrt(cumsum(zClVec.^2) ./ cntClVec) / rmsLyapCl;

% 绘图降采样索引以兼顾波形细节与高清 PNG 渲染效率
winOlIdx  = find(timOlVec >= 5.0 & timOlVec <= 10.0);
winClIdx  = find(timClVec >= 5.0 & timClVec <= 10.0);
dsOlIdx   = winOlIdx(1:4:end);
dsClIdx   = winClIdx(1:10:end);

convOlIdx = find(timOlVec >= 0.2);
convOlIdx = convOlIdx(1:30:end);
convClIdx = find(timClVec >= 0.2);
convClIdx = convClIdx(1:120:end);

fprintf('[4] 3-DOF 极零点与时域仿真对标 (表 3.2):\n');
fprintf('    OL Lyapunov RMS = %.2f nm | Time-Domain RMS = %.2f nm (Ratio = %.3f)\n', ...
    rmsLyapOl, timOlRes.rms_z(1), timOlRes.rms_z(1) / rmsLyapOl);
fprintf('    CL Lyapunov RMS = %.2f nm | Time-Domain RMS = %.2f nm (Ratio = %.3f)\n\n', ...
    rmsLyapCl, timClRes.rms_z(1), timClRes.rms_z(1) / rmsLyapCl);

%% 5. 论文级高清绘图配置
figVis = 'on';
if is_octave()
    figVis = 'off';
end

colBlue   = [0.00, 0.32, 0.65];
colRed    = [0.80, 0.16, 0.16];
colGreen  = [0.08, 0.55, 0.28];
colOrange = [0.85, 0.42, 0.05];
colPurple = [0.48, 0.18, 0.62];
colGray   = [0.45, 0.45, 0.45];
fontSz    = 10;
titleSz   = 11;

%% 6. 图 D07：ADCS 开环 Bode、FSM S/T Bode 与 RWA 隔振器传递率族 (2x2)
hFig1 = figure('Name', 'Detail 2.5: ADCS, FSM S/T Bode & RWA Isolator Family (Fig. 2.47-2.50/Eq. 6.3)', ...
    'Visible', figVis, 'Color', 'w', 'Position', [50, 50, 1220, 840], 'PaperPositionMode', 'auto');

% --- (a) ADCS 开环幅频图 (0.001 - 10 Hz) ---
subplot(2, 2, 1);
semilogx(adcsFeqVec, adcsMagDbVec, '-', 'Color', colBlue, 'LineWidth', 1.8); hold on;
semilogx([1e-3, 1e1], [0.0, 0.0], '--', 'Color', colGray, 'LineWidth', 1.1);
semilogx([adcsFgcHz, adcsFgcHz], [-100.0, 0.0], ':', 'Color', colGreen, 'LineWidth', 1.3);
semilogx([adcsRoHz, adcsRoHz], [-100.0, adcsRoMagDb], ':', 'Color', colOrange, 'LineWidth', 1.3);
semilogx(adcsFgcHz, 0.0, 'o', 'Color', colGreen, 'MarkerFaceColor', colGreen, 'MarkerSize', 6);
semilogx(adcsRoHz, adcsRoMagDb, 's', 'Color', colOrange, 'MarkerFaceColor', colOrange, 'MarkerSize', 6);
grid on; box on;
set(gca, 'FontSize', fontSz, 'LineWidth', 0.9);
xlim([1e-3, 1e1]);
ylim([-100.0, 70.0]);
xlabel('Frequency [Hz]', 'FontSize', fontSz);
ylabel('Magnitude |L_{ADCS}(j\omega)| [dB]', 'FontSize', fontSz);
title('(a) ADCS Open-Loop Magnitude (Ch. 2.5.2)', 'FontSize', titleSz);
text(adcsFgcHz * 1.45, 24.0, sprintf('f_{gc} = %.3f Hz', adcsFgcHz), ...
    'Color', colGreen, 'FontSize', 9, 'FontWeight', 'bold');
text(adcsFgcHz * 1.45, 11.0, sprintf('PM = %.1f deg', adcsPmDeg), ...
    'Color', colGreen, 'FontSize', 9, 'FontWeight', 'bold');
text(adcsRoHz * 1.55, adcsRoMagDb + 13.0, '1st-Order Roll-off', ...
    'Color', colOrange, 'FontSize', 9, 'FontWeight', 'bold');
text(adcsRoHz * 1.55, adcsRoMagDb + 2.0, sprintf('f_1 = %.2f Hz', adcsRoHz), ...
    'Color', colOrange, 'FontSize', 9, 'FontWeight', 'bold');
text(1.4e-3, 6.0, '0 dB', 'Color', colGray, 'FontSize', 9);

% --- (b) ADCS 开环相频图 (0.001 - 10 Hz) ---
subplot(2, 2, 2);
semilogx(adcsFeqVec, adcsPhDegVec, '-', 'Color', colBlue, 'LineWidth', 1.8); hold on;
semilogx([1e-3, 1e1], [-180.0, -180.0], '--', 'Color', colRed, 'LineWidth', 1.3);
semilogx([adcsFgcHz, adcsFgcHz], [-180.0, adcsPhGc], '-', 'Color', colGreen, 'LineWidth', 2.2);
semilogx(adcsFgcHz, adcsPhGc, 'o', 'Color', colGreen, 'MarkerFaceColor', colGreen, 'MarkerSize', 6);
semilogx(adcsFgcHz, -180.0, 'v', 'Color', colGreen, 'MarkerFaceColor', colGreen, 'MarkerSize', 5);
semilogx([adcsRoHz, adcsRoHz], [-200.0, -108.0], ':', 'Color', colOrange, 'LineWidth', 1.2);
grid on; box on;
set(gca, 'FontSize', fontSz, 'LineWidth', 0.9, 'YTick', [-200, -180, -160, -140, -120, -100]);
xlim([1e-3, 1e1]);
ylim([-200.0, -105.0]);
xlabel('Frequency [Hz]', 'FontSize', fontSz);
ylabel('Phase L_{ADCS}(j\omega) [deg]', 'FontSize', fontSz);
title('(b) ADCS Open-Loop Phase and Passive Stability (Fig. 5.11)', 'FontSize', titleSz);
text(adcsFgcHz * 1.35, -152.0, sprintf('PM = %.1f deg', adcsPmDeg), ...
    'Color', colGreen, 'FontSize', 9, 'FontWeight', 'bold');
text(adcsFgcHz * 1.35, -160.0, sprintf('(f_{gc} = %.3f Hz)', adcsFgcHz), ...
    'Color', colGreen, 'FontSize', 8.5);
text(1.3e-3, -188.0, '-180 deg Stability Boundary', 'Color', colRed, 'FontSize', 9, 'FontWeight', 'bold');
text(0.25, -118.0, 'Passive 1st-order roll-off:', 'Color', colBlue, 'FontSize', 8.5, 'FontWeight', 'bold');
text(0.25, -126.0, 'phase > -180 deg all freq', 'Color', colBlue, 'FontSize', 8.5);
text(0.25, -134.0, '(No CSI spillover at low \zeta)', 'Color', colBlue, 'FontSize', 8.5);

% --- (c) FSM 闭环灵敏度 |S| 与互补灵敏度 |T| (0.01 - 200 Hz) ---
subplot(2, 2, 3);
semilogx(fsmFeqVec, fsmSMagDb, '-', 'Color', colBlue, 'LineWidth', 1.8); hold on;
semilogx(fsmFeqVec, fsmTMagDb, '--', 'Color', colRed, 'LineWidth', 1.8);
semilogx([1e-2, 200.0], [0.0, 0.0], ':', 'Color', colGray, 'LineWidth', 1.0);
semilogx([1e-2, 200.0], [-3.0, -3.0], ':', 'Color', colGreen, 'LineWidth', 1.0);
semilogx(0.01, s001Db, 'o', 'Color', colBlue, 'MarkerFaceColor', colBlue, 'MarkerSize', 5);
semilogx(fsmSbwHz, -3.0, 's', 'Color', colBlue, 'MarkerFaceColor', colBlue, 'MarkerSize', 6);
semilogx(sPkFeq, sPkDb, '^', 'Color', colOrange, 'MarkerFaceColor', colOrange, 'MarkerSize', 6);
semilogx(fsmTbwHz, -3.0, 'd', 'Color', colRed, 'MarkerFaceColor', colRed, 'MarkerSize', 6);
grid on; box on;
set(gca, 'FontSize', fontSz, 'LineWidth', 0.9);
xlim([1e-2, 200.0]);
ylim([-65.0, 16.0]);
xlabel('Frequency [Hz]', 'FontSize', fontSz);
ylabel('Magnitude [dB]', 'FontSize', fontSz);
title('(c) FSM Closed-Loop |S(j\omega)| and |T(j\omega)| (Fig. 2.47-2.49)', 'FontSize', titleSz);
legend('|S(j\omega)| Base Motion Sens.', '|T(j\omega)| FGS Noise Trans.', 'Location', 'southwest');
text(0.014, s001Db + 4.5, sprintf('%.1f dB at 0.01 Hz', s001Db), ...
    'Color', colBlue, 'FontSize', 8.5, 'FontWeight', 'bold');
text(0.18, -14.0, sprintf('S -3dB = %.2f Hz', fsmSbwHz), ...
    'Color', colBlue, 'FontSize', 8.5, 'FontWeight', 'bold');
text(sPkFeq * 1.15, sPkDb + 4.0, sprintf('Waterbed +%0.2f dB', sPkDb), ...
    'Color', colOrange, 'FontSize', 8.5, 'FontWeight', 'bold');
text(19.0, -11.0, sprintf('T -3dB = %.2f Hz', fsmTbwHz), ...
    'Color', colRed, 'FontSize', 8.5, 'FontWeight', 'bold');

% --- (d) RWA 6 轴二阶隔振器传递率族 (0.2 - 200 Hz) ---
subplot(2, 2, 4);
% 绘制结构模态警示区 (12 - 30 Hz)
patch([12.0, 30.0, 30.0, 12.0], [-85.0, -85.0, 16.0, 16.0], [1.0, 0.90, 0.90], ...
    'EdgeColor', [0.88, 0.55, 0.55], 'LineStyle', ':'); hold on;

isoColMat   = [colBlue; colGreen; colPurple; colOrange; colRed];
isoStyCell  = {'-', '-', '-.', '--', '-'};
isoLgndCell = cell(1, isoNum);
hIsoLeg     = zeros(1, isoNum);
for idxIso = 1:isoNum
    hIsoLeg(idxIso) = semilogx(isoFeqVec, isoMagDbMat(idxIso, :), isoStyCell{idxIso}, ...
        'Color', isoColMat(idxIso, :), 'LineWidth', 1.7);
    isoLgndCell{idxIso} = sprintf('f_{iso} = %.0f Hz', isoFeqList(idxIso));
end
semilogx([0.2, 200.0], [0.0, 0.0], ':', 'Color', colGray, 'LineWidth', 1.0);
% -40 dB/dec 高频滚降参考斜率线 (置于 1 Hz 曲线下方空白处)
refFVec = [3.0, 30.0];
refMVec = [-34.0, -74.0];
semilogx(refFVec, refMVec, 'k--', 'LineWidth', 1.3);
semilogx(iso15PkFeq, iso15PkDb, 'o', 'Color', colRed, 'MarkerFaceColor', colRed, 'MarkerSize', 6);

grid on; box on;
set(gca, 'FontSize', fontSz, 'LineWidth', 0.9);
xlim([0.2, 200.0]);
ylim([-85.0, 16.0]);
xlabel('Frequency [Hz]', 'FontSize', fontSz);
ylabel('Transmissibility |T_{iso}(j\omega)| [dB]', 'FontSize', fontSz);
title('(d) RWA 6-Axis Isolator Family (\zeta = 0.20, Eq. 6.3)', 'FontSize', titleSz);
legend(hIsoLeg, isoLgndCell, 'Location', 'southwest');
text(2.4, -63.0, '-40 dB/dec', 'Color', 'k', 'FontSize', 9, 'FontWeight', 'bold');
text(34.0, 10.0, sprintf('15 Hz peak (+%.1f dB)', iso15PkDb), ...
    'Color', colRed, 'FontSize', 8.5, 'FontWeight', 'bold');
text(34.0, 3.0, 'near struct. modes', 'Color', colRed, 'FontSize', 8.5, 'FontWeight', 'bold');
text(12.6, -80.5, 'Struct. Mode Zone', 'Color', [0.75, 0.15, 0.15], 'FontSize', 8.5);

figPath1 = fullfile(figOutDir, 'fig_d07_controls_bode_iso.png');
print(hFig1, figPath1, '-dpng', '-r200');
if is_octave()
    close(hFig1);
end

%% 7. 图 D08：3-DOF 极零点分布与时域随机响应/RMS 收敛过程图 (2x2)
hFig2 = figure('Name', 'Detail 2.6-3.1: 3-DOF Pole-Zero Map & Time-Domain Response (Fig. 3.5)', ...
    'Visible', figVis, 'Color', 'w', 'Position', [80, 80, 1220, 840], 'PaperPositionMode', 'auto');

% --- (a) 3-DOF 开环 vs 闭环极点-零点分布图 ---
subplot(2, 2, 1);
plot([0.0, 0.0], [-280.0, 280.0], '--', 'Color', colGray, 'LineWidth', 1.1); hold on;
plot([-12.5, 1.8], [0.0, 0.0], ':', 'Color', colGray, 'LineWidth', 0.9);
hOlP = plot(real(polOlVec), imag(polOlVec), 'x', 'Color', colBlue, 'MarkerSize', 9, 'LineWidth', 1.8);
hOlZ = plot(real(zerOlVec), imag(zerOlVec), 'o', 'Color', colBlue, 'MarkerSize', 8, 'LineWidth', 1.4);
hClP = plot(real(polClVec), imag(polClVec), '+', 'Color', colRed, 'MarkerSize', 9, 'LineWidth', 1.8);
hClZ = plot(real(zerClVec), imag(zerClVec), 's', 'Color', colRed, 'MarkerSize', 7, 'LineWidth', 1.4);
% 标注 Mode 3 闭环左移/刚化趋势指示线
plot([-1.1538, -6.0219], [230.76, 270.0], '-', 'Color', colRed, 'LineWidth', 1.4);
plot(-6.0219, 270.0, '^', 'Color', colRed, 'MarkerFaceColor', colRed, 'MarkerSize', 6);
grid on; box on;
set(gca, 'FontSize', fontSz, 'LineWidth', 0.9);
xlim([-12.5, 1.8]);
ylim([-280.0, 280.0]);
xlabel('Real Axis Re(s) [rad/s]', 'FontSize', fontSz);
ylabel('Imaginary Axis Im(s) [rad/s]', 'FontSize', fontSz);
title('(a) 3-DOF Open- vs Closed-Loop Pole-Zero Map', 'FontSize', titleSz);
legend([hOlP, hOlZ, hClP, hClZ], {'OL Poles', 'OL Zeros', 'CL Poles', 'CL Zeros'}, ...
    'Location', 'southwest');
text(-5.2, 42.0, 'RB ACS (1 Hz)', 'Color', colBlue, 'FontSize', 8.5, 'HorizontalAlignment', 'center');
text(-12.1, 182.0, 'Mode 2 (30.0 Hz, cancel)', 'Color', colBlue, 'FontSize', 8.5);
text(-12.1, 222.0, 'OL Mode 3 (-1.15 \pm 231j)', 'Color', colBlue, 'FontSize', 8.5);
text(-12.1, 258.0, 'CL Mode 3 -> -6.02 \pm 2776j (442 Hz)', 'Color', colRed, 'FontSize', 8.5, 'FontWeight', 'bold');
text(-10.0, -36.0, 'CL Zero (-10)', 'Color', colRed, 'FontSize', 8.5, 'HorizontalAlignment', 'center');
text(-0.4, -36.0, 'CL Pole (-0.26)', 'Color', colRed, 'FontSize', 8.5, 'HorizontalAlignment', 'right');

% --- (b) 3-DOF 开环 OPD 时域随机响应波形 (5 s 窗口) ---
subplot(2, 2, 2);
plot(timOlVec(dsOlIdx), zOlVec(dsOlIdx), '-', 'Color', colBlue, 'LineWidth', 0.8); hold on;
plot([5.0, 10.0], [ rmsLyapOl,  rmsLyapOl], '--', 'Color', colOrange, 'LineWidth', 1.4);
plot([5.0, 10.0], [-rmsLyapOl, -rmsLyapOl], '--', 'Color', colOrange, 'LineWidth', 1.4);
grid on; box on;
set(gca, 'FontSize', fontSz, 'LineWidth', 0.9);
xlim([5.0, 10.0]);
ylim([-17000.0, 17500.0]);
xlabel('Time [s]', 'FontSize', fontSz);
ylabel('Open-Loop OPD z_{OL}(t) [nm]', 'FontSize', fontSz);
title('(b) 3-DOF Open-Loop OPD Response (5 s Window, Fig. 3.5)', 'FontSize', titleSz);
legend(sprintf('OL OPD (Sim RMS = %.0f nm)', timOlRes.rms_z(1)), ...
       sprintf('\\pm1\\sigma Lyap (\\pm%.0f nm)', rmsLyapOl), 'Location', 'northwest');

% --- (c) 3-DOF 闭环 OPD 时域随机响应波形 (同 5 s 窗口) ---
subplot(2, 2, 3);
plot(timClVec(dsClIdx), zClVec(dsClIdx), '-', 'Color', colGreen, 'LineWidth', 0.8); hold on;
plot([5.0, 10.0], [ 116.0,  116.0], '--', 'Color', colRed, 'LineWidth', 1.5);
plot([5.0, 10.0], [-116.0, -116.0], '--', 'Color', colRed, 'LineWidth', 1.5);
grid on; box on;
set(gca, 'FontSize', fontSz, 'LineWidth', 0.9);
xlim([5.0, 10.0]);
ylim([-200.0, 200.0]);
xlabel('Time [s]', 'FontSize', fontSz);
ylabel('Closed-Loop OPD z_{CL}(t) [nm]', 'FontSize', fontSz);
title('(c) 3-DOF Closed-Loop OPD Response (PD Control, Fig. 3.5)', 'FontSize', titleSz);
legend(sprintf('CL OPD (Sim RMS = %.1f nm)', timClRes.rms_z(1)), ...
       'NGST Req (\pm116 nm)', 'Location', 'northeast');

% --- (d) 3-DOF 闭环与开环归一化滑动 RMS 收敛曲线 (表 3.2) ---
subplot(2, 2, 4);
plot(timOlVec(convOlIdx), runRmsOl(convOlIdx), '-', 'Color', colBlue, 'LineWidth', 1.7); hold on;
plot(timClVec(convClIdx), runRmsCl(convClIdx), '-', 'Color', colRed, 'LineWidth', 1.7);
plot([0.0, timTotSec], [1.00, 1.00], 'k--', 'LineWidth', 1.3);
plot([0.0, timTotSec], [1.05, 1.05], ':', 'Color', colGray, 'LineWidth', 1.0);
plot([0.0, timTotSec], [0.95, 0.95], ':', 'Color', colGray, 'LineWidth', 1.0);
grid on; box on;
set(gca, 'FontSize', fontSz, 'LineWidth', 0.9);
xlim([0.0, timTotSec]);
ylim([0.65, 1.30]);
xlabel('Simulation Time [s]', 'FontSize', fontSz);
ylabel('Normalized Running RMS / \sigma_{Lyap} [-]', 'FontSize', fontSz);
title('(d) Running RMS Convergence to Lyapunov Exact (Table 3.2)', 'FontSize', titleSz);
legend(sprintf('Open Loop (Lyap = %.1f nm)', rmsLyapOl), ...
       sprintf('Closed Loop (Lyap = %.2f nm)', rmsLyapCl), ...
       'Lyapunov Exact (1.00)', '\pm5% Band', 'Location', 'southeast');

figPath2 = fullfile(figOutDir, 'fig_d08_3dof_pz_time.png');
print(hFig2, figPath2, '-dpng', '-r200');
if is_octave()
    close(hFig2);
end

fprintf('[DONE] 已成功生成 2 幅补充包 C 高清过程图:\n');
fprintf('  1) %s\n', figPath1);
fprintf('  2) %s\n', figPath2);
