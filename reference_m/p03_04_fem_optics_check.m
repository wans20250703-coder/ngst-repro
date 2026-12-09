% P03_04_FEM_OPTICS_CHECK 结构有限元与光学 SVD 联合接口校验及论文级出图主程序
% 依据: de Weck & Miller (1999) Ch. 2.2.2-2.2.4, Ch. 2.4.2-2.4.4, Ch. 4.2, Ch. 5.3
%   - 式(2.40)/(2.47): 广义特征值与 MAC 交叉正交 (图 2.8)
%   - 式(2.143)/(4.10): 线性光学灵敏度 K1/K3 与 FSM 耦合 K2 (图 2.42, 图 2.43)
%   - 式(4.43): SVD 无损代理矩阵 K3_bar 柔性模态等价性校验
%   - 式(5.28): 8 单元组模态应变能占比 groupse (图 5.5 / 图 5.8)
% 兼容: MATLAB R2015a 与 GNU Octave 7.3+ (运行: octave --no-gui p03_04_fem_optics_check.m)

clear; clc;
if ~isappdata(0, 'NGST_RUN_ALL')
    close all;
end

RootDir = fileparts(mfilename('fullpath'));
if isempty(RootDir)
    RootDir = pwd;
end
addpath(fullfile(RootDir, 'utils'));
addpath(fullfile(RootDir, 'fem'));
addpath(fullfile(RootDir, 'optics'));

if is_octave()
    pkg load control;
end

OutDir = fullfile(RootDir, 'results_batch3_4');
if ~exist(OutDir, 'dir')
    mkdir(OutDir);
end

fprintf('=========================================================================\n');
fprintf('  NGST 复现工程 [Batch 3+4 / 6]：有限元与光学矩阵交叉联检与总师验收\n');
fprintf('=========================================================================\n\n');

% =========================================================================
% 1. 构建有限元模态模型与 1845 光线光学 SVD 代理模型
% =========================================================================
Fem     = build_ngst810_fem();
ModFull = solve_ngst_modes(Fem, struct('n_modes', 150, 'zeta_global', 0.001, 'drop_trans_rb', false));
ModRed  = solve_ngst_modes(Fem, struct('n_modes', 150, 'zeta_global', 0.001, 'drop_trans_rb', true));
Lom     = build_ngst_optics_lom();
SvdOut  = compute_svd_surrogate(Lom);

% =========================================================================
% 2. 核心交叉接口断言: 纯平动刚体模态 x 光学矩阵 == 0 & SVD 等价性校验
% =========================================================================
CpTransMat = ModFull.SYS_p.C(:, 1:3); % 72 x 3 (3 阶纯平动刚体模态)
SensK11Mat = Lom.K1(:, 1:72);         % 2 x 72
SensK31Mat = Lom.K3(:, 1:72);         % 1845 x 72

LosTransLeak = max(max(abs(SensK11Mat * CpTransMat)));
WfeTransLeak = max(max(abs(SensK31Mat * CpTransMat)));

% 纯转动刚体模态 (4..6 阶) 对焦面质心响应校验
CpRotMat   = ModFull.SYS_p.C(:, 4:6);
LosRotResp = SensK11Mat * CpRotMat;

% 式(4.43): SVD 代理矩阵 K3_bar 与全矩阵 K3 对柔性模态输出等价性
CpFlexMat   = ModRed.SYS_p.C(:, 4:30); % 72 x 27
Y2SampMat   = [CpFlexMat; zeros(2, size(CpFlexMat, 2))];
RmsFullVec  = sqrt(sum((Lom.K3 * Y2SampMat).^2, 1) / Lom.n_rays);
RmsSvdVec   = sqrt(sum((SvdOut.K3_bar * Y2SampMat).^2, 1) / Lom.n_rays);
SvdCrossErr = max(abs(RmsFullVec - RmsSvdVec) ./ max(1e-20, RmsFullVec));

fprintf('[1] Batch 3 (FEM) x Batch 4 (Optics) 交叉联检结果:\n');
fprintf('    纯平动刚体模态 -> LOS 泄漏最大值 : %.3e m (要求 < 1e-11)\n', LosTransLeak);
fprintf('    纯平动刚体模态 -> WFE 泄漏最大值 : %.3e m (要求 < 1e-11)\n', WfeTransLeak);
fprintf('    纯转动刚体模态 -> LOS 响应范数   : %.3e m (应显著 > 0)\n', norm(LosRotResp, 'fro'));
fprintf('    柔性模态 SVD 代理最大相对误差    : %.3e (要求 < 1e-10)\n\n', SvdCrossErr);

assert(LosTransLeak < 1e-11, 'FEM-Optics cross-check failed: translational LOS leak!');
assert(WfeTransLeak < 1e-11, 'FEM-Optics cross-check failed: translational WFE leak!');
assert(norm(LosRotResp, 'fro') > 1e-2, 'Rotational RB mode has zero LOS response!');
assert(SvdCrossErr < 1e-10, 'FEM-Optics SVD equivalence failed!');

% =========================================================================
% 3. 论文级 2x2 综合验证图绘制 (白底, -r200 高清导出)
%    (a) 图 2.8 特征频率  (b) 图 2.43 1845 光线 6 cm 出瞳光斑
%    (c) 图 2.42 74 DOF 质心灵敏度  (d) 图 5.5/5.8 8 单元组堆叠应变能
% =========================================================================
FigVis = 'on';
if is_octave()
    FigVis = 'off';
end

ColNavy  = [0.12, 0.28, 0.55];
ColRed   = [0.80, 0.18, 0.18];
ColGray  = [0.45, 0.45, 0.45];
ColShade = [0.91, 0.91, 0.93];
FontAx   = 9.5;
FontTit  = 10.5;

FigH = figure('Name', 'Batch 3-4: FEM & Korsch TMA Optics (Fig. 2.8/2.42/2.43/5.5)', 'Visible', FigVis, 'Color', 'w', ...
              'Units', 'pixels', 'Position', [60, 60, 1320, 880]);
set(FigH, 'PaperUnits', 'inches', 'PaperPosition', [0, 0, 13.2, 8.8], ...
          'InvertHardcopy', 'off');

% --- (a) 论文图 2.8: 前 100 阶有限元特征频率分布 ---
Ax1 = axes('Position', [0.065, 0.585, 0.355, 0.345]);
Feq100Vec = ModFull.freqs_hz(1:100);
plot(1:100, Feq100Vec, '-', 'Color', ColNavy, 'LineWidth', 1.4);
hold on;
plot(1:100, Feq100Vec, 'o', 'Color', ColNavy, 'MarkerSize', 2.8, ...
     'MarkerFaceColor', ColNavy);
KeyModVec = [7, 16, 33, 55, 77];
plot(KeyModVec, ModFull.freqs_hz(KeyModVec), 'o', 'Color', ColRed, ...
     'MarkerSize', 5.0, 'MarkerFaceColor', ColRed);
text(4,  10.5, 'M7 (0.30 Hz, SS)',      'FontSize', 8.2, 'Color', ColRed);
text(12, 18.5, 'M16 (3.59 Hz, Tw)',     'FontSize', 8.2, 'Color', ColRed);
text(37, 8.2,  'M33 (11.97 Hz, PM)',    'FontSize', 8.2, 'Color', ColRed);
text(58, 22.0, 'M55 (26.99 Hz, Baf)',   'FontSize', 8.2, 'Color', ColRed);
text(44, 43.0, 'M77 (40.87 Hz, Tw-Hi)', 'FontSize', 8.2, 'Color', ColRed);
hold off;
xlim([0, 102]);
ylim([0, max(Feq100Vec) * 1.10]);
grid on; box on;
set(Ax1, 'FontSize', FontAx, 'LineWidth', 0.9, 'Color', 'w');
xlabel('Mode Number (1-6: Rigid Body, 7-100: Flexible)', 'FontSize', FontAx);
ylabel('Eigenfrequency [Hz]', 'FontSize', FontAx);
title('(a) NGST FEM Eigenfrequencies (Fig. 2.8)', 'FontSize', FontTit, 'FontWeight', 'bold');

% --- (b) 论文图 2.43: 1845 光线 6 cm 出瞳光斑 ---
Ax2 = axes('Position', [0.545, 0.585, 0.355, 0.345]);
SptYCmVec = Lom.spot_y * 100.0;
SptZCmVec = Lom.spot_z * 100.0;
MaskCtr   = (Lom.ray_petal_idx == 1);
AngCirVec = linspace(0.0, 2.0 * pi, 240);
plot(SptYCmVec(~MaskCtr), SptZCmVec(~MaskCtr), '.', 'Color', ColNavy, 'MarkerSize', 4.0);
hold on;
plot(SptYCmVec(MaskCtr), SptZCmVec(MaskCtr), '.', 'Color', [0.15, 0.55, 0.72], 'MarkerSize', 4.2);
plot(3.0 * cos(AngCirVec), 3.0 * sin(AngCirVec), '--', 'Color', ColRed, 'LineWidth', 1.1);
RCtrCm = 3.0 * (1.45 / 3.6);
plot(RCtrCm * cos(AngCirVec), RCtrCm * sin(AngCirVec), ':', 'Color', ColGray, 'LineWidth', 0.9);
text(1.35, 3.15, 'D_{ep} = 6.0 cm', 'FontSize', 8.5, 'Color', ColRed, 'FontWeight', 'bold');
hold off;
axis equal;
xlim([-3.75, 3.75]);
ylim([-3.75, 3.75]);
grid on; box on;
set(Ax2, 'FontSize', FontAx, 'LineWidth', 0.9, 'Color', 'w');
xlabel('Exit Pupil Y [cm]', 'FontSize', FontAx);
ylabel('Exit Pupil Z [cm]', 'FontSize', FontAx);
title('(b) 1845-Ray 6 cm Exit Pupil Spot (Fig. 2.43)', 'FontSize', FontTit, 'FontWeight', 'bold');

% --- (c) 论文图 2.42: 74 DOF 焦面质心灵敏度 K1 (标明 67-72 零列) ---
Ax3 = axes('Position', [0.065, 0.085, 0.355, 0.355]);
SensRowVec = Lom.K1(2, :);
YMinK1 = min(SensRowVec) * 1.22;
YMaxK1 = max(SensRowVec) * 1.22;
patch([66.5, 72.5, 72.5, 66.5], [YMinK1, YMinK1, YMaxK1, YMaxK1], ColShade, ...
      'EdgeColor', ColRed, 'LineStyle', '--', 'LineWidth', 0.8);
hold on;
plot([54.5, 54.5], [YMinK1, YMaxK1], ':', 'Color', ColGray, 'LineWidth', 0.8);
plot([60.5, 60.5], [YMinK1, YMaxK1], ':', 'Color', ColGray, 'LineWidth', 0.8);
plot([0, 78], [0, 0], '-', 'Color', [0.65, 0.65, 0.65], 'LineWidth', 0.7);
StemH = stem(1:74, SensRowVec, 'Color', ColNavy, 'LineWidth', 1.1, 'MarkerSize', 3.0);
set(StemH, 'MarkerFaceColor', ColNavy);
plot(67:72, zeros(1, 6), 'o', 'Color', ColRed, 'MarkerSize', 3.8, 'MarkerFaceColor', ColRed);
text(18,   YMaxK1 * 0.88, 'PM 9 Petals (1-54)', 'FontSize', 8.2, 'Color', ColNavy, 'FontWeight', 'bold');
text(55.0, YMaxK1 * 0.88, 'ISIM',               'FontSize', 7.5, 'Color', ColGray);
text(61.5, YMaxK1 * 0.88, 'SM',                 'FontSize', 7.5, 'Color', ColGray);
text(69.5, 48.0,          'ACS 67-72 = 0',      'FontSize', 7.6, 'Color', ColRed, ...
     'FontWeight', 'bold', 'HorizontalAlignment', 'center');
text(75.0, 16.0,          'FSM',                'FontSize', 7.6, 'Color', ColNavy, ...
     'HorizontalAlignment', 'center');
hold off;
xlim([0, 78]);
ylim([YMinK1, YMaxK1]);
grid on; box on;
set(Ax3, 'FontSize', FontAx, 'LineWidth', 0.9, 'Color', 'w');
xlabel('Generalized Optical DOF Index y_2 (1..74)', 'FontSize', FontAx);
ylabel('Centroid Sensitivity dC_z / dy_2 [m/unit]', 'FontSize', FontAx);
title('(c) Centroid Sensitivity K_1 (Fig. 2.42, Cols 67-72 = 0)', 'FontSize', FontTit, 'FontWeight', 'bold');

% --- (d) 论文图 5.5/5.8: 8 单元组模态应变能堆叠分布 (图例置于右侧外不压图) ---
Ax4 = axes('Position', [0.570, 0.085, 0.275, 0.355]);
CritModVec = [7, 16, 25, 26, 33, 55, 77];
NumCrit    = length(CritModVec);
StrEnMat   = zeros(NumCrit, 8);
XLabCell   = cell(1, NumCrit);
for k = 1:NumCrit
    CurMod = CritModVec(k);
    [StrEnVec, ~] = compute_group_strain_energy(Fem, ModFull.Phi(:, CurMod));
    StrEnMat(k, :) = 100.0 * StrEnVec(:)';
    CurFeq = ModFull.freqs_hz(CurMod);
    if CurFeq < 10.0
        XLabCell{k} = sprintf('%.2f', CurFeq);
    else
        XLabCell{k} = sprintf('%.1f', CurFeq);
    end
end

GrpColMat = [ ...
    0.12, 0.35, 0.68; ... % 1. PM
    0.85, 0.45, 0.12; ... % 2. Baffle
    0.20, 0.62, 0.36; ... % 3. ISIM
    0.78, 0.18, 0.22; ... % 4. SM Tower
    0.55, 0.34, 0.68; ... % 5. SM
    0.52, 0.36, 0.24; ... % 6. Hexapod
    0.82, 0.48, 0.68; ... % 7. IsoTruss
    0.22, 0.68, 0.76];    % 8. Sunshield

BarH = bar(1:NumCrit, StrEnMat, 0.60, 'stacked');
for GrpIdx = 1:8
    set(BarH(GrpIdx), 'FaceColor', GrpColMat(GrpIdx, :), 'EdgeColor', 'w', 'LineWidth', 0.4);
end
xlim([0.4, NumCrit + 0.6]);
ylim([0, 100]);
grid on; box on;
set(Ax4, 'XTick', 1:NumCrit, 'XTickLabel', XLabCell, ...
         'FontSize', FontAx, 'LineWidth', 0.9, 'Color', 'w');
xlabel('Critical Mode Frequency [Hz]', 'FontSize', FontAx);
ylabel('Modal Strain Energy [%]', 'FontSize', FontAx);
title('(d) 8-Group Strain Energy (Fig. 5.5/5.8)', 'FontSize', FontTit, 'FontWeight', 'bold');
LegH = legend({'PM', 'Baffle', 'ISIM', 'SM Tower', 'SM', 'Hexapod', 'IsoTruss', 'Sunshield'}, ...
              'Location', 'eastoutside');
set(LegH, 'FontSize', 8.2, 'Box', 'on', 'Color', 'w');

FigPath = fullfile(OutDir, 'fig_batch3_4_fem_optics_verify.png');
print(FigH, FigPath, '-dpng', '-r200');

fprintf('[PASS] Batch 3 + Batch 4 交叉联检全部通过！高清图表已保存至: %s\n', FigPath);
