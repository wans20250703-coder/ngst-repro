% P05_NGST_ASSESS_SENS 批次五主程序：NGST 全阶闭环基准评估、出瞳 WFE 云图与灵敏度分析
%
% 论文章节与公式出处:
%   - de Weck & Miller (1999) Ch. 2.6.2 (表 2.6, 图 2.53, 式 2.184/2.185): 全阶闭环总装
%   - Ch. 3.3.2 (表 3.1, 图 3.11, 图 3.15, 图 3.16): Lyapunov 基准评估、三源贡献分解与出瞳云图
%   - Ch. 5.3   (式 5.4/5.6, 式 5.29, 图 5.6, 图 5.9, 图 5.11): 双 Lyapunov 伴随灵敏度与阻尼扫描
%
% 严格兼容 MATLAB R2015a 与 GNU Octave 7.3+ (纯脚本，无局部函数)。

clear; clc;
if ~isappdata(0, 'NGST_RUN_ALL')
    close all;
end

rootDir = fileparts(mfilename('fullpath'));
addpath(fullfile(rootDir, 'utils'));
addpath(fullfile(rootDir, 'solvers'));
addpath(fullfile(rootDir, 'disturbances'));
addpath(fullfile(rootDir, 'fem'));
addpath(fullfile(rootDir, 'optics'));
addpath(fullfile(rootDir, 'controls'));
addpath(fullfile(rootDir, 'assembly'));
addpath(fullfile(rootDir, 'sensitivity'));

if is_octave()
    pkg load control;
    pkg load signal;
end

outDir = fullfile(rootDir, 'results_batch5');
if ~exist(outDir, 'dir')
    mkdir(outDir);
end

fprintf('=========================================================================\n');
fprintf('  NGST 复现工程 [Batch 5 / 6]：全阶闭环基准评估、出瞳云图与灵敏度验收\n');
fprintf('=========================================================================\n\n');

%% 1. 加载全部基准子系统并装配全阶闭环系统 (式 2.184/2.185, 含 1845 光线与 SVD 双构型)
fem      = build_ngst810_fem();
modesRed = solve_ngst_modes(fem, struct('n_modes', 150, 'zeta_global', 0.001, 'drop_trans_rb', true));
lom      = build_ngst_optics_lom();
svdOut   = compute_svd_surrogate(lom);
cryo     = build_cryo_model();
rwaPsd   = build_rwa_psd();
rwaWb    = fit_rwa_wideband(rwaPsd);
fgs      = build_fgs_model();
adcs     = build_adcs_controller(modesRed);
fsm      = build_fsm_controller();

comp = struct('modes', modesRed, 'lom', lom, 'svd_out', svdOut, ...
              'adcs', adcs, 'fsm', fsm, 'cryo', cryo, 'rwa_wb', rwaWb, 'fgs', fgs);

sysSvd  = assemble_ngst_integrated(comp, struct('use_svd_wfe', true,  'include_iso', false));
sysFull = assemble_ngst_integrated(comp, struct('use_svd_wfe', false, 'include_iso', false));

%% 2. 基准 Lyapunov 性能评估与三源贡献分解 (Ch. 3.3.2, 表 3.1)
lyapFull  = solve_lyap_rms(sysFull.c2zd.A, sysFull.c2zd.B, sysFull.c2zd.C);
wfeRayVec = lyapFull.rms_vec(1:lom.n_rays);
wfeTotNm  = sqrt(mean(wfeRayVec.^2));
losTotMas = sqrt(mean(lyapFull.rms_vec(lom.n_rays + 1:lom.n_rays + 2).^2));

% 分别激励三类独立扰动源 (Cryo: 1..4, RWA: 5..10, FGS: 11..12) 计算方差占比
sCryoMat = diag([ones(1, 4), zeros(1, 8)]);
sRwaMat  = diag([zeros(1, 4), ones(1, 6), zeros(1, 2)]);
sFgsMat  = diag([zeros(1, 10), ones(1, 2)]);

lypCryo = solve_lyap_rms(sysSvd.c2zd.A, sysSvd.c2zd.B, sysSvd.c2zd.C, sCryoMat);
lypRwa  = solve_lyap_rms(sysSvd.c2zd.A, sysSvd.c2zd.B, sysSvd.c2zd.C, sRwaMat);
lypFgs  = solve_lyap_rms(sysSvd.c2zd.A, sysSvd.c2zd.B, sysSvd.c2zd.C, sFgsMat);

wfeCryoNm = sqrt(sum(lypCryo.rms_vec(1:74).^2) / lom.n_rays);
wfeRwaNm  = sqrt(sum(lypRwa.rms_vec(1:74).^2)  / lom.n_rays);
wfeFgsNm  = sqrt(sum(lypFgs.rms_vec(1:74).^2)  / lom.n_rays);

losCryoMas = sqrt(mean(lypCryo.rms_vec(75:76).^2));
losRwaMas  = sqrt(mean(lypRwa.rms_vec(75:76).^2));
losFgsMas  = sqrt(mean(lypFgs.rms_vec(75:76).^2));

% RSS 守恒校验 (统计不相关三源方差之和 == 总方差)
rssWfeErr = abs(sqrt(wfeCryoNm^2 + wfeRwaNm^2 + wfeFgsNm^2) - wfeTotNm) / wfeTotNm;
rssLosErr = abs(sqrt(losCryoMas^2 + losRwaMas^2 + losFgsMas^2) - losTotMas) / losTotMas;
assert(rssWfeErr < 1e-9 && rssLosErr < 1e-9, 'Uncorrelated RSS conservation failed!');

fprintf('[1] NGST 基准全闭环 Lyapunov 评估与三源分解 (要求 WFE < 157 nm, LOS < 4.8 mas):\n');
fprintf('    总性能       : RMS WFE = %8.3f nm | RMS LOS = %6.3f mas\n', wfeTotNm, losTotMas);
fprintf('    - Cryocooler : RMS WFE = %8.3f nm (%5.1f%%) | RMS LOS = %6.3f mas (%5.1f%%)\n', ...
    wfeCryoNm, 100 * (wfeCryoNm / wfeTotNm)^2, losCryoMas, 100 * (losCryoMas / losTotMas)^2);
fprintf('    - RWA (4轮)  : RMS WFE = %8.3f nm (%5.1f%%) | RMS LOS = %6.3f mas (%5.1f%%)\n', ...
    wfeRwaNm, 100 * (wfeRwaNm / wfeTotNm)^2, losRwaMas, 100 * (losRwaMas / losTotMas)^2);
fprintf('    - FGS 导星   : RMS WFE = %8.3f nm (%5.1f%%) | RMS LOS = %6.3f mas (%5.1f%%)\n', ...
    wfeFgsNm, 100 * (wfeFgsNm / wfeTotNm)^2, losFgsMas, 100 * (losFgsMas / losTotMas)^2);
fprintf('    三源方差 RSS 守恒误差: WFE = %.2e, LOS = %.2e (严格不相关)\n\n', rssWfeErr, rssLosErr);

%% 3. 临界模态伴随灵敏度 (式 5.4/5.6, 图 5.6) 与阻尼扫参 (式 5.29, 图 5.11)
critIdxVec = [7, 13, 24, 25, 26, 37, 62, 82];
sens       = solve_ngst_modal_sens(sysSvd, modesRed, critIdxVec, struct('do_fd_check', false));
dampVec    = logspace(-4, -1, 13);
dampRes    = sweep_ngst_damping(comp, dampVec, struct('use_svd_wfe', true, 'include_iso', false));

fprintf('[2] 临界模态归一化伴随灵敏度汇总:\n');
fprintf('    Mode | Freq [Hz] | ns_w(WFE)   | ns_z(WFE)   | ns_w(LOS)   | ns_z(LOS)\n');
for i = 1:length(critIdxVec)
    fprintf('    %4d | %9.3f | %+11.4e | %+11.4e | %+11.4e | %+11.4e\n', ...
        critIdxVec(i), sens.freqs_hz(i), sens.ns_omega_wfe(i), sens.ns_zeta_wfe(i), ...
        sens.ns_omega_los(i), sens.ns_zeta_los(i));
end
fprintf('\n');

%% 4. 论文级可视化绘制 (Fig. 3.16 出瞳云图 + Fig. 5.11 阻尼扫参 + Fig. 5.6 模态灵敏度)
figVis = 'on';
if is_octave()
    figVis = 'off';
end

colNavy  = [0.08, 0.35, 0.68];
colAmber = [0.88, 0.52, 0.08];
colRed   = [0.85, 0.16, 0.16];

hFig = figure('Name', 'Batch 5: Baseline WFE, Damping & Modal Sens (Fig. 3.16/5.6/5.11)', 'Visible', figVis, 'Color', 'w', 'Position', [150, 50, 1280, 860]);

% --- 子图 1: Fig. 3.16 1845 光线出瞳空间 RMS WFE 云图 ---
subplot(2, 2, 1);
scatter(lom.spot_y * 100.0, lom.spot_z * 100.0, 18, wfeRayVec, 'filled');
colormap(jet(256));
hCb = colorbar;
ylabel(hCb, 'Ray RMS OPD [nm]', 'FontSize', 9.5);
axis equal; grid on; box on;
xlim([-3.8, 3.8]); ylim([-3.8, 3.8]);
set(gca, 'FontSize', 9.5, 'LineWidth', 0.9);
xlabel('Exit Pupil Y [cm]', 'FontSize', 10);
ylabel('Exit Pupil Z [cm]', 'FontSize', 10);
title(sprintf('Exit Pupil Spatial RMS WFE (Fig. 3.16, RMS = %.1f nm)', wfeTotNm), ...
      'FontSize', 10.5, 'FontWeight', 'bold');

% --- 子图 2: Fig. 5.11 Top 全局结构阻尼扫参 (WFE) ---
subplot(2, 2, 2);
stIdx    = find(dampRes.is_stable);
[~, nomIdx] = min(abs(dampRes.zeta_vec - 1e-3));
semilogx(dampRes.zeta_vec(stIdx), dampRes.rms_wfe_nm(stIdx), '-o', ...
         'Color', colNavy, 'LineWidth', 1.8, 'MarkerSize', 5.5, ...
         'MarkerFaceColor', colNavy); hold on;
semilogx(dampRes.zeta_vec(nomIdx), dampRes.rms_wfe_nm(nomIdx), 'd', ...
         'Color', colAmber, 'MarkerFaceColor', colAmber, 'MarkerSize', 8, 'LineWidth', 1.2);
plot([1e-4, 1e-1], [157.0, 157.0], '--', 'Color', colRed, 'LineWidth', 1.6);
grid on; box on;
xlim([1e-4, 1e-1]); ylim([0, 2900]);
set(gca, 'FontSize', 9.5, 'LineWidth', 0.9);
xlabel('Global Modal Damping Ratio \zeta', 'FontSize', 10);
ylabel('RMS WFE [nm]', 'FontSize', 10);
title('Damping Uncertainty Sweep: WFE (Fig. 5.11 Top)', ...
      'FontSize', 10.5, 'FontWeight', 'bold');
legend('Lyapunov WFE', 'Nominal (\zeta = 10^{-3})', 'Req (157 nm)', ...
       'Location', 'northeast');

% --- 子图 3: Fig. 5.11 Bottom 全局结构阻尼扫参 (LOS) ---
subplot(2, 2, 3);
semilogx(dampRes.zeta_vec(stIdx), dampRes.rms_los_mas(stIdx), '-o', ...
         'Color', colNavy, 'LineWidth', 1.8, 'MarkerSize', 5.5, ...
         'MarkerFaceColor', colNavy); hold on;
semilogx(dampRes.zeta_vec(nomIdx), dampRes.rms_los_mas(nomIdx), 'd', ...
         'Color', colAmber, 'MarkerFaceColor', colAmber, 'MarkerSize', 8, 'LineWidth', 1.2);
plot([1e-4, 1e-1], [4.8, 4.8], '--', 'Color', colRed, 'LineWidth', 1.6);
grid on; box on;
xlim([1e-4, 1e-1]); ylim([0, 280]);
set(gca, 'FontSize', 9.5, 'LineWidth', 0.9);
xlabel('Global Modal Damping Ratio \zeta', 'FontSize', 10);
ylabel('RMS LOS [mas]', 'FontSize', 10);
title('Damping Uncertainty Sweep: LOS (Fig. 5.11 Bottom)', ...
      'FontSize', 10.5, 'FontWeight', 'bold');
legend('Lyapunov LOS', 'Nominal (\zeta = 10^{-3})', 'Req (4.8 mas)', ...
       'Location', 'northeast');

% --- 子图 4: Fig. 5.6 临界模态归一化伴随灵敏度 (WFE) ---
subplot(2, 2, 4);
critNum  = length(critIdxVec);
sensMat  = [sens.ns_omega_wfe(:), sens.ns_zeta_wfe(:)];
hBar     = barh(1:critNum, sensMat);
set(hBar(1), 'FaceColor', colNavy);
set(hBar(2), 'FaceColor', colAmber);
yLblCell = cell(1, critNum);
for i = 1:critNum
    yLblCell{i} = sprintf('M%d (%.2f Hz)', critIdxVec(i), sens.freqs_hz(i));
end
set(gca, 'YTick', 1:critNum, 'YTickLabel', yLblCell, 'FontSize', 9, 'LineWidth', 0.9);
xlim([-0.025, 0.128]); ylim([0.3, critNum + 0.7]);
grid on; box on;
[~, domIdx] = max(abs(sens.ns_omega_wfe));
text(sens.ns_omega_wfe(domIdx) + 0.003, domIdx - 0.15, ...
     sprintf('%+.4f', sens.ns_omega_wfe(domIdx)), ...
     'FontSize', 8.5, 'FontWeight', 'bold', 'Color', colNavy);
xlabel('Normalized Sensitivity of RMS WFE', 'FontSize', 10);
ylabel('Critical Structural Mode', 'FontSize', 10);
title('Modal Adjoint Sensitivities of WFE (Fig. 5.6)', ...
      'FontSize', 10.5, 'FontWeight', 'bold');
legend('ns_\omega (Freq)', 'ns_\zeta (Damp)', 'Location', 'southeast');

figPath = fullfile(outDir, 'fig_batch5_assess_and_sens.png');
print(hFig, figPath, '-dpng', '-r200');
if is_octave()
    close(hFig);
end

fprintf('[PASS] Batch 5 全阶闭环基准评估与灵敏度分析全部通过！图已保存至: %s\n', figPath);
