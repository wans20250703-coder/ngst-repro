% P07_NSIM_HYBRID 批次六主程序 (路径 2)：NSIM 离散-连续非线性混合时域验证与 ZVD 机动整形
%
% 论文章节与公式出处:
%   - de Weck & Miller (1999) Ch. 1.4.4 (图 1.4), Ch. 2.5-2.6 (图 2.46, 图 2.53, 表 2.2)
%   - Ch. 6.2.3 (表 6.4, p.189 焦面质心轨迹): 基准 vs 综合改进离散 FGS ZOH 与执行器饱和验证
%   - Ch. 1.2 (表 1.1, p.11) & Ch. 1.4.4 (p.20): 0.30 Hz 遮阳罩模态三脉冲 ZVD 机动整形
%
% 严格兼容 MATLAB R2015a 与 GNU Octave 7.3.0 (纯脚本，无局部函数)。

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
addpath(fullfile(rootDir, 'nsim_hybrid'));

if is_octave()
    pkg load control;
    pkg load signal;
end

outDir = fullfile(rootDir, 'results_batch6');
if ~exist(outDir, 'dir')
    mkdir(outDir);
end

fprintf('=========================================================================\n');
fprintf('  NGST 复现工程 [Batch 6 — 路径 2]：NSIM 非线性混合时域验证与 ZVD 机动整形\n');
fprintf('=========================================================================\n\n');

%% 1. 加载共享只读子系统 (有限元、光学 LOM/SVD、RWA 宽带扰动、FSM 控制器)
fem    = build_ngst810_fem();
lom    = build_ngst_optics_lom();
svdOut = compute_svd_surrogate(lom);
rwaPsd = build_rwa_psd();
rwaWb  = fit_rwa_wideband(rwaPsd);
fsm    = build_fsm_controller();

%% 2. 基准工况 (无隔振器、zeta=0.001、基准制冷机、FGS 30 ms ZOH、FSM/RWA 限幅)
fprintf('[1/4] 运行基准工况 NSIM 离散-连续非线性混合时域仿真 (dt=1 ms, T=10 s, FGS=30 ms)...\n');
modesBase = solve_ngst_modes(fem, struct('n_modes', 150, 'zeta_global', 0.001, ...
                                         'drop_trans_rb', true, 'compute_mac', false));
adcsBase  = build_adcs_controller(modesBase);
cryoBase  = build_cryo_model();
fgsBase   = build_fgs_model(0.030);

compBase = struct('modes', modesBase, 'lom', lom, 'svd_out', svdOut, ...
                  'adcs', adcsBase, 'fsm', fsm, 'cryo', cryoBase, ...
                  'rwa_wb', rwaWb, 'fgs', fgsBase, 'rwa_psd', rwaPsd);

sysBaseLin = assemble_ngst_integrated(compBase, struct('use_svd_wfe', true, 'include_iso', false));
lyapBase   = solve_lyap_rms(sysBaseLin.c2zd.A, sysBaseLin.c2zd.B, sysBaseLin.c2zd.C);
refBase    = sysBaseLin.c2zd.calc_rms(lyapBase.rms_vec);

baseOpts = struct('dt', 1e-3, 'T_total', 10.0, 'T_transient', 2.0, ...
                  'T_fgs', 0.030, 'fsm_limit_rad', 5e-3, 'rwa_torque_limit_nm', 0.30, ...
                  'include_iso', false, 'use_svd_wfe', true, 'seed', 202506);
simBase  = run_nsim_hybrid(compBase, baseOpts);

fprintf('    Lyapunov 线性参考 : RMS WFE = %8.2f nm | RMS LOS = %6.2f mas\n', ...
    refBase.rms_wfe_nm, refBase.rms_los_mas);
fprintf('    NSIM 非线性时域   : RMS WFE = %8.2f nm | RMS LOS = %6.2f mas\n', ...
    simBase.rms_wfe_nm, simBase.rms_los_mas);
fprintf('    执行器峰值        : max|FSM| = %.4e rad (限幅 5.0e-3, 饱和=%d) | max|RWA| = %.4e N*m (限幅 0.30, 饱和=%d)\n\n', ...
    simBase.max_fsm_rad, double(simBase.fsm_saturated), ...
    simBase.max_adcs_torque_nm, double(simBase.rwa_saturated));

%% 3. 表 6.4 综合改进工况 (2 Hz 隔振器、zeta=0.01、制冷机 100x 衰减、FGS 20 ms ZOH)
fprintf('[2/4] 运行表 6.4 综合改进工况 NSIM 非线性混合时域仿真 (dt=1 ms, T=10 s, FGS=20 ms)...\n');
modesImp = solve_ngst_modes(fem, struct('n_modes', 150, 'zeta_global', 0.01, ...
                                        'drop_trans_rb', true, 'compute_mac', false));
adcsImp  = build_adcs_controller(modesImp);
cryoImp  = build_cryo_model(struct('atten_axial', 0.001, 'atten_lateral', 0.01));
fgsImp   = build_fgs_model(0.020);
isoImp   = build_rwa_isolator(2.0, 0.20);

compImp = struct('modes', modesImp, 'lom', lom, 'svd_out', svdOut, ...
                 'adcs', adcsImp, 'fsm', fsm, 'cryo', cryoImp, ...
                 'rwa_wb', rwaWb, 'fgs', fgsImp, 'iso', isoImp, 'rwa_psd', rwaPsd);

sysImpLin = assemble_ngst_integrated(compImp, struct('use_svd_wfe', true, 'include_iso', true));
lyapImp   = solve_lyap_rms(sysImpLin.c2zd.A, sysImpLin.c2zd.B, sysImpLin.c2zd.C);
refImp    = sysImpLin.c2zd.calc_rms(lyapImp.rms_vec);

impOpts = struct('dt', 1e-3, 'T_total', 10.0, 'T_transient', 2.0, ...
                 'T_fgs', 0.020, 'fsm_limit_rad', 5e-3, 'rwa_torque_limit_nm', 0.30, ...
                 'include_iso', true, 'use_svd_wfe', true, 'seed', 202506);
simImp  = run_nsim_hybrid(compImp, impOpts);

fprintf('    Lyapunov 线性参考 : RMS WFE = %8.2f nm | RMS LOS = %6.2f mas\n', ...
    refImp.rms_wfe_nm, refImp.rms_los_mas);
fprintf('    NSIM 非线性时域   : RMS WFE = %8.2f nm | RMS LOS = %6.2f mas\n', ...
    simImp.rms_wfe_nm, simImp.rms_los_mas);
fprintf('    执行器峰值        : max|FSM| = %.4e rad (限幅 5.0e-3, 饱和=%d) | max|RWA| = %.4e N*m (限幅 0.30, 饱和=%d)\n\n', ...
    simImp.max_fsm_rad, double(simImp.fsm_saturated), ...
    simImp.max_adcs_torque_nm, double(simImp.rwa_saturated));

%% 4. 大角度机动三脉冲 ZVD 输入整形验证 (一阶遮阳罩模态 f ~ 0.30 Hz, zeta = 0.001)
fprintf('[3/4] 运行 NGST 大角度机动三脉冲 ZVD 输入整形验证...\n');
shldFeq    = modesBase.freqs_hz(7);
slwMaxInert = max(diag(adcsBase.I_sc));
zvdOpts    = struct('f_n_hz', shldFeq, 'zeta', 0.001, 'I_sc', slwMaxInert, ...
                    'theta_slew_rad', pi, 'tau_slew_nm', 0.25, ...
                    'T_slew_req_s', 6000.0, 'freq_err_pct', 5.0, 'T_coast_s', 30.0);
zvdRes     = design_slew_zvd_shaper(zvdOpts);

fprintf('    目标柔性模态      : f_1 = %.4f Hz, zeta = %.4f, T_d = %.4f s\n', ...
    zvdRes.f_n_hz, zvdRes.zeta, zvdRes.T_d);
fprintf('    ZVD 三脉冲幅值    : A = [%.4f, %.4f, %.4f], t = [%.3f, %.3f, %.3f] s\n', ...
    zvdRes.A_imp(1), zvdRes.A_imp(2), zvdRes.A_imp(3), ...
    zvdRes.t_imp(1), zvdRes.t_imp(2), zvdRes.t_imp(3));
fprintf('    pi rad 机动时长   : %.2f min (指标 <= 100 min), 有效力矩 = %.4f N*m (<= 0.30 N*m)\n', ...
    zvdRes.slew_time_min, zvdRes.tau_eff_nm);
fprintf('    稳定时间占比      : %.4f%% (指标 <= 5.0%%), 末态转角 = %.6f rad (目标 pi=%.6f)\n', ...
    zvdRes.settling_pct, zvdRes.theta_end_rad(2), pi);
fprintf('    残余摆振幅值      : 未整形 = %.3f urad | ZVD 标称 = %.4f urad (抑制 %.2f%%) | ZVD +5%% 失配 = %.4f urad (抑制 %.2f%%)\n\n', ...
    zvdRes.amp_unshaped_urad, zvdRes.amp_zvd_nom_urad, zvdRes.suppression_pct, ...
    zvdRes.amp_zvd_pert_urad, zvdRes.suppression_pert_pct);

%% 5. 原生 MATLAB R2015a Simulink 自动建图接口校验 (Octave 友好提示)
fprintf('[4/4] 校验 Simulink 自动建图脚本接口...\n');
build_ngst_simulink('sim_ngst_closed_loop');
fprintf('\n');

%% 6. 硬性验收断言
assert(simBase.rms_wfe_nm > 157.0, ...
    sprintf('基准工况 RMS WFE 应 > 157 nm，实际 %.2f nm', simBase.rms_wfe_nm));
assert(simBase.rms_los_mas > 4.8, ...
    sprintf('基准工况 RMS LOS 应 > 4.8 mas，实际 %.2f mas', simBase.rms_los_mas));

assert(simImp.rms_wfe_nm < 157.0, ...
    sprintf('改进工况 RMS WFE 应 < 157 nm，实际 %.2f nm', simImp.rms_wfe_nm));
assert(simImp.rms_los_mas < 4.8, ...
    sprintf('改进工况 RMS LOS 应 < 4.8 mas，实际 %.2f mas', simImp.rms_los_mas));
assert(~simImp.fsm_saturated, '改进工况 FSM 不应触发机械行程饱和!');
assert(~simImp.rwa_saturated, '改进工况 RWA 不应触发执行器力矩饱和!');

assert(zvdRes.suppression_pct > 85.0, ...
    sprintf('ZVD 标称残余振动抑制率应 > 85%%，实际 %.2f%%', zvdRes.suppression_pct));
assert(zvdRes.suppression_pert_pct > 85.0, ...
    sprintf('ZVD +5%% 频率失配抑制率应 > 85%%，实际 %.2f%%', zvdRes.suppression_pert_pct));
assert(zvdRes.slew_time_min <= 100.0, 'pi rad 机动时长超过 100 分钟上限!');
assert(zvdRes.settling_pct <= 5.0, '稳定时间占比超过 5% 上限!');
assert(abs(zvdRes.theta_end_rad(2) - pi) < 1e-4, 'ZVD 整形末态转角未精确收敛至 pi rad!');

%% 7. 论文级可视化绘制 (results_batch6/fig_batch6_nsim_time_verify.png, -r200)
figVis = 'on';
if is_octave()
    figVis = 'off';
end

colNavy = [0.08, 0.35, 0.68];
colCrim = [0.82, 0.22, 0.18];
colTeal = [0.06, 0.56, 0.36];
colRed  = [0.88, 0.12, 0.12];

ssIdx    = find(simBase.t >= simBase.T_transient);
ssTimVec = simBase.t(ssIdx);
cirAngVec = linspace(0.0, 2.0 * pi, 200);

hFig = figure('Name', 'Batch 6-3: NSIM Nonlinear Time & ZVD Slew (p.189)', 'Visible', figVis, 'Color', 'w', 'Position', [240, 50, 1280, 880]);

% --- 子图 1: NSIM 基准 vs 改进时域空间 RMS WFE 曲线 (红虚线 157 nm) ---
subplot(2, 2, 1);
semilogy(ssTimVec, simBase.wfe_rms_t(ssIdx), 'Color', colCrim, 'LineWidth', 0.9); hold on;
semilogy(ssTimVec, simImp.wfe_rms_t(ssIdx),  'Color', colNavy, 'LineWidth', 1.1);
semilogy([ssTimVec(1), ssTimVec(end)], [157.0, 157.0], '--', 'Color', colRed, 'LineWidth', 1.7);
xlim([ssTimVec(1), ssTimVec(end)]); ylim([1.0, 2.2e5]);
grid on; box on;
set(gca, 'FontSize', 9.5, 'LineWidth', 0.9);
xlabel('Time [s]', 'FontSize', 10);
ylabel('Spatial RMS WFE [nm]', 'FontSize', 10);
title(sprintf('NSIM Time-Domain WFE (Base: %.1f nm vs Imp: %.1f nm)', ...
      simBase.rms_wfe_nm, simImp.rms_wfe_nm), 'FontSize', 10.5, 'FontWeight', 'bold');
legend('Baseline (FGS 30ms, No Iso)', 'Improved Table 6.4 (FGS 20ms + Iso)', ...
       'Req (157 nm)', 'Location', 'northeast');

% --- 子图 2: 焦面质心椭圆轨迹图 (p.189) — 基准 vs 改进与 4.8 mas 红虚线圆 ---
subplot(2, 2, 2);
plot(simBase.los_xy_t(1, ssIdx), simBase.los_xy_t(2, ssIdx), ...
     'Color', colCrim, 'LineWidth', 0.55); hold on;
plot(simImp.los_xy_t(1, ssIdx), simImp.los_xy_t(2, ssIdx), ...
     'Color', colNavy, 'LineWidth', 1.0);
plot(4.8 * cos(cirAngVec), 4.8 * sin(cirAngVec), '--', 'Color', colRed, 'LineWidth', 1.6);
axis equal; grid on; box on;
set(gca, 'FontSize', 9.5, 'LineWidth', 0.9);
xlabel('LOS Y [mas]', 'FontSize', 10);
ylabel('LOS Z [mas]', 'FontSize', 10);
title(sprintf('Centroid Trajectory p.189 (Base: %.1f vs Imp: %.2f mas)', ...
      simBase.rms_los_mas, simImp.rms_los_mas), 'FontSize', 10.5, 'FontWeight', 'bold');
legend('Baseline', 'Improved Table 6.4', 'Req (4.8 mas)', 'Location', 'northeast');

% --- 子图 3: 改进工况焦面质心局部放大 (p.189 Zoom) ---
subplot(2, 2, 3);
plot(simImp.los_xy_t(1, ssIdx), simImp.los_xy_t(2, ssIdx), ...
     'Color', colNavy, 'LineWidth', 0.65); hold on;
plot(4.8 * cos(cirAngVec), 4.8 * sin(cirAngVec), '--', 'Color', colRed, 'LineWidth', 2.0);
axis equal; grid on; box on;
xlim([-16.0, 16.0]); ylim([-15.0, 21.0]);
set(gca, 'FontSize', 9.5, 'LineWidth', 0.9);
xlabel('LOS Y [mas]', 'FontSize', 10);
ylabel('LOS Z [mas]', 'FontSize', 10);
title(sprintf('p.189 Zoom (RMS=%.2f mas; FSM=%.2f%%, RWA=%.2f%% lim)', ...
      simImp.rms_los_mas, 100.0 * simImp.max_fsm_rad / simImp.fsm_limit_rad, ...
      100.0 * simImp.max_adcs_torque_nm / simImp.rwa_torque_limit_nm), ...
      'FontSize', 10.5, 'FontWeight', 'bold');
legend('Improved LOS (FGS 20ms)', 'Req Circle (4.8 mas)', 'Location', 'northeast');

% --- 子图 4: ZVD 机动输入整形残余摆振对比 (表 1.1 / p.20) ---
subplot(2, 2, 4);
plot(zvdRes.t_rel_s, zvdRes.y_unshaped_urad, 'Color', colCrim, 'LineWidth', 1.2); hold on;
plot(zvdRes.t_rel_s, zvdRes.y_zvd_nom_urad,  'Color', colNavy, 'LineWidth', 1.6);
plot(zvdRes.t_rel_s, zvdRes.y_zvd_pert_urad, '--', 'Color', colTeal, 'LineWidth', 1.4);
xlim([-10.0, 35.0]); ylim([-1.05, 1.50]);
grid on; box on;
set(gca, 'FontSize', 9.5, 'LineWidth', 0.9);
xlabel('Time Relative to Bang-Bang End (t - T_{bb}) [s]', 'FontSize', 10);
ylabel('Sunshield Modal Deflection [\murad]', 'FontSize', 10);
title(sprintf('ZVD Slew Shaping %.3f Hz (%.2f%% Nom / %.2f%% +5%% Err)', ...
      zvdRes.f_n_hz, zvdRes.suppression_pct, zvdRes.suppression_pert_pct), ...
      'FontSize', 10.5, 'FontWeight', 'bold');
legend('Unshaped Bang-Bang', 'ZVD Shaped (Nominal)', 'ZVD Shaped (+5% Freq Err)', ...
       'Location', 'northeast');

figPath = fullfile(outDir, 'fig_batch6_nsim_time_verify.png');
print(hFig, figPath, '-dpng', '-r200');
if is_octave()
    close(hFig);
end

fprintf('[PASS] Batch 6 路径 2 全部硬性断言通过！验证图已保存至:\n       %s\n', figPath);
