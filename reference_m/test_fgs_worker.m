% TEST_FGS_WORKER FGS 精细导星传感器噪声模块 (SYS_d3) 闭环验收脚本
%
% 论文章节与验证范围:
%   de Weck & Miller (1999), Ch. 2.3.6 (式 2.121-2.130, 图 2.36-2.38)
%   验证内容: 图 2.36 NEA-积分时间曲线锚点、三套单位换算、Parseval 频域-Lyapunov
%   闭环精度 (<1e-4)、4 s 时域仿真统计 RMS (图 2.38) 及 Simulink 跨环境调用。
%
% 运行方式（在 ngst_matlab_r2015a 根目录下）:
%   octave --no-gui disturbances/test_fgs_worker.m

clear; clc; close all;

scrDir  = fileparts(mfilename('fullpath'));
rootDir = fileparts(scrDir);
addpath(fullfile(rootDir, 'utils'));
addpath(fullfile(rootDir, 'solvers'));
addpath(fullfile(rootDir, 'disturbances'));

if is_octave()
    pkg load control;
end

fprintf('=========================================================================\n');
fprintf('  NGST 分区 2 [路径 3]: FGS 精细导星传感器噪声模块 (SYS_d3) 验收\n');
fprintf('=========================================================================\n\n');

%% 1. 校验 T_int = 5..50 ms 曲线与三锚点精度（式 2.121/2.122, 图 2.36）
fgs30 = build_fgs_model(0.030);
fgs20 = build_fgs_model(0.020);

timMsVec   = 5:5:50;
timSVec    = timMsVec * 1e-3;
neaMasVec  = fgs30.eval_nea_mas(timSVec);
neCurveVec = fgs30.eval_Ne(timSVec);

fprintf('[1] 物理参数标定与图 2.36 曲线检验:\n');
fprintf('    k_slope        = %.6e rad^-1\n', fgs30.params.k);
fprintf('    P_H            = %.6e photons/(s*m^2*um)\n', fgs30.params.P_H);
fprintf('    c_ro           = %.6f\n', fgs30.params.c_ro);
fprintf('    sigma_cent     = %.6f mas\n', fgs30.params.sigma_cent_mas);
fprintf('    F_eff          = %.1f m\n', fgs30.params.F_eff);
fprintf('    -------------------------------------------------------\n');
fprintf('    T_int [ms] | f_FGS [Hz] |   Ne [e-]  |  NEA [mas]\n');
fprintf('    -------------------------------------------------------\n');
for idx = 1:length(timMsVec)
    fprintf('       %4d    |   %6.2f   |  %8.2f  |   %7.4f\n', ...
        timMsVec(idx), 1.0 / timSVec(idx), neCurveVec(idx), neaMasVec(idx));
end
fprintf('    -------------------------------------------------------\n');

assert(all(diff(neaMasVec) < 0), '断言失败: NEA 曲线应随积分时间 T_int 严格单调递减。');
err30Ms  = abs(fgs30.sigma_NEA_mas - 2.35);
assert(err30Ms < 0.02, '断言失败: T_int = 30 ms 时 NEA 误差 (%.4f mas) 超过 0.02 mas。', err30Ms);
nea5Ms   = fgs30.eval_nea_mas(0.005);
nea50Ms  = fgs30.eval_nea_mas(0.050);
assert(abs(nea5Ms - 6.30) < 0.15, '断言失败: T_int = 5 ms 时 NEA = %.4f mas 偏离 6.3 mas。', nea5Ms);
assert(nea50Ms >= 1.85 && nea50Ms <= 1.95, ...
    '断言失败: T_int = 50 ms 时 NEA = %.4f mas 不在 [1.85, 1.95] mas 区间内。', nea50Ms);
assert(fgs20.f_FGS == 50.0 && fgs20.sigma_NEA_mas > fgs30.sigma_NEA_mas, ...
    '断言失败: 改进工况 T_int = 20 ms (50 Hz) 参数异常。');
fprintf('    [PASS] T_int = 30 ms -> NEA = %.6f mas (误差 = %.2e mas < 0.02 mas)\n', ...
    fgs30.sigma_NEA_mas, err30Ms);
fprintf('    [PASS] T_int =  5 ms -> NEA = %.4f mas, T_int = 50 ms -> NEA = %.4f mas\n', ...
    nea5Ms, nea50Ms);
fprintf('    [PASS] 改进工况 T_int = 20 ms (50 Hz) -> NEA = %.4f mas (焦面 %.4e m)\n\n', ...
    fgs20.sigma_NEA_mas, fgs20.sigma_NEA_m);

%% 2. 校验状态空间条件数、三套单位换算与单边 PSD 解析一致性（式 2.127/2.129）
fprintf('[2] 状态空间结构、三套单位与单边 Hz PSD 一致性检验:\n');
assert(fgs30.cond_info.is_stable, '断言失败: SYS_d3 应为渐近稳定系统。');
assert(abs(fgs30.cond_info.cond_num - 1.0) < 1e-12, '断言失败: SYS_d3 条件数应为 1。');
assert(isequal(fgs30.B_d3, eye(2)), '断言失败: B_d3 必须为 eye(2) 以保证双通道统计独立。');

errUnitRad = norm(fgs30.C_d3_rad - fgs30.C_d3_mas / fgs30.params.rad2mas, 'fro');
errUnitMet = norm(fgs30.C_d3_m   - fgs30.C_d3_rad * fgs30.params.F_eff, 'fro');
assert(errUnitRad < 1e-15 && errUnitMet < 1e-15, '断言失败: C_d3 三套单位换算不一致。');

feqProbeVec  = [0.1, 10.0, 33.3333, 200.0];
maxPsdErrMas = 0.0;
maxPsdErrMet = 0.0;
for feqIdx = 1:length(feqProbeVec)
    omgCur   = 2.0 * pi * feqProbeVec(feqIdx);
    tfMasMat = fgs30.C_d3_mas * ((1j * omgCur * eye(2) - fgs30.A_d3) \ fgs30.B_d3);
    tfMetMat = fgs30.C_d3_m   * ((1j * omgCur * eye(2) - fgs30.A_d3) \ fgs30.B_d3);
    psdMasTf = real(tfMasMat * fgs30.S_dd_one(feqProbeVec(feqIdx)) * tfMasMat');
    psdMetTf = real(tfMetMat * fgs30.S_dd_one(feqProbeVec(feqIdx)) * tfMetMat');
    maxPsdErrMas = max(maxPsdErrMas, norm(psdMasTf - fgs30.S_ww_one_mas(feqProbeVec(feqIdx)), 'fro'));
    maxPsdErrMet = max(maxPsdErrMet, norm(psdMetTf - fgs30.S_ww_one_m(feqProbeVec(feqIdx)),   'fro'));
end
assert(maxPsdErrMas < 1e-12 && maxPsdErrMet < 1e-24, '断言失败: 单边 PSD 句柄与状态空间频响不一致。');
fprintf('    [PASS] 条件数 = %.4f, 极点 = [%.4f, %.4f] rad/s\n', ...
    fgs30.cond_info.cond_num, fgs30.cond_info.poles(1), fgs30.cond_info.poles(2));
fprintf('    [PASS] k_NEA_mas = %.6f mas*s^-0.5, k_NEA_rad = %.6e rad*s^-0.5, k_NEA_m = %.6e m*s^-0.5\n', ...
    fgs30.k_NEA_mas, fgs30.k_NEA_rad, fgs30.k_NEA_m);
fprintf('    [PASS] 单边 PSD 句柄一致性最大误差: mas=%.2e, m=%.2e\n\n', maxPsdErrMas, maxPsdErrMet);

%% 3. Parseval 自检: solve_lyap_rms vs solve_freq_psd（误差 < 1e-4）
fprintf('[3] Parseval 频域-Lyapunov 自检（基准 30 ms 与改进 20 ms）:\n');
% 一阶低通高频拖尾按 (2/pi)*(f_c/f_max) 衰减，取 f_max = 1e6 Hz 使截断误差 ~1e-5 << 1e-4
feqMinPsd  = 1e-4;
feqMaxPsd  = 1e6;
numFeqBase = 2000;

lyap30Mas   = solve_lyap_rms(fgs30.A_d3, fgs30.B_d3, fgs30.C_d3_mas, eye(2));
feq30Mas    = solve_freq_psd(fgs30.A_d3, fgs30.B_d3, fgs30.C_d3_mas, fgs30.D_d3, ...
    fgs30.S_dd_one, feqMinPsd, feqMaxPsd, numFeqBase);
relErr30Mas = max(abs(feq30Mas.rms_z - lyap30Mas.rms_vec) ./ lyap30Mas.rms_vec);

lyap30Met   = solve_lyap_rms(fgs30.A_d3, fgs30.B_d3, fgs30.C_d3_m, eye(2));
feq30Met    = solve_freq_psd(fgs30.A_d3, fgs30.B_d3, fgs30.C_d3_m, fgs30.D_d3, ...
    fgs30.S_dd_one, feqMinPsd, feqMaxPsd, numFeqBase);
relErr30Met = max(abs(feq30Met.rms_z - lyap30Met.rms_vec) ./ lyap30Met.rms_vec);

lyap20Mas   = solve_lyap_rms(fgs20.A_d3, fgs20.B_d3, fgs20.C_d3_mas, eye(2));
feq20Mas    = solve_freq_psd(fgs20.A_d3, fgs20.B_d3, fgs20.C_d3_mas, fgs20.D_d3, ...
    fgs20.S_dd_one, feqMinPsd, feqMaxPsd, numFeqBase);
relErr20Mas = max(abs(feq20Mas.rms_z - lyap20Mas.rms_vec) ./ lyap20Mas.rms_vec);

assert(abs(lyap30Mas.Sigma_z(1, 2)) < 1e-14, '断言失败: 双通道协方差非对角项应为 0（统计独立）。');
assert(max(abs(lyap30Mas.rms_vec - fgs30.sigma_NEA_mas)) < 1e-12, ...
    '断言失败: Lyapunov RMS 与解析 sigma_NEA_mas 不一致。');
assert(relErr30Mas < 1e-4, '断言失败: 30 ms (mas) Parseval 误差 %.3e >= 1e-4。', relErr30Mas);
assert(relErr30Met < 1e-4, '断言失败: 30 ms (m)   Parseval 误差 %.3e >= 1e-4。', relErr30Met);
assert(relErr20Mas < 1e-4, '断言失败: 20 ms (mas) Parseval 误差 %.3e >= 1e-4。', relErr20Mas);

fprintf('    30 ms (mas): Lyap = [%.6f, %.6f], Freq = [%.6f, %.6f], 相对误差 = %.3e\n', ...
    lyap30Mas.rms_vec(1), lyap30Mas.rms_vec(2), ...
    feq30Mas.rms_z(1),    feq30Mas.rms_z(2), relErr30Mas);
fprintf('    30 ms (m)  : Lyap = [%.6e, %.6e], Freq = [%.6e, %.6e], 相对误差 = %.3e\n', ...
    lyap30Met.rms_vec(1), lyap30Met.rms_vec(2), ...
    feq30Met.rms_z(1),    feq30Met.rms_z(2), relErr30Met);
fprintf('    20 ms (mas): Lyap = [%.6f, %.6f], Freq = [%.6f, %.6f], 相对误差 = %.3e\n', ...
    lyap20Mas.rms_vec(1), lyap20Mas.rms_vec(2), ...
    feq20Mas.rms_z(1),    feq20Mas.rms_z(2), relErr20Mas);
fprintf('    [PASS] 全部 Parseval 误差均 < 1e-4，且双通道互协方差 Sigma_z(1,2) = %.2e。\n\n', ...
    lyap30Mas.Sigma_z(1, 2));

%% 4. 4 秒时域仿真验证（复现论文图 2.38，校验 RMS 在 2.35 mas +/- 8% 区间内）
fprintf('[4] 4 秒时域仿真校验（solve_time_ode, 复现图 2.38）:\n');
timTot   = 4.0;
timStep  = 1e-4;
rngSeed  = 42;
timTrans = 0.2;   % > 40 倍时间常数 tau = 1/w_FGS = 4.77 ms
tdRes    = solve_time_ode(fgs30.A_d3, fgs30.B_d3, fgs30.C_d3_mas, fgs30.D_d3, ...
    timTot, timStep, rngSeed, timTrans);

rmsTdVec   = tdRes.rms_z;
relTdErr   = (rmsTdVec - 2.35) / 2.35;
ssIdxVec   = find(tdRes.t >= timTrans);
ch1SsVec   = tdRes.z(1, ssIdxVec) - tdRes.mean_z(1);
ch2SsVec   = tdRes.z(2, ssIdxVec) - tdRes.mean_z(2);
corrCh12   = mean(ch1SsVec .* ch2SsVec) / (rmsTdVec(1) * rmsTdVec(2));

fprintf('    仿真时长 = %.1f s, 步长 ts = %.1e s, 瞬态剔除 = %.2f s, seed = %d\n', ...
    timTot, timStep, timTrans, rngSeed);
fprintf('    Ch1 RMS = %.4f mas (相对偏差 %+.2f%%)\n', rmsTdVec(1), relTdErr(1) * 100);
fprintf('    Ch2 RMS = %.4f mas (相对偏差 %+.2f%%)\n', rmsTdVec(2), relTdErr(2) * 100);
fprintf('    双通道互相关系数 rho_12 = %+.4f\n', corrCh12);

assert(all(abs(relTdErr) <= 0.08), ...
    '断言失败: 4 s 时域仿真 RMS 相对 2.35 mas 偏差超过 +/-8%%。');
assert(abs(corrCh12) < 0.15, ...
    '断言失败: 双通道时域互相关系数过大 (%.4f)，独立性检验未通过。', corrCh12);
fprintf('    [PASS] 双通道 4 s 时域 RMS 均落在 2.35 mas +/- 8%% ([2.162, 2.538] mas) 统计区间内。\n\n');

%% 5. Simulink 建图脚本跨环境兼容性自检
fprintf('[5] Simulink 建图脚本跨环境调用自检:\n');
build_fgs_simulink('sim_fgs_noise', 0.030);

fprintf('\n=========================================================================\n');
fprintf('  [ALL PASS] 分区 2 路径 3 (FGS 导星传感器噪声模块 SYS_d3) 全部断言通过!\n');
fprintf('=========================================================================\n');
