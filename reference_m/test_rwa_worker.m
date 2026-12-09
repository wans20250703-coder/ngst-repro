% TEST_RWA_WORKER 反作用飞轮扰动与 Kistler 辨识模块 (SYS_d2) 闭环验收脚本
%
% 论文章节与验证范围:
%   de Weck & Miller (1999), Ch. 2.3.3-2.3.5 (表 2.3-2.5, 式 2.80-2.118) & Ch. 4.1 (式 4.4-4.5)
%   验证内容: 30 组谐波与 Us/Ud 标定、4 轮金字塔 PSD 与 c_rxF=1.21、6 阶级联降条件数、
%   Parseval 频域-Lyapunov 闭环精度 (<1e-4) 及 Kistler 测力台 C1 还原 (<2%)。
%
% 运行方式（在 ngst_matlab_r2015a 根目录执行）:
%   octave --no-gui disturbances/test_rwa_worker.m

clear; clc;

% 自动添加工程路径（兼容从根目录或 disturbances/ 目录运行）
curFile = mfilename('fullpath');
if isempty(curFile)
    if exist('utils/is_octave.m', 'file')
        rootDir = pwd;
    elseif exist('../utils/is_octave.m', 'file')
        rootDir = fullfile(pwd, '..');
    else
        rootDir = pwd;
    end
else
    rootDir = fileparts(fileparts(curFile));
end
addpath(fullfile(rootDir, 'utils'));
addpath(fullfile(rootDir, 'solvers'));
addpath(fullfile(rootDir, 'disturbances'));

if is_octave()
    pkg load control;
end

fprintf('========================================================================\n');
fprintf('  NGST 分区 2 [路径 2]: RWA 扰动与 Kistler 辨识模块 (SYS_d2) 验收\n');
fprintf('========================================================================\n\n');

%% 1. 谐波表与静/动不平衡量验证（表 2.3-2.4, 表 6.3）
rwaE   = get_rwa_harmonics('E-Wheel', 1.0);
rwaE50 = get_rwa_harmonics('E-Wheel', 0.5);
rwaHst = get_rwa_harmonics('HST', 1.0);
rwaB   = get_rwa_harmonics('B-Wheel', 1.0);

fprintf('[1] 飞轮谐波表与不平衡量校验:\n');
fprintf('    E-Wheel 谐波总数 = %d (要求 30)\n', rwaE.n_harmonics_total);
fprintf('    E-Wheel : Us = %.4f g*cm, Ud = %.3f g*cm^2\n', rwaE.Us_gcm, rwaE.Ud_gcm2);
fprintf('    E-50%%   : Us = %.4f g*cm, Ud = %.3f g*cm^2\n', rwaE50.Us_gcm, rwaE50.Ud_gcm2);
fprintf('    HST     : Us = %.4f g*cm, Ud = %.3f g*cm^2\n', rwaHst.Us_gcm, rwaHst.Ud_gcm2);
fprintf('    B-Wheel : Us = %.4f g*cm, Ud = %.3f g*cm^2\n\n', rwaB.Us_gcm, rwaB.Ud_gcm2);

assert(rwaE.n_harmonics_total == 30, 'E-Wheel 谐波组数必须等于 30');
assert(abs(rwaE.Us_gcm - 0.7160) < 5e-4, ...
    sprintf('Us 误差超限: %.6f vs 0.7160', rwaE.Us_gcm));
assert(abs(rwaE.Ud_gcm2 - 29.536) < 5e-3, ...
    sprintf('Ud 误差超限: %.6f vs 29.536', rwaE.Ud_gcm2));
assert(abs(rwaHst.Us_gcm - 0.3806) < 1e-4, 'HST Us 标定误差超限');
assert(abs(rwaHst.Ud_gcm2 - 4.88) < 1e-3, 'HST Ud 标定误差超限');

%% 2. 4 轮金字塔 6x6 宽带 PSD 构建与校验（式 2.100-2.117）
optUni = struct('wheel_type', 'E-Wheel', 'imbalance_scale', 1.0, ...
                'd', 0.5, 'R0', 1000.0, 'dR', 1000.0, ...
                'speed_pdf', 'uniform', 'include_csd', false);
psdUni = build_rwa_psd(optUni);

optCsd = optUni;
optCsd.include_csd = true;
psdCsd = build_rwa_psd(optCsd);

optGau = optUni;
optGau.speed_pdf = 'gaussian';
psdGau = build_rwa_psd(optGau);

% 在各谐波截断台阶处加密左右端点，检验数值积分与解析 RMS 一致性
harmAllVec = unique([rwaE.F_rad.h, rwaE.F_axi.h, rwaE.M_tor.h]);
feqMaxWhl  = (optUni.R0 + optUni.dR) / 60.0;
feqEdgeVec = [harmAllVec * feqMaxWhl - 1e-7, harmAllVec * feqMaxWhl, harmAllVec * feqMaxWhl + 1e-7];
feqChkVec  = unique(sort([linspace(0.0, psdUni.f_cutoff_hz * 1.05, 4000), feqEdgeVec]));
psdNumMat  = zeros(6, length(feqChkVec));
for feqIdx = 1:length(feqChkVec)
    psdNumMat(:, feqIdx) = diag(psdUni.S_ww_one_handle(feqChkVec(feqIdx)));
end
rmsNumUni = sqrt(trapz(feqChkVec, psdNumMat, 2));
errEmpNum = max(abs(rmsNumUni - psdUni.rms_analytic) ./ psdUni.rms_analytic);

% 检查 include_csd = true 时存在非零互谱项
psdCsd50    = psdCsd.S_ww_one_handle(50.0);
offDiagNorm = norm(psdCsd50 - diag(diag(psdCsd50)), 'fro');

fprintf('[2] 4 轮金字塔 6x6 宽带 PSD 校验 (d = 0.5 m, [0, 2000] RPM):\n');
fprintf('    Us = %.4f g*cm, Ud = %.3f g*cm^2, c_rxF = %.4f (目标 1.21)\n', ...
    psdUni.Us_gcm, psdUni.Ud_gcm2, psdUni.c_rxF);
fprintf('    Uniform 经验 PSD 数值积分 vs 解析 RMS 最大相对误差 = %.2e\n', errEmpNum);
fprintf('    CSD 开启时 50 Hz 非对角互谱 Frobenius 范数 = %.3e (应 > 0)\n', offDiagNorm);
fprintf('    通道   | Uniform RMS        | Gaussian RMS\n');
for chIdx = 1:6
    if chIdx <= 3
        unitStr = 'N ';
    else
        unitStr = 'Nm';
    end
    fprintf('    %-4s   | %.6f %s      | %.6f %s\n', ...
        psdUni.channel_names{chIdx}, psdUni.rms_analytic(chIdx), unitStr, ...
        psdGau.rms_analytic(chIdx), unitStr);
end
fprintf('\n');

assert(abs(psdUni.c_rxF - 1.21) < 0.01, ...
    sprintf('c_rxF 偏离 1.21: %.6f', psdUni.c_rxF));
assert(errEmpNum < 1e-4, '经验 PSD 数值积分与解析 RMS 不一致');
assert(offDiagNorm > 0, 'include_csd=true 时未产生非零互谱');

%% 3. 6 通道宽带滤波拟合与 36 状态级联良态装配（式 2.118, 式 4.4-4.5）
fitRes = fit_rwa_wideband(psdUni);

fprintf('[3] 6 通道宽带滤波拟合与级联良态条件数校验 (SYS_d2):\n');
fprintf('    状态维度: A_d2 = %dx%d, B_d2 = %dx%d, C_d2 = %dx%d\n', ...
    size(fitRes.A_d2, 1), size(fitRes.A_d2, 2), ...
    size(fitRes.B_d2, 1), size(fitRes.B_d2, 2), ...
    size(fitRes.C_d2, 1), size(fitRes.C_d2, 2));
fprintf('    未分解 6 阶标准型 cond(A_unfactored) = %.3e (应 > 1e15)\n', fitRes.cond_unfactored);
fprintf('    级联 3 阶分解实现 cond(A_d2)         = %.3e (要求 < 1e8)\n', fitRes.cond_cascaded);
fprintf('    通道 | f_l [Hz] | f_h [Hz] | 经验 RMS    | 拟合 RMS    | 拟合误差\n');
for chIdx = 1:6
    fprintf('    %-4s | %8.2f | %8.2f | %.6e | %.6e | %.3f%%\n', ...
        fitRes.channel_names{chIdx}, fitRes.f_l_hz(chIdx), fitRes.f_h_hz(chIdx), ...
        fitRes.rms_emp(chIdx), fitRes.rms_fit(chIdx), 100.0 * fitRes.rms_rel_err(chIdx));
end
fprintf('\n');

assert(isequal(size(fitRes.A_d2), [36, 36]), 'A_d2 维度必须为 36x36');
assert(isequal(size(fitRes.B_d2), [36, 6]),  'B_d2 维度必须为 36x6');
assert(isequal(size(fitRes.C_d2), [6, 36]),  'C_d2 维度必须为 6x36');
assert(fitRes.cond_cascaded < 1e8, ...
    sprintf('级联条件数超限: %.3e >= 1e8', fitRes.cond_cascaded));
assert(fitRes.cond_unfactored > 1e15, ...
    sprintf('未分解标准型条件数未达到预期病态对比量级: %.3e', fitRes.cond_unfactored));
assert(max(fitRes.rms_rel_err) < 0.05, ...
    sprintf('宽带滤波拟合 RMS 误差 >= 5%%: %.4f', max(fitRes.rms_rel_err)));

%% 4. 6 通道宽带滤波 Parseval 闭环校验 (Lyapunov vs solve_freq_psd)
lyapD2      = solve_lyap_rms(fitRes.A_d2, fitRes.B_d2, fitRes.C_d2, eye(6));
psdWhiteOne = @(feqHz) 2.0 * eye(6);
feqD2       = solve_freq_psd(fitRes.A_d2, fitRes.B_d2, fitRes.C_d2, fitRes.D_d2, ...
                             psdWhiteOne, 1e-2, 1e4, 1500);
errParsVec  = abs(lyapD2.rms_vec - feqD2.rms_z) ./ lyapD2.rms_vec;

fprintf('[4] 6 通道宽带滤波 Parseval 校验 (要求 < 1e-4):\n');
for chIdx = 1:6
    fprintf('    %-4s: Lyapunov = %.6e, Freq PSD = %.6e, 相对误差 = %.2e\n', ...
        fitRes.channel_names{chIdx}, lyapD2.rms_vec(chIdx), feqD2.rms_z(chIdx), errParsVec(chIdx));
end
fprintf('    最大 Parseval 相对误差 = %.2e\n\n', max(errParsVec));

assert(max(errParsVec) < 1e-4, ...
    sprintf('Parseval 相对误差超限: %.3e >= 1e-4', max(errParsVec)));

%% 5. Kistler 8 通道测力台合成加速测试与基频 C1 辨识验证（式 2.80-2.85, 2.92）
kistRes = simulate_kistler_pipeline();

fprintf('[5] Kistler 8 通道测力台合成加速辨识校验 (要求 C1 误差 < 2%%):\n');
fprintf('    有效 8192 点 FFT 窗口数 = %d, 基频转速重构 RMSE = %.3f RPM\n', ...
    kistRes.n_windows_used, kistRes.speed_rmse_rpm);
for idx = 1:3
    fprintf('    %-10s: C1_true = %.4e, C1_est = %.4e, 相对误差 = %.3f%%\n', ...
        kistRes.channel_labels{idx}, kistRes.C1_true_rpm(idx), ...
        kistRes.C1_est_rpm(idx), 100.0 * kistRes.C1_rel_err(idx));
end
fprintf('    最大 C1 还原相对误差 = %.3f%%\n\n', 100.0 * kistRes.max_C1_rel_err);

assert(kistRes.max_C1_rel_err < 0.02, ...
    sprintf('Kistler 基频系数 C1 还原误差超限: %.3f%% >= 2%%', 100.0 * kistRes.max_C1_rel_err));

fprintf('========================================================================\n');
fprintf('  ALL ASSERTIONS PASSED! (SYS_d2 全部 5 项模块与硬性指标验证通过)\n');
fprintf('========================================================================\n');
