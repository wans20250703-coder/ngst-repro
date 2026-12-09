% TEST_CRYO_WORKER BAe 80K 斯特林制冷机扰动模块 (SYS_d1) 闭环验收脚本
%
% 论文章节与验证范围:
%   de Weck & Miller (1999), Ch. 2.3.2 (式 2.68-2.72, 图 2.15-2.16, 表 6.4)
%   验证内容: 64 状态维度/稳定性/条件数、Parseval 频域-Lyapunov 闭环误差 (<1e-4)、
%   基准/改进衰减比 (100x) 及单路共享白噪声模式。
%
% 运行方式（在 ngst_matlab_r2015a 根目录执行）:
%   octave --no-gui disturbances/test_cryo_worker.m

scrDir = fileparts(mfilename('fullpath'));
if isempty(scrDir)
    rootDir = pwd;
else
    rootDir = fileparts(scrDir);
end
addpath(fullfile(rootDir, 'utils'));
addpath(fullfile(rootDir, 'solvers'));
addpath(fullfile(rootDir, 'disturbances'));

if is_octave()
    pkg load control;
end

fprintf('======================================================================\n');
fprintf('  NGST 分区 2 [路径 1]: BAe 80K 斯特林制冷机扰动模块 (SYS_d1) 验收\n');
fprintf('======================================================================\n');

%% 1. 构建基准工况 (atten_axial=0.1, atten_lateral=1.0) 与改进工况 (atten_axial=0.001)
cryoBase = build_cryo_model();

prmImp = struct();
prmImp.atten_axial = 0.001;
cryoImp = build_cryo_model(prmImp);

%% 2. 维度、渐近稳定性与条件数检验
assert(isequal(size(cryoBase.A_d1), [64, 64]), 'A_d1 维度必须为 64x64');
assert(isequal(size(cryoBase.B_d1), [64, 4]),  'B_d1 维度必须为 64x4');
assert(isequal(size(cryoBase.C_d1), [4, 64]),  'C_d1 维度必须为 4x64');
assert(isequal(size(cryoBase.D_d1), [4, 4]),   'D_d1 维度必须为 4x4');
assert(all(cryoBase.D_d1(:) == 0),             'D_d1 必须为零矩阵');
assert(isequal(size(cryoBase.C_table), [8, 4]), 'C_table 维度必须为 8x4');
assert(isequal(cryoBase.harm_freqs, (1:8) * 40), 'harm_freqs 必须为 40:40:320 Hz');

condBase = check_conditioning(cryoBase.A_d1, 'BAe80K_SYS_d1_Baseline');
condImp  = check_conditioning(cryoImp.A_d1,  'BAe80K_SYS_d1_Improved');

assert(condBase.is_stable, '基准工况 SYS_d1 必须渐近稳定');
assert(condImp.is_stable,  '改进工况 SYS_d1 必须渐近稳定');
assert(condBase.cond_num < 1e3, 'SYS_d1 状态矩阵条件数过大');

fprintf('[PASS] 维度检查: A_d1=%dx%d, B_d1=%dx%d, C_d1=%dx%d, D_d1=%dx%d\n', ...
    size(cryoBase.A_d1, 1), size(cryoBase.A_d1, 2), ...
    size(cryoBase.B_d1, 1), size(cryoBase.B_d1, 2), ...
    size(cryoBase.C_d1, 1), size(cryoBase.C_d1, 2), ...
    size(cryoBase.D_d1, 1), size(cryoBase.D_d1, 2));
fprintf('[PASS] 稳定性与条件数: is_stable=%d, max Re(eig)=%.6e, cond(A_d1)=%.4f\n', ...
    condBase.is_stable, condBase.max_real_eig, condBase.cond_num);

%% 3. 基准工况 Lyapunov 精确解与频域 PSD Parseval 闭环自检（全部 4 通道）
% 窄带谐波阻尼 zeta_h = 0.0015，取 [1, 5000] Hz, 50000 网格以确保梯形积分误差 < 1e-4
feqMinPsd = 1.0;
feqMaxPsd = 5000.0;
numFeqBase = 50000;

lyapBase   = solve_lyap_rms(cryoBase.A_d1, cryoBase.B_d1, cryoBase.C_d1, eye(4));
psdUnitOne = @(feqHz) 2.0 * eye(4);
psdBase    = solve_freq_psd(cryoBase.A_d1, cryoBase.B_d1, cryoBase.C_d1, ...
    cryoBase.D_d1, psdUnitOne, feqMinPsd, feqMaxPsd, numFeqBase);

relErrBase = abs(psdBase.rms_z - lyapBase.rms_vec) ./ lyapBase.rms_vec;

% 校验 S_ww_one_handle 与状态空间频响 PSD 完全一致（覆盖所有谐波峰值与全频段采样）
numFeqGrid = length(psdBase.f_hz);
chkIdxVec  = unique([1:50:numFeqGrid, numFeqGrid]);
for harmIdx = 1:length(cryoBase.harm_freqs)
    [~, pkIdx] = min(abs(psdBase.f_hz - cryoBase.harm_freqs(harmIdx)));
    chkIdxVec  = [chkIdxVec, pkIdx]; %#ok<AGROW>
end
chkIdxVec = unique(chkIdxVec);

maxPsdHandleErr = 0.0;
for mIdx = 1:length(chkIdxVec)
    feqIdx = chkIdxVec(mIdx);
    psdHMat = cryoBase.S_ww_one_handle(psdBase.f_hz(feqIdx));
    assert(isequal(size(psdHMat), [4, 4]), 'S_ww_one_handle 必须返回 4x4 矩阵');
    offDiagNorm = norm(psdHMat - diag(diag(psdHMat)), 'fro');
    assert(offDiagNorm == 0, 'S_ww_one_handle 必须为对角阵');
    diagHVec  = diag(psdHMat);
    diagSsVec = psdBase.S_zz_diag(:, feqIdx);
    curErr    = max(abs(diagHVec - diagSsVec) ./ max(1e-18, diagSsVec));
    if curErr > maxPsdHandleErr
        maxPsdHandleErr = curErr;
    end
end
assert(maxPsdHandleErr < 1e-10, ...
    'S_ww_one_handle 与状态空间频响 PSD 偏差超过 1e-10');

% 校验 4 通道输出协方差矩阵严格对角（通道互不相关）
offCovNorm = norm(lyapBase.Sigma_z - diag(diag(lyapBase.Sigma_z)), 'fro');
assert(offCovNorm < 1e-14, 'shared_noise=false 时输出通道协方差必须严格对角');

chLabelCell = {'Fx [N]', 'Fy [N]', 'Fz [N]', 'Mz [N*m]'};
fprintf('\n--- 基准工况 (atten_axial=0.1, atten_lateral=1.0) Parseval 闭环对比 ---\n');
fprintf('%-10s  %14s  %14s  %12s\n', 'Channel', 'Lyap RMS', 'PSD RMS', 'Rel Err');
for chIdx = 1:4
    fprintf('%-10s  %14.8f  %14.8f  %12.3e\n', ...
        chLabelCell{chIdx}, lyapBase.rms_vec(chIdx), psdBase.rms_z(chIdx), relErrBase(chIdx));
    assert(relErrBase(chIdx) < 1e-4, ...
        sprintf('基准工况通道 %d Parseval 相对误差 %.3e >= 1e-4', chIdx, relErrBase(chIdx)));
end
fprintf('Lyapunov 残差范数: %.3e | S_ww_one_handle 最大相对偏差: %.3e | 网格点数: %d\n', ...
    lyapBase.residual_norm, maxPsdHandleErr, numFeqGrid);

%% 4. 论文标定值断言: 基准 Fz (0.529920 N) 与侧向回调量级 (Fx~0.05, Fy~0.04, Mz~0.003)
frcZTarget  = 0.52992;
frcZBaseErr = abs(lyapBase.rms_vec(3) - frcZTarget) / frcZTarget;
assert(frcZBaseErr < 1e-5, ...
    sprintf('基准 Fz Lyapunov RMS=%.8f N 与目标 %.5f N 误差 %.4e >= 1e-5', ...
    lyapBase.rms_vec(3), frcZTarget, frcZBaseErr));

assert(abs(lyapBase.rms_vec(1) - 0.05) / 0.05 < 0.01, ...
    sprintf('基准 Fx Lyapunov RMS=%.6f N 偏离目标 0.05 N 超过 1%%', lyapBase.rms_vec(1)));
assert(abs(lyapBase.rms_vec(2) - 0.04) / 0.04 < 0.01, ...
    sprintf('基准 Fy Lyapunov RMS=%.6f N 偏离目标 0.04 N 超过 1%%', lyapBase.rms_vec(2)));
assert(abs(lyapBase.rms_vec(4) - 0.003) / 0.003 < 0.01, ...
    sprintf('基准 Mz Lyapunov RMS=%.6f N*m 偏离目标 0.003 N*m 超过 1%%', lyapBase.rms_vec(4)));

fprintf('[PASS] 基准 Fz 标定断言: %.8f N vs %.5f N (相对误差 %.3e, 完全保持不变)\n', ...
    lyapBase.rms_vec(3), frcZTarget, frcZBaseErr);
fprintf('[PASS] 侧向回调标定断言: Fx=%.6f N (~0.05), Fy=%.6f N (~0.04), Mz=%.6f N*m (~0.003)\n', ...
    lyapBase.rms_vec(1), lyapBase.rms_vec(2), lyapBase.rms_vec(4));

%% 5. 改进工况 (atten_axial=0.001) Parseval 自检与精确 100 倍衰减断言
lyapImp   = solve_lyap_rms(cryoImp.A_d1, cryoImp.B_d1, cryoImp.C_d1, eye(4));
psdImp    = solve_freq_psd(cryoImp.A_d1, cryoImp.B_d1, cryoImp.C_d1, ...
    cryoImp.D_d1, psdUnitOne, feqMinPsd, feqMaxPsd, numFeqBase);
relErrImp = abs(psdImp.rms_z - lyapImp.rms_vec) ./ lyapImp.rms_vec;

fprintf('\n--- 改进工况 (atten_axial=0.001, atten_lateral=1.0) Parseval 闭环对比 ---\n');
fprintf('%-10s  %14s  %14s  %12s\n', 'Channel', 'Lyap RMS', 'PSD RMS', 'Rel Err');
for chIdx = 1:4
    fprintf('%-10s  %14.8f  %14.8f  %12.3e\n', ...
        chLabelCell{chIdx}, lyapImp.rms_vec(chIdx), psdImp.rms_z(chIdx), relErrImp(chIdx));
    assert(relErrImp(chIdx) < 1e-4, ...
        sprintf('改进工况通道 %d Parseval 相对误差 %.3e >= 1e-4', chIdx, relErrImp(chIdx)));
end

attenRatioLyap = lyapBase.rms_vec(3) / lyapImp.rms_vec(3);
attenRatioPsd  = psdBase.rms_z(3) / psdImp.rms_z(3);
assert(abs(attenRatioLyap - 100.0) / 100.0 < 1e-12, ...
    sprintf('改进工况 Fz Lyapunov 衰减比 %.12f 非精确 100 倍', attenRatioLyap));
assert(abs(attenRatioPsd - 100.0) / 100.0 < 1e-12, ...
    sprintf('改进工况 Fz PSD 衰减比 %.12f 非精确 100 倍', attenRatioPsd));
fprintf('[PASS] 改进工况 Fz 100x 衰减断言: Lyap 比值=%.10f, PSD 比值=%.10f\n', ...
    attenRatioLyap, attenRatioPsd);

%% 6. 附加校验: shared_noise=true (64x1) 与 atten_lateral=0.01 模式
prmShared = struct();
prmShared.shared_noise = true;
cryoShared = build_cryo_model(prmShared);
assert(isequal(size(cryoShared.B_d1), [64, 1]), 'shared_noise=true 时 B_d1 必须为 64x1');
assert(isequal(size(cryoShared.D_d1), [4, 1]),  'shared_noise=true 时 D_d1 必须为 4x1');
lyapShared = solve_lyap_rms(cryoShared.A_d1, cryoShared.B_d1, cryoShared.C_d1, 1.0);
assert(max(abs(lyapShared.rms_vec - lyapBase.rms_vec) ./ lyapBase.rms_vec) < 1e-12, ...
    'shared_noise=true 各通道自方差 RMS 必须与独立噪声模式一致');

prmLat = struct();
prmLat.atten_axial   = 0.001;
prmLat.atten_lateral = 0.01;
cryoLat    = build_cryo_model(prmLat);
lyapLat    = solve_lyap_rms(cryoLat.A_d1, cryoLat.B_d1, cryoLat.C_d1, eye(4));
latRatioVec = lyapBase.rms_vec([1, 2, 4]) ./ lyapLat.rms_vec([1, 2, 4]);
assert(max(abs(latRatioVec - 100.0) / 100.0) < 1e-12, ...
    'atten_lateral=0.01 时 Fx, Fy, Mz 必须精确衰减 100 倍');

fprintf('[PASS] 附加模式校验: shared_noise=true (64x1) & atten_lateral=0.01 (100x 衰减) 通过\n');
fprintf('\n======================================================================\n');
fprintf('  ALL ASSERTIONS PASSED (SYS_d1 BAe 80K Cryocooler Module Verified)\n');
fprintf('======================================================================\n');
