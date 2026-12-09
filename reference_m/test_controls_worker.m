% TEST_CONTROLS_WORKER 校验 NGST 控制系统模块 (ADCS / FSM / 6 轴 RWA 隔振器)
%
% 论文章节与公式出处:
%   - de Weck & Miller (1999) Ch. 2.5.2 (ADCS), Ch. 2.5.3 式(2.162)/(2.163) (FSM T/S),
%     Ch. 6.2.2 式(6.3) (6 轴二阶隔振器)
%   - 对接 fem/build_ngst810_fem, fem/solve_ngst_modes, optics/build_ngst_optics_lom,
%     disturbances/build_fgs_model
%
% 严格兼容 MATLAB R2015a 与 GNU Octave 7.3.0 (纯脚本，无局部函数)。

clear; clc;

% 自动定位工程根目录并添加路径
scrDir  = fileparts(mfilename('fullpath'));
rootDir = fileparts(scrDir);
addpath(fullfile(rootDir, 'utils'));
addpath(fullfile(rootDir, 'solvers'));
addpath(fullfile(rootDir, 'disturbances'));
addpath(fullfile(rootDir, 'fem'));
addpath(fullfile(rootDir, 'optics'));
addpath(fullfile(rootDir, 'controls'));

if is_octave()
    pkg load control;
    envStr = sprintf('GNU Octave %s', version());
else
    envStr = sprintf('MATLAB %s', version());
end

fprintf('========================================================================\n');
fprintf('  NGST Controls Verification (ADCS + FSM + 6-Axis Isolator)\n');
fprintf('  Environment: %s\n', envStr);
fprintf('========================================================================\n\n');

%% ========================================================================
%  1. 加载有限元模态模型 (drop_trans_rb=true) 与线性光学模型 LOM
%  ========================================================================
fprintf('[1/5] Loading Batch 3 FEM (drop_trans_rb=true) and Batch 4 Optics LOM...\n');
fem      = build_ngst810_fem();
modeOpts = struct();
modeOpts.n_modes       = 150;
modeOpts.zeta_global   = 0.001;
modeOpts.drop_trans_rb = true;
modeOpts.compute_mac   = false;
modesRed = solve_ngst_modes(fem, modeOpts);
lom      = build_ngst_optics_lom();

sysPlant = modesRed.SYS_p;
assert(sysPlant.n_states == 294, 'Expected 294 states in modesRed.SYS_p');
assert(sysPlant.n_inputs == 10,  'Expected 10 inputs in modesRed.SYS_p');
assert(sysPlant.n_outputs == 72, 'Expected 72 outputs in modesRed.SYS_p');
assert(all(size(lom.K1) == [2, 74]),    'Expected lom.K1 size 2x74');
assert(all(size(lom.K3) == [1845, 74]), 'Expected lom.K3 size 1845x74');
assert(norm(lom.K12 * lom.K2 + eye(2), 'fro') < 1e-12, 'Expected K12*K2 == -I_2');

fprintf('  Plant SYS_p : %d states, %d inputs, %d outputs (1st flex mode = %.4f Hz)\n', ...
    sysPlant.n_states, sysPlant.n_inputs, sysPlant.n_outputs, modesRed.freqs_hz(7));
fprintf('  Optics LOM  : ||K12*K2 + I_2||_F = %.3e, rad2mas = %.4f mas/m\n\n', ...
    norm(lom.K12 * lom.K2 + eye(2), 'fro'), lom.rad2mas);

%% ========================================================================
%  2. 校验 ADCS 低带宽姿控控制器 (Ch. 2.5.2, 3 状态无源滚降)
%  ========================================================================
fprintf('[2/5] Verifying ADCS low-bandwidth MIMO controller...\n');
adcs = build_adcs_controller(modesRed);

kNum = adcs.n_states;
assert(all(size(adcs.A_k) == [kNum, kNum]), 'A_k must be square kNum x kNum');
assert(all(size(adcs.B_k) == [kNum, 6]),    'B_k must be kNum x 6');
assert(all(size(adcs.C_k) == [3, kNum]),    'C_k must be 3 x kNum');
assert(all(size(adcs.D_k) == [3, 6]),       'D_k must be 3 x 6');
assert(norm(adcs.D_k, 'fro') == 0.0,        'D_k must be strictly zero');
assert(all(size(adcs.K4) == [6, 3]),        'K4 must be 6 x 3');
assert(norm(adcs.K4 - [zeros(3,3); eye(3)], 'fro') == 0.0, 'K4 mismatch');
assert(all(size(adcs.K5) == [6, 72]),       'K5 must be 6 x 72');
assert(norm(adcs.K5 - [zeros(6,66), eye(6)], 'fro') == 0.0, 'K5 mismatch');

adcsOlInfo = check_conditioning(adcs.A_k, 'ADCS_OpenLoop');
assert(adcsOlInfo.is_stable, 'ADCS controller itself must be strictly stable');

% 真实接入 294 状态 SYS_p 装配 (294 + kNum) 状态闭环 A_c1
apMat    = sysPlant.A;
bRwaMat  = sysPlant.B(:, 5:10);
cpMat    = sysPlant.C;
c1Num    = sysPlant.n_states + kNum;
aC1Mat   = [apMat, -bRwaMat * adcs.K4 * adcs.C_k; ...
            adcs.B_k * adcs.K5 * cpMat, adcs.A_k];

c1EigVec  = eig(aC1Mat);
c1MaxReal = max(real(c1EigVec));
assert(c1MaxReal < -1e-3, ...
    sprintf('ADCS closed-loop failed stability margin: max(real(eig)) = %.4e', c1MaxReal));

% 提取 6 个刚体闭环极点 (按模长最小排序)
[~, rbSortIdx] = sort(abs(c1EigVec), 'ascend');
rbPoleVec = c1EigVec(rbSortIdx(1:6));
rbFeqVec  = abs(rbPoleVec) / (2.0 * pi);
rbDampVec = -real(rbPoleVec) ./ abs(rbPoleVec);
assert(all(rbFeqVec >= 0.015 & rbFeqVec <= 0.045), 'ADCS rigid-body poles out of ~0.025 Hz band');
assert(all(rbDampVec >= 0.50), 'ADCS rigid-body damping ratio too low');

% 计算三轴解耦刚体开环频响与稳定裕度
adcsFeqVec = logspace(-3, 2, 4000);
adcsRadVec = 2.0 * pi * adcsFeqVec;
adcsFeqNum = length(adcsFeqVec);
loopDiagMat = zeros(3, adcsFeqNum);
lpMagDbVec  = zeros(1, adcsFeqNum);
eyeKMat     = eye(kNum);
invInertMat = adcs.G_rb;
hasRo2      = isfield(adcs.params, 'f_rolloff2_hz') && ~isempty(adcs.params.f_rolloff2_hz);
ro1Rad      = 2.0 * pi * adcs.params.f_rolloff_hz;
if hasRo2
    ro2Rad = 2.0 * pi * adcs.params.f_rolloff2_hz;
else
    ro2Rad = Inf;
end

for k = 1:adcsFeqNum
    sVal   = 1i * adcsRadVec(k);
    kFrfMat = adcs.C_k * ((sVal * eyeKMat - adcs.A_k) \ adcs.B_k);
    gRbMat  = [invInertMat / (sVal^2); invInertMat / sVal];
    loopMat = kFrfMat * gRbMat;
    loopDiagMat(:, k) = diag(loopMat);
    if hasRo2
        lpFrf = (ro1Rad / (sVal + ro1Rad)) * (ro2Rad / (sVal + ro2Rad));
    else
        lpFrf = ro1Rad / (sVal + ro1Rad);
    end
    lpMagDbVec(k) = 20.0 * log10(abs(lpFrf));
end

pmAxVec   = zeros(3, 1);
gmAxVec   = zeros(3, 1);
fgcAxVec  = zeros(3, 1);
fpcAxVec  = zeros(3, 1);
l1HzDbVec = zeros(3, 1);
[~, idx1Hz] = min(abs(adcsFeqVec - 1.0));

for ax = 1:3
    magDbVec = 20.0 * log10(abs(loopDiagMat(ax, :)));
    phDegVec = unwrap(angle(loopDiagMat(ax, :))) * (180.0 / pi);
    while phDegVec(1) > -90.0
        phDegVec = phDegVec - 360.0;
    end
    gcIdx = find(magDbVec <= 0.0, 1, 'first');
    fgcAxVec(ax) = adcsFeqVec(gcIdx);
    pmAxVec(ax)  = 180.0 + phDegVec(gcIdx);

    pcIdx = find(phDegVec <= -180.0, 1, 'first');
    if isempty(pcIdx)
        fpcAxVec(ax) = Inf;
        gmAxVec(ax)  = Inf;
    else
        fpcAxVec(ax) = adcsFeqVec(pcIdx);
        gmAxVec(ax)  = -magDbVec(pcIdx);
    end
    l1HzDbVec(ax) = magDbVec(idx1Hz);
end

assert(all(pmAxVec >= 30.0), 'ADCS Phase Margin must be >= 30 deg');
assert(all(gmAxVec >= 12.0), 'ADCS Gain Margin must be >= 12 dB');
assert(lpMagDbVec(idx1Hz) <= -10.0, 'ADCS roll-off filter attenuation at 1 Hz must be >= 10 dB');
assert(all(l1HzDbVec <= -10.0), 'ADCS open-loop attenuation at 1 Hz must be >= 10 dB');

fprintf('  ADCS States : %d (passive roll-off f1 = %.2f Hz)\n', kNum, adcs.params.f_rolloff_hz);
fprintf('  I_sc diag   : [%.1f, %.1f, %.1f] kg*m^2 (I_xy = %.1f)\n', ...
    adcs.I_sc(1,1), adcs.I_sc(2,2), adcs.I_sc(3,3), adcs.I_sc(1,2));
fprintf('  CL States   : %d, max(real(eig(A_c1))) = %.6e (< -1e-3 PASS)\n', ...
    size(aC1Mat, 1), c1MaxReal);
fprintf('  RB CL Poles : f = [%.4f, %.4f, %.4f] Hz, zeta = [%.3f, %.3f, %.3f]\n', ...
    rbFeqVec(1), rbFeqVec(3), rbFeqVec(5), rbDampVec(1), rbDampVec(3), rbDampVec(5));
fprintf('  Margins     : PM = %.2f deg (>=30 PASS), GM = %.2f dB (>=12 PASS)\n', ...
    min(pmAxVec), min(gmAxVec));
fprintf('  1 Hz Rolloff: |H_lp(1Hz)| = %.2f dB, |L(1Hz)| = %.2f dB (<= -10 dB PASS)\n\n', ...
    lpMagDbVec(idx1Hz), max(l1HzDbVec));

%% ========================================================================
%  3. 校验 FSM 高带宽视轴稳定控制器 (式 2.162/2.163) 及 FGS 闭环
%  ========================================================================
fprintf('[3/5] Verifying FSM high-bandwidth 6-state LOS controller & FGS coupling...\n');
fsm = build_fsm_controller();

assert(all(size(fsm.A_l) == [6, 6]), 'A_l must be 6x6');
assert(all(size(fsm.B_l) == [6, 2]), 'B_l must be 6x2');
assert(all(size(fsm.C_l) == [2, 6]), 'C_l must be 2x6');
assert(all(size(fsm.D_l) == [2, 2]), 'D_l must be 2x2');
assert(norm(fsm.D_l, 'fro') == 0.0,  'D_l must be strictly zero');

fsmOlInfo = check_conditioning(fsm.A_l, 'FSM_OpenLoop');
assert(fsmOlInfo.is_stable, 'FSM open-loop poles must be strictly stable');

% 与 lom.K12 * lom.K2 = -I_2 真实闭环装配
aClFsmMat  = fsm.A_l + fsm.B_l * (lom.K12 * lom.K2) * fsm.C_l;
assert(norm(aClFsmMat - (fsm.A_l - fsm.B_l * fsm.C_l), 'fro') < 1e-12, ...
    'FSM closed-loop sign mismatch with K12*K2 = -I_2');
fsmClEigVec = eig(aClFsmMat);
fsmMaxReal  = max(real(fsmClEigVec));
assert(fsmMaxReal < -1e-2, ...
    sprintf('FSM closed-loop must be strictly stable: max_real=%.4e', fsmMaxReal));

% 式(2.162)/(2.163): 精确评估基底灵敏度 S(s) 与导星噪声互补灵敏度 T(s)
fsmFeqVec = logspace(-3, 2.5, 4000);
fsmRadVec = 2.0 * pi * fsmFeqVec;
fsmFeqNum = length(fsmFeqVec);
sMagDbMat = zeros(2, fsmFeqNum);
tMagDbMat = zeros(2, fsmFeqNum);
eye6Mat   = eye(6);
eye2Mat   = eye(2);
loopGnMat = -lom.K12 * lom.K2;

for k = 1:fsmFeqNum
    sVal  = 1i * fsmRadVec(k);
    gcMat = fsm.C_l * ((sVal * eye6Mat - fsm.A_l) \ fsm.B_l);
    sMat  = inv(eye2Mat + loopGnMat * gcMat);
    tMat  = sMat * (loopGnMat * gcMat);
    sMagDbMat(1, k) = 20.0 * log10(abs(sMat(1, 1)));
    sMagDbMat(2, k) = 20.0 * log10(abs(sMat(2, 2)));
    tMagDbMat(1, k) = 20.0 * log10(abs(tMat(1, 1)));
    tMagDbMat(2, k) = 20.0 * log10(abs(tMat(2, 2)));
end

[~, idx001] = min(abs(fsmFeqVec - 0.01));
[~, idx100] = min(abs(fsmFeqVec - 100.0));
s001Db   = sMagDbMat(1, idx001);
t100Db   = tMagDbMat(1, idx100);
sPeakDb  = max(sMagDbMat(1, :));
sbwIdx   = find(sMagDbMat(1, :) >= -3.0, 1, 'first');
fsmSbwFeq = fsmFeqVec(sbwIdx);
tbwIdx   = find(tMagDbMat(1, :) >= -3.0, 1, 'last');
fsmTbwFeq = fsmFeqVec(tbwIdx);

% 接入真实 FGS 模型 (T_int = 0.030 s 基准 & 0.020 s 改进) 计算纯 FGS 闭环 LOS
fgs30   = build_fgs_model(0.030);
aFgs30  = [aClFsmMat, fsm.B_l * fgs30.C_d3_mas; zeros(2, 6), fgs30.A_d3];
bFgs30  = [zeros(6, 2); fgs30.B_d3];
cFgs30  = [(lom.K12 * lom.K2) * fsm.C_l, zeros(2, 2)];
fgs30Res = solve_lyap_rms(aFgs30, bFgs30, cFgs30, eye(2));
losFgs30Ax  = sqrt(mean(fgs30Res.rms_vec.^2));
losFgs30Rss = sqrt(sum(fgs30Res.rms_vec.^2));

fgs20   = build_fgs_model(0.020);
aFgs20  = [aClFsmMat, fsm.B_l * fgs20.C_d3_mas; zeros(2, 6), fgs20.A_d3];
bFgs20  = [zeros(6, 2); fgs20.B_d3];
cFgs20  = [(lom.K12 * lom.K2) * fsm.C_l, zeros(2, 2)];
fgs20Res = solve_lyap_rms(aFgs20, bFgs20, cFgs20, eye(2));
losFgs20Ax  = sqrt(mean(fgs20Res.rms_vec.^2));
losFgs20Rss = sqrt(sum(fgs20Res.rms_vec.^2));

assert(max(abs(sMagDbMat(1, :) - sMagDbMat(2, :))) < 1e-10, 'FSM axes must be symmetric');
assert(s001Db >= -55.0 && s001Db <= -48.0, ...
    sprintf('FSM S(0.01 Hz) = %.2f dB out of [-55, -48] dB', s001Db));
assert(fsmSbwFeq >= 2.0 && fsmSbwFeq <= 3.5, ...
    sprintf('FSM S -3dB rejection bandwidth = %.3f Hz out of [2.0, 3.5] Hz', fsmSbwFeq));
assert(sPeakDb < 6.0, ...
    sprintf('FSM peak sensitivity = %.2f dB must be < +6 dB', sPeakDb));
assert(fsmTbwFeq >= 6.0 && fsmTbwFeq <= 10.0, ...
    sprintf('FSM T -3dB noise bandwidth = %.3f Hz out of [6.0, 10.0] Hz', fsmTbwFeq));
assert(t100Db < -20.0, ...
    sprintf('FSM T(100 Hz) = %.2f dB must be < -20 dB', t100Db));
assert(losFgs30Ax >= 1.4 && losFgs30Ax <= 1.9, ...
    sprintf('Pure FGS(0.030) closed-loop LOS = %.4f mas out of [1.4, 1.9] mas', losFgs30Ax));
assert(losFgs20Rss >= 2.0 && losFgs20Rss <= 2.7, ...
    sprintf('Pure FGS(0.020) closed-loop 2-axis RSS LOS = %.4f mas out of [2.0, 2.7] mas', losFgs20Rss));

fprintf('  FSM CL Poles: max(real(eig)) = %.6e (< -1e-2 PASS)\n', fsmMaxReal);
fprintf('  S(0.01 Hz)  : %.2f dB (target -55..-48 dB PASS)\n', s001Db);
fprintf('  S -3dB BW   : %.3f Hz (target 2.0..3.5 Hz PASS)\n', fsmSbwFeq);
fprintf('  Peak |S|    : %+.2f dB (< +6 dB PASS)\n', sPeakDb);
fprintf('  T -3dB BW   : %.3f Hz (target 6.0..10.0 Hz PASS)\n', fsmTbwFeq);
fprintf('  T(100 Hz)   : %.2f dB (< -20 dB PASS)\n', t100Db);
fprintf('  FGS(0.030s) : 1-axis RMS = %.4f mas (target 1.4..1.9 PASS), 2-axis RSS = %.4f mas\n', ...
    losFgs30Ax, losFgs30Rss);
fprintf('  FGS(0.020s) : 1-axis RMS = %.4f mas, 2-axis RSS = %.4f mas (target 2.0..2.7 PASS)\n\n', ...
    losFgs20Ax, losFgs20Rss);

%% ========================================================================
%  4. 校验 6 轴 RWA 隔振器 (式 6.3)
%  ========================================================================
fprintf('[4/5] Verifying 6-axis 12-state RWA second-order isolator...\n');
iso = build_rwa_isolator();

assert(all(size(iso.A_iso) == [12, 12]), 'A_iso must be 12x12');
assert(all(size(iso.B_iso) == [12, 6]),  'B_iso must be 12x6');
assert(all(size(iso.C_iso) == [6, 12]),  'C_iso must be 6x12');
assert(all(size(iso.D_iso) == [6, 6]),   'D_iso must be 6x6');
assert(norm(iso.D_iso, 'fro') == 0.0,    'D_iso must be strictly zero');
assert(abs(iso.f_iso - 2.0) < 1e-12,     'Default f_iso must be 2.0 Hz');
assert(abs(iso.zeta_iso - 0.20) < 1e-12, 'Default zeta_iso must be 0.20');

isoInfo = check_conditioning(iso.A_iso, 'RWA_Isolator');
assert(isoInfo.is_stable, 'RWA isolator must be strictly stable');
assert(isoInfo.max_real_eig < -1.0, 'RWA isolator poles must have real < -1');

isoTestFeqVec = [0.01, 0.5, 2.0, 10.0, 20.0, 100.0];
tSqHdlVec     = iso.transmissibility_sq(isoTestFeqVec);
eye12Mat      = eye(12);
maxIsoErr     = 0.0;
for k = 1:length(isoTestFeqVec)
    sVal   = 1i * 2.0 * pi * isoTestFeqVec(k);
    gIsoMat = iso.C_iso * ((sVal * eye12Mat - iso.A_iso) \ iso.B_iso);
    tSqSs   = abs(gIsoMat(1, 1))^2;
    maxIsoErr = max(maxIsoErr, abs(tSqSs - tSqHdlVec(k)));
    assert(norm(gIsoMat - gIsoMat(1,1) * eye(6), 'fro') < 1e-12, ...
        'RWA isolator must be 6-axis decoupled and identical');
end
assert(maxIsoErr < 1e-12, 'Isolator SS vs handle transmissibility_sq mismatch');

tPeakDb = 10.0 * log10(iso.transmissibility_sq(2.0));
t20HzDb = 10.0 * log10(iso.transmissibility_sq(20.0));
assert(abs(tPeakDb - 20.0 * log10(1.0 / (2.0 * 0.20))) < 1e-10, 'Peak at f_iso mismatch');
assert(t20HzDb < -39.0, 'Attenuation at 20 Hz (10*f_iso) should be ~ -40 dB');

fprintf('  Isolator    : 12 states, cond(A_iso) = %.2f, max(real(eig)) = %.4f\n', ...
    isoInfo.cond_num, isoInfo.max_real_eig);
fprintf('  SS vs Handle: max |err| = %.3e (PASS)\n', maxIsoErr);
fprintf('  Response    : |T(2 Hz)| = %+.2f dB, |T(20 Hz)| = %.2f dB (PASS)\n\n', ...
    tPeakDb, t20HzDb);

%% ========================================================================
%  5. 全系统双回路同时闭环校验 (Plant 294 + ADCS kNum + FSM 6 状态)
%  ========================================================================
fprintf('[5/5] Verifying full coupled ADCS + FSM dual-loop closed-loop system...\n');
pNum    = sysPlant.n_states;
lNum    = fsm.n_states;
dualNum = pNum + kNum + lNum;
isoNum  = size(iso.A_iso, 1);

aDualMat = [apMat,                    -bRwaMat * adcs.K4 * adcs.C_k, zeros(pNum, lNum); ...
            adcs.B_k * adcs.K5 * cpMat, adcs.A_k,                    zeros(kNum, lNum); ...
            fsm.B_l * lom.K11 * cpMat,  zeros(lNum, kNum),           aClFsmMat];

dualEigVec  = eig(aDualMat);
dualMaxReal = max(real(dualEigVec));
assert(size(aDualMat, 1) == dualNum, 'Unexpected state count in dual-loop closed-loop matrix');
assert(dualMaxReal < -1e-3, ...
    sprintf('Dual-loop ADCS+FSM failed stability: max(real(eig)) = %.4e', dualMaxReal));

aFullIsoMat = [aDualMat, [bRwaMat * iso.C_iso; zeros(kNum + lNum, isoNum)]; ...
               zeros(isoNum, dualNum), iso.A_iso];
fullIsoMaxReal = max(real(eig(aFullIsoMat)));
assert(fullIsoMaxReal < -1e-3, 'Full system with isolator must be stable');

% 校验 0.01 Hz 处 RWA 扰动 (My) 到焦面质心 LOS 的抑制比: ADCS-only vs ADCS+FSM
sChk      = 1i * 2.0 * pi * 0.01;
bMyVec    = sysPlant.B(:, 9);
cLosAdcs  = [lom.K11 * cpMat, zeros(2, kNum)];
bAdcsVec  = [bMyVec; zeros(kNum, 1)];
gAdcs001  = cLosAdcs * ((sChk * eye(c1Num) - aC1Mat) \ bAdcsVec);

cLosDual  = [lom.K11 * cpMat, zeros(2, kNum), (lom.K12 * lom.K2) * fsm.C_l];
bDualVec  = [bMyVec; zeros(kNum + lNum, 1)];
gDual001  = cLosDual * ((sChk * eye(dualNum) - aDualMat) \ bDualVec);

fsmRejDb = 20.0 * log10(norm(gDual001) / norm(gAdcs001));
assert(fsmRejDb >= -55.0 && fsmRejDb <= -48.0, ...
    sprintf('Dual-loop FSM extra rejection at 0.01 Hz = %.2f dB out of [-55, -48] dB', fsmRejDb));

fprintf('  Dual-Loop   : %d states (Plant %d + ADCS %d + FSM %d), max(real(eig)) = %.6e (< -1e-3 PASS)\n', ...
    dualNum, pNum, kNum, lNum, dualMaxReal);
fprintf('  With RWA Iso: %d states, max(real(eig)) = %.6e (< -1e-3 PASS)\n', ...
    dualNum + isoNum, fullIsoMaxReal);
fprintf('  LOS Reject  : FSM adds %.2f dB extra rejection at 0.01 Hz (PASS)\n\n', fsmRejDb);

fprintf('========================================================================\n');
fprintf('  ALL CONTROLS ASSERTIONS PASSED SUCCESSFULLY!\n');
fprintf('========================================================================\n');
