% TEST_OPTICS_WORKER NGST 线性光学模型 (K1/K2/K3) 与 SVD 代理降阶验证脚本
% 依据: de Weck & Miller (1999) Ch. 2.4.2-2.4.4, Ch. 4.2
%   - 式(2.139)-(2.140): 关键节点简化 OPD/WFT 估算校验
%   - 式(2.143)/(4.10): 线性光学灵敏度 K1/K3 与 FSM 闭环增益 K2 物理不变量验证
%   - 式(4.43): SVD 无损代理矩阵 K3_bar 二次型守恒与加速比验证
% 兼容: MATLAB R2015a 与 GNU Octave 7.3+ (运行: octave --no-gui optics/test_optics_worker.m)

clc;
ScrDir = fileparts(mfilename('fullpath'));
if isempty(ScrDir)
    ScrDir = pwd;
end
RootDir = fileparts(ScrDir);
addpath(ScrDir);
addpath(fullfile(RootDir, 'utils'));

fprintf('========================================================================\n');
fprintf('  NGST Batch 4: Korsch TMA 1845-Ray LOM & SVD Surrogate Verification\n');
fprintf('========================================================================\n');
if is_octave()
    fprintf('Runtime: GNU Octave %s\n', version);
else
    fprintf('Runtime: MATLAB %s\n', version);
end

% =========================================================================
% 1. 构建 1845 光线 Korsch TMA 光学模型并校验基本处方 (Ch. 2.4.2-2.4.4)
% =========================================================================
TBuild0 = tic;
Lom     = build_ngst_optics_lom();
TBuild  = toc(TBuild0);
fprintf('[1] build_ngst_optics_lom completed in %.3f s\n', TBuild);

assert(Lom.n_rays == 1845, 'n_rays must be 1845');
assert(isequal(size(Lom.K1), [2, 74]), 'K1 must be 2x74');
assert(isequal(size(Lom.K3), [1845, 74]), 'K3 must be 1845x74');
assert(isequal(size(Lom.K2), [2, 2]), 'K2 must be 2x2');
assert(abs(Lom.F_eff - 192.0) < 1e-12, 'F_eff must be 192.0 m');
assert(abs(Lom.k_opt - 120.0) < 1e-12, 'k_opt must be 120');

RadEpSpt = max(sqrt(Lom.spot_y.^2 + Lom.spot_z.^2));
RadEpTr  = max(sqrt(Lom.spot_y_traced.^2 + Lom.spot_z_traced.^2));
assert(abs(2.0 * RadEpSpt - 0.06) < 1e-12, 'Exit pupil spot diameter must be 0.06 m');
assert(abs(2.0 * RadEpTr  - 0.06) < 1e-3,  'Traced exit pupil diameter must match 0.06 m');
assert(all(Lom.ray_petal_id >= 900 & Lom.ray_petal_id <= 908), 'All rays must map to petals 900..908');

fprintf('    Nominal spot centroid norm = %.3e m, nominal WFE RMS = %.3e m\n', ...
        norm(Lom.C_nom), Lom.W_nom_rms);
fprintf('    Exit pupil diameter: grid = %.4f m, traced = %.4f m (k_opt = %.1f)\n', ...
        2.0 * RadEpSpt, 2.0 * RadEpTr, Lom.k_opt);
fprintf('    Unit factors: rad2mas = %.6f mas/m, m2nm = %.1e nm/m\n', ...
        Lom.rad2mas, Lom.m2nm);

PetCntVec = zeros(1, 9);
for PetIdx = 1:9
    PetCntVec(PetIdx) = sum(Lom.ray_petal_idx == PetIdx);
end
assert(sum(PetCntVec) == 1845, 'Sum of petal ray counts must be 1845');
fprintf('    Rays per petal (900..908): [%s] (sum=%d)\n', ...
        num2str(PetCntVec), sum(PetCntVec));

% =========================================================================
% 2. 物理不变量 1: 第 67-72 列 (ACS DOF) 严格为零 & 活塞扣除
% =========================================================================
MaxAcsK1  = max(max(abs(Lom.K1(:, 67:72))));
MaxAcsK3  = max(max(abs(Lom.K3(:, 67:72))));
assert(MaxAcsK1 == 0.0, 'K1 columns 67:72 must be strictly zero');
assert(MaxAcsK3 == 0.0, 'K3 columns 67:72 must be strictly zero');

MaxPistK3 = max(abs(mean(Lom.K3, 1)));
assert(MaxPistK3 < 1e-12, 'K3 columns must have zero mean piston');
fprintf('[2] Invariant 1 (ACS cols 67:72 == 0): PASS (K1=%.1e, K3=%.1e, max_piston=%.1e)\n', ...
        MaxAcsK1, MaxAcsK3, MaxPistK3);

% =========================================================================
% 3. 物理不变量 2: 11 节点整体刚体纯平动 (Tx, Ty, Tz) => K1*v = 0, K3*v = 0
% =========================================================================
AxNameCell = {'Tx', 'Ty', 'Tz'};
MaxTrK1    = 0.0;
MaxTrK3    = 0.0;
for AxIdx = 1:3
    VTransVec = zeros(74, 1);
    for NodIdx = 1:11
        VTransVec((NodIdx - 1) * 6 + AxIdx) = 1.0;
    end
    ErrK1   = norm(Lom.K1 * VTransVec);
    ErrK3   = norm(Lom.K3 * VTransVec);
    MaxTrK1 = max(MaxTrK1, ErrK1);
    MaxTrK3 = max(MaxTrK3, ErrK3);
    assert(ErrK1 < 1e-11, sprintf('Rigid translation %s K1 error too large: %.3e', AxNameCell{AxIdx}, ErrK1));
    assert(ErrK3 < 1e-11, sprintf('Rigid translation %s K3 error too large: %.3e', AxNameCell{AxIdx}, ErrK3));
end
fprintf('[3] Invariant 2 (Rigid Translation Tx/Ty/Tz == 0): PASS (max |K1*v|=%.3e, max |K3*v|=%.3e)\n', ...
        MaxTrK1, MaxTrK3);

% =========================================================================
% 4. 物理不变量 3: 整体刚体倾斜 (ry, rz) => |dC/dtheta| = 192.0 m/rad
% =========================================================================
VRyVec = zeros(74, 1);
VRzVec = zeros(74, 1);
for NodIdx = 1:11
    RcVec   = Lom.node_coords(NodIdx, :)';
    BaseIdx = (NodIdx - 1) * 6;
    VRyVec(BaseIdx + (1:3)) = [RcVec(3); 0.0; -RcVec(1)];
    VRyVec(BaseIdx + 5)     = 1.0;
    VRzVec(BaseIdx + (1:3)) = [-RcVec(2); RcVec(1); 0.0];
    VRzVec(BaseIdx + 6)     = 1.0;
end

dCRyVec  = Lom.K1 * VRyVec;
dCRzVec  = Lom.K1 * VRzVec;
RelErrRy = abs(abs(dCRyVec(2)) - Lom.F_eff) / Lom.F_eff;
RelErrRz = abs(abs(dCRzVec(1)) - Lom.F_eff) / Lom.F_eff;
assert(RelErrRy < 1e-6, sprintf('Rigid ry centroid shift mismatch: %.6f vs 192.0', dCRyVec(2)));
assert(RelErrRz < 1e-6, sprintf('Rigid rz centroid shift mismatch: %.6f vs 192.0', dCRzVec(1)));
assert(abs(dCRyVec(1)) < 1e-10, sprintf('Rigid ry cross-axis Y error too large: %.3e', dCRyVec(1)));
assert(abs(dCRzVec(2)) < 1e-10, sprintf('Rigid rz cross-axis Z error too large: %.3e', dCRzVec(2)));

fprintf('[4] Invariant 3 (Rigid Tilt ry/rz => F_eff=192.0 m/rad, LOS=1.0*theta): PASS\n');
fprintf('    Rigid ry -> dC = [%+.3e, %+.6f] m/rad (LOS_z = %+.8f rad/rad, rel_err=%.2e)\n', ...
        dCRyVec(1), dCRyVec(2), dCRyVec(2) / Lom.F_eff, RelErrRy);
fprintf('    Rigid rz -> dC = [%+.6f, %+.3e] m/rad (LOS_y = %+.8f rad/rad, rel_err=%.2e)\n', ...
        dCRzVec(1), dCRzVec(2), dCRzVec(1) / Lom.F_eff, RelErrRz);

% =========================================================================
% 5. 物理不变量 4: 主镜与次镜倾斜灵敏度量级校验 (图 2.42, 式 2.143)
% =========================================================================
SensPm900Ry = Lom.K1(2, 5);
SensPm901Ry = Lom.K1(2, 11);
SensPmAllRy = sum(Lom.K1(2, 5:6:53));
SensSmRy    = Lom.K1(2, 65);
SensIsimRy  = Lom.K1(2, 59);
SensFsmRy   = Lom.K1(2, 73);
SensFsmRz   = Lom.K1(1, 74);

assert(abs(SensPmAllRy) > 100.0 && abs(SensPmAllRy) < 1000.0, 'PM overall tilt sensitivity out of range');
assert(abs(SensPm900Ry) > 10.0  && abs(SensPm900Ry) < 200.0,  'PM center petal tilt sensitivity out of range');
assert(abs(SensSmRy)    > 10.0  && abs(SensSmRy)    < 200.0,  'SM tilt sensitivity out of range');

fprintf('[5] Invariant 4 (Fig. 2.42 Sensitivity Magnitudes): PASS\n');
fprintf('    K1(2, PM900_ry) = %+.4f m/rad, K1(2, PM901_ry) = %+.4f m/rad, Sum(PM9_ry) = %+.4f m/rad\n', ...
        SensPm900Ry, SensPm901Ry, SensPmAllRy);
fprintf('    K1(2, SM829_ry) = %+.4f m/rad, K1(2, ISIM825_ry) = %+.4f m/rad\n', ...
        SensSmRy, SensIsimRy);
fprintf('    K12(FSM): K1(2, fsm_ry) = %+.4f m/rad, K1(1, fsm_rz) = %+.4f m/rad\n', ...
        SensFsmRy, SensFsmRz);

% =========================================================================
% 6. FSM 闭环增益 K2 (式 4.10) 与刚体倾斜完全抵消验证
% =========================================================================
ClErr = norm(Lom.K12 * Lom.K2 + eye(2));
assert(ClErr < 1e-12, sprintf('K12*K2 + I_2 error too large: %.3e', ClErr));

UFsmCompVec    = Lom.K2 * (Lom.K1 * VRyVec);
YClVec         = VRyVec;
YClVec(73:74)  = UFsmCompVec;
CClRes         = norm(Lom.K1 * YClVec);
WOlRms         = sqrt(mean((Lom.K3 * VRyVec).^2));
WClRms         = sqrt(mean((Lom.K3 * YClVec).^2));
assert(CClRes < 1e-12, 'FSM closed-loop centroid cancellation failed');
assert(WClRms / WOlRms < 1e-4, 'FSM closed-loop wavefront tilt cancellation failed');
fprintf('[6] FSM Closed-Loop K2 (Eq. 4.10): PASS (||K12*K2+I||=%.2e, |C_cl|=%.2e m, WFE_cl/WFE_ol=%.2e)\n', ...
        ClErr, CClRes, WClRms / WOlRms);

% =========================================================================
% 7. Ch. 2.4.3 式(2.139)-(2.140) 关键节点 OPD/WFT 估算接口验证
% =========================================================================
YDespVec     = zeros(74, 1);
YDespVec(61) = 1e-6; % SM 轴向平移 +1 um
EstKey       = Lom.estimate_key_node_opd_wft(YDespVec);
assert(abs(EstKey.opd_axial_m - 2e-6) < 1e-15, 'Key-node axial OPD formula mismatch');
assert(EstKey.opd_defocus_rms_m > 0, 'Key-node defocus RMS must be positive');
fprintf('[7] Key-Node OPD/WFT Estimator (Eqs. 2.139-2.140): PASS (1 um SM despace -> OPD=%.2f um, defocus_RMS=%.2f nm)\n', ...
        EstKey.opd_axial_m * 1e6, EstKey.opd_defocus_rms_m * 1e9);

% =========================================================================
% 8. SVD 代理降阶 K3_bar 验证 (Ch. 4.2 式 4.43)
% =========================================================================
SvdOut = compute_svd_surrogate(Lom, 1000);
assert(isequal(size(SvdOut.K3_bar), [74, 74]), 'K3_bar must be 74x74');
assert(isequal(SvdOut.K1, Lom.K1), 'K1 must be preserved identically');
assert(SvdOut.max_rms_rel_err < 1e-10, ...
       sprintf('SVD RMS WFE relative error %.3e >= 1e-10', SvdOut.max_rms_rel_err));
assert(SvdOut.gram_rel_err < 1e-10, ...
       sprintf('SVD Gram matrix relative error %.3e >= 1e-10', SvdOut.gram_rel_err));
assert(SvdOut.bench.psd_rel_err < 1e-10, ...
       sprintf('1000-freq PSD benchmark relative error %.3e >= 1e-10', SvdOut.bench.psd_rel_err));

fprintf('[8] SVD Surrogate K3_bar (74x74): PASS\n');
fprintf('    Effective rank of K3       = %d / 74 (6 ACS zero + 3 rigid trans zero => <= 65)\n', ...
        SvdOut.eff_rank);
fprintf('    Gram matrix rel error      = %.3e\n', SvdOut.gram_rel_err);
fprintf('    Max random RMS WFE rel err = %.3e (threshold < 1e-10)\n', SvdOut.max_rms_rel_err);
fprintf('    1000-freq benchmark (n_dist=%d): full=%.4f s, svd=%.4f s, speedup=%.2fx (PSD rel_err=%.2e)\n', ...
        SvdOut.bench.n_dist, SvdOut.bench.t_full_s, SvdOut.bench.t_svd_s, ...
        SvdOut.bench.speedup, SvdOut.bench.psd_rel_err);

fprintf('========================================================================\n');
fprintf('  ALL NGST BATCH 4 OPTICS & SVD ASSERTIONS PASSED!\n');
fprintf('========================================================================\n');
