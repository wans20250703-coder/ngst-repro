% TEST_FEM_WORKER NGST 结构有限元、模态标定、刚体正交、MAC 与分组应变能验证脚本
% 依据: de Weck & Miller (1999) Ch. 2.2.2-2.2.4, Ch. 5.3
%   - 式(2.40)/(2.47): 广义特征值与 MAC 交叉正交
%   - 式(2.48)-(2.51): 模态状态空间 SYS_p 维度与阻尼参数化
%   - 式(5.28): 8 单元组模态应变能占比 groupse 与次镜塔刚化验证
% 兼容: MATLAB R2015a 与 GNU Octave 7.3+ (运行: octave --no-gui fem/test_fem_worker.m)

clear; clc;

ScrDir = fileparts(mfilename('fullpath'));
if isempty(ScrDir)
    ScrDir = pwd;
end
RootDir = fileparts(ScrDir);
addpath(ScrDir);
addpath(fullfile(RootDir, 'utils'));

fprintf('======================================================================\n');
fprintf('  NGST Batch 3 FEM Worker Verification Suite (MATLAB R2015a / Octave)\n');
fprintf('======================================================================\n');
if is_octave()
    fprintf('[ENV] GNU Octave %s\n', version);
else
    fprintf('[ENV] MATLAB %s\n', version);
end

% =========================================================================
% 1. 构建基准 ngst810 有限元模型并校验拓扑/质量/坐标契约 (Ch. 2.2.2)
% =========================================================================
FemBase = build_ngst810_fem();

fprintf('\n[1] Model Topology & Mass Check:\n');
fprintf('    n_nodes    = %d\n', FemBase.n_nodes);
fprintf('    n_dof      = %d\n', FemBase.n_dof);
fprintf('    total_mass = %.2f kg\n', FemBase.total_mass);
fprintf('    r_cg (SBF) = [%.4f, %.4f, %.4f] m\n', FemBase.r_cg(1), FemBase.r_cg(2), FemBase.r_cg(3));

assert(FemBase.n_nodes == 109, 'Assertion failed: n_nodes must be 109');
assert(FemBase.n_dof >= 573, 'Assertion failed: active DOF must be >= 573');
assert(FemBase.total_mass >= 2500 && FemBase.total_mass <= 3300, ...
    'Assertion failed: total_mass must be within [2500, 3300] kg');
assert(length(FemBase.K_groups) == 8, 'Assertion failed: must have 8 element groups');

Nod900Idx   = find(FemBase.node_ids == 900, 1);
Nod825Idx   = find(FemBase.node_ids == 825, 1);
Nod829Idx   = find(FemBase.node_ids == 829, 1);
Nod10291Idx = find(FemBase.node_ids == 10291, 1);
assert(norm(FemBase.coords(Nod900Idx, :)   - [0.0,  0.0, 0.0]) < 1e-12, 'Node 900 coord mismatch');
assert(norm(FemBase.coords(Nod825Idx, :)   - [-1.2, 0.0, 0.0]) < 1e-12, 'Node 825 coord mismatch');
assert(norm(FemBase.coords(Nod829Idx, :)   - [9.0,  0.0, 0.0]) < 1e-12, 'Node 829 coord mismatch');
assert(norm(FemBase.coords(Nod10291Idx, :) - [-1.5,-3.0, 0.0]) < 1e-12, 'Node 10291 coord mismatch');
for k = 1:8
    NodPetIdx = find(FemBase.node_ids == 900 + k, 1);
    Ang       = (k - 1) * pi / 4.0;
    ExpPtVec  = [0.196, 2.8 * cos(Ang), 2.8 * sin(Ang)];
    assert(norm(FemBase.coords(NodPetIdx, :) - ExpPtVec) < 1e-12, ...
        sprintf('Node %d coord mismatch', 900 + k));
end
fprintf('    PASS: 109 nodes, %d active DOFs, mass=%.1f kg, 12 key node coords verified.\n', ...
    FemBase.n_dof, FemBase.total_mass);

% =========================================================================
% 2. 求解基准模态 (150 阶, zeta=0.001) 并校验刚体与 M-正交性 (式 2.40)
% =========================================================================
Opt300  = struct('n_modes', 150, 'zeta_global', 0.001, 'drop_trans_rb', false, 'compute_mac', true);
ModBase = solve_ngst_modes(FemBase, Opt300);

fprintf('\n[2] Rigid-Body Modes & Gram-Schmidt Orthogonality Check:\n');
fprintf('    Raw RB freqs (Hz) : ');
fprintf('%.2e ', ModBase.rb_freqs_raw_hz);
fprintf('\n');
fprintf('    RB M-ortho err    : %.3e\n', ModBase.ortho_rb_err);
fprintf('    150-mode ortho err: %.3e\n', ModBase.ortho_all_err);

assert(all(ModBase.rb_freqs_raw_hz < 1e-4), ...
    'Assertion failed: 6 rigid-body mode frequencies must be < 1e-4 Hz');

PhiTransMat   = ModBase.Phi(:, 1:3);
TransOrthoErr = norm(PhiTransMat' * FemBase.M * PhiTransMat - eye(3), 'fro');
RotDofVec     = zeros(3 * FemBase.n_nodes, 1);
for i = 1:FemBase.n_nodes
    RotDofVec((i-1)*3 + (1:3)) = (i-1)*6 + (4:6);
end
TransRotLeak = max(max(abs(PhiTransMat(RotDofVec, :))));
fprintf('    Trans RB ortho err: %.3e | Rot leak: %.3e\n', TransOrthoErr, TransRotLeak);
assert(TransOrthoErr < 1e-12, 'Assertion failed: translational RB modes not M-orthogonal');
assert(TransRotLeak < 1e-12, 'Assertion failed: translational RB modes contain rotational leakage');
assert(ModBase.ortho_rb_err < 1e-11, 'Assertion failed: 6 RB modes not M-orthonormal');
assert(ModBase.ortho_all_err < 1e-9, 'Assertion failed: 150 modes not M-orthonormal');
fprintf('    PASS: 6 RB modes < 1e-4 Hz and strictly M-orthonormal.\n');

% =========================================================================
% 3. 校验前 80 阶柔性模态关键物理频点标定 (误差 < 5%, Ch. 2.2.3)
% =========================================================================
fprintf('\n[3] Key Physical Mode Frequency Calibration (Modes 7..86, tol < 5%%):\n');
[StrEn80Mat, ~] = compute_group_strain_energy(FemBase, ModBase.Phi, 7:86);
FeqFlexVec      = ModBase.freqs_hz(7:86);

TgtFeqVec = [0.29, 3.45, 6.51, 6.72, 7.15, 11.96, 12.12, 26.94, 41.18];
TgtNameCell = { ...
    'Sunshield 1st Bending (Mode 7)', ...
    'Secondary Tower 1st Bending', ...
    'Secondary Tower Local Bend/Twist', ...
    'Global Pitch (PM+Tower+Truss)', ...
    'Primary Mirror Antisymmetric', ...
    'Primary Mirror Symmetric', ...
    'Global Coupled Pitch', ...
    'Conic Baffle Breathing', ...
    'Secondary Tower Higher Bending'};
TgtGrpVec = [8, 4, 4, 4, 1, 1, 1, 2, 4];

ErrMod7 = abs(ModBase.freqs_hz(7) - 0.29) / 0.29;
assert(ErrMod7 < 0.05, sprintf('Mode 7 freq %.4f Hz exceeds 5%% error from 0.29 Hz', ModBase.freqs_hz(7)));

for TgtIdx = 1:length(TgtFeqVec)
    TgtFeq  = TgtFeqVec(TgtIdx);
    ReqGrp  = TgtGrpVec(TgtIdx);
    CandIdx = find(StrEn80Mat(ReqGrp, :) > 0.20);
    if isempty(CandIdx)
        CandIdx = 1:length(FeqFlexVec);
    end
    [MinErr, SubIdx] = min(abs(FeqFlexVec(CandIdx) - TgtFeq) / TgtFeq);
    LocIdx   = CandIdx(SubIdx);
    ModNum   = 6 + LocIdx;
    FeqFound = FeqFlexVec(LocIdx);
    StrEnCol = StrEn80Mat(:, LocIdx);
    [DomVal, DomGrp] = max(StrEnCol);
    fprintf('    %-34s | Target %5.2f Hz | Mode %2d = %6.3f Hz (err %+5.2f%%) | G%d=%.1f%% (Dom G%d: %.1f%%)\n', ...
        TgtNameCell{TgtIdx}, TgtFeq, ModNum, FeqFound, (FeqFound - TgtFeq)/TgtFeq*100, ...
        ReqGrp, StrEnCol(ReqGrp)*100, DomGrp, DomVal*100);
    assert(MinErr < 0.05, ...
        sprintf('Assertion failed: target %.2f Hz (%s) error %.2f%% >= 5%%', ...
        TgtFeq, TgtNameCell{TgtIdx}, MinErr*100));
end
fprintf('    PASS: All 9 key physical modes matched within 5%% error.\n');

% =========================================================================
% 4. 校验前 50 阶 MAC 交叉正交性矩阵 (式 2.47, 对角均值 > 0.99)
% =========================================================================
fprintf('\n[4] MAC Cross-Orthogonality Check (First 50 Modes, Config A vs Config B):\n');
fprintf('    MAC diagonal mean = %.6f | min = %.6f\n', ...
    ModBase.mac_diag_mean, min(ModBase.mac_diag));
assert(ModBase.mac_diag_mean > 0.99, ...
    sprintf('Assertion failed: MAC diag mean %.6f <= 0.99', ModBase.mac_diag_mean));
fprintf('    PASS: First 50-mode MAC diagonal mean > 0.99.\n');

% =========================================================================
% 5. 校验 8 组应变能占比之和严格等于 1.0 (式 5.28)
% =========================================================================
fprintf('\n[5] 8-Group Strain Energy Partition Sum Check (Eq. 5.28):\n');
[StrEnAllMat, StrEnTotAll] = compute_group_strain_energy(FemBase, ModBase.Phi, 7:150);
StrEnSumVec  = sum(StrEnAllMat, 1);
MaxStrEnErr  = max(abs(StrEnSumVec - 1.0));
MinStrEnVal  = min(min(StrEnAllMat));
fprintf('    Max |sum(f_ij) - 1.0| across Modes 7..150 = %.3e\n', MaxStrEnErr);
fprintf('    Min group fraction (PSD check)            = %.3e\n', MinStrEnVal);
assert(MaxStrEnErr < 1e-8, 'Assertion failed: 8-group strain energy ratios must sum to 1.0');
assert(MinStrEnVal >= -1e-10, 'Assertion failed: negative strain energy fraction detected');
assert(all(StrEnTotAll > 0), 'Assertion failed: flexible mode total strain energy must be positive');
fprintf('    PASS: 8-group strain energy sum == 1.0 verified for all flexible modes.\n');

% =========================================================================
% 6. 校验次镜塔刚化 (tower_I1: 2.7778e-7 -> 5.0e-6 m^4, Ch. 5.3)
% =========================================================================
fprintf('\n[6] Secondary Tower Stiffening Check (tower_I1: 2.7778e-7 -> 5.0e-6 m^4):\n');
FemStiff = build_ngst810_fem(struct('tower_I1', 5.0e-6));
ModStiff = solve_ngst_modes(FemStiff, struct('n_modes', 100, 'compute_mac', false));

[StrEnBaseMat, ~]  = compute_group_strain_energy(FemBase,  ModBase.Phi,  7:100);
[StrEnStiffMat, ~] = compute_group_strain_energy(FemStiff, ModStiff.Phi, 7:100);

BaseTwIdx  = find(StrEnBaseMat(4, :)  > 0.45, 1, 'first');
StiffTwIdx = find(StrEnStiffMat(4, :) > 0.45, 1, 'first');
FeqTwBase  = ModBase.freqs_hz(6 + BaseTwIdx);
FeqTwStiff = ModStiff.freqs_hz(6 + StiffTwIdx);
TwFeqRatio = FeqTwStiff / FeqTwBase;

fprintf('    Baseline 1st Tower-dom mode (G4>45%%): Mode %2d = %.3f Hz (G4=%.1f%%)\n', ...
    6 + BaseTwIdx, FeqTwBase, StrEnBaseMat(4, BaseTwIdx)*100);
fprintf('    Stiffened 1st Tower-dom mode(G4>45%%): Mode %2d = %.3f Hz (G4=%.1f%%)\n', ...
    6 + StiffTwIdx, FeqTwStiff, StrEnStiffMat(4, StiffTwIdx)*100);
fprintf('    Frequency increase ratio             : %.2fx (+%.1f%%)\n', ...
    TwFeqRatio, (TwFeqRatio - 1.0)*100);
assert(FeqTwStiff > 1.5 * FeqTwBase, ...
    'Assertion failed: stiffened tower mode frequency did not increase significantly');
fprintf('    PASS: Secondary tower frequency increased significantly after stiffening.\n');

% =========================================================================
% 7. 校验 SYS_p 维度 (300/294 状态, 10 输入, 72 输出) 与阻尼参数化 (式 2.48-2.51)
% =========================================================================
fprintf('\n[7] State-Space SYS_p Dimension & Conditioning Check:\n');
Sys300 = ModBase.SYS_p;
assert(isequal(size(Sys300.A), [300, 300]), 'SYS_p (full) A must be 300x300');
assert(isequal(size(Sys300.B), [300, 10]),  'SYS_p (full) B must be 300x10');
assert(isequal(size(Sys300.C), [72, 300]),  'SYS_p (full) C must be 72x300');
assert(isequal(size(Sys300.D), [72, 10]),   'SYS_p (full) D must be 72x10');

Opt294 = struct('n_modes', 150, 'zeta_global', 0.01, 'drop_trans_rb', true, 'compute_mac', false);
Mod294 = solve_ngst_modes(FemBase, Opt294);
Sys294 = Mod294.SYS_p;
assert(isequal(size(Sys294.A), [294, 294]), 'SYS_p (drop_trans_rb) A must be 294x294');
assert(isequal(size(Sys294.B), [294, 10]),  'SYS_p (drop_trans_rb) B must be 294x10');
assert(isequal(size(Sys294.C), [72, 294]),  'SYS_p (drop_trans_rb) C must be 72x294');
assert(isequal(size(Sys294.D), [72, 10]),   'SYS_p (drop_trans_rb) D must be 72x10');

FlexIdxVec = [4:147, (147+4):294];
AFlexMat   = Sys294.A(FlexIdxVec, FlexIdxVec);
CondInfo   = check_conditioning(AFlexMat, 'NGST_Flex_288_zeta0.01');
assert(CondInfo.is_stable, 'Assertion failed: flexible modal subsystem must be asymptotically stable');

fprintf('    Full SYS_p (zeta=0.001)     : A(%dx%d), B(%dx%d), C(%dx%d), D(%dx%d)\n', ...
    size(Sys300.A,1), size(Sys300.A,2), size(Sys300.B,1), size(Sys300.B,2), ...
    size(Sys300.C,1), size(Sys300.C,2), size(Sys300.D,1), size(Sys300.D,2));
fprintf('    Reduced SYS_p (zeta=0.01)   : A(%dx%d), B(%dx%d), C(%dx%d), D(%dx%d)\n', ...
    size(Sys294.A,1), size(Sys294.A,2), size(Sys294.B,1), size(Sys294.B,2), ...
    size(Sys294.C,1), size(Sys294.C,2), size(Sys294.D,1), size(Sys294.D,2));
fprintf('    Flex subsystem (288 states) : max_real_eig=%.3e, cond=%.3e, stable=%d\n', ...
    CondInfo.max_real_eig, CondInfo.cond_num, CondInfo.is_stable);
fprintf('    PASS: SYS_p dimensions & damping parameterization strictly verified.\n');

fprintf('\n======================================================================\n');
fprintf('  ALL ASSERTIONS PASSED SUCCESSFULLY!\n');
fprintf('======================================================================\n');
