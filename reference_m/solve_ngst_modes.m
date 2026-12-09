function res = solve_ngst_modes(fem, opts)
% SOLVE_NGST_MODES 求解 NGST 广义特征值、刚体正交分离、状态空间 SYS_p 与 MAC 校验
% 依据: de Weck & Miller (1999) Ch. 2.2.2-2.2.4
%   - 式(2.40)/(2.47): 广义特征值求解与双配置前 50 阶 MAC 交叉正交性校验
%   - 式(2.48)-(2.51): 模态状态空间装配 SYS_p (A_p, B_p, C_p, D_p)
% 兼容: MATLAB R2015a 与 GNU Octave 7.3+ (单文件单函数)
%
% 输入:
%   fem  - build_ngst810_fem 生成的有限元模型结构体
%   opts - (可选) 选项结构体:
%          .n_modes       : 提取模态阶数 (默认 150, 含 6 刚体模态)
%          .zeta_global   : 全局阻尼比 (基准 0.001, 改进 0.01; 默认 0.001)
%          .drop_trans_rb : 是否剔除 3 阶纯平动刚体模态 (false -> 300 态; true -> 294 态)
%          .compute_mac   : 是否计算前 50 阶 MAC 矩阵 (默认 true)
%
% 输出:
%   res  - 模态与状态空间结构体 (Phi, omega, freqs_hz, SYS_p, MAC 等字段严格不变)

if nargin < 2 || isempty(opts)
    opts = struct();
end

if isfield(opts, 'n_modes') && ~isempty(opts.n_modes)
    NumMod = opts.n_modes;
else
    NumMod = 150;
end

if isfield(opts, 'zeta_global') && ~isempty(opts.zeta_global)
    DampGlob = opts.zeta_global;
else
    DampGlob = 0.001;
end

if isfield(opts, 'drop_trans_rb') && ~isempty(opts.drop_trans_rb)
    DropTransRb = logical(opts.drop_trans_rb);
else
    DropTransRb = false;
end

if isfield(opts, 'compute_mac') && ~isempty(opts.compute_mac)
    DoMac = logical(opts.compute_mac);
else
    DoMac = true;
end

StiffMat = 0.5 * (fem.K + fem.K');
MassMat  = 0.5 * (fem.M + fem.M');
NumDof   = fem.n_dof;
NumMod   = min(NumMod, NumDof);

% =========================================================================
% 1. 配置 A: 对称变换广义特征值求解 M^(-1/2)*K*M^(-1/2)
%    式(2.40)/(2.47): 广义特征值与 MAC 交叉正交
% =========================================================================
MassDiagVec    = diag(MassMat);
MassInvSqrtVec = 1.0 ./ sqrt(MassDiagVec);
% 兼容 MATLAB R2015a (使用 bsxfun 替代 R2016b 隐式广播)
SymStiffMat    = bsxfun(@times, bsxfun(@times, StiffMat, MassInvSqrtVec), MassInvSqrtVec');
SymStiffMat    = 0.5 * (SymStiffMat + SymStiffMat');

[EigVecAll, EigValAll] = eig(SymStiffMat);
EigAllVec              = real(diag(EigValAll));
[EigSortVec, SortIdx]  = sort(EigAllVec, 'ascend');
EigVecSel              = real(EigVecAll(:, SortIdx(1:NumMod)));

PhiRawMat   = bsxfun(@times, EigVecSel, MassInvSqrtVec);
EigSelVec   = EigSortVec(1:NumMod);
OmgRawVec   = sqrt(max(EigSelVec, 0.0));
FeqRawVec   = OmgRawVec / (2.0 * pi);
RbFeqRawVec = FeqRawVec(1:6);

% =========================================================================
% 2. Gram-Schmidt 刚体模态正交分离 (质心系 3 纯平动 + 3 纯转动)
% =========================================================================
CgVec      = fem.r_cg;
NumNod     = fem.n_nodes;
RbBasisMat = zeros(NumDof, 6);

for i = 1:NumNod
    BaseIdx = (i - 1) * 6;
    DrVec   = fem.coords(i, :) - CgVec;
    Dx = DrVec(1); Dy = DrVec(2); Dz = DrVec(3);

    % 纯平动 Tx, Ty, Tz
    RbBasisMat(BaseIdx + 1, 1) = 1.0;
    RbBasisMat(BaseIdx + 2, 2) = 1.0;
    RbBasisMat(BaseIdx + 3, 3) = 1.0;

    % 绕质心纯转动 Rx: e_x x dr = [0, -dz, dy]
    RbBasisMat(BaseIdx + 2, 4) = -Dz;
    RbBasisMat(BaseIdx + 3, 4) =  Dy;
    RbBasisMat(BaseIdx + 4, 4) =  1.0;

    % 绕质心纯转动 Ry: e_y x dr = [dz, 0, -dx]
    RbBasisMat(BaseIdx + 1, 5) =  Dz;
    RbBasisMat(BaseIdx + 3, 5) = -Dx;
    RbBasisMat(BaseIdx + 5, 5) =  1.0;

    % 绕质心纯转动 Rz: e_z x dr = [-dy, dx, 0]
    RbBasisMat(BaseIdx + 1, 6) = -Dy;
    RbBasisMat(BaseIdx + 2, 6) =  Dx;
    RbBasisMat(BaseIdx + 6, 6) =  1.0;
end

% 质量加权 Modified Gram-Schmidt 正交归一化
PhiRbMat = zeros(NumDof, 6);
for k = 1:6
    CurVec = RbBasisMat(:, k);
    for j = 1:(k - 1)
        ProjVal = PhiRbMat(:, j)' * (MassMat * CurVec);
        CurVec  = CurVec - ProjVal * PhiRbMat(:, j);
    end
    NormVal = sqrt(CurVec' * (MassMat * CurVec));
    PhiRbMat(:, k) = CurVec / NormVal;
end

% 柔性模态 (7..NumMod) 对刚体子空间 M-正交投影清理并重新质量归一化
PhiMat = zeros(NumDof, NumMod);
PhiMat(:, 1:6) = PhiRbMat;
if NumMod > 6
    PhiFlexMat = PhiRawMat(:, 7:NumMod);
    PhiFlexMat = PhiFlexMat - PhiRbMat * (PhiRbMat' * (MassMat * PhiFlexMat));
    for k = 1:(NumMod - 6)
        CurVec  = PhiFlexMat(:, k);
        NormVal = sqrt(CurVec' * (MassMat * CurVec));
        PhiMat(:, 6 + k) = CurVec / NormVal;
    end
end

OmgVec      = OmgRawVec;
OmgVec(1:6) = 0.0;
FeqVec      = OmgVec / (2.0 * pi);

OrthoRbErr  = norm(PhiMat(:, 1:6)' * MassMat * PhiMat(:, 1:6) - eye(6), 'fro');
OrthoAllErr = norm(PhiMat' * MassMat * PhiMat - eye(NumMod), 'fro');

% =========================================================================
% 3. 式(2.48)-(2.51): 装配模态状态空间 SYS_p (A_p, B_p, C_p, D_p)
% =========================================================================
if DropTransRb
    KeepIdx = 4:NumMod;
else
    KeepIdx = 1:NumMod;
end

NumKeep    = length(KeepIdx);
PhiKeepMat = PhiMat(:, KeepIdx);
OmgKeepVec = OmgVec(KeepIdx);
DampVec    = DampGlob * ones(NumKeep, 1);

% 状态向量 x = [q; q_dot], 维度 2*NumKeep
ApMat = [zeros(NumKeep, NumKeep), eye(NumKeep); ...
         -diag(OmgKeepVec.^2),    -diag(2.0 * DampVec .* OmgKeepVec)];
BpMat = [zeros(NumKeep, 10); ...
         PhiKeepMat' * fem.B_u];

% 72 维输出 y1: 11 光学节点 66 DOF + Node 10291 三转角 (67..69) + 三角速率 (70..72)
CoptModMat = fem.C_opt * PhiKeepMat;
CrotModMat = fem.C_ssm_rot * PhiKeepMat;
CpMat = [CoptModMat,          zeros(66, NumKeep); ...
         CrotModMat,          zeros(3, NumKeep); ...
         zeros(3, NumKeep),   CrotModMat];
DpMat = zeros(72, 10);

SYS_p = struct();
SYS_p.A             = ApMat;
SYS_p.B             = BpMat;
SYS_p.C             = CpMat;
SYS_p.D             = DpMat;
SYS_p.n_modes_kept  = NumKeep;
SYS_p.n_states      = 2 * NumKeep;
SYS_p.n_inputs      = 10;
SYS_p.n_outputs     = 72;
SYS_p.keep_idx      = KeepIdx;
SYS_p.zeta_global   = DampGlob;
SYS_p.drop_trans_rb = DropTransRb;

% =========================================================================
% 4. 配置 B (稀疏移位反演 eigs) 与前 50 阶 MAC 交叉正交矩阵
%    式(2.40)/(2.47): 广义特征值与 MAC 交叉正交
% =========================================================================
NumMac      = min(50, NumMod);
MacMat      = [];
MacDiagVec  = [];
MacDiagMean = NaN;

if DoMac
    ShiftVal   = 1.0;
    StiffSpMat = sparse(StiffMat + ShiftVal * MassMat);
    MassSpMat  = sparse(MassMat);
    EigsOpt    = struct();
    EigsOpt.tol   = 1e-10;
    EigsOpt.maxit = 600;
    EigsOpt.issym = 1;

    [EigVecB, EigValB] = eigs(StiffSpMat, MassSpMat, NumMac, 'sm', EigsOpt);
    EigBVec            = real(diag(EigValB)) - ShiftVal;
    [~, SortIdxB]      = sort(EigBVec, 'ascend');
    PhiBMat            = real(EigVecB(:, SortIdxB));

    % 配置 B 施加相同的 Gram-Schmidt 刚体基对齐
    PhiBMat(:, 1:6) = PhiRbMat;
    if NumMac > 6
        PhiBFlexMat = PhiBMat(:, 7:NumMac);
        PhiBFlexMat = PhiBFlexMat - PhiRbMat * (PhiRbMat' * (MassMat * PhiBFlexMat));
        for k = 1:(NumMac - 6)
            CurVec = PhiBFlexMat(:, k);
            PhiBMat(:, 6 + k) = CurVec / sqrt(CurVec' * (MassMat * CurVec));
        end
    end

    % 质量加权 MAC 矩阵 (式 2.47)
    PhiAMat     = PhiMat(:, 1:NumMac);
    GramAbMat   = PhiAMat' * (MassMat * PhiBMat);
    NormAVec    = sum(PhiAMat .* (MassMat * PhiAMat), 1)';
    NormBVec    = sum(PhiBMat .* (MassMat * PhiBMat), 1);
    MacMat      = (GramAbMat .^ 2) ./ (NormAVec * NormBVec);
    MacDiagVec  = diag(MacMat);
    MacDiagMean = mean(MacDiagVec);
end

% =========================================================================
% 5. 封装输出结构体 (保持接口字段严格不变)
% =========================================================================
res = struct();
res.n_modes         = NumMod;
res.Phi             = PhiMat;
res.omega           = OmgVec;
res.freqs_hz        = FeqVec;
res.rb_freqs_raw_hz = RbFeqRawVec;
res.ortho_rb_err    = OrthoRbErr;
res.ortho_all_err   = OrthoAllErr;
res.SYS_p           = SYS_p;
res.MAC             = MacMat;
res.mac_diag        = MacDiagVec;
res.mac_diag_mean   = MacDiagMean;
end
