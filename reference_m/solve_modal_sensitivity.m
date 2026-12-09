function sens = solve_modal_sensitivity(model, mode_idx, is_closed_loop)
% SOLVE_MODAL_SENSITIVITY 双 Lyapunov 伴随方程模态参数归一化灵敏度求解器
%
% 功能简述:
%   求解主 Lyapunov 方程与伴随 Lyapunov 方程，利用伴随迹解析公式计算指定阶模态的
%   固有频率 omega_i、阻尼比 zeta_i 及模态质量 m_tilde_i 的归一化灵敏度，并执行中心
%   差分数值交叉校验。
% 对应论文:
%   de Weck & Miller (1999) Ch. 5.1, 式 (5.4)–(5.6), (5.9) 及表 5.1、Fig. 5.1。
% 输入:
%   model          - build_3dof_model 返回的 3-DOF 模型结构体
%   mode_idx       - 目标模态阶次索引（3-DOF 中光学可观柔性模态为 3）
%   is_closed_loop - 逻辑开关，false=开环 (SYS_ozd)，true=闭环 (SYS_czd)（默认 false）
% 输出:
%   sens           - 灵敏度结果结构体，包含字段:
%                    sigma_z, ns_omega, ns_zeta, ns_m_modal,
%                    ns_omega_fd, ns_zeta_fd, Sigma_q, L
% 兼容声明:
%   严格兼容 MATLAB R2015a 及 GNU Octave 7.3+（单文件单函数、单引号语法）。

%% 1. 系统选择与双 Lyapunov 方程求解（式 5.4–5.5）
if nargin < 3
    is_closed_loop = false;
end

if ~is_closed_loop
    sysStru = model.ozd;
else
    sysStru = model.czd;
end

A_mat = sysStru.A;
B_mat = sysStru.B;
C_mat = sysStru.C;

% 式(5.4): 求解主 Lyapunov 方程得稳态状态协方差 Sigma_q 与性能 RMS sigma_z
lyapRes = solve_lyap_rms(A_mat, B_mat, C_mat);
covQMat = lyapRes.Sigma_q;
rmsZ = lyapRes.rms_vec(1);

% 式(5.5): 对角平衡求解伴随 Lyapunov 方程 A'*L + L*A + C'*C = 0
[balMat, A_bal] = balance(A_mat);
C_bal = C_mat * balMat;
adjBalMat = lyap(A_bal', C_bal' * C_bal);
adjMat = (balMat' \ adjBalMat) / balMat;
adjMat = 0.5 * (adjMat + adjMat');

%% 2. 固有频率与阻尼比解析灵敏度（式 5.6）
% 定位第 mode_idx 阶模态位移 xi 与速度 dxi 在增广状态向量中的索引
distStateNum = size(model.Ad, 1);
dispIdx = distStateNum + mode_idx;
velIdx = distStateNum + 3 + mode_idx;

angFeqI = model.omega(mode_idx);
dampI = model.zeta(mode_idx);

% 构造系统矩阵偏导数 dA/d(omega_i) 与 dA/d(zeta_i)
dA_dFeqMat = zeros(size(A_mat));
dA_dFeqMat(velIdx, dispIdx) = -2 * angFeqI;
dA_dFeqMat(velIdx, velIdx)  = -2 * dampI;

dA_dDampMat = zeros(size(A_mat));
dA_dDampMat(velIdx, velIdx) = -2 * angFeqI;

% 式(5.6): 双 Lyapunov 伴随迹灵敏度 d(sigma_z^2)/dp = tr(L * (dA/dp * Sigma_q + Sigma_q * dA'/dp))
dVar_dFeq  = trace(adjMat * (dA_dFeqMat * covQMat + covQMat * dA_dFeqMat'));
dVar_dDamp = trace(adjMat * (dA_dDampMat * covQMat + covQMat * dA_dDampMat'));

dSig_dFeq  = dVar_dFeq / (2 * rmsZ);
dSig_dDamp = dVar_dDamp / (2 * rmsZ);

% 式(5.9): 归一化灵敏度 ns_p = (p / sigma_z) * (d sigma_z / d p)
sensFeq  = (angFeqI / rmsZ) * dSig_dFeq;
sensDamp = (dampI / rmsZ) * dSig_dDamp;

%% 3. 模态质量 m_tilde_i 解析灵敏度（振型幂律求导）
% 质量归一化振型按 Phi(:,i) ~ m_tilde_i^(-1/2) 缩放，对 Bw*Cd, Cz, Bu*Dc*Cy 等求导
modalMassI = model.M_modal(mode_idx, mode_idx);
dA_dMassMat = zeros(size(A_mat));
dC_dMassMat = zeros(size(C_mat));

dA_dMassMat(velIdx, 1:distStateNum) = -0.5 / modalMassI * A_mat(velIdx, 1:distStateNum);
dC_dMassMat(1, dispIdx) = -0.5 / modalMassI * C_mat(1, dispIdx);

if is_closed_loop
    ctrlStateNum = size(model.Ac, 1);
    ctrlIdxVec = distStateNum + 6 + (1:ctrlStateNum);
    fbMat = model.Bu * model.Dc * model.Cy;
    dA_dMassMat(velIdx, distStateNum + mode_idx) = ...
        dA_dMassMat(velIdx, distStateNum + mode_idx) - 1.0 / modalMassI * fbMat(3 + mode_idx, mode_idx);
    dA_dMassMat(velIdx, ctrlIdxVec) = -0.5 / modalMassI * A_mat(velIdx, ctrlIdxVec);
    dA_dMassMat(ctrlIdxVec, dispIdx) = -0.5 / modalMassI * A_mat(ctrlIdxVec, dispIdx);
end

% 式(5.6) 含输出阵偏导项: d(sigma_z^2)/dm = tr(Sigma_q * d(C'C)/dm) + tr(L * (dA/dm * Sigma_q + Sigma_q * dA'/dm))
dCtC_dMassMat = dC_dMassMat' * C_mat + C_mat' * dC_dMassMat;
dVar_dMass = trace(covQMat * dCtC_dMassMat) + trace(adjMat * (dA_dMassMat * covQMat + covQMat * dA_dMassMat'));
sensModalMass = (modalMassI / rmsZ) * (dVar_dMass / (2 * rmsZ));

%% 4. 中心差分数值交叉校验（相对步长 1e-4）
relEps = 1e-4;
A_feqP = A_mat;
A_feqP(velIdx, dispIdx) = -(angFeqI * (1 + relEps))^2;
A_feqP(velIdx, velIdx)  = -2 * dampI * angFeqI * (1 + relEps);

A_feqM = A_mat;
A_feqM(velIdx, dispIdx) = -(angFeqI * (1 - relEps))^2;
A_feqM(velIdx, velIdx)  = -2 * dampI * angFeqI * (1 - relEps);

if is_closed_loop
    % 闭环时需保留直接反馈矩阵 Bu*Dc*Cy 的刚度偏移项
    fbMat = model.Bu * model.Dc * model.Cy;
    A_feqP(velIdx, dispIdx) = A_feqP(velIdx, dispIdx) + fbMat(3 + mode_idx, mode_idx);
    A_feqM(velIdx, dispIdx) = A_feqM(velIdx, dispIdx) + fbMat(3 + mode_idx, mode_idx);
end

resFeqP = solve_lyap_rms(A_feqP, B_mat, C_mat);
resFeqM = solve_lyap_rms(A_feqM, B_mat, C_mat);
sigFeqP = resFeqP.rms_vec(1);
sigFeqM = resFeqM.rms_vec(1);
sensFeqFd = (angFeqI / rmsZ) * (sigFeqP - sigFeqM) / (2 * relEps * angFeqI);

A_dampP = A_mat; A_dampP(velIdx, velIdx) = -2 * dampI * (1 + relEps) * angFeqI;
A_dampM = A_mat; A_dampM(velIdx, velIdx) = -2 * dampI * (1 - relEps) * angFeqI;
resDampP = solve_lyap_rms(A_dampP, B_mat, C_mat);
resDampM = solve_lyap_rms(A_dampM, B_mat, C_mat);
sigDampP = resDampP.rms_vec(1);
sigDampM = resDampM.rms_vec(1);
sensDampFd = (dampI / rmsZ) * (sigDampP - sigDampM) / (2 * relEps * dampI);

%% 5. 封装输出结构体（保持跨模块字段名不变）
sens = struct();
sens.sigma_z = rmsZ;
sens.ns_omega = sensFeq;
sens.ns_zeta = sensDamp;
sens.ns_m_modal = sensModalMass;
sens.ns_omega_fd = sensFeqFd;
sens.ns_zeta_fd = sensDampFd;
sens.Sigma_q = covQMat;
sens.L = adjMat;
end
