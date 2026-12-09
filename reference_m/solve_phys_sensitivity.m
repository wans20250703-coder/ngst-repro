function sens = solve_phys_sensitivity(model, is_closed_loop)
% SOLVE_PHYS_SENSITIVITY 物理结构参数与控制增益归一化灵敏度求解器
%
% 功能简述:
%   基于双 Lyapunov 伴随迹公式与特征导数链式法则，计算 3-DOF 光机系统性能对物理
%   刚度 k、质量 m 以及闭环微分控制增益 Kd 的归一化灵敏度，并通过全模型重构中心
%   差分完成交叉校验。
% 对应论文:
%   de Weck & Miller (1999) Ch. 5.2 式 (5.14)–(5.27), 表 5.2, Fig. 5.3 及
%   Ch. 7.4 (p.215) 闭环控制增益灵敏度 ns_Kd。
% 输入:
%   model          - build_3dof_model 返回的 3-DOF 模型结构体
%   is_closed_loop - 逻辑开关，false=开环 (SYS_ozd)，true=闭环 (SYS_czd)（默认 false）
% 输出:
%   sens           - 灵敏度结果结构体，包含字段:
%                    sigma_z, ns_k, ns_m, ns_Kd, ns_k_fd, ns_m_fd, ns_Kd_fd
% 兼容声明:
%   严格兼容 MATLAB R2015a 及 GNU Octave 7.3+（单文件单函数、单引号语法）。

%% 1. 系统选择与双 Lyapunov 方程求解
if nargin < 2
    is_closed_loop = false;
end

p = model.params;
if ~is_closed_loop
    sysStru = model.ozd;
else
    sysStru = model.czd;
end

A_mat = sysStru.A;
B_mat = sysStru.B;
C_mat = sysStru.C;

% 式(5.4): 求解主 Lyapunov 方程
lyapRes = solve_lyap_rms(A_mat, B_mat, C_mat);
covQMat = lyapRes.Sigma_q;
rmsZ = lyapRes.rms_vec(1);

% 式(5.5): 对角平衡求解伴随 Lyapunov 方程 A'*L + L*A + C'*C = 0
[balMat, A_bal] = balance(A_mat);
C_bal = C_mat * balMat;
adjBalMat = lyap(A_bal', C_bal' * C_bal);
adjMat = (balMat' \ adjBalMat) / balMat;
adjMat = 0.5 * (adjMat + adjMat');

distStateNum = size(model.Ad, 1);
disp3Idx = distStateNum + 3;
vel3Idx  = distStateNum + 6;
angFeq3  = model.omega(3);
damp3    = model.zeta(3);

%% 2. 物理刚度 k 解析灵敏度（式 5.19）
% 式(5.19): 质量归一化振型不依赖 k，仅第 3 阶特征频率满足 d(w3)/dk = w3 / (2*k)
dFeq3_dStiff = angFeq3 / (2 * p.k);
dA_dStiffMat = zeros(size(A_mat));
dA_dStiffMat(vel3Idx, disp3Idx) = -2 * angFeq3 * dFeq3_dStiff;
dA_dStiffMat(vel3Idx, vel3Idx)  = -2 * damp3 * dFeq3_dStiff;

% 式(5.6): 伴随迹公式计算刚度方差偏导与归一化灵敏度
dVar_dStiff = trace(adjMat * (dA_dStiffMat * covQMat + covQMat * dA_dStiffMat'));
sensStiff = (p.k / rmsZ) * (dVar_dStiff / (2 * rmsZ));

%% 3. 物理质量 m 解析灵敏度（式 5.25–5.27）
% 式(5.25)–(5.27): d(w3)/dm = -w3/(2*m) 且质量归一化振型满足 d(Phi)/dm = -0.5/m * Phi
dFeq3_dMass = -angFeq3 / (2 * p.m);
dA_dMassMat = zeros(size(A_mat));
dC_dMassMat = zeros(size(C_mat));

dA_dMassMat(vel3Idx, disp3Idx) = -2 * angFeq3 * dFeq3_dMass;
dA_dMassMat(vel3Idx, vel3Idx)  = -2 * damp3 * dFeq3_dMass;
dA_dMassMat(vel3Idx, 1:distStateNum) = -0.5 / p.m * A_mat(vel3Idx, 1:distStateNum);
dC_dMassMat(1, disp3Idx) = -0.5 / p.m * C_mat(1, disp3Idx);

if is_closed_loop
    ctrlStateNum = size(model.Ac, 1);
    ctrlIdxVec = distStateNum + 6 + (1:ctrlStateNum);
    fbMat = model.Bu * model.Dc * model.Cy;
    dA_dMassMat(vel3Idx, disp3Idx)   = dA_dMassMat(vel3Idx, disp3Idx) - 1.0 / p.m * fbMat(6, 3);
    dA_dMassMat(vel3Idx, ctrlIdxVec) = -0.5 / p.m * A_mat(vel3Idx, ctrlIdxVec);
    dA_dMassMat(ctrlIdxVec, disp3Idx) = -0.5 / p.m * A_mat(ctrlIdxVec, disp3Idx);
end

dCtC_dMassMat = dC_dMassMat' * C_mat + C_mat' * dC_dMassMat;
dVar_dMass = trace(covQMat * dCtC_dMassMat) + trace(adjMat * (dA_dMassMat * covQMat + covQMat * dA_dMassMat'));
sensMass = (p.m / rmsZ) * (dVar_dMass / (2 * rmsZ));

%% 4. 闭环微分控制增益 Kd 伴随灵敏度（Ch. 7.4, p.215）
sensGnD = 0.0;
if is_closed_loop && p.strict_proper_pole <= 0
    % 控制器偏导: dCc/dKd = 1/tau_d^2, dDc/dKd = -1/tau_d
    dCc_dGnD = 1.0 / (p.tau_d^2);
    dDc_dGnD = -1.0 / p.tau_d;
    dA_dGnDMat = zeros(size(A_mat));
    dA_dGnDMat(distStateNum + 1:distStateNum + 6, distStateNum + 1:distStateNum + 6) = model.Bu * dDc_dGnD * model.Cy;
    dA_dGnDMat(distStateNum + 1:distStateNum + 6, distStateNum + 7) = model.Bu * dCc_dGnD;
    dVar_dGnD = trace(adjMat * (dA_dGnDMat * covQMat + covQMat * dA_dGnDMat'));
    sensGnD = (p.Kd / rmsZ) * (dVar_dGnD / (2 * rmsZ));
end

%% 5. 全模型重构中心差分交叉校验（相对扰动 1e-4）
relEps = 1e-4;

pStiffP = p; pStiffP.k = p.k * (1 + relEps); mdlStiffP = build_3dof_model(pStiffP);
pStiffM = p; pStiffM.k = p.k * (1 - relEps); mdlStiffM = build_3dof_model(pStiffM);
if ~is_closed_loop
    resStiffP = solve_lyap_rms(mdlStiffP.ozd.A, mdlStiffP.ozd.B, mdlStiffP.ozd.C);
    resStiffM = solve_lyap_rms(mdlStiffM.ozd.A, mdlStiffM.ozd.B, mdlStiffM.ozd.C);
else
    resStiffP = solve_lyap_rms(mdlStiffP.czd.A, mdlStiffP.czd.B, mdlStiffP.czd.C);
    resStiffM = solve_lyap_rms(mdlStiffM.czd.A, mdlStiffM.czd.B, mdlStiffM.czd.C);
end
sigStiffP = resStiffP.rms_vec(1);
sigStiffM = resStiffM.rms_vec(1);
sensStiffFd = (p.k / rmsZ) * (sigStiffP - sigStiffM) / (2 * relEps * p.k);

pMassP = p; pMassP.m = p.m * (1 + relEps); mdlMassP = build_3dof_model(pMassP);
pMassM = p; pMassM.m = p.m * (1 - relEps); mdlMassM = build_3dof_model(pMassM);
if ~is_closed_loop
    resMassP = solve_lyap_rms(mdlMassP.ozd.A, mdlMassP.ozd.B, mdlMassP.ozd.C);
    resMassM = solve_lyap_rms(mdlMassM.ozd.A, mdlMassM.ozd.B, mdlMassM.ozd.C);
else
    resMassP = solve_lyap_rms(mdlMassP.czd.A, mdlMassP.czd.B, mdlMassP.czd.C);
    resMassM = solve_lyap_rms(mdlMassM.czd.A, mdlMassM.czd.B, mdlMassM.czd.C);
end
sigMassP = resMassP.rms_vec(1);
sigMassM = resMassM.rms_vec(1);
sensMassFd = (p.m / rmsZ) * (sigMassP - sigMassM) / (2 * relEps * p.m);

sensGnDFd = 0.0;
if is_closed_loop
    pGnDP = p; pGnDP.Kd = p.Kd * (1 + relEps); mdlGnDP = build_3dof_model(pGnDP);
    pGnDM = p; pGnDM.Kd = p.Kd * (1 - relEps); mdlGnDM = build_3dof_model(pGnDM);
    resGnDP = solve_lyap_rms(mdlGnDP.czd.A, mdlGnDP.czd.B, mdlGnDP.czd.C);
    resGnDM = solve_lyap_rms(mdlGnDM.czd.A, mdlGnDM.czd.B, mdlGnDM.czd.C);
    sigGnDP = resGnDP.rms_vec(1);
    sigGnDM = resGnDM.rms_vec(1);
    sensGnDFd = (p.Kd / rmsZ) * (sigGnDP - sigGnDM) / (2 * relEps * p.Kd);
end

%% 6. 封装输出结构体（保持跨模块字段名不变）
sens = struct();
sens.sigma_z = rmsZ;
sens.ns_k = sensStiff;
sens.ns_m = sensMass;
sens.ns_Kd = sensGnD;
sens.ns_k_fd = sensStiffFd;
sens.ns_m_fd = sensMassFd;
sens.ns_Kd_fd = sensGnDFd;
end
