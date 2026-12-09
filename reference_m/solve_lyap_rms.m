function res = solve_lyap_rms(A, B, C, S_dd)
% SOLVE_LYAP_RMS 稳态连续时间 Lyapunov 协方差与 RMS 性能求解器
%
% 功能简述:
%   基于对角相似变换平衡预处理求解连续时间代数 Lyapunov 方程，有效抑制多物理
%   量纲跨度（如 sc = 1e9 nm/m）导致的病态误差，输出稳态状态协方差与性能 RMS。
% 对应论文:
%   de Weck & Miller (1999) Ch. 3.3, 式 (3.52)–(3.57)（Lyapunov 状态空间协方差法）。
% 输入:
%   A    - 增广状态转移矩阵 (n x n)
%   B    - 白噪声扰动输入矩阵 (n x m)
%   C    - 性能输出矩阵 (p x n)
%   S_dd - 连续双边白噪声强度矩阵 (m x m)（可选，默认单位阵 eye(m)）
% 输出:
%   res  - 求解结果结构体，包含字段:
%          Sigma_q (状态协方差), Sigma_z (输出协方差),
%          rms_vec (各通道 RMS), residual_norm (归一化残差范数)
% 兼容声明:
%   严格兼容 MATLAB R2015a 及 GNU Octave 7.3+（单文件单函数、单引号语法）。

%% 1. 默认白噪声强度与对角平衡预处理
if nargin < 4 || isempty(S_dd)
    S_dd = eye(size(B, 2));
end

% 对角相似变换 A_bal = balMat \ A * balMat，压降系统矩阵条件数
[balMat, A_bal] = balance(A);

maxReEig = max(real(eig(A_bal)));
if maxReEig >= 0
    error('solve_lyap_rms:UnstableSystem', ...
        '系统矩阵 A 非渐近稳定 (max Re(eig) = %.4e)，无法求解稳态 Lyapunov 方程。', maxReEig);
end

%% 2. 平衡空间 Lyapunov 方程求解
B_bal = balMat \ B;
% 式(3.53): 平衡空间输入协方差项 Q_bal = B_bal * S_dd * B_bal'
Q_bal = B_bal * S_dd * B_bal';
Q_bal = 0.5 * (Q_bal + Q_bal');

% 式(3.54): 稳态连续 Lyapunov 方程 A_bal * Cov + Cov * A_bal' + Q_bal = 0
covBalMat = lyap(A_bal, Q_bal);
covBalMat = 0.5 * (covBalMat + covBalMat');

%% 3. 逆变换还原、残差校验与输出 RMS 计算
% 还原至原始状态空间: Sigma_q = balMat * covBalMat * balMat'
covQMat = balMat * covBalMat * balMat';
covQMat = 0.5 * (covQMat + covQMat');

resMat = A_bal * covBalMat + covBalMat * A_bal' + Q_bal;
resNorm = norm(resMat, 'fro') / max(1.0, norm(Q_bal, 'fro'));

% 式(3.56)–(3.57): 性能输出协方差 Sigma_z = C * Sigma_q * C' 及 RMS = sqrt(diag(Sigma_z))
C_bal = C * balMat;
covZMat = C_bal * covBalMat * C_bal';
covZMat = 0.5 * (covZMat + covZMat');
varDiagVec = max(0.0, diag(covZMat));
rmsVec = sqrt(varDiagVec);

%% 4. 封装输出结构体（保持跨模块字段名不变）
res = struct();
res.Sigma_q = covQMat;
res.Sigma_z = covZMat;
res.rms_vec = rmsVec;
res.residual_norm = resNorm;
end
