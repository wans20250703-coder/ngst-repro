function res = solve_time_ode(A, B, C, D, T_total, ts, seed, T_transient)
% SOLVE_TIME_ODE 带限白噪声时域状态空间仿真求解器
%
% 功能简述:
%   采用零阶保持精确矩阵指数离散化 (expm) 推进连续 LTI 增广状态空间模型，避免
%   刚性系统变步长发散；离散带限白噪声严格按 Var(d_k) = 1/ts 标定以对应连续单位
%   双边白噪声强度 S_dd = 1。
% 对应论文:
%   de Weck & Miller (1999) Ch. 3.1, 式 (3.1)–(3.8)（时域带限白噪声仿真与稳态 RMS）。
% 输入:
%   A, B, C, D  - 增广状态空间矩阵 (d -> z)
%   T_total     - 总仿真时长 [s]
%   ts          - 采样时间步长 [s]（建议 <= 1/(100*f_max)）
%   seed        - 随机数种子（可选，默认 42）
%   T_transient - 剔除初始瞬态时长 [s]（可选，默认 0.2 * T_total）
% 输出:
%   res         - 仿真结果结构体，包含字段:
%                 t, d, z, mean_z, rms_z, ts
% 兼容声明:
%   严格兼容 MATLAB R2015a 及 GNU Octave 7.3+（单文件单函数、单引号语法）。

%% 1. 默认参数与跨平台随机种子初始化
if nargin < 7 || isempty(seed), seed = 42; end
if nargin < 8 || isempty(T_transient), T_transient = 0.2 * T_total; end

if is_octave()
    randn('seed', seed); %#ok<RAND>
else
    rng(seed, 'twister');
end

stateNum = size(A, 1);
distNum = size(B, 2);
outNum = size(C, 1);

%% 2. 精确零阶保持 (ZOH) 矩阵指数离散化
% 增广矩阵指数 expm([A, B; 0, 0] * ts) 同步给出 Ad 与 Bd
augMat = [A, B; zeros(distNum, stateNum + distNum)];
expAugMat = expm(augMat * ts);
A_disc = expAugMat(1:stateNum, 1:stateNum);
B_disc = expAugMat(1:stateNum, stateNum + 1:stateNum + distNum);

%% 3. 带限白噪声生成与离散状态递推
stepNum = floor(T_total / ts) + 1;
timVec = (0:stepNum - 1) * ts;

% 式(3.3): 连续单位双边白噪声在步长 ts 下的带限离散实现 Var(d_k) = 1 / ts
distMat = randn(distNum, stepNum) / sqrt(ts);
outMat = zeros(outNum, stepNum);
stateVec = zeros(stateNum, 1);

for stepIdx = 1:stepNum
    outMat(:, stepIdx) = C * stateVec + D * distMat(:, stepIdx);
    stateVec = A_disc * stateVec + B_disc * distMat(:, stepIdx);
end

%% 4. 稳态段均值与均方根 (RMS) 统计
ssIdxVec = find(timVec >= T_transient);
outSsMat = outMat(:, ssIdxVec);
meanZVec = mean(outSsMat, 2);
% 式(3.7): 剔除初始瞬态后的稳态性能标准差 / RMS
rmsZVec = sqrt(mean((outSsMat - repmat(meanZVec, 1, size(outSsMat, 2))).^2, 2));

%% 5. 封装输出结构体（保持跨模块字段名不变）
res = struct();
res.t = timVec;
res.d = distMat;
res.z = outMat;
res.mean_z = meanZVec;
res.rms_z = rmsZVec;
res.ts = ts;
end
