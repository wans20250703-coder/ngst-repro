function res = solve_freq_psd(A, B, C, D, S_ww_handle, f_min, f_max, n_base)
% SOLVE_FREQ_PSD 自适应共振峰加密频域 PSD 与累计 RMS 求解器
%
% 功能简述:
%   在基础对数频率网格上围绕系统轻阻尼极点执行半功率带宽局部加密，结合平衡与
%   实 Schur 分解加速频响矩阵计算，按统一单边 Hz PSD 标准积分求取累计 RMS。
% 对应论文:
%   de Weck & Miller (1999) Ch. 3.2, 式 (3.25)–(3.38)（频域功率谱密度与累计 RMS 法）。
% 输入:
%   A, B, C, D  - 连续状态空间矩阵 (w -> z)
%   S_ww_handle - 单边扰动 PSD 函数句柄 @(f_hz)，返回 (nw x nw) 矩阵
%   f_min       - 起始频率 [Hz]（可选，默认 1e-2）
%   f_max       - 截止频率 [Hz]（可选，默认 1e4）
%   n_base      - 基础对数网格点数（可选，默认 800）
% 输出:
%   res         - 求解结果结构体，包含字段:
%                 f_hz, G_mag, S_ww_diag, S_zz_diag, cum_rms, norm_area, rms_z
% 兼容声明:
%   严格兼容 MATLAB R2015a 及 GNU Octave 7.3+（单文件单函数、单引号语法）。

%% 1. 默认频率范围与自适应共振加密网格构造
if nargin < 6 || isempty(f_min), f_min = 1e-2; end
if nargin < 7 || isempty(f_max), f_max = 1e4; end
if nargin < 8 || isempty(n_base), n_base = 800; end

feqGridVec = logspace(log10(f_min), log10(f_max), n_base);
[balMat, A_bal] = balance(A);
poleVec = eig(A_bal);
% 提取频带内谐振极点频率 Feq = |Im(pole)| / (2*pi)
feqPoleVec = unique(abs(imag(poleVec)) / (2 * pi));
feqPoleVec = feqPoleVec(feqPoleVec > f_min & feqPoleVec < f_max);

feqExtraVec = [];
% 对数对称偏移序列，覆盖共振峰半功率带宽 0.05*zeta 至 40*zeta
logStepVec = logspace(-2.5, 2.2, 100);
for poleIdx = 1:length(feqPoleVec)
    feqPole = feqPoleVec(poleIdx);
    matchIdx = find(abs(abs(imag(poleVec)) / (2 * pi) - feqPole) < 1e-5 * max(1, feqPole), 1, 'first');
    % 极点阻尼比 zeta_k = |Re(p)| / |p|
    dampK = max(1e-5, abs(real(poleVec(matchIdx))) / max(1e-12, abs(poleVec(matchIdx))));
    relOffVec = dampK * logStepVec;
    feqLocVec = [feqPole * (1 - fliplr(relOffVec)), feqPole, feqPole * (1 + relOffVec)];
    feqLocVec = feqLocVec(feqLocVec >= f_min & feqLocVec <= f_max);
    feqExtraVec = [feqExtraVec, feqLocVec]; %#ok<AGROW>
end

feqHzVec = unique(sort([feqGridVec, feqExtraVec]));
feqNum = length(feqHzVec);
outNum = size(C, 1);
distNum = size(B, 2);

%% 2. 实 Schur 分解与逐频点 PSD 计算
% 平衡后化为拟上三角实 Schur 型以加速复矩阵求逆
[orthMat, schurMat] = schur(A_bal, 'real');
B_schur = orthMat' * (balMat \ B);
C_schur = (C * balMat) * orthMat;
stateNum = size(A, 1);
eyeMat = eye(stateNum);

psdZMat = zeros(outNum, feqNum);
psdWMat = zeros(distNum, feqNum);
tfMagArr = zeros(outNum, distNum, feqNum);

for feqIdx = 1:feqNum
    angFeq = 2 * pi * feqHzVec(feqIdx);
    % 式(3.26): 频率响应矩阵 G(jw) = C * (jw*I - A)^(-1) * B + D
    tfMat = C_schur * ((1j * angFeq * eyeMat - schurMat) \ B_schur) + D;
    tfMagArr(:, :, feqIdx) = abs(tfMat);
    psdWMatK = S_ww_handle(feqHzVec(feqIdx));
    psdWMat(:, feqIdx) = real(diag(psdWMatK));
    % 式(3.29): 单边性能输出功率谱 S_zz(f) = G(j2*pi*f) * S_ww(f) * G^H(j2*pi*f)
    psdZMatK = tfMat * psdWMatK * tfMat';
    psdZMat(:, feqIdx) = max(0.0, real(diag(psdZMatK)));
end

%% 3. 梯形数值积分求取累计方差、累计 RMS 与归一化面积
cumVarMat = zeros(outNum, feqNum);
for outIdx = 1:outNum
    % 式(3.35)–(3.36): 累计方差 sigma_z^2(f) = int_{f_min}^{f} S_zz(nu) d(nu)
    cumVarMat(outIdx, :) = cumtrapz(feqHzVec, psdZMat(outIdx, :));
end
cumRmsMat = sqrt(max(0.0, cumVarMat));
rmsZVec = cumRmsMat(:, end);

normAreaMat = zeros(outNum, feqNum);
for outIdx = 1:outNum
    if cumVarMat(outIdx, end) > 0
        normAreaMat(outIdx, :) = cumVarMat(outIdx, :) / cumVarMat(outIdx, end);
    end
end

%% 4. 封装输出结构体（保持跨模块字段名不变）
res = struct();
res.f_hz = feqHzVec;
res.G_mag = tfMagArr;
res.S_ww_diag = psdWMat;
res.S_zz_diag = psdZMat;
res.cum_rms = cumRmsMat;
res.norm_area = normAreaMat;
res.rms_z = rmsZVec;
end
