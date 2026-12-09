function svd_out = compute_svd_surrogate(lom, n_freq_bench)
% COMPUTE_SVD_SURROGATE 基于 SVD 的波前灵敏度矩阵 K3 代理降阶
% 依据: de Weck & Miller (1999) Ch. 4.2 (式 4.31-4.45)
%   - 式(4.43): SVD 无损代理矩阵 K3_bar = S3(1:74,1:74) * V3'
%     满足二次型守恒 y'*K3'*K3*y == y'*K3_bar'*K3_bar*y, 零精度损失降维 (1845 -> 74)
%   - 注: K1 (2 x 74) 原样保留用于 FSM 闭环反馈, 严禁替换
% 兼容: MATLAB R2015a 与 GNU Octave 7.3+ (单文件单函数)
%
% 输入:
%   lom          - build_ngst_optics_lom 返回的光学模型结构体
%   n_freq_bench - 频域矩阵乘法加速比基准频点数 (默认 1000)
%
% 输出:
%   svd_out      - SVD 代理降阶结果结构体 (K1, K3_bar, sigma3, bench 等字段严格不变)

if nargin < 2 || isempty(n_freq_bench)
    NumFeqBench = 1000;
else
    NumFeqBench = n_freq_bench;
end

SensK3Mat        = lom.K3;
[NumRay, NumY]   = size(SensK3Mat);

% =========================================================================
% 1. 式(4.43): SVD 无损代理矩阵 K3_bar 构造 (K3 = U3*S3*V3')
% =========================================================================
[U3Mat, S3Mat, V3Mat] = svd(SensK3Mat, 'econ');
K3BarMat              = S3Mat(1:NumY, 1:NumY) * V3Mat';
SingVec               = diag(S3Mat);
RankTol               = max(size(SensK3Mat)) * eps(max(SingVec));
EffRank               = sum(SingVec > RankTol);

% =========================================================================
% 2. 二次型守恒与随机位移向量 RMS WFE 零误差校验 (Ch. 4.2)
% =========================================================================
GramFullMat = SensK3Mat' * SensK3Mat;
GramSvdMat  = K3BarMat'  * K3BarMat;
GramRelErr  = norm(GramFullMat - GramSvdMat, 'fro') / norm(GramFullMat, 'fro');

NumTrial = 20;
RngState = [];
if exist('OCTAVE_VERSION', 'builtin') > 0
    rand('state', 201504);
else
    RngState = rng(201504, 'twister');
end

RelErrVec  = zeros(NumTrial, 1);
RmsFullVec = zeros(NumTrial, 1);
RmsSvdVec  = zeros(NumTrial, 1);

for k = 1:NumTrial
    YRandVec      = 1e-6 * (2.0 * rand(NumY, 1) - 1.0);
    RmsFull       = sqrt((1.0 / NumRay) * (YRandVec' * (SensK3Mat' * (SensK3Mat * YRandVec))));
    RmsSvd        = sqrt((1.0 / NumRay) * (YRandVec' * (K3BarMat'  * (K3BarMat  * YRandVec))));
    RmsFullVec(k) = RmsFull;
    RmsSvdVec(k)  = RmsSvd;
    if RmsFull > 0
        RelErrVec(k) = abs(RmsFull - RmsSvd) / RmsFull;
    else
        RelErrVec(k) = abs(RmsFull - RmsSvd);
    end
end
MaxRmsRelErr = max(RelErrVec);

% =========================================================================
% 3. 1000 频点矩阵乘法加速比基准测试 (n_dist = 6)
% =========================================================================
NumDist = 6;
HFeqArr = rand(NumY, NumDist, NumFeqBench) - 0.5;

% 预热消除首次 BLAS 初始化抖动
WWarmFull = SensK3Mat * HFeqArr(:, :, 1);
WWarmSvd  = K3BarMat  * HFeqArr(:, :, 1);
clear WWarmFull WWarmSvd;

T0         = tic;
PsdFullVec = zeros(NumFeqBench, 1);
for FeqIdx = 1:NumFeqBench
    HwMat              = HFeqArr(:, :, FeqIdx);
    WwMat              = SensK3Mat * HwMat;
    PsdFullVec(FeqIdx) = sum(sum(WwMat .* WwMat)) / NumRay;
end
TFull = toc(T0);

T1        = tic;
PsdSvdVec = zeros(NumFeqBench, 1);
for FeqIdx = 1:NumFeqBench
    HwMat             = HFeqArr(:, :, FeqIdx);
    WbwMat            = K3BarMat * HwMat;
    PsdSvdVec(FeqIdx) = sum(sum(WbwMat .* WbwMat)) / NumRay;
end
TSvd = toc(T1);

BenchRelErr = max(abs(PsdFullVec - PsdSvdVec) ./ max(PsdFullVec, 1e-30));
SpeedupVal  = TFull / max(TSvd, 1e-12);

if ~isempty(RngState)
    rng(RngState);
end

% =========================================================================
% 4. 封装输出结构体 (原样保留 K1, 接口字段严格不变)
% =========================================================================
svd_out = struct();
svd_out.K1              = lom.K1;
svd_out.K3_bar          = K3BarMat;
svd_out.U3              = U3Mat;
svd_out.S3              = S3Mat;
svd_out.V3              = V3Mat;
svd_out.sigma3          = SingVec;
svd_out.eff_rank        = EffRank;
svd_out.n_rays          = NumRay;
svd_out.n_y             = NumY;
svd_out.gram_rel_err    = GramRelErr;
svd_out.max_rms_rel_err = MaxRmsRelErr;
svd_out.rms_full_sample = RmsFullVec(1);
svd_out.rms_svd_sample  = RmsSvdVec(1);

Bench = struct();
Bench.n_freq      = NumFeqBench;
Bench.n_dist      = NumDist;
Bench.t_full_s    = TFull;
Bench.t_svd_s     = TSvd;
Bench.speedup     = SpeedupVal;
Bench.psd_rel_err = BenchRelErr;
svd_out.bench     = Bench;
end
