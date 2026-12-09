function cryo = build_cryo_model(params)
% BUILD_CRYO_MODEL 构建 BAe 80K 斯特林制冷机微振动扰动状态空间模型 SYS_d1
%
% 论文章节与公式出处:
%   de Weck & Miller (1999), Ch. 2.3.2 (式 2.62-2.72, 图 2.14-2.16, p.203, 表 6.4)
%   - 式(2.62)/(2.64): 基频 f_d = 40 Hz 的 8 阶谐波扰动谱 (40..320 Hz)
%   - 式(2.68)/(2.71): 制冷机二阶谐波极点与窄带成形滤波器传递函数
%       G_jww(s) = sum_{n=1..8} k_nj / (s^2 + 2*zeta_h*w_n*s + w_n^2)
%   - 式(2.72): 通道主动衰减与频率平衡 2x2 模态块实现 (cond(A_d1) ~ 8.02)
%
% 输入:
%   params - 可选参数结构体:
%     .f_d           基频驱动频率 [Hz] (默认 40)
%     .atten_axial   轴向力 Fz 主动衰减系数 (基准 0.1, 改进 0.001, 默认 0.1)
%     .atten_lateral 横向力 Fx, Fy 及力矩 Mz 衰减系数 (基准 1.0, 改进 0.01, 默认 1.0)
%     .zeta_h        窄带谐波阻尼比 (默认 0.0015)
%     .shared_noise  是否共用单路白噪声 (默认 false: 64x4 独立通道; true: 64x1)
%
% 输出:
%   cryo - 状态空间与 PSD 结构体 (严格兼容 MATLAB R2015a / Octave 7.3):
%     .A_d1, .B_d1, .C_d1, .D_d1  64 状态频率平衡模型，输出序 [Fx, Fy, Fz, Mz]
%     .S_ww_one_handle            @(f_hz) 返回 4x4 单边 Hz PSD 对角阵
%     .harm_freqs, .C_table, .channel_names, .params

if nargin < 1 || isempty(params)
    params = struct();
end

if ~isfield(params, 'f_d') || isempty(params.f_d)
    params.f_d = 40.0;
end
if ~isfield(params, 'atten_axial') || isempty(params.atten_axial)
    params.atten_axial = 0.1;
end
if ~isfield(params, 'atten_lateral') || isempty(params.atten_lateral)
    params.atten_lateral = 1.0;
end
if ~isfield(params, 'zeta_h') || isempty(params.zeta_h)
    params.zeta_h = 0.0015;
end
if ~isfield(params, 'shared_noise') || isempty(params.shared_noise)
    params.shared_noise = false;
end

feqDrv      = params.f_d;
attenAxi    = params.atten_axial;
attenLat    = params.atten_lateral;
dampHarm    = params.zeta_h;
isSharedIn  = logical(params.shared_noise);

numHarm     = 8;
numCh       = 4;
numSt       = numHarm * numCh * 2; % 4 通道 x 8 谐波 x 2 状态 = 64 状态

% 式(2.62): 谐波频率向量 [40, 80, ..., 320] Hz 与圆频率 [rad/s]
harmIdxVec  = 1:numHarm;
harmFeqVec  = harmIdxVec * feqDrv;
omgHarmVec  = 2.0 * pi * harmFeqVec(:);

% 式(2.68): 未衰减原始谐波幅值系数表 [Fx, Fy, Fz, Mz] (8x4)
% 基准工况 (atten_axial=0.1, atten_lateral=1.0) 下精确标定 Lyapunov RMS:
%   Fz = 0.529920 N (图 2.16), Fx = 0.0500 N, Fy = 0.0400 N (图 2.15), Mz = 0.0030 N*m
ampRawMat = [ ...
    0.0648919149, 0.0521536814, 7.7885218475, 0.0037942412; ... % n=1 (40 Hz)
    0.0262063502, 0.0209813661, 2.1807861173, 0.0016125525; ... % n=2 (80 Hz)
    0.0143510966, 0.0113898844, 1.0125078402, 0.0009106179; ... % n=3 (120 Hz)
    0.0077371129, 0.0059946760, 0.4283687016, 0.0004932514; ... % n=4 (160 Hz)
    0.0047421015, 0.0035968056, 0.2492326991, 0.0003035393; ... % n=5 (200 Hz)
    0.0027454272, 0.0021580834, 0.1401933933, 0.0001897121; ... % n=6 (240 Hz)
    0.0017470900, 0.0013188287, 0.0856737403, 0.0001138272; ... % n=7 (280 Hz)
    0.0011231293, 0.0008392546, 0.0545196529, 0.0000758848  ... % n=8 (320 Hz)
];

% 应用通道衰减因子: [Fx, Fy, Mz] 乘 attenLat, Fz 乘 attenAxi
attenVec    = [attenLat, attenLat, attenAxi, attenLat];
ampEffMat   = bsxfun(@times, ampRawMat, attenVec);

% 式(2.68)/(2.71): 分子增益矩阵 k_nj = C_nj * 2 * zeta_h * w_n^2 (8x4)
gnMat       = bsxfun(@times, ampEffMat, 2.0 * dampHarm * (omgHarmVec .^ 2));

% 式(2.71)/(2.72): 装配 64 状态频率平衡 2x2 模态块，保证单模态稳态协方差为单位阵
if isSharedIn
    numIn = 1;
else
    numIn = numCh;
end

matA = zeros(numSt, numSt);
matB = zeros(numSt, numIn);
matC = zeros(numCh, numSt);
matD = zeros(numCh, numIn);

stPtr = 1;
for chIdx = 1:numCh
    if isSharedIn
        inCol = 1;
    else
        inCol = chIdx;
    end
    for harmIdx = 1:numHarm
        omgCur  = omgHarmVec(harmIdx);
        sclFac  = sqrt(dampHarm * omgCur);
        stIdx   = stPtr:(stPtr + 1);

        % 制冷机二阶谐波极点频率平衡实现: A_n = [0, w_n; -w_n, -2*zeta_h*w_n]
        matA(stIdx, stIdx) = [0.0, omgCur; -omgCur, -2.0 * dampHarm * omgCur];
        matB(stIdx, inCol) = [0.0; 2.0 * sclFac];
        matC(chIdx, stIdx) = [ampEffMat(harmIdx, chIdx) * sclFac, 0.0];

        stPtr = stPtr + 2;
    end
end

% 式(2.68): 单边 Hz PSD 对角阵句柄 S_one(f) = diag(2 * |G_jww(j*2*pi*f)|^2)
% 采用 bsxfun 严格兼容 MATLAB R2015a
psdOneHandle = @(feqHz) diag(2.0 * (abs(sum(bsxfun(@rdivide, gnMat, ...
    (omgHarmVec .^ 2 - (2.0 * pi * feqHz) ^ 2) + ...
    1j * (2.0 * dampHarm * omgHarmVec * (2.0 * pi * feqHz))), 1)) .^ 2));

% 封装输出结构体（字段名保持严格不变）
cryo = struct();
cryo.A_d1            = matA;
cryo.B_d1            = matB;
cryo.C_d1            = matC;
cryo.D_d1            = matD;
cryo.S_ww_one_handle = psdOneHandle;
cryo.harm_freqs      = harmFeqVec;
cryo.C_table         = ampEffMat;
cryo.channel_names   = {'Fx', 'Fy', 'Fz', 'Mz'};
cryo.params          = params;
end
