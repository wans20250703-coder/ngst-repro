function kist_res = simulate_kistler_pipeline(opts)
% SIMULATE_KISTLER_PIPELINE 反作用飞轮 Kistler 8 通道测力台合成加速辨识流水线
%
% 论文章节与公式出处:
%   de Weck & Miller (1999), Ch. 2.3.3 (式 2.80-2.85, 式 2.92, 表 2.3)
%   - 式(2.80)/(2.85): Kistler 8 通道压电测力台 6 轴力/力矩解算矩阵 T_kist
%   - 式(2.92): 0 -> 2400 RPM 加速扫频与基频不平衡系数 C1 二次最小二乘辨识
%
% 输入 opts（可选）:
%   .fs         - 采样率 [Hz] (默认 3840)
%   .N_fft      - FFT 点数 (默认 8192)
%   .rpm_max    - 最高加速转速 [RPM] (默认 2400)
%   .duration_s - 加速测试总时长 [s] (默认 120)
%   .a, .b      - Kistler 传感器 x/y 向半距 [m] (默认 0.12, 0.20)
%   .noise_std  - 传感器通道白噪声标准差 [N] (默认 1e-4)
%   .seed       - 随机种子 (默认 42)
%
% 输出 kist_res 结构体（所有外部字段名保持不变）:
%   .channel_labels, .C1_true_rpm, .C1_est_rpm, .C1_rel_err, .max_C1_rel_err,
%   .speed_rmse_rpm, .n_windows_used, .T_kist, .omega_rpm_est, .omega_rpm_true_win,
%   .amp_Fx, .amp_Fz, .amp_Mx, .opts

if nargin < 1 || isempty(opts)
    opts = struct();
end
if ~isfield(opts, 'fs') || isempty(opts.fs), opts.fs = 3840.0; end
if ~isfield(opts, 'N_fft') || isempty(opts.N_fft), opts.N_fft = 8192; end
if ~isfield(opts, 'rpm_max') || isempty(opts.rpm_max), opts.rpm_max = 2400.0; end
if ~isfield(opts, 'duration_s') || isempty(opts.duration_s), opts.duration_s = 120.0; end
if ~isfield(opts, 'a') || isempty(opts.a), opts.a = 0.12; end
if ~isfield(opts, 'b') || isempty(opts.b), opts.b = 0.20; end
if ~isfield(opts, 'noise_std') || isempty(opts.noise_std), opts.noise_std = 1e-4; end
if ~isfield(opts, 'seed') || isempty(opts.seed), opts.seed = 42; end

% 固定随机种子以保证可复现（兼容 MATLAB R2015a 与 Octave）
if is_octave()
    randn('state', opts.seed);
else
    rng(opts.seed, 'twister');
end

%% 1. 读取表 2.3 ITHACO E-Wheel 全部 30 组谐波系数
rwaTbl = get_rwa_harmonics('E-Wheel', 1.0);

%% 2. 式(2.80)/(2.85): 构建 Kistler 8 通道 -> 6 轴力/力矩解算矩阵
% 输入顺序: [Fx12, Fx34, Fy14, Fy23, Fz1, Fz2, Fz3, Fz4]'
% 输出顺序: [Fx, Fy, Fz, Mx, My, Mz]'
armA    = opts.a;
armB    = opts.b;
trnKist = [  1,     1,    0,     0,     0,     0,     0,     0;   % Fx = Fx12 + Fx34
             0,     0,    1,     1,     0,     0,     0,     0;   % Fy = Fy14 + Fy23
             0,     0,    0,     0,     1,     1,     1,     1;   % Fz = Fz1 + Fz2 + Fz3 + Fz4
             0,     0,    0,     0,  armB,  armB, -armB, -armB;   % Mx = b*(Fz1 + Fz2 - Fz3 - Fz4)
             0,     0,    0,     0, -armA,  armA,  armA, -armA;   % My = a*(-Fz1 + Fz2 + Fz3 - Fz4)
         -armB,  armB, armA, -armA,     0,     0,     0,     0];  % Mz = b*(-Fx12+Fx34) + a*(Fy14-Fy23)
trnPinv = pinv(trnKist);

%% 3. 生成 0 -> 2400 RPM 线性加速时域信号（3840 Hz 采样，全 30 组谐波）
feqSamp   = opts.fs;
numFft    = opts.N_fft;
numSamp   = floor(opts.duration_s * feqSamp);
timVec    = (0:(numSamp - 1)) / feqSamp;

% 瞬时转速 f_w(t) [Hz] 与瞬时相位 phi(t) = 2*pi * int_0^t f_w(tau) dtau
feqMaxHz  = opts.rpm_max / 60.0;
spdSlope  = feqMaxHz / opts.duration_s;
feqWhlVec = spdSlope * timVec;
angPhiVec = pi * spdSlope * (timVec .^ 2);

feqWhlSq  = feqWhlVec .^ 2;
frcXTrue  = zeros(1, numSamp);
frcYTrue  = zeros(1, numSamp);
frcZTrue  = zeros(1, numSamp);
torqXTrue = zeros(1, numSamp);
torqYTrue = zeros(1, numSamp);
torqZTrue = zeros(1, numSamp);

for harmIdx = 1:length(rwaTbl.F_rad.h)
    harmCur  = rwaTbl.F_rad.h(harmIdx);
    coefCur  = rwaTbl.F_rad.C_hz(harmIdx);
    frcXTrue = frcXTrue + coefCur * feqWhlSq .* cos(harmCur * angPhiVec);
    frcYTrue = frcYTrue + coefCur * feqWhlSq .* sin(harmCur * angPhiVec);
end
for harmIdx = 1:length(rwaTbl.F_axi.h)
    harmCur  = rwaTbl.F_axi.h(harmIdx);
    coefCur  = rwaTbl.F_axi.C_hz(harmIdx);
    frcZTrue = frcZTrue + coefCur * feqWhlSq .* sin(harmCur * angPhiVec + 0.3 * harmIdx);
end
for harmIdx = 1:length(rwaTbl.M_tor.h)
    harmCur   = rwaTbl.M_tor.h(harmIdx);
    coefCur   = rwaTbl.M_tor.C_hz(harmIdx);
    torqXTrue = torqXTrue + coefCur * feqWhlSq .* cos(harmCur * angPhiVec + 0.2 * harmIdx);
    torqYTrue = torqYTrue + coefCur * feqWhlSq .* sin(harmCur * angPhiVec + 0.2 * harmIdx);
end

distTrueMat = [frcXTrue; frcYTrue; frcZTrue; torqXTrue; torqYTrue; torqZTrue];

% 映射至 8 通道传感器并叠加测量白噪声，再由式(2.80)-(2.85) 解算回 6 轴力/力矩
ch8MeasMat  = trnPinv * distTrueMat + opts.noise_std * randn(8, numSamp);
distRecMat  = trnKist * ch8MeasMat;

%% 4. 8192 点分段 Hann 窗 FFT、基频转速重构与局部带内能量幅值提取
winStep   = floor(numFft / 2);  % 50% 重叠
numWin    = floor((numSamp - numFft) / winStep) + 1;
idxFftVec = 0:(numFft - 1);
winVec    = 0.5 * (1.0 - cos(2.0 * pi * idxFftVec / numFft)); % 手写周期 Hann 窗
winEnFac  = sum(winVec .^ 2);
feqBinDel = feqSamp / numFft;
numHalf   = floor(numFft / 2) + 1;
feqBinVec = (0:(numHalf - 1)) * feqBinDel;

spdRpmEst  = [];
spdRpmTrue = [];
ampFxVec   = [];
ampFzVec   = [];
ampMxVec   = [];

for winIdx = 1:numWin
    idxStart  = (winIdx - 1) * winStep + 1;
    idxEnd    = idxStart + numFft - 1;
    timMid    = 0.5 * (timVec(idxStart) + timVec(idxEnd));
    rpmMidCur = (spdSlope * timMid) * 60.0;

    % 跳过低于 400 RPM 的极低速段与末尾边界段
    if rpmMidCur < 400.0 || rpmMidCur > (opts.rpm_max - 60.0)
        continue;
    end

    segFx = distRecMat(1, idxStart:idxEnd) .* winVec;
    segFz = distRecMat(3, idxStart:idxEnd) .* winVec;
    segMx = distRecMat(4, idxStart:idxEnd) .* winVec;

    fftFx = fft(segFx, numFft);
    fftFz = fft(segFz, numFft);
    fftMx = fft(segMx, numFft);

    % 单边功率谱（每 bin 功率 = 2*|X|^2 / (N_fft * sum(win^2))）
    pwrFx = 2.0 * (abs(fftFx(1:numHalf)) .^ 2) / (numFft * winEnFac);
    pwrFz = 2.0 * (abs(fftFz(1:numHalf)) .^ 2) / (numFft * winEnFac);
    pwrMx = 2.0 * (abs(fftMx(1:numHalf)) .^ 2) / (numFft * winEnFac);

    % 盲搜基频峰并以局部 +/-3 bin 能量加权重心重构精确基频 f_hat [Hz]
    srchMask = (feqBinVec >= 5.0) & (feqBinVec <= feqMaxHz + 3.0);
    srchIdx  = find(srchMask);
    [~, relPk] = max(pwrFx(srchIdx));
    pkBinIdx   = srchIdx(relPk);

    binLo    = max(2, pkBinIdx - 3);
    binHi    = min(numHalf - 1, pkBinIdx + 3);
    feqHatHz = sum(feqBinVec(binLo:binHi) .* pwrFx(binLo:binHi)) / ...
        max(1e-30, sum(pwrFx(binLo:binHi)));

    % 局部带内能量积分还原正弦幅值 A = sqrt(2 * sum(P_band))（对调频展宽免疫）
    bandHalf = max(3.5 * feqBinDel, 0.8 * spdSlope * (numFft / feqSamp));
    bandMask = abs(feqBinVec - feqHatHz) <= bandHalf;

    spdRpmEst(end + 1)  = feqHatHz * 60.0;                   %#ok<AGROW>
    spdRpmTrue(end + 1) = rpmMidCur;                         %#ok<AGROW>
    ampFxVec(end + 1)   = sqrt(2.0 * sum(pwrFx(bandMask)));  %#ok<AGROW>
    ampFzVec(end + 1)   = sqrt(2.0 * sum(pwrFz(bandMask)));  %#ok<AGROW>
    ampMxVec(end + 1)   = sqrt(2.0 * sum(pwrMx(bandMask)));  %#ok<AGROW>
end

%% 5. 式(2.92): 最小二乘二次拟合 A(Omega) = C1 * Omega^2
spdSqVec  = spdRpmEst .^ 2;
denSum    = sum(spdSqVec .^ 2);

c1EstFx   = sum(spdSqVec .* ampFxVec) / denSum;
c1EstFz   = sum(spdSqVec .* ampFzVec) / denSum;
c1EstMx   = sum(spdSqVec .* ampMxVec) / denSum;

c1TrueVec = [rwaTbl.F_rad.C_rpm(1), rwaTbl.F_axi.C_rpm(1), rwaTbl.M_tor.C_rpm(1)];
c1EstVec  = [c1EstFx,               c1EstFz,               c1EstMx];
c1RelErr  = abs(c1EstVec - c1TrueVec) ./ c1TrueVec;

% 封装输出结构体（字段名保持严格不变）
kist_res = struct();
kist_res.channel_labels     = {'F_rad (Fx)', 'F_axi (Fz)', 'M_tor (Mx)'};
kist_res.C1_true_rpm        = c1TrueVec;
kist_res.C1_est_rpm         = c1EstVec;
kist_res.C1_rel_err         = c1RelErr;
kist_res.max_C1_rel_err     = max(c1RelErr);
kist_res.speed_rmse_rpm     = sqrt(mean((spdRpmEst - spdRpmTrue) .^ 2));
kist_res.n_windows_used     = length(spdRpmEst);
kist_res.T_kist             = trnKist;
kist_res.omega_rpm_est      = spdRpmEst;
kist_res.omega_rpm_true_win = spdRpmTrue;
kist_res.amp_Fx             = ampFxVec;
kist_res.amp_Fz             = ampFzVec;
kist_res.amp_Mx             = ampMxVec;
kist_res.opts               = opts;
end
