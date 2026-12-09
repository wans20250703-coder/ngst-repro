function psd_info = build_rwa_psd(opts)
% BUILD_RWA_PSD 构建 4 轮金字塔反作用飞轮组 6x6 宽带单边 Hz PSD 模型
%
% 论文章节与公式出处:
%   de Weck & Miller (1999), Ch. 2.3.4 (式 2.100-2.117, 表 2.5)
%   - 式(2.100)/(2.104): 金字塔欧拉角旋转矩阵 R_k 与 r x F 力臂力矩变换 T_k
%   - 式(2.105)/(2.106): 随机转速分布下飞轮单边宽带 PSD 解析求和式
%   - 式(2.107)/(2.117): 4 轮绕 y 轴 45 deg 金字塔对称构型 6x6 广义 PSD 合成
%
% 输入 opts 结构体（所有字段均为可选）:
%   .wheel_type      - 'E-Wheel' (默认), 'HST', 'B-Wheel'
%   .imbalance_scale - 全局幅值缩放因子 (默认 1.0)
%   .d               - 飞轮安装力臂 [m] (默认 0.5)
%   .R0              - 基准转速 [RPM] (默认 1000)
%   .dR              - 转速半宽 [RPM] (默认 1000, 对应 [0, 2000] RPM)
%   .speed_pdf       - 'uniform' (默认) 或 'gaussian'
%   .include_csd     - false (默认，仅对角自谱) 或 true (含 6x6 互谱)
%
% 输出 psd_info 结构体（所有外部字段名保持不变）:
%   .S_ww_one_handle, .S_loc_handle, .T_wheels, .R_wheels, .r_wheels, .rwa,
%   .Us_gcm, .Ud_gcm2, .c_rxF, .rms_analytic, .Sigma_analytic,
%   .f_cutoff_hz, .channel_names, .opts

if nargin < 1 || isempty(opts)
    opts = struct();
end
if ~isfield(opts, 'wheel_type') || isempty(opts.wheel_type), opts.wheel_type = 'E-Wheel'; end
if ~isfield(opts, 'imbalance_scale') || isempty(opts.imbalance_scale), opts.imbalance_scale = 1.0; end
if ~isfield(opts, 'd') || isempty(opts.d), opts.d = 0.5; end
if ~isfield(opts, 'R0') || isempty(opts.R0), opts.R0 = 1000.0; end
if ~isfield(opts, 'dR') || isempty(opts.dR), opts.dR = 1000.0; end
if ~isfield(opts, 'speed_pdf') || isempty(opts.speed_pdf), opts.speed_pdf = 'uniform'; end
if ~isfield(opts, 'include_csd') || isempty(opts.include_csd), opts.include_csd = false; end

%% 1. 读取飞轮谐波表
rwaTbl = get_rwa_harmonics(opts.wheel_type, opts.imbalance_scale);

%% 2. 式(2.100)/(2.104) & 表 2.5: 金字塔欧拉角旋转与 r x F 变换
% 4 轮绕航天器 y 轴对称 45 deg 金字塔配置; 1 号基准轮欧拉角 (-135, -90, 0) deg
angAlp1 = -135.0;
angThe1 = -90.0;
angGam1 = 0.0;

rotWhl1   = rot_z_deg(angAlp1) * rot_x_deg(angThe1) * rot_z_deg(angGam1);
rotWhlMat = zeros(3, 3, 4);
posWhlMat = zeros(3, 4);
trnWhlMat = zeros(6, 6, 4);
angPsiDeg = [0.0, 90.0, 180.0, 270.0];

for whlIdx = 1:4
    rotCur  = rot_y_deg(angPsiDeg(whlIdx)) * rotWhl1;
    % 轮 k 沿自旋轴 z_wk 安装于距参考点 d 处 (||r_k|| = d)
    spinVec = rotCur(:, 3);
    posVec  = opts.d * spinVec;
    posSkew = [  0.0,       -posVec(3),  posVec(2);
                 posVec(3),  0.0,       -posVec(1);
                -posVec(2),  posVec(1),  0.0      ];
    trnCur  = [rotCur,          zeros(3, 3);
               posSkew * rotCur, rotCur];

    rotWhlMat(:, :, whlIdx) = rotCur;
    posWhlMat(:, whlIdx)    = posVec;
    trnWhlMat(:, :, whlIdx) = trnCur;
end

%% 3. 式(2.105): 转速概率密度函数 p_F(f_wheel) [1/Hz]
feqSpd0   = opts.R0 / 60.0;
feqSpdDel = opts.dR / 60.0;
feqSpdLow = max(0.0, feqSpd0 - feqSpdDel);
feqSpdHi  = feqSpd0 + feqSpdDel;

if strcmpi(opts.speed_pdf, 'uniform')
    pdfSpdFn  = @(feqU) eval_unif_pdf(feqU, feqSpdLow, feqSpdHi);
    % 解析 4 阶矩 E[f^4] = (f_high^5 - f_low^5) / (5 * (f_high - f_low))
    expFeq4   = (feqSpdHi ^ 5 - feqSpdLow ^ 5) / (5.0 * (feqSpdHi - feqSpdLow));
    feqSpdMax = feqSpdHi;
elseif strcmpi(opts.speed_pdf, 'gaussian')
    % 截断高斯分布 (u >= 0), sigma_f = dR/180 (3-sigma 覆盖 [R0-dR, R0+dR])
    sigFeq    = max(1e-6, feqSpdDel / 3.0);
    normFac   = 0.5 * (1.0 + erf(feqSpd0 / (sqrt(2.0) * sigFeq)));
    pdfSpdFn  = @(feqU) eval_gauss_pdf(feqU, feqSpd0, sigFeq, normFac);
    feqIntVec = linspace(0.0, feqSpd0 + 6.0 * sigFeq, 4000);
    expFeq4   = trapz(feqIntVec, (feqIntVec .^ 4) .* pdfSpdFn(feqIntVec));
    feqSpdMax = feqSpd0 + 4.0 * sigFeq;
else
    error('build_rwa_psd:UnknownPDF', ...
        '不支持的转速分布 speed_pdf: %s（支持 uniform 或 gaussian）', opts.speed_pdf);
end

%% 4. 式(2.106)/(2.116)-(2.117): 构造局部与全局 6x6 单边 Hz PSD 函数句柄
psdLocFn  = @(feqHz) eval_loc_psd(feqHz, rwaTbl, pdfSpdFn);
psdGlobFn = @(feqHz) eval_glob_psd(feqHz, rwaTbl, pdfSpdFn, trnWhlMat, opts.include_csd);

%% 5. 解析计算总协方差与通道 RMS（单谐波均方值 0.5 * C_i^2 * E[f^4]）
varFrcRad = 0.5 * sum(rwaTbl.F_rad.C_hz .^ 2) * expFeq4;
varFrcAxi = 0.5 * sum(rwaTbl.F_axi.C_hz .^ 2) * expFeq4;
varTorq   = 0.5 * sum(rwaTbl.M_tor.C_hz .^ 2) * expFeq4;
covLocMat = diag([varFrcRad, varFrcRad, varFrcAxi, varTorq, varTorq, 0.0]);

covGlobMat = zeros(6, 6);
for whlIdx = 1:4
    trnCur     = trnWhlMat(:, :, whlIdx);
    covGlobMat = covGlobMat + trnCur * covLocMat * trnCur';
end
rmsAnaVec = sqrt(max(0.0, diag(covGlobMat)));

%% 6. 解析静/动不平衡量与 r x F 力矩放大系数 c_rxF = Us * d / Ud
cRxFVal    = (rwaTbl.Us_kgm * opts.d) / rwaTbl.Ud_kgm2;
harmMax    = max([rwaTbl.F_rad.h, rwaTbl.F_axi.h, rwaTbl.M_tor.h]);
feqCutHz   = harmMax * feqSpdMax;

% 封装输出结构体（字段名保持严格不变）
psd_info = struct();
psd_info.S_ww_one_handle = psdGlobFn;
psd_info.S_loc_handle    = psdLocFn;
psd_info.T_wheels        = trnWhlMat;
psd_info.R_wheels        = rotWhlMat;
psd_info.r_wheels        = posWhlMat;
psd_info.rwa             = rwaTbl;
psd_info.Us_gcm          = rwaTbl.Us_gcm;
psd_info.Ud_gcm2         = rwaTbl.Ud_gcm2;
psd_info.c_rxF           = cRxFVal;
psd_info.rms_analytic    = rmsAnaVec;
psd_info.Sigma_analytic  = covGlobMat;
psd_info.f_cutoff_hz     = feqCutHz;
psd_info.channel_names   = {'Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz'};
psd_info.opts            = opts;
end

% ==================== 局部辅助函数（MATLAB R2015a 兼容） ====================

function rotMat = rot_x_deg(angDeg)
angC   = cos(angDeg * pi / 180.0);
angS   = sin(angDeg * pi / 180.0);
rotMat = [1.0,  0.0,   0.0;
          0.0,  angC, -angS;
          0.0,  angS,  angC];
end

function rotMat = rot_y_deg(angDeg)
angC   = cos(angDeg * pi / 180.0);
angS   = sin(angDeg * pi / 180.0);
rotMat = [ angC, 0.0, angS;
           0.0,  1.0, 0.0;
          -angS, 0.0, angC];
end

function rotMat = rot_z_deg(angDeg)
angC   = cos(angDeg * pi / 180.0);
angS   = sin(angDeg * pi / 180.0);
rotMat = [angC, -angS, 0.0;
          angS,  angC, 0.0;
          0.0,   0.0,  1.0];
end

function pdfVal = eval_unif_pdf(feqU, feqLow, feqHi)
pdfVal       = zeros(size(feqU));
inMask       = (feqU >= feqLow) & (feqU <= feqHi);
pdfVal(inMask) = 1.0 / (feqHi - feqLow);
end

function pdfVal = eval_gauss_pdf(feqU, feq0, sigFeq, normFac)
pdfVal         = zeros(size(feqU));
posMask        = (feqU >= 0.0);
zVec           = (feqU(posMask) - feq0) / sigFeq;
pdfVal(posMask) = exp(-0.5 * (zVec .^ 2)) / (sqrt(2.0 * pi) * sigFeq * normFac);
end

function psdVal = sum_harm_psd(feqHz, harmVec, coefHzVec, pdfSpdFn)
% 式(2.106): S_one(f) = sum_i [ C_i^2 * f^4 / (2 * h_i^5) * p_F(f / h_i) ]
psdVal = 0.0;
if feqHz <= 0.0
    return;
end
feqPow4 = feqHz ^ 4;
for harmIdx = 1:length(harmVec)
    harmCur = harmVec(harmIdx);
    pdfCur  = pdfSpdFn(feqHz / harmCur);
    if pdfCur > 0.0
        psdVal = psdVal + 0.5 * (coefHzVec(harmIdx) ^ 2) * feqPow4 / (harmCur ^ 5) * pdfCur;
    end
end
end

function psdLocMat = eval_loc_psd(feqHz, rwaTbl, pdfSpdFn)
psdRad    = sum_harm_psd(feqHz, rwaTbl.F_rad.h, rwaTbl.F_rad.C_hz, pdfSpdFn);
psdAxi    = sum_harm_psd(feqHz, rwaTbl.F_axi.h, rwaTbl.F_axi.C_hz, pdfSpdFn);
psdTor    = sum_harm_psd(feqHz, rwaTbl.M_tor.h, rwaTbl.M_tor.C_hz, pdfSpdFn);
psdLocMat = diag([psdRad, psdRad, psdAxi, psdTor, psdTor, 0.0]);
end

function psdGlobMat = eval_glob_psd(feqHz, rwaTbl, pdfSpdFn, trnWhlMat, incCsd)
psdLocMat  = eval_loc_psd(feqHz, rwaTbl, pdfSpdFn);
psdGlobMat = zeros(6, 6);
for whlIdx = 1:4
    trnCur     = trnWhlMat(:, :, whlIdx);
    psdGlobMat = psdGlobMat + trnCur * psdLocMat * trnCur';
end
psdGlobMat = 0.5 * (psdGlobMat + psdGlobMat');
if ~incCsd
    psdGlobMat = diag(diag(psdGlobMat));
end
end
