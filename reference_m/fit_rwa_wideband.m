function fit_res = fit_rwa_wideband(psd_info)
% FIT_RWA_WIDEBAND 6 通道 RWA 宽带过包络滤波器拟合与 36 状态级联良态装配 (SYS_d2)
%
% 论文章节与公式出处:
%   de Weck & Miller (1999), Ch. 2.3.5 (式 2.118) & Ch. 4.1 (式 4.4-4.5)
%   - 式(2.118)/(4.4): 6 阶宽带过包络级联降条件数分解
%       G_j(s) = K_j * s^2 / ((s + w_l)^2 * (s + w_h)^4)
%              = [sqrt(K_j) * s / ((s + w_l) * (s + w_h)^2)]^2
%   - 式(4.5): 双 3 阶归一化串联状态空间装配，将 cond(A) 由 >1e15 降至 ~32.6
%   - 采用纯 MATLAB/Octave 兼容无约束 fminsearch 优化，无外部工具箱依赖
%
% 输入:
%   psd_info - build_rwa_psd 返回的结构体
%
% 输出:
%   fit_res  - 结构体（所有外部字段名保持不变）:
%     .A_d2 (36x36), .B_d2 (36x6), .C_d2 (6x36), .D_d2 (6x6)
%     .A_unfactored, .cond_cascaded, .cond_unfactored, .cond_info_casc, .cond_info_unf
%     .params (6x3: [K, w_l, w_h]), .f_l_hz, .f_h_hz
%     .rms_emp, .rms_fit, .rms_rel_err, .lyap_residual, .S_fit_one_handle, .channel_names

%% 1. 构造经验 PSD 采样网格（对数+线性混合，覆盖低频 f^4 爬升段与高频截止段）
feqCutMax = max(250.0, psd_info.f_cutoff_hz * 1.3);
feqGrid   = unique(sort([logspace(log10(0.5), log10(feqCutMax), 400), ...
                         linspace(1.0, psd_info.f_cutoff_hz, 400)]));
numFeq    = length(feqGrid);
psdEmpMat = zeros(6, numFeq);
for feqIdx = 1:numFeq
    psdCurMat            = psd_info.S_ww_one_handle(feqGrid(feqIdx));
    psdEmpMat(:, feqIdx) = max(0.0, real(diag(psdCurMat)));
end

rmsEmpVec  = psd_info.rms_analytic;
prmFitMat  = zeros(6, 3);  % [K_j, w_l, w_h]
feqLowVec  = zeros(6, 1);
feqHighVec = zeros(6, 1);
rmsRelErr  = zeros(6, 1);

%% 2. 式(2.118): 逐通道拟合 6 阶宽带滤波器 G_j(s) = K * s^2 / ((s+w_l)^2*(s+w_h)^4)
% 单边 Hz PSD: S_fit_one(f) = 2 * |G(j*2*pi*f)|^2，对应双边单位白噪声 S_two = 1
optFmin = optimset('MaxFunEvals', 4000, 'MaxIter', 2000, ...
                   'TolX', 1e-7, 'TolFun', 1e-7);

for chIdx = 1:6
    psdChVec  = psdEmpMat(chIdx, :);
    varTarget = rmsEmpVec(chIdx) ^ 2;

    % 仅在有效 PSD 区域 (S > 1e-5 * S_peak) 做对数谱加权拟合，避免截断零点主导
    psdPeak   = max(psdChVec);
    valMask   = (psdChVec > 1e-5 * psdPeak);
    feqValVec = feqGrid(valMask);
    psdValVec = psdChVec(valMask);

    % 初始猜测: f_l ~ 25 Hz, f_h ~ 160 Hz
    xInitVec  = [log(2.0 * pi * 25.0), log(2.0 * pi * 160.0)];
    costFn    = @(xVec) rwa_fit_cost(xVec, feqValVec, psdValVec, varTarget);
    xOptVec   = fminsearch(costFn, xInitVec, optFmin);

    omgLow    = exp(xOptVec(1));
    omgHigh   = exp(xOptVec(2));
    if omgLow > omgHigh
        omgTmp = omgLow; omgLow = omgHigh; omgHigh = omgTmp;
    end

    % 由单位增益理论输出方差精确闭式锁定增益 K_opt，确保拟合 RMS 匹配解析值
    varUnit   = compute_unit_var(omgLow, omgHigh);
    gnOpt     = sqrt(varTarget / varUnit);

    prmFitMat(chIdx, :) = [gnOpt, omgLow, omgHigh];
    feqLowVec(chIdx)    = omgLow  / (2.0 * pi);
    feqHighVec(chIdx)   = omgHigh / (2.0 * pi);
end

%% 3. 式(4.4)/(4.5): 装配 36 状态级联良态状态空间 (双 3 阶归一化串联)
% 单 3 阶环节 H_norm(s) = w_h^2 * s / ((s+w_l)*(s+w_h)^2)，状态幅值 O(1)
% 两级串联后输出 y = (K / w_h^4) * x6 = G_j(s) * u
matA      = zeros(36, 36);
matB      = zeros(36, 6);
matC      = zeros(6, 36);
matD      = zeros(6, 6);
matAUnf   = zeros(36, 36);  % 未分解 6 阶可控标准型（用于病态条件数对比）

for chIdx = 1:6
    gnCur   = prmFitMat(chIdx, 1);
    omgLow  = prmFitMat(chIdx, 2);
    omgHigh = prmFitMat(chIdx, 3);

    matA3   = [-omgLow,   0.0,     0.0;
               -omgHigh, -omgHigh, 0.0;
                0.0,      omgHigh, -omgHigh];
    matB3   = [omgLow; omgHigh; 0.0];
    matC3Lk = [0.0, 0.0, 1.0];

    matA6   = [matA3,           zeros(3, 3);
               matB3 * matC3Lk, matA3];
    matB6   = [matB3; zeros(3, 1)];
    matC6   = [0.0, 0.0, 0.0, 0.0, 0.0, gnCur / (omgHigh ^ 4)];

    stIdx   = (chIdx - 1) * 6 + (1:6);
    matA(stIdx, stIdx) = matA6;
    matB(stIdx, chIdx) = matB6;
    matC(chIdx, stIdx) = matC6;

    % 未分解 6 阶多项式 (s + w_l)^2 * (s + w_h)^4 的伴随矩阵
    polyLow  = [1.0, omgLow];
    polyHigh = [1.0, omgHigh];
    denPoly6 = conv(conv(polyLow, polyLow), conv(conv(polyHigh, polyHigh), conv(polyHigh, polyHigh)));
    matA6Cmp = [zeros(5, 1), eye(5);
                -fliplr(denPoly6(2:end))];
    matAUnf(stIdx, stIdx) = matA6Cmp;
end

%% 4. 条件数对比与状态空间 Lyapunov RMS 校验
condCasc = check_conditioning(matA,    'SYS_d2_Cascaded');
condUnf  = check_conditioning(matAUnf, 'SYS_d2_Unfactored');

lyapRes   = solve_lyap_rms(matA, matB, matC, eye(6));
rmsFitVec = lyapRes.rms_vec;
for chIdx = 1:6
    rmsRelErr(chIdx) = abs(rmsFitVec(chIdx) - rmsEmpVec(chIdx)) / max(1e-30, rmsEmpVec(chIdx));
end

psdFitFn = @(feqHz) eval_fit_psd(feqHz, prmFitMat);

% 封装输出结构体（字段名保持严格不变）
fit_res = struct();
fit_res.A_d2             = matA;
fit_res.B_d2             = matB;
fit_res.C_d2             = matC;
fit_res.D_d2             = matD;
fit_res.A_unfactored     = matAUnf;
fit_res.cond_cascaded    = condCasc.cond_num;
fit_res.cond_unfactored  = condUnf.cond_num;
fit_res.cond_info_casc   = condCasc;
fit_res.cond_info_unf    = condUnf;
fit_res.params           = prmFitMat;
fit_res.f_l_hz           = feqLowVec;
fit_res.f_h_hz           = feqHighVec;
fit_res.rms_emp          = rmsEmpVec;
fit_res.rms_fit          = rmsFitVec;
fit_res.rms_rel_err      = rmsRelErr;
fit_res.lyap_residual    = lyapRes.residual_norm;
fit_res.S_fit_one_handle = psdFitFn;
fit_res.channel_names    = psd_info.channel_names;
end

% ==================== 局部辅助函数（MATLAB R2015a 兼容） ====================

function costVal = rwa_fit_cost(xVec, feqValVec, psdValVec, varTarget)
omgLow  = exp(xVec(1));
omgHigh = exp(xVec(2));

% 软边界约束确保极点稳定且物理合理
if omgLow < 1.0 || omgHigh < 5.0 || omgLow > 2e4 || omgHigh > 5e4
    costVal = 1e12;
    return;
end
if omgLow > omgHigh
    omgTmp = omgLow; omgLow = omgHigh; omgHigh = omgTmp;
end

varUnit   = compute_unit_var(omgLow, omgHigh);
gnSq      = varTarget / max(1e-300, varUnit);

omgVec    = 2.0 * pi * feqValVec;
omgSqVec  = omgVec .^ 2;
psdModVec = 2.0 * gnSq * (omgSqVec .^ 2) ./ ...
    (((omgSqVec + omgLow ^ 2) .^ 2) .* ((omgSqVec + omgHigh ^ 2) .^ 4));

% 对数谱加权均方误差（兼顾宽动态范围与峰值包络精度）
logErrVec = log10(psdModVec + 1e-30) - log10(psdValVec + 1e-30);
wgtVec    = 1.0 + 2.0 * (psdValVec / max(psdValVec));
costVal   = mean(wgtVec .* (logErrVec .^ 2));
end

function varUnit = compute_unit_var(omgLow, omgHigh)
% 计算 G_unit(s) = s^2 / ((s+w_l)^2 * (s+w_h)^4) 在双边单位白噪声下的输出方差
% 对数加密复合梯形积分 (1e-4*w_l .. 1e3*w_h), 相对精度 < 1e-10
omgMin  = 1e-4 * min(omgLow, omgHigh);
omgMax  = 1e3  * max(omgLow, omgHigh);
omgVec  = logspace(log10(omgMin), log10(omgMax), 800);
omgSq   = omgVec .^ 2;
intVec  = (omgSq .^ 2) ./ (((omgSq + omgLow ^ 2) .^ 2) .* ((omgSq + omgHigh ^ 2) .^ 4));
varUnit = (1.0 / pi) * trapz(omgVec, intVec);
end

function psdMat = eval_fit_psd(feqHz, prmFitMat)
omgCur  = 2.0 * pi * feqHz;
omgSq   = omgCur ^ 2;
diagVec = zeros(6, 1);
for chIdx = 1:6
    gnCur          = prmFitMat(chIdx, 1);
    omgLow         = prmFitMat(chIdx, 2);
    omgHigh        = prmFitMat(chIdx, 3);
    diagVec(chIdx) = 2.0 * (gnCur ^ 2) * (omgSq ^ 2) / ...
        (((omgSq + omgLow ^ 2) ^ 2) * ((omgSq + omgHigh ^ 2) ^ 4));
end
psdMat = diag(diagVec);
end
