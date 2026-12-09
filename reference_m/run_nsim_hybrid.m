function sim_res = run_nsim_hybrid(comp, opts)
% RUN_NSIM_HYBRID NGST 离散-连续混合非线性时域验证器 (等效 NASA Simulink NSIM)
%
% 论文章节与公式出处:
%   - de Weck & Miller (1999) Ch. 1.4.4 (图 1.4), Ch. 2.5-2.6 (图 2.46, 图 2.53, 表 2.2),
%     Ch. 6.2.3 (表 6.4, p.189 焦面质心轨迹)
%   - 连续主干采用精确 ZOH 矩阵指数 expm([A, B; 0, 0] * dt) 推进，避免显式拆分滞后；
%     叠加离散 FGS 零阶保持 (30 ms / 20 ms)、FSM 行程限幅 (±5e-3 rad) 与 RWA 力矩饱和 (±0.30 N*m)
%
% 输入:
%   comp - 子系统组件结构体 (.modes, .lom, .svd_out, .adcs, .fsm, .cryo, .rwa_wb, .fgs, 可选 .iso, .rwa_psd)
%   opts - (可选) 仿真配置结构体:
%          .dt, .T_total, .T_transient, .T_fgs, .fsm_limit_rad, .rwa_torque_limit_nm,
%          .include_iso, .use_svd_wfe, .seed, .enable_nonlinear, .rwa_mode, .wheel_rpm
%
% 输出:
%   sim_res - 时域仿真结果结构体: .t, .wfe_rms_t, .los_xy_t, .rms_wfe_nm, .rms_los_mas,
%             .rms_los_rss_mas, .max_fsm_rad, .max_adcs_torque_nm, .fsm_saturated,
%             .rwa_saturated, .u_fsm_t, .u_adcs_t, .n_states_total 等
%
% 严格兼容 MATLAB R2015a 与 GNU Octave 7.3.0 (单文件单函数，无工具箱依赖)。

if nargin < 2 || isempty(opts)
    opts = struct();
end

if isfield(opts, 'dt') && ~isempty(opts.dt)
    dtTim = opts.dt;
else
    dtTim = 1e-3;
end

if isfield(opts, 'T_total') && ~isempty(opts.T_total)
    totTim = opts.T_total;
else
    totTim = 10.0;
end

if isfield(opts, 'T_transient') && ~isempty(opts.T_transient)
    trnTim = opts.T_transient;
else
    trnTim = 2.0;
end

if isfield(opts, 'T_fgs') && ~isempty(opts.T_fgs)
    fgsTim = opts.T_fgs;
elseif isfield(comp, 'fgs') && isfield(comp.fgs, 'T_int')
    fgsTim = comp.fgs.T_int;
else
    fgsTim = 0.030;
end

if isfield(opts, 'fsm_limit_rad') && ~isempty(opts.fsm_limit_rad)
    fsmLimAng = opts.fsm_limit_rad;
else
    fsmLimAng = 5.0e-3;
end

if isfield(opts, 'rwa_torque_limit_nm') && ~isempty(opts.rwa_torque_limit_nm)
    rwaLimTorq = opts.rwa_torque_limit_nm;
else
    rwaLimTorq = 0.30;
end

if isfield(opts, 'include_iso') && ~isempty(opts.include_iso)
    incIso = logical(opts.include_iso);
else
    incIso = false;
end

if isfield(opts, 'use_svd_wfe') && ~isempty(opts.use_svd_wfe)
    useSvdWfe = logical(opts.use_svd_wfe);
else
    useSvdWfe = true;
end

if isfield(opts, 'seed') && ~isempty(opts.seed)
    rngSeed = opts.seed;
else
    rngSeed = 202506;
end

if isfield(opts, 'enable_nonlinear') && ~isempty(opts.enable_nonlinear)
    enNl = logical(opts.enable_nonlinear);
else
    enNl = true;
end

if isfield(opts, 'rwa_mode') && ~isempty(opts.rwa_mode)
    rwaModeStr = opts.rwa_mode;
else
    rwaModeStr = 'wideband';
end

if isfield(opts, 'wheel_rpm') && ~isempty(opts.wheel_rpm)
    whlRpmVec = opts.wheel_rpm;
else
    whlRpmVec = [650.0, 980.0, 1320.0, 1740.0];
end

%% ========================================================================
%  1. 调用 assemble_ngst_integrated 获取连续 ADCS 闭环主干 (c1zd)
%  ========================================================================
asmOpts   = struct('use_svd_wfe', useSvdWfe, 'include_iso', incIso);
sysInt    = assemble_ngst_integrated(comp, asmOpts);
adcsSgn   = sysInt.adcs_sign;
totStNum  = sysInt.c2zd.n_states;
useHarmRwa = strcmpi(rwaModeStr, 'harmonic');

c1zd  = sysInt.c1zd;
aC1Mat = c1zd.A;
bC1Mat = c1zd.B;
c1Num  = size(aC1Mat, 1);

pIdx  = c1zd.idx_p;
kIdx  = c1zd.idx_k;
d3Idx = c1zd.idx_d3;

% 构造 RWA 饱和残差注入矩阵 bSatMat (c1Num x 3): 仅作用在 SYS_p 的 RWA 力矩通道
sysPlant = comp.modes.SYS_p;
bpMat    = sysPlant.B;
cpMat    = sysPlant.C;
k4Mat    = comp.adcs.K4;
k5Mat    = comp.adcs.K5;
ckMat    = comp.adcs.C_k;
dkMat    = comp.adcs.D_k;

if size(k4Mat, 1) == 6
    bpkMat = adcsSgn * (bpMat(:, 5:10) * k4Mat);
else
    bpkMat = adcsSgn * (bpMat * k4Mat);
end

bSatMat = zeros(c1Num, 3);
bSatMat(pIdx, :) = bpkMat;

if useHarmRwa
    bW2ExtMat = zeros(c1Num, 6);
    if incIso
        bW2ExtMat(c1zd.idx_iso, :) = comp.iso.B_iso;
        bW2ExtMat(pIdx, :)         = bpMat(:, 5:10) * comp.iso.D_iso;
    else
        bW2ExtMat(pIdx, :)         = bpMat(:, 5:10);
    end
    bC1AugMat = [bC1Mat, bSatMat, bW2ExtMat];
else
    bC1AugMat = [bC1Mat, bSatMat];
end
c1InNum = size(bC1AugMat, 2);

% 提取光学与 FSM 矩阵
lom     = comp.lom;
k11Mat  = lom.K11;
k12Mat  = lom.K12;
k2Mat   = lom.K2;
rayNum  = lom.n_rays;
rad2mas = lom.rad2mas;

if useSvdWfe
    k3Mat = comp.svd_out.K3_bar;
else
    k3Mat = lom.K3;
end
k31Mat = k3Mat(:, 1:72);
k32Mat = k3Mat(:, 73:74);

k11CpMat = k11Mat * cpMat;
k31CpMat = k31Mat * cpMat;
k5CpMat  = k5Mat  * cpMat;

cd3Mat = comp.fgs.C_d3_m;
dd3Mat = comp.fgs.D_d3;

alMat = comp.fsm.A_l;
blMat = comp.fsm.B_l;
clMat = comp.fsm.C_l;
dlMat = comp.fsm.D_l;
lNum  = size(alMat, 1);

%% ========================================================================
%  2. 精确 ZOH 矩阵指数离散化 (expm): 连续主干 c1zd_aug + 连续 FSM 控制器
%  ========================================================================
eC1Mat  = expm([aC1Mat, bC1AugMat; zeros(c1InNum, c1Num + c1InNum)] * dtTim);
adC1Mat = eC1Mat(1:c1Num, 1:c1Num);
bdC1Mat = eC1Mat(1:c1Num, c1Num + 1:c1Num + c1InNum);

lInNum = size(blMat, 2);
eLMat  = expm([alMat, blMat; zeros(lInNum, lNum + lInNum)] * dtTim);
adLMat = eLMat(1:lNum, 1:lNum);
bdLMat = eLMat(1:lNum, lNum + 1:lNum + lInNum);

%% ========================================================================
%  3. 生成 12 路独立带限白噪声 (及可选确定性 4 轮多谐波 RWA 激励)
%  ========================================================================
if is_octave()
    randn('seed', rngSeed); %#ok<RAND>
    rand('seed', rngSeed + 17); %#ok<RAND>
else
    rng(rngSeed, 'twister');
end

stepNum = floor(totTim / dtTim) + 1;
timVec  = (0:(stepNum - 1)) * dtTim;

% 单位连续双边白噪声强度 S_dd = I_12 -> 离散步长标定 1/sqrt(dt)
dAllMat = randn(12, stepNum) / sqrt(dtTim);

w2HarmMat = zeros(6, stepNum);
if useHarmRwa
    dAllMat(5:10, :) = 0.0;
    if isfield(comp, 'rwa_psd') && ~isempty(comp.rwa_psd)
        rwaPsd = comp.rwa_psd;
    else
        rwaPsd = build_rwa_psd();
    end
    rwaHarm   = rwaPsd.rwa;
    whlTrfMat = rwaPsd.T_wheels;
    for iw = 1:4
        whlFeq  = whlRpmVec(iw) / 60.0;
        tkMat   = whlTrfMat(:, :, iw);
        wLocMat = zeros(6, stepNum);
        for ih = 1:length(rwaHarm.F_rad.h)
            amp = rwaHarm.F_rad.C_hz(ih) * (whlFeq^2);
            om  = 2.0 * pi * rwaHarm.F_rad.h(ih) * whlFeq;
            ph  = 2.0 * pi * rand();
            wLocMat(1, :) = wLocMat(1, :) + amp * cos(om * timVec + ph);
            wLocMat(2, :) = wLocMat(2, :) + amp * sin(om * timVec + ph);
        end
        for ih = 1:length(rwaHarm.F_axi.h)
            amp = rwaHarm.F_axi.C_hz(ih) * (whlFeq^2);
            om  = 2.0 * pi * rwaHarm.F_axi.h(ih) * whlFeq;
            ph  = 2.0 * pi * rand();
            wLocMat(3, :) = wLocMat(3, :) + amp * cos(om * timVec + ph);
        end
        for ih = 1:length(rwaHarm.M_tor.h)
            amp = rwaHarm.M_tor.C_hz(ih) * (whlFeq^2);
            om  = 2.0 * pi * rwaHarm.M_tor.h(ih) * whlFeq;
            ph  = 2.0 * pi * rand();
            wLocMat(4, :) = wLocMat(4, :) + amp * cos(om * timVec + ph);
            wLocMat(5, :) = wLocMat(5, :) + amp * sin(om * timVec + ph);
        end
        w2HarmMat = w2HarmMat + tkMat * wLocMat;
    end
end

if enNl
    fgsStepNum = max(1, round(fgsTim / dtTim));
else
    fgsStepNum = 1;
end

%% ========================================================================
%  4. 混合离散-连续非线性主步进循环
%  ========================================================================
xC1Vec  = zeros(c1Num, 1);
xLVec   = zeros(lNum, 1);
y3HldVec = zeros(2, 1);

wfeTimVec  = zeros(1, stepNum);
losTimMat  = zeros(2, stepNum);
uFsmTimMat = zeros(2, stepNum);
uAdcsTimMat = zeros(3, stepNum);

maxFsmAng   = 0.0;
maxAdcsTorq = 0.0;
fsmSatFlag  = false;
rwaSatFlag  = false;

invSqrtRay = 1.0 / sqrt(rayNum);

for k = 1:stepNum
    dkVec = dAllMat(:, k);

    xpVec  = xC1Vec(pIdx);
    xkVec  = xC1Vec(kIdx);
    xd3Vec = xC1Vec(d3Idx);

    % 4.1 ADCS 姿态力矩与 RWA 执行器饱和 (表 2.2: ±0.30 N*m)
    yAcsVec    = k5CpMat * xpVec;
    uAdcsRaw   = ckMat * xkVec + dkMat * yAcsVec;
    curAdcsMax = max(abs(uAdcsRaw));
    if curAdcsMax > maxAdcsTorq
        maxAdcsTorq = curAdcsMax;
    end
    if enNl
        uAdcsVec = max(-rwaLimTorq, min(rwaLimTorq, uAdcsRaw));
        if curAdcsMax >= rwaLimTorq
            rwaSatFlag = true;
        end
    else
        uAdcsVec = uAdcsRaw;
    end
    dUAdcsVec = uAdcsVec - uAdcsRaw;
    uAdcsTimMat(:, k) = uAdcsVec;

    % 4.2 FSM 快摆镜输出与机械行程限幅 (±5e-3 rad)
    ulVec     = clMat * xLVec + dlMat * y3HldVec;
    ufRawVec  = k2Mat * ulVec;
    curFsmMax = max(abs(ufRawVec));
    if curFsmMax > maxFsmAng
        maxFsmAng = curFsmMax;
    end
    if enNl
        ufVec = max(-fsmLimAng, min(fsmLimAng, ufRawVec));
        if curFsmMax >= fsmLimAng
            fsmSatFlag = true;
        end
    else
        ufVec = ufRawVec;
    end
    uFsmTimMat(:, k) = ufVec;

    % 4.3 光学性能输出: 瞬时空间 RMS WFE [nm] 与焦面质心轨迹 LOS [mas]
    z2MetVec = k11CpMat * xpVec + k12Mat * ufVec;
    losTimMat(:, k) = rad2mas * z2MetVec;

    wfeNmVec = 1.0e9 * (k31CpMat * xpVec + k32Mat * ufVec);
    wfeTimVec(k) = norm(wfeNmVec) * invSqrtRay;

    % 4.4 离散采样保持 (ZOH) FGS 导星传感器更新
    w3Vec = cd3Mat * xd3Vec + dd3Mat * dkVec(11:12);
    if mod(k - 1, fgsStepNum) == 0
        y3HldVec = z2MetVec + w3Vec;
    end

    % 4.5 精确 ZOH 推进连续主干 (c1zd + RWA 饱和残差) 与 FSM 控制器
    if useHarmRwa
        uC1Vec = [dkVec; dUAdcsVec; w2HarmMat(:, k)];
    else
        uC1Vec = [dkVec; dUAdcsVec];
    end
    xC1Vec = adC1Mat * xC1Vec + bdC1Mat * uC1Vec;
    xLVec  = adLMat  * xLVec  + bdLMat  * y3HldVec;
end

%% ========================================================================
%  5. 剔除初始瞬态段并统计稳态 RMS 指标
%  ========================================================================
ssIdx = find(timVec >= trnTim);
if isempty(ssIdx)
    ssIdx = 1:stepNum;
end

wfeSsVec = wfeTimVec(ssIdx);
losSsMat = losTimMat(:, ssIdx);

wfeRmsNm     = sqrt(mean(wfeSsVec.^2));
losRmsMas    = sqrt(mean(losSsMat(:).^2));
losRmsRssMas = sqrt(mean(sum(losSsMat.^2, 1)));

sim_res = struct();
sim_res.t                   = timVec;
sim_res.wfe_rms_t           = wfeTimVec;
sim_res.los_xy_t            = losTimMat;
sim_res.rms_wfe_nm          = wfeRmsNm;
sim_res.rms_los_mas         = losRmsMas;
sim_res.rms_los_rss_mas     = losRmsRssMas;
sim_res.max_fsm_rad         = maxFsmAng;
sim_res.max_adcs_torque_nm  = maxAdcsTorq;
sim_res.fsm_saturated       = fsmSatFlag;
sim_res.rwa_saturated       = rwaSatFlag;
sim_res.u_fsm_t             = uFsmTimMat;
sim_res.u_adcs_t            = uAdcsTimMat;
sim_res.dt                  = dtTim;
sim_res.T_total             = totTim;
sim_res.T_transient         = trnTim;
sim_res.T_fgs               = fgsTim;
sim_res.N_fgs               = fgsStepNum;
sim_res.fsm_limit_rad       = fsmLimAng;
sim_res.rwa_torque_limit_nm = rwaLimTorq;
sim_res.include_iso         = incIso;
sim_res.enable_nonlinear    = enNl;
sim_res.rwa_mode            = rwaModeStr;
sim_res.n_states_total      = totStNum;
end
