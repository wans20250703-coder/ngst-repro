function out = assemble_ngst_integrated(comp, opts)
% ASSEMBLE_NGST_INTEGRATED NGST 全阶 6 构型多学科集成状态空间装配器
%
% 论文章节与公式出处:
%   - de Weck & Miller (1999) Ch. 2.6.2 (表 2.6, 图 2.53) 与 Ch. 4.2 (式 4.14-4.17)
%   - 式(2.183): 开环/单闭环/双闭环结构-光学-控制耦合输出方程
%   - 式(2.184)/(2.185): 全阶闭环块矩阵总装 (ozw/c1zw/c2zw 与串联 102 状态扰动滤波 ozd/c1zd/c2zd)
%
% 输入:
%   comp - 子系统组件结构体 (.modes, .lom, .svd_out, .adcs, .fsm, .cryo, .rwa_wb, .fgs, 可选 .iso)
%   opts - (可选) 装配选项结构体:
%          .use_svd_wfe : 是否采用 74 维 SVD 波前代理矩阵 K3_bar (默认 true; false 用 1845 维 K3)
%          .include_iso : 是否在 w2 与 SYS_p 之间串联 6 轴隔振器 SYS_iso (默认 false)
%          .adcs_sign   : ADCS 反馈符号 (默认读取 adcs.feedback_sign，缺省 -1)
%
% 输出:
%   out  - 包含表 2.6 全部 6 种集成构型 (ozw, ozd, c1zw, c1zd, c2zw, c2zd) 与换算信息的结构体
%
% 严格兼容 MATLAB R2015a 与 GNU Octave 7.3.0 (单文件单函数，无工具箱依赖)。

if nargin < 2 || isempty(opts)
    opts = struct();
end

if isfield(opts, 'use_svd_wfe') && ~isempty(opts.use_svd_wfe)
    useSvdWfe = logical(opts.use_svd_wfe);
else
    useSvdWfe = true;
end

if isfield(opts, 'include_iso') && ~isempty(opts.include_iso)
    incIso = logical(opts.include_iso);
else
    incIso = false;
end

if isfield(opts, 'adcs_sign') && ~isempty(opts.adcs_sign)
    adcsSgn = opts.adcs_sign;
elseif isfield(comp.adcs, 'feedback_sign') && ~isempty(comp.adcs.feedback_sign)
    adcsSgn = comp.adcs.feedback_sign;
else
    adcsSgn = -1.0;
end

%% ========================================================================
%  1. 提取各子系统状态空间矩阵并校验关键维度与符号契约
%  ========================================================================
sysPlant = comp.modes.SYS_p;
apMat    = sysPlant.A;
bpMat    = sysPlant.B;
cpMat    = sysPlant.C;
pNum     = size(apMat, 1);

if size(bpMat, 2) ~= 10 || size(cpMat, 1) ~= 72
    error('assemble_ngst_integrated:PlantDimMismatch', ...
          'SYS_p 维度必须为 10 输入、72 输出，实际为 %d 输入、%d 输出。', ...
          size(bpMat, 2), size(cpMat, 1));
end

% 拆分结构输入: w1 (1:4, Cryo @ Node 825), w2 (5:10, RWA/SSM @ Node 10291)
bp1Mat = bpMat(:, 1:4);
bp2Mat = bpMat(:, 5:10);

% 光学矩阵: FSM 反馈回路严格使用原矩阵 K1 = [K11, K12] 与 K2 (满足 K12*K2 = -I_2)
lom    = comp.lom;
k11Mat = lom.K11;
k12Mat = lom.K12;
k2Mat  = lom.K2;
rayNum = lom.n_rays;

if norm(k12Mat * k2Mat + eye(2), 'fro') > 1e-8
    error('assemble_ngst_integrated:InvalidK2', ...
          '光学增益矩阵 K2 不满足 K12*K2 = -I_2，误差 = %.3e。', ...
          norm(k12Mat * k2Mat + eye(2), 'fro'));
end

if useSvdWfe
    k3Mat = comp.svd_out.K3_bar;
else
    k3Mat = lom.K3;
end
k31Mat = k3Mat(:, 1:72);
k32Mat = k3Mat(:, 73:74);

wfeNum = size(k3Mat, 1);
losNum = 2;
zNum   = wfeNum + losNum;
wfeIdx = 1:wfeNum;
losIdx = (wfeNum + 1):zNum;

% 工程单位换算因子: WFE [m -> nm], LOS [焦面 m -> 天球 mas]
wfeScl = 1e9;
losScl = lom.rad2mas;

% ADCS 控制器 (K4 执行器映射 6x3 或 10x3, K5 传感器提取 6x72)
akMat = comp.adcs.A_k;
bkMat = comp.adcs.B_k;
ckMat = comp.adcs.C_k;
dkMat = comp.adcs.D_k;
k4Mat = comp.adcs.K4;
k5Mat = comp.adcs.K5;
kNum  = size(akMat, 1);

if size(k5Mat, 2) == 72 && (size(k4Mat, 1) == 6 || size(k4Mat, 1) == 10)
    actMat = k4Mat;
    senMat = k5Mat;
elseif size(k4Mat, 2) == 72 && (size(k5Mat, 1) == 6 || size(k5Mat, 1) == 10)
    actMat = k5Mat;
    senMat = k4Mat;
else
    error('assemble_ngst_integrated:AdcsMapMismatch', ...
          'ADCS 映射矩阵 K4(%dx%d)/K5(%dx%d) 与 SYS_p 维度不匹配。', ...
          size(k4Mat, 1), size(k4Mat, 2), size(k5Mat, 1), size(k5Mat, 2));
end

if size(actMat, 1) == 6
    bpkMat = adcsSgn * (bp2Mat * actMat);
else
    bpkMat = adcsSgn * (bpMat * actMat);
end
ckpMat = senMat * cpMat;

% FSM 控制器
alMat = comp.fsm.A_l;
blMat = comp.fsm.B_l;
clMat = comp.fsm.C_l;
dlMat = comp.fsm.D_l;
lNum  = size(alMat, 1);

% 102 状态扰动成形滤波器: Cryo (64) + RWA (36) + FGS (2, 焦面米单位 C_d3_m)
ad1Mat = comp.cryo.A_d1;   bd1Mat = comp.cryo.B_d1;
cd1Mat = comp.cryo.C_d1;   dd1Mat = comp.cryo.D_d1;
d1Num  = size(ad1Mat, 1);

ad2Mat = comp.rwa_wb.A_d2; bd2Mat = comp.rwa_wb.B_d2;
cd2Mat = comp.rwa_wb.C_d2; dd2Mat = comp.rwa_wb.D_d2;
d2Num  = size(ad2Mat, 1);

ad3Mat = comp.fgs.A_d3;    bd3Mat = comp.fgs.B_d3;
cd3Mat = comp.fgs.C_d3_m;  dd3Mat = comp.fgs.D_d3;
d3Num  = size(ad3Mat, 1);

adMat = blkdiag(ad1Mat, ad2Mat, ad3Mat);
bdMat = blkdiag(bd1Mat, bd2Mat, bd3Mat);
cdMat = blkdiag(cd1Mat, cd2Mat, cd3Mat);
ddMat = blkdiag(dd1Mat, dd2Mat, dd3Mat);
dNum  = d1Num + d2Num + d3Num;

d1AllIdx = 1:d1Num;
d2AllIdx = (d1Num + 1):(d1Num + d2Num);
d3AllIdx = (d1Num + d2Num + 1):dNum;

% 可选隔振器 SYS_iso (串联于 w2 与 SYS_p 之间)
if incIso
    if ~isfield(comp, 'iso') || isempty(comp.iso)
        error('assemble_ngst_integrated:MissingIsolator', ...
              'opts.include_iso = true 时必须在 comp.iso 中提供隔振器结构体。');
    end
    isoAMat = comp.iso.A_iso;
    isoBMat = comp.iso.B_iso;
    isoCMat = comp.iso.C_iso;
    isoDMat = comp.iso.D_iso;
    isoNum  = size(isoAMat, 1);
else
    isoAMat = zeros(0, 0);
    isoBMat = zeros(0, 6);
    isoCMat = zeros(6, 0);
    isoDMat = eye(6);
    isoNum  = 0;
end

% 辅助 RMS 换算函数句柄: RMS_WFE = sqrt(sum(var_wfe)/1845), RMS_LOS = sqrt(sum(var_los)/2)
calcRmsFn = @(rms_vec) struct( ...
    'rms_wfe_nm',  sqrt(sum(rms_vec(wfeIdx).^2) / rayNum), ...
    'rms_los_mas', sqrt(sum(rms_vec(losIdx).^2) / 2.0));

%% ========================================================================
%  2. 式(2.184)/(2.185): 构造开环 (o)、单闭环 ADCS (c1) 与双闭环 ADCS+FSM (c2) 核心块
%  ========================================================================
% --- 2.1 开环核心 (无 ADCS, 无 FSM) ---
aoCore  = apMat;
boW1    = bp1Mat;
boW2    = bp2Mat;
boW3    = zeros(pNum, 2);
coCore  = [wfeScl * (k31Mat * cpMat); ...
           losScl * (k11Mat * cpMat)];
doW     = zeros(zNum, 12);

% --- 2.2 仅 ADCS 闭环核心 (c1) ---
apC1Mat = apMat + bpkMat * dkMat * ckpMat;

ac1Core = [apC1Mat,      bpkMat * ckMat; ...
           bkMat * ckpMat, akMat];
bc1W1   = [bp1Mat; zeros(kNum, 4)];
bc1W2   = [bp2Mat; zeros(kNum, 6)];
bc1W3   = zeros(pNum + kNum, 2);
cc1Core = [wfeScl * (k31Mat * cpMat), zeros(wfeNum, kNum); ...
           losScl * (k11Mat * cpMat), zeros(2, kNum)];
dc1W    = zeros(zNum, 12);

% --- 2.3 ADCS + FSM 双闭环核心 (c2, 按图 2.53 与式 4.14-4.17) ---
% y3 = z2_m + w3 = K11*y1 + K12*u_f + w3, u_f = K2*u_l, K12*K2 = -I_2
% => (I_2 + D_l) * y3 = K11*y1 - C_l*x_l + w3
mlMat   = inv(eye(2) + dlMat);
k11Cp   = k11Mat * cpMat;

allMat  = alMat - blMat * mlMat * clMat;
alpMat  = blMat * mlMat * k11Cp;
blW3Mat = blMat * mlMat;

ac2Core = [apC1Mat,        bpkMat * ckMat,   zeros(pNum, lNum); ...
           bkMat * ckpMat, akMat,            zeros(kNum, lNum); ...
           alpMat,         zeros(lNum, kNum), allMat];
bc2W1   = [bp1Mat; zeros(kNum, 4); zeros(lNum, 4)];
bc2W2   = [bp2Mat; zeros(kNum, 6); zeros(lNum, 6)];
bc2W3   = [zeros(pNum, 2); zeros(kNum, 2); blW3Mat];

% 输出换算: WFE = 1e9 * (K31*y1 + K32*u_f), LOS = rad2mas * (K11*y1 + K12*u_f)
cWfeP   = wfeScl * ((k31Mat + k32Mat * k2Mat * dlMat * mlMat * k11Mat) * cpMat);
cWfeL   = wfeScl * (k32Mat * k2Mat * mlMat * clMat);
dWfeW3  = wfeScl * (k32Mat * k2Mat * dlMat * mlMat);

cLosP   = losScl * (mlMat * k11Cp);
cLosL   = -losScl * (mlMat * clMat);
dLosW3  = -losScl * (dlMat * mlMat);

cc2Core = [cWfeP, zeros(wfeNum, kNum), cWfeL; ...
           cLosP, zeros(2, kNum),      cLosL];
dc2W    = [zeros(wfeNum, 10), dWfeW3; ...
           zeros(2, 10),      dLosW3];

%% ========================================================================
%  3. 式(2.184)/(2.185): 串联可选隔振器 (*zw) 及 102 状态扰动滤波 (*zd)
%  ========================================================================
cfgNames = {'o', 'c1', 'c2'};
aCores   = {aoCore, ac1Core, ac2Core};
bW1s     = {boW1,   bc1W1,   bc2W1};
bW2s     = {boW2,   bc1W2,   bc2W2};
bW3s     = {boW3,   bc1W3,   bc2W3};
cCores   = {coCore, cc1Core, cc2Core};
dWs      = {doW,    dc1W,    dc2W};
hasKVec  = [false, true, true];
hasLVec  = [false, false, true];

out = struct();
for ic = 1:3
    cfgTag = cfgNames{ic};
    aCore  = aCores{ic};
    bw1Mat = bW1s{ic};
    bw2Mat = bW2s{ic};
    bw3Mat = bW3s{ic};
    cCore  = cCores{ic};
    dwMat  = dWs{ic};
    coreNum = size(aCore, 1);

    % --- 3.1 构型 *zw: 12 维扰动 w = [w1(4); w2(6); w3(2)] -> z ---
    if incIso
        aZwMat = [isoAMat,         zeros(isoNum, coreNum); ...
                  bw2Mat * isoCMat, aCore];
        bZwMat = [zeros(isoNum, 4), isoBMat,          zeros(isoNum, 2); ...
                  bw1Mat,           bw2Mat * isoDMat, bw3Mat];
        cZwMat = [zeros(zNum, isoNum), cCore];
        dZwMat = dwMat;
    else
        aZwMat = aCore;
        bZwMat = [bw1Mat, bw2Mat, bw3Mat];
        cZwMat = cCore;
        dZwMat = dwMat;
    end
    zwNum = size(aZwMat, 1);

    if incIso
        zwIsoIdx = 1:isoNum;
    else
        zwIsoIdx = [];
    end
    ptrIdx   = isoNum;
    zwPIdx   = (ptrIdx + 1):(ptrIdx + pNum);
    ptrIdx   = ptrIdx + pNum;
    if hasKVec(ic)
        zwKIdx = (ptrIdx + 1):(ptrIdx + kNum);
        ptrIdx = ptrIdx + kNum;
    else
        zwKIdx = [];
    end
    if hasLVec(ic)
        zwLIdx = (ptrIdx + 1):(ptrIdx + lNum);
    else
        zwLIdx = [];
    end

    sysZw = struct();
    sysZw.name        = [cfgTag, 'zw'];
    sysZw.A           = aZwMat;
    sysZw.B           = bZwMat;
    sysZw.C           = cZwMat;
    sysZw.D           = dZwMat;
    sysZw.n_states    = zwNum;
    sysZw.n_inputs    = size(bZwMat, 2);
    sysZw.n_outputs   = zNum;
    sysZw.n_rays      = rayNum;
    sysZw.n_wfe       = wfeNum;
    sysZw.n_los       = losNum;
    sysZw.idx_wfe     = wfeIdx;
    sysZw.idx_los     = losIdx;
    sysZw.idx_d1      = [];
    sysZw.idx_d2      = [];
    sysZw.idx_d3      = [];
    sysZw.idx_iso     = zwIsoIdx;
    sysZw.idx_p       = zwPIdx;
    sysZw.idx_k       = zwKIdx;
    sysZw.idx_l       = zwLIdx;
    sysZw.use_svd_wfe = useSvdWfe;
    sysZw.include_iso = incIso;
    sysZw.calc_rms    = calcRmsFn;

    % --- 3.2 构型 *zd: 12 路独立单位白噪声 d -> z (串联 102 状态扰动滤波) ---
    aZdMat = [adMat,          zeros(dNum, zwNum); ...
              bZwMat * cdMat, aZwMat];
    bZdMat = [bdMat; ...
              bZwMat * ddMat];
    cZdMat = [dZwMat * cdMat, cZwMat];
    dZdMat = dZwMat * ddMat;
    zdNum  = size(aZdMat, 1);

    if incIso
        zdIsoIdx = dNum + zwIsoIdx;
    else
        zdIsoIdx = [];
    end
    zdPIdx = dNum + zwPIdx;
    if hasKVec(ic)
        zdKIdx = dNum + zwKIdx;
    else
        zdKIdx = [];
    end
    if hasLVec(ic)
        zdLIdx = dNum + zwLIdx;
    else
        zdLIdx = [];
    end

    sysZd = struct();
    sysZd.name        = [cfgTag, 'zd'];
    sysZd.A           = aZdMat;
    sysZd.B           = bZdMat;
    sysZd.C           = cZdMat;
    sysZd.D           = dZdMat;
    sysZd.n_states    = zdNum;
    sysZd.n_inputs    = size(bZdMat, 2);
    sysZd.n_outputs   = zNum;
    sysZd.n_rays      = rayNum;
    sysZd.n_wfe       = wfeNum;
    sysZd.n_los       = losNum;
    sysZd.idx_wfe     = wfeIdx;
    sysZd.idx_los     = losIdx;
    sysZd.idx_d1      = d1AllIdx;
    sysZd.idx_d2      = d2AllIdx;
    sysZd.idx_d3      = d3AllIdx;
    sysZd.idx_iso     = zdIsoIdx;
    sysZd.idx_p       = zdPIdx;
    sysZd.idx_k       = zdKIdx;
    sysZd.idx_l       = zdLIdx;
    sysZd.use_svd_wfe = useSvdWfe;
    sysZd.include_iso = incIso;
    sysZd.calc_rms    = calcRmsFn;

    out.([cfgTag, 'zw']) = sysZw;
    out.([cfgTag, 'zd']) = sysZd;
end

%% ========================================================================
%  4. 封装顶层元数据与联合单边 Hz PSD 函数句柄 (供 solve_freq_psd 使用)
%  ========================================================================
out.n_rays      = rayNum;
out.n_wfe       = wfeNum;
out.n_los       = losNum;
out.idx_wfe     = wfeIdx;
out.idx_los     = losIdx;
out.use_svd_wfe = useSvdWfe;
out.include_iso = incIso;
out.adcs_sign   = adcsSgn;
out.calc_rms    = calcRmsFn;

if isfield(comp.cryo, 'S_ww_one_handle') && ...
   isfield(comp.rwa_wb, 'S_fit_one_handle') && ...
   isfield(comp.fgs, 'S_ww_one_m')
    cryoPsdFn = comp.cryo.S_ww_one_handle;
    rwaPsdFn  = comp.rwa_wb.S_fit_one_handle;
    fgsPsdFn  = comp.fgs.S_ww_one_m;
    out.S_ww_one_handle = @(f_hz) blkdiag(cryoPsdFn(f_hz), rwaPsdFn(f_hz), fgsPsdFn(f_hz));
end
end
