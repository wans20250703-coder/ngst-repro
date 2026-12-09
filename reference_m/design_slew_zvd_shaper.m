function zvd_res = design_slew_zvd_shaper(opts)
% DESIGN_SLEW_ZVD_SHAPER NGST 大角度机动三脉冲 ZVD 输入整形器设计与验证
%
% 论文章节与公式出处:
%   - de Weck & Miller (1999) Ch. 1.2 (表 1.1, p.11: 100 分钟 pi rad 机动, 5% 稳定时间)
%     与 Ch. 1.4.4 (p.20, Slew Mode Input Shaping)
%   - Singer & Seering (1990) 三脉冲 ZVD (Zero Vibration & Derivative) 解析公式:
%       K = exp(-zeta*pi/sqrt(1-zeta^2)), A = [1, 2*K, K^2]/(1+K)^2, t = [0, T_d/2, T_d]
%
% 输入:
%   opts - (可选) 参数结构体: .f_n_hz, .zeta, .I_sc, .theta_slew_rad, .tau_slew_nm,
%          .T_slew_req_s, .freq_err_pct, .T_coast_s, .dt_plot
%
% 输出:
%   zvd_res - 结构体: 包含 ZVD 脉冲参数 (A_imp, t_imp)、机动时间与稳定时间指标、
%             未整形 vs ZVD 整形残余振动幅值、抑制率 (%) 与时域对比曲线
%
% 严格兼容 MATLAB R2015a 与 GNU Octave 7.3.0 (单文件单函数，无工具箱依赖)。

if nargin < 1 || isempty(opts)
    opts = struct();
end

if isfield(opts, 'f_n_hz') && ~isempty(opts.f_n_hz)
    natFeq = opts.f_n_hz;
else
    natFeq = 0.3013;
end

if isfield(opts, 'zeta') && ~isempty(opts.zeta)
    modDamp = opts.zeta;
else
    modDamp = 0.001;
end

if isfield(opts, 'I_sc') && ~isempty(opts.I_sc)
    scInert = opts.I_sc;
else
    scInert = 34322.0;
end

if isfield(opts, 'theta_slew_rad') && ~isempty(opts.theta_slew_rad)
    slwAng = opts.theta_slew_rad;
else
    slwAng = pi;
end

if isfield(opts, 'tau_slew_nm') && ~isempty(opts.tau_slew_nm)
    slwTorq = opts.tau_slew_nm;
else
    slwTorq = 0.25;
end

if isfield(opts, 'T_slew_req_s') && ~isempty(opts.T_slew_req_s)
    slwReqTim = opts.T_slew_req_s;
else
    slwReqTim = 6000.0;
end

if isfield(opts, 'freq_err_pct') && ~isempty(opts.freq_err_pct)
    feqErrPct = opts.freq_err_pct;
else
    feqErrPct = 5.0;
end

if isfield(opts, 'T_coast_s') && ~isempty(opts.T_coast_s)
    cstTim = opts.T_coast_s;
else
    cstTim = 30.0;
end

if isfield(opts, 'dt_plot') && ~isempty(opts.dt_plot)
    dtPltTim = opts.dt_plot;
else
    dtPltTim = 0.02;
end

%% ========================================================================
%  1. 三脉冲 ZVD (Zero Vibration & Derivative) 输入整形器解析设计
%  ========================================================================
natRad  = 2.0 * pi * natFeq;
dmpRad  = natRad * sqrt(1.0 - modDamp^2);
dmpPer  = 2.0 * pi / dmpRad;

zvdGn   = exp(-modDamp * pi / sqrt(1.0 - modDamp^2));
denVal  = (1.0 + zvdGn)^2;

impAmpVec = [1.0, 2.0 * zvdGn, zvdGn^2] / denVal;
impTimVec = [0.0, 0.5 * dmpPer, dmpPer];

%% ========================================================================
%  2. 180 deg (pi rad) Bang-Bang 大角度机动规划 (表 1.1: <= 100 min, RWA <= 0.30 N*m)
%  ========================================================================
% 理想休止-休止 Bang-Bang 机动: theta = (tau / I_sc) * (T_bb / 2)^2
bbNomTim = sqrt(4.0 * slwAng * scInert / slwTorq);

% 选取半周期奇数倍切换时刻 (T_bb/2 = (m + 0.5)*T_d) 以暴露未整形最差残余摆振
halfNum   = ceil(bbNomTim / (2.0 * dmpPer) - 0.5);
bbTim     = (2.0 * halfNum + 1.0) * dmpPer;
effTorq   = 4.0 * slwAng * scInert / (bbTim^2);

zvdTotTim = bbTim + impTimVec(3);
slwMinTim = zvdTotTim / 60.0;

%% ========================================================================
%  3. 构造分段常值力矩序列: 未整形 Bang-Bang vs ZVD 卷积整形 (9 个跳变事件)
%  ========================================================================
evUnTimVec  = [0.0, 0.5 * bbTim, bbTim];
evUnDuVec   = [effTorq, -2.0 * effTorq, effTorq];

evZvdTimRaw = zeros(1, 9);
evZvdDuRaw  = zeros(1, 9);
evIdx       = 0;
for i = 1:3
    for j = 1:3
        evIdx = evIdx + 1;
        evZvdTimRaw(evIdx) = evUnTimVec(i) + impTimVec(j);
        evZvdDuRaw(evIdx)  = evUnDuVec(i)  * impAmpVec(j);
    end
end
[evZvdTimVec, srtIdx] = sort(evZvdTimRaw, 'ascend');
evZvdDuVec = evZvdDuRaw(srtIdx);

%% ========================================================================
%  4. 精确分段矩阵指数仿真 (刚体 + 一阶遮阳罩柔性模态，含标称与 +5% 频率摄动)
%  ========================================================================
% 状态向量 x = [theta; theta_dot; q; q_dot] (4x1)
flexCplGn = 0.25;

winStTim  = max(0.0, bbTim - 10.0);
winEndTim = zvdTotTim + cstTim;
winTimVec = winStTim:dtPltTim:winEndTim;
winNum    = length(winTimVec);

caseFeqVec = [natFeq, natFeq, natFeq * (1.0 + feqErrPct / 100.0)];
evTimList  = {evUnTimVec, evZvdTimVec, evZvdTimVec};
evDuList   = {evUnDuVec,  evZvdDuVec,  evZvdDuVec};

yFlexMat   = zeros(3, winNum);
uCmdMat    = zeros(3, winNum);
endAngVec  = zeros(1, 3);
endRateVec = zeros(1, 3);

for ic = 1:3
    curRad  = 2.0 * pi * caseFeqVec(ic);
    aSysMat = [0.0, 1.0,          0.0,                  0.0; ...
               0.0, 0.0,          0.0,                  0.0; ...
               0.0, 0.0,          0.0,                  1.0; ...
               0.0, 0.0, -(curRad^2), -2.0 * modDamp * curRad];
    bSysVec = [0.0; 1.0 / scInert; 0.0; flexCplGn / scInert];

    evTimVec = evTimList{ic};
    evDuVec  = evDuList{ic};

    % 先以精确事件分段 expm 推进至 winStTim
    xVec   = zeros(4, 1);
    uCur   = 0.0;
    tCur   = 0.0;
    evNum  = length(evTimVec);
    evPtr  = 1;

    while evPtr <= evNum && evTimVec(evPtr) <= winStTim + 1e-12
        tNxt  = evTimVec(evPtr);
        dtSeg = tNxt - tCur;
        if dtSeg > 1e-12
            eSegMat = expm([aSysMat, bSysVec; zeros(1, 5)] * dtSeg);
            xVec    = eSegMat(1:4, 1:4) * xVec + eSegMat(1:4, 5) * uCur;
            tCur    = tNxt;
        end
        uCur  = uCur + evDuVec(evPtr);
        evPtr = evPtr + 1;
    end
    if winStTim - tCur > 1e-12
        dtSeg   = winStTim - tCur;
        eSegMat = expm([aSysMat, bSysVec; zeros(1, 5)] * dtSeg);
        xVec    = eSegMat(1:4, 1:4) * xVec + eSegMat(1:4, 5) * uCur;
        tCur    = winStTim;
    end

    % 观测窗口内逐采样点精确推进 (跨事件自动细分，零离散相位误差)
    eStpMat  = expm([aSysMat, bSysVec; zeros(1, 5)] * dtPltTim);
    adStpMat = eStpMat(1:4, 1:4);
    bdStpVec = eStpMat(1:4, 5);

    yFlexMat(ic, 1) = xVec(3) * 1.0e6;
    uCmdMat(ic, 1)  = uCur;

    for k = 2:winNum
        tTgt  = winTimVec(k);
        hasEv = (evPtr <= evNum) && (evTimVec(evPtr) <= tTgt + 1e-12);
        if ~hasEv && abs((tTgt - tCur) - dtPltTim) < 1e-12
            xVec = adStpMat * xVec + bdStpVec * uCur;
            tCur = tTgt;
        else
            while evPtr <= evNum && evTimVec(evPtr) <= tTgt + 1e-12
                tNxt  = evTimVec(evPtr);
                dtSeg = tNxt - tCur;
                if dtSeg > 1e-12
                    eSegMat = expm([aSysMat, bSysVec; zeros(1, 5)] * dtSeg);
                    xVec    = eSegMat(1:4, 1:4) * xVec + eSegMat(1:4, 5) * uCur;
                    tCur    = tNxt;
                end
                uCur  = uCur + evDuVec(evPtr);
                evPtr = evPtr + 1;
            end
            dtRem = tTgt - tCur;
            if dtRem > 1e-12
                eSegMat = expm([aSysMat, bSysVec; zeros(1, 5)] * dtRem);
                xVec    = eSegMat(1:4, 1:4) * xVec + eSegMat(1:4, 5) * uCur;
                tCur    = tTgt;
            end
        end
        yFlexMat(ic, k) = xVec(3) * 1.0e6;
        uCmdMat(ic, k)  = uCur;
    end
    endAngVec(ic)  = xVec(1);
    endRateVec(ic) = xVec(2);
end

%% ========================================================================
%  5. 统计机动结束后残余振动幅值、抑制率与 5% 稳定时间指标
%  ========================================================================
cstUnIdx  = find(winTimVec >= bbTim + 0.05);
cstZvdIdx = find(winTimVec >= zvdTotTim + 0.05);

unResAmp  = max(abs(yFlexMat(1, cstUnIdx)));
zvdNomAmp = max(abs(yFlexMat(2, cstZvdIdx)));
zvdPrtAmp = max(abs(yFlexMat(3, cstZvdIdx)));

supNomPct = 100.0 * (1.0 - zvdNomAmp / unResAmp);
supPrtPct = 100.0 * (1.0 - zvdPrtAmp / unResAmp);

setTim    = impTimVec(3);
setPct    = 100.0 * setTim / slwReqTim;

zvd_res = struct();
zvd_res.f_n_hz               = natFeq;
zvd_res.zeta                 = modDamp;
zvd_res.T_d                  = dmpPer;
zvd_res.K_zvd                = zvdGn;
zvd_res.A_imp                = impAmpVec;
zvd_res.t_imp                = impTimVec;
zvd_res.I_sc                 = scInert;
zvd_res.theta_slew_rad       = slwAng;
zvd_res.tau_eff_nm           = effTorq;
zvd_res.T_bb_s               = bbTim;
zvd_res.T_zvd_total_s        = zvdTotTim;
zvd_res.slew_time_min        = slwMinTim;
zvd_res.T_slew_req_s         = slwReqTim;
zvd_res.settling_time_s      = setTim;
zvd_res.settling_pct         = setPct;
zvd_res.theta_end_rad        = endAngVec;
zvd_res.rate_end_rads        = endRateVec;
zvd_res.t_rel_s              = winTimVec - bbTim;
zvd_res.t_win_s              = winTimVec;
zvd_res.y_unshaped_urad      = yFlexMat(1, :);
zvd_res.y_zvd_nom_urad       = yFlexMat(2, :);
zvd_res.y_zvd_pert_urad      = yFlexMat(3, :);
zvd_res.u_unshaped_nm        = uCmdMat(1, :);
zvd_res.u_zvd_nm             = uCmdMat(2, :);
zvd_res.freq_err_pct         = feqErrPct;
zvd_res.amp_unshaped_urad    = unResAmp;
zvd_res.amp_zvd_nom_urad     = zvdNomAmp;
zvd_res.amp_zvd_pert_urad    = zvdPrtAmp;
zvd_res.suppression_pct      = supNomPct;
zvd_res.suppression_pert_pct = supPrtPct;
end
