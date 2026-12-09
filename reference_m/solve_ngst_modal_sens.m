function sens = solve_ngst_modal_sens(SYS_c2zd, modes, mode_indices, opts)
% SOLVE_NGST_MODAL_SENS NGST 全阶双 Lyapunov 伴随方程模态参数灵敏度引擎
%
% 论文章节与公式出处:
%   - de Weck & Miller (1999) Ch. 5.3 (p.154-160, 图 5.6, 图 5.9)
%   - 式(5.4)/(5.6): 双 Lyapunov 伴随模态灵敏度
%       主方程: A * Sigma_q + Sigma_q * A' + B * B' = 0
%       伴随方程: A' * L + L * A + Q_z = 0
%       解析导数: dJ/dp = 2 * tr(L * (dA/dp) * Sigma_q), ns_p = (p / (2*J)) * (dJ/dp)
%
% 输入:
%   SYS_c2zd     - assemble_ngst_integrated 返回的 c2zd 构型结构体 (或整包输出结构体)
%   modes        - solve_ngst_modes 生成的模态结构体 (含 omega, freqs_hz, SYS_p)
%   mode_indices - 目标临界柔性模态编号向量 (跳过已剔除平动刚体模态)
%   opts         - (可选) 选项结构体 (.do_fd_check, .eps_rel, .eps_rel_z)
%
% 输出:
%   sens - 结构体: .mode_indices, .freqs_hz, .omega, .zeta, .rms_wfe_nm, .rms_los_mas,
%          .ns_omega_wfe, .ns_zeta_wfe, .ns_omega_los, .ns_zeta_los,
%          .lyap_residual, .adj_wfe_residual, .adj_los_residual, .fd_check
%
% 严格兼容 MATLAB R2015a 与 GNU Octave 7.3.0 (单文件单函数，无工具箱依赖)。

if isfield(SYS_c2zd, 'c2zd')
    SYS_c2zd = SYS_c2zd.c2zd;
end

if nargin < 4 || isempty(opts)
    opts = struct();
end

if isfield(opts, 'do_fd_check') && ~isempty(opts.do_fd_check)
    doFdChk = logical(opts.do_fd_check);
else
    doFdChk = true;
end

if isfield(opts, 'eps_rel') && ~isempty(opts.eps_rel)
    relEps = opts.eps_rel;
else
    relEps = 5e-4;
end

if isfield(opts, 'eps_rel_z') && ~isempty(opts.eps_rel_z)
    relEpsZ = opts.eps_rel_z;
else
    relEpsZ = max(relEps, 1e-3);
end

tgtIdxVec = mode_indices(:);
tgtNum    = length(tgtIdxVec);

aMat   = SYS_c2zd.A;
bMat   = SYS_c2zd.B;
cMat   = SYS_c2zd.C;
rayNum = SYS_c2zd.n_rays;
wfeIdx = SYS_c2zd.idx_wfe;
losIdx = SYS_c2zd.idx_los;
pIdx   = SYS_c2zd.idx_p;

cWfeMat = cMat(wfeIdx, :);
cLosMat = cMat(losIdx, :);

keepIdx = modes.SYS_p.keep_idx;
keepNum = modes.SYS_p.n_modes_kept;
nomDamp = modes.SYS_p.zeta_global;

%% ========================================================================
%  1. 式(5.4): 对角平衡并一次性求解主 Lyapunov 与 WFE/LOS 双伴随 Lyapunov 方程
%  ========================================================================
[balTMat, balAMat] = balance(aMat);
maxRealEig = max(real(eig(balAMat)));
if maxRealEig >= 0
    error('solve_ngst_modal_sens:UnstableSystem', ...
          '系统矩阵 A 非渐近稳定 (max Re(eig) = %.4e)。', maxRealEig);
end

% 1.1 主 Lyapunov 方程: A_b * Sigma_b + Sigma_b * A_b' + B_b * B_b' = 0
balBMat  = balTMat \ bMat;
balQMat  = balBMat * balBMat';
balQMat  = 0.5 * (balQMat + balQMat');
balSigMat = lyap(balAMat, balQMat);
balSigMat = 0.5 * (balSigMat + balSigMat');
lyapResMat = balAMat * balSigMat + balSigMat * balAMat' + balQMat;
lyapRes    = norm(lyapResMat, 'fro') / max(1.0, norm(balQMat, 'fro'));

sigQMat = balTMat * balSigMat * balTMat';
sigQMat = 0.5 * (sigQMat + sigQMat');

% 计算标称 WFE 与 LOS 均方值 J = sigma^2 与 RMS
balCWfeMat = cWfeMat * balTMat;
balCLosMat = cLosMat * balTMat;

balQWfeMat = (1.0 / rayNum) * (balCWfeMat' * balCWfeMat);
balQWfeMat = 0.5 * (balQWfeMat + balQWfeMat');

balQLosMat = 0.5 * (balCLosMat' * balCLosMat);
balQLosMat = 0.5 * (balQLosMat + balQLosMat');

wfeJVal  = max(0.0, real(sum(sum(balQWfeMat .* balSigMat))));
losJVal  = max(0.0, real(sum(sum(balQLosMat .* balSigMat))));
wfeRmsNm  = sqrt(wfeJVal);
losRmsMas = sqrt(losJVal);

% 1.2 伴随 Lyapunov 方程 (WFE): A_b' * L_wfe_b + L_wfe_b * A_b + Q_wfe_b = 0
balLWfeMat = lyap(balAMat', balQWfeMat);
balLWfeMat = 0.5 * (balLWfeMat + balLWfeMat');
adjWfeRes  = norm(balAMat' * balLWfeMat + balLWfeMat * balAMat + balQWfeMat, 'fro') / ...
             max(1.0, norm(balQWfeMat, 'fro'));
lWfeMat    = (balTMat' \ balLWfeMat) / balTMat;
lWfeMat    = 0.5 * (lWfeMat + lWfeMat');

% 1.3 伴随 Lyapunov 方程 (LOS): A_b' * L_los_b + L_los_b * A_b + Q_los_b = 0
balLLosMat = lyap(balAMat', balQLosMat);
balLLosMat = 0.5 * (balLLosMat + balLLosMat');
adjLosRes  = norm(balAMat' * balLLosMat + balLLosMat * balAMat + balQLosMat, 'fro') / ...
             max(1.0, norm(balQLosMat, 'fro'));
lLosMat    = (balTMat' \ balLLosMat) / balTMat;
lLosMat    = 0.5 * (lLosMat + lLosMat');

%% ========================================================================
%  2. 式(5.6): 稀疏内积计算每个目标模态的归一化灵敏度 ns_omega 与 ns_zeta
%  ========================================================================
radVec   = zeros(tgtNum, 1);
feqVec   = zeros(tgtNum, 1);
dampVec  = zeros(tgtNum, 1);
qIdxVec  = zeros(tgtNum, 1);
dqIdxVec = zeros(tgtNum, 1);

nsFeqWfeVec  = zeros(tgtNum, 1);
nsDampWfeVec = zeros(tgtNum, 1);
nsFeqLosVec  = zeros(tgtNum, 1);
nsDampLosVec = zeros(tgtNum, 1);

for k = 1:tgtNum
    mId = tgtIdxVec(k);
    locIdx = find(keepIdx == mId, 1);
    if isempty(locIdx)
        error('solve_ngst_modal_sens:DroppedMode', ...
              '模态编号 %d 不在 SYS_p.keep_idx 中（可能已被剔除）。', mId);
    end
    wi = modes.omega(mId);
    if wi <= 0
        error('solve_ngst_modal_sens:RigidBodyMode', ...
              '模态编号 %d 为刚体零频模态 (omega = 0)，请传入柔性模态编号。', mId);
    end
    zi = nomDamp;

    qIdx  = pIdx(locIdx);
    dqIdx = pIdx(keepNum + locIdx);

    radVec(k)   = wi;
    feqVec(k)   = wi / (2.0 * pi);
    dampVec(k)  = zi;
    qIdxVec(k)  = qIdx;
    dqIdxVec(k) = dqIdx;

    % 利用 dA/d(omega_i) 仅在 (dqIdx, qIdx) = -2*wi 与 (dqIdx, dqIdx) = -2*zi 非零
    % 及 dA/d(zeta_i) 仅在 (dqIdx, dqIdx) = -2*wi 非零的稀疏结构
    sWfeQ  = lWfeMat(:, dqIdx)' * sigQMat(:, qIdx);
    sWfeDq = lWfeMat(:, dqIdx)' * sigQMat(:, dqIdx);
    dJWfeW = -4.0 * wi * sWfeQ - 4.0 * zi * sWfeDq;
    dJWfeZ = -4.0 * wi * sWfeDq;

    nsFeqWfeVec(k)  = (wi / (2.0 * wfeJVal)) * dJWfeW;
    nsDampWfeVec(k) = (zi / (2.0 * wfeJVal)) * dJWfeZ;

    sLosQ  = lLosMat(:, dqIdx)' * sigQMat(:, qIdx);
    sLosDq = lLosMat(:, dqIdx)' * sigQMat(:, dqIdx);
    dJLosW = -4.0 * wi * sLosQ - 4.0 * zi * sLosDq;
    dJLosZ = -4.0 * wi * sLosDq;

    nsFeqLosVec(k)  = (wi / (2.0 * losJVal)) * dJLosW;
    nsDampLosVec(k) = (zi / (2.0 * losJVal)) * dJLosZ;
end

%% ========================================================================
%  3. 对首尾模态执行固定平衡基中心差分交叉校验 (避免 balance 离散跳变误差)
%  ========================================================================
fdChk = struct();
fdChk.enabled = doFdChk;

if doFdChk && tgtNum >= 1
    if tgtNum == 1
        chkPosVec = 1;
    else
        chkPosVec = [1; tgtNum];
    end
    chkNum = length(chkPosVec);

    fdModeVec   = zeros(chkNum, 1);
    fdNsWWfeVec = zeros(chkNum, 1);
    fdNsZWfeVec = zeros(chkNum, 1);
    fdNsWLosVec = zeros(chkNum, 1);
    fdNsZLosVec = zeros(chkNum, 1);
    errWWfeVec  = zeros(chkNum, 1);
    errZWfeVec  = zeros(chkNum, 1);
    errWLosVec  = zeros(chkNum, 1);
    errZLosVec  = zeros(chkNum, 1);
    sigErrVec   = [];

    for ic = 1:chkNum
        k     = chkPosVec(ic);
        wi    = radVec(k);
        zi    = dampVec(k);
        qIdx  = qIdxVec(k);
        dqIdx = dqIdxVec(k);
        fdModeVec(ic) = tgtIdxVec(k);

        % --- 3.1 omega_i 中心差分 ---
        wp = wi * (1.0 + relEps);
        wm = wi * (1.0 - relEps);

        aWpMat = aMat;
        aWpMat(dqIdx, qIdx)  = aWpMat(dqIdx, qIdx)  + (-(wp^2) - (-(wi^2)));
        aWpMat(dqIdx, dqIdx) = aWpMat(dqIdx, dqIdx) + (-2.0 * zi * wp - (-2.0 * zi * wi));
        sWpMat = lyap((balTMat \ aWpMat) * balTMat, balQMat);
        sWpMat = 0.5 * (sWpMat + sWpMat');
        wfeWp  = sqrt(max(0.0, real(sum(sum(balQWfeMat .* sWpMat)))));
        losWp  = sqrt(max(0.0, real(sum(sum(balQLosMat .* sWpMat)))));

        aWmMat = aMat;
        aWmMat(dqIdx, qIdx)  = aWmMat(dqIdx, qIdx)  + (-(wm^2) - (-(wi^2)));
        aWmMat(dqIdx, dqIdx) = aWmMat(dqIdx, dqIdx) + (-2.0 * zi * wm - (-2.0 * zi * wi));
        sWmMat = lyap((balTMat \ aWmMat) * balTMat, balQMat);
        sWmMat = 0.5 * (sWmMat + sWmMat');
        wfeWm  = sqrt(max(0.0, real(sum(sum(balQWfeMat .* sWmMat)))));
        losWm  = sqrt(max(0.0, real(sum(sum(balQLosMat .* sWmMat)))));

        fdNsWWfeVec(ic) = (wi / wfeRmsNm)  * (wfeWp - wfeWm) / (2.0 * relEps * wi);
        fdNsWLosVec(ic) = (wi / losRmsMas) * (losWp - losWm) / (2.0 * relEps * wi);

        % --- 3.2 zeta_i 中心差分 ---
        zp = zi * (1.0 + relEpsZ);
        zm = zi * (1.0 - relEpsZ);

        aZpMat = aMat;
        aZpMat(dqIdx, dqIdx) = aZpMat(dqIdx, dqIdx) + (-2.0 * zp * wi - (-2.0 * zi * wi));
        sZpMat = lyap((balTMat \ aZpMat) * balTMat, balQMat);
        sZpMat = 0.5 * (sZpMat + sZpMat');
        wfeZp  = sqrt(max(0.0, real(sum(sum(balQWfeMat .* sZpMat)))));
        losZp  = sqrt(max(0.0, real(sum(sum(balQLosMat .* sZpMat)))));

        aZmMat = aMat;
        aZmMat(dqIdx, dqIdx) = aZmMat(dqIdx, dqIdx) + (-2.0 * zm * wi - (-2.0 * zi * wi));
        sZmMat = lyap((balTMat \ aZmMat) * balTMat, balQMat);
        sZmMat = 0.5 * (sZmMat + sZmMat');
        wfeZm  = sqrt(max(0.0, real(sum(sum(balQWfeMat .* sZmMat)))));
        losZm  = sqrt(max(0.0, real(sum(sum(balQLosMat .* sZmMat)))));

        fdNsZWfeVec(ic) = (zi / wfeRmsNm)  * (wfeZp - wfeZm) / (2.0 * relEpsZ * zi);
        fdNsZLosVec(ic) = (zi / losRmsMas) * (losZp - losZm) / (2.0 * relEpsZ * zi);

        errWWfeVec(ic) = abs(nsFeqWfeVec(k)  - fdNsWWfeVec(ic)) / max(1e-12, abs(fdNsWWfeVec(ic)));
        errZWfeVec(ic) = abs(nsDampWfeVec(k) - fdNsZWfeVec(ic)) / max(1e-12, abs(fdNsZWfeVec(ic)));
        errWLosVec(ic) = abs(nsFeqLosVec(k)  - fdNsWLosVec(ic)) / max(1e-12, abs(fdNsWLosVec(ic)));
        errZLosVec(ic) = abs(nsDampLosVec(k) - fdNsZLosVec(ic)) / max(1e-12, abs(fdNsZLosVec(ic)));

        % 记录显著项 (|ns| >= 1e-4) 的相对误差，避免不可观零灵敏度项的浮点舍入放大
        if abs(nsFeqWfeVec(k))  >= 1e-4, sigErrVec(end + 1, 1) = errWWfeVec(ic); end %#ok<AGROW>
        if abs(nsDampWfeVec(k)) >= 1e-4, sigErrVec(end + 1, 1) = errZWfeVec(ic); end %#ok<AGROW>
        if abs(nsFeqLosVec(k))  >= 1e-4, sigErrVec(end + 1, 1) = errWLosVec(ic); end %#ok<AGROW>
        if abs(nsDampLosVec(k)) >= 1e-4, sigErrVec(end + 1, 1) = errZLosVec(ic); end %#ok<AGROW>
    end

    fdChk.eps_rel         = relEps;
    fdChk.eps_rel_z       = relEpsZ;
    fdChk.mode_indices    = fdModeVec;
    fdChk.ns_omega_wfe    = fdNsWWfeVec;
    fdChk.ns_zeta_wfe     = fdNsZWfeVec;
    fdChk.ns_omega_los    = fdNsWLosVec;
    fdChk.ns_zeta_los     = fdNsZLosVec;
    fdChk.rel_err_w_wfe   = errWWfeVec;
    fdChk.rel_err_z_wfe   = errZWfeVec;
    fdChk.rel_err_w_los   = errWLosVec;
    fdChk.rel_err_z_los   = errZLosVec;
    fdChk.max_rel_err_all = max([errWWfeVec; errZWfeVec; errWLosVec; errZLosVec]);
    if isempty(sigErrVec)
        fdChk.max_rel_err = fdChk.max_rel_err_all;
    else
        fdChk.max_rel_err = max(sigErrVec);
    end
end

%% ========================================================================
%  4. 封装输出结构体
%  ========================================================================
sens = struct();
sens.mode_indices     = tgtIdxVec;
sens.freqs_hz         = feqVec;
sens.omega            = radVec;
sens.zeta             = dampVec;
sens.rms_wfe_nm       = wfeRmsNm;
sens.rms_los_mas      = losRmsMas;
sens.ns_omega_wfe     = nsFeqWfeVec;
sens.ns_zeta_wfe      = nsDampWfeVec;
sens.ns_omega_los     = nsFeqLosVec;
sens.ns_zeta_los      = nsDampLosVec;
sens.lyap_residual    = lyapRes;
sens.adj_wfe_residual = adjWfeRes;
sens.adj_los_residual = adjLosRes;
sens.fd_check         = fdChk;
end
