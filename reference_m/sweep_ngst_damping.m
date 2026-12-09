function sweep = sweep_ngst_damping(comp, zeta_vec, opts)
% SWEEP_NGST_DAMPING NGST 全局结构阻尼不确定性扫参引擎
%
% 论文章节与公式出处:
%   - de Weck & Miller (1999) Ch. 5.3 (p.162-164, 图 5.11)
%   - 式(5.29): 全局模态阻尼比摄动 delta(A_p) = -2 * (zeta - zeta_0) * Omega
%               及各阻尼比下的稳态 Lyapunov RMS 性能扫参
%
% 输入:
%   comp     - 传给 assemble_ngst_integrated 的完整子系统组件结构体
%   zeta_vec - 待扫描全局结构阻尼比向量 (默认 logspace(-4, -1, 13))
%   opts     - (可选) 传给 assemble_ngst_integrated 的选项结构体
%
% 输出:
%   sweep    - 结构体: .zeta_vec, .rms_wfe_nm, .rms_los_mas, .lyap_residual,
%              .max_real_eig, .is_stable, .n_stable, .zeta_min_stable,
%              .is_wfe_monotonic, .is_los_monotonic, .wfe_reduction_pct,
%              .los_reduction_pct, .wfe_tail_drop_pct, .los_tail_drop_pct
%
% 严格兼容 MATLAB R2015a 与 GNU Octave 7.3.0 (单文件单函数，无工具箱依赖)。

if nargin < 2 || isempty(zeta_vec)
    dampVec = logspace(-4, -1, 13);
else
    dampVec = zeta_vec;
end
if nargin < 3 || isempty(opts)
    opts = struct();
end

dampVec = dampVec(:);
ptsNum  = length(dampVec);

% 1. 仅装配一次标称闭环系统 c2zd，随后直接增量更新 A_p 对角阻尼块
integ = assemble_ngst_integrated(comp, opts);
sys   = integ.c2zd;

aNomMat = sys.A;
bMat    = sys.B;
cMat    = sys.C;
rayNum  = sys.n_rays;
wfeIdx  = sys.idx_wfe;
losIdx  = sys.idx_los;
pIdx    = sys.idx_p;

keepIdx  = comp.modes.SYS_p.keep_idx;
keepNum  = comp.modes.SYS_p.n_modes_kept;
radVec   = comp.modes.omega(keepIdx);
nomDamp  = comp.modes.SYS_p.zeta_global;
dqAllIdx = pIdx((keepNum + 1):(2 * keepNum));

% 2. 式(5.29): 遍历阻尼比向量求解稳态 Lyapunov 方程 (对极低阻尼 CSI 失稳点安全捕获)
wfeNmVec   = inf(ptsNum, 1);
losMasVec  = inf(ptsNum, 1);
lyapResVec = nan(ptsNum, 1);
maxRealVec = zeros(ptsNum, 1);
stabFlagVec = false(ptsNum, 1);

for k = 1:ptsNum
    curDamp  = dampVec(k);
    aCurMat  = aNomMat;
    dDampVec = -2.0 * (curDamp - nomDamp) * radVec;
    for j = 1:keepNum
        dqIdx = dqAllIdx(j);
        aCurMat(dqIdx, dqIdx) = aCurMat(dqIdx, dqIdx) + dDampVec(j);
    end

    [~, balAMat] = balance(aCurMat);
    maxReal      = max(real(eig(balAMat)));
    maxRealVec(k) = maxReal;

    if maxReal < 0.0
        lyapRes = solve_lyap_rms(aCurMat, bMat, cMat);
        varVec  = lyapRes.rms_vec .^ 2;
        wfeNmVec(k)    = sqrt(sum(varVec(wfeIdx)) / rayNum);
        losMasVec(k)   = sqrt(sum(varVec(losIdx)) / 2.0);
        lyapResVec(k)  = lyapRes.residual_norm;
        stabFlagVec(k) = true;
    end
end

% 3. 稳定区间单调性与高阻尼饱和诊断
[~, ordIdx] = sort(dampVec, 'ascend');
srtDampVec  = dampVec(ordIdx);
srtStabVec  = stabFlagVec(ordIdx);
srtWfeVec   = wfeNmVec(ordIdx);
srtLosVec   = losMasVec(ordIdx);

valPosVec = find(srtStabVec);
stabNum   = length(valPosVec);

if stabNum >= 2
    valWfeVec  = srtWfeVec(valPosVec);
    valLosVec  = srtLosVec(valPosVec);
    isWfeMono  = all(diff(valWfeVec) < 0);
    isLosMono  = all(diff(valLosVec) < 0);
    wfeRedPct  = 100.0 * (1.0 - valWfeVec(end) / max(1e-30, valWfeVec(1)));
    losRedPct  = 100.0 * (1.0 - valLosVec(end) / max(1e-30, valLosVec(1)));
    wfeTailPct = 100.0 * (valWfeVec(end-1) - valWfeVec(end)) / max(1e-30, valWfeVec(end-1));
    losTailPct = 100.0 * (valLosVec(end-1) - valLosVec(end)) / max(1e-30, valLosVec(end-1));
    minStabDamp = srtDampVec(valPosVec(1));
else
    isWfeMono  = false;
    isLosMono  = false;
    wfeRedPct  = 0.0;
    losRedPct  = 0.0;
    wfeTailPct = 0.0;
    losTailPct = 0.0;
    if stabNum == 1
        minStabDamp = srtDampVec(valPosVec(1));
    else
        minStabDamp = NaN;
    end
end

sweep = struct();
sweep.zeta_vec          = dampVec;
sweep.rms_wfe_nm        = wfeNmVec;
sweep.rms_los_mas       = losMasVec;
sweep.lyap_residual     = lyapResVec;
sweep.max_real_eig      = maxRealVec;
sweep.is_stable         = stabFlagVec;
sweep.n_stable          = stabNum;
sweep.zeta_min_stable   = minStabDamp;
sweep.is_wfe_monotonic  = isWfeMono;
sweep.is_los_monotonic  = isLosMono;
sweep.wfe_reduction_pct = wfeRedPct;
sweep.los_reduction_pct = losRedPct;
sweep.wfe_tail_drop_pct = wfeTailPct;
sweep.los_tail_drop_pct = losTailPct;
end
