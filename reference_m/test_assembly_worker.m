% TEST_ASSEMBLY_WORKER NGST 全阶总装与灵敏度模块 (assembly/ & sensitivity/) 独立验证脚本
%
% 论文章节与公式出处:
%   - de Weck & Miller (1999) Ch. 2.6.2 式(2.184)/(2.185) (6 构型全阶闭环装配)
%   - Ch. 5.3 式(5.4)/(5.6) (双 Lyapunov 伴随模态灵敏度) 与 式(5.29) (阻尼不确定性扫参)
%   - Ch. 6.2.2 式(6.3) (6 轴 2 Hz 隔振器集成验证)
%
% 严格兼容 MATLAB R2015a 与 GNU Octave 7.3.0 (无局部函数、单引号字符串)。

fprintf('========================================================================\n');
fprintf('  NGST Assembly & Sensitivity Verification (assembly/ & sensitivity/)\n');
fprintf('========================================================================\n');

% 1. 配置路径与 Octave control 包
thisFile = mfilename('fullpath');
if isempty(thisFile)
    rootDir = pwd;
else
    thisDir = fileparts(thisFile);
    rootDir = fileparts(thisDir);
end

addpath(fullfile(rootDir, 'utils'));
addpath(fullfile(rootDir, 'solvers'));
addpath(fullfile(rootDir, 'disturbances'));
addpath(fullfile(rootDir, 'fem'));
addpath(fullfile(rootDir, 'optics'));
addpath(fullfile(rootDir, 'assembly'));
addpath(fullfile(rootDir, 'sensitivity'));
if exist(fullfile(rootDir, 'controls'), 'dir')
    addpath(fullfile(rootDir, 'controls'));
end

if is_octave()
    try
        pkg('load', 'control');
    catch
    end
end

tStart = tic;

% 2. 构建基础结构、光学与 102 状态扰动滤波模块
fprintf('[1/6] 构建 FEM、模态 (drop_trans_rb=true)、光学 LOM/SVD 与 102 状态扰动模型...\n');
fem      = build_ngst810_fem();
modeOpts = struct();
modeOpts.n_modes       = 150;
modeOpts.zeta_global   = 0.001;
modeOpts.drop_trans_rb = true;
modeOpts.compute_mac   = false;
modes    = solve_ngst_modes(fem, modeOpts);

lom    = build_ngst_optics_lom();
svdOut = compute_svd_surrogate(lom, 50);

cryo   = build_cryo_model();
rwaPsd = build_rwa_psd();
rwaWb  = fit_rwa_wideband(rwaPsd);
fgs    = build_fgs_model(0.030);

% 3. 加载控制器与隔振器
if exist('build_adcs_controller', 'file') == 2
    fprintf('      检测到 controls/build_adcs_controller.m，调用真实 ADCS 控制器。\n');
    adcs = build_adcs_controller(modes);
else
    fprintf('      未检测到 controls/build_adcs_controller.m，构造最小稳定占位 ADCS。\n');
    inertVec = [2.2e4; 2.8e4; 2.8e4];
    bwRad    = 2.0 * pi * 0.015;
    kDamp    = 0.707;
    roRad    = 2.0 * pi * 0.15;
    kpVec    = inertVec * (bwRad^2);
    kdVec    = 2.0 * kDamp * inertVec * bwRad;

    adcs = struct();
    adcs.A_k           = -roRad * eye(3);
    adcs.B_k           = roRad * [diag(kpVec), diag(kdVec)];
    adcs.C_k           = eye(3);
    adcs.D_k           = zeros(3, 6);
    adcs.K4            = [zeros(3, 3); eye(3)];
    adcs.K5            = [zeros(6, 66), eye(6)];
    adcs.feedback_sign = -1.0;
end

if exist('build_fsm_controller', 'file') == 2
    fprintf('      检测到 controls/build_fsm_controller.m，调用真实 FSM 控制器。\n');
    fsm = build_fsm_controller();
else
    fprintf('      未检测到 controls/build_fsm_controller.m，构造最小稳定占位 FSM。\n');
    cRad  = 2.0 * pi * 2.0;
    eps0  = 2.0 * pi * 0.005;
    rRad  = 2.0 * pi * 10.0;
    al1Mat = [-eps0, 0.0; rRad, -rRad];
    bl1Vec = [cRad; 0.0];
    cl1Vec = [0.0, 1.0];

    fsm = struct();
    fsm.A_l = blkdiag(al1Mat, al1Mat);
    fsm.B_l = blkdiag(bl1Vec, bl1Vec);
    fsm.C_l = blkdiag(cl1Vec, cl1Vec);
    fsm.D_l = zeros(2, 2);
end

if exist('build_rwa_isolator', 'file') == 2
    fprintf('      检测到 controls/build_rwa_isolator.m，调用真实 2 Hz 隔振器。\n');
    iso = build_rwa_isolator(2.0);
else
    fprintf('      未检测到 controls/build_rwa_isolator.m，构造 12 状态 2 Hz 二阶隔振器。\n');
    isoFeq  = 2.0;
    isoRad  = 2.0 * pi * isoFeq;
    isoDamp = 0.20;
    isoAMat = [ zeros(6, 6),          isoRad * eye(6); ...
               -isoRad * eye(6), -2.0 * isoDamp * isoRad * eye(6)];
    isoBMat = [ zeros(6, 6); isoRad * eye(6)];
    isoCMat = [ eye(6), zeros(6, 6)];

    iso = struct();
    iso.A_iso = isoAMat;
    iso.B_iso = isoBMat;
    iso.C_iso = isoCMat;
    iso.D_iso = zeros(6, 6);
end

comp = struct();
comp.modes   = modes;
comp.lom     = lom;
comp.svd_out = svdOut;
comp.adcs    = adcs;
comp.fsm     = fsm;
comp.cryo    = cryo;
comp.rwa_wb  = rwaWb;
comp.fgs     = fgs;
comp.iso     = iso;

%% ========================================================================
%  测试 1: 6 构型装配、稳定性与 Lyapunov 残差校验 (SVD 模式)
%  ========================================================================
fprintf('\n[2/6] 装配 6 构型系统 (use_svd_wfe=true, include_iso=false) 并校验稳定性与残差...\n');
svdOpts  = struct('use_svd_wfe', true, 'include_iso', false);
integSvd = assemble_ngst_integrated(comp, svdOpts);

c2zd = integSvd.c2zd;
assert(c2zd.n_outputs == 76, 'SVD 模式总输出维度应为 76');
assert(c2zd.n_wfe == 74 && c2zd.n_los == 2, 'SVD 模式 WFE/LOS 维度应为 74/2');
assert(length(c2zd.idx_d1) == 64 && length(c2zd.idx_d2) == 36 && length(c2zd.idx_d3) == 2, ...
       '扰动状态索引维度应为 64/36/2');
assert(isempty(c2zd.idx_iso), '未开启隔振器时 idx_iso 应为空');

c2Cond  = check_conditioning(c2zd.A, 'SYS_c2zd_SVD');
svdLyap = solve_lyap_rms(c2zd.A, c2zd.B, c2zd.C);
svdRms  = c2zd.calc_rms(svdLyap.rms_vec);

c1Lyap  = solve_lyap_rms(integSvd.c1zd.A, integSvd.c1zd.B, integSvd.c1zd.C);
c1Rms   = integSvd.c1zd.calc_rms(c1Lyap.rms_vec);

fprintf('      SYS_c2zd 状态数 = %d (d1:%d, d2:%d, d3:%d, p:%d, k:%d, l:%d), 输出数 = %d\n', ...
        c2zd.n_states, length(c2zd.idx_d1), length(c2zd.idx_d2), length(c2zd.idx_d3), ...
        length(c2zd.idx_p), length(c2zd.idx_k), length(c2zd.idx_l), c2zd.n_outputs);
fprintf('      max Re(eig)     = %.4e, Lyapunov 残差 = %.3e (< 1e-8)\n', ...
        c2Cond.max_real_eig, svdLyap.residual_norm);
fprintf('      [c1zd 仅 ADCS]  RMS WFE = %.4f nm, RMS LOS = %.4f mas\n', ...
        c1Rms.rms_wfe_nm, c1Rms.rms_los_mas);
fprintf('      [c2zd ADCS+FSM] RMS WFE = %.4f nm, RMS LOS = %.4f mas\n', ...
        svdRms.rms_wfe_nm, svdRms.rms_los_mas);

assert(c2Cond.is_stable, '断言失败: SYS_c2zd 必须渐近稳定！');
assert(svdLyap.residual_norm < 1e-8, ...
       sprintf('断言失败: Lyapunov 残差 %.3e >= 1e-8', svdLyap.residual_norm));
fprintf('      [PASS] 断言 1: 稳定性与 Lyapunov 残差 (< 1e-8) 通过。\n');

%% ========================================================================
%  测试 2: SVD (76 维) vs 全阵 (1847 维) RMS_WFE 等价性校验 (< 1e-10)
%  ========================================================================
fprintf('\n[3/6] 校验 use_svd_wfe = true (76 维) vs false (1847 维) RMS_WFE 零误差等价性...\n');
fullOpts  = struct('use_svd_wfe', false, 'include_iso', false);
integFull = assemble_ngst_integrated(comp, fullOpts);
c2zdFull  = integFull.c2zd;
assert(c2zdFull.n_outputs == 1847 && c2zdFull.n_wfe == 1845, '全阵模式输出维度应为 1847 (1845+2)');

fullLyap = solve_lyap_rms(c2zdFull.A, c2zdFull.B, c2zdFull.C);
fullRms  = c2zdFull.calc_rms(fullLyap.rms_vec);

wfeRelErr = abs(svdRms.rms_wfe_nm  - fullRms.rms_wfe_nm)  / max(1e-30, fullRms.rms_wfe_nm);
losRelErr = abs(svdRms.rms_los_mas - fullRms.rms_los_mas) / max(1e-30, fullRms.rms_los_mas);

fprintf('      SVD  RMS WFE = %.12f nm | Full RMS WFE = %.12f nm | 相对误差 = %.3e\n', ...
        svdRms.rms_wfe_nm, fullRms.rms_wfe_nm, wfeRelErr);
fprintf('      SVD  RMS LOS = %.12f mas| Full RMS LOS = %.12f mas| 相对误差 = %.3e\n', ...
        svdRms.rms_los_mas, fullRms.rms_los_mas, losRelErr);

assert(wfeRelErr < 1e-10, sprintf('断言失败: SVD vs Full WFE 相对误差 %.3e >= 1e-10', wfeRelErr));
assert(losRelErr < 1e-10, sprintf('断言失败: SVD vs Full LOS 相对误差 %.3e >= 1e-10', losRelErr));
fprintf('      [PASS] 断言 2: SVD vs 全阵 RMS_WFE 相对误差 < 1e-10 通过。\n');

%% ========================================================================
%  测试 3: 模态伴随灵敏度引擎与首尾模态中心差分交叉校验 (< 1e-3)
%  ========================================================================
fprintf('\n[4/6] 运行双 Lyapunov 伴随模态灵敏度引擎并执行首尾模态中心差分校验...\n');
flexFeqVec = modes.freqs_hz;
tgtFeqVec  = [12.02, 27.32, 41.34, 6.59];
candIdxVec = [7];
for it = 1:length(tgtFeqVec)
    [~, nearIdx] = min(abs(flexFeqVec(7:end) - tgtFeqVec(it)));
    candIdxVec = [candIdxVec, nearIdx + 6]; %#ok<AGROW>
end
modeIdxVec = unique(candIdxVec, 'stable');

sensOpts = struct('do_fd_check', true, 'eps_rel', 2e-4, 'eps_rel_z', 1e-3);
sens     = solve_ngst_modal_sens(c2zd, modes, modeIdxVec, sensOpts);

fprintf('      Mode |  Freq [Hz] | ns_w(WFE)  | ns_z(WFE)  | ns_w(LOS)  | ns_z(LOS)\n');
for k = 1:length(sens.mode_indices)
    fprintf('      %4d | %10.4f | %+10.4e | %+10.4e | %+10.4e | %+10.4e\n', ...
            sens.mode_indices(k), sens.freqs_hz(k), ...
            sens.ns_omega_wfe(k), sens.ns_zeta_wfe(k), ...
            sens.ns_omega_los(k), sens.ns_zeta_los(k));
end
fprintf('      伴随方程残差: WFE = %.3e, LOS = %.3e\n', sens.adj_wfe_residual, sens.adj_los_residual);
fprintf('      首尾模态中心差分显著项最大相对误差 (Modes %s): %.3e (< 1e-3; 全项含零灵敏度 = %.3e)\n', ...
        mat2str(sens.fd_check.mode_indices'), sens.fd_check.max_rel_err, sens.fd_check.max_rel_err_all);

assert(sens.adj_wfe_residual < 1e-8 && sens.adj_los_residual < 1e-8, ...
       '断言失败: 伴随 Lyapunov 残差 >= 1e-8');
assert(sens.fd_check.max_rel_err < 1e-3, ...
       sprintf('断言失败: 伴随解析 vs 中心差分显著项最大相对误差 %.3e >= 1e-3', sens.fd_check.max_rel_err));
fprintf('      [PASS] 断言 3: 模态伴随灵敏度与中心差分相对误差 < 1e-3 通过。\n');

%% ========================================================================
%  测试 4: 全局结构阻尼不确定性扫参 (zeta = 1e-4 -> 1e-1 严格单调下降)
%  ========================================================================
fprintf('\n[5/6] 执行阻尼不确定性扫参 (zeta = 1e-4 -> 1e-1, 13 点)...\n');
dampVec = logspace(-4, -1, 13);
sweep   = sweep_ngst_damping(comp, dampVec, svdOpts);

fprintf('      zeta       | RMS WFE [nm] | RMS LOS [mas] | Lyap Res | Status\n');
for k = 1:length(sweep.zeta_vec)
    if sweep.is_stable(k)
        fprintf('      %10.4e | %12.4f | %13.4f | %.2e | STABLE\n', ...
                sweep.zeta_vec(k), sweep.rms_wfe_nm(k), sweep.rms_los_mas(k), sweep.lyap_residual(k));
    else
        fprintf('      %10.4e |          Inf |           Inf |      NaN | UNSTABLE (CSI spillover, maxRe=%+.2e)\n', ...
                sweep.zeta_vec(k), sweep.max_real_eig(k));
    end
end
fprintf('      稳定点 = %d/%d (zeta >= %.4e); WFE 总降幅 = %.2f%% (末段 %.2f%%), LOS 总降幅 = %.2f%% (末段 %.2f%%)\n', ...
        sweep.n_stable, length(sweep.zeta_vec), sweep.zeta_min_stable, ...
        sweep.wfe_reduction_pct, sweep.wfe_tail_drop_pct, ...
        sweep.los_reduction_pct, sweep.los_tail_drop_pct);

assert(sweep.n_stable >= 10, '断言失败: 阻尼扫参稳定点数过少！');
assert(sweep.is_wfe_monotonic, '断言失败: RMS WFE 随阻尼增大未严格单调下降！');
assert(sweep.is_los_monotonic, '断言失败: RMS LOS 随阻尼增大未严格单调下降！');
assert(max(sweep.lyap_residual(sweep.is_stable)) < 1e-8, '断言失败: 阻尼扫参存在 Lyapunov 残差 >= 1e-8！');
fprintf('      [PASS] 断言 4: 阻尼扫参 WFE 与 LOS 严格单调下降且高阻尼趋于饱和通过。\n');

%% ========================================================================
%  测试 5: 开启 2 Hz 隔振器 (include_iso = true) 性能显著下降校验
%  ========================================================================
fprintf('\n[6/6] 开启 2 Hz 12 状态隔振器 (include_iso = true) 并校验 WFE/LOS 显著下降...\n');
isoOpts  = struct('use_svd_wfe', true, 'include_iso', true);
integIso = assemble_ngst_integrated(comp, isoOpts);
c2zdIso  = integIso.c2zd;

assert(length(c2zdIso.idx_iso) == 12, '开启隔振器后 idx_iso 长度应为 12');
assert(c2zdIso.n_states == c2zd.n_states + 12, '开启隔振器后总状态数应增加 12');

isoCond = check_conditioning(c2zdIso.A, 'SYS_c2zd_ISO');
isoLyap = solve_lyap_rms(c2zdIso.A, c2zdIso.B, c2zdIso.C);
isoRms  = c2zdIso.calc_rms(isoLyap.rms_vec);

sRwaMat    = diag([zeros(1, 4), ones(1, 6), zeros(1, 2)]);
rwaBaseLyp = solve_lyap_rms(c2zd.A, c2zd.B, c2zd.C, sRwaMat);
rwaBaseRms = c2zd.calc_rms(rwaBaseLyp.rms_vec);
rwaIsoLyp  = solve_lyap_rms(c2zdIso.A, c2zdIso.B, c2zdIso.C, sRwaMat);
rwaIsoRms  = c2zdIso.calc_rms(rwaIsoLyp.rms_vec);

wfeIsoDrop    = 100.0 * (1.0 - isoRms.rms_wfe_nm     / svdRms.rms_wfe_nm);
losIsoDrop    = 100.0 * (1.0 - isoRms.rms_los_mas    / svdRms.rms_los_mas);
wfeRwaIsoDrop = 100.0 * (1.0 - rwaIsoRms.rms_wfe_nm  / rwaBaseRms.rms_wfe_nm);
losRwaIsoDrop = 100.0 * (1.0 - rwaIsoRms.rms_los_mas / rwaBaseRms.rms_los_mas);

fprintf('      全扰动无隔振: RMS WFE = %.4f nm, RMS LOS = %.4f mas\n', ...
        svdRms.rms_wfe_nm, svdRms.rms_los_mas);
fprintf('      全扰动 2Hz隔振: RMS WFE = %.4f nm (-%.2f%%), RMS LOS = %.4f mas (-%.2f%%)\n', ...
        isoRms.rms_wfe_nm, wfeIsoDrop, isoRms.rms_los_mas, losIsoDrop);
fprintf('      纯 RWA 通道:  WFE %.4f -> %.4f nm (-%.2f%%), LOS %.4f -> %.4f mas (-%.2f%%)\n', ...
        rwaBaseRms.rms_wfe_nm, rwaIsoRms.rms_wfe_nm, wfeRwaIsoDrop, ...
        rwaBaseRms.rms_los_mas, rwaIsoRms.rms_los_mas, losRwaIsoDrop);
fprintf('      隔振构型 max Re(eig) = %.4e, Lyapunov 残差 = %.3e\n', ...
        isoCond.max_real_eig, isoLyap.residual_norm);

assert(isoCond.is_stable, '断言失败: 含隔振器 SYS_c2zd 必须渐近稳定！');
assert(isoLyap.residual_norm < 1e-8, '断言失败: 含隔振器 Lyapunov 残差 >= 1e-8！');
assert(isoRms.rms_wfe_nm < 0.95 * svdRms.rms_wfe_nm, '断言失败: 开启 2 Hz 隔振器后总 WFE 未显著下降！');
assert(isoRms.rms_los_mas < 0.95 * svdRms.rms_los_mas, '断言失败: 开启 2 Hz 隔振器后总 LOS 未显著下降！');
assert(rwaIsoRms.rms_wfe_nm < 0.4 * rwaBaseRms.rms_wfe_nm, '断言失败: 纯 RWA 通道 WFE 隔振衰减不足！');
assert(rwaIsoRms.rms_los_mas < 0.4 * rwaBaseRms.rms_los_mas, '断言失败: 纯 RWA 通道 LOS 隔振衰减不足！');
fprintf('      [PASS] 断言 5: 2 Hz 隔振器显著降低总性能及 RWA 通道 WFE/LOS 通过。\n');

elapTim = toc(tStart);
fprintf('\n========================================================================\n');
fprintf('  ALL 5 ASSERTIONS PASSED! 总耗时: %.2f s\n', elapTim);
fprintf('========================================================================\n');
