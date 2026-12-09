% P06_CST_IMPROVE 批次六主程序：第 6 章全部 CST 性能改进实验与论文级图表输出
%
% 论文章节与公式出处:
%   - de Weck & Miller (1999) Ch. 6.2 (表 6.3, 表 6.4, 式 6.3)
%   - 实验 6.2.1 (表 6.3, Fig. 6.3): 四型反作用飞轮对比 (E-Wheel 100%, HST, B-Wheel, E-Wheel 50%)
%   - 实验 6.2.2 (式 6.3, Fig. 6.7/6.8): RWA 隔振器转折频率扫参 (1..20 Hz, zeta_iso=0.20) 与制冷机瓶颈
%   - 实验 6.2.3 (表 6.4, Fig. 6.10-6.12): 6 项综合改进措施全闭环评估、三源方差分解与 RSS 守恒校验
%
% 严格兼容 MATLAB R2015a 与 GNU Octave 7.3.0 (无脚本内局部函数、单引号字符串)。

clear; clc;
if ~isappdata(0, 'NGST_RUN_ALL')
    close all;
end

rootDir = fileparts(mfilename('fullpath'));
addpath(fullfile(rootDir, 'utils'));
addpath(fullfile(rootDir, 'solvers'));
addpath(fullfile(rootDir, 'disturbances'));
addpath(fullfile(rootDir, 'fem'));
addpath(fullfile(rootDir, 'optics'));
addpath(fullfile(rootDir, 'controls'));
addpath(fullfile(rootDir, 'assembly'));

if is_octave()
    pkg load control;
    pkg load signal;
end

outDir = fullfile(rootDir, 'results_batch6');
if ~exist(outDir, 'dir')
    mkdir(outDir);
end

fprintf('=========================================================================\n');
fprintf('  NGST 复现工程 [Batch 6 / 路径 1]：第 6.2 节 CST 性能改进全套实验\n');
fprintf('=========================================================================\n\n');

% 性能指标要求 (表 3.1 / 表 6.4)
req_wfe_nm  = 157.0;
req_los_mas = 4.8;

% 三类统计独立白噪声输入协方差选择阵 (Cryo: 1..4, RWA: 5..10, FGS: 11..12)
sAllMat  = eye(12);
sCryoMat = diag([ones(1, 4), zeros(1, 8)]);
sRwaMat  = diag([zeros(1, 4), ones(1, 6), zeros(1, 2)]);
sFgsMat  = diag([zeros(1, 10), ones(1, 2)]);

%% ========================================================================
%  0. 构建基准公共子系统 (zeta=0.001, 无隔振, 基准制冷机, FGS 30 ms)
%  ========================================================================
fprintf('[0] 构建基准公共子系统（zeta=0.001, 无隔振, 基准制冷机, FGS 30 ms）...\n');
femBase   = build_ngst810_fem();
modesBase = solve_ngst_modes(femBase, struct('n_modes', 150, 'zeta_global', 0.001, 'drop_trans_rb', true));
lom       = build_ngst_optics_lom();
svdOut    = compute_svd_surrogate(lom);
cryoBase  = build_cryo_model();
fgsBase   = build_fgs_model(0.030);
adcsBase  = build_adcs_controller(modesBase);
fsmBase   = build_fsm_controller();

%% ========================================================================
%  1. 实验 6.2.1: 四型反作用飞轮对比 (复现表 6.3 与 Fig. 6.3)
%  ========================================================================
fprintf('\n-------------------------------------------------------------------------\n');
fprintf('[实验 6.2.1] 四型反作用飞轮对比（表 6.3 & 图 6.3，基准工况无隔振）\n');
fprintf('-------------------------------------------------------------------------\n');

whlLblCell = {'E-Wheel 100%', 'HST 100%', 'B-Wheel 100%', 'E-Wheel 50%'};
whlTypCell = {'E-Wheel',      'HST',      'B-Wheel',      'E-Wheel'};
whlSclVec  = [1.0,            1.0,        1.0,            0.5];
whlNum     = length(whlLblCell);

whlWfeTotVec = zeros(whlNum, 1);
whlLosTotVec = zeros(whlNum, 1);
whlWfeRwaVec = zeros(whlNum, 1);
whlLosRwaVec = zeros(whlNum, 1);
whlUsVec     = zeros(whlNum, 1);
whlUdVec     = zeros(whlNum, 1);

rwaWbE100 = [];
rwaWbE50  = [];

for iw = 1:whlNum
    rwaOpts = struct('wheel_type', whlTypCell{iw}, 'imbalance_scale', whlSclVec(iw));
    rwaPsdI = build_rwa_psd(rwaOpts);
    rwaWbI  = fit_rwa_wideband(rwaPsdI);

    whlUsVec(iw) = rwaPsdI.Us_gcm;
    whlUdVec(iw) = rwaPsdI.Ud_gcm2;

    if iw == 1
        rwaWbE100 = rwaWbI;
    elseif iw == 4
        rwaWbE50 = rwaWbI;
    end

    compW = struct('modes', modesBase, 'lom', lom, 'svd_out', svdOut, ...
                   'adcs', adcsBase, 'fsm', fsmBase, ...
                   'cryo', cryoBase, 'rwa_wb', rwaWbI, 'fgs', fgsBase);
    sysW  = assemble_ngst_integrated(compW, struct('use_svd_wfe', true, 'include_iso', false));

    lypTot = solve_lyap_rms(sysW.c2zd.A, sysW.c2zd.B, sysW.c2zd.C, sAllMat);
    lypRwa = solve_lyap_rms(sysW.c2zd.A, sysW.c2zd.B, sysW.c2zd.C, sRwaMat);

    rmsTot = sysW.c2zd.calc_rms(lypTot.rms_vec);
    rmsRwa = sysW.c2zd.calc_rms(lypRwa.rms_vec);

    whlWfeTotVec(iw) = rmsTot.rms_wfe_nm;
    whlLosTotVec(iw) = rmsTot.rms_los_mas;
    whlWfeRwaVec(iw) = rmsRwa.rms_wfe_nm;
    whlLosRwaVec(iw) = rmsRwa.rms_los_mas;

    % 记录基准工况 (E-Wheel 100%) 完整三源分解
    if iw == 1
        lypCryoB = solve_lyap_rms(sysW.c2zd.A, sysW.c2zd.B, sysW.c2zd.C, sCryoMat);
        lypFgsB  = solve_lyap_rms(sysW.c2zd.A, sysW.c2zd.B, sysW.c2zd.C, sFgsMat);
        rmsCryoB = sysW.c2zd.calc_rms(lypCryoB.rms_vec);
        rmsFgsB  = sysW.c2zd.calc_rms(lypFgsB.rms_vec);

        base_res = struct();
        base_res.wfe_tot     = rmsTot.rms_wfe_nm;
        base_res.los_tot     = rmsTot.rms_los_mas;
        base_res.wfe_cryo    = rmsCryoB.rms_wfe_nm;
        base_res.wfe_rwa     = rmsRwa.rms_wfe_nm;
        base_res.wfe_fgs     = rmsFgsB.rms_wfe_nm;
        base_res.los_cryo    = rmsCryoB.rms_los_mas;
        base_res.los_rwa     = rmsRwa.rms_los_mas;
        base_res.los_fgs     = rmsFgsB.rms_los_mas;
        base_res.wfe_pct     = 100.0 * ([base_res.wfe_cryo, base_res.wfe_rwa, base_res.wfe_fgs] ./ base_res.wfe_tot).^2;
        base_res.los_pct     = 100.0 * ([base_res.los_cryo, base_res.los_rwa, base_res.los_fgs] ./ base_res.los_tot).^2;
        base_res.rss_wfe_err = abs(sqrt(base_res.wfe_cryo^2 + base_res.wfe_rwa^2 + base_res.wfe_fgs^2) - base_res.wfe_tot) / base_res.wfe_tot;
        base_res.rss_los_err = abs(sqrt(base_res.los_cryo^2 + base_res.los_rwa^2 + base_res.los_fgs^2) - base_res.los_tot) / base_res.los_tot;
    end
end

fprintf('    %-14s | Us [g*cm] | Ud [g*cm2] | WFE_tot [nm] | WFE_RWA [nm] | LOS_tot [mas] | LOS_RWA [mas] | 达标?\n', '飞轮构型');
fprintf('    ---------------+-----------+------------+--------------+--------------+---------------+---------------+------\n');
for iw = 1:whlNum
    passStr = 'NO';
    if whlWfeTotVec(iw) < req_wfe_nm && whlLosTotVec(iw) < req_los_mas
        passStr = 'YES';
    end
    fprintf('    %-14s | %9.4f | %10.4f | %12.3f | %12.3f | %13.3f | %13.3f | %s\n', ...
        whlLblCell{iw}, whlUsVec(iw), whlUdVec(iw), ...
        whlWfeTotVec(iw), whlWfeRwaVec(iw), whlLosTotVec(iw), whlLosRwaVec(iw), passStr);
end
fprintf('    基准三源分解 (E-Wheel 100%%): Cryo WFE = %.3f nm (%.1f%%), RWA WFE = %.3f nm (%.1f%%), FGS WFE = %.3f nm (%.1f%%)\n', ...
    base_res.wfe_cryo, base_res.wfe_pct(1), base_res.wfe_rwa, base_res.wfe_pct(2), base_res.wfe_fgs, base_res.wfe_pct(3));
fprintf('    基准三源分解 (E-Wheel 100%%): Cryo LOS = %.3f mas (%.1f%%), RWA LOS = %.3f mas (%.1f%%), FGS LOS = %.3f mas (%.1f%%)\n', ...
    base_res.los_cryo, base_res.los_pct(1), base_res.los_rwa, base_res.los_pct(2), base_res.los_fgs, base_res.los_pct(3));

assert(whlWfeTotVec(3) < whlWfeTotVec(1) && whlLosTotVec(3) < whlLosTotVec(1), ...
    '断言失败: B-Wheel 100%% 必须显著优于 E-Wheel 100%%');
assert(whlWfeTotVec(4) < whlWfeTotVec(1) && whlLosTotVec(4) < whlLosTotVec(1), ...
    '断言失败: E-Wheel 50%% 必须显著优于 E-Wheel 100%%');
assert(whlWfeRwaVec(3) < whlWfeRwaVec(1) && whlWfeRwaVec(4) < whlWfeRwaVec(1), ...
    '断言失败: B-Wheel 与 E-Wheel 50%% 纯 RWA WFE 必须低于 E-Wheel 100%%');
assert(all(whlWfeTotVec > req_wfe_nm) && all(whlLosTotVec > req_los_mas), ...
    '断言失败: 单靠更换飞轮无法同时满足 157 nm / 4.8 mas 指标');
fprintf('    [PASS] 实验 6.2.1 全部断言通过：安静飞轮可显著降噪，但单靠换飞轮无法达标。\n');

%% ========================================================================
%  2. 实验 6.2.2: RWA 隔振器转折频率扫参 (式 6.3, Fig. 6.7/6.8)
%  ========================================================================
fprintf('\n-------------------------------------------------------------------------\n');
fprintf('[实验 6.2.2] RWA 隔振器转折频率扫参（图 6.7 & 图 6.8，zeta_iso=0.20）\n');
fprintf('-------------------------------------------------------------------------\n');

isoFeqVec = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 20];
isoDamp   = 0.20;
isoFeqNum = length(isoFeqVec);

isoWfeTotVec = zeros(isoFeqNum, 1);
isoLosTotVec = zeros(isoFeqNum, 1);
isoWfeRwaVec = zeros(isoFeqNum, 1);
isoLosRwaVec = zeros(isoFeqNum, 1);

compIsoBase = struct('modes', modesBase, 'lom', lom, 'svd_out', svdOut, ...
                     'adcs', adcsBase, 'fsm', fsmBase, ...
                     'cryo', cryoBase, 'rwa_wb', rwaWbE100, 'fgs', fgsBase);

for k = 1:isoFeqNum
    isoK      = build_rwa_isolator(isoFeqVec(k), isoDamp);
    compK     = compIsoBase;
    compK.iso = isoK;

    sysK   = assemble_ngst_integrated(compK, struct('use_svd_wfe', true, 'include_iso', true));
    lypKT  = solve_lyap_rms(sysK.c2zd.A, sysK.c2zd.B, sysK.c2zd.C, sAllMat);
    lypKR  = solve_lyap_rms(sysK.c2zd.A, sysK.c2zd.B, sysK.c2zd.C, sRwaMat);

    rmsKT  = sysK.c2zd.calc_rms(lypKT.rms_vec);
    rmsKR  = sysK.c2zd.calc_rms(lypKR.rms_vec);

    isoWfeTotVec(k) = rmsKT.rms_wfe_nm;
    isoLosTotVec(k) = rmsKT.rms_los_mas;
    isoWfeRwaVec(k) = rmsKR.rms_wfe_nm;
    isoLosRwaVec(k) = rmsKR.rms_los_mas;
end

fprintf('    f_iso [Hz] | WFE_tot [nm] | WFE_RWA [nm] | LOS_tot [mas] | LOS_RWA [mas]\n');
fprintf('    -----------+--------------+--------------+---------------+--------------\n');
for k = 1:isoFeqNum
    fprintf('    %10.1f | %12.3f | %12.3f | %13.3f | %13.3f\n', ...
        isoFeqVec(k), isoWfeTotVec(k), isoWfeRwaVec(k), isoLosTotVec(k), isoLosRwaVec(k));
end

idx2Hz = find(isoFeqVec == 2);
midIdx = find(isoFeqVec >= 5 & isoFeqVec <= 15);
[pkWfeMid, relWIdx] = max(isoWfeRwaVec(midIdx));
[pkLosMid, relLIdx] = max(isoLosRwaVec(midIdx));
pkWfeFeq = isoFeqVec(midIdx(relWIdx));
pkLosFeq = isoFeqVec(midIdx(relLIdx));

rwaWfeDrop2Hz = (1.0 - isoWfeRwaVec(idx2Hz) / base_res.wfe_rwa) * 100.0;
rwaLosDrop2Hz = (1.0 - isoLosRwaVec(idx2Hz) / base_res.los_rwa) * 100.0;

fprintf('    中频共振放大峰值 (5-15 Hz): RWA WFE 峰值 = %.3f nm (@ %.0f Hz), RWA LOS 峰值 = %.3f mas (@ %.0f Hz)\n', ...
    pkWfeMid, pkWfeFeq, pkLosMid, pkLosFeq);
fprintf('    f_iso = 2 Hz 隔振效果: 纯 RWA WFE 降至 %.3f nm (衰减 %.1f%%), 纯 RWA LOS 降至 %.3f mas (衰减 %.1f%%)\n', ...
    isoWfeRwaVec(idx2Hz), rwaWfeDrop2Hz, isoLosRwaVec(idx2Hz), rwaLosDrop2Hz);
fprintf('    瓶颈诊断 (f_iso = 2 Hz): 总 WFE = %.3f nm (> 157 nm), 受未抑制制冷机 (%.3f nm) 主导！\n', ...
    isoWfeTotVec(idx2Hz), base_res.wfe_cryo);

assert(pkWfeMid > 2.0 * isoWfeRwaVec(idx2Hz) && pkLosMid > 2.0 * isoLosRwaVec(idx2Hz), ...
    '断言失败: 5-15 Hz 中频段应显著劣于 2 Hz（共振放大机理）');
assert(isoWfeRwaVec(idx2Hz) < 0.20 * base_res.wfe_rwa && isoLosRwaVec(idx2Hz) < 0.20 * base_res.los_rwa, ...
    '断言失败: f_iso = 2 Hz 时纯 RWA 响应应大幅骤降 (>80% 衰减)');
assert(isoWfeTotVec(idx2Hz) > req_wfe_nm && base_res.wfe_cryo > req_wfe_nm, ...
    '断言失败: f_iso = 2 Hz 时未抑制制冷机成为瓶颈使总 WFE 仍 > 157 nm');
fprintf('    [PASS] 实验 6.2.2 全部断言通过：中频共振峰与 2 Hz 制冷机瓶颈机理完全复现。\n');

%% ========================================================================
%  3. 实验 6.2.3: 表 6.4 综合改进方案全闭环评估 (Fig. 6.10-6.12)
%  ========================================================================
fprintf('\n-------------------------------------------------------------------------\n');
fprintf('[实验 6.2.3] 表 6.4 综合改进方案（6 项措施同步施加）全闭环评估\n');
fprintf('-------------------------------------------------------------------------\n');

femImp   = build_ngst810_fem(struct('tower_I1', 5.0e-6));
modesImp = solve_ngst_modes(femImp, struct('n_modes', 150, 'zeta_global', 0.01, 'drop_trans_rb', true));
adcsImp  = build_adcs_controller(modesImp);
cryoImp  = build_cryo_model(struct('atten_axial', 0.001, 'atten_lateral', 0.01));
fgsImp   = build_fgs_model(0.020);
isoImp   = build_rwa_isolator(2.0, 0.20);

compImp = struct('modes', modesImp, 'lom', lom, 'svd_out', svdOut, ...
                 'adcs', adcsImp, 'fsm', fsmBase, ...
                 'cryo', cryoImp, 'rwa_wb', rwaWbE50, 'fgs', fgsImp, ...
                 'iso', isoImp);

sysImp = assemble_ngst_integrated(compImp, struct('use_svd_wfe', true, 'include_iso', true));

lypITot  = solve_lyap_rms(sysImp.c2zd.A, sysImp.c2zd.B, sysImp.c2zd.C, sAllMat);
lypICryo = solve_lyap_rms(sysImp.c2zd.A, sysImp.c2zd.B, sysImp.c2zd.C, sCryoMat);
lypIRwa  = solve_lyap_rms(sysImp.c2zd.A, sysImp.c2zd.B, sysImp.c2zd.C, sRwaMat);
lypIFgs  = solve_lyap_rms(sysImp.c2zd.A, sysImp.c2zd.B, sysImp.c2zd.C, sFgsMat);

rmsITot  = sysImp.c2zd.calc_rms(lypITot.rms_vec);
rmsICryo = sysImp.c2zd.calc_rms(lypICryo.rms_vec);
rmsIRwa  = sysImp.c2zd.calc_rms(lypIRwa.rms_vec);
rmsIFgs  = sysImp.c2zd.calc_rms(lypIFgs.rms_vec);

imp_res = struct();
imp_res.wfe_tot     = rmsITot.rms_wfe_nm;
imp_res.los_tot     = rmsITot.rms_los_mas;
imp_res.wfe_cryo    = rmsICryo.rms_wfe_nm;
imp_res.wfe_rwa     = rmsIRwa.rms_wfe_nm;
imp_res.wfe_fgs     = rmsIFgs.rms_wfe_nm;
imp_res.los_cryo    = rmsICryo.rms_los_mas;
imp_res.los_rwa     = rmsIRwa.rms_los_mas;
imp_res.los_fgs     = rmsIFgs.rms_los_mas;
imp_res.wfe_pct     = 100.0 * ([imp_res.wfe_cryo, imp_res.wfe_rwa, imp_res.wfe_fgs] ./ imp_res.wfe_tot).^2;
imp_res.los_pct     = 100.0 * ([imp_res.los_cryo, imp_res.los_rwa, imp_res.los_fgs] ./ imp_res.los_tot).^2;
imp_res.rss_wfe_err = abs(sqrt(imp_res.wfe_cryo^2 + imp_res.wfe_rwa^2 + imp_res.wfe_fgs^2) - imp_res.wfe_tot) / imp_res.wfe_tot;
imp_res.rss_los_err = abs(sqrt(imp_res.los_cryo^2 + imp_res.los_rwa^2 + imp_res.los_fgs^2) - imp_res.los_tot) / imp_res.los_tot;

wfe_red_pct = (1.0 - imp_res.wfe_tot / base_res.wfe_tot) * 100.0;
los_red_pct = (1.0 - imp_res.los_tot / base_res.los_tot) * 100.0;
wfe_margin  = req_wfe_nm  / imp_res.wfe_tot;
los_margin  = req_los_mas / imp_res.los_tot;

fprintf('    指标对比       |    基准工况    |  综合改进工况  |   衰减幅度   |  指标要求  | 安全裕度\n');
fprintf('    ---------------+----------------+----------------+--------------+------------+---------\n');
fprintf('    RMS WFE [nm]   | %14.3f | %14.3f | %11.2f%% |  < 157.0   | %6.2fx\n', ...
    base_res.wfe_tot, imp_res.wfe_tot, wfe_red_pct, wfe_margin);
fprintf('    RMS LOS [mas]  | %14.3f | %14.3f | %11.2f%% |   < 4.8    | %6.2fx\n', ...
    base_res.los_tot, imp_res.los_tot, los_red_pct, los_margin);
fprintf('\n    综合改进工况三源方差分解:\n');
fprintf('    - Cryocooler : RMS WFE = %8.4f nm (%5.1f%%) | RMS LOS = %7.4f mas (%5.1f%%)\n', ...
    imp_res.wfe_cryo, imp_res.wfe_pct(1), imp_res.los_cryo, imp_res.los_pct(1));
fprintf('    - RWA (隔振) : RMS WFE = %8.4f nm (%5.1f%%) | RMS LOS = %7.4f mas (%5.1f%%)\n', ...
    imp_res.wfe_rwa,  imp_res.wfe_pct(2), imp_res.los_rwa,  imp_res.los_pct(2));
fprintf('    - FGS (50Hz) : RMS WFE = %8.4f nm (%5.1f%%) | RMS LOS = %7.4f mas (%5.1f%%)\n', ...
    imp_res.wfe_fgs,  imp_res.wfe_pct(3), imp_res.los_fgs,  imp_res.los_pct(3));
fprintf('    RSS 守恒误差 : WFE = %.2e, LOS = %.2e (基准: WFE = %.2e, LOS = %.2e)\n', ...
    imp_res.rss_wfe_err, imp_res.rss_los_err, base_res.rss_wfe_err, base_res.rss_los_err);

assert(imp_res.rss_wfe_err < 1e-9 && imp_res.rss_los_err < 1e-9, ...
    '断言失败: 综合改进工况三源方差 RSS 守恒误差超限');
assert(base_res.rss_wfe_err < 1e-9 && base_res.rss_los_err < 1e-9, ...
    '断言失败: 基准工况三源方差 RSS 守恒误差超限');
assert(imp_res.wfe_tot < req_wfe_nm && wfe_red_pct > 90.0, ...
    '断言失败: 综合改进后 RMS WFE 未满足 < 157 nm 且衰减 > 90%%');
assert(imp_res.los_tot < req_los_mas && los_red_pct > 95.0, ...
    '断言失败: 综合改进后 RMS LOS 未满足 < 4.8 mas 且衰减 > 95%%');
assert(imp_res.los_pct(3) > 50.0, ...
    '断言失败: 综合改进后 FGS 导星噪声必须成为 RMS LOS 主导贡献源 (方差占比 > 50%%)');
fprintf('    [PASS] 实验 6.2.3 全部断言通过：WFE/LOS 大幅达标且 FGS 主导 LOS (%.1f%%)！\n', imp_res.los_pct(3));

%% ========================================================================
%  4. 生成 2 张论文级高清 PNG 复现图 (-r200) 并归档核心 MAT 数据
%  ========================================================================
figVis = 'on';
if is_octave()
    figVis = 'off';
end

colNavy   = [0.08, 0.35, 0.68];
colAmber  = [0.88, 0.52, 0.08];
colTeal   = [0.06, 0.56, 0.36];
colPurple = [0.50, 0.24, 0.64];
colRed    = [0.85, 0.16, 0.16];
colSlate  = [0.28, 0.28, 0.32];

% --- 图 1: Fig. 6.3 四型飞轮对比 + Fig. 6.7 1..20 Hz 隔振扫参曲线 ---
hFig1 = figure('Name', 'Batch 6-1: RWA Trade & Isolator Sweep (Fig. 6.3/6.7)', 'Visible', figVis, 'Color', 'w', 'Position', [180, 50, 1280, 880]);

subplot(2, 2, 1);
hB1 = bar([whlWfeTotVec, whlWfeRwaVec]); hold on;
set(hB1(1), 'FaceColor', colNavy);
set(hB1(2), 'FaceColor', colAmber);
plot([0.5, whlNum + 0.5], [req_wfe_nm, req_wfe_nm], '--', 'Color', colRed, 'LineWidth', 1.6);
for iw = 1:whlNum
    text(iw - 0.16, whlWfeTotVec(iw) + 28, sprintf('%.0f', whlWfeTotVec(iw)), ...
         'HorizontalAlignment', 'center', 'FontSize', 8.5, 'FontWeight', 'bold', 'Color', colNavy);
    text(iw + 0.18, whlWfeRwaVec(iw) + 28, sprintf('%.0f', whlWfeRwaVec(iw)), ...
         'HorizontalAlignment', 'center', 'FontSize', 8.5, 'Color', colAmber * 0.85);
end
set(gca, 'XTick', 1:whlNum, 'XTickLabel', whlLblCell, 'FontSize', 9, 'LineWidth', 0.9);
xlim([0.45, whlNum + 0.55]); ylim([0, 1160]); grid on; box on;
ylabel('RMS WFE [nm]', 'FontSize', 10);
title('Exp 6.2.1: Reaction Wheel Trade - WFE (Fig. 6.3)', 'FontSize', 10.5, 'FontWeight', 'bold');
legend('Total WFE', 'RWA Only', 'Req (157 nm)', 'Location', 'northeast');

subplot(2, 2, 2);
hB2 = bar([whlLosTotVec, whlLosRwaVec]); hold on;
set(hB2(1), 'FaceColor', colNavy);
set(hB2(2), 'FaceColor', colAmber);
plot([0.5, whlNum + 0.5], [req_los_mas, req_los_mas], '--', 'Color', colRed, 'LineWidth', 1.6);
for iw = 1:whlNum
    text(iw, max(whlLosTotVec(iw), whlLosRwaVec(iw)) + 3.2, sprintf('%.1f', whlLosTotVec(iw)), ...
         'HorizontalAlignment', 'center', 'FontSize', 8.5, 'FontWeight', 'bold', 'Color', colNavy);
end
set(gca, 'XTick', 1:whlNum, 'XTickLabel', whlLblCell, 'FontSize', 9, 'LineWidth', 0.9);
xlim([0.45, whlNum + 0.55]); ylim([0, 114]); grid on; box on;
ylabel('RMS LOS [mas]', 'FontSize', 10);
title('Exp 6.2.1: Reaction Wheel Trade - LOS (Fig. 6.3)', 'FontSize', 10.5, 'FontWeight', 'bold');
legend('Total LOS', 'RWA Only', 'Req (4.8 mas)', 'Location', 'northeast');

subplot(2, 2, 3);
semilogy(isoFeqVec, isoWfeTotVec, '-o', 'Color', colNavy, 'LineWidth', 1.8, ...
         'MarkerSize', 5.5, 'MarkerFaceColor', colNavy); hold on;
semilogy(isoFeqVec, isoWfeRwaVec, '-s', 'Color', colTeal, 'LineWidth', 1.6, ...
         'MarkerSize', 5.5, 'MarkerFaceColor', colTeal);
semilogy([1, 20], [base_res.wfe_tot, base_res.wfe_tot], ':', 'Color', colSlate, 'LineWidth', 1.5);
semilogy([1, 20], [base_res.wfe_cryo, base_res.wfe_cryo], '-.', 'Color', colPurple, 'LineWidth', 1.4);
semilogy([1, 20], [req_wfe_nm, req_wfe_nm], '--', 'Color', colRed, 'LineWidth', 1.6);
grid on; box on;
xlim([1, 20]); ylim([8, 1800]);
set(gca, 'FontSize', 9.5, 'LineWidth', 0.9);
xlabel('Isolator Corner Frequency f_{iso} [Hz]', 'FontSize', 10);
ylabel('RMS WFE [nm]', 'FontSize', 10);
title('Exp 6.2.2: RWA Isolator Sweep - WFE (Fig. 6.7)', 'FontSize', 10.5, 'FontWeight', 'bold');
legend('Total WFE', 'RWA Only', 'Unisolated Total', 'Cryo Floor', 'Req (157 nm)', ...
       'Location', 'southeast');

subplot(2, 2, 4);
semilogy(isoFeqVec, isoLosTotVec, '-o', 'Color', colNavy, 'LineWidth', 1.8, ...
         'MarkerSize', 5.5, 'MarkerFaceColor', colNavy); hold on;
semilogy(isoFeqVec, isoLosRwaVec, '-s', 'Color', colTeal, 'LineWidth', 1.6, ...
         'MarkerSize', 5.5, 'MarkerFaceColor', colTeal);
semilogy([1, 20], [base_res.los_tot, base_res.los_tot], ':', 'Color', colSlate, 'LineWidth', 1.5);
semilogy([1, 20], [req_los_mas, req_los_mas], '--', 'Color', colRed, 'LineWidth', 1.6);
grid on; box on;
xlim([1, 20]); ylim([0.05, 180]);
set(gca, 'FontSize', 9.5, 'LineWidth', 0.9);
xlabel('Isolator Corner Frequency f_{iso} [Hz]', 'FontSize', 10);
ylabel('RMS LOS [mas]', 'FontSize', 10);
title('Exp 6.2.2: RWA Isolator Sweep - LOS (Fig. 6.7)', 'FontSize', 10.5, 'FontWeight', 'bold');
legend('Total LOS', 'RWA Only', 'Unisolated Total', 'Req (4.8 mas)', ...
       'Location', 'southeast');

fig1Path = fullfile(outDir, 'fig_batch6_wheels_and_isolator.png');
print(hFig1, fig1Path, '-dpng', '-r200');
if is_octave()
    close(hFig1);
end

% --- 图 2: Fig. 6.10-6.12 基准 vs 表 6.4 综合改进 WFE/LOS 与三源方差占比对比 ---
hFig2 = figure('Name', 'Batch 6-2: Table 6.4 Combined Improvement (Fig. 6.10-6.12)', 'Visible', figVis, 'Color', 'w', 'Position', [210, 50, 1280, 880]);

subplot(2, 2, 1);
bWfeVec = [base_res.wfe_tot, imp_res.wfe_tot];
hBw = bar(1:2, bWfeVec, 0.45, 'BaseValue', 1.0); hold on;
set(hBw, 'FaceColor', colNavy);
plot([0.5, 2.5], [req_wfe_nm, req_wfe_nm], '--', 'Color', colRed, 'LineWidth', 1.6);
set(gca, 'XTick', [1, 2], 'XTickLabel', {'Baseline', 'Table 6.4 Improved'}, ...
         'YScale', 'log', 'FontSize', 9.5, 'LineWidth', 0.9);
xlim([0.45, 2.55]); ylim([1, 4500]); grid on; box on;
ylabel('RMS WFE [nm] (log)', 'FontSize', 10);
text(1, base_res.wfe_tot * 1.45, sprintf('%.1f nm', base_res.wfe_tot), ...
     'HorizontalAlignment', 'center', 'FontSize', 9.5, 'FontWeight', 'bold', 'Color', colNavy);
text(2, imp_res.wfe_tot  * 1.48, sprintf('%.2f nm', imp_res.wfe_tot), ...
     'HorizontalAlignment', 'center', 'FontSize', 9.5, 'FontWeight', 'bold', 'Color', colTeal);
title(sprintf('Fig. 6.10-6.12: RMS WFE (-%.2f%%, %.2fx margin)', wfe_red_pct, wfe_margin), ...
      'FontSize', 10.5, 'FontWeight', 'bold');
legend('RMS WFE', 'Req (157 nm)', 'Location', 'northeast');

subplot(2, 2, 2);
bLosVec = [base_res.los_tot, imp_res.los_tot];
hBl = bar(1:2, bLosVec, 0.45, 'BaseValue', 0.1); hold on;
set(hBl, 'FaceColor', colNavy);
plot([0.5, 2.5], [req_los_mas, req_los_mas], '--', 'Color', colRed, 'LineWidth', 1.6);
set(gca, 'XTick', [1, 2], 'XTickLabel', {'Baseline', 'Table 6.4 Improved'}, ...
         'YScale', 'log', 'FontSize', 9.5, 'LineWidth', 0.9);
xlim([0.45, 2.55]); ylim([0.1, 450]); grid on; box on;
ylabel('RMS LOS [mas] (log)', 'FontSize', 10);
text(1, base_res.los_tot * 1.45, sprintf('%.2f mas', base_res.los_tot), ...
     'HorizontalAlignment', 'center', 'FontSize', 9.5, 'FontWeight', 'bold', 'Color', colNavy);
text(2, imp_res.los_tot  * 1.48, sprintf('%.3f mas', imp_res.los_tot), ...
     'HorizontalAlignment', 'center', 'FontSize', 9.5, 'FontWeight', 'bold', 'Color', colTeal);
title(sprintf('Fig. 6.10-6.12: RMS LOS (-%.2f%%, %.2fx margin)', los_red_pct, los_margin), ...
      'FontSize', 10.5, 'FontWeight', 'bold');
legend('RMS LOS', 'Req (4.8 mas)', 'Location', 'northeast');

subplot(2, 2, 3);
wfeShrMat = [base_res.wfe_pct; imp_res.wfe_pct];
hSw = bar(wfeShrMat, 0.48, 'stacked');
set(hSw(1), 'FaceColor', colNavy);
set(hSw(2), 'FaceColor', colAmber);
set(hSw(3), 'FaceColor', colTeal);
set(gca, 'XTick', [1, 2], 'XTickLabel', {'Baseline', 'Table 6.4 Improved'}, ...
         'FontSize', 9.5, 'LineWidth', 0.9);
xlim([0.4, 2.6]); ylim([0, 128]); grid on; box on;
text(1, 52, sprintf('RWA %.1f%%', base_res.wfe_pct(2)), ...
     'HorizontalAlignment', 'center', 'FontSize', 9, 'FontWeight', 'bold', 'Color', 'w');
text(2, 52, sprintf('FGS %.1f%%', imp_res.wfe_pct(3)), ...
     'HorizontalAlignment', 'center', 'FontSize', 9, 'FontWeight', 'bold', 'Color', 'w');
ylabel('Variance Contribution [%]', 'FontSize', 10);
title('WFE 3-Source Variance Breakdown (Fig. 6.10-6.12)', 'FontSize', 10.5, 'FontWeight', 'bold');
legend('Cryocooler', 'RWA', 'FGS', 'Location', 'north', 'Orientation', 'horizontal');

subplot(2, 2, 4);
losShrMat = [base_res.los_pct; imp_res.los_pct];
hSl = bar(losShrMat, 0.48, 'stacked');
set(hSl(1), 'FaceColor', colNavy);
set(hSl(2), 'FaceColor', colAmber);
set(hSl(3), 'FaceColor', colTeal);
set(gca, 'XTick', [1, 2], 'XTickLabel', {'Baseline', 'Table 6.4 Improved'}, ...
         'FontSize', 9.5, 'LineWidth', 0.9);
xlim([0.4, 2.6]); ylim([0, 128]); grid on; box on;
text(1, 52, sprintf('RWA %.1f%%', base_res.los_pct(2)), ...
     'HorizontalAlignment', 'center', 'FontSize', 9, 'FontWeight', 'bold', 'Color', 'w');
text(2, 52, sprintf('FGS %.1f%%', imp_res.los_pct(3)), ...
     'HorizontalAlignment', 'center', 'FontSize', 9, 'FontWeight', 'bold', 'Color', 'w');
ylabel('Variance Contribution [%]', 'FontSize', 10);
title(sprintf('LOS 3-Source Breakdown (Fig. 6.10-6.12, FGS = %.1f%%)', imp_res.los_pct(3)), ...
      'FontSize', 10.5, 'FontWeight', 'bold');
legend('Cryocooler', 'RWA', 'FGS', 'Location', 'north', 'Orientation', 'horizontal');

fig2Path = fullfile(outDir, 'fig_batch6_combined_comparison.png');
print(hFig2, fig2Path, '-dpng', '-r200');
if is_octave()
    close(hFig2);
end

% --- 归档核心结果矩阵与结构体至 MAT 文件 (保持外部字段名 100% 不变) ---
wheel_trade = struct();
wheel_trade.labels  = whlLblCell;
wheel_trade.types   = whlTypCell;
wheel_trade.scales  = whlSclVec;
wheel_trade.Us_gcm  = whlUsVec;
wheel_trade.Ud_gcm2 = whlUdVec;
wheel_trade.wfe_tot = whlWfeTotVec;
wheel_trade.los_tot = whlLosTotVec;
wheel_trade.wfe_rwa = whlWfeRwaVec;
wheel_trade.los_rwa = whlLosRwaVec;

iso_sweep = struct();
iso_sweep.f_iso_hz   = isoFeqVec(:);
iso_sweep.zeta_iso   = isoDamp;
iso_sweep.wfe_tot    = isoWfeTotVec;
iso_sweep.los_tot    = isoLosTotVec;
iso_sweep.wfe_rwa    = isoWfeRwaVec;
iso_sweep.los_rwa    = isoLosRwaVec;
iso_sweep.f_peak_wfe = pkWfeFeq;
iso_sweep.f_peak_los = pkLosFeq;

summary_matrix = [ ...
    base_res.wfe_tot,  base_res.wfe_cryo, base_res.wfe_rwa, base_res.wfe_fgs, base_res.wfe_pct; ...
    imp_res.wfe_tot,   imp_res.wfe_cryo,  imp_res.wfe_rwa,  imp_res.wfe_fgs,  imp_res.wfe_pct; ...
    base_res.los_tot,  base_res.los_cryo, base_res.los_rwa, base_res.los_fgs, base_res.los_pct; ...
    imp_res.los_tot,   imp_res.los_cryo,  imp_res.los_rwa,  imp_res.los_fgs,  imp_res.los_pct  ...
];
summary_cols = {'Total', 'Cryo', 'RWA', 'FGS', 'Cryo_pct', 'RWA_pct', 'FGS_pct'};
summary_rows = {'Baseline_WFE_nm', 'Improved_WFE_nm', 'Baseline_LOS_mas', 'Improved_LOS_mas'};

matPath = fullfile(outDir, 'ngst_batch6_cst_results.mat');
save('-v7', matPath, 'req_wfe_nm', 'req_los_mas', ...
     'base_res', 'imp_res', 'wheel_trade', 'iso_sweep', ...
     'summary_matrix', 'summary_cols', 'summary_rows', ...
     'wfe_red_pct', 'los_red_pct', 'wfe_margin', 'los_margin');

fprintf('\n=========================================================================\n');
fprintf('[PASS] Batch 6 (Ch. 6.2 CST 性能改进全套实验) 全部断言通过！\n');
fprintf('  图 1: %s\n', fig1Path);
fprintf('  图 2: %s\n', fig2Path);
fprintf('  数据: %s\n', matPath);
fprintf('=========================================================================\n');
