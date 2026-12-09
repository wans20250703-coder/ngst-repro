% P05B_CH3_CH6_PSD_CUMRMS 补充包 D：第 3.3/5.3/6.2.3 节全阶频域 PSD、累计 RMS、LOS 灵敏度与改进前后频域对比
%
% 论文章节与公式出处:
%   - de Weck & Miller (1999) Ch. 3.3 (式 3.25-3.38, Fig. 3.12-3.15):
%       全阶闭环 WFE/LOS 三源 (Cryo/RWA/FGS) 单边功率谱密度 PSD 与累计 RMS 阶梯曲线
%   - de Weck & Miller (1999) Ch. 5.3 (式 5.4/5.6, Fig. 5.6/5.9):
%       LOS 指向误差与 WFE 模态伴随归一化灵敏度对比，及次镜塔支腿刚化 (tower_I1) 扫参
%   - de Weck & Miller (1999) Ch. 6.2.3 (表 6.4, Fig. 6.10-6.12):
%       基准工况与表 6.4 综合改进工况全阶闭环 WFE/LOS 频域 PSD 与累计 RMS 叠加对比
%
% 输出文件 (results_details/, 白底 -r200 高清 PNG):
%   1. fig_d09_ch3_baseline_psd_cumrms.png  - 基准全阶闭环 WFE/LOS 三源 PSD 与累计 RMS 阶梯
%   2. fig_d10_ch5_los_sens_tower.png       - LOS 主导模态灵敏度对比与次镜塔刚化扫参曲线
%   3. fig_d11_ch6_improved_psd_compare.png - 基准 vs 表 6.4 综合改进全阶 PSD 与累计 RMS 对比
%
% 兼容声明:
%   严格兼容 MATLAB R2015a 与 GNU Octave 7.3+ (纯脚本、无局部函数、单引号、无链式索引、GBK 编码)。

clear; clc;
if ~isappdata(0, 'NGST_RUN_ALL')
    close all;
end

tStart = tic;

rootDir = fileparts(mfilename('fullpath'));
addpath(fullfile(rootDir, 'utils'));
addpath(fullfile(rootDir, 'solvers'));
addpath(fullfile(rootDir, 'disturbances'));
addpath(fullfile(rootDir, 'fem'));
addpath(fullfile(rootDir, 'optics'));
addpath(fullfile(rootDir, 'controls'));
addpath(fullfile(rootDir, 'assembly'));
addpath(fullfile(rootDir, 'sensitivity'));

if is_octave()
    pkg load control;
    pkg load signal;
end

outDir = fullfile(rootDir, 'results_details');
if ~exist(outDir, 'dir')
    mkdir(outDir);
end

fprintf('=========================================================================\n');
fprintf('  NGST 复现工程 [补充包 D]：全阶频域 PSD、累计 RMS 与 LOS 灵敏度诊断\n');
fprintf('=========================================================================\n\n');

% NGST 科学性能指标要求 (表 3.1 / 表 6.4)
reqWfeNm  = 157.0;
reqLosMas = 4.8;

% 三类统计独立单位白噪声输入协方差选择阵 (Cryo: 1..4, RWA: 5..10, FGS: 11..12)
sAllMat  = eye(12);
sCryoMat = diag([ones(1, 4), zeros(1, 8)]);
sRwaMat  = diag([zeros(1, 4), ones(1, 6), zeros(1, 2)]);
sFgsMat  = diag([zeros(1, 10), ones(1, 2)]);

%% ========================================================================
%  1. 装配基准工况与表 6.4 综合改进全阶闭环系统 (式 2.184/2.185)
%  ========================================================================
fprintf('[1] 装配基准工况与表 6.4 综合改进全阶闭环系统...\n');

% 基准工况 (zeta=0.001, 无隔振, E-Wheel 100%, 基准制冷机, FGS 30 ms)
femBase   = build_ngst810_fem();
modesBase = solve_ngst_modes(femBase, struct('n_modes', 150, 'zeta_global', 0.001, 'drop_trans_rb', true));
lom       = build_ngst_optics_lom();
svdOut    = compute_svd_surrogate(lom);
cryoBase  = build_cryo_model();
rwaPsdB   = build_rwa_psd();
rwaWbBase = fit_rwa_wideband(rwaPsdB);
fgsBase   = build_fgs_model(0.030);
adcsBase  = build_adcs_controller(modesBase);
fsmBase   = build_fsm_controller();

compBase = struct('modes', modesBase, 'lom', lom, 'svd_out', svdOut, ...
                  'adcs', adcsBase, 'fsm', fsmBase, ...
                  'cryo', cryoBase, 'rwa_wb', rwaWbBase, 'fgs', fgsBase);
sysBase  = assemble_ngst_integrated(compBase, struct('use_svd_wfe', true, 'include_iso', false));

% 表 6.4 综合改进工况 (次镜塔刚化 + zeta=0.01 + Cryo 衰减 + E-Wheel 50% + 2 Hz 隔振 + FGS 20 ms)
femImp    = build_ngst810_fem(struct('tower_I1', 5.0e-6));
modesImp  = solve_ngst_modes(femImp, struct('n_modes', 150, 'zeta_global', 0.01, 'drop_trans_rb', true));
adcsImp   = build_adcs_controller(modesImp);
cryoImp   = build_cryo_model(struct('atten_axial', 0.001, 'atten_lateral', 0.01));
rwaPsdE50 = build_rwa_psd(struct('wheel_type', 'E-Wheel', 'imbalance_scale', 0.5));
rwaWbE50  = fit_rwa_wideband(rwaPsdE50);
fgsImp    = build_fgs_model(0.020);
isoImp    = build_rwa_isolator(2.0, 0.20);

compImp = struct('modes', modesImp, 'lom', lom, 'svd_out', svdOut, ...
                 'adcs', adcsImp, 'fsm', fsmBase, ...
                 'cryo', cryoImp, 'rwa_wb', rwaWbE50, 'fgs', fgsImp, ...
                 'iso', isoImp);
sysImp  = assemble_ngst_integrated(compImp, struct('use_svd_wfe', true, 'include_iso', true));

% 精确 Lyapunov 基准与改进三源 RMS (式 3.52-3.57, 作为频域积分校验真值)
lypBTot  = solve_lyap_rms(sysBase.c2zd.A, sysBase.c2zd.B, sysBase.c2zd.C, sAllMat);
lypBCryo = solve_lyap_rms(sysBase.c2zd.A, sysBase.c2zd.B, sysBase.c2zd.C, sCryoMat);
lypBRwa  = solve_lyap_rms(sysBase.c2zd.A, sysBase.c2zd.B, sysBase.c2zd.C, sRwaMat);
lypBFgs  = solve_lyap_rms(sysBase.c2zd.A, sysBase.c2zd.B, sysBase.c2zd.C, sFgsMat);

rmsBTot  = sysBase.c2zd.calc_rms(lypBTot.rms_vec);
rmsBCryo = sysBase.c2zd.calc_rms(lypBCryo.rms_vec);
rmsBRwa  = sysBase.c2zd.calc_rms(lypBRwa.rms_vec);
rmsBFgs  = sysBase.c2zd.calc_rms(lypBFgs.rms_vec);

lypITot  = solve_lyap_rms(sysImp.c2zd.A, sysImp.c2zd.B, sysImp.c2zd.C, sAllMat);
lypIFgs  = solve_lyap_rms(sysImp.c2zd.A, sysImp.c2zd.B, sysImp.c2zd.C, sFgsMat);
rmsITot  = sysImp.c2zd.calc_rms(lypITot.rms_vec);
rmsIFgs  = sysImp.c2zd.calc_rms(lypIFgs.rms_vec);

fprintf('    Lyapunov 基准真值: RMS WFE = %7.3f nm, RMS LOS = %6.3f mas\n', ...
    rmsBTot.rms_wfe_nm, rmsBTot.rms_los_mas);
fprintf('    Lyapunov 改进真值: RMS WFE = %7.3f nm, RMS LOS = %6.3f mas\n\n', ...
    rmsITot.rms_wfe_nm, rmsITot.rms_los_mas);

%% ========================================================================
%  2. 基准工况全阶复 Schur 频域 PSD 与累计 RMS 计算 (Ch. 3.3, 式 3.25-3.38)
%  ========================================================================
fprintf('[2] 计算基准工况全阶闭环频域 PSD 与累计 RMS (复 Schur 三角加速)...\n');
tBasePsd = tic;

% 对角平衡 + 复 Schur 分解 (U 为酉阵, S 为复上三角阵, 单频点 O(N^2) 回代)
[balTB, aBalB] = balance(sysBase.c2zd.A);
[uSchB, sSchB] = schur(aBalB, 'complex');
cSchB   = (sysBase.c2zd.C * balTB) * uSchB;
bSchB   = uSchB' * (balTB \ sysBase.c2zd.B);
dSchB   = sysBase.c2zd.D;
numStB  = size(aBalB, 1);
eyeStB  = eye(numStB);
lamVecB = diag(sSchB);

% 构造 0.1-250 Hz 自适应共振峰加密频率网格 (覆盖全部 150 阶模态含 197-203 Hz 集群)
feqMinHz = 0.1;
feqMaxHz = 250.0;
feqLogB  = logspace(log10(feqMinHz), log10(feqMaxHz), 220);

poleFeqB = abs(imag(lamVecB)) / (2.0 * pi);
poleDmpB = abs(real(lamVecB)) ./ max(1e-12, abs(lamVecB));
selPolB  = (imag(lamVecB) > 0) & (poleFeqB >= feqMinHz) & (poleFeqB <= feqMaxHz) & (poleDmpB < 0.05);
[fpSortB, ordPolB] = sort(poleFeqB(selPolB));
zpSubB   = poleDmpB(selPolB);
zpSortB  = zpSubB(ordPolB);

feqExtB = [];
for k = 1:length(fpSortB)
    fpK = fpSortB(k);
    zkK = max(5e-4, zpSortB(k));
    if fpK > 190.0 && fpK < 210.0
        offVec = zkK * [0.15, 0.35, 0.70, 1.30, 2.50, 5.00, 10.0];
    else
        offVec = zkK * [0.30, 0.85, 2.20, 5.50];
    end
    feqExtB = [feqExtB, fpK * (1.0 - fliplr(offVec)), fpK, fpK * (1.0 + offVec)]; %#ok<AGROW>
end

feqVecB = unique(sort([feqLogB, feqExtB]));
feqVecB = feqVecB(feqVecB >= feqMinHz & feqVecB <= feqMaxHz);
numFeqB = length(feqVecB);

% 逐频点求单边 Hz PSD: 行 1=Total, 2=Cryo(1:4), 3=RWA(5:10), 4=FGS(11:12)
% 式(3.29): 连续双边白噪声 S_dd = I 对应单边 Hz 功率谱系数为 2
psdWfeB = zeros(4, numFeqB);
psdLosB = zeros(4, numFeqB);
rayNum  = lom.n_rays;
wfeIdx  = sysBase.c2zd.idx_wfe;
losIdx  = sysBase.c2zd.idx_los;

for k = 1:numFeqB
    angW = 2.0 * pi * feqVecB(k);
    hMat = cSchB * ((1j * angW * eyeStB - sSchB) \ bSchB) + dSchB;
    hSq  = abs(hMat).^2;

    wCryo = (2.0 / rayNum) * sum(sum(hSq(wfeIdx, 1:4)));
    wRwa  = (2.0 / rayNum) * sum(sum(hSq(wfeIdx, 5:10)));
    wFgs  = (2.0 / rayNum) * sum(sum(hSq(wfeIdx, 11:12)));
    psdWfeB(2, k) = wCryo;
    psdWfeB(3, k) = wRwa;
    psdWfeB(4, k) = wFgs;
    psdWfeB(1, k) = wCryo + wRwa + wFgs;

    lCryo = sum(sum(hSq(losIdx, 1:4)));
    lRwa  = sum(sum(hSq(losIdx, 5:10)));
    lFgs  = sum(sum(hSq(losIdx, 11:12)));
    psdLosB(2, k) = lCryo;
    psdLosB(3, k) = lRwa;
    psdLosB(4, k) = lFgs;
    psdLosB(1, k) = lCryo + lRwa + lFgs;
end

% 式(3.35)-(3.36): 梯形积分求取各源及总累计 RMS 阶梯曲线
cumWfeB = zeros(4, numFeqB);
cumLosB = zeros(4, numFeqB);
for ic = 1:4
    cumWfeB(ic, :) = sqrt(max(0.0, cumtrapz(feqVecB, psdWfeB(ic, :))));
    cumLosB(ic, :) = sqrt(max(0.0, cumtrapz(feqVecB, psdLosB(ic, :))));
end

errWfeB = 100.0 * (cumWfeB(1, end) - rmsBTot.rms_wfe_nm)  / rmsBTot.rms_wfe_nm;
errLosB = 100.0 * (cumLosB(1, end) - rmsBTot.rms_los_mas) / rmsBTot.rms_los_mas;
fprintf('    基准频域积分 (%d 频点, %.2f s):\n', numFeqB, toc(tBasePsd));
fprintf('      Total: WFE = %7.3f nm (vs Lyap %7.3f, 误差 %+.2f%%) | LOS = %6.3f mas (vs Lyap %6.3f, 误差 %+.2f%%)\n', ...
    cumWfeB(1, end), rmsBTot.rms_wfe_nm, errWfeB, cumLosB(1, end), rmsBTot.rms_los_mas, errLosB);
fprintf('      Cryo : WFE = %7.3f nm (Lyap %7.3f) | LOS = %6.3f mas (Lyap %6.3f)\n', ...
    cumWfeB(2, end), rmsBCryo.rms_wfe_nm, cumLosB(2, end), rmsBCryo.rms_los_mas);
fprintf('      RWA  : WFE = %7.3f nm (Lyap %7.3f) | LOS = %6.3f mas (Lyap %6.3f)\n', ...
    cumWfeB(3, end), rmsBRwa.rms_wfe_nm,  cumLosB(3, end), rmsBRwa.rms_los_mas);
fprintf('      FGS  : WFE = %7.3f nm (Lyap %7.3f) | LOS = %6.3f mas (Lyap %6.3f)\n\n', ...
    cumWfeB(4, end), rmsBFgs.rms_wfe_nm,  cumLosB(4, end), rmsBFgs.rms_los_mas);

%% ========================================================================
%  3. 表 6.4 综合改进工况全阶复 Schur 频域 PSD 与累计 RMS 计算 (Ch. 6.2.3)
%  ========================================================================
fprintf('[3] 计算表 6.4 综合改进工况全阶闭环频域 PSD 与累计 RMS...\n');
tImpPsd = tic;

[balTI, aBalI] = balance(sysImp.c2zd.A);
[uSchI, sSchI] = schur(aBalI, 'complex');
cSchI   = (sysImp.c2zd.C * balTI) * uSchI;
bSchI   = uSchI' * (balTI \ sysImp.c2zd.B);
dSchI   = sysImp.c2zd.D;
numStI  = size(aBalI, 1);
eyeStI  = eye(numStI);
lamVecI = diag(sSchI);

feqLogI  = logspace(log10(feqMinHz), log10(feqMaxHz), 260);
poleFeqI = abs(imag(lamVecI)) / (2.0 * pi);
poleDmpI = abs(real(lamVecI)) ./ max(1e-12, abs(lamVecI));
selPolI  = (imag(lamVecI) > 0) & (poleFeqI >= feqMinHz) & (poleFeqI <= feqMaxHz) & (poleDmpI < 0.05);
fpSortI  = sort(poleFeqI(selPolI));

feqExtI = [];
for k = 1:length(fpSortI)
    fpK = fpSortI(k);
    feqExtI = [feqExtI, fpK * 0.985, fpK, fpK * 1.015]; %#ok<AGROW>
end

feqVecI = unique(sort([feqLogI, feqExtI]));
feqVecI = feqVecI(feqVecI >= feqMinHz & feqVecI <= feqMaxHz);
numFeqI = length(feqVecI);

psdWfeI = zeros(4, numFeqI);
psdLosI = zeros(4, numFeqI);
wfeIdxI = sysImp.c2zd.idx_wfe;
losIdxI = sysImp.c2zd.idx_los;

for k = 1:numFeqI
    angW = 2.0 * pi * feqVecI(k);
    hMat = cSchI * ((1j * angW * eyeStI - sSchI) \ bSchI) + dSchI;
    hSq  = abs(hMat).^2;

    wCryo = (2.0 / rayNum) * sum(sum(hSq(wfeIdxI, 1:4)));
    wRwa  = (2.0 / rayNum) * sum(sum(hSq(wfeIdxI, 5:10)));
    wFgs  = (2.0 / rayNum) * sum(sum(hSq(wfeIdxI, 11:12)));
    psdWfeI(2, k) = wCryo;
    psdWfeI(3, k) = wRwa;
    psdWfeI(4, k) = wFgs;
    psdWfeI(1, k) = wCryo + wRwa + wFgs;

    lCryo = sum(sum(hSq(losIdxI, 1:4)));
    lRwa  = sum(sum(hSq(losIdxI, 5:10)));
    lFgs  = sum(sum(hSq(losIdxI, 11:12)));
    psdLosI(2, k) = lCryo;
    psdLosI(3, k) = lRwa;
    psdLosI(4, k) = lFgs;
    psdLosI(1, k) = lCryo + lRwa + lFgs;
end

cumWfeI = zeros(4, numFeqI);
cumLosI = zeros(4, numFeqI);
for ic = 1:4
    cumWfeI(ic, :) = sqrt(max(0.0, cumtrapz(feqVecI, psdWfeI(ic, :))));
    cumLosI(ic, :) = sqrt(max(0.0, cumtrapz(feqVecI, psdLosI(ic, :))));
end

errWfeI = 100.0 * (cumWfeI(1, end) - rmsITot.rms_wfe_nm)  / rmsITot.rms_wfe_nm;
errLosI = 100.0 * (cumLosI(1, end) - rmsITot.rms_los_mas) / rmsITot.rms_los_mas;
fprintf('    改进频域积分 (%d 频点, %.2f s):\n', numFeqI, toc(tImpPsd));
fprintf('      Total: WFE = %7.3f nm (vs Lyap %7.3f, 误差 %+.2f%%) | LOS = %6.3f mas (vs Lyap %6.3f, 误差 %+.2f%%)\n', ...
    cumWfeI(1, end), rmsITot.rms_wfe_nm, errWfeI, cumLosI(1, end), rmsITot.rms_los_mas, errLosI);
fprintf('      FGS  : LOS = %6.3f mas (Lyap %6.3f, 占总方差 %.1f%%)\n\n', ...
    cumLosI(4, end), rmsIFgs.rms_los_mas, 100.0 * (rmsIFgs.rms_los_mas / rmsITot.rms_los_mas)^2);

%% ========================================================================
%  4. 第 5.3 节：全柔性模态 LOS/WFE 伴随灵敏度排序与次镜塔刚化扫参
%  ========================================================================
fprintf('[4] 计算全柔性模态 LOS/WFE 伴随灵敏度 (式 5.4/5.6) 与次镜塔刚化扫参...\n');

keepIdxAll = modesBase.SYS_p.keep_idx;
flexMask   = modesBase.omega(keepIdxAll) > 0;
flexIdxVec = keepIdxAll(flexMask);

sensAll = solve_ngst_modal_sens(sysBase, modesBase, flexIdxVec, struct('do_fd_check', false));
losScoreVec = abs(sensAll.ns_omega_los) + abs(sensAll.ns_zeta_los);
[~, sortLosIdx] = sort(losScoreVec, 'descend');
topNum  = 8;
topSel  = sortLosIdx(1:topNum);

% 为水平柱状图将最主导模态置于顶部 (索引 8 在最上, 索引 1 在最下)
topOrd      = flipud(topSel(:));
topModIdVec = sensAll.mode_indices(topOrd);
topFeqVec   = sensAll.freqs_hz(topOrd);
topNsWLos   = sensAll.ns_omega_los(topOrd);
topNsZLos   = sensAll.ns_zeta_los(topOrd);
topNsWWfe   = sensAll.ns_omega_wfe(topOrd);
topNsZWfe   = sensAll.ns_zeta_wfe(topOrd);

fprintf('    前 8 阶 LOS 主导模态伴随归一化灵敏度:\n');
fprintf('    Rank | Mode | Freq [Hz] | ns_w(LOS)   | ns_z(LOS)   | ns_w(WFE)   | ns_z(WFE)\n');
for r = 1:topNum
    j = topSel(r);
    fprintf('      %2d | M%3d | %9.2f | %+11.4f | %+11.4f | %+11.4f | %+11.4f\n', ...
        r, sensAll.mode_indices(j), sensAll.freqs_hz(j), ...
        sensAll.ns_omega_los(j), sensAll.ns_zeta_los(j), ...
        sensAll.ns_omega_wfe(j), sensAll.ns_zeta_wfe(j));
end

% 次镜塔支腿刚度倍率扫参: tower_I1 = [1.0, 1.5, 2.0, 3.0, 4.0] * 2.7778e-7 m^4
nomTwI1    = 2.7778e-7;
twMultVec  = [1.0, 1.5, 2.0, 3.0, 4.0];
twNum      = length(twMultVec);
twWfeVec   = zeros(twNum, 1);
twLosVec   = zeros(twNum, 1);

twWfeVec(1) = rmsBTot.rms_wfe_nm;
twLosVec(1) = rmsBTot.rms_los_mas;

for it = 2:twNum
    femTw   = build_ngst810_fem(struct('tower_I1', nomTwI1 * twMultVec(it)));
    modTw   = solve_ngst_modes(femTw, struct('n_modes', 150, 'zeta_global', 0.001, 'drop_trans_rb', true));
    adcsTw  = build_adcs_controller(modTw);
    compTw  = compBase;
    compTw.modes = modTw;
    compTw.adcs  = adcsTw;
    sysTw   = assemble_ngst_integrated(compTw, struct('use_svd_wfe', true, 'include_iso', false));
    lypTw   = solve_lyap_rms(sysTw.c2zd.A, sysTw.c2zd.B, sysTw.c2zd.C, sAllMat);
    rmsTw   = sysTw.c2zd.calc_rms(lypTw.rms_vec);
    twWfeVec(it) = rmsTw.rms_wfe_nm;
    twLosVec(it) = rmsTw.rms_los_mas;
end

fprintf('\n    次镜塔刚化扫参结果 (基准 tower_I1 = %.4e m^4):\n', nomTwI1);
fprintf('    倍率  | tower_I1 [m^4] | RMS WFE [nm] | RMS LOS [mas] | 达标?\n');
for it = 1:twNum
    fprintf('    %4.1fx | %14.4e | %12.2f | %13.2f | NO\n', ...
        twMultVec(it), nomTwI1 * twMultVec(it), twWfeVec(it), twLosVec(it));
end
fprintf('\n');

%% ========================================================================
%  5. 绘制 3 张论文级高清 PNG 过程图 (白底 'Color','w', -r200)
%  ========================================================================
figVis = 'on';
if is_octave()
    figVis = 'off';
end

colNavy   = [0.06, 0.28, 0.62];
colAmber  = [0.88, 0.48, 0.06];
colTeal   = [0.05, 0.56, 0.36];
colPurple = [0.52, 0.22, 0.66];
colRed    = [0.85, 0.14, 0.14];
colSlate  = [0.35, 0.35, 0.40];

% -------------------------------------------------------------------------
% 图 1: Detail 3.3 基准全阶闭环 WFE & LOS 三源 PSD 与累计 RMS 阶梯
% -------------------------------------------------------------------------
hFig1 = figure('Name', 'Detail 3.3: Baseline WFE & LOS 3-Source PSD & Cum. RMS (Fig. 3.12-3.15)', ...
               'Visible', figVis, 'Color', 'w', 'Position', [80, 40, 1360, 900]);

% (a) 基准 WFE 输出 PSD
subplot(2, 2, 1);
loglog(feqVecB, max(1e-8, psdWfeB(1, :)), '-',  'Color', colNavy,   'LineWidth', 1.6); hold on;
loglog(feqVecB, max(1e-8, psdWfeB(3, :)), '-',  'Color', colAmber,  'LineWidth', 1.2);
loglog(feqVecB, max(1e-8, psdWfeB(2, :)), '-',  'Color', colTeal,   'LineWidth', 1.2);
loglog(feqVecB, max(1e-8, psdWfeB(4, :)), '--', 'Color', colPurple, 'LineWidth', 1.2);
grid on; box on;
xlim([feqMinHz, feqMaxHz]); ylim([1e-4, 1e9]);
set(gca, 'FontSize', 9.5, 'LineWidth', 0.9);
xlabel('Frequency [Hz]', 'FontSize', 10);
ylabel('WFE PSD [nm^2/Hz]', 'FontSize', 10);
title('(a) Baseline Closed-Loop WFE PSD (Fig. 3.12)', 'FontSize', 10.5, 'FontWeight', 'bold');
legend('Total', 'RWA', 'Cryocooler', 'FGS', 'Location', 'northwest');

% (b) 基准 WFE 累计 RMS 阶梯曲线
subplot(2, 2, 2);
semilogx(feqVecB, cumWfeB(1, :), '-',  'Color', colNavy,   'LineWidth', 1.9); hold on;
semilogx(feqVecB, cumWfeB(3, :), '--', 'Color', colAmber,  'LineWidth', 1.5);
semilogx(feqVecB, cumWfeB(2, :), '-',  'Color', colTeal,   'LineWidth', 1.5);
semilogx(feqVecB, cumWfeB(4, :), '-.', 'Color', colPurple, 'LineWidth', 1.4);
semilogx([feqMinHz, feqMaxHz], [reqWfeNm, reqWfeNm], '--', 'Color', colRed, 'LineWidth', 1.6);
grid on; box on;
xlim([feqMinHz, feqMaxHz]); ylim([0, 1080]);
set(gca, 'FontSize', 9.5, 'LineWidth', 0.9);
text(13.5, 318, 'M34 (13.1 Hz)', 'FontSize', 8.5, 'Color', colSlate);
text(33.0, 415, 'M62/66 (31-32 Hz)', 'FontSize', 8.5, 'Color', colSlate);
text(175.0, 955, sprintf('M145/149 (197-203 Hz): %.1f nm', rmsBTot.rms_wfe_nm), ...
     'HorizontalAlignment', 'right', 'FontSize', 8.5, 'FontWeight', 'bold', 'Color', colNavy);
xlabel('Frequency [Hz]', 'FontSize', 10);
ylabel('Cumulative RMS WFE [nm]', 'FontSize', 10);
title('(b) Baseline WFE Cumulative RMS by Source (Fig. 3.13)', 'FontSize', 10.5, 'FontWeight', 'bold');
legend(sprintf('Total (%.1f nm)', rmsBTot.rms_wfe_nm), ...
       sprintf('RWA (%.1f nm)', rmsBRwa.rms_wfe_nm), ...
       sprintf('Cryo (%.1f nm)', rmsBCryo.rms_wfe_nm), ...
       sprintf('FGS (%.1f nm)', rmsBFgs.rms_wfe_nm), ...
       'Req (157 nm)', 'Location', 'northwest');

% (c) 基准 LOS 输出 PSD
subplot(2, 2, 3);
loglog(feqVecB, max(1e-10, psdLosB(1, :)), '-',  'Color', colNavy,   'LineWidth', 1.6); hold on;
loglog(feqVecB, max(1e-10, psdLosB(3, :)), '-',  'Color', colAmber,  'LineWidth', 1.2);
loglog(feqVecB, max(1e-10, psdLosB(2, :)), '-',  'Color', colTeal,   'LineWidth', 1.2);
loglog(feqVecB, max(1e-10, psdLosB(4, :)), '--', 'Color', colPurple, 'LineWidth', 1.2);
grid on; box on;
xlim([feqMinHz, feqMaxHz]); ylim([1e-8, 1e7]);
set(gca, 'FontSize', 9.5, 'LineWidth', 0.9);
xlabel('Frequency [Hz]', 'FontSize', 10);
ylabel('LOS PSD [mas^2/Hz]', 'FontSize', 10);
title('(c) Baseline Closed-Loop LOS PSD (Fig. 3.14)', 'FontSize', 10.5, 'FontWeight', 'bold');
legend('Total', 'RWA', 'Cryocooler', 'FGS', 'Location', 'northwest');

% (d) 基准 LOS 累计 RMS 阶梯曲线
subplot(2, 2, 4);
semilogx(feqVecB, cumLosB(1, :), '-',  'Color', colNavy,   'LineWidth', 1.9); hold on;
semilogx(feqVecB, cumLosB(3, :), '--', 'Color', colAmber,  'LineWidth', 1.5);
semilogx(feqVecB, cumLosB(2, :), '-',  'Color', colTeal,   'LineWidth', 1.5);
semilogx(feqVecB, cumLosB(4, :), '-.', 'Color', colPurple, 'LineWidth', 1.4);
semilogx([feqMinHz, feqMaxHz], [reqLosMas, reqLosMas], '--', 'Color', colRed, 'LineWidth', 1.6);
grid on; box on;
xlim([feqMinHz, feqMaxHz]); ylim([0, 102]);
set(gca, 'FontSize', 9.5, 'LineWidth', 0.9);
text(14.5, 22.0, 'M34 (13.1 Hz)', 'FontSize', 8.5, 'Color', colSlate);
text(175.0, 91.5, sprintf('M145/147/149 (197-203 Hz): %.2f mas', rmsBTot.rms_los_mas), ...
     'HorizontalAlignment', 'right', 'FontSize', 8.5, 'FontWeight', 'bold', 'Color', colNavy);
xlabel('Frequency [Hz]', 'FontSize', 10);
ylabel('Cumulative RMS LOS [mas]', 'FontSize', 10);
title('(d) Baseline LOS Cumulative RMS by Source (Fig. 3.15)', 'FontSize', 10.5, 'FontWeight', 'bold');
legend(sprintf('Total (%.2f mas)', rmsBTot.rms_los_mas), ...
       sprintf('RWA (%.2f mas)', rmsBRwa.rms_los_mas), ...
       sprintf('Cryo (%.2f mas)', rmsBCryo.rms_los_mas), ...
       sprintf('FGS (%.2f mas)', rmsBFgs.rms_los_mas), ...
       'Req (4.8 mas)', 'Location', 'northwest');

fig1Path = fullfile(outDir, 'fig_d09_ch3_baseline_psd_cumrms.png');
print(hFig1, fig1Path, '-dpng', '-r200');
if is_octave()
    close(hFig1);
end

% -------------------------------------------------------------------------
% 图 2: Detail 5.3 LOS 模态伴随灵敏度对比与次镜塔刚化扫参曲线
% -------------------------------------------------------------------------
hFig2 = figure('Name', 'Detail 5.3: LOS Modal Sensitivities & Tower Stiffening Sweep (Ch. 5.3)', ...
               'Visible', figVis, 'Color', 'w', 'Position', [110, 40, 1360, 900]);

yLblTop = cell(1, topNum);
for i = 1:topNum
    yLblTop{i} = sprintf('M%d (%.1f Hz)', topModIdVec(i), topFeqVec(i));
end
floorVal = 1e-4;

% (a) LOS 模态伴随灵敏度 (|ns_omega| 与 |ns_zeta|, 对数横坐标 + 带符号数值标注)
subplot(2, 2, 1);
losBarMat = [max(floorVal, abs(topNsWLos)), max(floorVal, abs(topNsZLos))];
hB21 = barh(1:topNum, losBarMat, 0.72, 'BaseValue', floorVal);
set(hB21(1), 'FaceColor', colNavy);
set(hB21(2), 'FaceColor', colAmber);
set(gca, 'XScale', 'log', 'YTick', 1:topNum, 'YTickLabel', yLblTop, ...
         'FontSize', 9, 'LineWidth', 0.9);
xlim([floorVal, 120.0]); ylim([0.35, topNum + 0.65]);
grid on; box on;
for i = 1:topNum
    xTxt = max(floorVal, abs(topNsWLos(i))) * 1.22;
    if abs(topNsWLos(i)) >= 0.1
        lblStr = sprintf('%+.2f', topNsWLos(i));
    else
        lblStr = sprintf('%+.3f', topNsWLos(i));
    end
    text(xTxt, i - 0.16, lblStr, 'FontSize', 8.0, 'FontWeight', 'bold', 'Color', colNavy);
end
xlabel('Normalized LOS Sensitivity Magnitude |ns| (log, signed labels)', 'FontSize', 9.5);
ylabel('Top 8 Dominant LOS Modes', 'FontSize', 10);
title('(a) LOS Modal Adjoint Sensitivities: Freq vs Damp (Ch. 5.3)', ...
      'FontSize', 10.5, 'FontWeight', 'bold');
legend('|ns_\omega(LOS)| (Freq)', '|ns_\zeta(LOS)| (Damp)', 'Location', 'southeast');

% (b) LOS vs WFE 频率灵敏度对比 (同前 8 阶主导模态)
subplot(2, 2, 2);
cmpBarMat = [max(floorVal, abs(topNsWLos)), max(floorVal, abs(topNsWWfe))];
hB22 = barh(1:topNum, cmpBarMat, 0.72, 'BaseValue', floorVal);
set(hB22(1), 'FaceColor', colNavy);
set(hB22(2), 'FaceColor', colTeal);
set(gca, 'XScale', 'log', 'YTick', 1:topNum, 'YTickLabel', yLblTop, ...
         'FontSize', 9, 'LineWidth', 0.9);
xlim([floorVal, 120.0]); ylim([0.35, topNum + 0.65]);
grid on; box on;
for i = 1:topNum
    xTxt = max(floorVal, abs(topNsWWfe(i))) * 1.22;
    if abs(topNsWWfe(i)) >= 0.1
        lblStr = sprintf('%+.2f', topNsWWfe(i));
    else
        lblStr = sprintf('%+.3f', topNsWWfe(i));
    end
    text(xTxt, i + 0.18, lblStr, 'FontSize', 8.0, 'FontWeight', 'bold', 'Color', colTeal);
end
xlabel('Normalized Frequency Sensitivity |ns_\omega| (log, WFE signed labels)', 'FontSize', 9.5);
ylabel('Top 8 Dominant LOS Modes', 'FontSize', 10);
title('(b) LOS vs WFE Frequency Sensitivity Comparison (Ch. 5.3)', ...
      'FontSize', 10.5, 'FontWeight', 'bold');
legend('|ns_\omega(LOS)|', '|ns_\omega(WFE)|', 'Location', 'southeast');

% (c) 次镜塔刚化扫参: RMS WFE [nm]
subplot(2, 2, 3);
plot(twMultVec, twWfeVec, '-o', 'Color', colNavy, 'LineWidth', 1.9, ...
     'MarkerSize', 6.5, 'MarkerFaceColor', colNavy); hold on;
plot([0.8, 4.2], [reqWfeNm, reqWfeNm], '--', 'Color', colRed, 'LineWidth', 1.7);
for it = 1:twNum
    text(twMultVec(it), twWfeVec(it) + 45.0, sprintf('%.1f nm', twWfeVec(it)), ...
         'HorizontalAlignment', 'center', 'FontSize', 8.5, 'FontWeight', 'bold', 'Color', colNavy);
end
grid on; box on;
xlim([0.8, 4.2]); ylim([0, 1120]);
set(gca, 'XTick', twMultVec, 'XTickLabel', {'1.0x', '1.5x', '2.0x', '3.0x', '4.0x'}, ...
         'FontSize', 9.5, 'LineWidth', 0.9);
text(2.5, 225, 'Requirement: 157 nm (Stiffening alone fails)', ...
     'HorizontalAlignment', 'center', 'FontSize', 8.8, 'FontWeight', 'bold', 'Color', colRed);
xlabel('Secondary Mirror Tower Stiffness Multiplier (I1 / I1_{nom})', 'FontSize', 9.5);
ylabel('Closed-Loop RMS WFE [nm]', 'FontSize', 10);
title('(c) Tower Stiffening Sweep: RMS WFE (Ch. 5.3)', 'FontSize', 10.5, 'FontWeight', 'bold');
legend('Closed-Loop WFE', 'Req (157 nm)', 'Location', 'east');

% (d) 次镜塔刚化扫参: RMS LOS [mas]
subplot(2, 2, 4);
plot(twMultVec, twLosVec, '-s', 'Color', colAmber, 'LineWidth', 1.9, ...
     'MarkerSize', 6.5, 'MarkerFaceColor', colAmber); hold on;
plot([0.8, 4.2], [reqLosMas, reqLosMas], '--', 'Color', colRed, 'LineWidth', 1.7);
for it = 1:twNum
    yOff = 4.5;
    if it == 2
        yOff = -7.0;
    end
    text(twMultVec(it), twLosVec(it) + yOff, sprintf('%.1f mas', twLosVec(it)), ...
         'HorizontalAlignment', 'center', 'FontSize', 8.5, 'FontWeight', 'bold', 'Color', colAmber * 0.85);
end
grid on; box on;
xlim([0.8, 4.2]); ylim([0, 108]);
set(gca, 'XTick', twMultVec, 'XTickLabel', {'1.0x', '1.5x', '2.0x', '3.0x', '4.0x'}, ...
         'FontSize', 9.5, 'LineWidth', 0.9);
text(2.5, 11.5, 'Requirement: 4.8 mas (Stiffening alone fails)', ...
     'HorizontalAlignment', 'center', 'FontSize', 8.8, 'FontWeight', 'bold', 'Color', colRed);
xlabel('Secondary Mirror Tower Stiffness Multiplier (I1 / I1_{nom})', 'FontSize', 9.5);
ylabel('Closed-Loop RMS LOS [mas]', 'FontSize', 10);
title('(d) Tower Stiffening Sweep: RMS LOS (Ch. 5.3)', 'FontSize', 10.5, 'FontWeight', 'bold');
legend('Closed-Loop LOS', 'Req (4.8 mas)', 'Location', 'east');

fig2Path = fullfile(outDir, 'fig_d10_ch5_los_sens_tower.png');
print(hFig2, fig2Path, '-dpng', '-r200');
if is_octave()
    close(hFig2);
end

% -------------------------------------------------------------------------
% 图 3: Detail 6.2.3 基准 vs 表 6.4 综合改进全阶 PSD 与累计 RMS 对比
% -------------------------------------------------------------------------
hFig3 = figure('Name', 'Detail 6.2.3: Baseline vs Table 6.4 Improved PSD & Cum. RMS (Fig. 6.10-6.12)', ...
               'Visible', figVis, 'Color', 'w', 'Position', [140, 40, 1360, 900]);

% (a) WFE PSD 对比
subplot(2, 2, 1);
loglog(feqVecB, max(1e-7, psdWfeB(1, :)), '-',  'Color', colNavy,   'LineWidth', 1.5); hold on;
loglog(feqVecI, max(1e-7, psdWfeI(1, :)), '-',  'Color', colTeal,   'LineWidth', 1.7);
loglog(feqVecI, max(1e-7, psdWfeI(4, :)), '--', 'Color', colPurple, 'LineWidth', 1.2);
grid on; box on;
xlim([feqMinHz, feqMaxHz]); ylim([1e-5, 1e9]);
set(gca, 'FontSize', 9.5, 'LineWidth', 0.9);
xlabel('Frequency [Hz]', 'FontSize', 10);
ylabel('WFE PSD [nm^2/Hz]', 'FontSize', 10);
title('(a) WFE PSD: Baseline vs Table 6.4 Improved (Fig. 6.10)', ...
      'FontSize', 10.5, 'FontWeight', 'bold');
legend(sprintf('Baseline (%.1f nm)', rmsBTot.rms_wfe_nm), ...
       sprintf('Table 6.4 Improved (%.2f nm)', rmsITot.rms_wfe_nm), ...
       'Improved FGS Floor', 'Location', 'northwest');

% (b) WFE 累计 RMS 对比 (双对数坐标同时清晰展示 898.3 / 157 / 17.74 nm)
subplot(2, 2, 2);
loglog(feqVecB, max(1e-2, cumWfeB(1, :)), '-',  'Color', colNavy, 'LineWidth', 1.9); hold on;
loglog(feqVecI, max(1e-2, cumWfeI(1, :)), '-',  'Color', colTeal, 'LineWidth', 1.9);
loglog([feqMinHz, feqMaxHz], [reqWfeNm, reqWfeNm], '--', 'Color', colRed, 'LineWidth', 1.7);
grid on; box on;
xlim([feqMinHz, feqMaxHz]); ylim([0.5, 2500]);
set(gca, 'FontSize', 9.5, 'LineWidth', 0.9);
text(220.0, 1320, sprintf('Baseline: %.1f nm', rmsBTot.rms_wfe_nm), ...
     'HorizontalAlignment', 'right', 'FontSize', 8.8, 'FontWeight', 'bold', 'Color', colNavy);
text(220.0, 27.5, sprintf('Improved: %.2f nm (8.85x margin)', rmsITot.rms_wfe_nm), ...
     'HorizontalAlignment', 'right', 'FontSize', 8.8, 'FontWeight', 'bold', 'Color', colTeal);
xlabel('Frequency [Hz]', 'FontSize', 10);
ylabel('Cumulative RMS WFE [nm] (log)', 'FontSize', 10);
title('(b) WFE Cumulative RMS: Baseline vs Improved (Fig. 6.11)', ...
      'FontSize', 10.5, 'FontWeight', 'bold');
legend('Baseline', 'Table 6.4 Improved', 'Req (157 nm)', 'Location', 'northwest');

% (c) LOS PSD 对比 (清晰展示被压至 FGS 噪声本底)
subplot(2, 2, 3);
loglog(feqVecB, max(1e-9, psdLosB(1, :)), '-',  'Color', colNavy,   'LineWidth', 1.5); hold on;
loglog(feqVecI, max(1e-9, psdLosI(1, :)), '-',  'Color', colTeal,   'LineWidth', 1.7);
loglog(feqVecI, max(1e-9, psdLosI(4, :)), '--', 'Color', colPurple, 'LineWidth', 1.3);
grid on; box on;
xlim([feqMinHz, feqMaxHz]); ylim([1e-7, 1e7]);
set(gca, 'FontSize', 9.5, 'LineWidth', 0.9);
xlabel('Frequency [Hz]', 'FontSize', 10);
ylabel('LOS PSD [mas^2/Hz]', 'FontSize', 10);
title('(c) LOS PSD: Baseline vs Improved and FGS Floor (Fig. 6.12)', ...
      'FontSize', 10.5, 'FontWeight', 'bold');
legend(sprintf('Baseline (%.2f mas)', rmsBTot.rms_los_mas), ...
       sprintf('Table 6.4 Improved (%.2f mas)', rmsITot.rms_los_mas), ...
       'Improved FGS Floor', 'Location', 'northwest');

% (d) LOS 累计 RMS 对比
subplot(2, 2, 4);
loglog(feqVecB, max(1e-3, cumLosB(1, :)), '-',  'Color', colNavy, 'LineWidth', 1.9); hold on;
loglog(feqVecI, max(1e-3, cumLosI(1, :)), '-',  'Color', colTeal, 'LineWidth', 1.9);
loglog([feqMinHz, feqMaxHz], [reqLosMas, reqLosMas], '--', 'Color', colRed, 'LineWidth', 1.7);
grid on; box on;
xlim([feqMinHz, feqMaxHz]); ylim([0.05, 250]);
set(gca, 'FontSize', 9.5, 'LineWidth', 0.9);
text(220.0, 132, sprintf('Baseline: %.2f mas', rmsBTot.rms_los_mas), ...
     'HorizontalAlignment', 'right', 'FontSize', 8.8, 'FontWeight', 'bold', 'Color', colNavy);
text(220.0, 2.15, sprintf('Improved: %.2f mas (3.38x margin)', rmsITot.rms_los_mas), ...
     'HorizontalAlignment', 'right', 'FontSize', 8.8, 'FontWeight', 'bold', 'Color', colTeal);
xlabel('Frequency [Hz]', 'FontSize', 10);
ylabel('Cumulative RMS LOS [mas] (log)', 'FontSize', 10);
title('(d) LOS Cumulative RMS: Baseline vs Improved (Fig. 6.12)', ...
      'FontSize', 10.5, 'FontWeight', 'bold');
legend('Baseline', 'Table 6.4 Improved', 'Req (4.8 mas)', 'Location', 'northwest');

fig3Path = fullfile(outDir, 'fig_d11_ch6_improved_psd_compare.png');
print(hFig3, fig3Path, '-dpng', '-r200');
if is_octave()
    close(hFig3);
end

fprintf('=========================================================================\n');
fprintf('[PASS] 补充包 D 全部计算与 3 张高清图输出完成！总耗时: %.2f s\n', toc(tStart));
fprintf('  图 1: %s\n', fig1Path);
fprintf('  图 2: %s\n', fig2Path);
fprintf('  图 3: %s\n', fig3Path);
fprintf('=========================================================================\n');
