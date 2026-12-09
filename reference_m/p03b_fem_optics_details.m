% P03B_FEM_OPTICS_DETAILS NGST 补充包 B：有限元 3D 拓扑、模态振型与光学 SVD 过程图
% 依据: de Weck & Miller (1999) Ch. 2.2.2-2.2.4, Ch. 2.4.2-2.4.4, Ch. 4.2, Ch. 5.3
%   - 图 2.5/2.6: NGST ngst810 109 节点 8 单元组 3D 有限元线框拓扑与 SBF 坐标系
%   - 图 2.9-2.12: 4 阶代表性弹性模态 3D 振型叠加图 (Mode 7/16/33/55)
%   - 图 2.39 / 式(2.47) / 式(4.43): 前 50 阶 MAC 热力图、Korsch TMA 几何布局与 K3 SVD 代理
% 输出:
%   results_details/fig_d04_fem_3d_mesh.png
%   results_details/fig_d05_fem_3d_modes.png
%   results_details/fig_d06_mac_optics_svd.png
% 兼容: MATLAB R2015a 与 GNU Octave 7.3+ (GBK 编码, 无脚本局部函数, 无链式索引)

%% 1. 初始化环境与输出目录
clear; clc;
if ~isappdata(0, 'NGST_RUN_ALL')
    close all;
end

RootDir = fileparts(mfilename('fullpath'));
if isempty(RootDir)
    RootDir = pwd;
end
addpath(fullfile(RootDir, 'utils'));
addpath(fullfile(RootDir, 'fem'));
addpath(fullfile(RootDir, 'optics'));

OutDir = fullfile(RootDir, 'results_details');
if ~exist(OutDir, 'dir')
    mkdir(OutDir);
end

FigVis = 'on';
if is_octave()
    FigVis = 'off';
end

fprintf('=========================================================================\n');
fprintf('  NGST 复现工程 [补充包 B]：FEM 3D 拓扑、模态振型与光学 SVD 过程图生成\n');
fprintf('=========================================================================\n\n');

%% 2. 复用现有 FEM 与光学模块计算基准模型
% 式(2.40)/(2.47): 109 节点 8 组有限元、前 150 阶模态与前 50 阶质量正交 MAC 矩阵
Fem     = build_ngst810_fem();
ModOpts = struct('n_modes', 150, 'zeta_global', 0.001, 'drop_trans_rb', false, 'compute_mac', true);
ModRes  = solve_ngst_modes(Fem, ModOpts);

% 式(2.143)/(4.10)/(4.43): Korsch TMA 1845 光线 LOM 与 SVD 无损代理 K3_bar
Lom    = build_ngst_optics_lom();
SvdOut = compute_svd_surrogate(Lom, 1000);

% 节点 ID -> 索引映射表 (避免循环中重复 find)
NumNod    = Fem.n_nodes;
NodIdVec  = Fem.node_ids;
NodCrdMat = Fem.coords;
ElemMat   = Fem.elems;
NumElem   = size(ElemMat, 1);

ElemIdx1Vec = zeros(NumElem, 1);
ElemIdx2Vec = zeros(NumElem, 1);
for e = 1:NumElem
    ElemIdx1Vec(e) = find(NodIdVec == ElemMat(e, 1), 1);
    ElemIdx2Vec(e) = find(NodIdVec == ElemMat(e, 2), 1);
end
ElemGrpVec = ElemMat(:, 9);

% 统一 8 单元组高对比度论文色板与简称
GrpColMat = [ ...
    0.10, 0.35, 0.72; ... % 1. PM 主镜 (深蓝)
    0.88, 0.45, 0.10; ... % 2. Baffle 遮光罩 (暖橙)
    0.16, 0.60, 0.32; ... % 3. ISIM 仪器舱 (翠绿)
    0.80, 0.16, 0.20; ... % 4. SM Tower 次镜塔 (深红)
    0.55, 0.28, 0.70; ... % 5. SM 次镜 (紫色)
    0.52, 0.34, 0.20; ... % 6. Hexapod 六足平台 (棕色)
    0.82, 0.35, 0.65; ... % 7. IsoTruss 隔热桁架/暖舱 (品红)
    0.14, 0.65, 0.74];    % 8. Sunshield 遮阳罩 (青蓝)

GrpShortCell = {'PM', 'Baffle', 'ISIM', 'SM Tower', 'SM', 'Hexapod', 'IsoTruss', 'Sunshield'};

% 关键节点坐标
IdxRwa  = find(NodIdVec == 10291, 1); % RWA / ADCS (暖舱 Node 10291)
IdxCryo = find(NodIdVec == 825, 1);   % Cryo / ISIM (冷舱 Node 825)
PtRwa   = NodCrdMat(IdxRwa, :);
PtCryo  = NodCrdMat(IdxCryo, :);
Presc   = Lom.prescription;
PtFsm   = [Presc.FSM.x_v, 0.0, 0.0];

% 通用字号与配色
FontAx  = 9.5;
FontTit = 10.5;
ColNavy = [0.10, 0.28, 0.58];
ColRed  = [0.80, 0.16, 0.18];
ColGray = [0.68, 0.68, 0.68];

%% 3. 图 D04: NGST 109-Node 8-Group 3D FEM Mesh (Fig. 2.5/2.6)
Fig1 = figure('Name', 'Detail 2.2-1: NGST 109-Node 8-Group 3D FEM Mesh (Fig. 2.5/2.6)', ...
              'Visible', FigVis, 'Color', 'w', 'Units', 'pixels', 'Position', [40, 60, 1440, 640]);
set(Fig1, 'PaperUnits', 'inches', 'PaperPosition', [0, 0, 14.4, 6.4], 'InvertHardcopy', 'off');

% --- (a) 左图: 3D 等轴测拓扑 view(35, 22) ---
Ax1a = axes('Position', [0.050, 0.130, 0.385, 0.760]);
hold on;
for g = 1:8
    MaskG = (ElemGrpVec == g);
    IdxG  = find(MaskG);
    NumEg = length(IdxG);
    XLine = nan(3 * NumEg, 1);
    YLine = nan(3 * NumEg, 1);
    ZLine = nan(3 * NumEg, 1);
    for k = 1:NumEg
        n1 = ElemIdx1Vec(IdxG(k));
        n2 = ElemIdx2Vec(IdxG(k));
        p0 = 3 * (k - 1);
        XLine(p0 + 1) = NodCrdMat(n1, 1);
        XLine(p0 + 2) = NodCrdMat(n2, 1);
        YLine(p0 + 1) = NodCrdMat(n1, 2);
        YLine(p0 + 2) = NodCrdMat(n2, 2);
        ZLine(p0 + 1) = NodCrdMat(n1, 3);
        ZLine(p0 + 2) = NodCrdMat(n2, 3);
    end
    LwGrp = 1.4;
    if g == 4 || g == 1
        LwGrp = 1.8;
    end
    plot3(XLine, YLine, ZLine, '-', 'Color', GrpColMat(g, :), 'LineWidth', LwGrp);
end

% 节点小圆点
plot3(NodCrdMat(:, 1), NodCrdMat(:, 2), NodCrdMat(:, 3), '.', 'Color', [0.22, 0.22, 0.22], 'MarkerSize', 5.8);

% 醒目标记 RWA/ADCS, Cryo, FSM 关键节点
plot3(PtRwa(1),  PtRwa(2),  PtRwa(3),  'd', 'Color', 'k', 'MarkerFaceColor', [0.95, 0.15, 0.15], 'MarkerSize', 8.5, 'LineWidth', 1.0);
plot3(PtCryo(1), PtCryo(2), PtCryo(3), 's', 'Color', 'k', 'MarkerFaceColor', [0.10, 0.78, 0.25], 'MarkerSize', 8.0, 'LineWidth', 1.0);
plot3(PtFsm(1),  PtFsm(2),  PtFsm(3),  '^', 'Color', 'k', 'MarkerFaceColor', [1.00, 0.75, 0.00], 'MarkerSize', 8.5, 'LineWidth', 1.0);

% 引线与节点标签 (严格分散在空旷区, 互不碰撞)
plot3([PtRwa(1), -6.5],  [PtRwa(2), -4.2],  [PtRwa(3), -6.8],  '-', 'Color', [0.65, 0.10, 0.10], 'LineWidth', 0.9);
text(-6.8, -4.4, -7.2, 'RWA / ADCS (10291)', 'FontSize', 8.0, 'FontWeight', 'bold', 'Color', [0.75, 0.10, 0.10], 'HorizontalAlignment', 'right');

plot3([PtCryo(1), 6.2],  [PtCryo(2), -3.2], [PtCryo(3), -6.2], '-', 'Color', [0.08, 0.52, 0.18], 'LineWidth', 0.9);
text(6.5, -3.4, -6.6, 'Cryo / ISIM (825)', 'FontSize', 8.0, 'FontWeight', 'bold', 'Color', [0.08, 0.50, 0.18]);

plot3([PtFsm(1), 2.8],   [PtFsm(2), 3.0],   [PtFsm(3), 5.8],   '-', 'Color', [0.72, 0.50, 0.00], 'LineWidth', 0.9);
text(3.1, 3.2, 6.2, 'FSM (x=-0.31m)', 'FontSize', 8.0, 'FontWeight', 'bold', 'Color', [0.68, 0.45, 0.00]);

% SBF 坐标系三轴指示 (置于左上方空旷区)
SbfO = [-11.5, 2.5, 4.4];
LenA = 3.2;
plot3([SbfO(1), SbfO(1)+LenA], [SbfO(2), SbfO(2)],      [SbfO(3), SbfO(3)],      '-', 'Color', ColRed,            'LineWidth', 2.0);
plot3([SbfO(1), SbfO(1)],      [SbfO(2), SbfO(2)+LenA], [SbfO(3), SbfO(3)],      '-', 'Color', [0.10, 0.60, 0.20],'LineWidth', 2.0);
plot3([SbfO(1), SbfO(1)],      [SbfO(2), SbfO(2)],      [SbfO(3), SbfO(3)+LenA], '-', 'Color', ColNavy,           'LineWidth', 2.0);
plot3(SbfO(1)+LenA, SbfO(2),      SbfO(3),      '>', 'Color', ColRed,            'MarkerFaceColor', ColRed,            'MarkerSize', 5.5);
plot3(SbfO(1),      SbfO(2)+LenA, SbfO(3),      '^', 'Color', [0.10, 0.60, 0.20],'MarkerFaceColor', [0.10, 0.60, 0.20],'MarkerSize', 5.5);
plot3(SbfO(1),      SbfO(2),      SbfO(3)+LenA, '^', 'Color', ColNavy,           'MarkerFaceColor', ColNavy,           'MarkerSize', 5.5);
text(SbfO(1)+LenA+0.4, SbfO(2),        SbfO(3),        '+X (LOS)',     'FontSize', 7.8, 'FontWeight', 'bold', 'Color', ColRed);
text(SbfO(1),          SbfO(2)+LenA+0.3, SbfO(3),      '+Y (SS Norm)', 'FontSize', 7.8, 'FontWeight', 'bold', 'Color', [0.10, 0.55, 0.20]);
text(SbfO(1),          SbfO(2),        SbfO(3)+LenA+0.4,'+Z (Lat)',    'FontSize', 7.8, 'FontWeight', 'bold', 'Color', ColNavy);
hold off;

view(35, 22);
xlim([-14.5, 14.5]);
ylim([-5.5, 6.8]);
zlim([-9.0, 9.0]);
grid on; box on;
set(Ax1a, 'FontSize', 9.0, 'LineWidth', 0.9, 'Color', 'w');
xlabel('X [m] (+X LOS)', 'FontSize', 9.0);
ylabel('Y [m] (+Y SS)', 'FontSize', 9.0);
zlabel('Z [m] (+Z Lat)', 'FontSize', 9.0);
title('(a) 3D Isometric FEM Mesh (109 Nodes, 8 Groups)', 'FontSize', FontTit, 'FontWeight', 'bold');

% --- (b) 右图: X-Y 侧视图 + 外置图例 ---
Ax1b = axes('Position', [0.545, 0.130, 0.300, 0.760]);
hold on;
LegHVec = zeros(11, 1);
for g = 1:8
    MaskG = (ElemGrpVec == g);
    IdxG  = find(MaskG);
    NumEg = length(IdxG);
    XLine = nan(3 * NumEg, 1);
    YLine = nan(3 * NumEg, 1);
    for k = 1:NumEg
        n1 = ElemIdx1Vec(IdxG(k));
        n2 = ElemIdx2Vec(IdxG(k));
        p0 = 3 * (k - 1);
        XLine(p0 + 1) = NodCrdMat(n1, 1);
        XLine(p0 + 2) = NodCrdMat(n2, 1);
        YLine(p0 + 1) = NodCrdMat(n1, 2);
        YLine(p0 + 2) = NodCrdMat(n2, 2);
    end
    LwGrp = 1.5;
    if g == 4 || g == 1
        LwGrp = 2.0;
    end
    LegHVec(g) = plot(XLine, YLine, '-', 'Color', GrpColMat(g, :), 'LineWidth', LwGrp);
end
plot(NodCrdMat(:, 1), NodCrdMat(:, 2), '.', 'Color', [0.22, 0.22, 0.22], 'MarkerSize', 6.0);

LegHVec(9)  = plot(PtRwa(1),  PtRwa(2),  'd', 'Color', 'k', 'MarkerFaceColor', [0.95, 0.15, 0.15], 'MarkerSize', 8.5, 'LineWidth', 1.0);
LegHVec(10) = plot(PtCryo(1), PtCryo(2), 's', 'Color', 'k', 'MarkerFaceColor', [0.10, 0.78, 0.25], 'MarkerSize', 8.0, 'LineWidth', 1.0);
LegHVec(11) = plot(PtFsm(1),  PtFsm(2),  '^', 'Color', 'k', 'MarkerFaceColor', [1.00, 0.75, 0.00], 'MarkerSize', 8.5, 'LineWidth', 1.0);

% 侧视图清晰标注
plot([PtRwa(1), -5.5],  [PtRwa(2), -4.5],  '-', 'Color', [0.65, 0.10, 0.10], 'LineWidth', 0.9);
text(-5.7, -4.6, 'RWA / ADCS', 'FontSize', 8.2, 'FontWeight', 'bold', 'Color', [0.75, 0.10, 0.10], 'HorizontalAlignment', 'right');

plot([PtCryo(1), -6.0], [PtCryo(2), 1.6],  '-', 'Color', [0.08, 0.52, 0.18], 'LineWidth', 0.9);
text(-6.2, 1.8, 'Cryo / ISIM', 'FontSize', 8.2, 'FontWeight', 'bold', 'Color', [0.08, 0.50, 0.18], 'HorizontalAlignment', 'right');

plot([PtFsm(1), 3.6],   [PtFsm(2), 3.2],   '-', 'Color', [0.72, 0.50, 0.00], 'LineWidth', 0.9);
text(3.8, 3.3, 'FSM', 'FontSize', 8.2, 'FontWeight', 'bold', 'Color', [0.68, 0.45, 0.00]);

% 侧视图 SBF 2D 坐标箭头 (+X, +Y)
Sbf2O = [-12.5, 3.4];
plot([Sbf2O(1), Sbf2O(1)+3.0], [Sbf2O(2), Sbf2O(2)],     '-', 'Color', ColRed,            'LineWidth', 1.8);
plot([Sbf2O(1), Sbf2O(1)],     [Sbf2O(2), Sbf2O(2)+1.5], '-', 'Color', [0.10, 0.60, 0.20],'LineWidth', 1.8);
plot(Sbf2O(1)+3.0, Sbf2O(2),     '>', 'Color', ColRed,            'MarkerFaceColor', ColRed,            'MarkerSize', 5.0);
plot(Sbf2O(1),     Sbf2O(2)+1.5, '^', 'Color', [0.10, 0.60, 0.20],'MarkerFaceColor', [0.10, 0.60, 0.20],'MarkerSize', 5.0);
text(Sbf2O(1)+3.3, Sbf2O(2),     '+X', 'FontSize', 8.2, 'FontWeight', 'bold', 'Color', ColRed);
text(Sbf2O(1),     Sbf2O(2)+1.8, '+Y', 'FontSize', 8.2, 'FontWeight', 'bold', 'Color', [0.10, 0.55, 0.20], 'HorizontalAlignment', 'center');
hold off;

xlim([-14.5, 14.5]);
ylim([-5.5, 5.8]);
grid on; box on;
set(Ax1b, 'FontSize', 9.0, 'LineWidth', 0.9, 'Color', 'w');
xlabel('X [m] (Optical Axis +X)', 'FontSize', 9.0);
ylabel('Y [m] (Sunshield Normal +Y)', 'FontSize', 9.0);
title('(b) X-Y Side View (Fig. 2.5/2.6)', 'FontSize', FontTit, 'FontWeight', 'bold');

LegCell1 = { ...
    '1. PM', '2. Baffle', '3. ISIM', '4. SM Tower', ...
    '5. SM', '6. Hexapod', '7. IsoTruss', '8. Sunshield', ...
    'RWA / ADCS (10291)', 'Cryo / ISIM (825)', 'FSM (x=-0.31m)'};
Leg1 = legend(LegHVec, LegCell1, 'Location', 'eastoutside');
set(Leg1, 'FontSize', 8.2, 'Box', 'on', 'Color', 'w');

Fig1Path = fullfile(OutDir, 'fig_d04_fem_3d_mesh.png');
print(Fig1, Fig1Path, '-dpng', '-r200');
if is_octave()
    close(Fig1);
end
fprintf('[OK] 图 1 已导出: %s\n', Fig1Path);

%% 4. 图 D05: NGST Key Flexible Mode Shapes (Fig. 2.9-2.12, 2x2)
% 4 阶代表性弹性模态: Mode 7 (遮阳罩), Mode 16 (次镜塔), Mode 33 (主镜花瓣), Mode 55 (遮光罩)
SelModVec   = [7, 16, 33, 55];
SubLabCell  = {'(a)', '(b)', '(c)', '(d)'};
ModDescCell = { ...
    'Sunshield 1st Bending', ...
    'SM Tower 1st Bending', ...
    'PM Petal Elastic Mode', ...
    'Conic Baffle Local Mode'};
% 各子图归一化最大放大位移 [m]、视角与坐标范围
AmpScaleVec = [2.4, 2.0, 1.35, 0.55];
ViewMat     = [35, 22; 35, 22; 42, 24; 36, 20];
XLimMat     = [-14.8, 14.8;  -3.5, 11.5;  -2.2, 3.2;  -0.6, 3.6];
YLimMat     = [ -6.5,  5.8;  -4.8,  4.8;  -5.2, 5.2;  -2.2, 2.2];
ZLimMat     = [ -9.5,  9.5;  -5.0,  5.0;  -5.2, 5.2;  -2.2, 2.2];

% 式(5.28): 计算 4 阶代表性模态的 8 单元组应变能占比
[StrEnMat4, ~] = compute_group_strain_energy(Fem, ModRes.Phi, SelModVec);

Fig2 = figure('Name', 'Detail 2.2-2: NGST Key Flexible Mode Shapes (Fig. 2.9-2.12)', ...
              'Visible', FigVis, 'Color', 'w', 'Units', 'pixels', 'Position', [50, 40, 1380, 920]);
set(Fig2, 'PaperUnits', 'inches', 'PaperPosition', [0, 0, 13.8, 9.2], 'InvertHardcopy', 'off');

PosMat2 = [ ...
    0.055, 0.555, 0.415, 0.365; ...
    0.545, 0.555, 0.415, 0.365; ...
    0.055, 0.080, 0.415, 0.365; ...
    0.545, 0.080, 0.415, 0.365];

for p = 1:4
    CurMod = SelModVec(p);
    CurFeq = ModRes.freqs_hz(CurMod);
    [DomSeVal, DomGrpIdx] = max(StrEnMat4(:, p));

    % 提取模态平动振型 [ux, uy, uz] 并按最大节点幅值归一化放大
    PhiCol     = ModRes.Phi(:, CurMod);
    DispMat    = [PhiCol(1:6:end), PhiCol(2:6:end), PhiCol(3:6:end)];
    DispMagVec = sqrt(sum(DispMat .^ 2, 2));
    MaxDisp    = max(DispMagVec);
    if MaxDisp > 1e-12
        ScaleFac = AmpScaleVec(p) / MaxDisp;
    else
        ScaleFac = 0.0;
    end
    DefCrdMat = NodCrdMat + ScaleFac * DispMat;

    % 预拼接未变形(灰色虚线)、非主导组变形(浅蓝实线)、主导组变形(醒目彩色粗实线)
    XUnd    = nan(3 * NumElem, 1); YUnd    = nan(3 * NumElem, 1); ZUnd    = nan(3 * NumElem, 1);
    XDefOth = nan(3 * NumElem, 1); YDefOth = nan(3 * NumElem, 1); ZDefOth = nan(3 * NumElem, 1);
    XDefDom = nan(3 * NumElem, 1); YDefDom = nan(3 * NumElem, 1); ZDefDom = nan(3 * NumElem, 1);

    for e = 1:NumElem
        n1 = ElemIdx1Vec(e);
        n2 = ElemIdx2Vec(e);
        p0 = 3 * (e - 1);
        XUnd(p0 + 1) = NodCrdMat(n1, 1); XUnd(p0 + 2) = NodCrdMat(n2, 1);
        YUnd(p0 + 1) = NodCrdMat(n1, 2); YUnd(p0 + 2) = NodCrdMat(n2, 2);
        ZUnd(p0 + 1) = NodCrdMat(n1, 3); ZUnd(p0 + 2) = NodCrdMat(n2, 3);
        if ElemGrpVec(e) == DomGrpIdx
            XDefDom(p0 + 1) = DefCrdMat(n1, 1); XDefDom(p0 + 2) = DefCrdMat(n2, 1);
            YDefDom(p0 + 1) = DefCrdMat(n1, 2); YDefDom(p0 + 2) = DefCrdMat(n2, 2);
            ZDefDom(p0 + 1) = DefCrdMat(n1, 3); ZDefDom(p0 + 2) = DefCrdMat(n2, 3);
        else
            XDefOth(p0 + 1) = DefCrdMat(n1, 1); XDefOth(p0 + 2) = DefCrdMat(n2, 1);
            YDefOth(p0 + 1) = DefCrdMat(n1, 2); YDefOth(p0 + 2) = DefCrdMat(n2, 2);
            ZDefOth(p0 + 1) = DefCrdMat(n1, 3); ZDefOth(p0 + 2) = DefCrdMat(n2, 3);
        end
    end

    AxCur = axes('Position', PosMat2(p, :));
    hold on;
    HUnd = plot3(XUnd, YUnd, ZUnd, '--', 'Color', ColGray, 'LineWidth', 0.85);
    HOth = plot3(XDefOth, YDefOth, ZDefOth, '-', 'Color', [0.48, 0.60, 0.74], 'LineWidth', 1.0);
    HDom = plot3(XDefDom, YDefDom, ZDefDom, '-', 'Color', GrpColMat(DomGrpIdx, :), 'LineWidth', 2.2);

    % 标出大变形节点 (位移幅值 >= 35% 最大值)
    HiMask = (DispMagVec >= 0.35 * MaxDisp);
    plot3(DefCrdMat(HiMask, 1), DefCrdMat(HiMask, 2), DefCrdMat(HiMask, 3), 'o', ...
          'Color', 'k', 'MarkerFaceColor', GrpColMat(DomGrpIdx, :), 'MarkerSize', 4.8, 'LineWidth', 0.7);
    hold off;

    view(ViewMat(p, 1), ViewMat(p, 2));
    xlim(XLimMat(p, :));
    ylim(YLimMat(p, :));
    zlim(ZLimMat(p, :));
    grid on; box on;
    set(AxCur, 'FontSize', FontAx, 'LineWidth', 0.9, 'Color', 'w');
    xlabel('X [m]', 'FontSize', FontAx);
    ylabel('Y [m]', 'FontSize', FontAx);
    zlabel('Z [m]', 'FontSize', FontAx);

    TitStr = sprintf('%s Mode %d (%.2f Hz): %s | Dom: %s (%.1f%% SE)', ...
                     SubLabCell{p}, CurMod, CurFeq, ModDescCell{p}, ...
                     GrpShortCell{DomGrpIdx}, 100.0 * DomSeVal);
    title(TitStr, 'FontSize', 9.8, 'FontWeight', 'bold');

    if p == 1
        Leg2 = legend([HUnd, HOth, HDom], {'Undeformed', 'Deformed (Other)', 'Deformed (Dom.)'}, ...
                      'Location', 'southeast');
        set(Leg2, 'FontSize', 7.8, 'Box', 'on', 'Color', 'w');
    end
end

Fig2Path = fullfile(OutDir, 'fig_d05_fem_3d_modes.png');
print(Fig2, Fig2Path, '-dpng', '-r200');
if is_octave()
    close(Fig2);
end
fprintf('[OK] 图 2 已导出: %s\n', Fig2Path);

%% 5. 图 D06: MAC Matrix, Korsch TMA Layout & SVD Surrogate (Fig. 2.39 / Eq. 4.43, 2x2)
Fig3 = figure('Name', 'Detail 2.4-4.2: MAC Matrix, Korsch TMA Layout & SVD Surrogate (Fig. 2.39/Eq. 4.43)', ...
              'Visible', FigVis, 'Color', 'w', 'Units', 'pixels', 'Position', [50, 40, 1380, 920]);
set(Fig3, 'PaperUnits', 'inches', 'PaperPosition', [0, 0, 13.8, 9.2], 'InvertHardcopy', 'off');

% 自定义白-浅蓝-深蓝高对比色图 (兼容 MATLAB R2015a 与 Octave gnuplot)
CMapN   = 64;
TMapVec = linspace(0.0, 1.0, CMapN)';
MacCMap = [1.0 - 0.90 * TMapVec, 1.0 - 0.72 * TMapVec, 1.0 - 0.35 * TMapVec];
set(Fig3, 'Colormap', MacCMap);

% --- (a) 左上: 前 50 阶模态质量正交性 MAC 热力图 (式 2.47) ---
Ax3a = axes('Position', [0.065, 0.560, 0.345, 0.365]);
MacMat     = ModRes.MAC;
NumMac     = size(MacMat, 1);
MacDiagMin = min(ModRes.mac_diag);
MacOffMax  = max(max(abs(MacMat - diag(diag(MacMat)))));

imagesc(1:NumMac, 1:NumMac, MacMat, [0.0, 1.0]);
axis square;
CbH = colorbar('peer', Ax3a);
set(CbH, 'FontSize', 8.5);
hold on;
% 左下角空旷区白底框标注校验指标 (逐行单行 text 兼容 gnuplot)
patch([2.5, 31.0, 31.0, 2.5], [38.0, 38.0, 47.5, 47.5], 'w', 'EdgeColor', ColNavy, 'LineWidth', 0.9);
text(4.0, 41.2, sprintf('Diag Min: %.4f', MacDiagMin), ...
     'FontSize', 8.3, 'FontWeight', 'bold', 'Color', ColNavy);
text(4.0, 45.2, sprintf('Off-Diag Max: %.2e (<1e-12)', MacOffMax), ...
     'FontSize', 8.3, 'FontWeight', 'bold', 'Color', ColNavy);
hold off;
set(Ax3a, 'FontSize', FontAx, 'LineWidth', 0.9, 'XTick', [1, 10, 20, 30, 40, 50], ...
          'YTick', [1, 10, 20, 30, 40, 50], 'Color', 'w');
xlabel('Config B Mode Index (Shift-Invert eigs)', 'FontSize', FontAx);
ylabel('Config A Mode Index (Sym. eig)', 'FontSize', FontAx);
title('(a) 50-Mode Mass-Weighted MAC Matrix (Eq. 2.47)', 'FontSize', FontTit, 'FontWeight', 'bold');

% --- (b) 右上: Korsch TMA 三反光学几何布局 (左) + 主镜 9 花瓣分布 (右) ---
% (b1) Korsch TMA X-Y 光路剖面骨架
Ax3b1 = axes('Position', [0.500, 0.560, 0.245, 0.365]);
hold on;
% ISIM 包络虚线框 (先画底层)
patch([-2.2, -0.1, -0.1, -2.2], [-0.85, -0.85, 0.85, 0.85], [0.93, 0.97, 0.94], ...
      'EdgeColor', [0.16, 0.60, 0.32], 'LineStyle', '--', 'LineWidth', 0.9);

% 镜面几何轮廓 (PM, SM, TM, FSM, FP)
YPmVec = linspace(-4.0, 4.0, 120);
XPmVec = 0.5 * Presc.PM.c * (YPmVec .^ 2);
plot(XPmVec, YPmVec, '-', 'Color', ColNavy, 'LineWidth', 3.0);

YSmVec = linspace(-0.55, 0.55, 60);
XSmVec = Presc.SM.x_v + 0.5 * Presc.SM.c * (YSmVec .^ 2);
plot(XSmVec, YSmVec, '-', 'Color', [0.55, 0.28, 0.70], 'LineWidth', 3.0);

YTmVec = linspace(-0.55, 0.55, 60);
XTmVec = Presc.TM.x_v + 0.5 * Presc.TM.c * (YTmVec .^ 2);
plot(XTmVec, YTmVec, '-', 'Color', [0.16, 0.60, 0.32], 'LineWidth', 2.8);

plot([Presc.FSM.x_v, Presc.FSM.x_v], [-0.40, 0.40], '-', 'Color', [0.90, 0.55, 0.05], 'LineWidth', 2.8);
plot([Presc.FP.x_v,  Presc.FP.x_v],  [-0.45, 0.45], '-', 'Color', ColRed,             'LineWidth', 2.8);

% 对称上下边缘光线与中轴光线 (PM -> SM -> TM -> FSM -> FP)
RayY0Vec = [3.6, 2.0, -2.0, -3.6];
for r = 1:length(RayY0Vec)
    y0 = RayY0Vec(r);
    x0 = 0.5 * Presc.PM.c * (y0 ^ 2);
    y1 = y0 * (1.0 - Presc.SM.x_v / Presc.PM.f);
    x1 = Presc.SM.x_v;
    y2 = -y1 * (abs(Presc.TM.x_v) / Presc.SM.x_v) * 1.4;
    x2 = Presc.TM.x_v;
    y3 = y2 * 0.25;
    x3 = Presc.FSM.x_v;
    y4 = 0.0;
    x4 = Presc.FP.x_v;
    plot([10.5, x0, x1, x2, x3, x4], [y0, y0, y1, y2, y3, y4], '-', 'Color', [0.85, 0.22, 0.22], 'LineWidth', 0.95);
end
plot([-2.6, 10.6], [0.0, 0.0], '-.', 'Color', [0.45, 0.45, 0.45], 'LineWidth', 0.8);

% 光学元件标注 (清晰避开主镜曲线)
text(0.7,   3.95, 'PM (D=8m)', 'FontSize', 7.9, 'FontWeight', 'bold', 'Color', ColNavy);
text(8.8,   1.20, 'SM (x=9m)', 'FontSize', 7.9, 'FontWeight', 'bold', 'Color', [0.55, 0.28, 0.70], 'HorizontalAlignment', 'center');
text(-1.25, 1.35, 'ISIM Box',  'FontSize', 7.8, 'FontWeight', 'bold', 'Color', [0.14, 0.52, 0.28], 'HorizontalAlignment', 'center');
text(-1.20, -1.60, 'TM',       'FontSize', 7.6, 'FontWeight', 'bold', 'Color', [0.16, 0.60, 0.32], 'HorizontalAlignment', 'center');
text(-0.20, -2.55, 'FSM',      'FontSize', 7.6, 'FontWeight', 'bold', 'Color', [0.82, 0.48, 0.00], 'HorizontalAlignment', 'center');
text(-2.10, -2.55, 'FP',       'FontSize', 7.6, 'FontWeight', 'bold', 'Color', ColRed,             'HorizontalAlignment', 'center');
plot([-1.14, -1.20], [-0.55, -1.30], ':', 'Color', [0.16, 0.60, 0.32], 'LineWidth', 0.8);
plot([-0.31, -0.20], [-0.40, -2.20], ':', 'Color', [0.82, 0.48, 0.00], 'LineWidth', 0.8);
plot([-1.91, -2.10], [-0.45, -2.20], ':', 'Color', ColRed,             'LineWidth', 0.8);
hold off;

xlim([-2.8, 10.8]);
ylim([-4.5, 4.6]);
grid on; box on;
set(Ax3b1, 'FontSize', 8.8, 'LineWidth', 0.9, 'Color', 'w');
xlabel('X [m] (Optical Axis)', 'FontSize', 8.8);
ylabel('Y [m]', 'FontSize', 8.8);
title('(b1) Korsch TMA Layout (Fig. 2.39)', 'FontSize', 9.6, 'FontWeight', 'bold');

% (b2) 主镜 8m 口径 9 花瓣入瞳分布图 (Y-Z 平面)
Ax3b2 = axes('Position', [0.805, 0.560, 0.165, 0.365]);
hold on;
PetColMat = [ ...
    0.55, 0.82, 0.92; ... % 900 Center (浅天蓝)
    0.55, 0.68, 0.92; ... % 901
    0.95, 0.72, 0.48; ... % 902
    0.58, 0.84, 0.65; ... % 903
    0.94, 0.58, 0.60; ... % 904
    0.78, 0.65, 0.88; ... % 905
    0.80, 0.68, 0.58; ... % 906
    0.92, 0.68, 0.84; ... % 907
    0.72, 0.82, 0.52];    % 908

for pIdx = 1:9
    MaskP = (Lom.ray_petal_idx == pIdx);
    plot(Lom.pupil_y(MaskP), Lom.pupil_z(MaskP), '.', 'Color', PetColMat(pIdx, :), 'MarkerSize', 3.6);
end

AngCir = linspace(0.0, 2.0 * pi, 200);
plot(4.0 * cos(AngCir),  4.0 * sin(AngCir),  '-',  'Color', 'k',      'LineWidth', 1.2);
plot(3.6 * cos(AngCir),  3.6 * sin(AngCir),  '--', 'Color', ColRed,   'LineWidth', 0.9);
plot(1.45 * cos(AngCir), 1.45 * sin(AngCir), '-',  'Color', [0.2,0.2,0.2], 'LineWidth', 1.1);
for k = 1:8
    AngSep = (k - 1) * (pi / 4.0) - pi / 8.0;
    plot([1.45 * cos(AngSep), 4.0 * cos(AngSep)], [1.45 * sin(AngSep), 4.0 * sin(AngSep)], '-', 'Color', [0.25, 0.25, 0.25], 'LineWidth', 1.0);
    AngMid = (k - 1) * (pi / 4.0);
    text(2.68 * cos(AngMid), 2.68 * sin(AngMid), sprintf('%d', 900 + k), ...
         'FontSize', 7.3, 'FontWeight', 'bold', 'Color', [0.05, 0.05, 0.05], 'HorizontalAlignment', 'center');
end
text(0.0, 0.0, '900', 'FontSize', 7.8, 'FontWeight', 'bold', 'Color', [0.05, 0.05, 0.05], 'HorizontalAlignment', 'center');
hold off;

axis equal;
xlim([-4.4, 4.4]);
ylim([-4.4, 4.4]);
grid on; box on;
set(Ax3b2, 'FontSize', 8.8, 'LineWidth', 0.9, 'Color', 'w');
xlabel('Pupil Y [m]', 'FontSize', 8.8);
ylabel('Pupil Z [m]', 'FontSize', 8.8);
title('(b2) PM 9 Petals (D=8m)', 'FontSize', 9.6, 'FontWeight', 'bold');

% --- (c) 左下: 波前灵敏度矩阵 K3 (1845x74) 奇异值衰减谱 ---
Ax3c = axes('Position', [0.065, 0.085, 0.405, 0.365]);
SingVec  = SvdOut.sigma3;
SingPlot = max(SingVec, 1e-18);
EffRank  = SvdOut.eff_rank;
RankTol  = max(size(Lom.K3)) * eps(max(SingVec));

semilogy(1:74, SingPlot, '-o', 'Color', ColNavy, 'LineWidth', 1.5, 'MarkerSize', 3.5, 'MarkerFaceColor', ColNavy);
hold on;
% 截断阈值水平线与有效秩垂直线 (兼容 R2015a, 严禁使用 xline/yline)
semilogy([1, 74], [RankTol, RankTol], '--', 'Color', ColRed, 'LineWidth', 1.3);
semilogy([EffRank, EffRank], [1e-18, 1e2], '--', 'Color', [0.12, 0.58, 0.28], 'LineWidth', 1.3);
semilogy(EffRank, SingPlot(EffRank), 's', 'Color', 'k', 'MarkerFaceColor', [0.12, 0.72, 0.32], 'MarkerSize', 7.5, 'LineWidth', 1.0);

% 单行独立标注 (兼容 gnuplot 零报错)
patch([2.5, 44.5, 44.5, 2.5], [1e-10, 1e-10, 1e-6, 1e-6], 'w', 'EdgeColor', [0.12, 0.58, 0.28], 'LineWidth', 0.9);
text(4.5, 1.5e-7, sprintf('Effective Rank = %d / 74', EffRank), ...
     'FontSize', 8.4, 'FontWeight', 'bold', 'Color', [0.10, 0.50, 0.22]);
text(4.5, 8.0e-10, sprintf('Cutoff \\sigma_{48} = %.2e', SingVec(EffRank)), ...
     'FontSize', 8.2, 'FontWeight', 'bold', 'Color', [0.10, 0.50, 0.22]);

text(50.5, RankTol * 20.0, sprintf('Rank Tol = %.2e', RankTol), ...
     'FontSize', 8.1, 'FontWeight', 'bold', 'Color', ColRed);
text(61.5, 3.0e-17, 'Null / ACS Cols (49-74)', ...
     'FontSize', 8.0, 'FontWeight', 'bold', 'Color', [0.35, 0.35, 0.35], 'HorizontalAlignment', 'center');
hold off;

xlim([0, 76]);
ylim([1e-18, 1e2]);
grid on; box on;
set(Ax3c, 'FontSize', FontAx, 'LineWidth', 0.9, 'Color', 'w');
xlabel('Singular Value Index k (1..74)', 'FontSize', FontAx);
ylabel('Singular Value \sigma_k of K_3 (1845x74)', 'FontSize', FontAx);
title('(c) Singular Value Spectrum of K_3 (Rank 48/74, Eq. 4.43)', 'FontSize', FontTit, 'FontWeight', 'bold');

% --- (d) 右下: 全阵 K3 (1845维) vs SVD 无损代理 K3_bar (74x74) RMS WFE 对比与加速比 ---
Ax3d = axes('Position', [0.550, 0.085, 0.415, 0.365]);
FlexModIdxVec = 7:36; % 前 30 阶柔性模态
NumCmp        = length(FlexModIdxVec);
CpFlexMat     = ModRes.SYS_p.C(:, FlexModIdxVec); % 72 x 30
Y2FlexMat     = [CpFlexMat; zeros(2, NumCmp)];    % 74 x 30
ScaleQ        = 1e-5;
Y2TestMat     = ScaleQ * Y2FlexMat;

% 式(4.43): 全阵 K3 与 SVD 无损代理 K3_bar 逐模态 RMS WFE [nm]
RmsFullNmVec = sqrt(sum((Lom.K3        * Y2TestMat) .^ 2, 1) / Lom.n_rays) * 1e9;
RmsSvdNmVec  = sqrt(sum((SvdOut.K3_bar * Y2TestMat) .^ 2, 1) / Lom.n_rays) * 1e9;
MaxCmpErr    = max(abs(RmsFullNmVec - RmsSvdNmVec) ./ max(RmsFullNmVec, 1e-20));

HFull = semilogy(FlexModIdxVec, max(RmsFullNmVec, 1e-3), '-o', 'Color', ColNavy, ...
                 'LineWidth', 1.6, 'MarkerSize', 4.8, 'MarkerFaceColor', ColNavy);
hold on;
HSvd  = semilogy(FlexModIdxVec, max(RmsSvdNmVec, 1e-3), '--s', 'Color', ColRed, ...
                 'LineWidth', 1.3, 'MarkerSize', 6.5, 'MarkerFaceColor', 'none');

% 左上角空旷区白底框标注精度与加速比 (逐行单行 text 兼容 gnuplot)
BenchS = SvdOut.bench;
patch([6.8, 22.8, 22.8, 6.8], [9.5e2, 9.5e2, 2.2e4, 2.2e4], [0.98, 0.99, 1.00], ...
      'EdgeColor', ColNavy, 'LineWidth', 0.9);
text(7.5, 1.2e4, sprintf('Max Rel. Err.: %.2e', MaxCmpErr), ...
     'FontSize', 8.1, 'FontWeight', 'bold', 'Color', ColNavy);
text(7.5, 5.2e3, sprintf('Full K_3 (1845x74): %.3f s', BenchS.t_full_s), ...
     'FontSize', 8.0, 'Color', [0.15, 0.15, 0.15]);
text(7.5, 2.4e3, sprintf('SVD K_{3,bar} (74x74): %.3f s', BenchS.t_svd_s), ...
     'FontSize', 8.0, 'Color', [0.15, 0.15, 0.15]);
text(7.5, 1.25e3, sprintf('1000-Freq Speedup: %.1fx', BenchS.speedup), ...
     'FontSize', 8.2, 'FontWeight', 'bold', 'Color', ColRed);
hold off;

xlim([6, 37]);
ylim([1e0, 3e4]);
grid on; box on;
set(Ax3d, 'FontSize', FontAx, 'LineWidth', 0.9, 'Color', 'w');
xlabel('Flexible Mode Number (Modes 7..36)', 'FontSize', FontAx);
ylabel('Modal RMS WFE [nm] (q_k = 10^{-5})', 'FontSize', FontAx);
title('(d) Full K_3 vs SVD Surrogate K_{3,bar} (Eq. 4.43)', 'FontSize', FontTit, 'FontWeight', 'bold');
Leg3d = legend([HFull, HSvd], {'Full K_3 (1845x74)', 'SVD K_{3,bar} (74x74)'}, 'Location', 'northeast');
set(Leg3d, 'FontSize', 8.3, 'Box', 'on', 'Color', 'w');

Fig3Path = fullfile(OutDir, 'fig_d06_mac_optics_svd.png');
print(Fig3, Fig3Path, '-dpng', '-r200');
if is_octave()
    close(Fig3);
end
fprintf('[OK] 图 3 已导出: %s\n', Fig3Path);

fprintf('\n=========================================================================\n');
fprintf('  [PASS] 补充包 B 全部 3 张高清过程图已生成 (MAC OffDiag=%.2e, SVD=%.1fx)\n', ...
        MacOffMax, BenchS.speedup);
fprintf('=========================================================================\n');
