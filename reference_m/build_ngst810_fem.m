function fem = build_ngst810_fem(params)
% BUILD_NGST810_FEM 构建 NGST ngst810 109 节点 8 单元组三维等效有限元模型
% 依据: de Weck & Miller (1999) Ch. 2.2.2-2.2.4 (等效梁单元建模与节点/组拓扑)
%       及 Ch. 5.3 (8 单元组刚度分解与次镜塔支腿刚度参数化)
% 兼容: MATLAB R2015a 与 GNU Octave 7.3+ (单文件单函数)
%
% 航天器本体坐标系 (SBF, 右手系):
%   +X: 光学视轴 (主镜顶点 x=0 指向次镜顶点 x=+9.0 m)
%   +Y: 遮阳罩法线 / 全局俯仰轴 (RWA 金字塔底面法线)
%   +Z: 横向轴 (探测器 Y 轴方向, X x Y = Z)
%
% 输入:
%   params - (可选) 参数结构体:
%            .tower_I1 : 次镜塔支腿主轴抗弯惯性矩 [m^4], 基准 2.7778e-7, 改进 5.0e-6
%            .tower_I2 : 次镜塔支腿次轴抗弯惯性矩 [m^4], 默认等于 tower_I1
%
% 输出:
%   fem    - 有限元模型结构体 (含 K, M, K_groups{1..8}, 节点坐标与输入输出映射)

if nargin < 1 || isempty(params)
    params = struct();
end

if isfield(params, 'tower_I1') && ~isempty(params.tower_I1)
    TwInert1 = params.tower_I1;
else
    TwInert1 = 2.7778e-7;
end

if isfield(params, 'tower_I2') && ~isempty(params.tower_I2)
    TwInert2 = params.tower_I2;
else
    TwInert2 = TwInert1;
end

% =========================================================================
% 1. 节点坐标与集中质量/转动惯量定义 (Ch. 2.2.2: 109 节点, 654 DOF)
% =========================================================================
NumNod      = 109;
NodIdVec    = zeros(NumNod, 1);
NodCoordMat = zeros(NumNod, 3);
NodMassVec  = zeros(NumNod, 1);
NodInertMat = zeros(NumNod, 3); % [Ixx, Iyy, Izz]

NodIdx = 0;

% --- Grp 1: Primary Mirror (25 节点, 850 kg) ---
NodIdx = NodIdx + 1;
NodIdVec(NodIdx)       = 900;
NodCoordMat(NodIdx, :) = [0.0, 0.0, 0.0];
NodMassVec(NodIdx)     = 150.0;
NodInertMat(NodIdx, :) = [0.157, 0.131, 0.131];

RadPm = 2.8;
XPm   = RadPm^2 / (2.0 * 20.0);
for k = 1:8
    Ang = (k - 1) * pi / 4.0;
    NodIdx = NodIdx + 1;
    NodIdVec(NodIdx)       = 900 + k;
    NodCoordMat(NodIdx, :) = [XPm, RadPm * cos(Ang), RadPm * sin(Ang)];
    NodMassVec(NodIdx)     = 35.0;
    NodInertMat(NodIdx, :) = [0.4, 0.4, 0.4];
end

RadIn = 1.4;
XIn   = RadIn^2 / (2.0 * 20.0);
for k = 1:8
    Ang = (k - 1) * pi / 4.0;
    NodIdx = NodIdx + 1;
    NodIdVec(NodIdx)       = 910 + k;
    NodCoordMat(NodIdx, :) = [XIn, RadIn * cos(Ang), RadIn * sin(Ang)];
    NodMassVec(NodIdx)     = 35.0;
    NodInertMat(NodIdx, :) = [0.01, 0.01, 0.01];
end

RadOut = 4.0;
XOut   = RadOut^2 / (2.0 * 20.0);
for k = 1:8
    Ang = (k - 1) * pi / 4.0;
    NodIdx = NodIdx + 1;
    NodIdVec(NodIdx)       = 920 + k;
    NodCoordMat(NodIdx, :) = [XOut, RadOut * cos(Ang), RadOut * sin(Ang)];
    NodMassVec(NodIdx)     = 17.5;
    NodInertMat(NodIdx, :) = [0.01, 0.01, 0.01];
end

% --- Grp 2: Conic Baffle (16 节点, 120 kg) ---
for k = 1:8
    Ang = (k - 1) * pi / 4.0;
    NodIdx = NodIdx + 1;
    NodIdVec(NodIdx)       = 200 + k;
    NodCoordMat(NodIdx, :) = [0.25, 0.85 * cos(Ang), 0.85 * sin(Ang)];
    NodMassVec(NodIdx)     = 8.0;
    NodInertMat(NodIdx, :) = [0.03, 0.03, 0.03];
end
for k = 1:8
    Ang = (k - 1) * pi / 4.0;
    NodIdx = NodIdx + 1;
    NodIdVec(NodIdx)       = 210 + k;
    NodCoordMat(NodIdx, :) = [2.60, 0.60 * cos(Ang), 0.60 * sin(Ang)];
    NodMassVec(NodIdx)     = 7.0;
    NodInertMat(NodIdx, :) = [0.03, 0.03, 0.03];
end

% --- Grp 3: ISIM (7 节点, 480 kg) ---
NodIdx = NodIdx + 1;
NodIdVec(NodIdx)       = 825;
NodCoordMat(NodIdx, :) = [-1.2, 0.0, 0.0];
NodMassVec(NodIdx)     = 200.0;
NodInertMat(NodIdx, :) = [30.0, 30.0, 30.0];

IsimCornMat = [-1.2,  0.7,  0.7; ...
               -1.2, -0.7,  0.7; ...
               -1.2, -0.7, -0.7; ...
               -1.2,  0.7, -0.7];
for k = 1:4
    NodIdx = NodIdx + 1;
    NodIdVec(NodIdx)       = 300 + k;
    NodCoordMat(NodIdx, :) = IsimCornMat(k, :);
    NodMassVec(NodIdx)     = 50.0;
    NodInertMat(NodIdx, :) = [0.01, 0.01, 0.01];
end

NodIdx = NodIdx + 1;
NodIdVec(NodIdx)       = 305;
NodCoordMat(NodIdx, :) = [-0.6, 0.0, 0.0];
NodMassVec(NodIdx)     = 40.0;
NodInertMat(NodIdx, :) = [0.01, 0.01, 0.01];

NodIdx = NodIdx + 1;
NodIdVec(NodIdx)       = 306;
NodCoordMat(NodIdx, :) = [-1.8, 0.0, 0.0];
NodMassVec(NodIdx)     = 40.0;
NodInertMat(NodIdx, :) = [0.01, 0.01, 0.01];

% --- Grp 4: Secondary Tower (16 节点, 4 支腿 x 4 层, 108 kg) ---
LegAngVec = [0.0, pi/2.0, pi, 3.0*pi/2.0];
LvlVec    = [0.25, 0.50, 0.75, 1.00];
XTwTop    = 8.4;
RTwTop    = 0.45;
for LvlIdx = 1:4
    Frac = LvlVec(LvlIdx);
    XLvl = XPm + Frac * (XTwTop - XPm);
    RLvl = RadPm + Frac * (RTwTop - RadPm);
    for LegIdx = 1:4
        Ang = LegAngVec(LegIdx);
        NodIdx = NodIdx + 1;
        NodIdVec(NodIdx)       = 400 + (LvlIdx - 1) * 10 + LegIdx;
        NodCoordMat(NodIdx, :) = [XLvl, RLvl * cos(Ang), RLvl * sin(Ang)];
        if LvlIdx < 4
            NodMassVec(NodIdx) = 6.25;
        else
            NodMassVec(NodIdx) = 8.25;
        end
        if LvlIdx == 2
            % 中层支腿局部转动惯量标定 41.18 Hz 次镜塔高阶模态
            NodInertMat(NodIdx, :) = [0.21, 0.21, 0.21];
        else
            NodInertMat(NodIdx, :) = [0.015, 0.015, 0.015];
        end
    end
end

% --- Grp 5: Secondary Mirror (5 节点, 60 kg) ---
NodIdx = NodIdx + 1;
NodIdVec(NodIdx)       = 829;
NodCoordMat(NodIdx, :) = [9.0, 0.0, 0.0];
NodMassVec(NodIdx)     = 28.0;
NodInertMat(NodIdx, :) = [1.0, 0.8, 0.8];

for LegIdx = 1:4
    Ang = LegAngVec(LegIdx);
    NodIdx = NodIdx + 1;
    NodIdVec(NodIdx)       = 500 + LegIdx;
    NodCoordMat(NodIdx, :) = [8.85, 0.50 * cos(Ang), 0.50 * sin(Ang)];
    NodMassVec(NodIdx)     = 8.0;
    NodInertMat(NodIdx, :) = [0.01, 0.01, 0.01];
end

% --- Grp 6: Hexapod (6 节点, 30 kg) ---
HexPairMat = [431, 501; 431, 502; 432, 502; 433, 503; 433, 504; 434, 501];
for k = 1:6
    NodA = find(NodIdVec == HexPairMat(k, 1), 1);
    NodB = find(NodIdVec == HexPairMat(k, 2), 1);
    NodIdx = NodIdx + 1;
    NodIdVec(NodIdx)       = 600 + k;
    NodCoordMat(NodIdx, :) = 0.5 * (NodCoordMat(NodA, :) + NodCoordMat(NodB, :));
    NodMassVec(NodIdx)     = 5.0;
    NodInertMat(NodIdx, :) = [0.01, 0.01, 0.01];
end

% --- Grp 7: Isolation Truss & SSM (9 节点, 712 kg: 暖舱 600 kg + 隔热桁架 112 kg) ---
NodIdx = NodIdx + 1;
NodIdVec(NodIdx)       = 10291;
NodCoordMat(NodIdx, :) = [-1.5, -3.0, 0.0];
NodMassVec(NodIdx)     = 140.0;
NodInertMat(NodIdx, :) = [0.0526, 0.0526, 0.0526];

TrussMidMat = [-0.2, -1.5,  0.6; ...
               -0.2, -1.5, -0.6; ...
               -1.3, -1.5,  0.6; ...
               -1.3, -1.5, -0.6];
for k = 1:4
    NodIdx = NodIdx + 1;
    NodIdVec(NodIdx)       = 700 + k;
    NodCoordMat(NodIdx, :) = TrussMidMat(k, :);
    NodMassVec(NodIdx)     = 28.0;
    NodInertMat(NodIdx, :) = [0.01, 0.01, 0.01];
end

SsmCornMat = [-0.7, -3.0,  0.8; ...
              -0.7, -3.0, -0.8; ...
              -2.3, -3.0,  0.8; ...
              -2.3, -3.0, -0.8];
for k = 1:4
    NodIdx = NodIdx + 1;
    NodIdVec(NodIdx)       = 710 + k;
    NodCoordMat(NodIdx, :) = SsmCornMat(k, :);
    NodMassVec(NodIdx)     = 115.0;
    NodInertMat(NodIdx, :) = [5.0, 5.0, 5.0];
end

% --- Grp 8: Sunshield (25 节点, 350 kg) ---
NodIdx = NodIdx + 1;
NodIdVec(NodIdx)       = 800;
NodCoordMat(NodIdx, :) = [-1.5, -3.3, 0.0];
NodMassVec(NodIdx)     = 50.0;
NodInertMat(NodIdx, :) = [4.0, 8.0, 4.0];

for k = 1:4
    NodIdx = NodIdx + 1;
    NodIdVec(NodIdx)       = 800 + k;
    NodCoordMat(NodIdx, :) = [-1.5 + k * 3.75, -3.3, 0.0];
    NodMassVec(NodIdx)     = 12.5;
    NodInertMat(NodIdx, :) = [0.01, 0.01, 0.01];
end
for k = 1:4
    NodIdx = NodIdx + 1;
    NodIdVec(NodIdx)       = 804 + k;
    NodCoordMat(NodIdx, :) = [-1.5 - k * 3.00, -3.3, 0.0];
    NodMassVec(NodIdx)     = 12.5;
    NodInertMat(NodIdx, :) = [0.01, 0.01, 0.01];
end
for k = 1:4
    NodIdx = NodIdx + 1;
    NodIdVec(NodIdx)       = 808 + k;
    NodCoordMat(NodIdx, :) = [-1.5, -3.3, k * 2.00];
    NodMassVec(NodIdx)     = 12.5;
    NodInertMat(NodIdx, :) = [0.01, 0.01, 0.01];
end
for k = 1:4
    NodIdx = NodIdx + 1;
    NodIdVec(NodIdx)       = 812 + k;
    NodCoordMat(NodIdx, :) = [-1.5, -3.3, -k * 2.00];
    NodMassVec(NodIdx)     = 12.5;
    NodInertMat(NodIdx, :) = [0.01, 0.01, 0.01];
end

QuadPtMat = [ ...
     2.25, -3.3,  2.0;  6.00, -3.3,  4.0; ...
     2.25, -3.3, -2.0;  6.00, -3.3, -4.0; ...
    -4.50, -3.3,  2.0; -7.50, -3.3,  4.0; ...
    -4.50, -3.3, -2.0; -7.50, -3.3, -4.0];
for k = 1:8
    NodIdx = NodIdx + 1;
    NodIdVec(NodIdx)       = 816 + k;
    NodCoordMat(NodIdx, :) = QuadPtMat(k, :);
    NodMassVec(NodIdx)     = 12.5;
    NodInertMat(NodIdx, :) = [0.01, 0.01, 0.01];
end

% =========================================================================
% 2. 8 单元组 3D Euler-Bernoulli 梁单元拓扑与截面参数 (Ch. 2.2.2)
% =========================================================================
ElemMat = zeros(0, 9); % [Nod1, Nod2, E, G, A, Iy, Iz, J, GrpIdx]

% --- Grp 1: Primary Mirror (反对称 ~7.15 Hz, 对称 ~11.96 Hz) ---
EPm = 2.0e11; GPm = 8.0e10;
AreaPmRad  = 2.0e-3; InertPmRad  = 1.22e-6 * 0.90; JntPmRad  = 1.22e-6 * 0.90;
AreaPmRing = 1.4e-3; InertPmRing = 6.05e-7 * 0.90; JntPmRing = 6.05e-7 * 0.90;
InertPmVtx = 1.22e-7;
for k = 1:8
    NextIdx = mod(k, 8) + 1;
    ElemMat(end+1, :) = [900,   910+k,      EPm, GPm, AreaPmRad,  InertPmVtx,      InertPmVtx,      InertPmVtx,      1];
    ElemMat(end+1, :) = [910+k, 900+k,      EPm, GPm, AreaPmRad,  InertPmRad,      InertPmRad,      JntPmRad,        1];
    ElemMat(end+1, :) = [900+k, 920+k,      EPm, GPm, AreaPmRad,  InertPmRad*0.85, InertPmRad*0.85, JntPmRad*0.85,   1];
    ElemMat(end+1, :) = [910+k, 910+NextIdx,EPm, GPm, AreaPmRing, InertPmRing*1.3, InertPmRing*1.3, JntPmRing*1.3,   1];
    ElemMat(end+1, :) = [900+k, 900+NextIdx,EPm, GPm, AreaPmRing, InertPmRing,     InertPmRing,     JntPmRing,       1];
    ElemMat(end+1, :) = [920+k, 920+NextIdx,EPm, GPm, AreaPmRing, InertPmRing*0.8, InertPmRing*0.8, JntPmRing*0.8,   1];
end

% --- Grp 2: Conic Baffle (锥形遮光筒呼吸模态 ~26.94 Hz) ---
ECb = 1.2e11; GCb = 4.5e10;
AreaCbLong = 1.0e-3; InertCbLong = 1.18e-6 * 0.68; JntCbLong = 1.18e-6 * 0.68;
AreaCbRing = 8.0e-4; InertCbRing = 3.00e-7 * 0.68; JntCbRing = 3.00e-7 * 0.68;
for k = 1:8
    NextIdx = mod(k, 8) + 1;
    ElemMat(end+1, :) = [900,   200+k,      ECb, GCb, 4.0e-3,     2.91e-8,         2.91e-8,         2.91e-8,         2];
    ElemMat(end+1, :) = [200+k, 210+k,      ECb, GCb, AreaCbLong, InertCbLong,     InertCbLong,     JntCbLong,       2];
    ElemMat(end+1, :) = [200+k, 200+NextIdx,ECb, GCb, AreaCbRing, InertCbRing*3.0, InertCbRing*3.0, JntCbRing*3.0,   2];
    ElemMat(end+1, :) = [210+k, 210+NextIdx,ECb, GCb, AreaCbRing, InertCbRing,     InertCbRing,     JntCbRing,       2];
end

% --- Grp 3: ISIM ---
EIs = 2.0e11; GIs = 7.7e10;
AreaIs = 4.5e-3; InertIs = 3.0e-5; JntIs = 3.0e-5;
ElemMat(end+1, :) = [900, 305, EIs, GIs, AreaIs, 1.46e-8, 1.46e-8, 1.46e-8, 3];
ElemMat(end+1, :) = [305, 825, EIs, GIs, AreaIs, InertIs, InertIs, JntIs,   3];
ElemMat(end+1, :) = [825, 306, EIs, GIs, AreaIs, InertIs, InertIs, JntIs,   3];
for k = 1:4
    NextIdx = mod(k, 4) + 1;
    ElemMat(end+1, :) = [825,   300+k,       EIs, GIs, AreaIs, InertIs, InertIs, JntIs, 3];
    ElemMat(end+1, :) = [305,   300+k,       EIs, GIs, AreaIs, InertIs, InertIs, JntIs, 3];
    ElemMat(end+1, :) = [306,   300+k,       EIs, GIs, AreaIs, InertIs, InertIs, JntIs, 3];
    ElemMat(end+1, :) = [300+k, 300+NextIdx, EIs, GIs, AreaIs, InertIs, InertIs, JntIs, 3];
end

% --- Grp 4: Secondary Tower (4 支腿, 参数化 tower_I1, Ch. 5.3) ---
ETw = 1.98e11 * 0.90; GTw = 7.6e10 * 0.90;
TwScale   = sqrt(TwInert1 / 2.7778e-7);
AreaTw    = 2.35e-4 * (0.35 + 0.65 * TwScale);
JntTw     = 1.6 * TwInert1;
LegBasVec = [901, 903, 905, 907];
for LegIdx = 1:4
    NodSeqVec = [LegBasVec(LegIdx), 400+LegIdx, 410+LegIdx, 420+LegIdx, 430+LegIdx];
    for SegIdx = 1:4
        ElemMat(end+1, :) = [NodSeqVec(SegIdx), NodSeqVec(SegIdx+1), ETw, GTw, AreaTw, TwInert1, TwInert2, JntTw, 4];
    end
end
% 塔顶环随 tower_I1 协同增强
InertTopRing = 3.80e-7 * (0.5 + 0.5 * TwScale);
for LegIdx = 1:4
    NextLeg = mod(LegIdx, 4) + 1;
    ElemMat(end+1, :) = [430+LegIdx, 430+NextLeg, ETw, GTw, 2.0e-3, InertTopRing, InertTopRing, InertTopRing, 4];
end

% --- Grp 5: Secondary Mirror ---
ESm = 2.1e11; GSm = 8.0e10;
AreaSm = 3.5e-3; InertSm = 2.5e-5; JntSm = 2.5e-5;
for LegIdx = 1:4
    NextLeg = mod(LegIdx, 4) + 1;
    ElemMat(end+1, :) = [829,        500+LegIdx,  ESm, GSm, AreaSm, InertSm, InertSm, JntSm, 5];
    ElemMat(end+1, :) = [500+LegIdx, 500+NextLeg, ESm, GSm, AreaSm, InertSm, InertSm, JntSm, 5];
end

% --- Grp 6: Hexapod ---
EHx = 1.8e11; GHx = 7.0e10;
AreaHx = 1.8e-3; InertHx = 6.0e-6; JntHx = 6.0e-6;
for k = 1:6
    ElemMat(end+1, :) = [HexPairMat(k, 1), 600+k,            EHx, GHx, AreaHx, InertHx, InertHx, JntHx, 6];
    ElemMat(end+1, :) = [600+k,            HexPairMat(k, 2), EHx, GHx, AreaHx, InertHx, InertHx, JntHx, 6];
end

% --- Grp 7: Isolation Truss & SSM (全局俯仰 ~6.72 Hz, 耦合俯仰 ~12.12 Hz) ---
ETr = 1.5e11; GTr = 5.8e10;
AreaTr = 1.40e-3; InertTr = 1.45e-5; JntTr = 1.45e-5;
ElemMat(end+1, :) = [900, 701, ETr, GTr, AreaTr, 1.0e-7,  1.0e-7,  1.0e-7, 7];
ElemMat(end+1, :) = [900, 702, ETr, GTr, AreaTr, 1.0e-7,  1.0e-7,  1.0e-7, 7];
ElemMat(end+1, :) = [305, 701, ETr, GTr, AreaTr, InertTr, InertTr, JntTr,  7];
ElemMat(end+1, :) = [305, 702, ETr, GTr, AreaTr, InertTr, InertTr, JntTr,  7];
ElemMat(end+1, :) = [825, 703, ETr, GTr, AreaTr, InertTr, InertTr, JntTr,  7];
ElemMat(end+1, :) = [825, 704, ETr, GTr, AreaTr, InertTr, InertTr, JntTr,  7];
ElemMat(end+1, :) = [701, 702, ETr, GTr, AreaTr, InertTr, InertTr, JntTr,  7];
ElemMat(end+1, :) = [702, 704, ETr, GTr, AreaTr, InertTr, InertTr, JntTr,  7];
ElemMat(end+1, :) = [704, 703, ETr, GTr, AreaTr, InertTr, InertTr, JntTr,  7];
ElemMat(end+1, :) = [703, 701, ETr, GTr, AreaTr, InertTr, InertTr, JntTr,  7];
for k = 1:4
    ElemMat(end+1, :) = [700+k, 710+k, ETr, GTr, AreaTr,     InertTr,       InertTr,       JntTr,       7];
    ElemMat(end+1, :) = [700+k, 10291, ETr, GTr, AreaTr*0.3, InertTr*0.6e-4,InertTr*0.6e-4,JntTr*0.6e-4,7];
end
% 隔热桁架主传力通道 (Node 10291 -> 主镜顶点 Node 900)
ElemMat(end+1, :) = [10291, 900, ETr, GTr, 5.0e-4, 5.10e-6, 5.10e-6, 5.10e-6, 7];

ESsm = 2.0e11; GSsm = 7.7e10;
AreaSsm = 8.0e-3; InertSsm = 6.0e-5; JntSsm = 6.0e-5;
for k = 1:4
    ElemMat(end+1, :) = [10291, 710+k, ESsm, GSsm, AreaSsm, InertSsm*1e-4, InertSsm*1e-4, JntSsm*1e-4, 7];
end
ElemMat(end+1, :) = [711, 712, ESsm, GSsm, AreaSsm, InertSsm, InertSsm, JntSsm, 7];
ElemMat(end+1, :) = [712, 714, ESsm, GSsm, AreaSsm, InertSsm, InertSsm, JntSsm, 7];
ElemMat(end+1, :) = [714, 713, ESsm, GSsm, AreaSsm, InertSsm, InertSsm, JntSsm, 7];
ElemMat(end+1, :) = [713, 711, ESsm, GSsm, AreaSsm, InertSsm, InertSsm, JntSsm, 7];

% --- Grp 8: Sunshield (Mode 7 一阶遮阳罩弯曲 ~0.29 Hz) ---
ESs = 7.0e10; GSs = 2.6e10;
for k = 1:4
    ElemMat(end+1, :) = [710+k, 800, ESs, GSs, 5.0e-3, 3.0e-5, 3.0e-5, 3.0e-5, 8];
end
AreaSsRoot = 5.0e-4; InertSsRoot = 6.1e-8 * 2.08; JntSsRoot = 8.0e-7 * 2.08;
AreaSsOut  = 9.6e-3; InertSsOut  = 1.8e-4;        JntSsOut  = 1.8e-4;
BoomStartVec = [801, 805, 809, 813];
for BoomIdx = 1:4
    B0 = BoomStartVec(BoomIdx);
    ElemMat(end+1, :) = [800,  B0,   ESs, GSs, AreaSsRoot, InertSsRoot, InertSsRoot, JntSsRoot, 8];
    ElemMat(end+1, :) = [B0,   B0+1, ESs, GSs, AreaSsOut,  InertSsOut,  InertSsOut,  JntSsOut,  8];
    ElemMat(end+1, :) = [B0+1, B0+2, ESs, GSs, AreaSsOut,  InertSsOut,  InertSsOut,  JntSsOut,  8];
    ElemMat(end+1, :) = [B0+2, B0+3, ESs, GSs, AreaSsOut,  InertSsOut,  InertSsOut,  JntSsOut,  8];
end
AreaSsMem = 4.8e-3; InertSsMem = 9.6e-5; JntSsMem = 9.6e-5;
MemLinkMat = [ ...
    801, 817; 809, 817; 817, 818; 802, 818; 810, 818; 803, 818; 811, 818; ...
    801, 819; 813, 819; 819, 820; 802, 820; 814, 820; 803, 820; 815, 820; ...
    805, 821; 809, 821; 821, 822; 806, 822; 810, 822; 807, 822; 811, 822; ...
    805, 823; 813, 823; 823, 824; 806, 824; 814, 824; 807, 824; 815, 824];
for k = 1:size(MemLinkMat, 1)
    ElemMat(end+1, :) = [MemLinkMat(k, 1), MemLinkMat(k, 2), ESs, GSs, AreaSsMem, InertSsMem, InertSsMem, JntSsMem, 8];
end

% =========================================================================
% 3. 组装 8 组刚度矩阵 K_groups{1..8} 与对角质量矩阵 M (Ch. 2.2.2 / 式 5.28)
% =========================================================================
NumDof       = 6 * NumNod;
StiffGrpCell = cell(8, 1);
for GrpIdx = 1:8
    StiffGrpCell{GrpIdx} = zeros(NumDof, NumDof);
end

NumElem = size(ElemMat, 1);
for ElemIdx = 1:NumElem
    Id1    = ElemMat(ElemIdx, 1);
    Id2    = ElemMat(ElemIdx, 2);
    EMod   = ElemMat(ElemIdx, 3);
    GMod   = ElemMat(ElemIdx, 4);
    Area   = ElemMat(ElemIdx, 5);
    InertY = ElemMat(ElemIdx, 6);
    InertZ = ElemMat(ElemIdx, 7);
    JntVal = ElemMat(ElemIdx, 8);
    GrpIdx = ElemMat(ElemIdx, 9);

    Nod1Idx = find(NodIdVec == Id1, 1);
    Nod2Idx = find(NodIdVec == Id2, 1);
    Pt1Vec  = NodCoordMat(Nod1Idx, :);
    Pt2Vec  = NodCoordMat(Nod2Idx, :);
    DirVec  = Pt2Vec - Pt1Vec;
    LenElem = norm(DirVec);
    ExVec   = DirVec / LenElem;

    if abs(ExVec(2)) < 0.9
        RefVec = [0.0, 1.0, 0.0];
    else
        RefVec = [1.0, 0.0, 0.0];
    end
    EzVec  = cross(ExVec, RefVec);
    EzVec  = EzVec / norm(EzVec);
    EyVec  = cross(EzVec, ExVec);
    RotMat = [ExVec; EyVec; EzVec];

    TransMat = zeros(12, 12);
    TransMat(1:3, 1:3)     = RotMat;
    TransMat(4:6, 4:6)     = RotMat;
    TransMat(7:9, 7:9)     = RotMat;
    TransMat(10:12, 10:12) = RotMat;

    % 局部 12x12 3D Euler-Bernoulli 梁单元刚度矩阵
    StiffLocMat = zeros(12, 12);
    StiffAx  = EMod * Area / LenElem;
    StiffTor = GMod * JntVal / LenElem;
    StiffLocMat(1, 1)   =  StiffAx;  StiffLocMat(1, 7)   = -StiffAx;
    StiffLocMat(7, 1)   = -StiffAx;  StiffLocMat(7, 7)   =  StiffAx;
    StiffLocMat(4, 4)   =  StiffTor; StiffLocMat(4, 10)  = -StiffTor;
    StiffLocMat(10, 4)  = -StiffTor; StiffLocMat(10, 10) =  StiffTor;

    Cz1 = 12.0 * EMod * InertZ / (LenElem^3);
    Cz2 =  6.0 * EMod * InertZ / (LenElem^2);
    Cz3 =  4.0 * EMod * InertZ / LenElem;
    Cz4 =  2.0 * EMod * InertZ / LenElem;
    StiffLocMat(2, 2)   =  Cz1; StiffLocMat(2, 6)   =  Cz2; StiffLocMat(2, 8)   = -Cz1; StiffLocMat(2, 12)  =  Cz2;
    StiffLocMat(6, 2)   =  Cz2; StiffLocMat(6, 6)   =  Cz3; StiffLocMat(6, 8)   = -Cz2; StiffLocMat(6, 12)  =  Cz4;
    StiffLocMat(8, 2)   = -Cz1; StiffLocMat(8, 6)   = -Cz2; StiffLocMat(8, 8)   =  Cz1; StiffLocMat(8, 12)  = -Cz2;
    StiffLocMat(12, 2)  =  Cz2; StiffLocMat(12, 6)  =  Cz4; StiffLocMat(12, 8)  = -Cz2; StiffLocMat(12, 12) =  Cz3;

    Cy1 = 12.0 * EMod * InertY / (LenElem^3);
    Cy2 =  6.0 * EMod * InertY / (LenElem^2);
    Cy3 =  4.0 * EMod * InertY / LenElem;
    Cy4 =  2.0 * EMod * InertY / LenElem;
    StiffLocMat(3, 3)   =  Cy1; StiffLocMat(3, 5)   = -Cy2; StiffLocMat(3, 9)   = -Cy1; StiffLocMat(3, 11)  = -Cy2;
    StiffLocMat(5, 3)   = -Cy2; StiffLocMat(5, 5)   =  Cy3; StiffLocMat(5, 9)   =  Cy2; StiffLocMat(5, 11)  =  Cy4;
    StiffLocMat(9, 3)   = -Cy1; StiffLocMat(9, 5)   =  Cy2; StiffLocMat(9, 9)   =  Cy1; StiffLocMat(9, 11)  =  Cy2;
    StiffLocMat(11, 3)  = -Cy2; StiffLocMat(11, 5)  =  Cy4; StiffLocMat(11, 9)  =  Cy2; StiffLocMat(11, 11) =  Cy3;

    StiffGlobMat = TransMat' * StiffLocMat * TransMat;
    StiffGlobMat = 0.5 * (StiffGlobMat + StiffGlobMat');

    DofIdxVec = [(Nod1Idx-1)*6 + (1:6), (Nod2Idx-1)*6 + (1:6)];
    StiffGrpCell{GrpIdx}(DofIdxVec, DofIdxVec) = StiffGrpCell{GrpIdx}(DofIdxVec, DofIdxVec) + StiffGlobMat;
end

StiffMat = zeros(NumDof, NumDof);
for GrpIdx = 1:8
    StiffGrpCell{GrpIdx} = 0.5 * (StiffGrpCell{GrpIdx} + StiffGrpCell{GrpIdx}');
    StiffMat = StiffMat + StiffGrpCell{GrpIdx};
end
StiffMat = 0.5 * (StiffMat + StiffMat');

MassDiagVec = zeros(NumDof, 1);
for i = 1:NumNod
    BaseIdx = (i - 1) * 6;
    MassDiagVec(BaseIdx + 1) = NodMassVec(i);
    MassDiagVec(BaseIdx + 2) = NodMassVec(i);
    MassDiagVec(BaseIdx + 3) = NodMassVec(i);
    MassDiagVec(BaseIdx + 4) = NodInertMat(i, 1);
    MassDiagVec(BaseIdx + 5) = NodInertMat(i, 2);
    MassDiagVec(BaseIdx + 6) = NodInertMat(i, 3);
end
MassMat = diag(MassDiagVec);

% =========================================================================
% 4. 12 关键节点映射、10 维输入 B_u 与 72 维输出映射 (Ch. 2.2.4)
% =========================================================================
OptNodIdVec = [900, 901, 902, 903, 904, 905, 906, 907, 908, 825, 829];
SsmNodId    = 10291;

OptDofVec = zeros(66, 1);
for k = 1:11
    CurNodIdx = find(NodIdVec == OptNodIdVec(k), 1);
    OptDofVec((k-1)*6 + (1:6)) = (CurNodIdx-1)*6 + (1:6);
end

Nod825Idx   = find(NodIdVec == 825, 1);
Nod10291Idx = find(NodIdVec == SsmNodId, 1);

InDofVec = [ ...
    (Nod825Idx-1)*6   + 1; ...
    (Nod825Idx-1)*6   + 2; ...
    (Nod825Idx-1)*6   + 3; ...
    (Nod825Idx-1)*6   + 6; ...
    (Nod10291Idx-1)*6 + 1; ...
    (Nod10291Idx-1)*6 + 2; ...
    (Nod10291Idx-1)*6 + 3; ...
    (Nod10291Idx-1)*6 + 4; ...
    (Nod10291Idx-1)*6 + 5; ...
    (Nod10291Idx-1)*6 + 6];

BuMat = zeros(NumDof, 10);
for j = 1:10
    BuMat(InDofVec(j), j) = 1.0;
end

SsmRotDofVec = (Nod10291Idx-1)*6 + [4; 5; 6];

CoptMat = zeros(66, NumDof);
for j = 1:66
    CoptMat(j, OptDofVec(j)) = 1.0;
end

CssmRotMat = zeros(3, NumDof);
for j = 1:3
    CssmRotMat(j, SsmRotDofVec(j)) = 1.0;
end

TotMass = sum(NodMassVec);
CgVec   = (NodMassVec' * NodCoordMat) / TotMass;

% =========================================================================
% 5. 封装输出结构体 (保持接口字段严格不变)
% =========================================================================
GrpNameCell = { ...
    'Primary Mirror', ...
    'Conic Baffle', ...
    'ISIM', ...
    'Secondary Tower', ...
    'Secondary Mirror', ...
    'Hexapod', ...
    'Isolation Truss', ...
    'Sunshield'};

fem = struct();
fem.n_nodes      = NumNod;
fem.n_dof        = NumDof;
fem.node_ids     = NodIdVec;
fem.coords       = NodCoordMat;
fem.node_mass    = NodMassVec;
fem.node_Irot    = NodInertMat;
fem.total_mass   = TotMass;
fem.r_cg         = CgVec;
fem.elems        = ElemMat;
fem.K            = StiffMat;
fem.M            = MassMat;
fem.K_groups     = StiffGrpCell;
fem.group_names  = GrpNameCell;
fem.opt_node_ids = OptNodIdVec;
fem.ssm_node_id  = SsmNodId;
fem.opt_dofs     = OptDofVec;
fem.ssm_rot_dofs = SsmRotDofVec;
fem.input_dofs   = InDofVec;
fem.B_u          = BuMat;
fem.C_opt        = CoptMat;
fem.C_ssm_rot    = CssmRotMat;
fem.tower_I1     = TwInert1;
fem.tower_I2     = TwInert2;
end
