function lom = build_ngst_optics_lom()
% BUILD_NGST_OPTICS_LOM 构建 NGST Korsch TMA 1845 光线线性光学模型 (LOM)
% 依据: de Weck & Miller (1999) Ch. 2.4.2-2.4.4 (图 2.40-2.43) 与 Ch. 4.2
%   - 式(2.139)-(2.140): 关键节点简化 OPD/WFT 线性估算
%   - 式(2.143)/(4.10): 线性光学灵敏度矩阵 K1/K3 与 FSM 闭环耦合矩阵 K2
% 兼容: MATLAB R2015a 与 GNU Octave 7.3+ (标准函数文件局部子函数)
%
% 航天器本体坐标系 (SBF, 右手系):
%   +X: 光学视轴 (主镜顶点 x=0 指向次镜顶点 x=+9.0 m)
%   +Y: 遮阳罩法线 / 全局俯仰轴 (ry 驱动焦面质心沿 Z 轴移动)
%   +Z: 横向轴 (探测器 Y 轴方向, X x Y = Z)
%
% 74 维光学输入向量 y2 契约:
%   y2(1:66)  - 11 光学节点 x 6 DOF (Nodes 900..908, 825, 829)
%   y2(67:72) - ACS 节点 10291 (3 角 + 3 角速率), 在 K1 与 K3 中严格为零
%   y2(73:74) - FSM 快摆镜双轴偏转角 [fsm_ry, fsm_rz] [rad]
%
% 输出:
%   lom       - 线性光学模型结构体 (K1, K2, K3, rad2mas, spot_y, spot_z 等字段严格不变)

% =========================================================================
% 1. NGST Yardstick 光学处方与 11 光学节点坐标 (Ch. 2.4.2)
% =========================================================================
DOut   = 8.0;            % 主镜外径 [m]
DEff   = 7.2;            % 主镜有效口径 [m]
REff   = DEff / 2.0;     % 有效入瞳半径 3.6 [m]
FPm    = 10.0;           % 主镜焦距 [m] (f/1.25 at D=8.0 m)
RPm    = -20.0;          % 主镜曲率半径 [m]
FEff   = 192.0;          % 系统总有效焦距 [m] (f/24 at D=8.0 m)
DEp    = 0.06;           % 出瞳光斑直径 6 cm [m]
REp    = DEp / 2.0;      % 出瞳光斑半径 0.03 [m]
KOpt   = DEff / DEp;     % 光学放大率 = 120
LEp    = FEff / KOpt;    % 出瞳(FSM)到焦面距离 = 1.60 [m]
RCtrPet = 1.45;          % 主镜中心瓣半径 [m]

NodIdVec    = [900, 901, 902, 903, 904, 905, 906, 907, 908, 825, 829];
NodCoordMat = zeros(11, 3);
NodCoordMat(1, :) = [0.0, 0.0, 0.0]; % Node 900: PM 中心瓣
RadRing = 2.8;
XRing   = (RadRing^2) / (2.0 * 20.0); % 0.196 m
for k = 1:8
    Ang = (k - 1) * (pi / 4.0);
    NodCoordMat(k + 1, :) = [XRing, RadRing * cos(Ang), RadRing * sin(Ang)];
end
NodCoordMat(10, :) = [-1.2, 0.0, 0.0]; % Node 825: ISIM
NodCoordMat(11, :) = [ 9.0, 0.0, 0.0]; % Node 829: SM

% =========================================================================
% 2. 精确生成 1845 根八重对称圆形出瞳光线 (Ch. 2.4.4, 图 2.43)
%    整数网格 i^2+j^2<=584 (1837 点) + r^2=585 八重对称环 (8 点) = 1845 根
% =========================================================================
[IGridMat, JGridMat] = meshgrid(-25:25, -25:25);
IVec  = IGridMat(:);
JVec  = JGridMat(:);
R2Vec = IVec.^2 + JVec.^2;

MaskCore = (R2Vec <= 584);
MaskRing = (R2Vec == 585) & (abs(IVec) == 12 | abs(IVec) == 21);
MaskAll  = MaskCore | MaskRing;

ISelVec = IVec(MaskAll);
JSelVec = JVec(MaskAll);
NumRay  = length(ISelVec);
if NumRay ~= 1845
    error('build_ngst_optics_lom:RayCountMismatch', ...
          '期望生成 1845 根光线，实际生成 %d 根。', NumRay);
end

RMaxGrid = sqrt(585.0);
UYVec    = ISelVec / RMaxGrid;
UZVec    = JSelVec / RMaxGrid;

% 入瞳坐标 (D_eff = 7.2 m) 与出瞳光斑坐标 (D_ep = 6 cm, 图 2.43)
PupYVec = REff * UYVec;
PupZVec = REff * UZVec;
SptYVec = REp  * UYVec;
SptZVec = REp  * UZVec;

% 光线归属至主镜 9 瓣 (Nodes 900..908, 索引 1..9)
RadPupVec    = sqrt(PupYVec.^2 + PupZVec.^2);
RayPetIdxVec = ones(NumRay, 1);
MaskOut      = (RadPupVec > RCtrPet);
AngOutVec    = atan2(PupZVec(MaskOut), PupYVec(MaskOut));
AngShiftVec  = mod(AngOutVec + pi / 8.0, 2.0 * pi);
SecIdxVec    = floor(AngShiftVec / (pi / 4.0)) + 1;
SecIdxVec(SecIdxVec > 8) = 8;
RayPetIdxVec(MaskOut)    = SecIdxVec + 1;
RayPetIdVec              = NodIdVec(RayPetIdxVec)';

% =========================================================================
% 3. 共轴无像差 Korsch TMA 二次曲面处方 (PM -> SM -> TM -> FSM -> FP)
% =========================================================================
XPm = 0.0;
CPm = 1.0 / 20.0;
KPm = -1.0;

XSm   = 9.0;
S2    = 10.0 - XSm;
S2p   = 9.0;
M2    = S2p / S2;
FCass = FPm * M2;
CSm   = 0.5 * (1.0 / S2 - 1.0 / S2p);
ESm   = (M2 + 1.0) / (M2 - 1.0);
KSm   = -(ESm^2);

% 三级镜 TM 有限孔径焦距微调，使全孔径刚体倾斜质心焦距精确等于 F_eff = 192.0 m
M3  = FEff / FCass;
HCs = 1e-30;

VRyCalVec = zeros(74, 1);
for NodIdx = 1:11
    RcVec   = NodCoordMat(NodIdx, :)';
    BaseIdx = (NodIdx - 1) * 6;
    VRyCalVec(BaseIdx + (1:3)) = [RcVec(3); 0.0; -RcVec(1)];
    VRyCalVec(BaseIdx + 5)     = 1.0;
end

Geom = struct();
Geom.n_rays        = NumRay;
Geom.x_ref         = 12.0;
Geom.pupil_y       = PupYVec';
Geom.pupil_z       = PupZVec';
Geom.ray_petal_idx = RayPetIdxVec';
Geom.node_coords   = NodCoordMat;
Geom.x_PM  = XPm;  Geom.c_PM  = CPm;  Geom.K_PM  = KPm;
Geom.x_SM  = XSm;  Geom.c_SM  = CSm;  Geom.K_SM  = KSm;

for CalIdx = 1:4
    S3 = 1.15;
    for ItIdx = 1:30
        S3p      = M3 * S3;
        InvF3    = 1.0 / S3 + 1.0 / S3p;
        P3       = 10.0 + S3;
        InvP3p   = InvF3 - 1.0 / P3;
        P3p      = 1.0 / InvP3p;
        FVal     = S3p - P3p - LEp;
        DInvF3   = -(1.0 + 1.0 / M3) / (S3^2);
        DInvP3p  = DInvF3 + 1.0 / (P3^2);
        DP3p     = -(P3p^2) * DInvP3p;
        DFVal    = M3 - DP3p;
        S3       = S3 - FVal / DFVal;
        if abs(FVal) < 1e-15
            break;
        end
    end
    S3p  = M3 * S3;
    XTm  = -S3;
    CTm  = 0.5 * (1.0 / S3 + 1.0 / S3p);
    ETm  = (M3 - 1.0) / (M3 + 1.0);
    KTm  = -(ETm^2);
    P3   = 10.0 + S3;
    P3p  = 1.0 / (1.0 / S3 + 1.0 / S3p - 1.0 / P3);
    XFsm = XTm + P3p;
    XFp  = XFsm - LEp;

    Geom.x_TM  = XTm;  Geom.c_TM  = CTm;  Geom.K_TM  = KTm;
    Geom.x_FSM = XFsm;
    Geom.x_FP  = XFp;

    [CentCalVec, ~] = trace_korsch_tma(1i * HCs * VRyCalVec, Geom);
    FEffCur = abs(imag(CentCalVec(2)) / HCs);
    if abs(FEffCur - FEff) / FEff < 1e-13
        break;
    end
    M3 = M3 * (FEff / FEffCur);
end

% =========================================================================
% 4. 标称零扰动光线追迹与复步微分灵敏度 K1/K3
%    式(2.143)/(4.10): 线性光学灵敏度与 FSM 耦合 K2
% =========================================================================
Y2NomVec = zeros(74, 1);
[CentNomVec, WfeNomVec, EpYNomVec, EpZNomVec] = trace_korsch_tma(Y2NomVec, Geom);

NumY2     = 74;
SensK1Mat = zeros(2, NumY2);
SensK3Mat = zeros(NumRay, NumY2);

% 复步微分 (h=1e-30) 求导光学 DOF (1:66, 73:74), 67:72 (ACS) 严格保持零列
ActColVec = [1:66, 73:74];
for IdxC = 1:length(ActColVec)
    ColIdx         = ActColVec(IdxC);
    PertVec        = zeros(NumY2, 1);
    PertVec(ColIdx) = 1i * HCs;
    [CentPertVec, WfePertVec] = trace_korsch_tma(PertVec, Geom);

    dCentVec = imag(CentPertVec) / HCs;
    dOpdVec  = imag(WfePertVec)  / HCs;

    % 逐列扣除 1845 根光线的平均活塞 (piston)
    dOpdVec = dOpdVec - mean(dOpdVec);

    SensK1Mat(:, ColIdx) = dCentVec;
    SensK3Mat(:, ColIdx) = dOpdVec;
end

SensK1Mat(:, 67:72) = 0.0;
SensK3Mat(:, 67:72) = 0.0;

% 式(2.143)/(4.10): FSM 闭环耦合增益 K2 = -inv(K12) [rad/m], 满足 K12*K2 = -I_2
SensK11Mat   = SensK1Mat(:, 1:72);
SensK12Mat   = SensK1Mat(:, 73:74);
GainK2Mat    = -inv(SensK12Mat);
GainK2LosMat = GainK2Mat * FEff;

% =========================================================================
% 5. 式(2.139)-(2.140): Ch. 2.4.3 关键节点简化 OPD/WFT 线性估算矩阵
% =========================================================================
OpdKeyMat     = zeros(1, NumY2);
OpdKeyMat(1)  = -2.0; % Node 900 dx
OpdKeyMat(61) =  2.0; % Node 829 dx
OpdKeyMat(55) = -1.0; % Node 825 dx

WftKeyMat = zeros(2, NumY2);
PetWtVec  = zeros(9, 1);
for PetIdx = 1:9
    PetWtVec(PetIdx) = sum(RayPetIdxVec == PetIdx) / NumRay;
end
for PetIdx = 1:9
    BaseIdx = (PetIdx - 1) * 6;
    WftKeyMat(1, BaseIdx + 2) = -PetWtVec(PetIdx) / FPm; % dy_PM -> Y_det
    WftKeyMat(1, BaseIdx + 6) =  2.0 * PetWtVec(PetIdx); % rz_PM -> Y_det
    WftKeyMat(2, BaseIdx + 3) = -PetWtVec(PetIdx) / FPm; % dz_PM -> Z_det
    WftKeyMat(2, BaseIdx + 5) = -2.0 * PetWtVec(PetIdx); % ry_PM -> Z_det
end
WftKeyMat(1, 62) =  (1.0 - 1.0 / M2) / FPm; % dy_SM
WftKeyMat(1, 66) = -2.0 * (S2 / FPm);       % rz_SM
WftKeyMat(2, 63) =  (1.0 - 1.0 / M2) / FPm; % dz_SM
WftKeyMat(2, 65) =  2.0 * (S2 / FPm);       % ry_SM
WftKeyMat(1, 56) =  (1.0 / M2) / FPm;       % dy_ISIM
WftKeyMat(2, 57) =  (1.0 / M2) / FPm;       % dz_ISIM

% =========================================================================
% 6. 封装输出结构体 lom (保持所有字段名严格不变)
% =========================================================================
lom = struct();
lom.K1          = SensK1Mat;
lom.K11         = SensK11Mat;
lom.K12         = SensK12Mat;
lom.K2          = GainK2Mat;
lom.K2_los      = GainK2LosMat;
lom.K2_unit_note = ['K2 = -inv(K12) [rad/m] satisfies K12*K2 = -I_2 (Eq. 4.10); ', ...
                    'K2_los = K2*F_eff [rad/rad_LOS] has magnitude k_opt/2 = 60.'];
lom.K3          = SensK3Mat;
lom.K3_nm       = SensK3Mat * 1e9;

lom.n_rays      = NumRay;
lom.n_y2        = NumY2;
lom.n_opt_nodes = 11;

lom.D_outer     = DOut;
lom.D_eff       = DEff;
lom.f_PM        = FPm;
lom.R_PM        = RPm;
lom.F_eff       = FEff;
lom.D_ep        = DEp;
lom.k_opt       = KOpt;
lom.L_ep        = LEp;

lom.rad2mas     = ((180.0 / pi) * 3600.0 * 1000.0) / FEff; % 焦面质心 [m] -> 天球视线角 [mas]
lom.m2nm        = 1e9;                                     % OPD [m] -> [nm]

lom.spot_y          = SptYVec;
lom.spot_z          = SptZVec;
lom.spot_y_traced   = real(EpYNomVec.');
lom.spot_z_traced   = real(EpZNomVec.');
lom.pupil_y         = PupYVec;
lom.pupil_z         = PupZVec;
lom.ray_petal_id    = RayPetIdVec;
lom.ray_petal_idx   = RayPetIdxVec;
lom.node_ids        = NodIdVec;
lom.node_coords     = NodCoordMat;

lom.C_nom           = real(CentNomVec);
lom.W_nom_rms       = sqrt(mean((real(WfeNomVec) - mean(real(WfeNomVec))).^2));

Presc = struct();
Presc.PM  = struct('x_v', XPm,  'c', CPm, 'K', KPm, 'f', FPm, 'R', RPm);
Presc.SM  = struct('x_v', XSm,  'c', CSm, 'K', KSm, 'm2', M2, 'x_cass', 0.0);
Presc.TM  = struct('x_v', XTm,  'c', CTm, 'K', KTm, 'm3', M3, 's3', S3, 's3p', S3p);
Presc.FSM = struct('x_v', XFsm, 'L_ep', LEp);
Presc.FP  = struct('x_v', XFp);
lom.prescription = Presc;

lom.K_opd_key = OpdKeyMat;
lom.K_wft_key = WftKeyMat;
lom.estimate_key_node_opd_wft = @(y2_in) eval_key_node_opd_wft(y2_in, OpdKeyMat, WftKeyMat, FPm, DEff);
end

% =========================================================================
% 局部辅助函数 (MATLAB R2015a 函数文件内局部函数标准语法, 支持复步微分)
% =========================================================================

function [CentVec, OpdVec, EpYVec, EpZVec] = trace_korsch_tma(Y2Vec, Geom)
% TRACE_KORSCH_TMA 对 1845 根光线执行三维几何光线追迹 (PM -> SM -> TM -> FSM -> FP)

NumRay = Geom.n_rays;

PosMat = [Geom.x_ref * ones(1, NumRay); Geom.pupil_y; Geom.pupil_z];
DirMat = [-ones(1, NumRay); zeros(1, NumRay); zeros(1, NumRay)];
OplVec = zeros(1, NumRay);

% 1. 主镜 PM (9 分块花瓣, Nodes 900..908, y2(1:54))
PosPmMat = zeros(3, NumRay);
DirPmMat = zeros(3, NumRay);
OplPmVec = zeros(1, NumRay);
for PetIdx = 1:9
    Mask = (Geom.ray_petal_idx == PetIdx);
    if any(Mask)
        Idx6   = (PetIdx - 1) * 6 + (1:6);
        TrVec  = Y2Vec(Idx6(1:3));
        RotVec = Y2Vec(Idx6(4:6));
        P0Vec  = Geom.node_coords(PetIdx, :).';
        [PosSub, DirSub, OplSub] = intersect_and_reflect_conic( ...
            PosMat(:, Mask), DirMat(:, Mask), OplVec(Mask), ...
            Geom.x_PM, Geom.c_PM, Geom.K_PM, P0Vec, TrVec, RotVec);
        PosPmMat(:, Mask) = PosSub;
        DirPmMat(:, Mask) = DirSub;
        OplPmVec(Mask)    = OplSub;
    end
end
PosMat = PosPmMat; DirMat = DirPmMat; OplVec = OplPmVec;

% 2. 次镜 SM (Node 829, y2(61:66))
TrSmVec  = Y2Vec(61:63);
RotSmVec = Y2Vec(64:66);
P0SmVec  = Geom.node_coords(11, :).';
[PosMat, DirMat, OplVec] = intersect_and_reflect_conic( ...
    PosMat, DirMat, OplVec, Geom.x_SM, Geom.c_SM, Geom.K_SM, P0SmVec, TrSmVec, RotSmVec);

% 3. 三级镜 TM (位于 ISIM Node 825, y2(55:60))
TrIsimVec  = Y2Vec(55:57);
RotIsimVec = Y2Vec(58:60);
P0IsimVec  = Geom.node_coords(10, :).';
[PosMat, DirMat, OplVec] = intersect_and_reflect_conic( ...
    PosMat, DirMat, OplVec, Geom.x_TM, Geom.c_TM, Geom.K_TM, P0IsimVec, TrIsimVec, RotIsimVec);

% 4. 快摆镜 FSM (刚性安装于 ISIM Node 825, 叠加主动双轴偏转 y2(73:74))
RIsimMat   = euler_rot_mat(RotIsimVec);
RFsmRelMat = euler_rot_mat([0.0; Y2Vec(73); Y2Vec(74)]);
RFsmTotMat = RIsimMat * RFsmRelMat;
PFsmNomVec = [Geom.x_FSM; 0.0; 0.0];
PFsmCurVec = P0IsimVec + TrIsimVec + RIsimMat * (PFsmNomVec - P0IsimVec);

PosRelFsmMat = bsxfun(@minus, PosMat, PFsmCurVec);
PosLocFsmMat = RFsmTotMat.' * PosRelFsmMat;
DirLocFsmMat = RFsmTotMat.' * DirMat;

TFsmVec      = -PosLocFsmMat(1, :) ./ DirLocFsmMat(1, :);
PosHitFsmMat = PosLocFsmMat + bsxfun(@times, DirLocFsmMat, TFsmVec);

EpYVec = PosHitFsmMat(2, :);
EpZVec = PosHitFsmMat(3, :);

DirRefFsmMat       = DirLocFsmMat;
DirRefFsmMat(1, :) = -DirRefFsmMat(1, :);

PosMat = PosMat + bsxfun(@times, DirMat, TFsmVec);
DirMat = RFsmTotMat * DirRefFsmMat;
OplVec = OplVec + TFsmVec;

% 5. 最终焦面 FP (刚性安装于 ISIM Node 825, 局部平面 x_loc = x_FP)
PosLocFpMat = bsxfun(@plus, RIsimMat.' * bsxfun(@minus, PosMat, P0IsimVec + TrIsimVec), P0IsimVec);
DirLocFpMat = RIsimMat.' * DirMat;

TFpVec      = (Geom.x_FP - PosLocFpMat(1, :)) ./ DirLocFpMat(1, :);
PosHitFpMat = PosLocFpMat + bsxfun(@times, DirLocFpMat, TFpVec);
OplFpVec    = OplVec + TFpVec;

CentVec = [mean(PosHitFpMat(2, :)); mean(PosHitFpMat(3, :))];

F0Vec  = [Geom.x_FP; 0.0; 0.0];
DFpMat = bsxfun(@minus, F0Vec, PosHitFpMat);
OpdVec = (OplFpVec + sum(DFpMat .* DirLocFpMat, 1)).';
end

function [PosOutMat, DirOutMat, OplOutVec] = intersect_and_reflect_conic(PosMat, DirMat, OplVec, Xv, Curv, ConicK, P0Vec, TrVec, RotVec)
% INTERSECT_AND_REFLECT_CONIC 向量化三维二次曲面求交与精确反射 (支持复步微分)

RotMat    = euler_rot_mat(RotVec);
PosLocMat = bsxfun(@plus, RotMat.' * bsxfun(@minus, PosMat, P0Vec + TrVec), P0Vec);
DirLocMat = RotMat.' * DirMat;

Dx0Vec = PosLocMat(1, :) - Xv;
Y0Vec  = PosLocMat(2, :);
Z0Vec  = PosLocMat(3, :);
DxVec  = DirLocMat(1, :);
DyVec  = DirLocMat(2, :);
DzVec  = DirLocMat(3, :);

K1Val = 1.0 + ConicK;
AVec  = -Curv * K1Val * (DxVec.^2) - Curv * (DyVec.^2 + DzVec.^2);
BVec  = 2.0 * DxVec - 2.0 * Curv * K1Val * (Dx0Vec .* DxVec) - 2.0 * Curv * (Y0Vec .* DyVec + Z0Vec .* DzVec);
CVec  = 2.0 * Dx0Vec - Curv * K1Val * (Dx0Vec.^2) - Curv * (Y0Vec.^2 + Z0Vec.^2);

NumCol = size(PosMat, 2);
TVec   = zeros(1, NumCol);

LinMask = (abs(real(AVec)) < 1e-14);
if any(LinMask)
    TVec(LinMask) = -CVec(LinMask) ./ BVec(LinMask);
end

QuadMask = ~LinMask;
if any(QuadMask)
    AqVec   = AVec(QuadMask);
    BqVec   = BVec(QuadMask);
    CqVec   = CVec(QuadMask);
    DiscVec = sqrt(BqVec.^2 - 4.0 * AqVec .* CqVec);
    T1Vec   = (-BqVec - DiscVec) ./ (2.0 * AqVec);
    T2Vec   = (-BqVec + DiscVec) ./ (2.0 * AqVec);

    X1Vec   = real(PosLocMat(1, QuadMask) + T1Vec .* DxVec(QuadMask));
    X2Vec   = real(PosLocMat(1, QuadMask) + T2Vec .* DxVec(QuadMask));

    Use1Mask       = (abs(X1Vec - Xv) <= abs(X2Vec - Xv));
    TqVec          = T2Vec;
    TqVec(Use1Mask) = T1Vec(Use1Mask);
    TVec(QuadMask) = TqVec;
end

PosHitMat = PosLocMat + bsxfun(@times, DirLocMat, TVec);
DxHitVec  = PosHitMat(1, :) - Xv;
NxVec     = 2.0 - 2.0 * Curv * K1Val * DxHitVec;
NyVec     = -2.0 * Curv * PosHitMat(2, :);
NzVec     = -2.0 * Curv * PosHitMat(3, :);
NNormVec  = sqrt(NxVec.^2 + NyVec.^2 + NzVec.^2);
NLocMat   = [NxVec ./ NNormVec; NyVec ./ NNormVec; NzVec ./ NNormVec];

DnVec     = sum(DirLocMat .* NLocMat, 1);
DirRefMat = DirLocMat - bsxfun(@times, NLocMat, 2.0 * DnVec);

PosOutMat = PosMat + bsxfun(@times, DirMat, TVec);
DirOutMat = RotMat * DirRefMat;
OplOutVec = OplVec + TVec;
end

function RotMat = euler_rot_mat(AngVec)
% EULER_ROT_MAT 由 [rx; ry; rz] 构造三维正交旋转矩阵 R = Rz*Ry*Rx
AngX = AngVec(1);
AngY = AngVec(2);
AngZ = AngVec(3);

Cx = cos(AngX); Sx = sin(AngX);
Cy = cos(AngY); Sy = sin(AngY);
Cz = cos(AngZ); Sz = sin(AngZ);

RxMat = [1.0, 0.0, 0.0; 0.0, Cx, -Sx; 0.0, Sx, Cx];
RyMat = [Cy, 0.0, Sy; 0.0, 1.0, 0.0; -Sy, 0.0, Cy];
RzMat = [Cz, -Sz, 0.0; Sz, Cz, 0.0; 0.0, 0.0, 1.0];

RotMat = RzMat * RyMat * RxMat;
end

function Est = eval_key_node_opd_wft(Y2InVec, OpdKeyMat, WftKeyMat, FPm, DEff)
% EVAL_KEY_NODE_OPD_WFT 式(2.139)-(2.140): 关键节点简化 OPD 与 WFT 估算
Y2ColVec              = Y2InVec(:);
Est                   = struct();
Est.opd_axial_m       = OpdKeyMat * Y2ColVec;
DespaceVal            = Y2ColVec(61) - Y2ColVec(1);
FNumEff               = FPm / DEff;
Est.opd_defocus_rms_m = abs(DespaceVal) / (16.0 * sqrt(3.0) * (FNumEff^2));
WftVec                = WftKeyMat * Y2ColVec;
Est.wft_y_rad         = WftVec(1);
Est.wft_z_rad         = WftVec(2);
Est.wft_mag_rad       = sqrt(WftVec(1)^2 + WftVec(2)^2);
end
