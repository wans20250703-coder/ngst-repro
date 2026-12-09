function model = build_3dof_model(params)
% BUILD_3DOF_MODEL 构建论文第 2 章 3-DOF 空间光机基准集成模型
%
% 功能简述:
%   建立三质量块桁架光机基准系统的物理动力学矩阵、质量归一化模态模型、光学
%   光程差 (OPD) 与激光测距传感输出矩阵、低通/带通扰动成形滤波器、PD+一阶延迟
%   光学控制器，以及四种标准集成状态空间系统 (ozw, ozd, czw, czd)。
% 对应论文:
%   de Weck & Miller (1999) Ch. 2.1.1–2.6.1, 式 (2.3a), (2.13)–(2.21),
%   (2.52)–(2.53), (2.151)–(2.160) 及表 2.1。
% 输入:
%   params - 可选参数覆盖结构体（字段涵盖 m, E, A_cs, l0, k, zeta_flex, w_acs,
%            zeta_acs, w_RO, w_RU, dist_filter, sc, Kp, Kd, tau_d, strict_proper_pole）
% 输出:
%   model  - 3-DOF 完整光机模型结构体（含物理/模态/传感/扰动/控制矩阵及 4 种集成系统）
% 兼容声明:
%   严格兼容 MATLAB R2015a 及 GNU Octave 7.3+（单文件单函数、单引号语法）。

%% 1. 基准物理与控制参数初始化（表 2.1）
p = struct();
p.m = 200.0;                 % 基准质量 [kg], m1 = m3 = m, m2 = 4m
p.E = 71e9;                  % 铝桁架弹性模量 [N/m^2]
p.A_cs = 0.001;              % 桁架等效截面积 [m^2]
p.l0 = 10.0;                 % 参考臂长 [m]
p.k = p.E * p.A_cs / p.l0;   % 等效轴向刚度 7.1e6 [N/m]
p.zeta_flex = 0.005;         % 柔性模态阻尼比 (第 2、3 阶模态)
p.w_acs = 2 * pi * 1.0;      % 模拟 ACS 刚体稳定化角频率 1 Hz [rad/s]
p.zeta_acs = 0.707;          % 模拟 ACS 临界阻尼比
p.w_RO = 200 * pi;           % 低通扰动截止角频率 100 Hz [rad/s]
p.w_RU = 2 * pi * 1.0;       % 带通扰动高通转折角频率 [rad/s]
p.dist_filter = 'LPF';       % 扰动滤波器类型: 'LPF' 或 'BPF'
p.sc = 1e9;                  % 光学/传感单位换算系数 [nm/m]
p.Kp = 0.01;                 % PD 控制器比例增益幅值 (p.109)
p.Kd = 0.05;                 % PD 控制器微分增益幅值 (p.109)
p.tau_d = 0.1;               % 微分环节一阶延迟时间常数 [s]
p.strict_proper_pole = 0;    % >0 时追加高频极点以严格真化控制器 (Dc = 0)

if nargin >= 1 && isstruct(params)
    fldNames = fieldnames(params);
    for fldIdx = 1:length(fldNames)
        fldStr = fldNames{fldIdx};
        p.(fldStr) = params.(fldStr);
    end
    % 若仅覆盖几何/材料参数而未显式指定 k，则按轴向拉压刚度重算 k
    if ~isfield(params, 'k') && (isfield(params, 'E') || isfield(params, 'A_cs') || isfield(params, 'l0'))
        p.k = p.E * p.A_cs / p.l0;
    end
end

%% 2. 物理质量与刚度矩阵（式 2.3a）
% 式(2.3a): 三自由度串联集中质量阵 M 与三对角刚度阵 K
massMat = diag([p.m, 4 * p.m, p.m]);
stiffMat = [ p.k,   -p.k,   0;
            -p.k,  2*p.k, -p.k;
             0,     -p.k,  p.k];

%% 3. 模态振型质量归一化与结构状态矩阵（式 2.13–2.21）
% 式(2.13)–(2.21): 原始振型矩阵与质量归一化振型 Phi = Phi_raw * M_tilde^(-1/2)
phiRawMat = [1,  1,  2;
             1,  0, -1;
             1, -1,  2];
modalMassMat = phiRawMat' * massMat * phiRawMat;
phiMat = phiRawMat * diag(1 ./ sqrt(diag(modalMassMat)));

% 式(2.14): 固有角频率 omega = sqrt(lambda) 与频率 Feq = omega / (2*pi)
eigValVec = diag(phiMat' * stiffMat * phiMat);
eigValVec(1) = 0.0;
angFeqRawVec = sqrt(eigValVec);
feqHzRawVec = angFeqRawVec / (2 * pi);

% 未施加 ACS 刚体稳定化时的病态结构状态矩阵 Ap_unstab（含零特征值）
ApUnstabMat = [zeros(3, 3), eye(3);
               -diag(angFeqRawVec.^2), -2 * diag([p.zeta_flex, p.zeta_flex, p.zeta_flex] .* angFeqRawVec')];

% 式(2.160): 引入 1 Hz / 0.707 模拟 ACS 刚体稳定化后的结构状态矩阵 Ap
angFeqVec = [p.w_acs; angFeqRawVec(2); angFeqRawVec(3)];
dampVec = [p.zeta_acs; p.zeta_flex; p.zeta_flex];
ApMat = [zeros(3, 3), eye(3);
         -diag(angFeqVec.^2), -2 * diag(dampVec .* angFeqVec)];

%% 4. 扰动与控制输入影响矩阵（式 2.52–2.53, 2.151–2.154）
% 外部微振动扰动作用于中心质量块 m2，控制力作用于 m2 与 m3 之间
betaDistVec = [0; 1; 0];
BwMat = [zeros(3, 1); phiMat' * betaDistVec];

betaCtrlVec = [0; -1; 1];
BuMat = [zeros(3, 1); phiMat' * betaCtrlVec];

%% 5. 光学性能输出矩阵 Cz 与激光测距传感矩阵 Cy
% 式(2.53): 光学光程差 OPD z = sc * (-x1 + 2*x2 - x3)，激光传感 y = 2*z
CzxMat = p.sc * [-1, 2, -1];
CzMat = [CzxMat * phiMat, zeros(1, 3)];

CyxMat = p.sc * [2, -4, 2];
CyMat = [CyxMat * phiMat, zeros(1, 3)];

%% 6. 扰动成形滤波器（Ch. 2.4.1）
if strcmpi(p.dist_filter, 'LPF')
    % 一阶低通扰动成形滤波器: G_d(s) = w_RO / (s + w_RO)
    AdMat = -p.w_RO;
    BdMat = 1.0;
    CdMat = p.w_RO;
    DdMat = 0.0;
elseif strcmpi(p.dist_filter, 'BPF')
    % 二阶带通扰动成形滤波器: G_d(s) = w_RO*s / ((s + w_RU)*(s + w_RO))
    AdMat = [-(p.w_RU + p.w_RO), -(p.w_RU * p.w_RO);
              1.0,                 0.0];
    BdMat = [1.0; 0.0];
    CdMat = [p.w_RO, 0.0];
    DdMat = 0.0;
else
    error('Unsupported dist_filter: %s', p.dist_filter);
end

%% 7. 激光测距 PD + 一阶延迟控制器（Ch. 2.5.1, p.109）
if p.strict_proper_pole <= 0
    % 负反馈 PD+延迟控制器: K(s) = -(Kp + Kd*s/(tau_d*s + 1))
    AcMat = -1.0 / p.tau_d;
    BcMat = 1.0;
    CcMat = p.Kd / (p.tau_d^2);
    DcMat = -(p.Kp + p.Kd / p.tau_d);
else
    % 追加高频极点 w_hf 消去直接前馈项 Dc，形成严格真二阶控制器
    hfPoleFeq = p.strict_proper_pole;
    numA1 = -hfPoleFeq * (p.Kp * p.tau_d + p.Kd) / p.tau_d;
    numA0 = -hfPoleFeq * p.Kp / p.tau_d;
    denB1 = (1.0 / p.tau_d) + hfPoleFeq;
    denB0 = hfPoleFeq / p.tau_d;
    AcMat = [-denB1, -denB0; 1.0, 0.0];
    BcMat = [1.0; 0.0];
    CcMat = [numA1, numA0];
    DcMat = 0.0;
end

%% 8. 装配 4 种标准集成状态空间系统（Ch. 2.6.1）
distStateNum = size(AdMat, 1);
plantStateNum = size(ApMat, 1);
ctrlStateNum = size(AcMat, 1);

% 开环结构对象 SYS_ozw (w -> z)
ozw.A = ApMat;
ozw.B = BwMat;
ozw.C = CzMat;
ozw.D = 0.0;

% 开环增广扰动系统 SYS_ozd (d -> z)
ozd.A = [AdMat,            zeros(distStateNum, plantStateNum);
         BwMat * CdMat,    ApMat];
ozd.B = [BdMat; BwMat * DdMat];
ozd.C = [zeros(1, distStateNum), CzMat];
ozd.D = 0.0;

% 闭环结构控制系统 SYS_czw (w -> z)
czw.A = [ApMat + BuMat * DcMat * CyMat, BuMat * CcMat;
         BcMat * CyMat,                 AcMat];
czw.B = [BwMat; zeros(ctrlStateNum, 1)];
czw.C = [CzMat, zeros(1, ctrlStateNum)];
czw.D = 0.0;

% 闭环全增广光机系统 SYS_czd (d -> z)
czd.A = [AdMat,                         zeros(distStateNum, plantStateNum), zeros(distStateNum, ctrlStateNum);
         BwMat * CdMat,                 ApMat + BuMat * DcMat * CyMat,      BuMat * CcMat;
         zeros(ctrlStateNum, distStateNum), BcMat * CyMat,                  AcMat];
czd.B = [BdMat; BwMat * DdMat; zeros(ctrlStateNum, 1)];
czd.C = [zeros(1, distStateNum), CzMat, zeros(1, ctrlStateNum)];
czd.D = 0.0;

%% 9. 封装输出结构体（保持跨模块字段名不变）
model = struct();
model.params = p;
model.M = massMat; model.K = stiffMat; model.M_modal = modalMassMat; model.Phi = phiMat;
model.omega_raw = angFeqRawVec; model.freq_hz_raw = feqHzRawVec;
model.omega = angFeqVec; model.zeta = dampVec;
model.Ap_unstab = ApUnstabMat; model.Ap = ApMat;
model.Bw = BwMat; model.Bu = BuMat; model.beta_w = betaDistVec; model.beta_u = betaCtrlVec;
model.Czx = CzxMat; model.Cyx = CyxMat; model.Cz = CzMat; model.Cy = CyMat;
model.Ad = AdMat; model.Bd = BdMat; model.Cd = CdMat; model.Dd = DdMat;
model.Ac = AcMat; model.Bc = BcMat; model.Cc = CcMat; model.Dc = DcMat;
model.ozw = ozw; model.ozd = ozd; model.czw = czw; model.czd = czd;
end
