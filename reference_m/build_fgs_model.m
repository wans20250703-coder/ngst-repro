function fgs = build_fgs_model(timInt, opts)
% BUILD_FGS_MODEL 构建 NGST 精细导星传感器 (FGS) 噪声等效角与成形滤波器模型 (SYS_d3)
%
% 论文章节与公式出处:
%   de Weck & Miller (1999), Ch. 2.3.6 (p.89-94, 式 2.121-2.130, 图 2.36-2.38)
%   - 式(2.121)/(2.127): FGS 光子噪声 NEA 与焦面位移换算
%   - 式(2.129)/(2.130): 2 通道统计独立一阶低通成形滤波器 SYS_d3 (B_d3 = eye(2))
%
% 输入:
%   timInt - FGS 积分时间 [s] (默认 0.030 s / 33.33 Hz; 改进 0.020 s / 50 Hz)
%   opts   - 可选物理参数覆盖结构体 (Ro, QE, D, lambda, BP, Tr, M, F_eff)
%
% 输出:
%   fgs    - 结构体，包含物理参数、NEA 评估句柄、三套单位状态空间矩阵与单边 Hz PSD 句柄

if nargin < 1 || isempty(timInt)
    timInt = 0.030;
end
if nargin < 2 || isempty(opts)
    opts = struct();
end
if timInt <= 0
    error('build_fgs_model:InvalidTint', '积分时间 T_int 必须为正数。');
end

%% 1. 基准物理参数（Ch. 2.3.6）
readNoise = 30.0;        % 读出噪声 Ro [e-]
qEff      = 0.8;         % 探测器量子效率 QE [-]
apDiam    = 8.0;         % 主镜口径 D [m]
wavLen    = 2.2e-6;      % K 波段中心波长 lambda [m]
bandPass  = 0.25 * 2.2;  % 带宽 BP = 0.55 um (对应 +/-25% 带宽) [um]
optTr     = 0.6;         % 光学透过率 Tr [-]
starMag   = 16.5;        % K 波段导星星等 M [mag]
focEff    = 24.0 * apDiam; % 系统有效焦距 f/24 * 8 m = 192 m [m]

if isfield(opts, 'Ro'),     readNoise = opts.Ro;     end
if isfield(opts, 'QE'),     qEff      = opts.QE;     end
if isfield(opts, 'D'),      apDiam    = opts.D;      end
if isfield(opts, 'lambda'), wavLen    = opts.lambda; end
if isfield(opts, 'BP'),     bandPass  = opts.BP;     end
if isfield(opts, 'Tr'),     optTr     = opts.Tr;     end
if isfield(opts, 'M'),      starMag   = opts.M;      end
if isfield(opts, 'F_eff'),  focEff    = opts.F_eff;  end

apArea   = 0.25 * pi * (apDiam ^ 2);                 % 集光面积 A_p [m^2]
gnSlope  = (16.0 / (3.0 * pi)) * (apDiam / wavLen);  % 质心斜率 k [rad^-1]
radToMas = (180.0 / pi) * 3600.0 * 1000.0;           % 弧度到毫角秒换算 [mas/rad]

%% 2. 式(2.121)/(2.122): 标定零星等 K 波段光子通量常数 P_H 与底噪项（复现图 2.36）
% 基准标定锚点: T_int = [5, 30, 50] ms -> NEA = [6.30, 2.35, 1.90] mas
apAreaNom = 0.25 * pi * (8.0 ^ 2);
gnNom     = (16.0 / (3.0 * pi)) * (8.0 / 2.2e-6);
facNom    = (10 ^ (-0.4 * 16.5)) * apAreaNom * (0.25 * 2.2) * 0.8 * 0.6;
sclNom    = radToMas / gnNom;

timCalVec = [0.005; 0.030; 0.050];
neaCalVec = [6.30;  2.35;  1.90];
matCal    = [ones(3, 1), 1.0 ./ timCalVec, 1.0 ./ (timCalVec .^ 2)];
coefVec   = matCal \ (neaCalVec .^ 2);

neRateNom  = (sclNom ^ 2) / coefVec(2);
fluxConst  = neRateNom / facNom;                                      % P_H [photons/(s*m^2*um)]
roWeight   = coefVec(3) * (neRateNom ^ 2) / ((sclNom ^ 2) * (30.0 ^ 2)); % 等效读出权重 c_ro [-]
errCentMas = sqrt(max(0.0, coefVec(1)));                              % 质心/像素化底噪 [mas]
errCentRad = errCentMas / radToMas;                                   % 质心底噪 [rad]

%% 3. 式(2.121)/(2.127): FGS 光子噪声 NEA 与焦面位移向量化句柄
fluxRate   = fluxConst * (10 ^ (-0.4 * starMag)) * apArea * bandPass * qEff * optTr;
evalNeFn   = @(timS) fluxRate .* timS;
evalNeaRad = @(timS) sqrt((evalNeFn(timS) + roWeight * (readNoise ^ 2)) ./ ...
    ((gnSlope .* evalNeFn(timS)) .^ 2) + errCentRad ^ 2);
evalNeaMas = @(timS) evalNeaRad(timS) .* radToMas;
evalNeaMet = @(timS) evalNeaRad(timS) .* focEff;

neCur     = evalNeFn(timInt);
neaRadCur = evalNeaRad(timInt);
neaMasCur = evalNeaMas(timInt);
neaMetCur = evalNeaMet(timInt);

%% 4. 式(2.129)/(2.130): 构建 2 通道统计独立一阶低通成形滤波器 SYS_d3
% 采用 B_d3 = eye(2) 对应两路独立单位白噪声，避免共享标量噪声引入人为互相关
feqFgs   = 1.0 / timInt;
omgFgs   = 2.0 * pi / timInt;
gnNeaMas = sqrt(2.0 * (neaMasCur ^ 2) * omgFgs);
gnNeaRad = sqrt(2.0 * (neaRadCur ^ 2) * omgFgs);
gnNeaMet = sqrt(2.0 * (neaMetCur ^ 2) * omgFgs);

matA     = -omgFgs * eye(2);
matB     = eye(2);
matCMas  = gnNeaMas * eye(2);
matCRad  = gnNeaRad * eye(2);
matCMet  = gnNeaMet * eye(2);
matD     = zeros(2, 2);

%% 5. 单边 Hz PSD 函数句柄（2x2 对角阵，S_one(f) = 2*k_NEA^2 / ((2*pi*f)^2 + w_FGS^2) * I_2）
psdOneMas = @(feqHz) (2.0 * (gnNeaMas ^ 2) / (((2.0 * pi * feqHz) ^ 2) + (omgFgs ^ 2))) * eye(2);
psdOneRad = @(feqHz) (2.0 * (gnNeaRad ^ 2) / (((2.0 * pi * feqHz) ^ 2) + (omgFgs ^ 2))) * eye(2);
psdOneMet = @(feqHz) (2.0 * (gnNeaMet ^ 2) / (((2.0 * pi * feqHz) ^ 2) + (omgFgs ^ 2))) * eye(2);
psdInOne  = @(feqHz) 2.0 * eye(2);

%% 6. 封装输出结构体（所有外部字段名保持严格不变）
prmOut = struct();
prmOut.Ro             = readNoise;
prmOut.QE             = qEff;
prmOut.D              = apDiam;
prmOut.lambda         = wavLen;
prmOut.BP             = bandPass;
prmOut.Tr             = optTr;
prmOut.M              = starMag;
prmOut.F_eff          = focEff;
prmOut.A_p            = apArea;
prmOut.k              = gnSlope;
prmOut.rad2mas        = radToMas;
prmOut.P_H            = fluxConst;
prmOut.c_ro           = roWeight;
prmOut.sigma_cent_mas = errCentMas;
prmOut.sigma_cent_rad = errCentRad;

sysOut = struct();
sysOut.A     = matA;
sysOut.B     = matB;
sysOut.C_mas = matCMas;
sysOut.C_rad = matCRad;
sysOut.C_m   = matCMet;
sysOut.D     = matD;

fgs = struct();
fgs.params        = prmOut;
fgs.T_int         = timInt;
fgs.f_FGS         = feqFgs;
fgs.w_FGS         = omgFgs;
fgs.Ne            = neCur;
fgs.sigma_NEA_mas = neaMasCur;
fgs.sigma_NEA_rad = neaRadCur;
fgs.sigma_NEA_m   = neaMetCur;
fgs.k_NEA_mas     = gnNeaMas;
fgs.k_NEA_rad     = gnNeaRad;
fgs.k_NEA_m       = gnNeaMet;

fgs.A_d3          = matA;
fgs.B_d3          = matB;
fgs.C_d3_mas      = matCMas;
fgs.C_d3_rad      = matCRad;
fgs.C_d3_m        = matCMet;
fgs.D_d3          = matD;
fgs.sys           = sysOut;

fgs.eval_Ne       = evalNeFn;
fgs.eval_nea_rad  = evalNeaRad;
fgs.eval_nea_mas  = evalNeaMas;
fgs.eval_nea_m    = evalNeaMet;

fgs.S_ww_one_mas  = psdOneMas;
fgs.S_ww_one_rad  = psdOneRad;
fgs.S_ww_one_m    = psdOneMet;
fgs.S_dd_one      = psdInOne;

fgs.cond_info     = check_conditioning(matA, 'SYS_d3_FGS');
end
