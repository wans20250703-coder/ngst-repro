function rwa = get_rwa_harmonics(whlType, imbScale)
% GET_RWA_HARMONICS 返回反作用飞轮谐波扰动系数表 (ITHACO E-Wheel / HST / B-Wheel)
%
% 论文章节与公式出处:
%   de Weck & Miller (1999), Ch. 2.3.3 (表 2.3, p.71; 表 2.4; 表 6.3)
%   - 式(2.86)/(2.88): 飞轮谐波扰动二次转速律 m_i(t) = C_i * f_w^2 * sin(2*pi*h_i*f_w*t + phi_i)
%     与静/动不平衡量解析关系 Us = C_rad,1 / (2*pi)^2, Ud = C_tor,1 / (2*pi)^2
%
% 输入:
%   whlType  - 飞轮型号: 'E-Wheel' (默认), 'HST', 'B-Wheel'
%   imbScale - 全局不平衡幅值缩放因子 (默认 1.0; 例如 0.5 对应 E-Wheel 50%)
%
% 输出:
%   rwa - 结构体 (输出字段名保持不变):
%     .wheel_type, .imbalance_scale
%     .F_rad, .F_axi, .M_tor (各含 .h, .C_rpm, .C_hz)
%     .n_harmonics_total (30), .Us_gcm, .Ud_gcm2, .Us_kgm, .Ud_kgm2

if nargin < 1 || isempty(whlType)
    whlType = 'E-Wheel';
end
if nargin < 2 || isempty(imbScale)
    imbScale = 1.0;
end

% 表 2.3 (p.71): ITHACO E-Wheel 全部 30 组谐波系数
% 原始单位: 径向/轴向力 [N/RPM^2], 径向力矩 [Nm/RPM^2]
harmRadVec = [1.0, 2.0, 3.0, 4.0, 4.43, 5.0, 5.38, 5.60, 6.0, 6.39];
frcRadRpm  = [0.7852, 0.2984, 0.0777, 0.1036, 0.1280, ...
              0.0849, 0.0985, 0.1849, 0.0618, 0.0402] * 1e-7;

harmAxiVec = [1.0, 2.0, 2.90, 3.88, 4.29, 4.85, 5.40, 5.81, 6.16];
frcAxiRpm  = [0.2950, 0.1416, 0.0714, 0.0836, 0.2491, ...
              0.1087, 0.3010, 0.1362, 0.0705] * 1e-7;

harmTorVec = [1.0, 2.0, 2.90, 3.88, 4.0, 4.43, 5.20, 5.40, 5.60, 5.81, 6.0];
torqRpm    = [0.3239, 0.0744, 0.0309, 0.0472, 0.0121, ...
              0.0412, 0.0924, 0.1027, 0.0630, 0.0851, 0.0173] * 1e-7;

% 式(2.88): 基准 E-Wheel 解析不平衡量 (1 Hz = 60 RPM => C_hz = C_rpm * 3600)
rpmToHzSq  = 3600.0;
imbStEGcm  = (frcRadRpm(1) * rpmToHzSq / ((2.0 * pi) ^ 2)) * 1e5;
imbDynEGcm = (torqRpm(1)   * rpmToHzSq / ((2.0 * pi) ^ 2)) * 1e7;

% 表 2.4 / 表 6.3: 按飞轮型号标定力/力矩缩放比例
if strcmpi(whlType, 'E-Wheel')
    sclFrc = 1.0;
    sclTor = 1.0;
elseif strcmpi(whlType, 'HST')
    % HST 基准: Us = 0.3806 g*cm, Ud = 4.88 g*cm^2，高阶轴承谐波同比例标定
    sclFrc = 0.3806 / imbStEGcm;
    sclTor = 4.88 / imbDynEGcm;
elseif strcmpi(whlType, 'B-Wheel')
    % B-Wheel (表 6.3): 相对 E-Wheel 约 0.55x 力 / 0.42x 力矩
    sclFrc = 0.55;
    sclTor = 0.42;
else
    error('get_rwa_harmonics:UnknownWheel', ...
        '不支持的飞轮型号: %s（支持 E-Wheel, HST, B-Wheel）', whlType);
end

% 应用型号缩放与全局不平衡缩放因子
frcRadRpm = frcRadRpm * sclFrc * imbScale;
frcAxiRpm = frcAxiRpm * sclFrc * imbScale;
torqRpm   = torqRpm   * sclTor * imbScale;

% 转换为标准 SI 单位: N/Hz^2 与 Nm/Hz^2 (C_Hz = C_RPM * 3600)
frcRadHz  = frcRadRpm * rpmToHzSq;
frcAxiHz  = frcAxiRpm * rpmToHzSq;
torqHz    = torqRpm   * rpmToHzSq;

% 计算当前飞轮的静/动不平衡量
imbStKgm   = frcRadHz(1) / ((2.0 * pi) ^ 2);
imbDynKgm2 = torqHz(1)   / ((2.0 * pi) ^ 2);
imbStGcm   = imbStKgm   * 1e5;
imbDynGcm2 = imbDynKgm2 * 1e7;

% 封装输出结构体（字段名保持严格不变）
rwa = struct();
rwa.wheel_type        = whlType;
rwa.imbalance_scale   = imbScale;
rwa.F_rad             = struct('h', harmRadVec, 'C_rpm', frcRadRpm, 'C_hz', frcRadHz);
rwa.F_axi             = struct('h', harmAxiVec, 'C_rpm', frcAxiRpm, 'C_hz', frcAxiHz);
rwa.M_tor             = struct('h', harmTorVec, 'C_rpm', torqRpm,   'C_hz', torqHz);
rwa.n_harmonics_total = length(harmRadVec) + length(harmAxiVec) + length(harmTorVec);
rwa.Us_kgm            = imbStKgm;
rwa.Ud_kgm2           = imbDynKgm2;
rwa.Us_gcm            = imbStGcm;
rwa.Ud_gcm2           = imbDynGcm2;
end
