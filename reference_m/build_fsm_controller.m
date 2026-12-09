function fsm = build_fsm_controller(params)
% BUILD_FSM_CONTROLLER 构建 NGST 双轴解耦 6 状态高带宽快摆镜 (FSM) 视轴稳定控制器
%
% 论文章节与公式出处:
%   - de Weck & Miller (1999) Ch. 2.3.6 (p.89) 与 Ch. 2.4.3 / 2.5.3 (p.112-115, 图 2.47-2.49, 图 2.54)
%   - 式(2.161): 单轴 3 状态开环控制器 G_c(s) = K_c * (w_p1/(s+w_p1)) * (w_p2/(s+w_p2)) * ((s/w_z+1)/(s/w_p3+1))
%   - 式(2.162)/(2.163): FSM 噪声与基底传递函数 T/S:
%       S(s) = 1 / (1 + G_c(s))      [OTA 基底运动 -> LOS 误差]
%       T(s) = G_c(s) / (1 + G_c(s)) [FGS 导星噪声 -> LOS 误差]
%
% 标定特征 (默认参数):
%   - S(0.01 Hz) ~ -54.8 dB, -3 dB 有效抑制带宽 ~ 3.49 Hz, max|S| ~ +5.68 dB
%   - T(s) -3 dB 噪声带宽 ~ 9.44 Hz (6-10 Hz 标称区间), |T(100 Hz)| ~ -44.3 dB
%   - 接入 build_fgs_model(0.030) 时纯 FGS 闭环单轴 LOS RMS ~ 1.42 mas (双轴 RSS ~ 2.01 mas)
%
% 闭环符号约定:
%   与 lom.K12 * lom.K2 = -I_2 配合时 (u_fsm = K2 * y_l, y_l = G_c(s) * (z + n_fgs)):
%     单回路闭环状态矩阵: A_cl_fsm = A_l - B_l * C_l
%
% 输入:
%   params - (可选) 参数结构体: .f_p1_hz, .f_p2_hz, .f_z_hz, .f_p3_hz, .K_c
%
% 输出:
%   fsm    - 结构体: .A_l (6x6), .B_l (6x2), .C_l (2x6), .D_l (2x2 零阵),
%            .A_cl (6x6), .n_states (6), .params
%
% 严格兼容 MATLAB R2015a 与 GNU Octave 7.3.0 (单文件单函数，无工具箱依赖)。

if nargin < 1 || isempty(params)
    params = struct();
end

if isfield(params, 'f_p1_hz') && ~isempty(params.f_p1_hz)
    p1Feq = params.f_p1_hz;
else
    p1Feq = 0.20;
end

if isfield(params, 'f_p2_hz') && ~isempty(params.f_p2_hz)
    p2Feq = params.f_p2_hz;
else
    p2Feq = 0.20;
end

if isfield(params, 'f_z_hz') && ~isempty(params.f_z_hz)
    zFeq = params.f_z_hz;
else
    zFeq = 4.50;
end

if isfield(params, 'f_p3_hz') && ~isempty(params.f_p3_hz)
    p3Feq = params.f_p3_hz;
else
    p3Feq = 12.50;
end

if isfield(params, 'K_c') && ~isempty(params.K_c)
    dcGn = params.K_c;
else
    dcGn = 550.0;
end

%% 1. 式(2.161): 单轴 3 状态严格真状态空间实现 (D = 0)
% 状态链:
%   x1_dot = -w_p1 * x1 + w_p1 * u
%   x2_dot =  w_p2 * x1 - w_p2 * x2
%   x3_dot =  w_p3 * x2 - w_p3 * x3
%   y      =  K_c * ((w_p3 / w_z) * x2 + (1 - w_p3 / w_z) * x3)
p1Rad = 2.0 * pi * p1Feq;
p2Rad = 2.0 * pi * p2Feq;
zRad  = 2.0 * pi * zFeq;
p3Rad = 2.0 * pi * p3Feq;

leadRatio = p3Rad / zRad;

a1Mat = [-p1Rad,  0.0,    0.0; ...
          p2Rad, -p2Rad,  0.0; ...
          0.0,    p3Rad, -p3Rad];
b1Vec = [p1Rad; 0.0; 0.0];
c1Vec = dcGn * [0.0, leadRatio, 1.0 - leadRatio];

%% 2. 式(2.162)/(2.163): 双轴解耦 6 状态组装与闭环状态阵 A_cl = A_l - B_l * C_l
alMat = [a1Mat,       zeros(3, 3); ...
         zeros(3, 3), a1Mat];
blMat = [b1Vec,       zeros(3, 1); ...
         zeros(3, 1), b1Vec];
clMat = [c1Vec,       zeros(1, 3); ...
         zeros(1, 3), c1Vec];
dlMat = zeros(2, 2);

%% 3. 封装输出结构体
outParams = struct();
outParams.f_p1_hz = p1Feq;
outParams.f_p2_hz = p2Feq;
outParams.f_z_hz  = zFeq;
outParams.f_p3_hz = p3Feq;
outParams.K_c     = dcGn;

fsm = struct();
fsm.A_l      = alMat;
fsm.B_l      = blMat;
fsm.C_l      = clMat;
fsm.D_l      = dlMat;
fsm.A_cl     = alMat - blMat * clMat;
fsm.n_states = size(alMat, 1);
fsm.params   = outParams;

end
