function build_ngst_simulink(model_name, opts)
% BUILD_NGST_SIMULINK 原生 MATLAB R2015a Simulink 自动建图脚本 (全阶闭环模型)
%
% 论文章节与公式出处:
%   - de Weck & Miller (1999) Ch. 2.6.2 (图 2.53), 表 2.2 与 Ch. 6.2.3 (表 6.4)
%   - 按图 2.53 信号流自动搭建 Cryo/RWA/FGS 成形滤波、6 轴隔振器、294 状态柔性本体、
%     ADCS+RWA 饱和回路与离散 ZOH FGS-FSM 行程限幅回路
%
% 使用方法 (在本地 MATLAB R2015a 命令行运行):
%   addpath(genpath(pwd));
%   build_ngst_simulink('sim_ngst_closed_loop');
%   sim('sim_ngst_closed_loop');
%
% 输入:
%   model_name - (可选) 生成的 Simulink 模型名称 (默认 'sim_ngst_closed_loop')
%   opts       - (可选) 配置结构体: .include_iso, .T_fgs, .zeta_global, .T_total,
%                .ts_noise, .fsm_limit_rad, .rwa_torque_limit_nm
%
% 严格兼容 MATLAB R2015a (单文件单函数)；在 GNU Octave 环境下给出友好提示并安全返回。

if nargin < 1 || isempty(model_name)
    mdlName = 'sim_ngst_closed_loop';
else
    mdlName = model_name;
end
if nargin < 2 || isempty(opts)
    opts = struct();
end

if is_octave()
    fprintf('[提示] GNU Octave 不支持 Simulink，请在本地 MATLAB R2015a 中运行 build_ngst_simulink 生成 %s.slx 全阶闭环模型。\n', ...
        mdlName);
    return;
end

if isfield(opts, 'include_iso') && ~isempty(opts.include_iso)
    incIso = logical(opts.include_iso);
else
    incIso = true;
end
if isfield(opts, 'T_fgs') && ~isempty(opts.T_fgs)
    fgsTim = opts.T_fgs;
else
    fgsTim = 0.020;
end
if isfield(opts, 'zeta_global') && ~isempty(opts.zeta_global)
    glbDamp = opts.zeta_global;
else
    glbDamp = 0.01;
end
if isfield(opts, 'T_total') && ~isempty(opts.T_total)
    totTim = opts.T_total;
else
    totTim = 10.0;
end
if isfield(opts, 'ts_noise') && ~isempty(opts.ts_noise)
    tsNoiseTim = opts.ts_noise;
else
    tsNoiseTim = 1e-3;
end
if isfield(opts, 'fsm_limit_rad') && ~isempty(opts.fsm_limit_rad)
    fsmLimAng = opts.fsm_limit_rad;
else
    fsmLimAng = 5e-3;
end
if isfield(opts, 'rwa_torque_limit_nm') && ~isempty(opts.rwa_torque_limit_nm)
    rwaLimTorq = opts.rwa_torque_limit_nm;
else
    rwaLimTorq = 0.30;
end

%% ========================================================================
%  1. 构建全阶多学科子系统并写入 MATLAB base 工作区供 Simulink 引用
%  ========================================================================
fem      = build_ngst810_fem();
modesRed = solve_ngst_modes(fem, struct('n_modes', 150, 'zeta_global', glbDamp, ...
                                        'drop_trans_rb', true, 'compute_mac', false));
lom      = build_ngst_optics_lom();
svdOut   = compute_svd_surrogate(lom);
if incIso
    cryo = build_cryo_model(struct('atten_axial', 0.001, 'atten_lateral', 0.01));
else
    cryo = build_cryo_model();
end
rwaPsd = build_rwa_psd();
rwaWb  = fit_rwa_wideband(rwaPsd);
fgs    = build_fgs_model(fgsTim);
adcs   = build_adcs_controller(modesRed);
fsm    = build_fsm_controller();
iso    = build_rwa_isolator(2.0, 0.20);

sysPlant = modesRed.SYS_p;
assignin('base', 'A_p_sim',   sysPlant.A);
assignin('base', 'B_p_sim',   sysPlant.B);
assignin('base', 'C_p_sim',   sysPlant.C);
assignin('base', 'D_p_sim',   zeros(size(sysPlant.C, 1), size(sysPlant.B, 2)));

assignin('base', 'A_d1_sim',  cryo.A_d1);
assignin('base', 'B_d1_sim',  cryo.B_d1);
assignin('base', 'C_d1_sim',  cryo.C_d1);
assignin('base', 'D_d1_sim',  cryo.D_d1);

assignin('base', 'A_d2_sim',  rwaWb.A_d2);
assignin('base', 'B_d2_sim',  rwaWb.B_d2);
assignin('base', 'C_d2_sim',  rwaWb.C_d2);
assignin('base', 'D_d2_sim',  rwaWb.D_d2);

assignin('base', 'A_d3_sim',  fgs.A_d3);
assignin('base', 'B_d3_sim',  fgs.B_d3);
assignin('base', 'C_d3_sim',  fgs.C_d3_m);
assignin('base', 'D_d3_sim',  fgs.D_d3);

assignin('base', 'A_iso_sim', iso.A_iso);
assignin('base', 'B_iso_sim', iso.B_iso);
assignin('base', 'C_iso_sim', iso.C_iso);
assignin('base', 'D_iso_sim', iso.D_iso);

assignin('base', 'A_k_sim',   adcs.A_k);
assignin('base', 'B_k_sim',   adcs.B_k);
assignin('base', 'C_k_sim',   adcs.C_k);
assignin('base', 'D_k_sim',   adcs.D_k);
assignin('base', 'K4_sim',    adcs.K4);
assignin('base', 'K5_sim',    adcs.K5);

assignin('base', 'A_l_sim',   fsm.A_l);
assignin('base', 'B_l_sim',   fsm.B_l);
assignin('base', 'C_l_sim',   fsm.C_l);
assignin('base', 'D_l_sim',   fsm.D_l);

assignin('base', 'K11_sim',   lom.K11);
assignin('base', 'K12_sim',   lom.K12);
assignin('base', 'K2_sim',    lom.K2);
assignin('base', 'K31_sim',   svdOut.K3_bar(:, 1:72));
assignin('base', 'K32_sim',   svdOut.K3_bar(:, 73:74));
assignin('base', 'rad2mas_sim', lom.rad2mas);

assignin('base', 'T_fgs_sim',          fgsTim);
assignin('base', 'ts_noise_sim',       tsNoiseTim);
assignin('base', 'fsm_limit_rad_sim',  fsmLimAng);
assignin('base', 'rwa_torque_lim_sim', rwaLimTorq);

%% ========================================================================
%  2. 创建模型并配置混合求解器
%  ========================================================================
if bdIsLoaded(mdlName)
    close_system(mdlName, 0);
end
oldSlx = [mdlName, '.slx'];
if exist(oldSlx, 'file') == 2
    delete(oldSlx);
    rehash;
end

new_system(mdlName);
open_system(mdlName);
set_param(mdlName, 'Solver', 'ode45', 'StopTime', num2str(totTim), 'MaxStep', num2str(tsNoiseTim));

%% ========================================================================
%  3. 扰动源与成形滤波器: Cryo (4 ch), RWA (6 ch), FGS (2 ch)
%  ========================================================================
add_block('simulink/Sources/Band-Limited White Noise', [mdlName '/Noise_Cryo'], ...
    'Position', [40, 60, 100, 90], ...
    'Cov', 'ones(1,4)', 'Ts', 'ts_noise_sim', 'seed', '[101 102 103 104]');
add_block('simulink/Continuous/State-Space', [mdlName '/SYS_d1_Cryo'], ...
    'Position', [150, 55, 250, 95], ...
    'A', 'A_d1_sim', 'B', 'B_d1_sim', 'C', 'C_d1_sim', 'D', 'D_d1_sim');

add_block('simulink/Sources/Band-Limited White Noise', [mdlName '/Noise_RWA'], ...
    'Position', [40, 160, 100, 190], ...
    'Cov', 'ones(1,6)', 'Ts', 'ts_noise_sim', 'seed', '[201 202 203 204 205 206]');
add_block('simulink/Continuous/State-Space', [mdlName '/SYS_d2_RWA'], ...
    'Position', [150, 155, 250, 195], ...
    'A', 'A_d2_sim', 'B', 'B_d2_sim', 'C', 'C_d2_sim', 'D', 'D_d2_sim');

if incIso
    add_block('simulink/Continuous/State-Space', [mdlName '/SYS_iso_6Axis'], ...
        'Position', [290, 155, 385, 195], ...
        'A', 'A_iso_sim', 'B', 'B_iso_sim', 'C', 'C_iso_sim', 'D', 'D_iso_sim');
end

add_block('simulink/Sources/Band-Limited White Noise', [mdlName '/Noise_FGS'], ...
    'Position', [40, 420, 100, 450], ...
    'Cov', 'ones(1,2)', 'Ts', 'ts_noise_sim', 'seed', '[301 302]');
add_block('simulink/Continuous/State-Space', [mdlName '/SYS_d3_FGS'], ...
    'Position', [150, 415, 250, 455], ...
    'A', 'A_d3_sim', 'B', 'B_d3_sim', 'C', 'C_d3_sim', 'D', 'D_d3_sim');

%% ========================================================================
%  4. 结构本体 SYS_p 与 ADCS 姿态反馈闭环 (含 RWA 力矩饱和)
%  ========================================================================
add_block('simulink/Math Operations/Sum', [mdlName '/Sum_RWA_ADCS'], ...
    'Position', [430, 165, 455, 190], ...
    'Inputs', '|+-');
add_block('simulink/Signal Routing/Mux', [mdlName '/Mux_Plant_In'], ...
    'Position', [490, 95, 500, 165], ...
    'Inputs', '2');
add_block('simulink/Continuous/State-Space', [mdlName '/SYS_p_NGST'], ...
    'Position', [540, 105, 650, 155], ...
    'A', 'A_p_sim', 'B', 'B_p_sim', 'C', 'C_p_sim', 'D', 'D_p_sim');

add_block('simulink/Math Operations/Gain', [mdlName '/Gain_K5'], ...
    'Position', [590, 260, 645, 290], ...
    'Gain', 'K5_sim', 'Multiplication', 'Matrix(K*u)', 'Orientation', 'left');
add_block('simulink/Continuous/State-Space', [mdlName '/SYS_k_ADCS'], ...
    'Position', [460, 255, 555, 295], ...
    'A', 'A_k_sim', 'B', 'B_k_sim', 'C', 'C_k_sim', 'D', 'D_k_sim', 'Orientation', 'left');
add_block('simulink/Discontinuities/Saturation', [mdlName '/Sat_RWA_Torque'], ...
    'Position', [385, 260, 425, 290], ...
    'UpperLimit', 'rwa_torque_lim_sim', 'LowerLimit', '-rwa_torque_lim_sim', 'Orientation', 'left');
add_block('simulink/Math Operations/Gain', [mdlName '/Gain_K4'], ...
    'Position', [305, 260, 355, 290], ...
    'Gain', 'K4_sim', 'Multiplication', 'Matrix(K*u)', 'Orientation', 'left');

%% ========================================================================
%  5. 线性光学模型 LOM 与离散 FGS-FSM 视轴闭环 (含 ZOH 与 FSM 行程限幅)
%  ========================================================================
add_block('simulink/Math Operations/Gain', [mdlName '/Gain_K11'], ...
    'Position', [710, 185, 765, 215], ...
    'Gain', 'K11_sim', 'Multiplication', 'Matrix(K*u)');
add_block('simulink/Math Operations/Gain', [mdlName '/Gain_K12'], ...
    'Position', [710, 255, 765, 285], ...
    'Gain', 'K12_sim', 'Multiplication', 'Matrix(K*u)');
add_block('simulink/Math Operations/Sum', [mdlName '/Sum_LOS'], ...
    'Position', [805, 195, 830, 225], ...
    'Inputs', '|++');

add_block('simulink/Math Operations/Sum', [mdlName '/Sum_FGS_Meas'], ...
    'Position', [805, 420, 830, 450], ...
    'Inputs', '|++');
add_block('simulink/Discrete/Zero-Order Hold', [mdlName '/ZOH_FGS'], ...
    'Position', [720, 420, 760, 450], ...
    'SampleTime', 'T_fgs_sim', 'Orientation', 'left');
add_block('simulink/Continuous/State-Space', [mdlName '/SYS_l_FSM'], ...
    'Position', [585, 415, 685, 455], ...
    'A', 'A_l_sim', 'B', 'B_l_sim', 'C', 'C_l_sim', 'D', 'D_l_sim', 'Orientation', 'left');
add_block('simulink/Math Operations/Gain', [mdlName '/Gain_K2'], ...
    'Position', [505, 420, 555, 450], ...
    'Gain', 'K2_sim', 'Multiplication', 'Matrix(K*u)', 'Orientation', 'left');
add_block('simulink/Discontinuities/Saturation', [mdlName '/Sat_FSM_Stroke'], ...
    'Position', [430, 420, 470, 450], ...
    'UpperLimit', 'fsm_limit_rad_sim', 'LowerLimit', '-fsm_limit_rad_sim', 'Orientation', 'left');

add_block('simulink/Math Operations/Gain', [mdlName '/Gain_K31'], ...
    'Position', [710, 60, 765, 90], ...
    'Gain', 'K31_sim', 'Multiplication', 'Matrix(K*u)');
add_block('simulink/Math Operations/Gain', [mdlName '/Gain_K32'], ...
    'Position', [710, 120, 765, 150], ...
    'Gain', 'K32_sim', 'Multiplication', 'Matrix(K*u)');
add_block('simulink/Math Operations/Sum', [mdlName '/Sum_WFE'], ...
    'Position', [805, 70, 830, 100], ...
    'Inputs', '|++');
add_block('simulink/Math Operations/Gain', [mdlName '/Gain_Meter2Nm'], ...
    'Position', [870, 70, 925, 100], ...
    'Gain', '1e9');
add_block('simulink/Math Operations/Gain', [mdlName '/Gain_Meter2Mas'], ...
    'Position', [870, 195, 935, 225], ...
    'Gain', 'rad2mas_sim');

%% ========================================================================
%  6. 示波器、时钟与工作区记录
%  ========================================================================
add_block('simulink/Sources/Clock', [mdlName '/Clock'], ...
    'Position', [870, 320, 900, 350]);
add_block('simulink/Sinks/To Workspace', [mdlName '/ToWS_WFE'], ...
    'Position', [975, 70, 1065, 100], ...
    'VariableName', 'wfe_nm_time', 'SaveFormat', 'Array');
add_block('simulink/Sinks/To Workspace', [mdlName '/ToWS_LOS'], ...
    'Position', [975, 195, 1065, 225], ...
    'VariableName', 'los_mas_time', 'SaveFormat', 'Array');
add_block('simulink/Sinks/To Workspace', [mdlName '/ToWS_Time'], ...
    'Position', [975, 320, 1065, 350], ...
    'VariableName', 't_nsim', 'SaveFormat', 'Array');
add_block('simulink/Sinks/Scope', [mdlName '/Scope_LOS_mas'], ...
    'Position', [990, 255, 1025, 290]);

%% ========================================================================
%  7. 连线组装 (严格对应论文图 2.53 信号流)
%  ========================================================================
add_line(mdlName, 'Noise_Cryo/1', 'SYS_d1_Cryo/1');
add_line(mdlName, 'SYS_d1_Cryo/1', 'Mux_Plant_In/1');

add_line(mdlName, 'Noise_RWA/1', 'SYS_d2_RWA/1');
if incIso
    add_line(mdlName, 'SYS_d2_RWA/1', 'SYS_iso_6Axis/1');
    add_line(mdlName, 'SYS_iso_6Axis/1', 'Sum_RWA_ADCS/1');
else
    add_line(mdlName, 'SYS_d2_RWA/1', 'Sum_RWA_ADCS/1');
end
add_line(mdlName, 'Sum_RWA_ADCS/1', 'Mux_Plant_In/2');
add_line(mdlName, 'Mux_Plant_In/1', 'SYS_p_NGST/1');

add_line(mdlName, 'SYS_p_NGST/1', 'Gain_K5/1');
add_line(mdlName, 'Gain_K5/1', 'SYS_k_ADCS/1');
add_line(mdlName, 'SYS_k_ADCS/1', 'Sat_RWA_Torque/1');
add_line(mdlName, 'Sat_RWA_Torque/1', 'Gain_K4/1');
add_line(mdlName, 'Gain_K4/1', 'Sum_RWA_ADCS/2');

add_line(mdlName, 'SYS_p_NGST/1', 'Gain_K31/1');
add_line(mdlName, 'SYS_p_NGST/1', 'Gain_K11/1');
add_line(mdlName, 'Gain_K31/1', 'Sum_WFE/1');
add_line(mdlName, 'Gain_K32/1', 'Sum_WFE/2');
add_line(mdlName, 'Sum_WFE/1', 'Gain_Meter2Nm/1');
add_line(mdlName, 'Gain_Meter2Nm/1', 'ToWS_WFE/1');

add_line(mdlName, 'Gain_K11/1', 'Sum_LOS/1');
add_line(mdlName, 'Gain_K12/1', 'Sum_LOS/2');
add_line(mdlName, 'Sum_LOS/1', 'Gain_Meter2Mas/1');
add_line(mdlName, 'Gain_Meter2Mas/1', 'ToWS_LOS/1');
add_line(mdlName, 'Gain_Meter2Mas/1', 'Scope_LOS_mas/1');

add_line(mdlName, 'Noise_FGS/1', 'SYS_d3_FGS/1');
add_line(mdlName, 'Sum_LOS/1', 'Sum_FGS_Meas/1');
add_line(mdlName, 'SYS_d3_FGS/1', 'Sum_FGS_Meas/2');
add_line(mdlName, 'Sum_FGS_Meas/1', 'ZOH_FGS/1');
add_line(mdlName, 'ZOH_FGS/1', 'SYS_l_FSM/1');
add_line(mdlName, 'SYS_l_FSM/1', 'Gain_K2/1');
add_line(mdlName, 'Gain_K2/1', 'Sat_FSM_Stroke/1');
add_line(mdlName, 'Sat_FSM_Stroke/1', 'Gain_K12/1');
add_line(mdlName, 'Sat_FSM_Stroke/1', 'Gain_K32/1');

add_line(mdlName, 'Clock/1', 'ToWS_Time/1');

save_system(mdlName);
fprintf('[成功] 已生成 MATLAB R2015a Simulink 全阶闭环模型: %s.slx (include_iso=%d, T_fgs=%.1f ms)\n', ...
    mdlName, double(incIso), fgsTim * 1e3);
end
