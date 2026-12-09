function build_fgs_simulink(mdlName, timInt)
% BUILD_FGS_SIMULINK 在 MATLAB R2015a 中自动构建 FGS 噪声时域仿真框图
%
% 论文章节与公式出处:
%   de Weck & Miller (1999), Ch. 2.3.6 (式 2.129, 图 2.37-2.38)
%   - 构建双路统计独立带限白噪声激励的 2 通道一阶低通成形滤波器 SYS_d3
%   - 输出角误差 [mas] 与焦面位移 [m] 的 4 s 时域仿真曲线
%
% 使用方法（MATLAB R2015a 命令行）:
%   addpath(genpath(pwd));
%   build_fgs_simulink('sim_fgs_noise', 0.030);
%   sim('sim_fgs_noise');

if is_octave()
    fprintf('[提示] GNU Octave 不支持 Simulink，请在本地 MATLAB R2015a 中运行 build_fgs_simulink 生成 sim_fgs_noise.slx 模型。\n');
    return;
end

if nargin < 1 || isempty(mdlName)
    mdlName = 'sim_fgs_noise';
end
if nargin < 2 || isempty(timInt)
    timInt = 0.030;
end

% 式(2.129): 构建 FGS 状态空间矩阵并写入 base 工作区供 Simulink 引用
fgsMdl = build_fgs_model(timInt);
assignin('base', 'A_d3',        fgsMdl.A_d3);
assignin('base', 'B_d3',        fgsMdl.B_d3);
assignin('base', 'C_d3_mas',    fgsMdl.C_d3_mas);
assignin('base', 'C_d3_m',      fgsMdl.C_d3_m);
assignin('base', 'D_d3',        fgsMdl.D_d3);
assignin('base', 'F_eff_fgs',   fgsMdl.params.F_eff);
assignin('base', 'rad2mas_fgs', fgsMdl.params.rad2mas);
assignin('base', 'ts_fgs',      1e-4);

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

% 图 2.38: 4 s 时域仿真求解器设置
set_param(mdlName, 'Solver', 'ode45', 'StopTime', '4', 'MaxStep', '1e-4');

% 1. 两路统计独立带限白噪声源（独立随机种子）
add_block('simulink/Sources/Band-Limited White Noise', [mdlName '/WhiteNoise_Ch1'], ...
    'Position', [50, 80, 110, 110], ...
    'Cov', '1', 'Ts', 'ts_fgs', 'seed', '23341');

add_block('simulink/Sources/Band-Limited White Noise', [mdlName '/WhiteNoise_Ch2'], ...
    'Position', [50, 160, 110, 190], ...
    'Cov', '1', 'Ts', 'ts_fgs', 'seed', '23342');

% 2. Mux 汇合成 2x1 独立白噪声向量
add_block('simulink/Signal Routing/Mux', [mdlName '/NoiseMux'], ...
    'Position', [165, 105, 175, 165], ...
    'Inputs', '2');

% 3. 式(2.129): 2 通道一阶低通成形滤波器 SYS_d3（输出 mas）
add_block('simulink/Continuous/State-Space', [mdlName '/SYS_d3_mas'], ...
    'Position', [230, 115, 330, 155], ...
    'A', 'A_d3', 'B', 'B_d3', 'C', 'C_d3_mas', 'D', 'D_d3');

% 4. 式(2.127): 焦面位移换算增益 (mas -> rad -> m)
add_block('simulink/Math Operations/Gain', [mdlName '/MasToMeter'], ...
    'Position', [390, 190, 460, 220], ...
    'Gain', 'F_eff_fgs / rad2mas_fgs');

% 5. 时钟、示波器与工作区记录（图 2.37-2.38）
add_block('simulink/Sources/Clock', [mdlName '/Clock'], ...
    'Position', [50, 260, 80, 290]);

add_block('simulink/Sinks/Scope', [mdlName '/FGS_Noise_Scope'], ...
    'Position', [510, 60, 545, 95]);

add_block('simulink/Sinks/To Workspace', [mdlName '/fgs_mas_time'], ...
    'Position', [510, 120, 600, 150], ...
    'VariableName', 'fgs_mas_time', 'SaveFormat', 'Array');

add_block('simulink/Sinks/To Workspace', [mdlName '/fgs_m_time'], ...
    'Position', [510, 190, 600, 220], ...
    'VariableName', 'fgs_m_time', 'SaveFormat', 'Array');

add_block('simulink/Sinks/To Workspace', [mdlName '/t_fgs'], ...
    'Position', [510, 260, 600, 290], ...
    'VariableName', 't_fgs', 'SaveFormat', 'Array');

% 6. 信号连线
add_line(mdlName, 'WhiteNoise_Ch1/1', 'NoiseMux/1');
add_line(mdlName, 'WhiteNoise_Ch2/1', 'NoiseMux/2');
add_line(mdlName, 'NoiseMux/1',       'SYS_d3_mas/1');
add_line(mdlName, 'SYS_d3_mas/1',     'FGS_Noise_Scope/1');
add_line(mdlName, 'SYS_d3_mas/1',     'fgs_mas_time/1');
add_line(mdlName, 'SYS_d3_mas/1',     'MasToMeter/1');
add_line(mdlName, 'MasToMeter/1',     'fgs_m_time/1');
add_line(mdlName, 'Clock/1',          't_fgs/1');

save_system(mdlName);
fprintf('[成功] 已生成 MATLAB R2015a Simulink 模型: %s.slx (T_int = %.1f ms, NEA = %.4f mas)\n', ...
    mdlName, timInt * 1e3, fgsMdl.sigma_NEA_mas);
end
