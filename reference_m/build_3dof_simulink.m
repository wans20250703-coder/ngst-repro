function build_3dof_simulink(model_name)
% BUILD_3DOF_SIMULINK 自动构建 3-DOF 闭环光机系统 Simulink 时域仿真框图
%
% 功能简述:
%   将 3-DOF 开环/闭环增广状态空间矩阵写入 MATLAB base 工作区，并以编程方式创建
%   包含带限白噪声源、连续状态空间模块及工作区采样记录模块的 Simulink 模型 (.slx)。
% 对应论文:
%   de Weck & Miller (1999) Ch. 3.1, Fig. 3.1（时域随机仿真框图）。
% 输入:
%   model_name - 待生成的 Simulink 模型名称（可选，默认 'sim_3dof_closed_loop'）
% 输出:
%   无（在当前目录保存 <model_name>.slx 文件）
% 兼容声明:
%   严格兼容 MATLAB R2015a Simulink；Octave 环境下自动安全提示退出。

%% 1. 运行环境检查与默认模型名设置
if is_octave()
    fprintf('[提示] GNU Octave 不支持 Simulink，请在本地 MATLAB R2015a 中运行此脚本自动生成 .slx 模型。\n');
    return;
end

if nargin < 1
    model_name = 'sim_3dof_closed_loop';
end

%% 2. 构建 3-DOF 矩阵并写入 base 工作区
mdl3 = build_3dof_model();
assignin('base', 'A_czd', mdl3.czd.A);
assignin('base', 'B_czd', mdl3.czd.B);
assignin('base', 'C_czd', mdl3.czd.C);
assignin('base', 'D_czd', mdl3.czd.D);
assignin('base', 'A_ozd', mdl3.ozd.A);
assignin('base', 'B_ozd', mdl3.ozd.B);
assignin('base', 'C_ozd', mdl3.ozd.C);
assignin('base', 'D_ozd', mdl3.ozd.D);
assignin('base', 'ts_3dof', 1e-4);

%% 3. 创建并配置 Simulink 模型（Fig. 3.1）
if bdIsLoaded(model_name)
    close_system(model_name, 0);
end
oldSlx = [model_name, '.slx'];
if exist(oldSlx, 'file') == 2
    delete(oldSlx);
    rehash;
end

new_system(model_name);
open_system(model_name);
set_param(model_name, 'Solver', 'ode45', 'StopTime', '15', 'MaxStep', '1e-4');

% 添加带限白噪声模块 (噪声功率 S_dd = 1, 采样周期 ts_3dof)
add_block('simulink/Sources/Band-Limited White Noise', [model_name '/WhiteNoise'], ...
    'Position', [60, 120, 120, 150], ...
    'Cov', '1', 'Ts', 'ts_3dof', 'seed', '23341');

% 添加闭环增广状态空间模块 SYS_czd
add_block('simulink/Continuous/State-Space', [model_name '/SYS_czd'], ...
    'Position', [220, 115, 310, 155], ...
    'A', 'A_czd', 'B', 'B_czd', 'C', 'C_czd', 'D', 'D_czd');

% 添加时钟与输出采样记录模块
add_block('simulink/Sources/Clock', [model_name '/Clock'], ...
    'Position', [60, 210, 90, 240]);

add_block('simulink/Sinks/To Workspace', [model_name '/z_time'], ...
    'Position', [420, 120, 500, 150], ...
    'VariableName', 'z_time', 'SaveFormat', 'Array');

add_block('simulink/Sinks/To Workspace', [model_name '/d_time'], ...
    'Position', [420, 50, 500, 80], ...
    'VariableName', 'd_time', 'SaveFormat', 'Array');

add_block('simulink/Sinks/To Workspace', [model_name '/t_time'], ...
    'Position', [420, 210, 500, 240], ...
    'VariableName', 't_time', 'SaveFormat', 'Array');

%% 4. 模块连线与模型保存
add_line(model_name, 'WhiteNoise/1', 'SYS_czd/1');
add_line(model_name, 'WhiteNoise/1', 'd_time/1');
add_line(model_name, 'SYS_czd/1', 'z_time/1');
add_line(model_name, 'Clock/1', 't_time/1');

save_system(model_name);
fprintf('[成功] 已生成 MATLAB R2015a Simulink 模型: %s.slx\n', model_name);
end
