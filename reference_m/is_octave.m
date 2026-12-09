function tf = is_octave()
% IS_OCTAVE 运行环境检测工具（区分 GNU Octave 与 MATLAB）
%
% 功能简述:
%   通过内置标识检测当前脚本是否运行于 GNU Octave 环境，并利用持久变量缓存
%   检测结果，避免高频循环中重复查询开销。
% 对应论文:
%   de Weck & Miller (1999) 全书仿真平台通用支撑工具（无特定公式编号）。
% 输入:
%   无
% 输出:
%   tf - 逻辑标量，true 表示 GNU Octave，false 表示 MATLAB
% 兼容声明:
%   严格兼容 MATLAB R2015a 及 GNU Octave 7.3+（单文件单函数、单引号语法）。

%% 1. 持久缓存环境检测
persistent isOctCache;
if isempty(isOctCache)
    % 检测 Octave 内置常量 OCTAVE_VERSION 是否存在
    isOctCache = (exist('OCTAVE_VERSION', 'builtin') > 0);
end

tf = isOctCache;
end
