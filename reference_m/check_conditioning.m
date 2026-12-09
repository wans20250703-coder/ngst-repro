function info = check_conditioning(A, sys_name)
% CHECK_CONDITIONING 状态空间系统矩阵条件数与渐近稳定性诊断工具
%
% 功能简述:
%   对连续时间状态转移矩阵 A 执行奇异值分解与特征值分析，计算数值条件数并
%   判定系统是否满足渐近稳定性条件。
% 对应论文:
%   de Weck & Miller (1999) Ch. 2.5.1, 式 (2.160)（条件数与刚体稳定化对比）。
% 输入:
%   A        - 状态转移矩阵 (n x n)
%   sys_name - 系统名称标识字符串（可选，默认 'System'）
% 输出:
%   info     - 诊断结构体，包含字段:
%              name, n_states, cond_num, max_real_eig, is_stable, poles
% 兼容声明:
%   严格兼容 MATLAB R2015a 及 GNU Octave 7.3+（单文件单函数、单引号语法）。

%% 1. 默认参数检查
if nargin < 2
    sys_name = 'System';
end

%% 2. 奇异值分解与条件数计算
singValVec = svd(A);
if singValVec(end) == 0
    condNum = Inf;
else
    % 式(2.160): 2-范数条件数 cond(A) = sigma_max(A) / sigma_min(A)
    condNum = singValVec(1) / singValVec(end);
end

%% 3. 极点分布与渐近稳定性判定
poleVec = eig(A);
maxReEig = max(real(poleVec));
% 连续 LTI 系统渐近稳定充要条件: 所有极点实部严格位于左半复平面
isStab = (maxReEig < -1e-12);

%% 4. 封装输出结构体（保持跨模块字段名不变）
info = struct();
info.name = sys_name;
info.n_states = size(A, 1);
info.cond_num = condNum;
info.max_real_eig = maxReEig;
info.is_stable = isStab;
info.poles = poleVec;
end
