function verify_3dof_symbolic()
% VERIFY_3DOF_SYMBOLIC 3-DOF 光机系统开环方差与物理灵敏度闭式符号推导校验
%
% 功能简述:
%   调用 MATLAB Symbolic Math Toolbox 推导 3-DOF 开环增广系统的闭式均方根 OPD
%   及对刚度 k、质量 m、阻尼比 zeta3 的归一化解析灵敏度，代入表 2.1 基准参数校验。
% 对应论文:
%   de Weck & Miller (1999) Ch. 3.1 式 (3.10), (3.18) 及 Ch. 5.1–5.2 式 (5.9),
%   (5.12), (5.21), 表 3.2, 表 5.1–5.2。
% 输入:
%   无
% 输出:
%   无（在命令行打印符号闭式数值对标结果）
% 兼容声明:
%   严格兼容 MATLAB R2015a（需安装 Symbolic Math Toolbox）；Octave 下自动安全提示退出。

%% 1. 运行环境检查
if is_octave()
    fprintf('[提示] 符号推导脚本 verify_3dof_symbolic.m 面向 MATLAB R2015a Symbolic Math Toolbox。\n');
    return;
end

%% 2. 符号变量定义与开环闭式方差推导（式 3.10, 3.18）
syms symMass symStiff symDamp3 symFeqRO symSc symGnP symGnD symTimD positive real;
% 式(2.14): 第 3 阶柔性可观模态固有角频率 omega_3 = sqrt(3*k / (2*m))
symFeq3 = sqrt(3 * symStiff / (2 * symMass));

% 式(3.10) & 式(3.18): 开环系统 G_ozd(s) 闭式稳态方差与 RMS OPD
gamOlExpr = symFeq3^2 + 2 * symDamp3 * symFeq3 * symFeqRO + symFeqRO^2;
varOlExpr = symSc^2 * symFeqRO * (2 * symDamp3 * symFeq3 + symFeqRO) / ...
    (16 * symDamp3 * symMass^2 * symFeq3^3 * gamOlExpr);
sigOlExpr = sqrt(varOlExpr);

%% 3. 归一化符号灵敏度求导（式 5.9, 5.12, 5.21）
% 式(5.9): 归一化灵敏度定义 ns_p = (p / sigma_z) * (d sigma_z / d p)
sensStiffSym = simplify((symStiff / sigOlExpr) * diff(sigOlExpr, symStiff));
sensMassSym  = simplify((symMass / sigOlExpr)  * diff(sigOlExpr, symMass));
sensDamp3Sym = simplify((symDamp3 / sigOlExpr) * diff(sigOlExpr, symDamp3));

%% 4. 代入表 2.1 基准参数并打印对标结果
symVarVec = [symMass, symStiff, symDamp3, symFeqRO, symSc];
nomValVec = [200, 7.1e6, 0.005, 200 * pi, 1e9];

fprintf('=== MATLAB R2015a 符号闭式推导结果 (开环) ===\n');
fprintf('  Symbolic OL RMS OPD = %.6f nm (论文表 3.2: 4734.826372 nm)\n', double(subs(sigOlExpr, symVarVec, nomValVec)));
fprintf('  Symbolic OL ns_k    = %.6f    (论文表 5.2: -0.809126)\n', double(subs(sensStiffSym, symVarVec, nomValVec)));
fprintf('  Symbolic OL ns_m    = %.6f    (论文表 5.2: -0.190874)\n', double(subs(sensMassSym, symVarVec, nomValVec)));
fprintf('  Symbolic OL ns_z3   = %.6f    (论文表 5.1: -0.500408)\n', double(subs(sensDamp3Sym, symVarVec, nomValVec)));
end
