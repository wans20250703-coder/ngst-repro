function [f_mat, E_total] = compute_group_strain_energy(fem, Phi, mode_indices)
% COMPUTE_GROUP_STRAIN_ENERGY 计算 NGST 8 单元组模态应变能占比 (groupse.m)
% 依据: de Weck & Miller (1999) Ch. 5.3
%   - 式(5.28): 8 单元组模态应变能占比 groupse
%     f_ij = (0.5 * phi_j' * K_i * phi_j) / (0.5 * phi_j' * K * phi_j), i = 1..8
% 兼容: MATLAB R2015a 与 GNU Octave 7.3+ (单文件单函数)
%
% 输入:
%   fem          - build_ngst810_fem 生成的有限元模型结构体 (含 K 与 K_groups{1..8})
%   Phi          - 模态振型矩阵 (n_dof x n_modes)
%   mode_indices - (可选) 待计算模态列索引数组 (默认 1:size(Phi, 2))
%
% 输出:
%   f_mat        - 8 x length(mode_indices) 应变能占比矩阵 (柔性模态每列和为 1.0)
%   E_total      - 1 x length(mode_indices) 各模态总弹性应变能

NumCol = size(Phi, 2);
if nargin < 3 || isempty(mode_indices)
    ModIdxVec = 1:NumCol;
else
    ModIdxVec = mode_indices;
end

NumSel       = length(ModIdxVec);
NumGrp       = length(fem.K_groups);
StrEnFracMat = zeros(NumGrp, NumSel);
StrEnTotVec  = zeros(1, NumSel);

% 式(5.28): 8 单元组模态应变能占比 groupse
for SelIdx = 1:NumSel
    ModIdx   = ModIdxVec(SelIdx);
    PhiVec   = Phi(:, ModIdx);
    StrEnTot = 0.5 * (PhiVec' * (fem.K * PhiVec));
    StrEnTotVec(SelIdx) = StrEnTot;

    if StrEnTot > 1e-12
        for GrpIdx = 1:NumGrp
            StrEnGrp = 0.5 * (PhiVec' * (fem.K_groups{GrpIdx} * PhiVec));
            StrEnFracMat(GrpIdx, SelIdx) = StrEnGrp / StrEnTot;
        end
    else
        % 刚体模态无弹性应变能
        StrEnFracMat(:, SelIdx) = zeros(NumGrp, 1);
    end
end

f_mat   = StrEnFracMat;
E_total = StrEnTotVec;
end
