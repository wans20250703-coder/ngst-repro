function iso = build_rwa_isolator(f_iso, zeta_iso)
% BUILD_RWA_ISOLATOR 构建 6 轴并联二阶反作用飞轮 (RWA) 隔振器状态空间模型
%
% 论文章节与公式出处:
%   - de Weck & Miller (1999) Ch. 6.2.2 (p.176-178, 图 6.6)
%   - 式(6.3): 6轴二阶隔振器单轴传递函数与平方传递率
%       G_iso(s) = w_iso^2 / (s^2 + 2*zeta_iso*w_iso*s + w_iso^2)
%
% 输入:
%   f_iso    - (可选) 隔振器固有频率 [Hz] (默认 2.0)
%   zeta_iso - (可选) 隔振器阻尼比 (默认 0.20)
%
% 输出:
%   iso      - 结构体: .A_iso (12x12), .B_iso (12x6), .C_iso (6x12), .D_iso (6x6),
%              .f_iso, .zeta_iso, .w_iso, .n_states (12), .transmissibility_sq
%
% 严格兼容 MATLAB R2015a 与 GNU Octave 7.3.0 (单文件单函数，无工具箱依赖)。

if nargin < 1 || isempty(f_iso)
    isoFeq = 2.0;
else
    isoFeq = f_iso;
end

if nargin < 2 || isempty(zeta_iso)
    isoDamp = 0.20;
else
    isoDamp = zeta_iso;
end

if isoFeq <= 0.0 || isoDamp <= 0.0
    error('build_rwa_isolator:InvalidParameter', ...
          '隔振器频率 f_iso 与阻尼比 zeta_iso 必须严格为正。');
end

isoRad = 2.0 * pi * isoFeq;

%% 1. 式(6.3): 6 轴并联 12 状态良好条件数实现 (严格真 D_iso = 0)
% 状态定义: x = [y; y_dot / w_iso] (12x1)，保证 A_iso 条件数接近 1
%   y_dot =  w_iso * v
%   v_dot = -w_iso * y - 2 * zeta_iso * w_iso * v + w_iso * u
isoAMat = [ zeros(6, 6),          isoRad * eye(6); ...
           -isoRad * eye(6), -2.0 * isoDamp * isoRad * eye(6)];
isoBMat = [ zeros(6, 6); ...
            isoRad * eye(6)];
isoCMat = [ eye(6), zeros(6, 6)];
isoDMat = zeros(6, 6);

%% 2. 式(6.3): 单边传递率平方函数句柄 |G_iso(j*2*pi*f)|^2
transSqFn = @(f_hz) 1.0 ./ ((1.0 - (f_hz ./ isoFeq).^2).^2 + ...
                            (2.0 * isoDamp .* (f_hz ./ isoFeq)).^2);

%% 3. 封装输出结构体
iso = struct();
iso.A_iso               = isoAMat;
iso.B_iso               = isoBMat;
iso.C_iso               = isoCMat;
iso.D_iso               = isoDMat;
iso.f_iso               = isoFeq;
iso.zeta_iso            = isoDamp;
iso.w_iso               = isoRad;
iso.n_states            = size(isoAMat, 1);
iso.transmissibility_sq = transSqFn;

end
