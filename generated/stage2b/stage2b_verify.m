% Auto-generated independent Stage 2B verification.
% MATLAB R2015a-compatible syntax.
%
% This script receives explicit numerical matrices from run.py and performs
% an independent generalized eigensolution. It does not call reference_m.

clear;
clc;
format long e;

output_dir = fileparts(mfilename('fullpath'));

M = [
    2.00000000000000000e+02 0.00000000000000000e+00 0.00000000000000000e+00;
    0.00000000000000000e+00 8.00000000000000000e+02 0.00000000000000000e+00;
    0.00000000000000000e+00 0.00000000000000000e+00 2.00000000000000000e+02
];

K = [
    7.10000000000000000e+06 -7.10000000000000000e+06 0.00000000000000000e+00;
    -7.10000000000000000e+06 1.42000000000000000e+07 -7.10000000000000000e+06;
    0.00000000000000000e+00 -7.10000000000000000e+06 7.10000000000000000e+06
];

phi_target_raw = [
    1.00000000000000000e+00 1.00000000000000000e+00 2.00000000000000000e+00;
    1.00000000000000000e+00 0.00000000000000000e+00 -1.00000000000000000e+00;
    1.00000000000000000e+00 -1.00000000000000000e+00 2.00000000000000000e+00
];

zeta_flex = 5.00000000000000010e-03;
f_acs_hz = 1.00000000000000000e+00;
zeta_acs = 7.06999999999999962e-01;

[phi, lambda_matrix] = eig(K, M);
lambda = real(diag(lambda_matrix));
[lambda, order] = sort(lambda, 'ascend');
phi = real(phi(:, order));

zero_threshold = 1.0e-7;
for eigen_index = 1:length(lambda)
    if abs(lambda(eigen_index)) <= zero_threshold
        lambda(eigen_index) = 0.0;
    end
end

modal_mass_target = phi_target_raw' * M * phi_target_raw;
phi_target = phi_target_raw ...
    * diag(1.0 ./ sqrt(diag(modal_mass_target)));

for mode_index = 1:size(phi, 2)
    generalized_mass = phi(:, mode_index)' * M * phi(:, mode_index);
    phi(:, mode_index) = phi(:, mode_index) / sqrt(generalized_mass);

    alignment = phi(:, mode_index)' * M * phi_target(:, mode_index);
    if alignment < 0.0
        phi(:, mode_index) = -phi(:, mode_index);
    end
end

lambda_nonnegative = max(lambda, zeros(size(lambda)));
omega_raw = sqrt(lambda_nonnegative);
frequency_hz = omega_raw / (2.0 * pi);

modal_mass_numeric = phi' * M * phi;
modal_stiffness_numeric = phi' * K * phi;

omega_stabilized = [2.0*pi*f_acs_hz; omega_raw(2); omega_raw(3)];
zeta_stabilized = [zeta_acs; zeta_flex; zeta_flex];

A_stabilized = [zeros(3, 3), eye(3);
                -diag(omega_stabilized.^2), ...
                -2.0*diag(zeta_stabilized .* omega_stabilized)];

condition_stabilized = cond(A_stabilized);
state_eigenvalues = eig(A_stabilized);

dlmwrite(fullfile(output_dir, 'octave_eigenvalues.csv'), ...
         lambda, 'delimiter', ',', 'precision', '%.17e');

dlmwrite(fullfile(output_dir, 'octave_omega_raw.csv'), ...
         omega_raw, 'delimiter', ',', 'precision', '%.17e');

dlmwrite(fullfile(output_dir, 'octave_frequency_hz.csv'), ...
         frequency_hz, 'delimiter', ',', 'precision', '%.17e');

dlmwrite(fullfile(output_dir, 'octave_modes.csv'), ...
         phi, 'delimiter', ',', 'precision', '%.17e');

dlmwrite(fullfile(output_dir, 'octave_target_modal_mass.csv'), ...
         modal_mass_target, 'delimiter', ',', 'precision', '%.17e');

dlmwrite(fullfile(output_dir, 'octave_numeric_modal_mass.csv'), ...
         modal_mass_numeric, 'delimiter', ',', 'precision', '%.17e');

dlmwrite(fullfile(output_dir, 'octave_numeric_modal_stiffness.csv'), ...
         modal_stiffness_numeric, 'delimiter', ',', 'precision', '%.17e');

dlmwrite(fullfile(output_dir, 'octave_condition_stabilized.csv'), ...
         condition_stabilized, 'delimiter', ',', 'precision', '%.17e');

dlmwrite(fullfile(output_dir, 'octave_state_eigenvalues_real.csv'), ...
         real(state_eigenvalues), 'delimiter', ',', 'precision', '%.17e');

dlmwrite(fullfile(output_dir, 'octave_state_eigenvalues_imag.csv'), ...
         imag(state_eigenvalues), 'delimiter', ',', 'precision', '%.17e');

disp('OCTAVE_STAGE2B_COMPLETED');
disp('Generalized eigenvalues:');
disp(lambda);
disp('Natural frequencies in Hz:');
disp(frequency_hz);
disp('Stabilized state-matrix condition number:');
disp(condition_stabilized);
