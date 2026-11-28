%% ========================================================================
% Description:
% Re-runs the Amy pipeline (data_amy + get_constraint_amy.m) using the
% exact (RBFtype, Guarantee, Lyapunov_discount, n_centers) combinations
% that are already known to succeed in the ORIGINAL pipeline, per
% results/<example>/*_barrier.mat. Unlike invariant_set_amy.m (a Cartesian
% sweep over shared parameters), this runs an explicit list of tuples
% since the known-good configuration differs per example.
%
% Two examples have no historical successful run to copy and are skipped:
%   - double_pendulum: no results/double_pendulum/*_barrier.mat exists at all
%   - relaxed_soft_landing: no old counterpart succeeded either, and its
%     data_amy file is empty regardless (see gen_amy.m)
%
% nothing_but_net borrows cornhole's config as the closest dynamical
% analogue, even though its constraint set is different (see
% get_constraint_amy.m) — flagged in the run list below.

%% Workspace
clear; close all; clc
addpath('systems');
t_total = tic;

%% Fixed Parameters
lp_timeout_min = 5;   % LP wall-clock timeout in minutes (0 = no limit)
delta = 0;
L_phi = 1; L_f = 1.1; L_g = 1;

%% Known-good runs: {example, RBFtype, Guarantee, ld, nc, source_note}
runs = {
    'underdamped_linear',     'bump',     'deterministic', 0.10, 30, 'linear'
    'underdamped_linear',     'bump',     'probabilistic', 0.10, 30, 'linear'
    'underdamped_linear',     'gauss',    'probabilistic', 0.10, 11, 'linear'
    'soft_landing',           'bump',     'probabilistic', 0.10, 31, 'soft_landing'
    'pendulum',               'bump',     'deterministic', 0.10, 21, 'pendulum'
    'pendulum',               'bump',     'probabilistic', 0.10, 31, 'pendulum'
    'inverted_pendulum',      'bump',     'deterministic', 0.10, 21, 'inverted_pendulum'
    'inverted_pendulum',      'bump',     'probabilistic', 0.10, 21, 'inverted_pendulum'
    'van_der_pol_oscillator', 'bump',     'deterministic', 0.10, 21, 'van_der_pol'
    'van_der_pol_oscillator', 'bump',     'probabilistic', 0.10, 21, 'van_der_pol'
    'duffing_oscillator',     'bump',     'deterministic', 0.10, 31, 'duffing'
    'duffing_oscillator',     'bump',     'probabilistic', 0.10, 31, 'duffing'
    'julia_recursion',        'bump',     'deterministic', 0.10, 31, 'julia'
    'julia_recursion',        'triangle', 'deterministic', 0.10, 61, 'julia'
    'bicycle',                'bump',     'probabilistic', 0.10, 31, 'bicycle'
    'bicycle',                'triangle', 'probabilistic', 0.10, 31, 'bicycle'
    'power_system',           'bump',     'probabilistic', 0.10, 31, 'power'
    'power_system',           'thinplate','deterministic', 0.10, 21, 'power'
    'power_system',           'thinplate','probabilistic', 0.10, 21, 'power'
    'lorenz_attractor',       'thinplate','deterministic', 0.10, 11, 'lorenz'
    'lorenz_attractor',       'thinplate','probabilistic', 0.10, 6,  'lorenz'
    'nothing_but_net',        'thinplate','deterministic', 0.10, 5,  'cornhole (different constraint — best-effort)'
    'nothing_but_net',        'thinplate','probabilistic', 0.10, 4,  'cornhole (different constraint — best-effort)'
    'moon_lander',            'thinplate','probabilistic', 0.10, 3,  'moon_lander'
};

n_runs = size(runs, 1);
fprintf('=== Known-good replay: %d run(s) total ===\n\n', n_runs);

%% Main loop
for run_idx = 1:n_runs
example   = runs{run_idx,1};
RBFtype   = runs{run_idx,2};
Guarantee = runs{run_idx,3};
ld        = runs{run_idx,4};
nc        = runs{run_idx,5};
source    = runs{run_idx,6};

fprintf('\n[%d/%d] %s | %s | ld=%.2f | %s | nc=%d  (source: %s)\n', ...
        run_idx, n_runs, example, Guarantee, ld, RBFtype, nc, source);
fprintf('%s\n', repmat('-', 1, 60));
t_run = tic;

%% Load data
load(fullfile('data_amy', [example, '.mat']))
n = size(z, 1);
if isempty(z)
    fprintf('  --> No data (empty constraint set) — skipping.\n');
    continue
end
Oinf = [];

%% Constraint set
g = get_constraint_amy(example);

%% Filter samples outside X
g_value   = g(z);
in_X_mask = g_value <= 1;
z_filt    = z(:, in_X_mask);
z_p_filt  = z_p(:, in_X_mask);
fprintf('Samples in X: %d / %d (%.1f%%)\n', size(z_filt,2), numel(in_X_mask), 100*mean(in_X_mask));

%% Compute invariant set
[theta, centers, spacing_vec, t_rbf, t_lp] = compute_invariant_set( ...
    z_filt, z_p_filt, g, nc, RBFtype, Guarantee, ...
    ld, delta, L_phi, L_f, L_g, lp_timeout_min);

if isempty(theta)
    fprintf('  --> LP failed or timed out — skipping this run.\n');
    continue
end

%% Barrier function handle
V_func = @(x) (theta' * [g(x); rbf(x, centers, RBFtype, spacing_vec); ones(1,size(x,2))]) ...
               .* (g(x) <= 1) + g(x) .* (g(x) > 1);

center_bounds = [min(z_filt,[],2), max(z_filt,[],2)];
V_data = V_func(z_filt);
fprintf('States in learned set: %d / %d (%.1f%%)\n', sum(V_data<=1), size(z_filt,2), 100*mean(V_data<=1));

%% Visualize
tic
if n == 2
    plot_invariant_2d(example, g, V_func, center_bounds, Oinf);
elseif n == 3
    plot_invariant_3d(example, g, V_func, center_bounds, Oinf);
else
    plot_invariant_nd(example, n, z_filt, g, V_func, center_bounds);
end
t_plot = toc;
fprintf('Visualization: %.2f s\n', t_plot);

%% Save
results_dir = fullfile('results_amy', example);
if ~exist(results_dir, 'dir'), mkdir(results_dir); end
base_name = sprintf('%s_%s_%s_ld%.2f_nc%d', example, RBFtype, Guarantee, ld, nc);

if n <= 5
    fig_base = fullfile(results_dir, base_name);
    savefig(gcf, [fig_base, '.fig']);
    exportgraphics(gcf, [fig_base, '.png'], 'Resolution', 300);
end

save(fullfile(results_dir, [base_name, '_barrier.mat']), ...
    'example', 'theta', 'centers', 'spacing_vec', 'RBFtype', ...
    'Guarantee', 'ld', 'nc', 'n', 'delta', 'L_phi', 'L_f', 'L_g');

fprintf('Saved to %s  (%.2f s)\n', results_dir, toc(t_run));

end

fprintf('\n=== All runs complete. Total: %.2f s ===\n', toc(t_total));
