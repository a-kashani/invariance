%% gen_amy.m
% Generates grid-sampled state-transition data (z, z_p) for the benchmark
% systems in Benchmark/systems (see systems/README.md for the class
% interface: sys = <name>(dt, continuous);
% [x+,safe] = sys.sampleStateSuccessor(x,t)          for continuous-time
% [x+,safe] = sys.sampleStateSuccessor_discrete(x,t) for discrete-time).
%
% Mirrors generate_all_data.m / gen_data.m: builds a uniform grid over
% each system's state space, steps it forward via the system's own class
% methods instead of a raw f(x) handle, then keeps only the samples whose
% starting state z is in the constraint set (evalSafety(z)==1) — z_p is
% not filtered, matching compute_invariant_set.m's convention that
% (z, z_p) are "pre-filtered to X" on the z side only.
%
% Grid bounds/point counts are matched to the density (per-dimension grid
% spacing) already used for the corresponding system in generate_all_data.m
% / data_grid, so the two datasets are comparable in resolution.
%
% NOTE for the invariant-set computation stage: compute_invariant_set.m
% builds its RBF center grid from [min(z,[],2), max(z,[],2)] and then
% filters centers with g(centers)<=1. For these systems there is no
% algebraic g(x); use the matching evalSafety(x)==1 in its place, and
% reuse the same bounds/gridding used here for the centers.
%
% Each system is saved to data_amy/<name>.mat with:
%   z       - [n x N] state samples, all satisfying evalSafety(z)==1
%   z_p     - [n x N] one-step successors (not filtered)
%   safe_zp - [1 x N] evalSafety(z_p)

clear; clc

here   = fileparts(mfilename('fullpath'));
addpath(fullfile(here, 'systems'));
outdir = fullfile(here, 'data_amy');
if ~exist(outdir, 'dir'), mkdir(outdir); end

%% =========================================================================
%  2D Benchmarks
%% =========================================================================

% -- Underdamped Linear System -- (wn=5, zeta=0.1)
% Constraint: |x1| <= 1
gen_data_amy('underdamped_linear', 0.02, 1, ...
    [-1.1, 1.1; ...    % x1: position
     -8,   8  ], ...   % x2: velocity
    51, outdir)

% -- Soft Landing -- (k1=1, k2=2, gamma_low=0.1, gamma_high=0.5)
% Constraint: -gamma_low*x1 <= x2 <= -gamma_high*x1, x1 <= 0
gen_data_amy('soft_landing', 0.01, 1, ...
    [-5,   0.1; ...    % x1: position
     -0.1, 3  ], ...   % x2: velocity
    51, outdir)

% -- Relaxed Soft Landing -- (soft_landing shifted by epsilon=0.5)
% NOTE: evalSafety's bounds are inverted whenever x1<=0 (always true here),
% so this constraint set is empty on any grid -> data_amy/relaxed_soft_landing.mat
% will end up with zero rows after the safe-z filter. Left as-is per request;
% same bounds as soft_landing so density matches if the class is ever fixed.
gen_data_amy('relaxed_soft_landing', 0.01, 1, ...
    [-5,   0.1; ...    % x1: position
     -0.1, 3  ], ...   % x2: velocity
    51, outdir)

% -- Pendulum -- (wn=5, zeta=0.1, nonlinear)
% Constraint: |x1| <= 1
gen_data_amy('pendulum', 0.02, 1, ...
    [-1.1, 1.1; ...    % x1: angle
     -8,   8  ], ...   % x2: angular velocity
    51, outdir)

% -- Inverted Pendulum -- (k1=4.4142, k2=2.3163)
% Constraint: trivial (X = R^2, region of attraction)
gen_data_amy('inverted_pendulum', 0.05, 1, ...
    [-2.5, 2.5; ...    % x1: angle
     -5,   5  ], ...   % x2: angular velocity
    51, outdir)

% -- Julia Recursion -- (xi1=-0.7, xi2=0.2; genuine discrete-time map)
% Constraint: ||x||_2 <= 1
% dt is unused (see gen_data_amy: discrete systems step via f(x) directly)
gen_data_amy('julia_recursion', 1, 0, ...
    [-1, 1; ...        % x1
     -1, 1], ...       % x2
    151, outdir)

% -- Van der Pol Oscillator -- (mu=0.1)
% Constraint: ||x||_inf <= 3
gen_data_amy('van_der_pol_oscillator', 0.1, 1, ...
    [-3, 3; ...
     -3, 3], ...
    51, outdir)

% -- Duffing Oscillator --
% Constraint: |x2| <= 0.7
gen_data_amy('duffing_oscillator', 0.1, 1, ...
    [-2,   2  ; ...    % x1: displacement
     -0.8, 0.8], ...   % x2: velocity
    51, outdir)

% -- Kinematic Bicycle Lane Keeping -- (v=20, l=1.6)
% Constraint: |x1| <= 2  (4 m lane)
gen_data_amy('bicycle', 0.05, 1, ...
    [-2,   2  ; ...    % x1: lateral position
     -0.5, 0.5], ...   % x2: heading angle
    51, outdir)

% -- Two-Machine Power System --
% Constraint: |x1| <= 3, |x2| <= 3
gen_data_amy('power_system', 0.05, 1, ...
    [-3, 3; ...        % x1: relative phase
     -3, 3], ...       % x2: relative frequency
    61, outdir)

%% =========================================================================
%  3D Benchmarks
%% =========================================================================

% -- Lorenz Attractor -- (sigma=10, rho=28, beta=8/3)
% Constraint: |x1|<=20, |x2|<=30, 0<=x3<=50
gen_data_amy('lorenz_attractor', 0.01, 1, ...
    [-20, 20; ...
     -30, 30; ...
       0, 50], ...
    21, outdir)

%% =========================================================================
%  4D Benchmarks
%% =========================================================================

% -- Cornhole -- (ballistic bean-bag toss)
% Constraint: non-convex — bag must pass through the board's hole
gen_data_amy('cornhole', 0.05, 1, ...
    [-4,  4; ...       % x1: horizontal position
     -4,  4; ...       % x2: vertical position
     -12, 12; ...      % x3: horizontal velocity
     -12, 12], ...     % x4: vertical velocity (positive = upward)
    8, outdir)

% -- Nothing But Net -- (ballistic double integrator + gravity; same
% dynamics form as cornhole, so reuse its bounds/npts for matching density)
% Constraint: |x1| <= 0.22 required only while |x2| <= 0.01 and x4 <= 0
gen_data_amy('nothing_but_net', 0.05, 1, ...
    [-4,  4; ...       % x1: horizontal position
     -4,  4; ...       % x2: vertical position
     -12, 12; ...      % x3: horizontal velocity
     -12, 12], ...     % x4: vertical velocity (positive = upward)
    8, outdir)

% -- Double Pendulum -- (m=1, l=1)
% Constraint: tip positions must not strike the wall
gen_data_amy('double_pendulum', 0.05, 1, ...
    [-pi, pi; ...      % x1: joint 1 angle
     -pi, pi; ...      % x2: joint 2 angle
     -5,  5; ...       % x3: joint 1 angular velocity
     -5,  5], ...      % x4: joint 2 angular velocity
    8, outdir)

%% =========================================================================
%  5D Benchmarks
%% =========================================================================

% -- Multi-Site Moon Lander -- (r_a=-2, r_b=2)
% Constraint: |x2-r_a|<=|x1| OR |x2-r_b|<=|x1|, x5>=0
gen_data_amy('moon_lander', 0.05, 1, ...
    [ 0,  5; ...       % x1: vertical position (>= 0, above ground)
     -5,  5; ...       % x2: horizontal position
     -4,  4; ...       % x3: vertical velocity
     -4,  4; ...       % x4: horizontal velocity
      0, 10], ...      % x5: fuel remaining (>= 0)
    8, outdir)

disp('Done. All data_amy files generated.')


%% =========================================================================
%  Local function: grid-sample a system via its own step function
%% =========================================================================
function gen_data_amy(sys_name, dt, continuous, bounds, npts, outdir)
% GEN_DATA_AMY  Grid-sample a Benchmark/systems dynamical system.
%
%   Builds a uniform grid of candidate state points, keeps only those
%   satisfying evalSafety(z)==1, then computes one-step successors z_p
%   (unfiltered) for the retained points via the system's own step method
%   (see systems/README.md). Saves z, z_p, safe_zp to <outdir>/<sys_name>.mat.

n = size(bounds, 1);
if isscalar(npts), npts = repmat(npts, n, 1); end
npts = round(npts(:));

grid_vecs = cell(n, 1);
for i = 1:n
    grid_vecs{i} = linspace(bounds(i,1), bounds(i,2), npts(i));
end
grids = cell(n, 1);
[grids{:}] = ndgrid(grid_vecs{:});
N_total = numel(grids{1});
z_full = zeros(n, N_total);
for i = 1:n
    z_full(i,:) = grids{i}(:)';
end

sys = feval(sys_name, dt, continuous);

safe_full = false(1, N_total);
for i = 1:N_total
    safe_full(i) = sys.evalSafety(z_full(:,i));
end
z = z_full(:, safe_full);
N = size(z, 2);

fprintf('System: %s  |  state dim: %d  |  grid points: %d  |  in constraint set: %d\n', ...
    sys_name, n, N_total, N);

z_p     = zeros(n, N);
safe_zp = zeros(1, N);
for i = 1:N
    if continuous
        [xPlus, safe] = sys.sampleStateSuccessor(z(:,i), 0);
    else
        % Genuine discrete-time recursion x+ = f(x): the base class's
        % sampleStateSuccessor_discrete Euler-integrates (x + dt*f(x)),
        % which is not the right semantics for a map, so step via f
        % directly (matches gen_data.m's treatment of 'julia').
        xPlus = sys.f(0, z(:,i));
        safe  = sys.evalSafety(xPlus);
    end
    z_p(:,i)   = xPlus(:);
    safe_zp(i) = safe;
end

filename = fullfile(outdir, [sys_name, '.mat']);
save(filename, 'z', 'z_p', 'safe_zp');
fprintf('Saved %d sample pairs to %s\n', N, filename);
end
