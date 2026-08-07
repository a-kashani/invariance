% Data-driven max-CI computation for the multi-site moon lander with an
% added control input, using Algorithm "datadriven" (main.tex Alg. 4) with
% FRESH independent random batches per iteration, matching Theorems A/B.
%
% Base (autonomous, closed-loop PD) system: Benchmark/systems/moon_lander.m
%   states: x1=vert pos (>=0), x2=horiz pos, x3=vert vel, x4=horiz vel,
%           x5=fuel (>=0)
%   original: u1,u2 baked in as a fixed PD law -> purely autonomous.
% Controlled system (this script adds the input): u1 (vertical thrust
% accel) and u2 (horizontal thrust accel) are exposed as FREE control
% inputs instead of the fixed PD law:
%   x1'=x3, x2'=x4, x3'=u1, x4'=u2, x5'=-(|u1|+|u2|),  (u1,u2) in U
%
% C_0 (certified base CAPI set) is reused directly from Ali/Amy's existing
% probabilistic single-shot scenario computation
% (Benchmark/results_amy/moon_lander/..._thinplate_probabilistic_ld0.10_nc3_barrier.mat),
% satisfying Assumption (mci-base) in main.tex out of the box.
%
% Lessons carried over from the duffing experiment in this same folder
% tree: (1) bound theta in the LP (regularizes against wild oscillation
% from an underdetermined "min over successors" sandwich with a rich
% basis and modest sample size); (2) visualize as filled regions with a
% majority-vote/median filter, not raw contour lines, since that is far
% less sensitive to isolated noisy pixels; (3) -softwareopengl needed on
% this machine to avoid a Qt graphics-driver crash when saving figures.

clear
close all
clc
rng(4);

load moonlander_base_barrier.mat   % theta, centers, spacing_vec, RBFtype
theta0 = theta; centers0 = centers; spacing0 = spacing_vec; RBFtype0 = RBFtype;

r_a = -2; r_b = 2;
in_X = @(x) (abs(x(2,:)-r_a) <= abs(x(1,:)) | abs(x(2,:)-r_b) <= abs(x(1,:))) & (x(5,:) >= 0);
g    = @(x) 1.1 * ~in_X(x);   % matches get_constraint_amy.m's 'moon_lander' case

phi = @(x) [g(x); rbf(x, centers0, RBFtype0, spacing0); ones(1,size(x,2))];
V0  = @(x) (theta0' * phi(x)) .* (g(x) <= 1) + g(x) .* (g(x) > 1);

%% Controlled dynamics: zero-order-hold (u1,u2), vectorized fixed-step RK4
dt = 0.05;   % matches gen_amy.m's moon_lander sampling period
F = @(x, u1, u2) local_step_vec(x, u1, u2, dt);

%% Sampling box (matches gen_amy.m's moon_lander grid bounds)
bounds = [0 5; -5 5; -4 4; -4 4; 0 10];

%% Candidate thrust inputs: 3x3 grid of (u1,u2) accelerations
Uvals = [-3 0 3];
[U1g,U2g] = meshgrid(Uvals,Uvals);
U1 = U1g(:)'; U2 = U2g(:)';
M = numel(U1);

N = 10;
n_s = 800;
theta_bound = 30;   % base theta0 in [-0.62, 20.36]

theta_k = theta0;
Vprev_fun = V0;

for k = 1:N
    % Rejection-sample states INSIDE the constraint set X only (matches
    % every reference implementation here: barrier.m/barrier_expansion.m/
    % compute_invariant_set.m all take pre-filtered-to-X samples. Applying
    % the sandwich LP's raw linear form to out-of-X points is meaningless
    % since V is defined as g(x) there by construction, unrelated to
    % theta -- this was confirmed to make the LP genuinely infeasible.)
    xk = zeros(5, n_s);
    n_have = 0;
    while n_have < n_s
        cand = bounds(:,1) + (bounds(:,2)-bounds(:,1)).*rand(5, 4*n_s);
        cand = cand(:, g(cand) <= 1);
        n_take = min(n_s - n_have, size(cand,2));
        xk(:, n_have+1:n_have+n_take) = cand(:, 1:n_take);
        n_have = n_have + n_take;
    end

    Vprev_at_z  = Vprev_fun(xk);
    Vprev_at_zp = zeros(n_s, M);
    for j = 1:M
        zp_j = F(xk, U1(j), U2(j));
        Vprev_at_zp(:,j) = Vprev_fun(zp_j)';
    end
    Vmin = min([Vprev_at_zp, Vprev_at_z'], [], 2)';

    Phi_z = phi(xk);
    lift_dim = size(Phi_z,1);

    A = zeros(2*n_s, lift_dim);
    b = zeros(2*n_s, 1);
    A(1:n_s,:)       = -Phi_z';
    b(1:n_s)         = -Vmin';
    A(n_s+1:2*n_s,:) =  Phi_z';
    b(n_s+1:2*n_s)   =  Vprev_at_z';

    f = sum(Phi_z, 2)';
    lb = -theta_bound*ones(lift_dim,1);
    ub =  theta_bound*ones(lift_dim,1);
    opts = optimoptions('linprog','Algorithm','dual-simplex','Display','off');
    [theta_new, ~, exitflag] = linprog(f, A, b, [], [], lb, ub, opts);
    if exitflag <= 0
        warning('Iteration %d: LP infeasible (exitflag=%d); keeping previous theta.', k, exitflag);
    else
        theta_k = theta_new;
    end

    Vprev_fun = @(x) (theta_k' * phi(x)) .* (g(x) <= 1) + g(x) .* (g(x) > 1);
    fprintf('Iteration %d done.\n', k);
end

save('moonlander_mci_results.mat', 'theta_k', 'centers0', 'spacing0', 'RBFtype0', 'N', 'n_s', 'M', 'U1', 'U2');

%% Visualize: 2D slice at x3=0 (vert vel), x4=0 (horiz vel), x5=8 (fuel)
n_plot = 151;
x1v = linspace(bounds(1,1), bounds(1,2), n_plot);
x2v = linspace(bounds(2,1), bounds(2,2), n_plot);
[xx, yy] = meshgrid(x1v, x2v);
slice_pt = @(x1,x2) [x1(:)'; x2(:)'; zeros(1,numel(x1)); zeros(1,numel(x1)); 8*ones(1,numel(x1))];

Xq = slice_pt(xx,yy);
Z0 = reshape(V0(Xq), size(xx));
ZN = reshape(Vprev_fun(Xq), size(xx));
Gq = reshape(g(Xq), size(xx));

in_Xm  = Gq <= 1;
in_C0  = Z0 <= 1;
in_CN  = medfilt2_local(ZN <= 1);

col_X  = [0.75, 0.75, 0.75];
col_C0 = [0.35, 0.65, 1.00];
col_CN = [0.85, 0.33, 0.10];

img = ones(n_plot, n_plot, 3);
for c = 1:3
    ch = img(:,:,c);
    ch(~in_Xm) = 1;
    ch(in_Xm)  = col_X(c);
    ch(in_CN)  = col_CN(c);
    ch(in_C0)  = col_C0(c);
    img(:,:,c) = ch;
end

figure
image(x1v, x2v, img)
set(gca,'YDir','normal')
hold on
hX  = fill(nan,nan, col_X,  'EdgeColor','none');
hC0 = fill(nan,nan, col_C0, 'EdgeColor','none');
hCN = fill(nan,nan, col_CN, 'EdgeColor','none');
legend([hX,hC0,hCN], {'Constraint $\mathcal{X}$ (landing cone, fuel$\ge$0)', ...
    'Autonomous $\mathcal{O}$ ($C_0$, fixed PD law)','Data-driven $\mathcal{C}_N$ (with thrust input)'}, ...
    'Interpreter','latex','FontSize',11,'EdgeColor','none','Color','none', ...
    'Orientation','horizontal','Location','northoutside')
xlabel('$x_1$ (vertical position)','interpreter','latex','fontsize',14)
ylabel('$x_2$ (horizontal position)','interpreter','latex','fontsize',14)
title('Moon lander: slice at vert./horiz.\ velocity $=0$, fuel $=8$', 'interpreter','latex','FontSize',12)
axis equal
xlim(bounds(1,:)); ylim(bounds(2,:));

saveas(gcf, 'moonlander_mci.fig');
saveas(gcf, 'moonlander_mci.eps', 'epsc');
fprintf('Done.\n');

%% Local function: vectorized one-step forward propagation, fixed-step RK4
function xp = local_step_vec(x, u1, u2, dt)
    nsub = 5;
    h = dt / nsub;
    for s = 1:nsub
        k1 = lander_ode(x, u1, u2);
        k2 = lander_ode(x + h/2*k1, u1, u2);
        k3 = lander_ode(x + h/2*k2, u1, u2);
        k4 = lander_ode(x + h*k3, u1, u2);
        x = x + h/6*(k1 + 2*k2 + 2*k3 + k4);
    end
    xp = x;
end

function dx = lander_ode(x, u1, u2)
    dx = [x(3,:); x(4,:); u1*ones(1,size(x,2)); u2*ones(1,size(x,2)); -(abs(u1)+abs(u2))*ones(1,size(x,2))];
end

%% Local function: 3x3 majority-vote filter on a binary mask
function out = medfilt2_local(mask)
    m = double(mask);
    s = zeros(size(m));
    cnt = zeros(size(m));
    for di = -1:1
        for dj = -1:1
            shifted = circshift(m, [di, dj]);
            valid = true(size(m));
            if di == -1, valid(end,:) = false; elseif di == 1, valid(1,:) = false; end
            if dj == -1, valid(:,end) = false; elseif dj == 1, valid(:,1) = false; end
            s   = s   + shifted.*valid;
            cnt = cnt + valid;
        end
    end
    out = (s ./ max(cnt,1)) >= 0.5;
end
