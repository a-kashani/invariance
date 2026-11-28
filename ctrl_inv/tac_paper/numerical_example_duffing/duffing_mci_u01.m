% Copy of duffing_mci.m with the input bound changed to u in [-0.1, 0.1]; saves to *_u01 files.
% Data-driven max-CI computation for the Duffing oscillator with an added
% control input, using Algorithm "datadriven" (main.tex Alg. 4) with
% FRESH independent random batches per iteration, matching Theorems A/B.
%
% C_0 (certified base CAPI set) is reused directly from Ali/Amy's existing
% probabilistic single-shot scenario computation
% (Benchmark/results_amy/duffing_oscillator/..._probabilistic_ld0.10_nc31_barrier.mat),
% satisfying Assumption (mci-base) in main.tex out of the box.
%
% Design notes (numerical issues hit and fixed while building this):
%   - This system is bistable (a genuinely non-convex "double-well" PI
%     set); a smaller/smoother thin-plate basis that worked for the LTI
%     example is INFEASIBLE here (confirmed directly), which is why Ali/
%     Amy's richer 961-center bump basis is reused rather than refit.
%   - That richness, combined with the iterative "min over successors"
%     sandwich LP and only ~1000 fresh random samples/iteration (more
%     triggers a HiGHS solver crash, see below), is underdetermined enough
%     that an unregularized LP picks a technically-feasible but wildly
%     oscillating theta between samples. A tight box bound on theta
%     (matching the scale of the already-validated base theta0, whose
%     entries lie in [-1.6, 1.8]) regularizes this away.
%   - A HiGHS internal solver crash ("-1000@4") appears for n_s above
%     ~1500 on this problem size; capped at 1000.
%   - MATLAB needs -softwareopengl on this machine to avoid an unrelated
%     Qt graphics-driver crash when saving figures in -batch mode.
%
% Base (autonomous, u=0) system: Benchmark/systems/duffing_oscillator.m
%   x1' = x2,  x2' = x1 - x1^3,  X = { x : |x2| <= 0.7 }
% Controlled system (this script adds the input):
%   x1' = x2,  x2' = x1 - x1^3 + u,   u in U = [-0.5, 0.5]

clear
close all
clc
rng(2);

load duffing_base_barrier.mat   % theta, centers, spacing_vec, RBFtype, ...
theta0 = theta; centers0 = centers; spacing0 = spacing_vec; RBFtype0 = RBFtype;

g = @(x) abs(x(2,:)) / 0.7;    % X = {x : g(x) <= 1}, matches get_constraint_amy.m

phi = @(x) [g(x); rbf(x, centers0, RBFtype0, spacing0); ones(1,size(x,2))];
V0  = @(x) (theta0' * phi(x)) .* (g(x) <= 1) + g(x) .* (g(x) > 1);

%% Controlled dynamics: zero-order-hold input, vectorized fixed-step RK4
dt = 0.1;
F = @(x, u) local_step_vec(x, u, dt);

%% Iterative expansion with fresh independent batches
bounds = [-2, 2; -0.672, 0.672];   % matched to the loaded centers' coverage
U = linspace(-0.1, 0.1, 11);   % input bound changed to [-0.1, 0.1]
M = numel(U);
N = 10;
n_s = 1000;          % below the empirical HiGHS crash threshold (~1500)
theta_bound = 2;     % tight regularizing box (base theta0 in [-1.6, 1.8])

theta_k = theta0;
Vprev_fun = V0;

[xx, yy] = meshgrid(linspace(bounds(1,1),bounds(1,2),151), linspace(bounds(2,1),bounds(2,2),151));
Z_hist = cell(N,1);

for k = 1:N
    xk = bounds(:,1) + (bounds(:,2)-bounds(:,1)).*rand(2, n_s);

    Vprev_at_z  = Vprev_fun(xk);
    Vprev_at_zp = zeros(n_s, M);
    for j = 1:M
        zp_j = F(xk, U(j));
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
    Z_hist{k} = reshape(Vprev_fun([xx(:)'; yy(:)']), size(xx));
    fprintf('Iteration %d done.\n', k);
end

%% Plot: filled-region comparison of C_0 (base PI, autonomous) vs C_N
%  (data-driven CACI set after adding the control input), matching
%  Benchmark/plot_invariant_2d.m's image-based style. A filled-region plot
%  is far less sensitive to small per-pixel boundary noise from the LP
%  (isolated mislabeled pixels just look like small dents/flecks in a
%  filled area) than raw contour lines, which draw every noisy wiggle.
%  A 3x3 median filter on the V<=1 mask further suppresses isolated
%  mislabeled pixels (salt-and-pepper noise) without altering the
%  macroscopic set shape.
Z0 = reshape(V0([xx(:)'; yy(:)']), size(xx));
ZN = Z_hist{N};

in_X  = abs(yy) <= 0.7;
in_C0 = Z0 <= 1;
in_CN = medfilt2_local(ZN <= 1);

col_X  = [0.75, 0.75, 0.75];
col_C0 = [0.35, 0.65, 1.00];
col_CN = [0.85, 0.33, 0.10];

img = ones(size(xx,1), size(xx,2), 3);
for c = 1:3
    ch = img(:,:,c);
    ch(in_X)  = col_X(c);
    ch(in_CN) = col_CN(c);
    ch(in_C0) = col_C0(c);
    img(:,:,c) = ch;
end

figure
image(linspace(bounds(1,1),bounds(1,2),size(xx,2)), linspace(bounds(2,1),bounds(2,2),size(xx,1)), img)
set(gca,'YDir','normal')
hold on
box_x = [2 2 -2 -2 2];
box_y = [0.7 -0.7 -0.7 0.7 0.7];
plot(box_x, box_y, 'k-', 'LineWidth', 1);

hX  = fill(nan,nan, col_X,  'EdgeColor','none');
hC0 = fill(nan,nan, col_C0, 'EdgeColor','none');
hCN = fill(nan,nan, col_CN, 'EdgeColor','none');
legend([hX,hC0,hCN], {'Constraint $\mathcal{X}$','Autonomous $\mathcal{O}$ ($C_0$, $u=0$)','Data-driven $\mathcal{C}_N$ (with input)'}, ...
    'Interpreter','latex','FontSize',12,'EdgeColor','none','Color','none', ...
    'Orientation','horizontal','Location','northoutside')

axis equal
xlim(bounds(1,:)); ylim([bounds(2,1)-0.05, bounds(2,2)+0.05]);
xlabel('$x_1$','interpreter','latex','fontsize',16)
ylabel('$x_2$','interpreter','latex','fontsize',16)
set(gca,'FontSize',13)
title('Duffing oscillator: data-driven max-CI expansion')

saveas(gcf, 'duffing_mci_u01.fig');
saveas(gcf, 'duffing_mci_u01.eps', 'epsc'); saveas(gcf, 'duffing_mci_u01.png');
save('duffing_mci_results_u01.mat', 'theta_k', 'centers0', 'spacing0', 'RBFtype0', 'N', 'n_s', 'M', 'U');
fprintf('Done.\n');

%% Local function: vectorized one-step forward propagation under
%  zero-order-hold u, fixed-step RK4 (nsub substeps of size dt/nsub).
function xp = local_step_vec(x, u, dt)
    nsub = 5;
    h = dt / nsub;
    for s = 1:nsub
        k1 = duffing_ode(x, u);
        k2 = duffing_ode(x + h/2*k1, u);
        k3 = duffing_ode(x + h/2*k2, u);
        k4 = duffing_ode(x + h*k3, u);
        x = x + h/6*(k1 + 2*k2 + 2*k3 + k4);
    end
    xp = x;
end

function dx = duffing_ode(x, u)
    dx = [x(2,:); x(1,:) - x(1,:).^3 + u];
end

%% Local function: 3x3 majority-vote filter on a binary mask (avoids
%  requiring the Image Processing Toolbox's medfilt2).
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
