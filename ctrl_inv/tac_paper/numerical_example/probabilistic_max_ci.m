% Numerical example for the TAC paper: iterative data-driven max-CI
% computation with FRESH independent random batches per iteration
% (Algorithm "datadriven" / Theorems A & B in main.tex), as opposed to
% the reused deterministic grid in ../../Iterative_CI.m (which does not
% satisfy the theorems' independence assumption).
%
% Reuses barrier.m / barrier_expansion.m / rbf.m from ctrl_inv, and the
% system + O0 (autonomous max-PI set) from dataset1.mat.

clear
close all
clc
rng(1);  % reproducibility

load dataset1.mat  % provides sys, O0 (z,zp from the original deterministic grid are not used here)

g = @(x) (max(abs(x(1:2,:))));   % unit box constraint set X = {x : g(x) <= 1}

%% Basis and prior (same construction as Iterative_CI.m)
Num_centers_per_dim = 10;
c0 = linspace(-1,1,Num_centers_per_dim);
[c1,c2] = meshgrid(c0,c0);
basis.centers = [c1(:)';c2(:)'];
basis.spacing = 2/Num_centers_per_dim*[1;1];
basis.type = 'thinplate';

prior.guarantee = 'deterministic';
prior.Lyapunov_discount = 0.1;
prior.L_phi = 0.5;
prior.L_f = 1.4;
prior.L_g = 1;

A = sys.A;
B = sys.B;
u = -1:0.1:1;         % M fixed input samples covering U = [-1,1]
M = length(u);

%% Initial CACI set C_0
% Seed C_0 with a small number of deterministic-guarantee samples on a
% coarse grid at u=0 (mirrors Iterative_CI.m's initial barrier, which is
% itself a valid, certified CACI set under Lipschitz bounds -- consistent
% with Assumption (A2), "certified base set").
n0 = 10;
c0_grid = linspace(-1,1,n0);
[gx1,gx2] = meshgrid(c0_grid,c0_grid);
x0 = [gx1(:)';gx2(:)'];
xp0 = A*x0;  % u = 0 successor
prior.data_spacing = 0.01*sqrt(2)*norm(x0(:,1)-x0(:,2));
bar = barrier(prior, x0, xp0, g, basis);

%% Iterative expansion with FRESH independent random batches per iteration
N = 10;        % iteration budget
n_s = 200;     % fresh samples per iteration

ctrl_bar = bar;
empirical_inaccuracy = zeros(N,1);   % empirical P_x{E_k} per iteration

[xx, yy] = meshgrid(linspace(-1.2,1.2,101));
Z_history = cell(N,1);

n_test = 5000;  % independent Monte Carlo test set per iteration, for validation only

for k = 1:N
    % Fresh batch D_k: n_s random states, all M inputs applied to each
    xk = -1 + 2*rand(2, n_s);
    z_k  = zeros(3, n_s*M);
    zp_k = zeros(3, n_s*M);
    for jIdx = 1:M
        cols = (jIdx-1)*n_s+1 : jIdx*n_s;
        succ = A*xk + B*u(jIdx);
        z_k(:,cols)  = [xk;   u(jIdx)*ones(1,n_s)];
        zp_k(:,cols) = [succ; u(jIdx)*ones(1,n_s)];
    end

    V_prev = ctrl_bar;
    ctrl_bar = barrier_expansion(prior, ctrl_bar, z_k, zp_k, g, basis);

    % --- empirical validation on an INDEPENDENT test set (not used in the LP) ---
    x_test = -1.1 + 2.2*rand(2, n_test);  % slightly larger than X to also see boundary effects
    Vk_test  = arrayfun(@(px,py) ctrl_bar.fun([px;py]), x_test(1,:), x_test(2,:));
    in_Ck = Vk_test <= 1;
    % check the E_k bad event: x in C_k but every successor leaves C_{k-1}, or x not in X
    bad = false(1,n_test);
    for i = find(in_Ck)
        succs = A*x_test(:,i) + B*u(:)';
        Vprev_succ = arrayfun(@(px,py) V_prev.fun([px;py]), succs(1,:), succs(2,:));
        not_admissible = g(x_test(:,i)) > 1;
        no_good_successor = all(Vprev_succ > 1);
        bad(i) = not_admissible || no_good_successor;
    end
    empirical_inaccuracy(k) = sum(bad) / n_test;

    Z_history{k} = arrayfun(@(px,py) ctrl_bar.fun([px;py]), xx, yy);
    fprintf('Iteration %d: empirical P_x{E_k} approx %.4f\n', k, empirical_inaccuracy(k));
end

%% Plot: evolving C_k boundary vs O0 (autonomous max-PI) vs box X
figure
hold on

G0 = @(x) max(O0.A*x - O0.b);
Z0 = arrayfun(@(x, y) G0([x; y]), xx, yy);
contour(xx, yy, Z0, [0 0], 'LineWidth', 2, 'color', [0 1 0]);

box_x = [1 1 -1 -1 1];
box_y = [1 -1 -1 1 1];
plot(box_x, box_y, 'k-');

colors = [ ...
    0.0000  0.8500  0.9290  0.4940  0.9290  0.4660  0.6350  0.3010  0.0000  0.2500;
    0.4470  0.3250  0.6940  0.1840  0.6940  0.6740  0.0780  0.7450  0.5000  0.2500;
    0.7410  0.0980  0.1250  0.5560  0.1250  0.1880  0.1840  0.9330  1.0000  0.2500 ]';

Z0_bar = arrayfun(@(px,py) bar.fun([px;py]), xx, yy);
contour(xx, yy, Z0_bar, [1 1], 'LineWidth', 2, 'color', colors(1,:));
for k = 1:N
    contour(xx, yy, Z_history{k}, [1 1], 'LineWidth', 2, 'color', colors(min(k+1,size(colors,1)),:));
end

axis equal
xlim([-1.1,1.1]); ylim([-1.1,1.1]);
xlabel('$x_1$','interpreter','latex','fontsize',16)
ylabel('$x_2$','interpreter','latex','fontsize',16)
set(gca,'FontSize',14)
title('Fresh-sampling iterative data-driven max-CI expansion')

saveas(gcf, 'probabilistic_max_ci.fig');
saveas(gcf, 'probabilistic_max_ci.eps', 'epsc');

%% Accuracy plot
figure
plot(1:N, empirical_inaccuracy, '-o','LineWidth',1.5)
xlabel('Iteration $k$','interpreter','latex','fontsize',14)
ylabel('Empirical $\mathbb{P}_x\{E_k\}$','interpreter','latex','fontsize',14)
grid on
saveas(gcf, 'empirical_inaccuracy.fig');
saveas(gcf, 'empirical_inaccuracy.eps', 'epsc');

save('probabilistic_results.mat', 'empirical_inaccuracy', 'N', 'n_s', 'M');
fprintf('Done. Empirical inaccuracy per iteration:\n');
disp(empirical_inaccuracy');
