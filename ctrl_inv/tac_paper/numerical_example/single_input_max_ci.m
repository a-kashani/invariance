% Single-random-input variant of the iterative max-CI expansion (LTI example).
%
% OLD: original Iterative_CI.m pipeline -- 400 gridded states x 21 gridded
%      inputs (dataset1.mat, 8400 transitions), reused at every iteration,
%      expansion LP from barrier_expansion.m.
% NEW: the same LP constraints as barrier_expansion.m,
%         V_k(x_i) >= min{ V_{k-1}(x_i), V_{k-1}(x_i^+) },
%         V_k(x_i) <= V_{k-1}(x_i),
%      but the data is ONE random input per state: x_i ~ U(X), u_i ~ U[-1,1]
%      (continuous, no grid), x_i^+ = A x_i + B u_i. Drawn ONCE (8400
%      transitions, same budget as OLD) and reused at every iteration.
%
% Both start from the same C_0 (Iterative_CI.m's initial barrier). Both are
% judged against a model-based approximate max-CI set (grid fixed point).

clear; close all; clc
rng(1);

load dataset1.mat   % sys, O0, z, zp (original gridded data)
A = sys.A;  B = sys.B;
g = @(x) max(abs(x(1:2,:)), [], 1);   % X = {x : g(x) <= 1}, unit box

%% Basis / prior (identical to Iterative_CI.m)
nc = 10; c0 = linspace(-1,1,nc); [c1,c2] = meshgrid(c0,c0);
basis.centers = [c1(:)'; c2(:)'];
basis.spacing = 2/nc*[1;1];
basis.type    = 'thinplate';
prior.guarantee = 'deterministic';
prior.Lyapunov_discount = 0.1;
prior.L_phi = 0.5; prior.L_f = 1.4; prior.L_g = 1;

lift = @(X) [g(X); rbf(X, basis.centers, basis.type, basis.spacing); ones(1,size(X,2))];
Vfun = @(theta, X) (lift(X)'*theta)'.*(g(X)<=1) + g(X).*(g(X)>1);   % vectorized V

%% Shared C_0 (exactly as Iterative_CI.m)
x_grid  = z(1:2, z(3,:)==0);
xp_grid = zp(1:2, z(3,:)==0);
prior.data_spacing = 0.01*sqrt(2)*norm(x_grid(:,1)-x_grid(:,2));
bar0 = barrier(prior, x_grid, xp_grid, g, basis);
theta0 = bar0.theta;

N = 10;                         % iterations
n_data = size(z,2);             % 8400 transitions (same budget for both)

%% OLD: original code, gridded states x gridded inputs, reused
theta_old = zeros(numel(theta0), N+1); theta_old(:,1) = theta0;
cb = bar0;
for k = 1:N
    cb = barrier_expansion(prior, cb, z, zp, g, basis);
    theta_old(:,k+1) = cb.theta;
end

%% NEW: one random (continuous) input per random state, drawn once, reused
xs  = -1 + 2*rand(2, n_data);
us  = -1 + 2*rand(1, n_data);
xsp = A*xs + B*us;
Phi = lift(xs);
theta_new = zeros(numel(theta0), N+1); theta_new(:,1) = theta0;
opts = optimoptions('linprog','Display','off');
for k = 1:N
    th   = theta_new(:,k);
    Vx   = Vfun(th, xs);
    Vxp  = Vfun(th, xsp);
    Vmin = min(Vx, Vxp);                       % original constraint, one successor
    Aineq = [-Phi'; Phi'];
    bineq = [-Vmin'; Vx'];
    [thk, ~, flag] = linprog(sum(Phi,2)', Aineq, bineq, [], [], [], [], opts);
    if flag <= 0
        warning('NEW iteration %d: LP flag %d, keeping previous theta', k, flag);
        thk = th;
    end
    theta_new(:,k+1) = thk;
end

%% Reference: approximate max-CI set by grid fixed point (model-based)
ng = 401; gv = linspace(-1,1,ng); h = gv(2)-gv(1);
[G1,G2] = meshgrid(gv,gv); Xg = [G1(:)'; G2(:)'];
ug = linspace(-1,1,41);
S = false(size(Xg,2), numel(ug));  idx = zeros(size(Xg,2), numel(ug));
for j = 1:numel(ug)
    P  = A*Xg + B*ug(j);
    ok = g(P) <= 1;
    i1 = round((P(1,:)+1)/h)+1;  i2 = round((P(2,:)+1)/h)+1;
    i1 = min(max(i1,1),ng);      i2 = min(max(i2,1),ng);
    idx(:,j) = sub2ind([ng ng], i2, i1);
    S(:,j)   = ok';
end
Cmax = true(size(Xg,2),1);
for it = 1:2000
    Cnew = Cmax & any(S & Cmax(idx), 2);
    if isequal(Cnew, Cmax), break; end
    Cmax = Cnew;
end
fprintf('Approx. max-CI: converged in %d iterations, area fraction of X = %.3f\n', it, mean(Cmax));

%% Metrics per iteration
ufine  = linspace(-1,1,201);
n_test = 20000; xt = -1 + 2*rand(2, n_test);
metrics = struct();
for name = ["old","new"]
    TH = eval("theta_" + name);
    area = zeros(N+1,1); fp = zeros(N+1,1); cov = zeros(N+1,1); viol = zeros(N,1);
    for k = 1:N+1
        in = Vfun(TH(:,k), Xg)' <= 1;
        area(k) = mean(in);
        fp(k)   = sum(in & ~Cmax) / max(sum(in),1);   % fraction of C_k outside max-CI
        cov(k)  = sum(in & Cmax) / sum(Cmax);         % fraction of max-CI covered
        if k >= 2
            % code's failure event: new state (in C_k, not in C_{k-1}) with no
            % input in U (fine grid) mapping it into C_{k-1}
            inK  = Vfun(TH(:,k),   xt) <= 1;
            inK1 = Vfun(TH(:,k-1), xt) <= 1;
            newpts = find(inK & ~inK1);
            bad = 0;
            for i = newpts
                succ = A*xt(:,i) + B*ufine;
                if all(Vfun(TH(:,k-1), succ) > 1), bad = bad + 1; end
            end
            viol(k-1) = bad / n_test;
        end
    end
    metrics.(name) = struct('area',area,'fp',fp,'cov',cov,'viol',viol);
end

fprintf('\n%4s | %22s | %22s\n', 'k', 'OLD area / cov / FP', 'NEW area / cov / FP');
for k = 1:N+1
    o = metrics.old; n = metrics.new;
    fprintf('%4d | %6.3f %6.3f %6.3f    | %6.3f %6.3f %6.3f\n', k-1, ...
        o.area(k), o.cov(k), o.fp(k), n.area(k), n.cov(k), n.fp(k));
end
fprintf('\nOne-step failure P_x{E_k} (new states w/o any input into C_{k-1}):\n');
fprintf('OLD: %s\nNEW: %s\n', mat2str(metrics.old.viol',3), mat2str(metrics.new.viol',3));

%% Plots
[xx,yy] = meshgrid(linspace(-1.1,1.1,221));
XX = [xx(:)'; yy(:)'];
cols = parula(N+2);
Zmax = reshape(double(Cmax), ng, ng);
f1 = figure('Position',[100 100 1100 520]);
ttl = ["OLD: gridded states \times 21 gridded inputs", ...
       "NEW: one random input per random state"];
TH = {theta_old, theta_new};
for p = 1:2
    subplot(1,2,p); hold on
    contour(G1, G2, Zmax, [0.5 0.5], 'k--', 'LineWidth', 2);
    plot([1 1 -1 -1 1], [1 -1 -1 1 1], 'k-');
    for k = 1:N+1
        Z = reshape(Vfun(TH{p}(:,k), XX), size(xx));
        contour(xx, yy, Z, [1 1], 'LineWidth', 1.5, 'Color', cols(k,:));
    end
    axis equal; xlim([-1.1 1.1]); ylim([-1.1 1.1]);
    xlabel('$x_1$','Interpreter','latex'); ylabel('$x_2$','Interpreter','latex');
    title(ttl(p)); set(gca,'FontSize',12)
end
colormap(parula(N+2)); cbar = colorbar('Position',[0.93 0.15 0.015 0.7]);
clim([0 N+1]); cbar.Label.String = 'iteration k';
saveas(f1, 'single_input_max_ci.png'); saveas(f1, 'single_input_max_ci.fig');

f2 = figure('Position',[100 100 900 380]);
subplot(1,2,1); hold on
plot(0:N, metrics.old.cov, '-o', 0:N, metrics.new.cov, '-s', 'LineWidth', 1.5)
ylabel('fraction of max-CI covered'); xlabel('iteration k'); grid on
legend('OLD (gridded inputs)','NEW (single random input)','Location','southeast')
subplot(1,2,2); hold on
plot(0:N, 100*metrics.old.fp, '-o', 0:N, 100*metrics.new.fp, '-s', 'LineWidth', 1.5)
ylabel('% of C_k outside max-CI'); xlabel('iteration k'); grid on
saveas(f2, 'single_input_metrics.png'); saveas(f2, 'single_input_metrics.fig');

save('single_input_results.mat', 'theta_old', 'theta_new', 'metrics', 'Cmax', 'N', 'n_data');
