% Moon lander: iterative max-CI expansion from OFFLINE data with ONE random
% input per state, using a 5-member W ensemble (max over members).
%
% Data (drawn once): x ~ U(box) restricted to X, (u1,u2) ~ U[-3,3]^2
% (continuous), x+ = F(x,u). Split into 5 disjoint blocks. Each iteration k:
%   LP1 (x5): W_m(x_l,u_l) >= V_{k-1}(x_l^+) on block m,  min sum_l W_m(x_l,u_l)
%   c_i = min_j max_m W_m(x_i,u^j)   over the 3x3 input grid {-3,0,3}^2
%   LP2: original constraints on a random subset of states,
%        V_k(x_i) >= min{V_{k-1}(x_i), c_i},  V_k(x_i) <= V_{k-1}(x_i)
% W basis: 7-D (x,u) is too high-dimensional for a grid of centers, so the
% centers are 300 data points (normalized coordinates), thin-plate.
% Compared against moonlander_mci_results.mat (old: 3x3 gridded inputs per state).

clear; close all; clc
rng(6);

load moonlander_base_barrier.mat
theta0 = theta; centers0 = centers; spacing0 = spacing_vec; RBFtype0 = RBFtype;
old = load('moonlander_mci_results.mat', 'theta_k');

r_a = -2; r_b = 2;
in_X = @(x) (abs(x(2,:)-r_a) <= abs(x(1,:)) | abs(x(2,:)-r_b) <= abs(x(1,:))) & (x(5,:) >= 0);
g    = @(x) 1.1 * ~in_X(x);
phi  = @(x) [g(x); rbf(x, centers0, RBFtype0, spacing0); ones(1,size(x,2))];
Vfun = @(th, x) (th' * phi(x)) .* (g(x) <= 1) + g(x) .* (g(x) > 1);

dt = 0.05;
F  = @(x, u) local_step_vec(x, u, dt);          % u: 2 x 1 or 2 x n
bounds = [0 5; -5 5; -4 4; -4 4; 0 10];
ulim = 3;

%% Settings (LP sizes)
N      = 10;
nens   = 3;       % W ensemble size
nblock = 3333;    % samples per block (total ~10,000 transitions)
n2     = 800;     % LP2: 1600 x 110 (as old script)
nWc    = 300;     % W centers
[c1,c2] = meshgrid([-3 0 3], [-3 0 3]);  u_cand = [c1(:)'; c2(:)'];
theta_bound = 30; % same regularizing box as moonlander_mci.m
clip_delta  = Inf;  % W targets clipped at 1+delta (Inf = no clipping); only V<=1 vs >1 matters
data_mode   = 'grid';  % 'rand': 1 random input per state | 'grid': every u_cand at each state
if strcmp(data_mode, 'grid')
    nens = 1;  nblock = n2*size(u_cand,2);   % one W on all n2 x 9 transitions
end
tag = sprintf('_%s_w%d', data_mode, nens); if isfinite(clip_delta), tag = [tag sprintf('_clip%g', clip_delta)]; end

%% Offline data, drawn once (states inside X)
nd = nens*nblock;
if strcmp(data_mode, 'grid')
    Xs0 = sample_in_X(n2, bounds, g);                  % states, fixed
    Xs  = repmat(Xs0, 1, size(u_cand,2));
    Us  = kron(u_cand, ones(1, n2));
else
    Xs = sample_in_X(nd, bounds, g);
    Us = -ulim + 2*ulim*rand(2, nd);
end
Xp = F(Xs, Us);

%% W basis: thin-plate on normalized (x,u) in [-1,1]^7, centers = data points
lo = [bounds(:,1); -ulim; -ulim];  hi = [bounds(:,2); ulim; ulim];
nrm = @(x,u) 2*([x; u] - lo)./(hi - lo) - 1;
Wcent = nrm(Xs(:, randperm(nd, nWc)), Us(:, randperm(nd, nWc)));
liftW = @(x,u) [g(x); rbf(nrm(x,u), Wcent, 'thinplate', []); ones(1,size(x,2))];
nW = nWc + 2;
fprintf('V params %d, W params %d, LP1 %dx%d (x%d), LP2 %dx%d\n', ...
    numel(theta0), nW, nblock, nW, nens, 2*n2, numel(theta0));

blocks = mat2cell(randperm(nd), 1, nblock*ones(1,nens));
PsiW = cell(1,nens);
for m = 1:nens, PsiW{m} = liftW(Xs(:,blocks{m}), Us(:,blocks{m})); end

%% Iterations
TH = zeros(numel(theta0), N+1); TH(:,1) = theta0;
gaps = zeros(N,4);
for k = 1:N
    t0 = tic;
    th = TH(:,k);
    tgt = min(Vfun(th, Xp), 1 + clip_delta);
    w = zeros(nW, nens);
    for m = 1:nens
        [w(:,m), f1] = solve_lp(sum(PsiW{m},2)', -PsiW{m}', -tgt(blocks{m})', [], []);
        if f1 <= 0, error('k=%d block %d: LP1 flag %d', k, m, f1); end
    end
    if strcmp(data_mode, 'grid')
        Xst = Xs0;                            % W is evaluated only at data points
    else
        idx = randperm(nd, n2);  Xst = Xs(:, idx);
    end
    nc = size(u_cand,2);
    Wc = zeros(nc, n2);
    for j = 1:nc
        Wc(j,:) = max(liftW(Xst, repmat(u_cand(:,j),1,n2))'*w, [], 2)';
    end
    c  = min(Wc, [], 1);
    Vx = Vfun(th, Xst);
    PhiV = phi(Xst);
    lb = -theta_bound*ones(numel(theta0),1);  ub = -lb;
    [thk, f2] = solve_lp(sum(PhiV,2)', [-PhiV'; PhiV'], [-min(Vx,c)'; Vx'], lb, ub);
    if f2 <= 0, warning('k=%d: LP2 flag %d, keeping previous theta', k, f2); thk = th; end
    TH(:,k+1) = thk;
    % diagnostic: ensemble min vs true min over the same candidate inputs (model)
    Vt = zeros(nc, n2);
    for j = 1:nc, Vt(j,:) = Vfun(th, F(Xst, repmat(u_cand(:,j),1,n2))); end
    d = c - min(min(Vt, [], 1), 1 + clip_delta);   % compare against the clipped truth
    gaps(k,:) = [median(abs(d)), max(d), min(d), mean(d < -0.01)];
    fprintf('k=%2d  %.0fs  W underestimates >0.01 at %.1f%% of LP2 states (worst %.3f)\n', ...
        k, toc(t0), 100*gaps(k,4), gaps(k,3));
end

%% Evaluation: share of X and one-step failures, old vs new
nt = 20000;
Xt = sample_in_X(nt, bounds, g);
[f1g,f2g] = meshgrid(linspace(-ulim,ulim,7));  ufine = [f1g(:)'; f2g(:)'];
in0   = Vfun(theta0, Xt) <= 1;
inOld = Vfun(old.theta_k, Xt) <= 1;
area_new = zeros(N+1,1); viol = zeros(N,1);
for k = 1:N+1
    inK = Vfun(TH(:,k), Xt) <= 1;  area_new(k) = mean(inK);
    if k >= 2
        newpts = find(inK & ~(Vfun(TH(:,k-1), Xt) <= 1));
        ok = false(size(newpts));
        for j = 1:size(ufine,2)
            ok = ok | (Vfun(TH(:,k-1), F(Xt(:,newpts), repmat(ufine(:,j),1,numel(newpts)))) <= 1);
        end
        viol(k-1) = sum(~ok) / nt;
    end
end
inNew = Vfun(TH(:,end), Xt) <= 1;
fprintf('\nShare of X:  C_0 %.3f | old C_N %.3f | new C_N %.3f\n', mean(in0), mean(inOld), mean(inNew));
fprintf('new C_N inside old C_N: %.3f of new | old C_N covered by new: %.3f\n', ...
    sum(inNew & inOld)/max(sum(inNew),1), sum(inNew & inOld)/max(sum(inOld),1));
fprintf('Area per iteration (new): %s\n', mat2str(area_new', 3));
fprintf('One-step failures P{E_k} (new): %s\n', mat2str(viol', 3));

%% Plot: slice at x3 = x4 = 0, x5 = 8, old vs new
n_plot = 151;
x1v = linspace(bounds(1,1), bounds(1,2), n_plot);  x2v = linspace(bounds(2,1), bounds(2,2), n_plot);
[xx, yy] = meshgrid(x1v, x2v);
Xq = [xx(:)'; yy(:)'; zeros(2,numel(xx)); 8*ones(1,numel(xx))];
inXm = reshape(g(Xq), size(xx)) <= 1;
Z0 = reshape(Vfun(theta0, Xq), size(xx)) <= 1;
ZO = medfilt2_local(reshape(Vfun(old.theta_k, Xq), size(xx)) <= 1);
ZN = medfilt2_local(reshape(Vfun(TH(:,end), Xq), size(xx)) <= 1);
col_X = [0.75 0.75 0.75]; col_C0 = [0.35 0.65 1.00]; col_CN = [0.85 0.33 0.10];
f1 = figure('Position',[100 100 1100 480]);
ttl = ["Old: 3x3 gridded inputs per state, no W", sprintf("New: %s data, %d W(s)", data_mode, nens)];
Zs = {ZO, ZN};
for p = 1:2
    subplot(1,2,p)
    img = ones(n_plot, n_plot, 3);
    for cc = 1:3
        ch = img(:,:,cc); ch(inXm) = col_X(cc); ch(Zs{p} & inXm) = col_CN(cc); ch(Z0) = col_C0(cc); img(:,:,cc) = ch;
    end
    image(x1v, x2v, img); set(gca,'YDir','normal'); axis equal
    xlim(bounds(1,:)); ylim(bounds(2,:));
    xlabel('$x_1$ (vertical position)','Interpreter','latex');
    ylabel('$x_2$ (horizontal position)','Interpreter','latex');
    title(ttl(p)); set(gca,'FontSize',12)
end
saveas(f1, ['moonlander_w5_mci' tag '.png']); saveas(f1, ['moonlander_w5_mci' tag '.fig']);
save(['moonlander_w5_results' tag '.mat'], 'clip_delta', 'TH', 'gaps', 'area_new', 'viol', 'nens', 'nblock', 'n2', 'u_cand', 'Wcent');

%% ---------------- local functions ----------------
function X = sample_in_X(n, bounds, g)
X = zeros(size(bounds,1), n); have = 0;
while have < n
    cand = bounds(:,1) + (bounds(:,2)-bounds(:,1)).*rand(size(bounds,1), 4*n);
    cand = cand(:, g(cand) <= 1);
    take = min(n - have, size(cand,2));
    X(:, have+1:have+take) = cand(:, 1:take);  have = have + take;
end
end

function [x, flag] = solve_lp(f, A, b, lb, ub)
algs = {'dual-simplex-highs', 'dual-simplex-legacy', 'interior-point-legacy'};
x = []; flag = -99;
for a = 1:numel(algs)
    try
        o = optimoptions('linprog', 'Display', 'off', 'Algorithm', algs{a});
        [x, ~, flag] = linprog(f, A, b, [], [], lb, ub, o);
        if flag > 0, return; end
    catch err
        fprintf('  linprog %s failed: %s\n', algs{a}, err.message(1:min(60,end)));
    end
end
end

function xp = local_step_vec(x, u, dt)
% u: 2 x 1 (same input for all states) or 2 x n (one input per state)
n = size(x,2);
if size(u,2) == 1, u = repmat(u, 1, n); end
nsub = 5; h = dt/nsub;
for s = 1:nsub
    k1 = lander_ode(x, u);          k2 = lander_ode(x + h/2*k1, u);
    k3 = lander_ode(x + h/2*k2, u); k4 = lander_ode(x + h*k3, u);
    x = x + h/6*(k1 + 2*k2 + 2*k3 + k4);
end
xp = x;
end

function dx = lander_ode(x, u)
dx = [x(3,:); x(4,:); u(1,:); u(2,:); -(abs(u(1,:)) + abs(u(2,:)))];
end

function out = medfilt2_local(mask)
m = double(mask); s = zeros(size(m)); cnt = zeros(size(m));
for di = -1:1
    for dj = -1:1
        shifted = circshift(m, [di, dj]); valid = true(size(m));
        if di == -1, valid(end,:) = false; elseif di == 1, valid(1,:) = false; end
        if dj == -1, valid(:,end) = false; elseif dj == 1, valid(:,1) = false; end
        s = s + shifted.*valid; cnt = cnt + valid;
    end
end
out = (s ./ max(cnt,1)) >= 0.5;
end
