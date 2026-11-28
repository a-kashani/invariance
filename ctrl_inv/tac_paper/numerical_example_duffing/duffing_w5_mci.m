% Duffing oscillator: iterative max-CI expansion from OFFLINE data with ONE
% random input per state, using a 5-member W ensemble (max over members).
%
% Data (drawn once): x ~ U(box), u ~ U[-0.5,0.5] (continuous), x+ = F(x,u).
% Split into 5 disjoint blocks. Each iteration k:
%   LP1 (x5): W_m(x_l,u_l) >= V_{k-1}(x_l^+) on block m,  min sum_l W_m(x_l,u_l)
%   c_i = min_j max_m W_m(x_i,u^j)   over 11 evenly spaced u^j (W evaluations only)
%   LP2: original constraints on a random subset of states,
%        V_k(x_i) >= min{V_{k-1}(x_i), c_i},  V_k(x_i) <= V_{k-1}(x_i)
% Compared against duffing_mci_results.mat (old: 11 gridded inputs per state).

clearvars -except cfg; close all; clc
rng(5);
% Optional overrides from the command line, e.g.
%   matlab -batch "cfg.N=30; cfg.use_W=false; duffing_w5_mci"

load duffing_base_barrier.mat
theta0 = theta; centers0 = centers; spacing0 = spacing_vec; RBFtype0 = RBFtype;
old = load('duffing_mci_results.mat', 'theta_k');

g   = @(x) abs(x(2,:)) / 0.7;
phi = @(x) [g(x); rbf(x, centers0, RBFtype0, spacing0); ones(1,size(x,2))];
Vfun = @(th, x) (th' * phi(x)) .* (g(x) <= 1) + g(x) .* (g(x) > 1);

dt = 0.1;
F  = @(x, u) local_step_vec(x, u, dt);           % u: scalar or 1 x n
bounds = [-2, 2; -0.672, 0.672];
ulim = 0.5;

%% Settings (LP sizes)
N      = 10;      % iterations
nens   = 3;       % W ensemble size
nblock = 3333;    % samples per block (total ~10,000 transitions)
n2     = 1000;    % LP2 states per iteration -> LP2: 2000 x 963 (as old script)
u_cand = linspace(-ulim, ulim, 11);
theta_bound = 2;  % same regularizing box as duffing_mci.m
clip_delta  = Inf;  % W targets clipped at 1+delta (Inf = no clipping); only V<=1 vs >1 matters
data_mode   = 'grid';  % 'rand': 1 random input per state | 'grid': every u_cand at each state
W_basis     = 'bump';  % see W basis section
Wgrid       = [12 6 5];  % W centers per dimension (x1, x2, u) for 'bump' / 'thinplate'
use_W       = true;    % false (grid only): original LP, c = min_j V_{k-1}(measured successors)
if exist('cfg','var')
    for fn = fieldnames(cfg)', eval([fn{1} ' = cfg.(fn{1});']); end
end
if strcmp(data_mode, 'grid')
    nens = 1;  nblock = n2*numel(u_cand);   % one W on all n2 x 11 transitions
end
if ~use_W && ~strcmp(data_mode, 'grid'), error('use_W=false needs data_mode=grid'); end
if use_W
    tag = sprintf('_%s_w%d', data_mode, nens); if isfinite(clip_delta), tag = [tag sprintf('_clip%g', clip_delta)]; end
    tag = [tag '_' W_basis sprintf('%dx%dx%d', Wgrid)];
else
    tag = sprintf('_%s_noW', data_mode);
end
tag = [tag sprintf('_N%d', N)];

%% W basis
% 'thinplate' : 12 x 6 x 5 grid on normalized (x,u), thin-plate
% 'bump'      : same 12 x 6 x 5 grid, bump RBF with the grid spacing
% 'bump_fine' : V's 961 bump centers in x  x  5 bump centers in u (4807 params; slow)
if strcmp(W_basis, 'bump')
    nrm = @(x,u) [x(1,:)/2; x(2,:)/0.672; u/ulim];
    g1 = linspace(-1,1,Wgrid(1)); g2 = linspace(-1,1,Wgrid(2)); g3 = linspace(-1,1,Wgrid(3));
    [a1,a2,a3] = ndgrid(g1, g2, g3);
    Wcent = [a1(:)'; a2(:)'; a3(:)'];
    Wsp   = [g1(2)-g1(1); g2(2)-g2(1); g3(2)-g3(1)];
    liftW = @(x,u) [sparse(g(x)); sparse(rbf(nrm(x,u), Wcent, 'bump', Wsp)); sparse(ones(1,size(x,2)))];
    W_bound = Inf;
elseif strcmp(W_basis, 'bump_fine')
    uc = linspace(-ulim, ulim, 5);
    Wcent = [repmat(centers0, 1, numel(uc)); kron(uc, ones(1, size(centers0,2)))];
    Wsp   = [spacing0(:); uc(2)-uc(1)];
    liftW = @(x,u) [sparse(g(x)); sparse(rbf([x; u.*ones(1,size(x,2))], Wcent, 'bump', Wsp)); sparse(ones(1,size(x,2)))];
    W_bound = 20;   % box on W coefficients (bump peak value is exp(-1) ~ 0.37)
else
    nrm = @(x,u) [x(1,:)/2; x(2,:)/0.672; u/ulim];
    [a1,a2,a3] = ndgrid(linspace(-1,1,12), linspace(-1,1,6), linspace(-1,1,5));
    Wcent = [a1(:)'; a2(:)'; a3(:)'];
    liftW = @(x,u) [g(x); rbf(nrm(x,u), Wcent, 'thinplate', []); ones(1,size(x,2))];
    W_bound = Inf;
end
nW = size(Wcent,2) + 2;
fprintf('V params %d, W params %d, LP1 %dx%d (x%d), LP2 %dx%d\n', ...
    numel(theta0), nW, nblock, nW, nens, 2*n2, numel(theta0));

%% Offline data, drawn once
nd = nens*nblock;
if strcmp(data_mode, 'grid')
    Xs0 = bounds(:,1) + (bounds(:,2)-bounds(:,1)).*rand(2, n2);   % states, fixed
    Xs  = repmat(Xs0, 1, numel(u_cand));
    Us  = kron(u_cand, ones(1, n2));
else
    Xs = bounds(:,1) + (bounds(:,2)-bounds(:,1)).*rand(2, nd);
    Us = -ulim + 2*ulim*rand(1, nd);
end
Xp = F(Xs, Us);
blocks = mat2cell(randperm(nd), 1, nblock*ones(1,nens));
PsiW = cell(1,nens);
if use_W
    for m = 1:nens, PsiW{m} = liftW(Xs(:,blocks{m}), Us(blocks{m})); end
end

%% Iterations
TH = zeros(numel(theta0), N+1); TH(:,1) = theta0;
gaps = zeros(N,4);
for k = 1:N
    t0 = tic;
    th = TH(:,k);
    tgt = min(Vfun(th, Xp), 1 + clip_delta);
    w = zeros(nW, nens);
    for m = 1:nens*use_W
        if isfinite(W_bound), lbw = -W_bound*ones(nW,1); ubw = -lbw; else, lbw = []; ubw = []; end
        [w(:,m), f1] = solve_lp(full(sum(PsiW{m},2))', -PsiW{m}', -tgt(blocks{m})', lbw, ubw);
        if f1 <= 0, error('k=%d block %d: LP1 flag %d', k, m, f1); end
    end
    if strcmp(data_mode, 'grid')
        Xst = Xs0;                            % W is evaluated only at data points
    else
        idx = randperm(nd, n2);  Xst = Xs(:, idx);
    end
    Wc = zeros(numel(u_cand), n2);
    for j = 1:numel(u_cand)
        if use_W
            Wc(j,:) = max(liftW(Xst, u_cand(j)*ones(1,n2))'*w, [], 2)';
        else
            Wc(j,:) = Vfun(th, Xp(:, (j-1)*n2+1 : j*n2));   % measured successors of Xs0 under u_cand(j)
        end
    end
    c  = min(Wc, [], 1);
    Vx = Vfun(th, Xst);
    PhiV = sparse(phi(Xst));
    lb = -theta_bound*ones(numel(theta0),1);  ub = -lb;
    [thk, f2] = solve_lp(full(sum(PhiV,2))', [-PhiV'; PhiV'], [-min(Vx,c)'; Vx'], lb, ub);
    if f2 <= 0, warning('k=%d: LP2 flag %d, keeping previous theta', k, f2); thk = th; end
    TH(:,k+1) = thk;
    % diagnostic: ensemble min vs true min over the same candidate inputs (model)
    Vt = zeros(numel(u_cand), n2);
    for j = 1:numel(u_cand), Vt(j,:) = Vfun(th, F(Xst, u_cand(j))); end
    d = c - min(min(Vt, [], 1), 1 + clip_delta);   % compare against the clipped truth
    gaps(k,:) = [median(abs(d)), max(d), min(d), mean(d < -0.01)];
    fprintf('k=%2d  %.0fs  W underestimates >0.01 at %.1f%% of LP2 states (worst %.3f)\n', ...
        k, toc(t0), 100*gaps(k,4), gaps(k,3));
end

%% Evaluation: area (share of X) and one-step failures, old vs new
nt = 20000;
Xt = bounds(:,1) + (bounds(:,2)-bounds(:,1)).*rand(2, nt);   % all inside X
ufine = linspace(-ulim, ulim, 41);
in0   = Vfun(theta0, Xt) <= 1;
inOld = Vfun(old.theta_k, Xt) <= 1;
area_new = zeros(N+1,1); viol = zeros(N,1);
for k = 1:N+1
    inK = Vfun(TH(:,k), Xt) <= 1;  area_new(k) = mean(inK);
    if k >= 2
        newpts = find(inK & ~(Vfun(TH(:,k-1), Xt) <= 1));
        ok = false(size(newpts));
        for j = 1:numel(ufine)
            ok = ok | (Vfun(TH(:,k-1), F(Xt(:,newpts), ufine(j))) <= 1);
        end
        viol(k-1) = sum(~ok) / nt;
    end
end
inNew = Vfun(TH(:,end), Xt) <= 1;
fprintf('\nShare of X:  C_0 %.3f | old C_N %.3f | new C_N %.3f\n', mean(in0), mean(inOld), mean(inNew));
fprintf('new C_N inside old C_N: %.3f of new | old C_N covered by new: %.3f\n', ...
    sum(inNew & inOld)/sum(inNew), sum(inNew & inOld)/sum(inOld));
fprintf('Area per iteration (new): %s\n', mat2str(area_new', 3));
fprintf('One-step failures P{E_k} (new): %s\n', mat2str(viol', 3));

%% Plot: old vs new, filled regions
[xx, yy] = meshgrid(linspace(bounds(1,1),bounds(1,2),151), linspace(bounds(2,1),bounds(2,2),151));
XX = [xx(:)'; yy(:)'];
Z0 = reshape(Vfun(theta0, XX), size(xx)) <= 1;
ZO = medfilt2_local(reshape(Vfun(old.theta_k, XX), size(xx)) <= 1);
ZN = medfilt2_local(reshape(Vfun(TH(:,end), XX), size(xx)) <= 1);
col_X = [0.75 0.75 0.75]; col_C0 = [0.35 0.65 1.00]; col_CN = [0.85 0.33 0.10];
f1 = figure('Position',[100 100 1200 420]);
if use_W, newttl = sprintf("New: %s data, %d %s %dx%dx%d W, N=%d", data_mode, nens, W_basis, Wgrid, N);
else,     newttl = sprintf("Control: %s data, fixed states, no W, N=%d", data_mode, N); end
ttl = ["Old: 11 gridded inputs, fresh states, no W, N=10", newttl];
Zs = {ZO, ZN};
for p = 1:2
    subplot(1,2,p)
    img = ones(size(xx,1), size(xx,2), 3);
    for cc = 1:3
        ch = img(:,:,cc); ch(:) = col_X(cc); ch(Zs{p}) = col_CN(cc); ch(Z0) = col_C0(cc); img(:,:,cc) = ch;
    end
    image(xx(1,:), yy(:,1), img); set(gca,'YDir','normal'); axis equal
    xlim(bounds(1,:)); ylim(bounds(2,:));
    xlabel('$x_1$','Interpreter','latex'); ylabel('$x_2$','Interpreter','latex');
    title(ttl(p)); set(gca,'FontSize',12)
end
saveas(f1, ['duffing_w5_mci' tag '.png']); saveas(f1, ['duffing_w5_mci' tag '.fig']);
save(['duffing_w5_results' tag '.mat'], 'clip_delta', 'TH', 'gaps', 'area_new', 'viol', 'nens', 'nblock', 'n2', 'u_cand');

%% ---------------- local functions ----------------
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
nsub = 5; h = dt/nsub;
for s = 1:nsub
    k1 = duffing_ode(x, u);          k2 = duffing_ode(x + h/2*k1, u);
    k3 = duffing_ode(x + h/2*k2, u); k4 = duffing_ode(x + h*k3, u);
    x = x + h/6*(k1 + 2*k2 + 2*k3 + k4);
end
xp = x;
end

function dx = duffing_ode(x, u)
dx = [x(2,:); x(1,:) - x(1,:).^3 + u];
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
