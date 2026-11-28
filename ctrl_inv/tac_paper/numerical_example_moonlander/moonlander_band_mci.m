% Moon lander: iterative max-CI expansion (same formulation as duffing_band_mci.m / lti_band_mci.m).
%
% Data (drawn once):
%   'grid': n1 random states in X x 3x3 gridded inputs {-3,0,3}^2 (LP1)
%   LP2 uses the LP1 data states (grid: the n1 states; rand: n2 of the data states), fixed
%   'rand': nd_rand random states in X, one random input in [-3,3]^2 each, split into nens blocks
%
% V (LP2): C_0's basis = [g; 108 thin-plate centers (old run); 1], theta_0 = C_0's theta
% W (LP1): thin-plate on (x,u) in raw coordinates; centers = the 108 V centers x {-3,0,3}^2
%          (972 centers, whole region)
%
% Iteration k:
%   LP1 (one W per block, all samples):
%          min_w sum_l W(x_l,u_l)  s.t.  W(x_l,u_l) >= V_{k-1}(x_l^+)
%   LP2:   c_i = min_j max_m W_m(x_i,u^j)   outside C_{k-1}
%          c_i = 0                          inside C_{k-1}
%          min sum V_k(x_i)  s.t.  V_k(x_i) >= min{V_{k-1}(x_i), c_i},
%                                  V_k(x_i) <= 1 inside C_{k-1}
%   LP2 states fixed. No bounds on theta or w.

clearvars -except cfg; close all; clc
rng(6);

load moonlander_base_barrier.mat
theta0 = theta; centers0 = centers; spacing0 = spacing_vec; RBFtype0 = RBFtype;
old = load('moonlander_mci_results.mat', 'theta_k');

r_a = -2; r_b = 2;
in_X = @(x) (abs(x(2,:)-r_a) <= abs(x(1,:)) | abs(x(2,:)-r_b) <= abs(x(1,:))) & (x(5,:) >= 0);
g    = @(x) 1.1 * ~in_X(x);
phi0  = @(x) [g(x); rbf(x, centers0, RBFtype0, spacing0); ones(1,size(x,2))];   % C_0's basis (110)
Vfun0 = @(th, x) (th' * phi0(x)) .* (g(x) <= 1) + g(x) .* (g(x) > 1);         % C_0 / old result

dt = 0.05;
F  = @(x, u) local_step_vec(x, u, dt);
bounds = [0 5; -5 5; -4 4; -4 4; 0 10];
ulim = 3;

% V basis for LP2:
% 'old': C_0's basis (108 thin-plate centers, 110 params), theta_0 = C_0's theta (as in moonlander_mci.m)
% 'tp' : [g; Vtp thin-plate grid on normalized x; 1; V_0(x)], theta_0 = [0..0 1]
V_basis = 'old';
Vtp = [3 2 2 2 2];
if exist('cfg','var') && isfield(cfg,'V_basis'), V_basis = cfg.V_basis; end
if exist('cfg','var') && isfield(cfg,'Vtp'), Vtp = cfg.Vtp; end
if strcmp(V_basis, 'tp')
    nrmx = @(x) 2*(x - bounds(:,1))./(bounds(:,2) - bounds(:,1)) - 1;
    gv = arrayfun(@(n) linspace(-1,1,n), Vtp, 'UniformOutput', false);
    [q1,q2,q3,q4,q5] = ndgrid(gv{:});
    Ctp = [q1(:)'; q2(:)'; q3(:)'; q4(:)'; q5(:)'];
    V0feat = @(x) theta0' * phi0(x);
    phi  = @(x) [g(x); rbf(nrmx(x), Ctp, 'thinplate', []); ones(1,size(x,2)); V0feat(x)];
    theta0  = [zeros(size(Ctp,2) + 2, 1); 1];      % V_0 in the new basis
else
    phi = phi0;                                    % theta0 = C_0's theta
end
Vfun = @(th, x) (th' * phi(x)) .* (g(x) <= 1) + g(x) .* (g(x) > 1);

%% Settings
N       = 10;
n1      = 800;                                  % LP1 data states (grid: x 9 inputs), unchanged
n2      = 800;                                  % rand only: LP2 states (subset of the data); grid uses the n1 data states
[c1,c2] = meshgrid([-3 0 3]);  u_cand = [c1(:)'; c2(:)'];   % gridded inputs / LP2 min
uWc     = [-3 0 3];                             % W centers per input (x 108 old state centers)
data_mode = 'grid';
nens    = 5;
nd_rand = 7200;                                 % LP1 data, same total as grid (800 x 9)
init_file = '';                                 % warm start: continue from TH(:,end) of a saved run
n_ins   = 0;                                    % extra LP2 rows: up to n_ins pool states inside C_{k-1},
n_pool  = 60000;                                %   constraint min(V_{k-1},0) <= V_k <= 1 only (no W, no experiments)
ckpt_every = 10;                                % save TH every ckpt_every iterations
if exist('cfg','var')
    for fn = fieldnames(cfg)', eval([fn{1} ' = cfg.(fn{1});']); end
end
if strcmp(data_mode, 'grid'), nens = 1; end
tag = sprintf('_%s_w%d_Wold108x%d_V%s%d_inside0to1_N%d_n1_%d_n2_%d_dt%g', data_mode, nens, numel(uWc)^2, V_basis, numel(theta0), N, n1, n2, dt);
if strcmp(data_mode, 'rand'), tag = [tag sprintf('_nrand%d', nd_rand)]; end
if n_ins > 0, tag = [tag sprintf('_ins%d', n_ins)]; end
TH_prev = [];  gaps_prev = zeros(0,3);
if ~isempty(init_file)
    P0 = load(init_file, 'TH', 'gaps');
    TH_prev = P0.TH;  gaps_prev = P0.gaps;
    tag = strrep(tag, sprintf('_N%d_', N), sprintf('_N%d_', size(TH_prev,2) - 1 + N));
    fprintf('Warm start from %s (%d iterations done)\n', init_file, size(TH_prev,2) - 1);
end

%% Data, drawn once
M = size(u_cand, 2);
if strcmp(data_mode, 'grid')
    Xs0 = sample_in_X(n1, bounds, g);
    Xs  = repmat(Xs0, 1, M);
    Us  = kron(u_cand, ones(1, n1));
    blocks = {1:size(Xs,2)};
    Xst = Xs0;  Xdata = Xs0;                    % LP2 states = LP1 data states
else
    Xs  = sample_in_X(nd_rand, bounds, g);
    Us  = -ulim + 2*ulim*rand(2, nd_rand);
    nper = floor(nd_rand/nens);
    blocks = mat2cell(randperm(nd_rand, nper*nens), 1, nper*ones(1,nens));
    Xst = Xs(:, randperm(nd_rand, n2));         % LP2 states = subset of LP1 data states
    Xdata = Xs;
end
Xp = F(Xs, Us);
% pool for the extra inside rows of LP2 (drawn after the data, so the data are unchanged)
if n_ins > 0
    Xpool = sample_in_X(n_pool, bounds, g);
    PhiPool = phi(Xpool);
    inC0pool = (theta0' * PhiPool) <= 1;           % pool states in C_0 (theta0 = C_0's theta here)
    fprintf('Inside-row pool: %d states, %d in C_0\n', n_pool, sum(inC0pool));
end

%% W basis (unchanged): old 108 state centers x 3x3 input centers, thin-plate, raw coordinates
[u1,u2] = meshgrid(uWc);  Uc = [u1(:)'; u2(:)'];
C = [kron(centers0, ones(1,size(Uc,2))); repmat(Uc, 1, size(centers0,2))];
liftW = @(x,u) [g(x); rbf([x; u], C, 'thinplate', []); ones(1,size(x,2))];
nW = size(C,2) + 2;
fprintf('W: %d centers (%d params) | V: %d params\n', size(C,2), nW, numel(theta0));

PhiV = phi(Xst);
PsiW = cell(1,nens);
for m = 1:nens, PsiW{m} = liftW(Xs(:,blocks{m}), Us(:,blocks{m})); end
PsiC = cell(1,M);
for j = 1:M, PsiC{j} = liftW(Xst, repmat(u_cand(:,j), 1, size(Xst,2))); end

%% Iterations
k0 = max(size(TH_prev,2) - 1, 0);                % iterations already done (warm start)
th_start = theta0;  if k0 > 0, th_start = TH_prev(:,end); end
n_in = sum(Vfun(th_start, Xdata) <= 1);
k_last = N;
TH = zeros(numel(theta0), N+1); TH(:,1) = th_start;
gaps = zeros(N,3);
for k = 1:N
    t0 = tic;  th = TH(:,k);
    if ~any(Vfun(th, Xs) > 1)
        fprintf('k=%d: no samples outside C_{k-1}; stopping.\n', k);  k_last = k-1;  break
    end
    % LP1
    w = zeros(nW, nens);  rows = zeros(1,nens);  lp1_failed = false;
    tgt = Vfun(th, Xp);
    for m = 1:nens
        rows(m) = numel(blocks{m});
        [wm, f1] = solve_lp(sum(PsiW{m},2)', -PsiW{m}', -tgt(blocks{m})', [], []);
        if f1 <= 0 || isempty(wm)
            fprintf('  k=%d W%d: LP1 failed (flag %d)\n', k, m, f1);  lp1_failed = true;
        else
            w(:,m) = wm;
        end
    end
    % LP2
    Vx  = Vfun(th, Xst);
    inB = Vx > 1;  nb = sum(inB);
    c   = Vx;  c(Vx <= 1) = 0;
    if lp1_failed
        c(inB) = Vx(inB);
    elseif nb > 0
        Wc = zeros(M, nb);  Vt = zeros(M, nb);
        for j = 1:M
            Wc(j,:) = max(PsiC{j}(:,inB)' * w, [], 2)';
            Vt(j,:) = Vfun(th, F(Xst(:,inB), repmat(u_cand(:,j),1,nb)));
        end
        c(inB) = min(Wc, [], 1);
        d = c(inB) - min(Vt, [], 1);
        gaps(k,:) = [median(d), min(d), mean(d < -0.01)];
    end
    insd = Vx <= 1;
    A2 = [-PhiV'; PhiV(:,insd)'];  b2 = [-min(Vx,c)'; ones(sum(insd),1)];
    nsel = 0;
    if n_ins > 0                                   % extra inside rows: min(V_{k-1},0) <= V_k <= 1
        Vp  = th' * PhiPool;                       % pool states are in X
        sel = find(Vp <= 1);
        if numel(sel) > n_ins, sel = sel(randperm(numel(sel), n_ins)); end
        nsel = numel(sel);
        A2 = [A2; -PhiPool(:,sel)'; PhiPool(:,sel)'];
        b2 = [b2; -min(Vp(sel),0)'; ones(nsel,1)];
    end
    [thk, f2] = solve_lp(sum(PhiV,2)', A2, b2, [], []);    % cost unchanged (data states only)
    if f2 <= 0, warning('k=%d: LP2 flag %d, keeping previous theta', k, f2); thk = th; end
    TH(:,k+1) = thk;
    n_new = sum(Vfun(thk, Xdata) <= 1);
    lost0 = NaN;
    if n_ins > 0, lost0 = 100 * mean((thk' * PhiPool(:,inC0pool)) > 1); end
    fprintf(['k=%2d %5.1fs LP1 rows %s | outside %d | admitted %d | W-truth gap med %.3f min %.3f under %.1f%%' ...
             ' | data in C_k %d (%+d) | inside rows %d | C_0 lost %.1f%%\n'], k0 + k, toc(t0), mat2str(rows), nb, ...
        sum(inB & (Vfun(thk, Xst) <= 1)), gaps(k,1), gaps(k,2), 100*gaps(k,3), n_new, n_new - n_in, nsel, lost0);
    n_in = n_new;
    if mod(k0 + k, ckpt_every) == 0                % checkpoint (loadable via cfg.init_file)
        THc = TH(:, 1:k+1);  gc = gaps(1:k,:);
        if k0 > 0, THc = [TH_prev, THc(:, 2:end)];  gc = [gaps_prev; gc]; end
        S = struct('TH', THc, 'gaps', gc);
        ck = sprintf('moonlander_ckpt%s_k%d.mat', tag, k0 + k);
        save(ck, '-struct', 'S');  fprintf('  checkpoint saved: %s\n', ck);
    end
end
N = k_last;  TH = TH(:, 1:N+1);  gaps = gaps(1:N,:);
if k0 > 0                                         % prepend the earlier iterations (TH(:,1) = C_0)
    TH = [TH_prev, TH(:, 2:end)];  gaps = [gaps_prev; gaps];  N = k0 + N;
end

%% Evaluation
nt = 20000;
Xt = sample_in_X(nt, bounds, g);
[f1g,f2g] = meshgrid(linspace(-ulim,ulim,7));  ufine = [f1g(:)'; f2g(:)'];
in0   = Vfun(theta0, Xt) <= 1;
inOld = Vfun0(old.theta_k, Xt) <= 1;
area = zeros(N+1,1);  viol = zeros(N,1);
for k = 1:N+1
    inK = Vfun(TH(:,k), Xt) <= 1;  area(k) = mean(inK);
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
% one-step check of the final sets: states in C_N with no input (7x7 grid) back into C_N
oneStep  = @(th) local_onestep(th, Xt, ufine, Vfun, F);
oneStep0 = @(th) local_onestep(th, Xt, ufine, Vfun0, F);
fprintf('\nShare of X:  C_0 %.3f | old C_N %.3f | new C_N %.3f\n', mean(in0), mean(inOld), mean(inNew));
fprintf('new C_N inside old C_N: %.3f | old C_N covered: %.3f\n', ...
    sum(inNew & inOld)/max(sum(inNew),1), sum(inNew & inOld)/max(sum(inOld),1));
fprintf('Share of C_0 lost:  new %.2f%% | old %.2f%%\n', 100*sum(in0 & ~inNew)/sum(in0), 100*sum(in0 & ~inOld)/sum(in0));
fprintf('States in C_N with no input back into C_N:  new %.2f%% | old %.2f%%\n', 100*oneStep(TH(:,end)), 100*oneStep0(old.theta_k));
fprintf('Area per iteration: %s\n', mat2str(area', 3));
fprintf('One-step failures:  %s\n', mat2str(viol', 3));

%% Plot: slice at x3 = x4 = 0, x5 = 8 (C_N only, C_0 boundary dashed)
n_plot = 151;
x1v = linspace(bounds(1,1), bounds(1,2), n_plot);  x2v = linspace(bounds(2,1), bounds(2,2), n_plot);
[xx, yy] = meshgrid(x1v, x2v);
Xq = [xx(:)'; yy(:)'; zeros(2,numel(xx)); 8*ones(1,numel(xx))];
inXm = reshape(g(Xq), size(xx)) <= 1;
Z0 = reshape(Vfun(theta0, Xq), size(xx)) <= 1;
Zs = {reshape(Vfun0(old.theta_k, Xq), size(xx)) <= 1, reshape(Vfun(TH(:,end), Xq), size(xx)) <= 1};
ttl = ["Old: 3x3 gridded inputs, no W", sprintf("New: %s data, %d W(s), V %d params, %d LP2 states, N=%d", data_mode, nens, numel(theta0), n2, N)];
col_X = [0.75 0.75 0.75]; col_CN = [0.85 0.33 0.10];
f1 = figure('Position',[60 100 1100 480]);
for p = 1:2
    subplot(1,2,p)
    img = ones(n_plot, n_plot, 3);
    for cc = 1:3
        ch = img(:,:,cc); ch(inXm) = col_X(cc); ch(Zs{p} & inXm) = col_CN(cc); img(:,:,cc) = ch;
    end
    image(x1v, x2v, img); set(gca,'YDir','normal'); axis equal; hold on
    if any(Z0(:)), contour(xx, yy, double(Z0), [0.5 0.5], 'k--', 'LineWidth', 1); end
    xlim(bounds(1,:)); ylim(bounds(2,:));
    xlabel('$x_1$','Interpreter','latex'); ylabel('$x_2$','Interpreter','latex');
    title(ttl(p)); set(gca,'FontSize',12)
end
saveas(f1, ['moonlander_band_mci' tag '.png']); saveas(f1, ['moonlander_band_mci' tag '.fig']);
save(['moonlander_band_results' tag '.mat'], 'TH', 'area', 'viol', 'gaps', 'data_mode', 'nens');

%% ---------------- local functions ----------------
function r = local_onestep(th, Xt, ufine, Vfun, F)
in = find(Vfun(th, Xt) <= 1);
ok = false(size(in));
for j = 1:size(ufine,2)
    ok = ok | (Vfun(th, F(Xt(:,in), repmat(ufine(:,j),1,numel(in)))) <= 1);
end
r = sum(~ok) / max(numel(in),1);
end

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
algs = {'dual-simplex', 'interior-point'};
x = []; flag = -99;
for a = 1:numel(algs)
    try
        o = optimoptions('linprog', 'Display', 'off', 'Algorithm', algs{a});
        [x, ~, flag] = linprog(f, A, b, [], [], lb, ub, o);
        if flag > 0, return; end
    catch err
        fprintf('  linprog %s failed: %s\n', algs{a}, err.message(1:min(80,end)));
    end
end
end

function xp = local_step_vec(x, u, dt)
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
