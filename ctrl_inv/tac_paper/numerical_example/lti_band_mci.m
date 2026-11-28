% LTI example: iterative max-CI expansion with W fitted only in a band
% around the boundary of C_{k-1} (same method as duffing_band_mci.m).
%
% Runs two data modes and compares them with the original method (OLD,
% Iterative_CI.m / barrier_expansion.m) and the reference max-CI set:
%   GRID: dataset1.mat, 400 grid states x 21 gridded inputs = 8400 transitions,
%         one W, 1028 band samples, LP2 on the 400 grid states
%   RAND: 8400 random states, one random input each, 5 Ws (disjoint blocks),
%         300 band samples per W, <= 20 x-centers x 3 u-centers, |w| <= 5,
%         LP2 on 400 random data states drawn once (fixed)
%
% Iteration k:
%   band:  first nband*nens samples with V_{k-1} > 1, sorted by V_{k-1};
%          eps_k = V_{k-1}(last one) - 1
%   W:     bump centers = pool x-centers with 1-eps < V_{k-1} < 1+2eps (min/max count),
%          crossed with the u-centers
%   LP1:   min sum W(x_l,u_l)  s.t.  W(x_l,u_l) >= V_{k-1}(x_l^+),  l in band (per W)
%   LP2:   c_i = min_j max_m W_m(x_i,u^j)   in the band
%          c_i = floor_in (= 0)                  inside C_{k-1}
%          c_i = V_{k-1}(x_i) - slack_out*eps_k  beyond the band
%          min sum V_k(x_i)  s.t.  V_k(x_i) >= min{V_{k-1}(x_i), c_i},
%                                  V_k(x_i) <= V_{k-1}(x_i) only inside C_{k-1}
%   stop:  no data outside C_{k-1}, or no band data in any block

clearvars -except cfg; close all; clc
rng(1);

load dataset1.mat                         % sys, O0, z, zp
A = sys.A;  B = sys.B;
g = @(x) max(abs(x(1:2,:)), [], 1);      % X = unit box
ref = load('single_input_results.mat', 'Cmax', 'theta_old');
Cmax = ref.Cmax;  theta_old = ref.theta_old;

%% C_0: exactly as Iterative_CI.m (10x10 thin-plate basis, deterministic barrier)
nc0 = 10; c0 = linspace(-1,1,nc0); [c1,c2] = meshgrid(c0,c0);
basis.centers = [c1(:)'; c2(:)']; basis.spacing = 2/nc0*[1;1]; basis.type = 'thinplate';
x_grid  = z(1:2, z(3,:)==0);  xp_grid = zp(1:2, z(3,:)==0);
prior = struct('guarantee','deterministic','Lyapunov_discount',0.1,'L_phi',0.5,'L_f',1.4,'L_g',1);
prior.data_spacing = 0.01*sqrt(2)*norm(x_grid(:,1)-x_grid(:,2));
bar0 = barrier(prior, x_grid, xp_grid, g, basis);
phi_tp = @(X) [g(X); rbf(X, basis.centers, 'thinplate', basis.spacing); ones(1,size(X,2))];
theta_tp0 = bar0.theta;

%% V basis for the iterations (LP2)
% 'thinplate': V_k = theta' [g; 10x10 thin-plate; 1]                (theta_0 = C_0's theta)
% 'bump'     : V_k = theta' [g; V_grid x V_grid bumps; 1; V_0(x)]   (theta_0 = [0 ... 0 1])
V_rbf  = 'thinplate';   % LP2 basis: 'thinplate' or 'bump' ([g; bumps; 1; V_0])
V_grid = 15;
if exist('cfg','var') && isfield(cfg,'V_rbf'),  V_rbf  = cfg.V_rbf;  end
if exist('cfg','var') && isfield(cfg,'V_grid'), V_grid = cfg.V_grid; end
if strcmp(V_rbf, 'thinplate')
    nc = nc0;
    phi = phi_tp;
    theta0 = theta_tp0;
else
    nc = V_grid;
    cb = linspace(-1,1,nc); [b1,b2] = meshgrid(cb,cb);
    Cb = [b1(:)'; b2(:)'];  spb = (cb(2)-cb(1))*[1;1];
    V0feat = @(X) (phi_tp(X)'*theta_tp0)';            % V_0 as one extra basis function
    phi = @(X) [g(X); rbf(X, Cb, 'bump', spb); ones(1,size(X,2)); V0feat(X)];
    theta0 = [zeros(nc^2 + 2, 1); 1];
end
Vfun = @(th, X) (phi(X)'*th)'.*(g(X)<=1) + g(X).*(g(X)>1);

%% Common settings
S0.N        = 50;                         % maximum iterations
S0.u_cand   = linspace(-1, 1, 21);        % inputs the LP2 min ranges over
S0.n2       = 400;                        % LP2 states
S0.nd_rand   = 8400;                      % RAND: number of transitions (one random input each)
S0.floor_in  = 0;                         % inside C_{k-1}: V_k >= floor_in
S0.W_rbf     = 'thinplate';               % W (LP1) RBF type: 'thinplate' or 'bump'
S0.W_all     = true;                      % true: W on all samples and all pool centers (whole region)
S0.slack_out = 0;                         % lower V by slack_out*eps_k beyond the band
S0.noise_std = 0;                         % Gaussian noise on the measured successors x+ (std per state)
modes = struct( ...
  'name',   {"GRID", "RAND"}, ...
  'nens',   {1, 5}, ...
  'nband',  {Inf, Inf}, ...      % Inf: no band, all samples outside C_{k-1} go to LP1
  'Wpool',  {[6 6 6], [6 6 6]}, ...       % W centers (x1, x2, u); 6x6x6 = 216 for the whole region
  'min_xc', {20, 10}, ...
  'max_xc', {100, 20}, ...
  'W_bound',{Inf, 5});
if exist('cfg','var')
    for fn = fieldnames(cfg)', S0.(fn{1}) = cfg.(fn{1}); end
end

res = cell(1,2);
for r = 1:2
    P = modes(r);
    fprintf('\n===== %s =====\n', P.name);
    % ---- data, drawn once
    if P.name == "GRID"
        Xs = z(1:2,:);  Us = z(3,:);  Xp = zp(1:2,:);          % 400 x 21, as the original code
        Xst = x_grid;                                          % LP2: the 400 grid states
        blocks = {1:size(Xs,2)};
        Xdata = x_grid;
    else
        nd = S0.nd_rand;                                       % random transitions (GRID has 8400)
        Xs = -1 + 2*rand(2, nd);  Us = -1 + 2*rand(1, nd);  Xp = A*Xs + B*Us;
        Xst = Xs(:, randperm(nd, S0.n2));                      % LP2 states, fixed
        nper = floor(nd/P.nens);
        blocks = mat2cell(randperm(nd, nper*P.nens), 1, nper*ones(1,P.nens));
        Xdata = Xs;
    end
    if S0.noise_std > 0                                        % measurement/process noise on x+
        ns = RandStream('mt19937ar', 'Seed', 100 + r);         % separate stream: data unchanged
        Xp = Xp + S0.noise_std * randn(ns, size(Xp));
    end
    res{r} = run_band(P, S0, Xs, Us, Xp, Xst, Xdata, blocks, theta0, Vfun, phi, g, A, B);
end

%% Evaluation against the reference max-CI set and OLD
ng = 401; gv = linspace(-1,1,ng); [G1,G2] = meshgrid(gv,gv); Xg = [G1(:)'; G2(:)'];
ufine = linspace(-1,1,201);  n_test = 20000;  xt = -1 + 2*rand(2, n_test);
names = ["OLD", "GRID band", "RAND band"];
THs = {theta_old, res{1}.TH, res{2}.TH};
[o1,o2] = meshgrid(linspace(-1,1,10));   % OLD is in the original 10x10 thin-plate basis
phi_old = @(X) [g(X); rbf(X, [o1(:)'; o2(:)'], 'thinplate', 0.2*[1;1]); ones(1,size(X,2))];
Vold = @(th, X) (phi_old(X)'*th)'.*(g(X)<=1) + g(X).*(g(X)>1);
Vfs = {Vold, Vfun, Vfun};
fprintf('\nReference max-CI: %.3f of X\n', mean(Cmax));
fprintf('%-10s  iters   area   cov max-CI   outside max-CI   one-step failures (max over k)\n', '');
for r = 1:3
    TH = THs{r};  K = size(TH,2) - 1;  Vf = Vfs{r};
    in = Vf(TH(:,end), Xg)' <= 1;
    viol = zeros(K,1);
    for k = 2:K+1
        inK = Vf(TH(:,k), xt) <= 1;  inK1 = Vf(TH(:,k-1), xt) <= 1;
        bad = 0;
        for i = find(inK & ~inK1)
            if all(Vf(TH(:,k-1), A*xt(:,i) + B*ufine) > 1), bad = bad + 1; end
        end
        viol(k-1) = bad / n_test;
    end
    fprintf('%-10s  %5d  %5.3f      %5.3f          %5.2f%%          %.2f%%\n', names(r), K, mean(in), ...
        sum(in & Cmax)/sum(Cmax), 100*sum(in & ~Cmax)/max(sum(in),1), 100*max([viol; 0]));
end

%% Plot
[xx,yy] = meshgrid(linspace(-1.1,1.1,221));  XX = [xx(:)'; yy(:)'];
f1 = figure('Position',[60 100 1500 480]);
for r = 1:3
    subplot(1,3,r); hold on
    contour(G1, G2, reshape(double(Cmax), ng, ng), [0.5 0.5], 'k--', 'LineWidth', 2);
    plot([1 1 -1 -1 1], [1 -1 -1 1 1], 'k-');
    TH = THs{r};  cols = parula(size(TH,2)+1);  Vf = Vfs{r};
    for k = 1:size(TH,2)
        contour(xx, yy, reshape(Vf(TH(:,k), XX), size(xx)), [1 1], 'LineWidth', 1.2, 'Color', cols(k,:));
    end
    axis equal; xlim([-1.1 1.1]); ylim([-1.1 1.1]);
    title(sprintf('%s (%d iterations)', names(r), size(TH,2)-1)); set(gca,'FontSize',12)
    xlabel('$x_1$','Interpreter','latex'); ylabel('$x_2$','Interpreter','latex');
end
tg = sprintf('_inside0to1_Wall%dx%dx%d_W%s_V%s%d_nrand%d', modes(1).Wpool, S0.W_rbf, V_rbf, nc, S0.nd_rand);
if S0.noise_std > 0, tg = [tg sprintf('_noise%g', S0.noise_std)]; end
saveas(f1, ['lti_band_mci' tg '.png']); saveas(f1, ['lti_band_mci' tg '.fig']);
save(['lti_band_results' tg '.mat'], 'res', 'modes', 'S0');

%% ---------------- local functions ----------------
function R = run_band(P, S0, Xs, Us, Xp, Xst, Xdata, blocks, theta0, Vfun, phi, g, A, B)
nens = P.nens;  M = numel(S0.u_cand);  N = S0.N;
blockid = zeros(1, size(Xs,2));
for m = 1:nens, blockid(blocks{m}) = m; end
% W center pool on [-1,1]^3 (states and input are already in [-1,1]); refined per
% iteration if no pool x-center falls in the band
p3 = linspace(-1,1,P.Wpool(3));
PhiV  = phi(Xst);                 % LP2 uses all of V's basis functions

TH = zeros(numel(theta0), N+1);  TH(:,1) = theta0;
n_in = sum(Vfun(theta0, Xdata) <= 1);  k_last = N;
for k = 1:N
    t0 = tic;  th = TH(:,k);
    % band
    Vs  = Vfun(th, Xs);
    out = find(Vs > 1 & blockid > 0);
    if isempty(out), fprintf('k=%d: no samples outside C_{k-1}; stopping.\n', k); k_last = k-1; break; end
    [~, ord] = sort(Vs(out), 'ascend');
    S = out(ord(1:min(P.nband*nens, numel(out))));
    eps_k = Vs(S(end)) - 1;
    if S0.W_all, S = find(blockid > 0); end          % W over the whole region: all samples
    % W centers: pool x-centers in the band 1 < V_{k-1} <= 1+eps; refine the pool if none
    res = P.Wpool(1:2);  nref = 0;
    while true
        p1 = linspace(-1,1,res(1)); p2 = linspace(-1,1,res(2));
        [q1,q2] = ndgrid(p1, p2);  poolX = [q1(:)'; q2(:)'];
        Vpool = Vfun(th, poolX);
        keepx = find(Vpool > 1 & Vpool <= 1 + eps_k);
        if ~isempty(keepx) || nref >= 4, break; end
        res = 2*res - 1;  nref = nref + 1;
    end
    if nref > 0, fprintf('  k=%d: pool refined %d time(s) to %dx%d\n', k, nref, res); end
    if S0.W_all, keepx = 1:size(poolX,2); end       % W over the whole region: all pool centers
    if ~S0.W_all && numel(keepx) > P.max_xc
        [~, oc] = sort(abs(Vpool(keepx) - (1 + eps_k/2)), 'ascend');  keepx = keepx(oc(1:P.max_xc));
    end
    Wsp = [p1(2)-p1(1); p2(2)-p2(1); p3(2)-p3(1)];
    if strcmp(S0.W_rbf, 'bump')
        liftW = @(x,u,C) [sparse(g(x)); sparse(rbf([x; u], C, 'bump', Wsp)); sparse(ones(1,size(x,2)))];
    else
        liftW = @(x,u,C) [g(x); rbf([x; u], C, S0.W_rbf, Wsp); ones(1,size(x,2))];
    end
    C  = [kron(poolX(:,keepx), ones(1,numel(p3))); repmat(p3, 1, numel(keepx))];
    nW = size(C,2) + 2;
    % LP1, one per block
    w = zeros(nW, nens);  rows = zeros(1, nens);  failed = false;
    for m = 1:nens
        Sm = S(blockid(S) == m);  rows(m) = numel(Sm);
        if isempty(Sm), failed = true; continue; end
        Psi = liftW(Xs(:,Sm), Us(Sm), C);
        [wm, f1] = solve_lp(full(sum(Psi,2))', -Psi', -Vfun(th, Xp(:,Sm))', [], []);   % no bounds on w
        if f1 <= 0 || isempty(wm), failed = true; else, w(:,m) = wm; end
    end
    if all(rows == 0), fprintf('k=%d: no band samples left; stopping.\n', k); k_last = k-1; break; end
    % LP2
    Vx  = Vfun(th, Xst);
    inB = Vx > 1 & Vx <= 1 + eps_k;  nb = sum(inB);
    c   = Vx;                                   % beyond the band: V_k >= V_{k-1}
    c(Vx <= 1) = 0;                              % inside C_{k-1}: 0 <= V_k <= 1
    gap = [NaN NaN];
    if failed
        c(inB) = Vx(inB);
    elseif nb > 0
        Wc = zeros(M, nb);  Vt = zeros(M, nb);
        for j = 1:M
            Wc(j,:) = max(liftW(Xst(:,inB), S0.u_cand(j)*ones(1,nb), C)' * w, [], 2)';
            Vt(j,:) = Vfun(th, A*Xst(:,inB) + B*S0.u_cand(j));
        end
        c(inB) = min(Wc, [], 1);
        d = c(inB) - min(Vt, [], 1);  gap = [median(d), mean(d < -0.01)];
    end
    insd = Vx <= 1;                                         % Constraint 2 inside C_{k-1}: V_k <= 1
    [thk, f2] = solve_lp(sum(PhiV,2)', [-PhiV'; PhiV(:,insd)'], [-min(Vx,c)'; ones(sum(insd),1)], [], []);
    if f2 <= 0, thk = th; end
    TH(:,k+1) = thk;
    n_new = sum(Vfun(thk, Xdata) <= 1);
    fprintf('k=%2d %4.1fs eps=%.3f xc=%d (W %d) rows=%s band=%d admitted=%d gap med %.3f under %.0f%% | data in C_k %d (%+d)\n', ...
        k, toc(t0), eps_k, numel(keepx), nW, mat2str(rows), nb, sum(inB & (Vfun(thk, Xst) <= 1)), ...
        gap(1), 100*gap(2), n_new, n_new - n_in);
    n_in = n_new;
end
R.TH = TH(:, 1:k_last+1);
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
