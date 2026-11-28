% Duffing oscillator: iterative max-CI expansion (same formulation as lti_band_mci.m).
%
% Data (drawn once):
%   'grid': n2 random states x 11 gridded inputs (rng(5), states drawn first)
%   'rand': nd_rand random states, one random input each, split into nens disjoint blocks
%
% Iteration k:
%   LP1 (one W per block, whole region): thin-plate W on all samples and all centers,
%          min_w sum_l W(x_l,u_l)  s.t.  W(x_l,u_l) >= V_{k-1}(x_l^+)
%   LP2 (thin-plate V = [g; Vtp thin-plate; 1; V_0(x)], all basis functions):
%          c_i = min_j max_m W_m(x_i,u^j)   outside C_{k-1}
%          c_i = 0                          inside C_{k-1}
%          min sum V_k(x_i)  s.t.  V_k(x_i) >= min{V_{k-1}(x_i), c_i},
%                                  V_k(x_i) <= 1 inside C_{k-1}
%   LP2 states are fixed (n2 grid states, or n2 random data states drawn once).
%   No bounds on theta or w.

clearvars -except cfg; close all; clc
rng(5);

load duffing_base_barrier.mat
theta0 = theta; centers0 = centers; spacing0 = spacing_vec; RBFtype0 = RBFtype;
old = load('duffing_mci_results_u1.mat', 'theta_k');    % old method with the same input bound (u in [-1, 1])

g    = @(x) abs(x(2,:)) / 0.7;
phi0 = @(x) [g(x); rbf(x, centers0, RBFtype0, spacing0); ones(1,size(x,2))];   % C_0's basis (961 bumps)
Vfun0 = @(th, x) (th' * phi0(x)) .* (g(x) <= 1) + g(x) .* (g(x) > 1);         % for C_0 / old results

% V basis for the iterations (LP2):
% 'thinplate': V_k = theta' [g; Vtp(1) x Vtp(2) thin-plate on normalized x; 1; V_0(x)], theta_0 = [0..0 1]
% 'bump'     : V_k = theta' [g; C_0's 961 bumps; 1],                               theta_0 = C_0's theta
V_rbf = 'thinplate';
Vtp   = [15 9];
if exist('cfg','var') && isfield(cfg,'V_rbf'), V_rbf = cfg.V_rbf; end
if exist('cfg','var') && isfield(cfg,'Vtp'),   Vtp   = cfg.Vtp;   end
if strcmp(V_rbf, 'thinplate')
    [t1,t2] = ndgrid(linspace(-1,1,Vtp(1)), linspace(-1,1,Vtp(2)));
    Ctp = [t1(:)'; t2(:)'];
    V0feat = @(x) theta0' * phi0(x);
    phi = @(x) [g(x); rbf([x(1,:)/2; x(2,:)/0.672], Ctp, 'thinplate', []); ones(1,size(x,2)); V0feat(x)];
    theta0 = [zeros(size(Ctp,2) + 2, 1); 1];
else
    phi = phi0;
end
Vfun = @(th, x) (th' * phi(x)) .* (g(x) <= 1) + g(x) .* (g(x) > 1);

dt = 0.1;
F  = @(x, u) local_step_vec(x, u, dt);
bounds = [-2, 2; -0.672, 0.672];
ulim = 1;                                  % input bound: u in [-ulim, ulim]

%% Settings
N      = 20;                         % maximum iterations
n2     = 1000;                       % LP2 states (fixed)
u_cand = linspace(-ulim, ulim, 11);  % gridded inputs / inputs of the LP2 min
Wgrid  = [6 6 6];                    % W thin-plate centers (x1, x2, u) on the whole region
data_mode = 'grid';                  % 'grid': n2 states x 11 inputs | 'rand': 1 random input per state
nens   = 5;                          % rand only: number of Ws (disjoint blocks), max over them
nd_rand = 11000;                     % rand only: number of transitions (same total as grid)
if exist('cfg','var')
    for fn = fieldnames(cfg)', eval([fn{1} ' = cfg.(fn{1});']); end
end
if strcmp(data_mode, 'grid'), nens = 1; end
tag = sprintf('_%s_w%d_Wall%dx%dx%d_Wthinplate_V%s_inside0to1_u%g_N%d', data_mode, nens, Wgrid, V_rbf, ulim, N);
if strcmp(data_mode, 'rand'), tag = [tag sprintf('_nrand%d', nd_rand)]; end

%% Data, drawn once
M = numel(u_cand);
if strcmp(data_mode, 'grid')        % n2 states x all gridded inputs
    Xs0 = bounds(:,1) + (bounds(:,2)-bounds(:,1)).*rand(2, n2);
    Xs  = repmat(Xs0, 1, M);
    Us  = kron(u_cand, ones(1, n2));
    blocks = {1:size(Xs,2)};
else                                 % one random input per random state
    Xs  = bounds(:,1) + (bounds(:,2)-bounds(:,1)).*rand(2, nd_rand);
    Us  = -ulim + 2*ulim*rand(1, nd_rand);
    nper = floor(nd_rand/nens);
    blocks = mat2cell(randperm(nd_rand, nper*nens), 1, nper*ones(1,nens));
end
Xp  = F(Xs, Us);
blockid = zeros(1, size(Xs,2));
for m = 1:nens, blockid(blocks{m}) = m; end

%% W basis: thin-plate on normalized (x,u) in [-1,1]^3, Wgrid centers over the whole region
nrm   = @(x,u) [x(1,:)/2; x(2,:)/0.672; u/ulim];
[a1,a2,a3] = ndgrid(linspace(-1,1,Wgrid(1)), linspace(-1,1,Wgrid(2)), linspace(-1,1,Wgrid(3)));
C     = [a1(:)'; a2(:)'; a3(:)'];
liftW = @(x,u) [g(x); rbf(nrm(x,u), C, 'thinplate', []); ones(1,size(x,2))];
nW    = size(C,2) + 2;

%% LP2 states (fixed)
if strcmp(data_mode, 'grid'), Xst = Xs0; else, Xst = Xs(:, randperm(size(Xs,2), n2)); end
PhiV = phi(Xst);                                     % all of V's basis functions
PsiW = cell(1,nens);                                 % W features per block (fixed data)
for m = 1:nens, PsiW{m} = liftW(Xs(:,blocks{m}), Us(blocks{m})); end
PsiC = cell(1,M);                                    % W features at (LP2 state, candidate input)
for j = 1:M, PsiC{j} = liftW(Xst, u_cand(j)*ones(1,size(Xst,2))); end

%% Iterations
% Growth is measured on the data states: number of distinct data states inside C_k.
if strcmp(data_mode, 'grid'), Xdata = Xs0; else, Xdata = Xs; end
n_in = sum(Vfun(theta0, Xdata) <= 1);
k_last = N;
TH = zeros(numel(theta0), N+1); TH(:,1) = theta0;
log_eps = zeros(N,1); log_nc = zeros(N,1); log_nb = zeros(N,1); gaps = zeros(N,3);
for k = 1:N
    t0 = tic;
    th = TH(:,k);
    % ---- stop when no data is left outside C_{k-1}
    Vs = Vfun(th, Xs);
    if ~any(Vs > 1)
        fprintf('k=%d: no samples outside C_{k-1}; stopping.\n', k);
        k_last = k - 1;  break
    end
    eps_k = NaN;                                           % no band
    % ---- LP1: one W per block, on ALL of that block's samples (whole region)
    w = zeros(nW, nens);  rows = zeros(1, nens);  lp1_failed = false;
    tgt = Vfun(th, Xp);
    for m = 1:nens
        rows(m) = numel(blocks{m});
        [wm, f1] = solve_lp(sum(PsiW{m},2)', -PsiW{m}', -tgt(blocks{m})', [], []);   % no bounds on w
        if f1 <= 0 || isempty(wm)
            fprintf('  k=%d W%d: LP1 failed (flag %d); no state admitted this iteration\n', k, m, f1);
            lp1_failed = true;
        else
            w(:,m) = wm;
        end
    end
    % ---- LP2 on the fixed LP2 states
    Vx  = Vfun(th, Xst);
    inB = Vx > 1;                                          % every LP2 state outside C_{k-1} uses W
    c   = Vx;
    c(Vx <= 1) = 0;                                        % inside C_{k-1}: 0 <= V_k <= 1
    nb = sum(inB);
    if lp1_failed
        c(inB) = Vx(inB);                                  % no W: nothing can be admitted
    elseif nb > 0
        Wc = zeros(M, nb);
        for j = 1:M
            Wc(j,:) = max(PsiC{j}(:,inB)' * w, [], 2)';    % max over the Ws
        end
        c(inB) = min(Wc, [], 1);                           % min over the candidate inputs
        % diagnostic: W vs true successors (model) at the outside states
        Vt = zeros(M, nb);
        for j = 1:M, Vt(j,:) = Vfun(th, F(Xst(:,inB), u_cand(j))); end
        d = c(inB) - min(Vt, [], 1);
        gaps(k,:) = [median(d), min(d), mean(d < -0.01)];
    end
    insd = Vx <= 1;                                        % Constraint 2 inside C_{k-1}: V_k <= 1
    [thk, f2] = solve_lp(sum(PhiV,2)', [-PhiV'; PhiV(:,insd)'], [-min(Vx,c)'; ones(sum(insd),1)], [], []);   % no bounds on theta
    if f2 <= 0, warning('k=%d: LP2 flag %d, keeping previous theta', k, f2); thk = th; end
    TH(:,k+1) = thk;
    log_eps(k) = eps_k; log_nc(k) = size(C,2); log_nb(k) = nb;
    fprintf(['k=%2d %5.1fs  W: %d centers (%d params), LP1 rows %s | ' ...
             'outside states %d | admitted %d | W-truth gap median %.3f, min %.3f, under>0.01 %.1f%%\n'], ...
        k, toc(t0), size(C,2), nW, mat2str(rows), nb, ...
        sum(inB & (Vfun(thk, Xst) <= 1)), gaps(k,1), gaps(k,2), 100*gaps(k,3));
    % ---- data states inside C_k (logged only)
    n_in_new = sum(Vfun(thk, Xdata) <= 1);
    fprintf('       data states inside C_k: %d (%+d)\n', n_in_new, n_in_new - n_in);
    n_in = n_in_new;
end
% keep only the iterations actually run
N  = k_last;
TH = TH(:, 1:N+1);
log_eps = log_eps(1:N); log_nc = log_nc(1:N); log_nb = log_nb(1:N); gaps = gaps(1:N,:);

%% Evaluation: share of X, one-step failures (model, fine input grid)
nt = 20000;
Xt = bounds(:,1) + (bounds(:,2)-bounds(:,1)).*rand(2, nt);
ufine = linspace(-ulim, ulim, 41);
in0   = Vfun(theta0, Xt) <= 1;
inOld = Vfun0(old.theta_k, Xt) <= 1;
area = zeros(N+1,1); viol = zeros(N,1);
for k = 1:N+1
    inK = Vfun(TH(:,k), Xt) <= 1;  area(k) = mean(inK);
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
fprintf('\nShare of X:  C_0 %.3f | old C_N %.3f | band C_N %.3f\n', mean(in0), mean(inOld), mean(inNew));
fprintf('band C_N inside old C_N: %.3f | old C_N covered: %.3f\n', ...
    sum(inNew & inOld)/sum(inNew), sum(inNew & inOld)/sum(inOld));
fprintf('Share of C_0 lost (in C_0 but not in C_N):  band %.2f%% | old %.2f%%\n', ...
    100*sum(in0 & ~inNew)/sum(in0), 100*sum(in0 & ~inOld)/sum(in0));
fprintf('Area per iteration: %s\n', mat2str(area', 3));
fprintf('One-step failures:  %s\n', mat2str(viol', 3));

%% Plot
[xx, yy] = meshgrid(linspace(bounds(1,1),bounds(1,2),151), linspace(bounds(2,1),bounds(2,2),151));
XX = [xx(:)'; yy(:)'];
Z0 = reshape(Vfun(theta0, XX), size(xx)) <= 1;
ZO = medfilt2_local(reshape(Vfun0(old.theta_k, XX), size(xx)) <= 1);
ZN = medfilt2_local(reshape(Vfun(TH(:,end), XX), size(xx)) <= 1);
col_X = [0.75 0.75 0.75]; col_C0 = [0.35 0.65 1.00]; col_CN = [0.85 0.33 0.10];
f1 = figure('Position',[100 100 1200 420]);
ttl = ["Old: 11 gridded inputs, fresh states, no W, N=10", ...
       sprintf("New: %s data, %d thin-plate W(s) %dx%dx%d, N=%d", data_mode, nens, Wgrid, N)];
Zs = {ZO, ZN};
for p = 1:2
    subplot(1,2,p)
    img = ones(size(xx,1), size(xx,2), 3);
    for cc = 1:3
        ch = img(:,:,cc); ch(:) = col_X(cc); ch(Zs{p}) = col_CN(cc); img(:,:,cc) = ch;   % C_N only, no C_0 fill
    end
    image(xx(1,:), yy(:,1), img); set(gca,'YDir','normal'); axis equal
    hold on; contour(xx, yy, double(Z0), [0.5 0.5], 'k--', 'LineWidth', 1);          % C_0 boundary (outline only)
    xlim(bounds(1,:)); ylim(bounds(2,:));
    xlabel('$x_1$','Interpreter','latex'); ylabel('$x_2$','Interpreter','latex');
    title(ttl(p)); set(gca,'FontSize',12)
end
saveas(f1, ['duffing_band_mci' tag '.png']); saveas(f1, ['duffing_band_mci' tag '.fig']);
save(['duffing_band_results' tag '.mat'], 'TH', 'area', 'viol', 'log_eps', 'log_nc', 'log_nb', 'gaps', 'Wgrid', 'nens', 'data_mode');

%% ---------------- local functions ----------------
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
