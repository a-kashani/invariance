% Q-style (state-action) variant of the iterative max-CI expansion, LTI example.
%
% Each iteration k:
%   Stage 1 (fit W_k):  min_w  sum_l W(x_l,u_l)
%                       s.t.   W(x_l,u_l) >= V_{k-1}(x_l^+)       for every sample l
%   Stage 2 (fit V_k):  original LP of barrier_expansion.m, with the successor
%                       term replaced by W:
%                       V_k(x_i) >= min{ V_{k-1}(x_i), min_j W_k(x_i,u^j) }
%                       V_k(x_i) <= V_{k-1}(x_i)
%
% Runs (same C_0, same 8400-transition budget, data drawn once and reused):
%   OLD   : original direct LP on dataset1 (400 grid states x 21 grid inputs)
%   GRID-W: W pipeline on dataset1; Stage-2 min over the 21 data inputs
%   RAND-W: W pipeline on one continuous random input per random state;
%           Stage-2 min over a 41-point computational grid of U (W only,
%           no system calls)

clear; close all; clc
rng(1);

load dataset1.mat
A = sys.A;  B = sys.B;
g = @(x) max(abs(x(1:2,:)), [], 1);
ref = load('single_input_results.mat', 'Cmax', 'theta_old');   % reference max-CI + OLD run
Cmax = ref.Cmax;  theta_old = ref.theta_old;

%% State basis (as Iterative_CI.m) and state-action basis for W
nc = 10; c0 = linspace(-1,1,nc); [c1,c2] = meshgrid(c0,c0);
basis.centers = [c1(:)'; c2(:)']; basis.spacing = 2/nc*[1;1]; basis.type = 'thinplate';
lift = @(X) [g(X); rbf(X, basis.centers, basis.type, basis.spacing); ones(1,size(X,2))];
Vfun = @(th, X) (lift(X)'*th)'.*(g(X)<=1) + g(X).*(g(X)>1);

ncu = 7; cu = linspace(-1,1,ncu);
[d1,d2,d3] = ndgrid(c0, c0, cu);
Wcent = [d1(:)'; d2(:)'; d3(:)'];
liftW = @(X,U) [g(X); rbf([X; U], Wcent, 'thinplate', []); ones(1,size(X,2))];
Wfun  = @(w, X, U) (liftW(X,U)'*w)';
fprintf('V basis: %d params, W basis: %d params\n', size(lift(zeros(2,1)),1), size(liftW(zeros(2,1),0),1));

%% Shared C_0
x_grid  = z(1:2, z(3,:)==0);  xp_grid = zp(1:2, z(3,:)==0);
prior = struct('guarantee','deterministic','Lyapunov_discount',0.1,'L_phi',0.5,'L_f',1.4,'L_g',1);
prior.data_spacing = 0.01*sqrt(2)*norm(x_grid(:,1)-x_grid(:,2));
bar0 = barrier(prior, x_grid, xp_grid, g, basis);
theta0 = bar0.theta;
N = 10;

%% Datasets
% GRID: dataset1 transitions; states x_grid, inputs u_data (21 values)
Xg_s = z(1:2,:);  Ug_s = z(3,:);  Xg_p = zp(1:2,:);
u_data = unique(z(3,:));
% RAND: one continuous random input per random state (same as single_input_max_ci.m)
Xr_s = -1 + 2*rand(2, size(z,2));  Ur_s = -1 + 2*rand(1, size(z,2));  Xr_p = A*Xr_s + B*Ur_s;
u_comp = linspace(-1,1,41);

% Xst : pool of states for Stage 2
% umin: inputs the Stage-2 min ranges over
% nsub: Stage-2 states per iteration ([] = all; RAND: fresh random subset of the pool)
% nens: number of Ws, each fit on a disjoint block
% npick: each iteration, draw this many of the nens Ws at random; Stage 2 uses their max
u21 = linspace(-1,1,21);
runs = struct( ...
  'name',  {"GRID-W", "RAND-W", "RAND-W5", "RAND-W2", "RAND-W5p2"}, ...
  'Xs',    {Xg_s, Xr_s, Xr_s, Xr_s, Xr_s}, 'Us', {Ug_s, Ur_s, Ur_s, Ur_s, Ur_s}, ...
  'Xp',    {Xg_p, Xr_p, Xr_p, Xr_p, Xr_p}, ...
  'Xst',   {x_grid, Xr_s, Xr_s, Xr_s, Xr_s}, ...
  'umin',  {u_data, u21, u21, u21, u21}, ...
  'nsub',  {[], 400, 400, 400, 400}, ...
  'nens',  {1, 1, 5, 2, 5}, ...
  'npick', {1, 1, 5, 2, 2});

run_list = 5;                 % 1 GRID-W, 2 RAND-W, 3 RAND-W5, 4 RAND-W2, 5 RAND-W5p2
nruns = numel(runs);
theta_W = cell(1,nruns);  gapstats = cell(1,nruns);
computed = run_list;
if isfile('w_fit_results.mat')            % reuse finished runs not being recomputed
    prev = load('w_fit_results.mat', 'theta_W', 'gapstats');
    for r = setdiff(1:numel(prev.theta_W), run_list)
        if ~isempty(prev.theta_W{r})
            theta_W{r} = prev.theta_W{r};  gapstats{r} = prev.gapstats{r};
            run_list = union(run_list, r);
        end
    end
end
for r = computed
    R = runs(r);
    npool = size(R.Xst,2);
    % fixed disjoint partition of the transitions into R.nens blocks
    perm  = randperm(size(R.Xs,2));
    blocks = mat2cell(perm, 1, diff(round(linspace(0, numel(perm), R.nens+1))));
    PsiW = cell(1,R.nens);
    for m = 1:R.nens, PsiW{m} = liftW(R.Xs(:,blocks{m}), R.Us(blocks{m})); end
    TH = zeros(numel(theta0), N+1);  TH(:,1) = theta0;
    gaps = zeros(N,4);
    for k = 1:N
        th = TH(:,k);
        % ---- Stage 1: fit one W per block, W_m >= V_{k-1}(x^+) on that block
        tgt = Vfun(th, R.Xp);
        w = zeros(size(PsiW{1},1), R.nens);
        for m = 1:R.nens
            [w(:,m), f1] = solve_lp(sum(PsiW{m},2)', -PsiW{m}', -tgt(blocks{m})');
            if f1 <= 0, error('%s k=%d block %d: Stage-1 LP flag %d', R.name, k, m, f1); end
        end
        % ---- pick Stage-2 states (random subset for RAND-W)
        if isempty(R.nsub), idx = 1:npool; else, idx = randperm(npool, R.nsub); end
        Xst = R.Xst(:, idx);  nst = numel(idx);
        PhiV = lift(Xst);
        % ---- c_i = min_j max_{m in picked} W_m(x_i, u^j), on the candidate inputs
        picked = sort(randperm(R.nens, R.npick));   % one random subset per iteration
        Wc = zeros(numel(R.umin), nst);
        for j = 1:numel(R.umin)
            Wc(j,:) = max(liftW(Xst, R.umin(j)*ones(1,nst))'*w(:,picked), [], 2)';
        end
        c = min(Wc, [], 1);
        % ---- Stage 2: original LP with c in place of min_j V_{k-1}(x^+j)
        Vx   = Vfun(th, Xst);
        Vmin = min(Vx, c);
        [thk, f2] = solve_lp(sum(PhiV,2)', [-PhiV'; PhiV'], [-Vmin'; Vx']);
        if f2 <= 0, warning('%s k=%d: Stage-2 LP flag %d', R.name, k, f2); thk = th; end
        TH(:,k+1) = thk;
        % ---- diagnostic: min_j W vs true min_j V_{k-1}(f(x,u^j)) at the Stage-2 states
        Vt = zeros(numel(R.umin), nst);
        for j = 1:numel(R.umin), Vt(j,:) = Vfun(th, A*Xst + B*R.umin(j)); end
        d = c - min(Vt, [], 1);                 % >0 conservative, <0 optimistic
        gaps(k,:) = [median(abs(d)), max(d), min(d), mean(d < -0.01)];
        fprintf('%s k=%d done (C_k share of Stage-2 states: %.3f, W underestimates >0.01 at %.1f%% of them)\n', ...
            R.name, k, mean(Vfun(thk, Xst) <= 1), 100*gaps(k,4));
    end
    theta_W{r} = TH;  gapstats{r} = gaps;
end

%% Metrics
ng = 401; gv = linspace(-1,1,ng); [G1,G2] = meshgrid(gv,gv); Xg = [G1(:)'; G2(:)'];
ufine = linspace(-1,1,201);  n_test = 20000;  xt = -1 + 2*rand(2, n_test);
allNames = [runs.name];
allTH = [{theta_old}, theta_W(run_list)];  names = ["OLD", allNames(run_list)];
M = struct();
for r = 1:numel(names)
    TH = allTH{r};
    area = zeros(N+1,1); cov = area; fp = area; viol = zeros(N,1);
    for k = 1:N+1
        in = Vfun(TH(:,k), Xg)' <= 1;
        area(k) = mean(in);  cov(k) = sum(in & Cmax)/sum(Cmax);  fp(k) = sum(in & ~Cmax)/max(sum(in),1);
        if k >= 2
            inK = Vfun(TH(:,k), xt) <= 1;  inK1 = Vfun(TH(:,k-1), xt) <= 1;
            bad = 0;
            for i = find(inK & ~inK1)
                if all(Vfun(TH(:,k-1), A*xt(:,i) + B*ufine) > 1), bad = bad + 1; end
            end
            viol(k-1) = bad / n_test;
        end
    end
    M(r).name = names(r); M(r).area = area; M(r).cov = cov; M(r).fp = fp; M(r).viol = viol;
end

fprintf('\n   k |');
for r = 1:numel(names), fprintf(' %8s area/cov/FP |', names(r)); end
fprintf('\n');
for k = 1:N+1
    fprintf('%4d |', k-1);
    for r = 1:numel(names), fprintf('  %5.3f %5.3f %5.3f    |', M(r).area(k), M(r).cov(k), M(r).fp(k)); end
    fprintf('\n');
end
fprintf('\nOne-step failure P_x{E_k} (new states with no input into C_{k-1}):\n');
for r = 1:numel(names), fprintf('%-7s %s\n', names(r), mat2str(M(r).viol', 3)); end
fprintf('\nStage-2 gap  min_j W - min_j V_{k-1}(f(x,u^j))  at Stage-2 states\n[median|.|, max, min, (RAND only) fraction with gap < -0.01]:\n');
for r = run_list
    fprintf('%s\n', runs(r).name);  disp(gapstats{r});
end

%% Plot
[xx,yy] = meshgrid(linspace(-1.1,1.1,221));  XX = [xx(:)'; yy(:)'];
cols = parula(N+2);  Zmax = reshape(double(Cmax), ng, ng);
f1 = figure('Position',[60 100 500*numel(names) 480]);
for r = 1:numel(names)
    subplot(1,numel(names),r); hold on
    contour(G1, G2, Zmax, [0.5 0.5], 'k--', 'LineWidth', 2);
    plot([1 1 -1 -1 1], [1 -1 -1 1 1], 'k-');
    for k = 1:N+1
        contour(xx, yy, reshape(Vfun(allTH{r}(:,k), XX), size(xx)), [1 1], 'LineWidth', 1.5, 'Color', cols(k,:));
    end
    axis equal; xlim([-1.1 1.1]); ylim([-1.1 1.1]); title(names(r)); set(gca,'FontSize',12)
    xlabel('$x_1$','Interpreter','latex'); ylabel('$x_2$','Interpreter','latex');
end
saveas(f1, 'w_fit_max_ci.png');  saveas(f1, 'w_fit_max_ci.fig');
save('w_fit_results.mat', 'theta_W', 'M', 'gapstats');

function [x, flag] = solve_lp(f, Aineq, bineq)
% linprog with fallbacks: the default HiGHS solver sometimes crashes ("-1000@4").
algs = {'dual-simplex-highs', 'dual-simplex-legacy', 'interior-point-legacy'};
x = []; flag = -99;
for a = 1:numel(algs)
    try
        o = optimoptions('linprog', 'Display', 'off', 'Algorithm', algs{a});
        [x, ~, flag] = linprog(f, Aineq, bineq, [], [], [], [], o);
        if flag > 0, return; end
    catch err
        fprintf('  linprog %s failed: %s\n', algs{a}, err.message(1:min(60,end)));
    end
end
end
