clear 
close all
clc

%
load dataset1.mat
x=z(1:2,z(3,:)==0);
xp0=zp(1:2,z(3,:)==0);

% constraint set function %X={x: g(x)<=1}
g = @(x) (max(abs(x(1:2,:))));               %Unit box constraint set X={x: g(x)<=1}  
% g = @(x) max(1.1*(abs(x)>1));      %reverse indicator
%% Parameters

%basis
Num_centers_per_dim= 10; 
c0=linspace(-1,1,Num_centers_per_dim);
[c1,c2] = meshgrid(c0,c0);
basis.centers = [c1(:)';c2(:)'];          % vectorizing the meshgrid centers
basis.spacing = 2/Num_centers_per_dim*[1;1];
basis.type= 'thinplate';            % See rbf(.) function

% prior
prior.guarantee = 'deterministic';     % deterministic and probabilistic
prior.Lyapunov_discount=0.1;    %0<=gamma<=1       % from the invariance condition   
prior.data_spacing = 0.01*sqrt(2)*norm(x(:,1)-x(:,2));
prior.L_phi=0.5;  
prior.L_f=1.4;   
prior.L_g=1;                           % Lipschitz constants

%% Computing Initial Barrier Function
bar = barrier(prior, x, xp0, g, basis);
V = arrayfun(@(x, y) bar.fun([x; y]), x(1,:), x(2,:));

% Test
mem_O = V <= 1;
mem_Oinf = (prod(O0.A*x<=O0.b));
Oinf_minus_O = (mem_Oinf-mem_O)>0;
O_minus_Oinf = (mem_O-mem_Oinf)>0;
False_negative= sum(Oinf_minus_O)/sum(mem_Oinf)
False_positive= sum(O_minus_Oinf)/sum(mem_O)

%%
figure
hold on

% NOTE: the MPT3 LTISystem/invariantSet-based analytic control-invariant
% set comparison has been removed for now (was MPT3-dependent).

[xx, yy] = meshgrid(linspace(-1.2,1.2,101));

% plot boundary of O0 (halfspace intersection) as the zero level-set of
% its support function, instead of MPT3's plot(Polyhedron)
G0 = @(x) max(O0.A*x - O0.b);
Z0 = arrayfun(@(x, y) G0([x; y]), xx, yy);
contour(xx, yy, Z0, [0 0], 'LineWidth', 2, 'color', [0 1 0]);

% unit box constraint set X, plotted directly instead of via
% MPT3's Polyhedron('V', ...)
box_x = [1 1 -1 -1 1];
box_y = [1 -1 -1 1 1];
plot(box_x, box_y, 'k-');

colors = [ ...
    0.0000  0.8500  0.9290  0.4940  0.9290  0.4660  0.6350  0.3010  0.0000  0.2500  0.6000;  % Red
    0.4470  0.3250  0.6940  0.1840  0.6940  0.6740  0.0780  0.7450  0.5000  0.2500  0.6000;  % Green
    0.7410  0.0980  0.1250  0.5560  0.1250  0.1880  0.1840  0.9330  1.0000  0.2500  0.6000   % Blue
]';

Z= arrayfun(@(x, y) bar.fun([x; y]), xx, yy);
contour(xx, yy, Z, [1 1], 'LineWidth', 2, 'color', colors(1,:));

ctrl_bar = bar;

for i=1:10
ctrl_bar = barrier_expansion(prior, ctrl_bar, z, zp, g, basis);

% plot lyapunov function
    Z= arrayfun(@(x, y) ctrl_bar.fun([x; y]), xx, yy);
    contour(xx, yy, Z, [1 1], 'LineWidth', 2, 'color', colors(i+1,:));
end
set(gcf, 'position',[338.3333333333333,341,411.3333333333333,462.6666666666666]);
xlabel('$x_1$','interpreter','latex','fontsize',16)
ylabel('$x_2$','interpreter','latex','fontsize',16)
axis equal;
legend("Maximal $\mathcal{O}_\infty$",...
    "$\mathcal{X}$", 'interpreter','latex','FontSize',16,'NumColumns',2,...
    'EdgeColor','none', 'Color', 'none', 'Position',[0.0153857732643518 0.889406938530966 0.950578587561411 0.120389050640359]);
set(gca, 'position',[0.128038897893031,0.12897296211193,0.867098882673625,0.77536233421685],...
    'FontSize',16, 'XTick',-1:1,'YTick',-1:1);
xlim([-1.1,1.1])
ylim([-1.1,1.1])