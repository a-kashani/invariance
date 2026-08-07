% Author: Ali Kashani

% Computes an approximation of an invariant set using Radial Basis Functions (RBFs)
% over a uniformly sampled grid.
%
% Syntax:
%   V = barrier(prior, x, xp, g, basis)
%
% Inputs:
%
% Output:
%   theta              
%


function ctrl_bar = barrier_expansion(prior, barrier, z, zp, g, basis)

x=z(1:2,z(3,:)==0);
xp0=zp(1:2,z(3,:)==0);
N=length(x);

V = arrayfun(@(x, y) barrier.fun([x; y]), x(1,:), x(2,:));

Vmin=V;

len_u=length(z)/N;
for i=1:len_u
    Vp=arrayfun(@(x, y) barrier.fun([x; y]), zp(1,N*(i-1)+1:i*N), zp(2,N*(i-1)+1:i*N));
    Vmin=min(Vp,Vmin);
end

phi= rbf(x, basis.centers, basis.type, basis.spacing);                       % Spline basis
phi=[g(x); phi;ones(1,N)];                             % adding g and a constant to phi for better approximation. could be removed

lift_dim = size(phi,1);

switch prior.guarantee
    case "deterministic"
% lp parameters
A = zeros(2*N,lift_dim);
b = zeros(2*N,1);

A(1:N,:)= - phi';
% b(1:N)= -(1-prior.Lyapunov_discount)*Vmin - prior.Lyapunov_discount;
b(1:N)= -Vmin;

A(N+1:2*N,:)= phi';            %setting up V>g in X
b(N+1:2*N)= V';


f = sum(phi,2)';
theta = linprog(f,A,b);

    case 'later_deterministic'
% lp parameters
A = zeros(N,2*lift_dim);
b = zeros(N,1);

for i=1:N
    if g(zp(:,i))<=1
        A(i,1:lift_dim)= -(1-prior.Lyapunov_discount)*phi(:,i)' + phip(:,i)' + prior.L_phi*prior.data_spacing*(1-prior.Lyapunov_discount + prior.L_f);
        A(i,lift_dim+1:end)= (1-prior.Lyapunov_discount)*phi(:,i)' - phip(:,i)' + prior.L_phi*prior.data_spacing*(1-prior.Lyapunov_discount + prior.L_f);
        b(i)= prior.Lyapunov_discount;
    else
        A(i,1:lift_dim)= -(1-prior.Lyapunov_discount)*phi(:,i)'+prior.L_phi*prior.data_spacing*(1-prior.Lyapunov_discount);
        A(i,lift_dim+1:end)= (1-prior.Lyapunov_discount)*phi(:,i)'+ prior.L_phi*prior.data_spacing*(1-prior.Lyapunov_discount);
        b(i)= - g(zp(:,i)) +prior.Lyapunov_discount-prior.data_spacing*prior.L_g*prior.L_f;
    end
end

f_0=sum(phi,2)';
f = [f_0+abs(f_0), -f_0+ abs(f_0)];
theta_pn = linprog(f,A,b,[],[],zeros(2*lift_dim,1));

theta=theta_pn(1:lift_dim)-theta_pn(lift_dim+1:end);
end
if isempty(theta)
    warning('Not feasible')
    theta=barrier.theta;
end
ctrl_bar.theta=theta;
ctrl_bar.fun= @(x) [g(x); rbf(x, basis.centers, basis.type, basis.spacing); 1]'*theta.*(g(x)<=1)+ g(x).*(g(x)>1);