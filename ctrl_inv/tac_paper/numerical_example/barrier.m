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


function bar = barrier(prior, x, xp, g, basis)

num_samples= length(x);     

phi= rbf(x, basis.centers, basis.type, basis.spacing);                       % Spline basis
phip= rbf(xp, basis.centers, basis.type, basis.spacing);

phi=[g(x); phi;ones(1,num_samples)];                             % adding g and a constant to phi for better approximation. could be removed
phip=[g(xp); phip; ones(1,num_samples)];
lift_dim = size(phi,1);

switch prior.guarantee
    case "probabilistic"
% lp parameters
A = zeros(2*num_samples,lift_dim);
b = zeros(2*num_samples,1);

for i=1:num_samples
    if g(xp(:,i))<=1
        A(i,:)= phip(:,i)'-(1-prior.Lyapunov_discount)*phi(:,i)';
        b(i)= prior.Lyapunov_discount;
    else
        A(i,:)= -(1-prior.Lyapunov_discount)*phi(:,i)';
        b(i)= - g(xp(:,i)) +prior.Lyapunov_discount;
    end
end

A(num_samples+1:2*num_samples,:)= -phi';            %setting up V>g in X
b(num_samples+1:2*num_samples)= -g(x)';


f = sum(phi,2)';
theta = linprog(f,A,b);

    case 'deterministic'
% lp parameters
A = zeros(num_samples,2*lift_dim);
b = zeros(num_samples,1);

for i=1:num_samples
    if g(xp(:,i))<=1
        A(i,1:lift_dim)= -(1-prior.Lyapunov_discount)*phi(:,i)' + phip(:,i)' + prior.L_phi*prior.data_spacing*(1-prior.Lyapunov_discount + prior.L_f);
        A(i,lift_dim+1:end)= (1-prior.Lyapunov_discount)*phi(:,i)' - phip(:,i)' + prior.L_phi*prior.data_spacing*(1-prior.Lyapunov_discount + prior.L_f);
        b(i)= prior.Lyapunov_discount;
    else
        A(i,1:lift_dim)= -(1-prior.Lyapunov_discount)*phi(:,i)'+prior.L_phi*prior.data_spacing*(1-prior.Lyapunov_discount);
        A(i,lift_dim+1:end)= (1-prior.Lyapunov_discount)*phi(:,i)'+ prior.L_phi*prior.data_spacing*(1-prior.Lyapunov_discount);
        b(i)= - g(xp(:,i)) +prior.Lyapunov_discount-prior.data_spacing*prior.L_g*prior.L_f;
    end
end

f_0=sum(phi,2)';
f = [f_0+abs(f_0), -f_0+ abs(f_0)];
theta_pn = linprog(f,A,b,[],[],zeros(2*lift_dim,1));

theta=theta_pn(1:lift_dim)-theta_pn(lift_dim+1:end);
end

bar.theta=theta;
bar.fun= @(x) [g(x); rbf(x, basis.centers, basis.type, basis.spacing); 1]'*theta.*(g(x)<=1)+ g(x).*(g(x)>1);