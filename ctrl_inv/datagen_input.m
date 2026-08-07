% create data for data-driven reference governor
clear all
close all
clc

nd=20;
%% create system for simulation
% system parameters
zeta = 0.1;
wn   = 1.0;
dt   = 0.1;

% continuous-time dynamics
A = [0,1;-wn^2,-2*zeta*wn];
B = [0;wn^2];
C = [1,0;0 1];
D = 0;
sysc = ss(A,B,C,D);

% discrete-time dynamics
sys = c2d(sysc,dt);
A = sys.A;
B = sys.B;
C = sys.C;
D = sys.D;


%% create data set

% create exciting reference
u = -1:0.1:1;
[x1,x2] = meshgrid(linspace(-1,1,nd), linspace(-1,1,nd));
x0  = [x1(:)';x2(:)'];
x = repmat(x0, 1, length(u));
u1 = kron(u, ones(1,length(x0)));
xp=A*x + B*u1;

z = [x; u1];
zp= [xp; u1];

% NOTE: YALMIP-based ellipsoidal invariant-set comparison and the
% MPT3-based augmented-system invariant set (O) have been removed for
% now, since they depended on YALMIP/MPT3. Only the plain state-box
% invariant set O0 (needed by Iterative_CI.m) is computed below, using
% direct H-representation matrix propagation instead of MPT3's
% Polyhedron class.

% create maximal positive invariant-set for comparison (state box only)

% state constraints X = {x : |x_i| <= 1}, in H-rep Ax <= b
O0.A = [C;-C];
O0.b = [1;1;1;1];

% invariant set: repeatedly intersect with the one-step preimage.
% (No redundant-inequality removal here, unlike MPT3's minHRep -
% the resulting polytope is still correct, just represented with
% more inequalities than strictly necessary.)
for k = 1:12
    O0.A = [O0.A; O0.A*A];
    O0.b = [O0.b; O0.b];
end

% save data set

clearvars -except z zp sys O0
save dataset1.mat
