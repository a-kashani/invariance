function g = get_constraint_amy(example)
% GET_CONSTRAINT_AMY  Return the constraint function g for the given
% Benchmark/systems (data_amy) benchmark.
%   g(x) <= 1  defines the constraint set X.
%   x is [n x N], g returns [1 x N].
%
% Amy's systems/*.m only expose evalSafety, a 0/1 indicator (safe or not) —
% no real-valued margin. Wherever the original benchmark (get_constraint.m)
% already defines X for the same system, that definition is used here
% instead, since it's the correct/intended X and gives the LP a real
% distance-like feature rather than a flat indicator — except soft_landing/
% relaxed_soft_landing, which intentionally still use Amy's own cone (see
% that case below). Cases with no original-benchmark counterpart
% (nothing_but_net) fall back to an indicator built from evalSafety, same
% as get_constraint.m already does for its own non-convex sets (cornhole,
% moon_lander).

switch lower(example)
    case {'underdamped_linear', 'pendulum'}
        % Matches get_constraint.m's 'linear'/'pendulum': abs(x1) <= 1
        g = @(x) abs(x(1,:));

    case 'inverted_pendulum'
        % Amy's evalSafety is trivial (always returns safe, X = R^n), which
        % gives the LP no boundary to fit against and yields a degenerate
        % barrier (V<=1 everywhere). Use the original benchmark's X instead
        % (get_constraint.m: |x1|<=2.5, |x2|<=5 — the sampling box used as
        % an outer approximation of the true region of attraction).
        g = @(x) max(abs(x) ./ [2.5; 5]);

    case 'van_der_pol_oscillator'
        % Matches get_constraint.m's 'van_der_pol': norm(x,inf) <= 3
        g = @(x) max(abs(x)) / 3;

    case 'duffing_oscillator'
        % Matches get_constraint.m's 'duffing': abs(x2) <= 0.7
        g = @(x) abs(x(2,:)) / 0.7;

    case 'julia_recursion'
        % Matches get_constraint.m's 'julia': norm(x,2) <= 1
        g = @(x) sum(x.^2, 1);

    case 'lorenz_attractor'
        % Matches get_constraint.m's 'lorenz': |x1|<=20, |x2|<=30, 0<=x3<=50
        g = @(x) max(abs(x - [0;0;25]) ./ [20;30;25]);

    case 'double_pendulum'
        % Matches get_constraint.m's 'double_pendulum':
        % |sin(x1)|<=1, |sin(x1)+sin(x2)|<=1  (l=1)
        g = @(x) max(abs(sin(x(1,:))), abs(sin(x(1,:)) + sin(x(2,:))));

    case 'bicycle'
        % Matches get_constraint.m's 'bicycle': abs(x1) <= 2
        g = @(x) abs(x(1,:)) / 2;

    case 'power_system'
        % Matches get_constraint.m's 'power': |x1|<=3, |x2|<=3
        g = @(x) max(abs(x)) / 3;

    case 'moon_lander'
        % Matches get_constraint.m's 'moon_lander': non-convex (either
        % landing cone) AND fuel>=0 -> same indicator-style g.
        r_a = -2; r_b = 2;
        in_X = @(x) (abs(x(2,:)-r_a) <= abs(x(1,:)) | abs(x(2,:)-r_b) <= abs(x(1,:))) ...
                    & (x(5,:) >= 0);
        g    = @(x) 1.1 * ~in_X(x);

    case 'soft_landing'
        % get_constraint.m defines this system's X as the simple box
        % {x1<=0.01, x2>=0} instead, but using Amy's version for now:
        % evalSafety's cone x1<=0, -gamma_low*x1<=x2<=-gamma_high*x1
        % (gamma_low=0.1, gamma_high=0.5). Each "expr <= 0" constraint is
        % mapped to a term "expr + 1" (boundary expr=0 -> term=1);
        % g = max of the terms.
        gamma_low = 0.1; gamma_high = 0.5;
        g = @(x) max([x(1,:) + 1; ...
                      -(x(2,:) + gamma_low*x(1,:)) + 1; ...
                       (x(2,:) + gamma_high*x(1,:)) + 1]);

    case 'relaxed_soft_landing'
        % Using Amy's version for now (see soft_landing above): same cone,
        % shifted by epsilon=0.5. Note: this constraint is unsatisfiable
        % for any x1<=0 (see gen_amy.m), so g(x) > 1 for all x regardless
        % of grid — left as-is per earlier request.
        gamma_low = 0.1; gamma_high = 0.5; epsilon = 0.5;
        g = @(x) max([x(1,:) + 1; ...
                      -(x(2,:) + gamma_low*(epsilon - x(1,:))) + 1; ...
                       (x(2,:) + gamma_high*(epsilon - x(1,:))) + 1]);

    case 'cornhole'
        % Matches get_constraint.m's 'cornhole': non-convex board-hole
        % carve-out, same indicator-style g.
        board_tol = 0.2;
        in_X = @(x) ~(abs(5*x(2,:) - x(1,:)) < board_tol & abs(5*x(1,:) + x(2,:)) > 7);
        g    = @(x) 1.1 * ~in_X(x);

    case 'nothing_but_net'
        % No counterpart in get_constraint.m (cornhole shares its dynamics
        % but is a different geometric condition on different states) ->
        % use Amy's own evalSafety: unsafe iff |x2|<=0.01 & x4<=0 & |x1|>0.22.
        % Non-convex carve-out, so same indicator-style g get_constraint.m
        % already uses for its own non-convex sets (cornhole, moon_lander).
        in_X = @(x) ~(abs(x(2,:)) <= 0.01 & x(4,:) <= 0 & abs(x(1,:)) > 0.22);
        g    = @(x) 1.1 * ~in_X(x);

    otherwise
        error('get_constraint_amy: no g defined for "%s"', example);
end
end
