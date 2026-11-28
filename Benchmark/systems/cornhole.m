%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Cornhole (ballistic bean-bag toss)                                      %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

classdef cornhole < autoDynSys
    properties

        g = 9.81;                % gravity

        A;

    end

    methods

        function obj = cornhole(dt, continuous)

            obj@autoDynSys(4, dt, continuous);

            obj.A = [0 0 1 0;...
                    0 0 0 1;...
                    0 0 0 0;...
                    0 0 0 0];
        end

        function y = f(obj,~,x)

            % states: x1=horizontal position, x2=vertical position,
            %         x3=horizontal velocity, x4=vertical velocity
            y = obj.A*x - [0;0;0;obj.g];

        end

        function out = evalSafety(~,x)
            % Constraints: non-convex — bean-bag must pass through the
            % cornhole board's hole (board_tol=0.2)
            board_tol = 0.2;
            in_X = ~(abs(5*x(2) - x(1)) < board_tol && abs(5*x(1) + x(2)) > 7);
            if in_X
                out = 1;
            else
                out = 0;
            end
        end


    end


end
