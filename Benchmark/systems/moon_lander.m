%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Multi-site lunar lander                                                 %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

classdef moon_lander < autoDynSys
    properties

        kp_v = 2;                % vertical PD gains (critically damped)
        kd_v = 1;
        kp_h = 1;                % horizontal PD gains (under-damped)
        kd_h = 1;
        r_a = -2;                % landing site horizontal positions
        r_b = 2;

    end

    methods

        function obj = moon_lander(dt, continuous)

            obj@autoDynSys(5, dt, continuous);


        end

        function y = f(obj,~,x)

            % states: x1=vert pos, x2=horiz pos, x3=vert vel, x4=horiz vel, x5=fuel
            y1 = x(1); y2 = x(2);
            dy1 = x(3); dy2 = x(4);

            u1 = -obj.kp_v*y1 - obj.kd_v*dy1;

            % Horizontal thrust switches to the nearer landing site
            if abs(y2 - obj.r_a) <= abs(y2 - obj.r_b)
                u2 = -obj.kp_h*(y2 - obj.r_a) - obj.kd_h*dy2;
            else
                u2 = -obj.kp_h*(y2 - obj.r_b) - obj.kd_h*dy2;
            end

            y = [dy1; dy2; u1; u2; -(abs(u1) + abs(u2))];

        end

        function out = evalSafety(obj,x)
            % Constraints: within landing cone of site a or b, and fuel >= 0
            if (abs(x(2)-obj.r_a) <= abs(x(1)) || abs(x(2)-obj.r_b) <= abs(x(1))) && x(5) >= 0
                out = 1;
            else
                out = 0;
            end
        end


    end


end
