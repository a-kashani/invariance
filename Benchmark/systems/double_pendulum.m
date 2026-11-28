%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 3.2.8 Double Pendulum                                                   %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

classdef double_pendulum < autoDynSys
    properties

        g = 9.81;           % gravity
        m = 1;              % mass of both links
        l = 1;              % length of both links

    end

    methods

        function obj = double_pendulum(dt, continuous)

            % states: joint positions, joint velocities

            obj@autoDynSys(4, dt, continuous);


        end

        function y = f(obj,~,x)
            
            % Mass matrix
            M = [2*obj.m*(obj.l^2), 2*obj.m*(obj.l^2)*cos(x(1)-x(2));...
                 2*obj.m*(obj.l^2)*cos(x(1)-x(2)), obj.m*(obj.l^2)];

            % Coriolis-centripetal matrix
            C = [0, -obj.m*(obj.l^2)*sin(x(1) - x(2))*x(4);...
                obj.m*(obj.l^2)*sin(x(1) - x(2))*x(3), 0];

            % torques
            G = [obj.m*obj.g*obj.l*sin(x(1));...
                obj.m*obj.g*obj.l*sin(x(2))];

            % dynamics
            y = [x(1:2);...
                -(M^(-1))*(C*x(3:4) + G)];

        end

        function out = evalSafety(obj,x)
            % Constraints: prevent double pendulum from striking wall
            if obj.l*sin(x(1)) >= -1 && obj.l*sin(x(1)) <= 1 &&...
                    (obj.l*sin(x(1)) + obj.l*sin(x(2))) >= -1 && ...
                    (obj.l*sin(x(1)) + obj.l*sin(x(2))) <= 1
                out = 1;
            else
                out = 0;
            end
        end

        
    end


end