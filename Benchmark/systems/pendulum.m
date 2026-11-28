%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 3.2.6 Penduluum                                                         %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

classdef pendulum < autoDynSys
    properties

       g = 9.81;               % gravity

        J = 1;                  % moment of inertia
        omega_n = 5;            % natural frequency
        zeta = 0.1;             % damping ratio  


    end

    methods

        function obj = pendulum(dt, continuous)

            obj@autoDynSys(2, dt, continuous);

          
        end

        function y = f(obj,~,x)
            y = [x(2);...
                -2*obj.zeta*obj.omega_n - obj.omega_n^2*sin(x(1))];
        end

        function out = evalSafety(~,x)
            if abs(x(1)) <= 1
                out = 1;
            else
                out = 0;
            end
        end

        
    end


end