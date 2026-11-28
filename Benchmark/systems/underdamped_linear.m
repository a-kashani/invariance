%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 3.2.1 Underdamped linear system                                         %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

classdef underdamped_linear < autoDynSys
    properties
        omega_n = 5;            % natural frequency
        zeta = 0.1;             % damping ratio  

        A;

    end

    methods

        function obj = underdamped_linear(dt, continuous)

            obj@autoDynSys(2, dt, continuous);

            obj.A = [0 1;...
                -obj.omega_n^2, -2*obj.zeta*obj.omega_n];
        end

        function y = f(obj,~,x)
            y = obj.A*x;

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