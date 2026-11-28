%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Two-machine power system                                                %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Named power_system, not power: "power" is a built-in MATLAB function
% (the .^ operator), and a classdef of that name would shadow it.

classdef power_system < autoDynSys
    properties


    end

    methods

        function obj = power_system(dt, continuous)

            obj@autoDynSys(2, dt, continuous);


        end

        function y = f(~,~,x)

            % states: x1=relative phase, x2=relative frequency
            y = [x(2);...
                -0.5*x(2) - sin(x(1) + pi/3) + sin(pi/3)];

        end

        function out = evalSafety(~,x)
            % Constraints: |x1| <= 3, |x2| <= 3
            if norm(x,inf) <= 3
                out = 1;
            else
                out = 0;
            end
        end


    end


end
