%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 3.2.9 Julia recursion                                                   %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

classdef julia_recursion < autoDynSys
    properties

        xi1 = -0.7;
        xi2 = 0.2; 

    end

    methods

        function obj = julia_recursion(dt, continuous)
            obj@autoDynSys(2, dt, continuous);

          
        end

        function y = f(obj,~,x)
            
            % dynamics
            y = [x(1)^2 - x(2)^2 + obj.xi1;...
                2*x(1)*x(2) + obj.xi2];



        end

        function out = evalSafety(~,x)
            % Constraints: unit ball
            if norm(x,2) <= 1
                out = 1;
            else
                out = 0;
            end
        end

        
    end


end