%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 3.2.12 Lorenz Attractor                                                 %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

classdef lorenz_attractor < autoDynSys
    properties

        sigma = 10;
        rho = 28;
        beta = 8/3;
    
    end

    methods

        function obj = lorenz_attractor(dt, continuous)

            obj@autoDynSys(2, dt, continuous);

          
        end

        function y = f(obj,~,x)
            
            % dynamics
            y = [obj.sigma*(x(2)-x(1));...
                x(1)*(obj.rho -x(3)) - x(2);...
                x(1)*x(2) - obj.beta*x(3)];



        end

        function out = evalSafety(~,x)
            if abs(x(1)) <= 20 && abs(x(2)) <= 30 && x(3) >= 0 && x(3) <= 50
                out = 1;
            else
                out = 0;
            end
        end

        
    end


end