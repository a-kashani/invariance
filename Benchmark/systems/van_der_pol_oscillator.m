%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 3.2.10 van der pol oscillator                                           %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

classdef van_der_pol_oscillator < autoDynSys
    properties

        mu = 0.1

    end

    methods

        function obj = van_der_pol_oscillator(dt, continuous)

            obj@autoDynSys(2, dt, continuous);

          
        end

        function y = f(obj,~,x)
            
            % dynamics
            y = [x(2);...
                obj.mu*(1-x(1)^2)*x(2) - x(1)];



        end

        function out = evalSafety(~,x)
            if norm(x,inf) <= 3
                out = 1;
            else
                out = 0;
            end
        end

        
    end


end