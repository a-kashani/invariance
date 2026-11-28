%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 3.2.4 Nothing but net                                                   %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

classdef nothing_but_net < autoDynSys
    properties

        g = 9.81;

        A;

    end

    methods

        function obj = nothing_but_net(dt, continuous)

            obj@autoDynSys(4, dt, continuous);

            obj.A = [0 0 1 0;...
                    0 0 0 1;...
                    0 0 0 0;...
                    0 0 0 0];
        end

        function y = f(obj,~,x)
            y = obj.A*x - [0;0;0;obj.g];
        end

        function out = evalSafety(~,x)
            if abs(x(2)) <= 0.01 && x(4) <= 0
                if abs(x(1)) <= 0.22
                    out = 1;
                else
                    out = 0;
                end
            else
                out = 1;
            end
        end

        
    end


end