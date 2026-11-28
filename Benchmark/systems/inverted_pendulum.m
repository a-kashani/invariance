%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 3.2.7 Inverted Penduluum                                                %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

classdef inverted_pendulum < autoDynSys
    properties

        k1 = 4.4142;            % controller gains
        k2 = 2.3163;
    end

    methods

        function obj = inverted_pendulum(dt, continuous)

            obj@autoDynSys(2, dt, continuous);

          
        end

        function y = f(obj,~,x)
            y = [x(2);...
                sin(x(1)) - x(2) - obj.k1*x(1) - obj.k2*x(2)];
        end

        function out = evalSafety(~,~)
            % trivial state constraints
            out = 1;
        end

        
    end


end