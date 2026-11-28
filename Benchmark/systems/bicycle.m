%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Kinematic bicycle lane keeping                                          %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

classdef bicycle < autoDynSys
    properties

        v = 20;                 % forward speed
        l = 1.6;                % wheelbase
        k1 = 0.3034;            % controller gains
        k2 = 0.6172;

    end

    methods

        function obj = bicycle(dt, continuous)

            obj@autoDynSys(2, dt, continuous);


        end

        function y = f(obj,~,x)

            % states: x1=lateral pos, x2=heading angle
            y = [obj.v * sin(x(2) - obj.k1*x(1) - obj.k2*x(2));...
                (obj.v/obj.l) * sin(-obj.k1*x(1) - obj.k2*x(2))];

        end

        function out = evalSafety(~,x)
            % Constraints: |x1| <= 2  (4 m lane)
            if abs(x(1)) <= 2
                out = 1;
            else
                out = 0;
            end
        end


    end


end
