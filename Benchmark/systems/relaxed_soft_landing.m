%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 3.2.3 Relaxed soft landing                                              %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

classdef relaxed_soft_landing < autoDynSys
    properties

        % parameters for controller u = -k1*x(1)-k2*x(2)
        k1 = 1;
        k2 = 2;

        A;

        gamma_low = 0.1;
        gamma_high = 0.5;

        epsilon = 0.5;

    end

    methods

        function obj = relaxed_soft_landing(dt,continuous)

            obj@autoDynSys(2, dt, continuous);

            obj.A = [0 1;...
                -obj.k1, -obj.k2];
        end

        function y = f(obj,~,x)
            y = obj.A*x;
        end

        function out = evalSafety(obj,x)
            if x(2) >= (-obj.gamma_low*(obj.epsilon- x(1))) && ...
                    x(2) <= (-obj.gamma_high*(obj.epsilon-x(1))) && ...
                    x(1) <= 0
                out = 1;
            else
                out = 0;
            end
        end

        
    end


end