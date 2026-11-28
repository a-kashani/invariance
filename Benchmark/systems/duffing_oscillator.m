%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 3.2.11 duffing oscillator                                               %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

classdef duffing_oscillator < autoDynSys
    properties


    end

    methods

        function obj = duffing_oscillator(dt, continuous)

            obj@autoDynSys(2, dt, continuous);

          
        end

        function y = f(~,~,x)
            
            % dynamics
            y = [x(2);...
                x(1) - x(1)^3];



        end

        function out = evalSafety(~,x)
            if abs(x(2)) <= 0.7
                out = 1;
            else
                out = 0;
            end
        end

        
    end


end