%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Base Class for Autonomous Dynamical Systems                             %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%


classdef autoDynSys
    properties
        num_states;              % Number of states
        dt;                      % Sampling interval
        continuous = 1;          % 1 for continuous time simulation
                                 % 0 for discrete time simulation
    end

    methods

        % Constructor
        function obj = autoDynSys(num_states,dt, continuous)
            obj.num_states = num_states;
            obj.dt = dt;
            obj.continuous = continuous;

        end

        

        % trajectory
        function [t,traj,safety] = sampleTrajectory(obj,x,T)
            % Initalize trajectory
            t = 0:obj.dt:T;
            traj = zeros(obj.num_states, length(t));
            safety = zeros(1,length(1));
            traj(:,1) = x;
            safety(1) = obj.evalSafety(traj(:,1));

            % Record data along trajectory
            for i = 1:length(t)-1
                if obj.continuous == 1
                    [traj(:,i+1),safety(i+1)] = obj.sampleStateSuccessor(traj(:,i), t(i));
                else
                     [traj(:,i+1),safety(i+1)] = obj.sampleStateSuccessor_discrete(traj(:,i), t(i));
                end
            end
        end


        % One step forward propagation - continuous time
        function [xPlus, safe] = sampleStateSuccessor(obj,x,t)
            % Find x^+
            tspan = [t t+obj.dt];
            [~,x_traj] = ode45(@(t,y) obj.f(t,y), tspan, x);
            xPlus = x_traj(end,:);

            % Evaluate safety of x^+
            safe = obj.evalSafety(xPlus);
        end

        % One step forward propagation via Euler discretization
        function [xPlus,safe] = sampleStateSuccessor_discrete(obj,x,t)
            xPlus = x + obj.dt*obj.f(t,x);

            % Evaluate safety of x^+
            safe = obj.evalSafety(xPlus);
        end

        % Placeholder function for f(x)
        function y = f(~,~,~)

            y = nan;

        end

        % Placeholder function for evaluating if x in X
        % safe = 1: x in X
        % safe = 0: x notin X
        function safe = evalSafety(~,~)
            safe = nan;

        end

    end


end