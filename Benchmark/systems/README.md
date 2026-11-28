# invSetBenchmarks

Each system takes 2 arguments:

- dt: this is the time step used for sampling
- continuous: set to 1 if system is continuous time; set to 0 is system is discrete time

Example: sys = duffing_oscillator(dt, 1)

Sampling a trajectory:
[t, traj, safety] = sys.sampleTrajectory(x0, T)

Inputs:
- x0: initial states
- T: final time

Outputs:
- t: time stamps
- traj: trajectory of sampled states
-safety: returns 1 is system adheres to constraints at the current state and time; returns 0 if system violates contraints at sampled state and time


If you would like to sample a single step forward in time:
- For continuous time systems: [x(t+dt),safety]=sys.sampleStateSuccessor(x(t),t)
- For discrete time systems: [x+, safety]= sys.sampleStateSuccessor_discrete(x,t)

Safety returns 1 if x(t+dt) or x+ is adheres to constraints and returns 0 if it violates constraints