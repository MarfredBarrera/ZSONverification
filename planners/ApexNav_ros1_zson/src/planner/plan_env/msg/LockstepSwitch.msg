# Hybrid step mode (see plan_env/lockstep.h). Simulator -> planner on /habitat/lockstep, planner -> simulator
# on /ros/lockstep_ack (the same message, once the planner has switched).

# true: lockstep from here on; false: back to async exploration
bool lockstep
# on: the step the planner adopts as its last integrated one (the next StepObservation is step + 1);
# off: the last lockstep step, which the planner must have integrated (else it aborts)
int32 step
