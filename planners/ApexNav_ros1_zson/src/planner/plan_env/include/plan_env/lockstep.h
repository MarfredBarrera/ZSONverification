#pragma once
#include <atomic>

namespace apexnav_planner {

/* Step modes (ROS1 hybrid: exploration is exactly upstream, the gate's phases may run in lockstep)

   async    upstream ROS1: topics at the simulator's pace, a timer-driven ESDF, wall-clock A* / TSP budgets.
   lockstep from a verification request through the verdict, the gate's approach and the split navigation: the
            simulator and planner strictly alternate. The planner integrates one StepObservation per executed step
            (step ids, ESDF per step, A* budget in expansions, no TSP cutoff) and answers with a StepAction tagged
            with the step it planned from.

   The simulator owns the switch (LockstepSwitch on /habitat/lockstep, echoed on /ros/lockstep_ack, so the sender
   knows the planner has switched before it sends the first step):
   - on:  at a verification request (the planner holds in WAIT_VERIFICATION). The planner adopts `step` as the last
          integrated step, drops the async depth / pose / cloud / odometry topics and plans from StepObservations.
   - off: when a lockstep-planned action has final_state EXPLORE (the gate is done with the target) and the gate
          has not accepted anything this episode (after an accept the episode stays in lockstep to its end). The
          planner has integrated that step (it planned from it: the barrier; a mismatch aborts), echoes the
          switch, and the simulator executes the action asynchronously: ACTION_FINISH then comes on /habitat/state.
   Launched with gate_step:=async the flag never turns on (the verdict acts on whatever state it finds). */
inline std::atomic<bool> lockstep{false};

}  // namespace apexnav_planner
