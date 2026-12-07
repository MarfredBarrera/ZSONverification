# The planner's next action in sync_step mode, tied to the step it was planned from.

int32 action
# last StepObservation.step processed before planning this action
int32 step
# ObjectFusionState.update_seq published before this action; the evaluator waits for it
uint32 fusion_seq
# FINAL_RESULT and EXPL_RESULT in force when the action was published (-1 = none yet)
int32 final_state
int32 expl_result
# The planner's object target when the action was published (passive; read by the evaluator's NAV_SPLIT motion):
# its cluster (-1: none / over-depth), nearest object point (planner frame), and whether the gate accepted it
int32 target_cluster_id
float64 target_x
float64 target_y
bool target_accepted
