#ifndef _FAST_EXPLORATION_FSM_H_
#define _FAST_EXPLORATION_FSM_H_

// Third-party libraries
#include <Eigen/Eigen>

// Standard C++ libraries
#include <memory>
#include <string>
#include <vector>

// ROS core
#include <ros/ros.h>

// ROS message types
#include <geometry_msgs/PoseStamped.h>
#include <nav_msgs/Odometry.h>
#include <std_msgs/Float64.h>
#include <std_msgs/Int32.h>
#include <visualization_msgs/Marker.h>
#include <plan_env/ObjectFusionState.h>
#include <plan_env/VerificationRequest.h>
#include <plan_env/VerificationResult.h>
#include <plan_env/StepAction.h>
#include <plan_env/LockstepSwitch.h>
#include <plan_env/lockstep.h>

using Eigen::Vector2d;
using Eigen::Vector3d;
using Eigen::Vector4d;
using std::shared_ptr;
using std::string;
using std::unique_ptr;
using std::vector;

namespace apexnav_planner {
// Centralized constants for ExplorationFSM (mirrors the style of FSMConstants in fsm2.h)
namespace FSMConstants {
// Timers (s)
constexpr double EXEC_TIMER_DURATION = 0.01;
constexpr double FRONTIER_TIMER_DURATION = 0.25;

// Robot Action
constexpr double ACTION_DISTANCE = 0.25;
constexpr double ACTION_ANGLE = M_PI / 6.0;

// Distances (m)
constexpr double STUCKING_DISTANCE = 0.05;       // consider stuck if movement < this
constexpr double REACH_DISTANCE = 0.20;          // reach object distance
constexpr double SOFT_REACH_DISTANCE = 0.45;     // soft reach distance for object
constexpr double LOCAL_DISTANCE = 0.80;          // local target lookahead
constexpr double FORWARD_DISTANCE = 0.15;        // min clearance for marking obstacles
constexpr double FORCE_DORMANT_DISTANCE = 0.35;  // force dormant frontier if very close
constexpr double MIN_SAFE_DISTANCE = 0.15;       // min safe distance to obstacles
constexpr double STOP_MATCH_DISTANCE = 0.75;     // perception gate: stop target <-> cluster cell
constexpr double APPROACH_FACE_TOLERANCE = M_PI / 12.0;  // approach arrival: object within +-15 deg
constexpr int APPROACH_MAX_FACE_TURNS = 3;               // ... turning at most this often
constexpr double APPROACH_STANDOFF = 1.5;   // approach arrives within this of the object's nearest point ...
constexpr double APPROACH_MIN_GAIN = 0.5;   // ... once this much closer to it than the evidence camera

// Counters / thresholds
constexpr int MAX_STUCKING_COUNT = 25;           // max consecutive stuck actions -> stop
constexpr int MAX_STUCKING_NEXT_POS_COUNT = 14;  // times next_pos unchanged while stuck

// Cost weights
constexpr double TARGET_WEIGHT = 150.0;
constexpr double TARGET_CLOSE_WEIGHT_1 = 2000.0;  // penalize moving away
constexpr double TARGET_CLOSE_WEIGHT_2 = 200.0;   // encourage moving closer
constexpr double SAFETY_WEIGHT = 1.0;
constexpr double SAMPLE_NUM = 10.0;  // samples along a step for safety cost

// Visualization / robot marker
constexpr double VIS_SCALE_FACTOR = 1.8;  // multiply by map resolution
constexpr double ROBOT_HEIGHT = 0.15;
constexpr double ROBOT_RADIUS = 0.18;
}  // namespace FSMConstants

class FastPlannerManager;
class ExplorationManager;
class PlanningVisualization;
struct FSMParam;
struct FSMData;

enum ROS_STATE { INIT, WAIT_TRIGGER, PLAN_ACTION, WAIT_ACTION_FINISH, PUB_ACTION, FINISH, WAIT_VERIFICATION };
enum ACTION { STOP, MOVE_FORWARD, TURN_LEFT, TURN_RIGHT, TURN_DOWN, TURN_UP };
enum HABITAT_STATE { READY, ACTION_EXEC, ACTION_FINISH, EPISODE_FINISH };
class ExplorationFSM {
private:
  /* Planning Utils */
  ros::NodeHandle nh_;
  shared_ptr<FastPlannerManager> planner_manager_;
  shared_ptr<ExplorationManager> expl_manager_;
  shared_ptr<PlanningVisualization> visualization_;

  shared_ptr<FSMParam> fp_;
  shared_ptr<FSMData> fd_;
  ROS_STATE state_;

  /* ROS Utils */
  ros::NodeHandle node_;
  ros::Timer exec_timer_, vis_timer_, frontier_timer_;
  ros::Subscriber trigger_sub_, odom_sub_, habitat_state_sub_, confidence_threshold_sub_;
  ros::Publisher action_pub_, ros_state_pub_, expl_state_pub_, expl_result_pub_;
  ros::Publisher robot_marker_pub_;

  /* Perception gate: verify a target cluster before the agent may stop at it (off = exact upstream) */
  bool verification_enabled_ = false;
  bool approach_enabled_ = false;  // verification.approach: gate state 3 and the backstop turn
  double verification_timeout_s_ = 300.0;
  uint32_t verification_seq_ = 0;  // never reset, so a stale reply cannot match
  uint32_t object_fusion_seq_ = 0;
  ros::Publisher verify_request_pub_, object_fusion_pub_;
  ros::Subscriber verify_result_sub_;

  /* Lockstep gate phases (plan_env/lockstep.h). With the gate on, actions travel as StepActions (tagged with the
     step they were planned from while in lockstep) */
  bool lockstep_enabled_ = false;  // gate_lockstep: the StepObservation interface exists; the flag `lockstep` is live
  int awaited_step_ = 0;           // step id of the latest ACTION_FINISH (lockstep)
  int lockstep_off_step_ = -1;     // a switch off waiting for the map to integrate that step (-1: none)
  ros::Publisher step_action_pub_, lockstep_ack_pub_;
  ros::Subscriber action_finish_step_sub_, lockstep_sub_;
  void actionFinishStepCallback(const std_msgs::Int32ConstPtr& msg);
  void lockstepSwitchCallback(const plan_env::LockstepSwitchConstPtr& msg);
  void finishLockstepOff();
  void publishAction(int action);
  int lastProcessedStep();
  void odometryAsyncCallback(const nav_msgs::OdometryConstPtr& msg);

  /* Action Planner */
  int callActionPlanner();
  int planNextBestAction(Vector2d current_pos, double current_yaw, const vector<Vector2d>& path,
      bool need_safety = true);
  Vector2d selectLocalTarget(
      const Vector2d& current_pos, const vector<Vector2d>& path, const double& local_distance);
  int decideNextAction(double current_yaw, double target_yaw);
  Vector2d computeBestStep(
      const Vector2d& current_pos, double current_yaw, const Vector2d& target_pos);
  double computeActionSafetyCost(const Vector2d& current_pos, const Vector2d& step);
  double computeActionTotalCost(const Vector2d& current_pos, double current_yaw,
      const Vector2d& target_pos, const Vector2d& step);

  /* Helper functions */
  bool updateFrontierAndObject();
  void publishObjectFusionState();
  void finishPlanning();
  bool needsVerification();
  void resetStuckCounters();
  bool needsStopVerification(int& cluster_id, Vector2d& pos);
  void requestVerification(int cluster_id, const Vector2d& pos, bool at_stop, int approach_id = 0,
      int viewpoint_status = 0);
  void finishExternalApproach(int state, int resume_step);
  void finishVerification(int state);
  bool facing(const Vector2d& point, int& turn);
  bool facingWithin(const Vector2d& point, double tolerance, int& turn);
  bool faceTurn();
  void startApproach(const plan_env::VerificationResult& msg);
  bool checkApproach();
  void endApproach(int status, const char* reason);
  void transitState(ROS_STATE new_state, string pos_call);
  void wrapAngle(double& angle);
  void publishRobotMarker();
  void visualize();
  void clearVisMarker();

  /* ROS callbacks */
  void FSMCallback(const ros::TimerEvent& e);
  void frontierCallback(const ros::TimerEvent& e);
  void triggerCallback(const geometry_msgs::PoseStampedConstPtr& msg);
  void odometryCallback(const nav_msgs::OdometryConstPtr& msg);
  void habitatStateCallback(const std_msgs::Int32ConstPtr& msg);
  void confidenceThresholdCallback(const std_msgs::Float64ConstPtr& msg);
  void verificationResultCallback(const plan_env::VerificationResultConstPtr& msg);

public:
  ExplorationFSM() = default;
  ~ExplorationFSM() = default;

  void init(ros::NodeHandle& nh);

  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

inline void ExplorationFSM::wrapAngle(double& angle)
{
  while (angle < -M_PI) angle += 2 * M_PI;
  while (angle > M_PI) angle -= 2 * M_PI;
}
}  // namespace apexnav_planner

#endif