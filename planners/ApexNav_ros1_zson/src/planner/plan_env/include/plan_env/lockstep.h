#pragma once
#include <atomic>

namespace apexnav_planner {

inline std::atomic<bool> lockstep{false};

}
