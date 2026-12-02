#!/usr/bin/env bash
# Run the whole tea pipeline from one terminal:
#   localizers (head + gripper) + head_scan -> pregrasp -> grasp -> head_scan(cup) -> steep_tea
#
# Usage: tools/run_pipeline.sh [--real] [--until scan|pregrasp|grasp|steep] [--show]
#   --real       real robot (localizer platform:=robot, use_sim_time:=false)
#   --until STG  stop after that stage (default: steep = everything)
#   --show       open the OpenCV detection windows of the localizers
#
# Start the simulator / robot driver yourself first (see README). Ctrl+C stops everything.
# Per-node logs go to ~/ros2_ws/log/pipeline/<timestamp>/<node>.log; output is also
# streamed here with a [node] prefix.
set -u

WS="${WS:-$HOME/ros2_ws}"
REAL=0; UNTIL=steep; SHOW=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --real) REAL=1 ;;
    --until) UNTIL="$2"; shift ;;
    --show) SHOW=true ;;
    -h|--help) sed -n 2,12p "$0"; exit 0 ;;
    *) echo "unknown option: $1"; exit 1 ;;
  esac
  shift
done
case "$UNTIL" in scan|pregrasp|grasp|steep) ;; *) echo "--until must be scan|pregrasp|grasp|steep"; exit 1 ;; esac

# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
# shellcheck disable=SC1091
source "$WS/install/setup.bash"

if [[ $REAL == 1 ]]; then
  LOC_ARGS=(-p platform:=robot); SIM_ARGS=(-p use_sim_time:=false)
else
  LOC_ARGS=(); SIM_ARGS=()
fi

LOGDIR="$WS/log/pipeline/$(date +%Y-%m-%d_%H-%M-%S)"
mkdir -p "$LOGDIR"
echo "Logs: $LOGDIR"

declare -A PIDS TAILS

# start NAME -- ros2 args...   (own process group so the whole tree can be killed)
start() {
  local name="$1"; shift
  : > "$LOGDIR/$name.log"
  setsid ros2 run robot_tea_brewer "$@" > "$LOGDIR/$name.log" 2>&1 &
  PIDS[$name]=$!
  tail -n +1 -F "$LOGDIR/$name.log" 2>/dev/null | sed -u "s/^/[$name] /" &
  TAILS[$name]=$!
}

stop() {
  local name="$1"
  [[ -n "${PIDS[$name]:-}" ]] || return 0
  kill -INT -- "-${PIDS[$name]}" 2>/dev/null
  for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 "${PIDS[$name]}" 2>/dev/null || break; sleep 0.5; done
  kill -KILL -- "-${PIDS[$name]}" 2>/dev/null
  unset "PIDS[$name]"
}

cleanup() {
  trap - INT TERM EXIT
  echo; echo "Shutting down..."
  for n in "${!PIDS[@]}"; do stop "$n"; done
  for n in "${!TAILS[@]}"; do kill "${TAILS[$n]}" 2>/dev/null; done
  pkill -P $$ 2>/dev/null
  exit "${1:-0}"
}
trap 'cleanup 130' INT TERM
trap 'cleanup $?' EXIT

# wait_for NAME OK_REGEX FAIL_REGEX TIMEOUT_S -> 0 ok, 1 failed/died, 2 timeout
wait_for() {
  local name="$1" ok="$2" bad="$3" timeout="$4" t=0
  while (( t < timeout )); do
    grep -qE "$ok" "$LOGDIR/$name.log" && return 0
    grep -qE "$bad" "$LOGDIR/$name.log" && return 1
    kill -0 "${PIDS[$name]}" 2>/dev/null || return 1
    sleep 1; ((t++))
  done
  return 2
}

fail() { echo "### PIPELINE FAILED at stage: $1 - see $LOGDIR/$2.log"; cleanup 1; }
stage() { echo; echo "=== $* ==="; }

# ---- 1. perception + head scan ------------------------------------------------
stage "1/5 localizers + head_scan (looking for the orange block)"
start loc_head yolo_world_localizer --ros-args -p show:=$SHOW "${LOC_ARGS[@]}"
start loc_gripper yolo_world_localizer --ros-args -r __ns:=/gripper -p camera:=gripper \
      -p show:=$SHOW "${LOC_ARGS[@]}"
sleep 5   # let the YOLO models load before scanning
start head_scan_block head_scan
wait_for head_scan_block "Target localized" "Scan finished, target not found" 180
case $? in 1) fail head_scan head_scan_block ;; 2) fail "head_scan (timeout)" head_scan_block ;; esac
stop head_scan_block
[[ $UNTIL == scan ]] && { echo "Done (--until scan)."; cleanup 0; }

# ---- 2. pregrasp ----------------------------------------------------------------
stage "2/5 pregrasp"
start pregrasp pregrasp --ros-args "${SIM_ARGS[@]}"
wait_for pregrasp "Published pregrasp/target" "Pregrasp aborted" 300
(( $? == 0 )) || fail pregrasp pregrasp
[[ $UNTIL == pregrasp ]] && { echo "Done (--until pregrasp)."; cleanup 0; }

# ---- 3. grasp (pregrasp stays alive: its latched target is what grasp reads) ---
stage "3/5 grasp"
start grasp grasp --ros-args "${SIM_ARGS[@]}"
wait_for grasp "DONE\. Block grasped" "Grasp aborted|probably missed" 300
(( $? == 0 )) || fail grasp grasp
stop pregrasp
[[ $UNTIL == grasp ]] && { echo "Done (--until grasp)."; cleanup 0; }
stop grasp

# ---- 4. find the cup --------------------------------------------------------------
stage "4/5 head_scan (looking for the cup)"
start head_scan_cup head_scan --ros-args -p target_topic:=cup/position
wait_for head_scan_cup "Target localized" "Scan finished, target not found" 180
case $? in 1) fail head_scan_cup head_scan_cup ;; 2) fail "head_scan_cup (timeout)" head_scan_cup ;; esac
stop head_scan_cup

# ---- 5. steep ------------------------------------------------------------------------
stage "5/5 steep_tea"
start steep_tea steep_tea --ros-args "${SIM_ARGS[@]}"
wait_for steep_tea "DONE steeping" "Steep aborted" 300
(( $? == 0 )) || fail steep_tea steep_tea

echo; echo "### PIPELINE COMPLETE"
cleanup 0
