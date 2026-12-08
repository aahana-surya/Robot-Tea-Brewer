#!/usr/bin/env bash
# Run the whole tea pipeline from one terminal. Localizers (head + gripper), then per phase:
#   head_scan(object) -> pregrasp -> grasp -> head_scan(cup) -> steep_tea / pour_milk
# Phases: tea  = tea bag   (object:=tea_bag) -> steep_tea
#         milk = pitcher   (object:=pitcher) -> pour_milk
#
# Usage: tools/run_pipeline.sh [--real] [--only tea|milk] [--until STAGE] [--show] [--loc-logs]
#   --real        real robot (localizer platform:=robot, use_sim_time:=false, keep the
#                 steep_tea / pour_milk cup_correction; without it that is zeroed)
#   --only PHASE  run just one phase (default: tea, then milk)
#   --until STG   stop after scan|pregrasp|grasp|cup of the FIRST phase that runs
#                 (steep / pour = cup; default: everything)
#   --show        open the OpenCV detection windows of the localizers
#   --loc-logs    stream ALL localizer output here (default: only their warnings/errors)
#
# Start the simulator / robot driver yourself first (see README). Ctrl+C stops everything.
# Per-node logs go to ~/ros2_ws/log/pipeline/<timestamp>/<node>.log (always complete);
# output is also streamed here with a coloured [node] prefix.
set -u

WS="${WS:-$HOME/ros2_ws}"
REAL=0; UNTIL=all; SHOW=false; PHASES=(tea milk); LOC_LOGS=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --real) REAL=1 ;;
    --only) PHASES=("$2"); shift ;;
    --until) UNTIL="$2"; shift ;;
    --show) SHOW=true ;;
    --loc-logs) LOC_LOGS=1 ;;
    -h|--help) sed -n 2,18p "$0"; exit 0 ;;
    *) echo "unknown option: $1"; exit 1 ;;
  esac
  shift
done
case "$UNTIL" in steep|pour) UNTIL=cup ;; esac
case "$UNTIL" in scan|pregrasp|grasp|cup|all) ;;
  *) echo "--until must be scan|pregrasp|grasp|cup (or steep|pour)"; exit 1 ;; esac
case "${PHASES[0]}" in tea|milk) ;; *) echo "--only must be tea or milk"; exit 1 ;; esac

# the ROS setup scripts read unset variables (AMENT_TRACE_SETUP_FILES, ...): no set -u here
set +u
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
# shellcheck disable=SC1091
source "$WS/install/setup.bash"
set -u

if [[ $REAL == 1 ]]; then
  LOC_ARGS=(-p platform:=robot); SIM_ARGS=(-p use_sim_time:=false)
else
  LOC_ARGS=(); SIM_ARGS=()
fi
# steep_tea's / pour_milk's cup_correction is the real head camera's error: off in the sim
POUR_ARGS=(); [[ $REAL == 1 ]] || POUR_ARGS=(-p "cup_correction:=[0.0,0.0,0.0]")

LOGDIR="$WS/log/pipeline/$(date +%Y-%m-%d_%H-%M-%S)"
mkdir -p "$LOGDIR"
echo "Logs: $LOGDIR"

declare -A PIDS TAILS

# colour of a node's [prefix] (only when writing to a terminal)
IS_TTY=0; [[ -t 1 ]] && IS_TTY=1   # checked here: inside $(...) stdout is a pipe
color_of() {
  [[ $IS_TTY == 1 ]] || return 0
  case "$1" in
    loc_*)              printf '\033[2m' ;;      # dim: localizers
    *scan*)             printf '\033[36m' ;;     # cyan
    *pregrasp)          printf '\033[33m' ;;     # yellow
    *grasp)             printf '\033[35m' ;;     # magenta
    *steep_tea|*pour_milk) printf '\033[32m' ;;  # green
    *)                  printf '\033[34m' ;;     # blue
  esac
}

# start NAME -- ros2 args...   (own process group so the whole tree can be killed)
start() {
  local name="$1"; shift
  : > "$LOGDIR/$name.log"
  setsid ros2 run robot_tea_brewer "$@" > "$LOGDIR/$name.log" 2>&1 &
  PIDS[$name]=$!
  local c reset='' filter='.'
  c=$(color_of "$name"); [[ -n "$c" ]] && reset='\033[0m'
  # localizers log every detection cycle: only show their warnings / errors here
  # (the full output is in their log file) unless --loc-logs
  [[ $name == loc_* && $LOC_LOGS == 0 ]] && filter='WARN|ERROR|Traceback|Error|failure'
  tail -n +1 -F "$LOGDIR/$name.log" 2>/dev/null | grep --line-buffered -E "$filter" \
    | sed -u "s/^/$(printf "$c")[$name]$(printf "$reset") /" &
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
stage() {
  if [[ $IS_TTY == 1 ]]; then printf '\n\033[1m=== %s ===\033[0m\n' "$*"; else echo; echo "=== $* ==="; fi
}

# stop the whole pipeline here if --until STAGE was reached
until_check() { [[ $UNTIL == "$1" ]] && { echo "Done (--until $1)."; cleanup 0; }; }

# scan NAME TOPIC [EXCLUDE_TOPIC [HEAD_SCAN_ARGS...]] - head sweep, then point at the best
# TOPIC detection.
# EXCLUDE_TOPIC: an object YOLO-World may confuse with the target (spots where it was
# seen more often than the target are ignored). That check needs head_scan's full
# sweep (the quick mode stops at the first detection), so it is turned on with it.
# HEAD_SCAN_ARGS: extra head_scan parameters (-p name:=value ...).
scan() {
  local excl=()
  [[ -n "${3:-}" ]] && excl=(-p "exclude_topics:=[$3]" -p full_sweep:=true)
  start "$1" head_scan --ros-args -p target_topic:="$2" "${excl[@]}" "${@:4}"
  wait_for "$1" "Target localized" "Scan finished, target not found" 420
  case $? in 1) fail "$1" "$1" ;; 2) fail "$1 (timeout)" "$1" ;; esac
  stop "$1"
}

# phase PHASE OBJECT TOPIC CUP_NODE DESCRIPTION [EXCLUDE_TOPIC]
phase() {
  local ph="$1" obj="$2" topic="$3" cup_node="$4" what="$5" excl="${6:-}"
  stage "$ph 1/5 head_scan (looking for the $what)"
  local scan_args=()
  # the gripper camera labels the pitcher reliably: cross-check the head camera with it
  [[ $obj == pitcher ]] && scan_args=(-p "confirm_topics:=[gripper/$topic]")
  scan "${ph}_scan" "$topic" "$excl" "${scan_args[@]}"
  until_check scan

  stage "$ph 2/5 pregrasp ($what)"
  start "${ph}_pregrasp" pregrasp --ros-args -p object:="$obj" "${SIM_ARGS[@]}"
  wait_for "${ph}_pregrasp" "Published pregrasp/target" "Pregrasp aborted" 300
  (( $? == 0 )) || fail "$ph pregrasp" "${ph}_pregrasp"
  until_check pregrasp

  # pregrasp stays alive during grasp: its latched target is what grasp reads.
  # grasp stays alive until the end of the phase: pour_milk reads its latched
  # grasp/grasped to put the pitcher back.
  stage "$ph 3/5 grasp ($what)"
  start "${ph}_grasp" grasp --ros-args -p object:="$obj" "${SIM_ARGS[@]}"
  wait_for "${ph}_grasp" "DONE\. Block grasped" "Grasp aborted|probably missed" 300
  (( $? == 0 )) || fail "$ph grasp" "${ph}_grasp"
  stop "${ph}_pregrasp"
  until_check grasp

  stage "$ph 4/5 head_scan (looking for the cup)"
  # cross-check the cup with the gripper camera too - only while it holds the tea bag:
  # holding the pitcher, the gripper camera would see the held pitcher up close (and may
  # call it a cup), and the head camera's pitcher detections there would be taken as
  # the mislabeled cup
  local cup_args=()
  [[ $obj == tea_bag ]] && cup_args=(-p "confirm_topics:=[gripper/cup/position]")
  scan "${ph}_scan_cup" cup/position milk_pitcher/position "${cup_args[@]}"

  stage "$ph 5/5 $cup_node"
  local extra=()
  [[ $cup_node == pour_milk || $cup_node == steep_tea ]] && extra=("${POUR_ARGS[@]}")
  start "${ph}_${cup_node}" "$cup_node" --ros-args "${SIM_ARGS[@]}" "${extra[@]}"
  # wait for the node's very last line: steep_tea logs 'DONE steeping' BEFORE it
  # releases the bag, pour_milk pours and then puts the pitcher back
  wait_for "${ph}_${cup_node}" "$cup_node FINISHED" "$cup_node aborted" 400
  (( $? == 0 )) || fail "$ph $cup_node" "${ph}_${cup_node}"
  stop "${ph}_${cup_node}"
  stop "${ph}_grasp"
  until_check cup
}

# ---- perception -------------------------------------------------------------------
stage "localizers (head + gripper camera)"
start loc_head yolo_world_localizer --ros-args -p show:=$SHOW "${LOC_ARGS[@]}"
start loc_gripper yolo_world_localizer --ros-args -r __ns:=/gripper -p camera:=gripper \
      -p show:=$SHOW "${LOC_ARGS[@]}"
[[ $LOC_LOGS == 0 ]] && echo "(localizer output: warnings/errors only; full logs in $LOGDIR/loc_*.log, or use --loc-logs)"
sleep 5   # let the YOLO models load before scanning

for ph in "${PHASES[@]}"; do
  case $ph in
    tea)  phase tea tea_bag orange_block/position steep_tea "orange tea-bag handle" ;;
    milk) phase milk pitcher milk_pitcher/position pour_milk "milk pitcher" cup/position ;;
  esac
done

echo; echo "### PIPELINE COMPLETE"
cleanup 0
