#!/usr/bin/env bash
# Placing-trial recorder: read-only (rosbag + stills), never commands the robot.
#   place_rec.sh start <setting> [note...]   start still, then bag (auto trial number)
#   place_rec.sh stop [ok|fail|unknown]      end still, stop bag with SIGTERM, summary
#   place_rec.sh still <tag>                 extra still (stereo pair + state) into the current trial
#   place_rec.sh status
set -o pipefail
source /opt/ros/jazzy/setup.bash; source ~/ros2_ws/install/setup.bash
set -u
export ROS_AUTOMATIC_DISCOVERY_RANGE=SYSTEM_DEFAULT FASTDDS_BUILTIN_TRANSPORTS=UDPv4
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="${PLACE_REC_ROOT:-$HERE/..}"; CUR="$ROOT/.current"; MIN_FREE_GB=200
IMG=""; [ "${PLACE_REC_VIDEO:-0}" = "1" ] && IMG="/jhu_daVinci/left/image_raw /jhu_daVinci/right/image_raw"   # 2026-11-05 user: bag = robot data only; stills instead of video
alive() { [ -n "${1:-}" ] && kill -0 "$1" 2>/dev/null; }
case "${1:-}" in
start)
  S="${2:?setting}"; shift 2; NOTE="$*"
  if [ -f "$CUR" ] && alive "$(sed -n 2p "$CUR")"; then echo "ALREADY RECORDING: $(sed -n 1p "$CUR")"; exit 3; fi
  FREE=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9); [ "$FREE" -lt "$MIN_FREE_GB" ] && { echo "REFUSED: only ${FREE} GB free"; exit 4; }
  SD="$ROOT/setting_$S"; mkdir -p "$SD"; N=$(find "$SD" -maxdepth 1 -type d -name 'trial_*' | wc -l); N=$((N+1))
  D="$SD/$(printf 'trial_%02d' "$N")_$(date +%H%M%S)"; mkdir -p "$D"; printf '%s\n' "$NOTE" > "$D/note.txt"
  python3 -u "$HERE/still.py" "$D/start" || echo "WARNING: start still incomplete"
  setsid nohup ros2 bag record -s mcap --max-cache-size 1073741824 -o "$D/bag" --topics $(tr '\n' ' ' < "$HERE/topics_state.txt") $IMG > "$D/bag.log" 2>&1 < /dev/null &
  P=$!; printf '%s\n%s\n' "$D" "$P" > "$CUR"; sleep 5
  alive "$P" && [ -d "$D/bag" ] && { echo "RECORDING pid=$P -> $D"; du -sh "$D/bag" | cut -f1; } || { echo "BAG FAILED"; tail -5 "$D/bag.log"; exit 5; }
  ;;
stop)
  [ -f "$CUR" ] || { echo "nothing recording"; exit 0; }; D=$(sed -n 1p "$CUR"); P=$(sed -n 2p "$CUR")
  python3 -u "$HERE/still.py" "$D/end" || echo "WARNING: end still incomplete"
  alive "$P" && kill -TERM "$P"   # background jobs inherit SIGINT ignored, so SIGTERM is the signal that works; rosbag2 flushes on it
  for i in $(seq 1 240); do alive "$P" || break; sleep 0.5; done
  if alive "$P"; then echo "ERROR: bag pid=$P still running after 120 s, not marked stopped"; exit 6; fi
  rm -f "$CUR"; printf '%s\n' "${2:-unknown}" > "$D/result.txt"
  ros2 bag info "$D/bag" > "$D/bag_info.txt" 2>&1
  grep -E 'Duration|Bag size|Messages:|image_raw|camera_info|PSM1/measured_js |PSM1/jaw/measured_js' "$D/bag_info.txt" | sed -E 's/ *Topic: //; s/ \| Type: [^|]*//; s/ \| Serialization.*//' | cut -c1-90
  echo "STOPPED $D result=${2:-unknown}"
  ;;
still)
  [ -f "$CUR" ] || { echo "nothing recording"; exit 1; }; D=$(sed -n 1p "$CUR"); T="${2:?tag}"
  python3 -u "$HERE/still.py" "$D/stills/$(date +%H%M%S)_$T"
  ;;
status)
  if [ -f "$CUR" ] && alive "$(sed -n 2p "$CUR")"; then echo "RECORDING $(sed -n 1p "$CUR")"; du -sh "$(sed -n 1p "$CUR")/bag" | cut -f1; else echo "idle"; fi
  for d in "$ROOT"/setting_*; do [ -d "$d" ] && echo "$(basename "$d"): $(find "$d" -maxdepth 1 -type d -name 'trial_*' | wc -l) trials, $(du -sh "$d" | cut -f1)"; done
  df -h "$ROOT" | tail -1
  ;;
*) echo "usage: $0 start <setting> [note] | still <tag> | stop [ok|fail|unknown] | status"; exit 2;;
esac
