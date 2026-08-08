#!/bin/bash
# =============================================================================
# Pro Yams AI — CPU clock cap ("power mode") switch
#
# On this Ryzen 9 9900X the governor is `performance`, so restricting the core
# count does NOT quieten the fans — fewer active cores simply boost higher and
# package power barely moves. *Frequency* is the lever. Use `night` for long
# unattended jobs, `normal` for anything throughput-bound (tournaments!).
#
#   ./scripts/cpu_power.sh night     # cap every core at 3.0 GHz (quiet)
#   ./scripts/cpu_power.sh mid       # 4.3 GHz — long jobs while the room is in use
#   ./scripts/cpu_power.sh normal    # restore the hardware maximum (5.66 GHz)
#   ./scripts/cpu_power.sh status    # show the current cap, clocks and temp
#   ./scripts/cpu_power.sh 2000      # arbitrary cap, in MHz
#
# `mid` is the midpoint in FREQUENCY, not in noise. Package power goes roughly
# as f*V^2 and voltage climbs with frequency, so 4.3 GHz lands somewhere near
# half the power of full boost rather than half the fan speed. If it is still
# too loud, step down by hand — the bare-MHz form takes any value.
#
# The cap is written to scaling_max_freq and does NOT survive a reboot.
# Re-runs itself under sudo when a change is requested.
# =============================================================================

set -uo pipefail

CPUFREQ_GLOB=(/sys/devices/system/cpu/cpu*/cpufreq)
NIGHT_MHZ=3000
MID_MHZ=4300

if [[ ! -d "${CPUFREQ_GLOB[0]}" ]]; then
  echo "error: no cpufreq interface under /sys/devices/system/cpu — nothing to do" >&2
  exit 1
fi

POLICY0="${CPUFREQ_GLOB[0]}"
HW_MAX_KHZ=$(<"$POLICY0/cpuinfo_max_freq")
HW_MIN_KHZ=$(<"$POLICY0/cpuinfo_min_freq")

khz_to_mhz() { echo $(( $1 / 1000 )); }

cpu_temp() {
  local h
  for h in /sys/class/hwmon/hwmon*; do
    if [[ "$(cat "$h/name" 2>/dev/null)" == "k10temp" && -r "$h/temp1_input" ]]; then
      echo "$(( $(<"$h/temp1_input") / 1000 ))"
      return
    fi
  done
  echo "?"
}

show_status() {
  local caps cur_avg n
  caps=$(cat "${CPUFREQ_GLOB[@]/%//scaling_max_freq}" | sort -un)
  n=$(wc -w <<<"$caps")

  echo "governor : $(<"$POLICY0/scaling_governor")   driver: $(<"$POLICY0/scaling_driver")"
  if (( n == 1 )); then
    printf 'cap      : %s MHz (hardware max %s MHz)\n' \
      "$(khz_to_mhz "$caps")" "$(khz_to_mhz "$HW_MAX_KHZ")"
    if (( caps == HW_MAX_KHZ )); then
      echo "mode     : normal (uncapped)"
    elif (( caps == NIGHT_MHZ * 1000 )); then
      echo "mode     : night"
    elif (( caps == MID_MHZ * 1000 )); then
      echo "mode     : mid"
    else
      echo "mode     : custom"
    fi
  else
    echo "cap      : MIXED across cores — $(tr '\n' ' ' <<<"$caps")kHz"
    echo "mode     : inconsistent, re-apply a mode"
  fi

  cur_avg=$(awk '/^cpu MHz/ {s+=$4; c++} END {if (c) printf "%.0f", s/c}' /proc/cpuinfo)
  printf 'now      : %s MHz average over %s cores, %s°C\n' \
    "$cur_avg" "$(nproc)" "$(cpu_temp)"
}

apply_cap() {
  local khz=$1 label=$2 f
  for f in "${CPUFREQ_GLOB[@]/%//scaling_max_freq}"; do
    echo "$khz" > "$f" || { echo "error: failed writing $f" >&2; exit 1; }
  done
  echo "→ $label: capped at $(khz_to_mhz "$khz") MHz"
  echo
  show_status
}

MODE="${1:-status}"

case "$MODE" in
  status|-s|--status)
    show_status
    exit 0
    ;;
  night|quiet)
    TARGET_KHZ=$(( NIGHT_MHZ * 1000 ))
    LABEL="night"
    ;;
  mid|medium|half)
    TARGET_KHZ=$(( MID_MHZ * 1000 ))
    LABEL="mid"
    ;;
  normal|max|default|restore)
    TARGET_KHZ=$HW_MAX_KHZ
    LABEL="normal"
    ;;
  [0-9]*)
    TARGET_KHZ=$(( MODE * 1000 ))
    LABEL="custom"
    if (( TARGET_KHZ < HW_MIN_KHZ || TARGET_KHZ > HW_MAX_KHZ )); then
      echo "error: $MODE MHz is outside the hardware range" \
           "$(khz_to_mhz "$HW_MIN_KHZ")–$(khz_to_mhz "$HW_MAX_KHZ") MHz" >&2
      exit 1
    fi
    ;;
  -h|--help|help)
    # Print the header block by its delimiters, not by line numbers, so editing
    # the header cannot silently truncate the help.
    sed -n '2,/^# ====/p' "$0" | sed '$d'
    exit 0
    ;;
  *)
    echo "usage: $0 [night|mid|normal|status|<MHz>]" >&2
    exit 1
    ;;
esac

if (( EUID != 0 )); then
  exec sudo -- "$0" "$@"
fi

apply_cap "$TARGET_KHZ" "$LABEL"
