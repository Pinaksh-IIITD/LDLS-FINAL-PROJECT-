#!/bin/bash
# Timing rerun (10 Dec 2026): naive, A1 and A1 + A2 on the train shard 2/15 of the earlier runs, one after another,
# with the system swap counters, power, CPU and temperature recorded before and after each run.
# Evidence: results/sampler/runs/<tag>.{health,time,stats.json,log,jsonl}. Exit 1 if any run fails.
# Usage: timing_rerun.sh SUFFIX [--strict]
# SUFFIX names the files (naive-SUFFIX, a1-SUFFIX, a2-SUFFIX; the rerun of 10 Dec used 10dec); existing files are never
# overwritten. --strict starts and continues only while the charger is in, no swap is on and every CPU uses the
# performance governor (the run rules); it does not change any setting itself.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
RUNS=results/sampler/runs
suffix=""
strict=0
for a in "$@"; do
    case $a in
        --strict) strict=1 ;;
        *) suffix=$a ;;
    esac
done
[ -n "$suffix" ] || { echo "usage: $0 SUFFIX [--strict]"; exit 2; }
for t in naive a1 a2; do
    ls "$RUNS/$t-$suffix".* >/dev/null 2>&1 && { echo "$RUNS/$t-$suffix.* exists; choose another suffix"; exit 2; }
done
ready() {
    [ "$(cat /sys/class/power_supply/AC0/online)" = 1 ] || { echo "the charger is not plugged in"; return 1; }
    [ "$(awk '/^SwapTotal:/{print $2}' /proc/meminfo)" = 0 ] || { echo "swap is on (sudo swapoff -a)"; return 1; }
    [ "$(sort -u /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor)" = performance ] || {
        echo "not every CPU uses the performance governor (sudo cpupower frequency-set -g performance)"; return 1; }
}
[ $strict -eq 0 ] || ready || exit 2
MON=$(mktemp -d)
temp() { echo $(( $(cat /sys/class/thermal/thermal_zone2/temp) / 1000 )); }
swapctr() { awk '/^pswpin /{a=$2} /^pswpout /{b=$2} END{print a","b}' /proc/vmstat; }
thr() { cat /sys/devices/system/cpu/cpu*/thermal_throttle/core_throttle_count /sys/devices/system/cpu/cpu*/thermal_throttle/package_throttle_count 2>/dev/null | awk '{s+=$1} END{print s+0}'; }
memav() { awk '/^MemAvailable:/{printf "%d", $2/1024}' /proc/meminfo; }
bad=0
for spec in "naive-$suffix naive" "a1-$suffix a1" "a2-$suffix a1+a2"; do
    set -- $spec
    tag=$1
    mode=$2
    flags=(--mode "$mode")
    [ "$mode" = a1+a2 ] && flags=(--mode a1 --a2 grammar)
    waited=0
    while [ "$(temp)" -ge 60 ] && [ $waited -lt 600 ]; do sleep 10; waited=$((waited+10)); done
    {
    echo "tag=$tag mode=$mode shard=2/15 date=$(date -Is)"
    echo "binary_sha256=$(sha256sum build/bin/sampler | cut -c1-16) git=$(git rev-parse --short HEAD) sampler_dirty=$(git status --porcelain sampler | wc -l)"
    echo "strict=$strict swap_total_mb=$(awk '/^SwapTotal:/{printf "%d", $2/1024}' /proc/meminfo) governors=$(sort -u /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor | paste -sd/)"
    echo "ac_online=$(cat /sys/class/power_supply/AC0/online) epp=$(cat /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference) governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) no_turbo=$(cat /sys/devices/system/cpu/intel_pstate/no_turbo)"
    echo "before: temp_c=$(temp) mem_avail_mb=$(memav) swap_used_mb=$(free -m | awk '/^Swap/{print $3}') pswp_in_out=$(swapctr) throttle=$(thr) waited_s=$waited"
    } > "$RUNS/$tag.health"
    ( while true; do echo "$(date +%s),$(temp),$(memav),$(cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq | awk '{s+=$1;n++} END{printf "%d", s/n/1000}')"; sleep 1; done ) > "$MON/$tag.csv" &
    mon=$!
    /usr/bin/time -v -o "$RUNS/$tag.time" build/bin/sampler --split train --shard 2/15 --n 8 --round 0 --threads 4 "${flags[@]}" \
        --host pinaksh-laptop --stats "$RUNS/$tag.stats.json" --out "$RUNS/$tag.jsonl" 2> "$RUNS/$tag.log"
    rc=$?
    kill $mon 2>/dev/null
    wait $mon 2>/dev/null
    {
    echo "after: temp_c=$(temp) mem_avail_mb=$(memav) pswp_in_out=$(swapctr) throttle=$(thr) rc=$rc"
    awk -F, '{if(n==0||$3<mn)mn=$3; if($2>mx)mx=$2; f+=$4; n++} END{if(n>0) printf "monitor: samples=%d max_temp_c=%d min_mem_avail_mb=%d mean_freq_mhz=%d\n", n, mx, mn, f/n}' "$MON/$tag.csv"
    } >> "$RUNS/$tag.health"
    echo "$tag rc=$rc $(date +%H:%M:%S)"
    [ $rc -eq 0 ] || bad=1
    if [ $strict -eq 1 ] && ! ready; then
        echo "rules broken during $tag" | tee -a "$RUNS/$tag.health"
        bad=1
        break
    fi
done
rm -rf "$MON"
exit $bad
