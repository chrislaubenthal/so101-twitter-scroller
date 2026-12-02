#!/bin/zsh
# The night run on the test page: the arm measures and tunes itself, the page grades. No human needed.
#
#   zsh tools/night.sh [FOLDER_OF_THE_LAST_MAP_RUN]
#
# Needs: the test page in front in Safari (tools/phone.py serve is running), the camera service running, the iPhone
# fixed to the table. Every step writes its log to outputs/night_DATE/; if one aborts (page not in front, a touch at
# the wrong time, a servo too warm), the next ones still start and abort at once for the same reason.
# The map the evening ended with is kept as map_before.json in the same folder. To bring it back:
#   cp outputs/night_DATE/map_before.json gestures/swipe.tapmap.json
# The long swipe comes late: it is the only step that passes the lower edge of the display.
cd "$(dirname "$0")/.." || exit 1
PY=./venv_so101/bin/python
OUT=outputs/night_$(date +%Y%m%d_%H%M)
LAST=${1:-}
mkdir -p "$OUT"
cp gestures/swipe.tapmap.json "$OUT/map_before.json"
rc=0

step() {
  local name=$1; shift
  echo "=== $name  $(date +%H:%M:%S)" | tee -a "$OUT/steps.txt"
  "$@" > "$OUT/$name.log" 2>&1
  rc=$?
  echo "    ended with $rc  $(date +%H:%M:%S)" | tee -a "$OUT/steps.txt"
  sleep 5
}

step 01_where $PY -u tools/bench.py where

# The map up to the left edge of the display: once the iPhone lies a few millimetres elsewhere than when the poses
# were taught, the envelope of 12 degrees no longer reaches there (the Back arrow then lay 6.5 mm outside the map).
# Build on the last map run if it still fits.
if [ -n "$LAST" ]; then
  step 02_map $PY -u tools/bench.py glass --envelope 16 --resume "$LAST"
else
  rc=1
fi
if [ $rc -ne 0 ]; then
  step 02_map_new $PY -u tools/bench.py glass --envelope 16
fi

# The tap that was tuned in the evening stays in force until the night finds a better one (measuring the map resets it).
$PY - "$OUT/map_before.json" <<'EOF' | tee -a "$OUT/steps.txt"
import json, sys
old = json.load(open(sys.argv[1])).get("peck", {})
path = "gestures/swipe.tapmap.json"
new = json.load(open(path))
if old.get("tuned") and not new.get("peck", {}).get("tuned"):
    new["peck"] = {**new.get("peck", {}), **{k: old[k] for k in ("firm", "speed", "rest_s", "up_s", "tuned") if k in old}}
    json.dump(new, open(path, "w"), indent=1, ensure_ascii=False)
    print("    the evening's tuned tap taken over into the new map:", new["peck"])
else:
    print("    tap of the map:", new.get("peck"))
EOF

step 03_taps        $PY -u tools/bench.py taps --count 40 --envelope 16
step 04_tune        $PY -u tools/bench.py tune --pool 9 --rounds 3 --taps 5 --final 30 --apply --seed 21 --envelope 16
step 05_taps_after  $PY -u tools/bench.py taps --count 40 --seed 2 --envelope 16
step 06_loop        $PY -u tools/bench.py loop --long --count 40 --envelope 16
step 07_long_swipe  $PY -u tools/bench.py classic --long --repeat 30 --seed 5 --envelope 16
step 08_loop_2      $PY -u tools/bench.py loop --long --count 40 --seed 3 --envelope 16
echo "=== done  $(date +%H:%M:%S)" | tee -a "$OUT/steps.txt"
