#!/bin/bash
# Starts tests of an installed SF Probe app from this Mac, waits for them, copies the logs into
# Probe/results/ and prints what they measured (Probe/README.md).
#
#   scripts/run-probe.sh memory              # "SF Probe": memory test, under a minute
#   scripts/run-probe.sh burst,sustained     # GPU tests, about 22 minutes
#   scripts/run-probe.sh --big memory        # the same in "SF Probe Big"
#
# The iPhone has to be unlocked when this starts and must then be left alone: a GPU run that
# leaves the foreground is not valid. The Mac is kept awake while the script waits.
# SCANFORGE_DEVICE=<UDID> picks a phone.
set -euo pipefail
cd "$(dirname "$0")/.."

bundle=com.scanforge.probe
app=ScanForgeProbe
sub=probe
if [ "${1:-}" = "--big" ]; then
  bundle=com.scanforge.probe.big
  app=ScanForgeProbeBig
  sub=probe-big
  shift
fi
steps="${1:-}"
if [ -z "$steps" ] || [ $# -ne 1 ]; then
  echo "usage: $0 [--big] <steps>    steps: memory, burst, sustained, separated by commas" >&2
  exit 2
fi

# Longest wait: what the steps take, plus a margin.
limit=60
has_memory=0
IFS=',' read -ra step_list <<< "$steps"
for s in "${step_list[@]}"; do
  case "$s" in
    memory) limit=$((limit + 120)); has_memory=1 ;;
    burst) limit=$((limit + 90)) ;;
    sustained) limit=$((limit + 1320)) ;;
    idle) ;;
    *) echo "unknown step: $s" >&2; exit 2 ;;
  esac
done

udid="${SCANFORGE_DEVICE:-}"
if [ -z "$udid" ]; then
  devices_json="$(mktemp)"
  xcrun devicectl list devices --quiet --json-output "$devices_json" >/dev/null
  udid="$(python3 - "$devices_json" <<'PY'
import json, sys
devices = json.load(open(sys.argv[1]))["result"]["devices"]
for d in devices:
    hw, conn = d.get("hardwareProperties", {}), d.get("connectionProperties", {})
    if (hw.get("platform") == "iOS" and hw.get("reality") == "physical"
            and conn.get("pairingState") == "paired"
            and conn.get("tunnelState") != "unavailable"):
        print(hw["udid"])
        break
PY
)"
  rm -f "$devices_json"
fi
if [ -z "$udid" ]; then
  echo "No reachable iPhone. Plug it into this Mac, unlock it and tap Trust, then run again." >&2
  exit 1
fi

# Keep the Mac awake for as long as this script runs.
caffeinate -i -w $$ &

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
newest=""

# pull: copies the app's Documents folder to $work/docs and sets $newest to the latest log.
pull() {
  rm -rf "$work/docs"
  mkdir -p "$work/docs"
  if ! xcrun devicectl device copy from --device "$udid" --domain-type appDataContainer \
      --domain-identifier "$bundle" --source Documents --destination "$work/docs" --quiet >/dev/null 2>&1; then
    return 1
  fi
  newest="$(find "$work/docs" -name 'probe*.json' | sort | tail -1)"
}

# state: "done", "background", "other" (not this launch's log) or "running <what> <time>".
state() {
  python3 - "$newest" "$steps" <<'PY'
import json, sys
try:
    events = json.load(open(sys.argv[1]))["events"]
except Exception:
    print("running")
    sys.exit()
names = [e["event"] for e in events]
launch = next((e for e in events if e["event"] == "launch"), {})
if launch.get("autorun") != sys.argv[2]:
    print("other")
elif "autorun_done" in names:
    print("done")
elif "app_background" in names:
    print("background")
else:
    last = events[-1]
    print("running", (last.get("label") or last["event"]).replace(" ", "_"), last.get("time", "")[11:19])
PY
}

running() {
  xcrun devicectl device info processes --device "$udid" 2>/dev/null | grep -q "/$app.app/"
}

before=""
if pull && [ -n "$newest" ]; then
  before="$(basename "$newest")"
fi

if ! xcrun devicectl device process launch --device "$udid" --terminate-existing "$bundle" \
    -- -autorun "$steps" >/dev/null; then
  echo "The app could not be started. Unlock the iPhone (and install with scripts/install-probe.sh) and run again." >&2
  exit 1
fi
echo "Started '$steps' in $bundle at $(date +%T). Longest wait: $((limit / 60)) min. Leave the phone alone."

start="$(date +%s)"
status=timeout
gone=0
while [ $(( $(date +%s) - start )) -lt "$limit" ]; do
  sleep 15
  if pull && [ -n "$newest" ] && [ "$(basename "$newest")" != "$before" ]; then
    read -r st what when <<< "$(state)" || true
    if [ "$st" = "done" ] || [ "$st" = "background" ]; then
      status="$st"
      break
    fi
    if [ "$st" = "running" ]; then
      echo "  $(date +%T)  ${what:-starting} (log time ${when:--})"
    fi
  fi
  if running; then
    gone=0
  else
    gone=$((gone + 1))
    if [ "$gone" -ge 2 ]; then
      status=gone
      break
    fi
  fi
done

if [ "$status" = "gone" ] && [ "$has_memory" = 1 ]; then
  # The app is no longer running: the system may have stopped it during the memory test. The
  # next launch writes what the last test reached into its log.
  xcrun devicectl device process launch --device "$udid" --terminate-existing "$bundle" \
    -- -autorun idle >/dev/null 2>&1 || true
  sleep 8
fi
pull || true

model="unknown"
if [ -n "$newest" ]; then
  model="$(python3 - "$newest" <<'PY'
import json, sys
events = json.load(open(sys.argv[1]))["events"]
print(next((e["model"] for e in events if e["event"] == "launch"), "unknown").lower())
PY
)"
fi
dest="Probe/results/$(date +%Y%m%d)-$model/$sub"
mkdir -p "$dest"
copied=()
for f in "$work/docs"/probe*.json; do
  if [ -f "$f" ] && [ "$(basename "$f")" \> "$before" ]; then
    cp "$f" "$dest/"
    copied+=("$dest/$(basename "$f")")
  fi
done
if [ "$has_memory" = 1 ] && [ -f "$work/docs/memtest-last.log" ]; then
  cp "$work/docs/memtest-last.log" "$dest/"
fi

# Start the app plainly again so that it no longer holds the screen on.
xcrun devicectl device process launch --device "$udid" --terminate-existing "$bundle" >/dev/null 2>&1 || true

echo
if [ "${#copied[@]}" -gt 0 ]; then
  python3 Probe/summarize.py "${copied[@]}"
  echo "Logs: $dest"
else
  echo "No new log could be copied from the phone (locked, or the app is not installed)."
fi
case "$status" in
  done) echo "All steps finished." ;;
  background) echo "NOT VALID: the app left the foreground during the run. Run again and leave the phone alone." ;;
  gone) echo "The app stopped before the steps finished (for a memory test: the system may have stopped it; see above)." ;;
  timeout) echo "The steps did not finish within $((limit / 60)) min. The log so far is above." ;;
esac
[ "$status" = "done" ]
