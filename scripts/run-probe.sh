#!/bin/bash
# Starts tests of an installed SF Probe app from this Mac, waits for them, copies the log and
# the run's result files into Probe/results/ and prints what they measured (Probe/README.md).
#
#   scripts/run-probe.sh memory                       # "SF Probe": memory test, under a minute
#   scripts/run-probe.sh burst,sustained              # GPU tests, about 22 minutes
#   scripts/run-probe.sh --big memory                 # the same in "SF Probe Big"
#   scripts/run-probe.sh --models a.mlpackage.zip --models b.mlpackage.zip edgetam   # one path per --models
#   scripts/run-probe.sh --models m.mlpackage.zip --data tensors/ "models:names=m:units=gpu+all,sleep:s=60"
#
# Steps are separated by commas; a step takes arguments as name:key=value:key=value (lists
# joined with +). Every step takes limit=<seconds>. Known steps: memory, burst, sustained,
# idle, sleep, fail, models, edgetam, replay.
#
# --models PATH (repeatable): a .mlpackage.zip / .zip / .mlmodel file, or an .mlpackage or
#   .mlmodelc folder (packed here as one stored ZIP), copied to the app's Documents/models/.
# --data PATH (repeatable): a file, copied to Documents/data/, or a folder, packed as
#   <folder>.zip and unpacked by the app into Documents/data/<folder>/.
# --runid ID: names the run (default: date-time-random); written into every log event.
# --no-launch-first: skip the plain launch that makes the app create its folders before a push.
# --stay-awake: leave the app holding the screen on when the run is over, so the phone does not
#   lock before the next run. The screen then stays on until the app is closed on the phone or
#   started without this option.
#
# The iPhone has to be unlocked when this starts and must then be left alone: a step that
# leaves the foreground is not valid. The Mac is kept awake while the script waits.
# SCANFORGE_DEVICE=<UDID> picks a phone.
set -euo pipefail
cd "$(dirname "$0")/.."

bundle=com.scanforge.probe
app=ScanForgeProbe
sub=probe
tag=probe
models=()
datas=()
runid=""
launch_first=1
stay_awake=0
while [ $# -gt 0 ]; do
  case "$1" in
    --big) bundle=com.scanforge.probe.big; app=ScanForgeProbeBig; sub=probe-big; tag=probe-big; shift ;;
    --models) [ $# -ge 2 ] || { echo "--models needs a path" >&2; exit 2; }; models+=("$2"); shift 2 ;;
    --data) [ $# -ge 2 ] || { echo "--data needs a path" >&2; exit 2; }; datas+=("$2"); shift 2 ;;
    --runid) [ $# -ge 2 ] || { echo "--runid needs a value" >&2; exit 2; }; runid="$2"; shift 2 ;;
    --no-launch-first) launch_first=0; shift ;;
    --stay-awake) stay_awake=1; shift ;;
    -*) echo "unknown option: $1" >&2; exit 2 ;;
    *) break ;;
  esac
done
steps="${1:-}"
if [ -z "$steps" ] || [ $# -ne 1 ]; then
  sed -n '2,27p' "$0" >&2
  exit 2
fi
if [ -z "$runid" ]; then
  runid="$(date +%Y%m%d-%H%M%S)-$(printf '%04x' $((RANDOM)))"
fi
case "$runid" in
  *[!A-Za-z0-9_-]*) echo "run id may only hold letters, digits, - and _: $runid" >&2; exit 2 ;;
esac

# arg <step> <key> <default>: the step's argument value (the last one given), or the default.
arg() {
  local rest="" v
  case "$1" in *:*) rest="${1#*:}" ;; esac
  v="$(printf '%s\n' "$rest" | tr ':' '\n' | sed -n "s/^$2=//p" | tail -1)"
  if [ -z "$v" ] && printf '%s\n' "$rest" | tr ':' '\n' | grep -qx "$2"; then v=1; fi
  printf '%s' "${v:-$3}"
}
count() { printf '%s\n' "$1" | tr '+' '\n' | grep -c . || true; }
isoff() { case "$(printf '%s' "$1" | tr 'A-Z' 'a-z')" in 0|no|false|off) return 0 ;; *) return 1 ;; esac; }
int() { local v="${1%%.*}"; printf '%s' "${v:-0}"; }

# step_limit <step>: the app's time limit for the step in seconds (Probe/Core, ProbeApp.swift).
step_limit() {
  local s="$1" name lim u secs t
  name="$(printf '%s' "${s%%:*}" | tr 'A-Z' 'a-z')"
  lim="$(arg "$s" limit "")"
  if [ -n "$lim" ]; then int "$lim"; return; fi
  case "$name" in
    memory|burst) echo 300 ;;
    sustained) echo 1500 ;;
    idle|fail) echo 10 ;;
    sleep) echo $(( $(int "$(arg "$s" s 60)") + 10 )) ;;
    models)
      local n; n="$(count "$(arg "$s" names "")")"; u="$(count "$(arg "$s" units gpu)")"
      [ "$n" -lt 1 ] && n=1; [ "$u" -lt 1 ] && u=1
      echo $(( 120 + n * u * 90 )) ;;
    edgetam)
      local mixes; mixes="$(count "$(arg "$s" mix "")")"
      u="$(count "$(arg "$s" units gpu+all+ane)")"; [ "$u" -lt 1 ] && u=1
      secs="$(int "$(arg "$s" seconds 60)")"
      if [ "$mixes" -gt 0 ] && [ -z "$(arg "$s" units "")" ]; then echo $(( 120 + mixes * (80 + secs) )); return; fi
      t=$(( 120 + 200 * u + mixes * (80 + secs) ))
      isoff "$(arg "$s" floor 1)" || t=$(( t + 90 ))
      isoff "$(arg "$s" sustained 1)" || t=$(( t + 2 * (secs + 40) ))
      echo "$t" ;;
    replay)
      # 120 + 60 per setting + 1 s per sample and setting; samples counted in the --data folder of that name.
      local d n=0 want; want="$(arg "$s" data "")"
      u="$(count "$(arg "$s" units gpu)")"; [ "$u" -lt 1 ] && u=1
      for d in ${datas[@]+"${datas[@]}"}; do
        if [ "$(basename "$d")" = "$want" ] && [ -f "$d/manifest.json" ]; then
          n="$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["samples"]))' "$d/manifest.json")"
        fi
      done
      [ "$n" -gt 0 ] || { echo "replay: no --data folder named '$want' with a manifest.json; limit without samples" >&2; }
      echo $(( 120 + 60 * u + n * u )) ;;
    *) echo "unknown step: $name (known: memory, burst, sustained, idle, sleep, fail, models, edgetam, replay)" >&2; return 1 ;;
  esac
}

# Longest wait: each step's limit plus the runner's 60 s grace and 2 s pause, plus a margin.
limit=90
has_memory=0
IFS=',' read -ra step_list <<< "$steps"
for s in "${step_list[@]}"; do
  s="$(printf '%s' "$s" | sed 's/^ *//; s/ *$//')"
  [ -z "$s" ] && continue
  l="$(step_limit "$s")" || exit 2
  limit=$((limit + l + 62))
  case "$s" in memory|memory:*) has_memory=1 ;; esac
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
container=(--device "$udid" --domain-type appDataContainer --domain-identifier "$bundle")

# push <local file> <path in the container>: copies one file; tries again as user "mobile".
push() {
  local err="$work/push.err"
  if xcrun devicectl device copy to "${container[@]}" --source "$1" --destination "$2" >/dev/null 2>"$err"; then
    return 0
  fi
  if xcrun devicectl device copy to "${container[@]}" --user mobile --source "$1" --destination "$2" >/dev/null 2>>"$err"; then
    return 0
  fi
  echo "    devicectl said:" >&2
  sed 's/^/      /' "$err" >&2
  return 1
}

# pack <folder> <zip>: one stored ZIP of the folder (the folder's name as the top level).
pack() {
  local parent base
  parent="$(cd "$(dirname "$1")" && pwd)"; base="$(basename "$1")"
  rm -f "$2"
  (cd "$parent" && zip -q -0 -r -X -D "$2" "$base" -x '*.DS_Store')
}

if [ "${#models[@]}" -gt 0 ] || [ "${#datas[@]}" -gt 0 ]; then
  if [ "$launch_first" = 1 ]; then
    # The app creates Documents/models, data and out when it starts.
    xcrun devicectl device process launch --device "$udid" --terminate-existing "$bundle" >/dev/null 2>&1 \
      || echo "  (plain launch before the copy failed; copying anyway)"
    sleep 4
  fi
  failed=0
  echo "Copying to the app's Documents ($bundle):"
  for m in ${models[@]+"${models[@]}"}; do
    m="${m%/}"
    if [ -d "$m" ]; then
      case "$m" in
        *.mlpackage|*.mlmodelc) z="$work/$(basename "$m").zip"; pack "$m" "$z" ;;
        *) echo "  SKIP $m: a model folder must be an .mlpackage or .mlmodelc" >&2; failed=1; continue ;;
      esac
    elif [ -f "$m" ]; then
      z="$m"
    else
      echo "  SKIP $m: not found" >&2; failed=1; continue
    fi
    # An .mlmodelc folder goes as <name>.mlmodelc.zip; the app looks for <name>.zip too.
    dest="Documents/models/$(basename "$z")"
    case "$z" in *.mlmodelc.zip) dest="Documents/models/$(basename "$z" .mlmodelc.zip).zip" ;; esac
    size="$(wc -c < "$z" | tr -d ' ')"
    if push "$z" "$dest"; then echo "  ok   $m -> $dest ($size bytes)"; else echo "  FAIL $m -> $dest" >&2; failed=1; fi
  done
  for d in ${datas[@]+"${datas[@]}"}; do
    d="${d%/}"
    if [ -d "$d" ]; then
      z="$work/$(basename "$d").zip"; pack "$d" "$z"
    elif [ -f "$d" ]; then
      z="$d"
    else
      echo "  SKIP $d: not found" >&2; failed=1; continue
    fi
    dest="Documents/data/$(basename "$z")"
    size="$(wc -c < "$z" | tr -d ' ')"
    if push "$z" "$dest"; then echo "  ok   $d -> $dest ($size bytes)"; else echo "  FAIL $d -> $dest" >&2; failed=1; fi
  done
  # Check by listing the container (this devicectl command is untested here; the run's
  # model_prepare events say in any case what the app found).
  for folder in Documents/models Documents/data; do
    if xcrun devicectl device info files "${container[@]}" --subdirectory "$folder" > "$work/list.txt" 2>&1; then
      echo "  On the phone, $folder:"
      sed 's/^/    /' "$work/list.txt" | head -40
    else
      echo "  (could not list $folder on the phone: $(head -1 "$work/list.txt"))"
    fi
  done
  if [ "$failed" = 1 ]; then
    echo "Some files were not copied (see above). Stopping before the run." >&2
    exit 1
  fi
fi

log_name="$tag-$runid.json"
log_local="$work/poll/$log_name"

# pull_log: copies this run's log (one file) to $log_local.
pull_log() {
  rm -rf "$work/poll"
  mkdir -p "$work/poll"
  xcrun devicectl device copy from "${container[@]}" --source "Documents/$log_name" \
    --destination "$work/poll/$log_name" --quiet >/dev/null 2>&1 || return 1
  # Whether --destination names the file or a folder for it is not documented: accept both.
  if [ -d "$work/poll/$log_name" ]; then
    local f; f="$(find "$work/poll/$log_name" -name "$log_name" -type f | head -1)"
    [ -n "$f" ] || return 1
    mv "$f" "$work/poll/log.tmp" && rm -rf "$work/poll/$log_name" && mv "$work/poll/log.tmp" "$log_local"
  fi
  [ -f "$log_local" ]
}

# state: "done", "background", "other" or "running <what> <time>".
state() {
  python3 - "$log_local" "$runid" <<'PY'
import json, sys
try:
    events = json.load(open(sys.argv[1]))["events"]
except Exception:
    print("running")
    sys.exit()
names = [e["event"] for e in events]
launch = next((e for e in events if e["event"] == "launch"), {})
if launch.get("run_id") != sys.argv[2]:
    print("other")
elif "autorun_done" in names:
    print("done")
elif "app_background" in names:
    print("background")
else:
    last = events[-1]
    what = last.get("label") or last.get("step_name") or last["event"]
    print("running", str(what).replace(" ", "_"), last.get("time", "")[11:19])
PY
}

running() {
  # Read the whole list first: with pipefail, "devicectl | grep -q" fails when grep exits on its
  # first match and devicectl gets SIGPIPE. If the list cannot be read, count the app as running.
  local procs
  procs="$(xcrun devicectl device info processes --device "$udid" 2>/dev/null)" || return 0
  grep -q "/$app.app/" <<< "$procs"
}

if ! xcrun devicectl device process launch --device "$udid" --terminate-existing "$bundle" \
    -- -autorun "$steps" -runid "$runid" >/dev/null; then
  echo "The app could not be started. Unlock the iPhone (and install with scripts/install-probe.sh) and run again." >&2
  exit 1
fi
echo "Started '$steps' in $bundle at $(date +%T), run $runid. Longest wait: $((limit / 60)) min. Leave the phone alone."

start="$(date +%s)"
status=timeout
gone=0
while [ $(( $(date +%s) - start )) -lt "$limit" ]; do
  sleep 15
  if pull_log; then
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

after_log=""
if [ "$status" = "gone" ] && [ "$has_memory" = 1 ]; then
  # The app is no longer running: the system may have stopped it during the memory test. The
  # next launch writes what the last test reached into its log.
  xcrun devicectl device process launch --device "$udid" --terminate-existing "$bundle" \
    -- -autorun idle -runid "$runid-after" >/dev/null 2>&1 || true
  sleep 8
  after_log="$tag-$runid-after.json"
fi
pull_log || true

model="unknown"
if [ -f "$log_local" ]; then
  model="$(python3 - "$log_local" <<'PY'
import json, sys
events = json.load(open(sys.argv[1]))["events"]
print(next((e["model"] for e in events if e["event"] == "launch"), "unknown").lower())
PY
)"
fi
dest="Probe/results/$(date +%Y%m%d)-$model/$sub"
mkdir -p "$dest"
copied=()
if [ -f "$log_local" ]; then
  cp "$log_local" "$dest/"
  copied+=("$dest/$log_name")
fi
# Files other than the log, once at the end.
extra() {
  xcrun devicectl device copy from "${container[@]}" --source "Documents/$1" --destination "$2" --quiet >/dev/null 2>&1
}
if [ -n "$after_log" ] && extra "$after_log" "$dest/$after_log"; then
  copied+=("$dest/$after_log")
fi
if [ "$has_memory" = 1 ]; then
  extra memtest-last.log "$dest/memtest-last.log" || true
fi
if extra "out/$runid" "$dest/out-$runid"; then
  echo "Result files: $dest/out-$runid"
  find "$dest/out-$runid" -type f | sed 's/^/  /'
fi

# Start the app plainly again so that it no longer holds the screen on. With --stay-awake the
# app from the run is left as it is: started from the Mac, it keeps the screen on after its steps.
if [ "$stay_awake" = 1 ]; then
  echo "The app is left holding the phone's screen on (--stay-awake)."
else
  xcrun devicectl device process launch --device "$udid" --terminate-existing "$bundle" >/dev/null 2>&1 || true
fi

echo
if [ "${#copied[@]}" -gt 0 ]; then
  python3 Probe/summarize.py "${copied[@]}"
  echo "Logs: $dest"
else
  echo "The log of run $runid could not be copied from the phone (locked, or the app is not installed)."
fi
case "$status" in
  done) echo "All steps finished (each step's status and validity are above)." ;;
  background) echo "NOT VALID: the app left the foreground during the run. Run again and leave the phone alone." ;;
  gone) echo "The app stopped before the steps finished (for a memory test: the system may have stopped it; see above)." ;;
  timeout) echo "The steps did not finish within $((limit / 60)) min. The log so far is above." ;;
esac
[ "$status" = "done" ]
