#!/bin/bash
# Builds the SF Probe test apps (Probe/README.md) on this Mac and installs them on the connected
# iPhone next to ScanForge (own bundle ids: com.scanforge.probe, com.scanforge.probe.big).
#
#   scripts/install-probe.sh             # pull the current branch, build, install, launch
#   scripts/install-probe.sh --no-pull   # build the checkout exactly as it is
#
# Needs the same as scripts/install-phone.sh: Xcode signed in to the developer account, the
# iPhone paired, unlocked and in Developer Mode. SCANFORGE_DEVICE=<UDID> picks a phone.
# "SF Probe Big" carries the increased-memory-limit entitlement; if it cannot be signed, the
# plain "SF Probe" is still installed and the script says so.
set -euo pipefail
cd "$(dirname "$0")/.."

pull=1
case "${1:-}" in
  --no-pull) pull=0 ;;
  "") ;;
  *) echo "usage: $0 [--no-pull]" >&2; exit 2 ;;
esac

if [ "$pull" = 1 ]; then
  git pull --ff-only
fi
echo "Building $(git rev-parse --short HEAD) ($(git log -1 --format=%s))"

command -v xcodegen >/dev/null || brew install xcodegen
xcodegen generate --quiet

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
echo "Device: $udid"

# build_install <scheme>: Release build signed for the phone, install, launch.
build_install() {
  local scheme="$1"
  xcodebuild -project ScanForge.xcodeproj -scheme "$scheme" -configuration Release \
    -destination "id=$udid" -allowProvisioningUpdates -derivedDataPath build \
    CURRENT_PROJECT_VERSION="$(git rev-list --count HEAD)" \
    -quiet build || return 1
  local app="build/Build/Products/Release-iphoneos/$scheme.app"
  local bundle_id
  bundle_id="$(/usr/libexec/PlistBuddy -c "Print CFBundleIdentifier" "$app/Info.plist")"
  xcrun devicectl device install app --device "$udid" "$app" || return 1
  if xcrun devicectl device process launch --terminate-existing --device "$udid" "$bundle_id" >/dev/null; then
    echo "Installed and launched $bundle_id."
  else
    echo "Installed $bundle_id. Launch failed (phone locked?): unlock it and open the app."
  fi
}

build_install ScanForgeProbe

if build_install ScanForgeProbeBig; then
  echo "Both probes installed: 'SF Probe' and 'SF Probe Big' (increased-memory-limit entitlement)."
else
  echo "WARNING: 'SF Probe Big' could not be built, signed or installed (see the errors above)." >&2
  echo "The likely cause is the increased-memory-limit entitlement: enable 'Increased Memory Limit'" >&2
  echo "for the App ID com.scanforge.probe.big at developer.apple.com (Certificates, Identifiers &" >&2
  echo "Profiles), then run this script again. The plain 'SF Probe' is installed." >&2
fi
