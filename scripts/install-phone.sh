#!/bin/bash
# Builds ScanForge on this Mac and installs it on the connected iPhone, signed with the
# Apple Developer team set in project.yml (DEVELOPMENT_TEAM).
#
#   scripts/install-phone.sh             # pull the current branch, build, install, launch
#   scripts/install-phone.sh --no-pull   # build the checkout exactly as it is
#
# Needs: Xcode signed in to the developer account (Xcode > Settings > Accounts), the iPhone
# paired with this Mac and unlocked, Developer Mode on. SCANFORGE_DEVICE=<UDID> picks a
# phone when several are paired.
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

# Pick the phone: a paired physical iOS device that is reachable now.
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

xcodebuild -project ScanForge.xcodeproj -scheme ScanForge -configuration Release \
  -destination "id=$udid" -allowProvisioningUpdates -derivedDataPath build \
  CURRENT_PROJECT_VERSION="$(git rev-list --count HEAD)" \
  -quiet build

app="build/Build/Products/Release-iphoneos/ScanForge.app"
bundle_id="$(/usr/libexec/PlistBuddy -c "Print CFBundleIdentifier" "$app/Info.plist")"
xcrun devicectl device install app --device "$udid" "$app"

if xcrun devicectl device process launch --terminate-existing --device "$udid" "$bundle_id" >/dev/null; then
  echo "Installed and launched $bundle_id."
else
  echo "Installed $bundle_id. Launch failed (phone locked?): unlock it and open ScanForge."
fi
