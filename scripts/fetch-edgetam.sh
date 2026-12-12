#!/bin/bash
# Fetches the four EdgeTAM video Core ML packages for SF Probe from their public source at a
# pinned revision, checks every file's SHA-256, and packs each package as one stored ZIP
# (<name>.mlpackage.zip), the single-file form the probe app accepts in Documents/models
# (Probe/README.md). Needs curl, shasum and zip only (all on macOS).
#
#   scripts/fetch-edgetam.sh [out-dir]     # default: probe-models/ (ignored by git)
#
# Source: https://huggingface.co/AhmadYarAI/EdgeTAM-CoreML-Video (ungated, Apache-2.0),
# revision 6bfdd4765e42508c7707566fff52e65add8b8e3a, the same files and hashes as
# server/scripts/edgetam/fetch_community.py recorded (community_provenance.json).
set -euo pipefail
cd "$(dirname "$0")/.."

out="${1:-probe-models}"
repo="AhmadYarAI/EdgeTAM-CoreML-Video"
rev="6bfdd4765e42508c7707566fff52e65add8b8e3a"
base="https://huggingface.co/$repo/resolve/$rev"

# sha256  bytes  path (in the repository)
files="
c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4 11357 LICENSE
721f0e357be336a9caaa3f90ce0cf81c4b02ed8afb3b3e582187455541468cb5 716 NOTICE
3f2ae60d50317272cddcd2f0332822d41feafa675f2ff8b785000248ca05c571 206807 models/EdgeTAMVideoImageEncoder.mlpackage/Data/com.apple.CoreML/model.mlmodel
f7ada643c1a6e6620c0aeb4721c7b9359f2bee46c3ef9b96aebae91e86c15d23 9818944 models/EdgeTAMVideoImageEncoder.mlpackage/Data/com.apple.CoreML/weights/weight.bin
cdddef0d344d201c580392f3721c606c7a777267d281c7a6775bacffcfc9d680 617 models/EdgeTAMVideoImageEncoder.mlpackage/Manifest.json
9f3d8a15689bb26aa66f1df60f945e64c405dea8c50fc178ebfe8a6fd062119d 118000 models/EdgeTAMVideoInitializer.mlpackage/Data/com.apple.CoreML/model.mlmodel
43a41f814b013eef963ecc20db7f42015496ad4cf8ebeb13986c4a2e53350345 12983104 models/EdgeTAMVideoInitializer.mlpackage/Data/com.apple.CoreML/weights/weight.bin
fb5bab877951c4adf5c231edae0b62d8be5d75ba7219555db45aa071cb4c91f7 617 models/EdgeTAMVideoInitializer.mlpackage/Manifest.json
b563553e5148ba8eb75012ea807a18ea809e1399108efd7834fe57f2fb0130dd 99581 models/EdgeTAMVideoMemoryEncoder.mlpackage/Data/com.apple.CoreML/model.mlmodel
c8a7cda81c1cd0c4fafc94fd14d755d306fa50750dd8d022f974239601dc6f1d 3890432 models/EdgeTAMVideoMemoryEncoder.mlpackage/Data/com.apple.CoreML/weights/weight.bin
c61f3a11f60fedc7d40b843b9993fbec23458073e398401240fc7612b5c555e5 617 models/EdgeTAMVideoMemoryEncoder.mlpackage/Manifest.json
2818760b9a5e08a9a551dfd077384001d50311f59c09b199d49045e613491671 281206 models/EdgeTAMVideoPropagator.mlpackage/Data/com.apple.CoreML/model.mlmodel
02d87590e86910e597a8e26713dc32fc4e3a063bbb054f85b2220600f9d38a71 27328768 models/EdgeTAMVideoPropagator.mlpackage/Data/com.apple.CoreML/weights/weight.bin
1d6038954a84dceaa571a4a7444ab3aa85a58dfbd66dd2e841c910105977b23e 617 models/EdgeTAMVideoPropagator.mlpackage/Manifest.json
"
names="EdgeTAMVideoImageEncoder EdgeTAMVideoInitializer EdgeTAMVideoMemoryEncoder EdgeTAMVideoPropagator"

mkdir -p "$out/src"
echo "Fetching EdgeTAM ($repo @ ${rev:0:7}) into $out"
while read -r sha bytes path; do
  [ -z "${sha:-}" ] && continue
  dest="$out/src/${path#models/}"
  if [ -f "$dest" ] && [ "$(shasum -a 256 "$dest" | cut -d' ' -f1)" = "$sha" ]; then
    continue
  fi
  mkdir -p "$(dirname "$dest")"
  curl -fsSL --retry 3 --retry-delay 5 -o "$dest.part" "$base/$path"
  got="$(shasum -a 256 "$dest.part" | cut -d' ' -f1)"
  size="$(wc -c < "$dest.part" | tr -d ' ')"
  if [ "$got" != "$sha" ] || [ "$size" != "$bytes" ]; then
    echo "MISMATCH: $path: sha256 $got ($size bytes), expected $sha ($bytes bytes)" >&2
    rm -f "$dest.part"
    exit 1
  fi
  mv "$dest.part" "$dest"
  echo "  ok $path ($bytes bytes)"
done <<< "$files"

# Keep the Apache-2.0 attribution with each package, as fetch_community.py does.
for n in $names; do
  cp "$out/src/LICENSE" "$out/src/NOTICE" "$out/src/$n.mlpackage/"
done

# One stored ZIP per package (no compression, no directory entries, no extra attributes).
for n in $names; do
  rm -f "$out/$n.mlpackage.zip"
  (cd "$out/src" && zip -q -0 -r -X -D "../$n.mlpackage.zip" "$n.mlpackage")
  echo "  packed $out/$n.mlpackage.zip ($(wc -c < "$out/$n.mlpackage.zip" | tr -d ' ') bytes)"
done
cat > "$out/PROVENANCE.txt" <<EOF
EdgeTAM video Core ML packages for SF Probe
source: https://huggingface.co/$repo
revision: $rev
licence: Apache-2.0 (LICENSE and NOTICE inside each package)
fetched: $(date -u +%Y-%m-%dT%H:%M:%SZ) by scripts/fetch-edgetam.sh, SHA-256 of every file checked
EOF
echo "Done. Push to the phone with: scripts/run-probe.sh --models $out/*.mlpackage.zip <steps>"
