"""Offline package integrity + size inventory (does not claim Core ML runtime parity)."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", type=Path)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    provenance = json.loads((args.models / "community_provenance.json").read_text())
    for entry in provenance["files"]:
        path = args.models / entry["path"]
        assert path.stat().st_size == entry["bytes"], path
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], path
    result = {"source": provenance["repo"], "revision": provenance["revision"], "integrity": "passed", "runtime_parity": "not tested", "packages": []}
    for package in sorted(args.models.glob("EdgeTAMVideo*.mlpackage")):
        manifest = json.loads((package / "Manifest.json").read_text())
        assert manifest["rootModelIdentifier"] in manifest["itemInfoEntries"]
        for entry in manifest["itemInfoEntries"].values():
            assert (package / "Data" / entry["path"]).exists(), entry
        assert (package / "LICENSE").is_file() and (package / "NOTICE").is_file()
        result["packages"].append({"name": package.name, "bytes": sum(p.stat().st_size for p in package.rglob("*") if p.is_file())})
    assert len(result["packages"]) == 4
    text = json.dumps(result, indent=2) + "\n"
    print(text)
    if args.output:
        args.output.write_text(text)


if __name__ == "__main__":
    main()
