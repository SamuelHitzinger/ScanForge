"""End-to-end test through the HTTP API, exactly like the web app (pair -> create -> chunked upload
with per-chunk SHA-256 -> start -> review gate -> confirm -> result -> downloads).

    python benchmarks/api_e2e.py <base_url> <token> <images_dir> "<prompt>" [max_images]
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import httpx

CHUNK = 8 * 1024 * 1024


def main(base: str, token: str, images: Path, prompt: str, limit: int = 0) -> None:
    c = httpx.Client(base_url=base, timeout=120, verify=True)
    r = c.post("/api/pair", json={"token": token})
    r.raise_for_status()
    files = sorted(p for p in images.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".heic"))
    if limit:
        files = files[:: max(1, len(files) // limit)][:limit]
    job = c.post("/api/jobs", json={"name": f"e2e {prompt}", "input_type": "photos", "prompt": prompt,
                                    "auto_confirm": False}).json()
    jid = job["id"]
    print("job", jid, "uploading", len(files), "files")
    for f in files:
        data = f.read_bytes()
        fp = hashlib.sha256(data[: 1 << 20] + data[-(1 << 20):] + f"|{len(data)}".encode()).hexdigest()
        reg = c.post(f"/api/jobs/{jid}/files", json={"name": f.name, "size": len(data), "fingerprint": fp}).json()
        off = reg["received"]
        while off < len(data):
            chunk = data[off: off + CHUNK]
            r = c.put(f"/api/jobs/{jid}/files/{reg['file_id']}", params={"offset": off}, content=chunk,
                      headers={"X-Chunk-SHA256": hashlib.sha256(chunk).hexdigest()})
            r.raise_for_status()
            off = r.json()["received"]
        c.post(f"/api/jobs/{jid}/files/{reg['file_id']}/complete").raise_for_status()
    c.post(f"/api/jobs/{jid}/start").raise_for_status()
    t0 = time.time()
    last = None
    while True:
        j = c.get(f"/api/jobs/{jid}").json()
        line = f"{j['status']} {j['progress'] * 100:.0f}% {j['stage_text']}"
        if line != last:
            print(f"[{time.time() - t0:6.0f}s] {line}", flush=True)
            last = line
        if j["status"] == "review":
            kf = j["keyframes"]
            print("review:", kf["status"], [(k["name"], round(k["score"], 2), round(k["coverage"], 3)) for k in kf["keyframes"]])
            for k in kf["keyframes"][:2]:
                assert c.get(f"/api/jobs/{jid}/review/{k['review']}").status_code == 200
            c.post(f"/api/jobs/{jid}/review", json={"action": "confirm"}).raise_for_status()
        if j["status"] in ("done", "failed", "cancelled"):
            break
        time.sleep(3)
    print(json.dumps({k: j.get(k) for k in ("status", "error", "warnings", "timings", "scale", "result")}, indent=1))
    if j["status"] == "done":
        for name in j["result"]["files"]:
            r = c.get(f"/api/jobs/{jid}/output/{name}", params={"download": 1})
            print(f"  {name}: {r.status_code} {len(r.content)} bytes")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 0)
