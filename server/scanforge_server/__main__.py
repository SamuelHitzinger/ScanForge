"""Start the ScanForge server:  python -m scanforge_server"""
import os

import uvicorn

from .config import settings


def main() -> None:
    token = settings.token()  # created on first start
    public = os.environ.get("SCANFORGE_PUBLIC_URL", "").rstrip("/")
    print("ScanForge server")
    print(f"  local:        http://{settings.host}:{settings.port}")
    if public:
        print(f"  pairing link: {public}/#pair={token}")
        print("  Open the pairing link once on your iPhone (Tailscale on), then Add to Home Screen.")
    else:
        print(f"  pairing code: {token}")
        print("  Start via scripts\\start-server.ps1 to publish it on your tailnet and get the full link.")
    uvicorn.run("scanforge_server.app:app", host=settings.host, port=settings.port, log_level="warning",
                proxy_headers=True, forwarded_allow_ips="127.0.0.1")


if __name__ == "__main__":
    main()
