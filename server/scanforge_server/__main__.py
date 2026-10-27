"""Start the ScanForge server:  python -m scanforge_server"""
import uvicorn

from .config import settings


def main() -> None:
    token = settings.token()
    print("ScanForge server")
    print(f"  local:   http://{settings.host}:{settings.port}")
    print(f"  pairing code: {token}")
    print("  open https://<this-pc>.<tailnet>.ts.net/#pair=<pairing code> on your phone once")
    uvicorn.run("scanforge_server.app:app", host=settings.host, port=settings.port, log_level="warning",
                proxy_headers=True, forwarded_allow_ips="127.0.0.1")


if __name__ == "__main__":
    main()
