#!/usr/bin/env python3
"""Minimal local HTTP file bridge for Colab/Kaggle LoRA training over cloudflared."""

import argparse
import http.server
import os
import pathlib
import shutil
import socketserver
import sys

ALLOWED_FILES: dict[str, pathlib.Path] = {
    "config.py": pathlib.Path("/home/flashback/FlashInference/poc_v3/config.py"),
    "model_v2.py": pathlib.Path("/home/flashback/FlashInference/poc_v3/model_v2.py"),
    "train_lora_t4.py": pathlib.Path("/home/flashback/FlashInference/poc_v3/train_lora_t4.py"),
    "agentic_sft_2048.npz": pathlib.Path("/var/tmp/flashlm_local/agentic_sft_2048.npz"),
    "base_1b5_bf16.pt": pathlib.Path("/var/tmp/flashlm_local/base_1b5_bf16.pt"),
    "lora_resume.pt": pathlib.Path("/var/tmp/flashlm_local/lora_resume.pt"),
}


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def make_handler(token: str, upload_dst: pathlib.Path):
    prefix = f"/{token}/"

    class BridgeHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _auth_name(self) -> str | None:
            path = self.path.split("?", 1)[0]
            if not path.startswith(prefix):
                return None
            return path[len(prefix) :]

        def do_HEAD(self) -> None:
            name = self._auth_name()
            if name not in ALLOWED_FILES or not ALLOWED_FILES[name].exists():
                self.send_error(404)
                return
            size = ALLOWED_FILES[name].stat().st_size
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(size))
            self.end_headers()

        def do_GET(self) -> None:
            name = self._auth_name()
            if name == "health":
                body = b"ok\n"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if name not in ALLOWED_FILES or not ALLOWED_FILES[name].exists():
                self.send_error(404)
                return
            fpath = ALLOWED_FILES[name]
            size = fpath.stat().st_size
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(size))
            self.end_headers()
            with open(fpath, "rb") as fh:
                shutil.copyfileobj(fh, self.wfile, length=4 * 1024 * 1024)

        def do_POST(self) -> None:
            name = self._auth_name()
            if name not in ("upload_lora", "upload_ckpt"):
                self.send_error(404)
                return
            clen = int(self.headers.get("Content-Length", "0"))
            if clen <= 0 or clen > 1024 * 1024 * 1024:
                self.send_error(400, "Invalid Content-Length")
                return
            tmp = upload_dst.with_suffix(".tmp")
            upload_dst.parent.mkdir(parents=True, exist_ok=True)
            rem = clen
            with open(tmp, "wb") as out:
                while rem > 0:
                    chunk = self.rfile.read(min(rem, 4 * 1024 * 1024))
                    if not chunk:
                        break
                    out.write(chunk)
                    rem -= len(chunk)
            if rem != 0:
                self.send_error(400, "Truncated upload")
                return
            os.replace(tmp, upload_dst)
            msg = f"saved {upload_dst} ({upload_dst.stat().st_size} bytes)\n".encode()
            print(f"[BRIDGE] received {upload_dst} ({upload_dst.stat().st_size} bytes)", flush=True)
            self.send_response(200)
            self.send_header("Content-Length", str(len(msg)))
            self.end_headers()
            self.wfile.write(msg)

        def log_message(self, fmt: str, *args) -> None:
            sys.stderr.write(f"[BRIDGE] {self.address_string()} - {fmt % args}\n")
            sys.stderr.flush()

    return BridgeHandler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--token", type=str, required=True)
    ap.add_argument("--upload-dst", type=pathlib.Path, default=pathlib.Path("/var/tmp/flashlm_local/lora_final.pt"))
    args = ap.parse_args()

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args.token, args.upload_dst))
    print(f"[BRIDGE] listening on http://127.0.0.1:{args.port}/{args.token}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
