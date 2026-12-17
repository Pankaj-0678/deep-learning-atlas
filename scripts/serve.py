"""Local preview of the static export with deterministic browser MIME types."""
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys

EXPORT = Path(__file__).resolve().parents[1] / "out"


class PreviewServer(ThreadingHTTPServer):
    # Several browser pages can request their chunks and fonts simultaneously.
    request_queue_size = 64


class StaticHandler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js":"text/javascript",
                      ".mjs":"text/javascript", ".wasm":"application/wasm",
                      ".css":"text/css", ".ipynb":"application/octet-stream"}
    def __init__(self,*args,**kwargs):
        super().__init__(*args, directory=str(EXPORT),**kwargs)

    def log_request(self, code="-", size="-"):
        if str(code).startswith(("4","5")):
            super().log_request(code,size)

    def handle(self):
        try:
            super().handle()
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            pass

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv)>1 else 4173
    print(f"Deep Learning Atlas at http://127.0.0.1:{port}/", flush=True)
    PreviewServer(("127.0.0.1",port),StaticHandler).serve_forever()
