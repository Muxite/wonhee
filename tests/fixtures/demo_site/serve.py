"""Test site for wonhee demo: static files plus a deliberately slow search API (1.5 s), so a recording has a
real stall to hide."""
import functools
import http.server
import json
import pathlib
import sys
import time
import urllib.parse

ROOT = pathlib.Path(__file__).parent
ITEMS = [("Radiohead", "Scotiabank Arena, Toronto"), ("Radiohead (late show)", "Massey Hall, Toronto"),
         ("Thom Yorke solo", "Danforth Music Hall"), ("The Smile", "History, Toronto")]


class H(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/api/search":
            time.sleep(float(self.server.delay))
            body = json.dumps([{"title": t, "where": w} for t, w in ITEMS]).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def log_message(self, *a):
        pass


def serve(port=0, delay=1.5):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(H, directory=str(ROOT)))
    srv.delay = delay
    return srv


if __name__ == "__main__":
    s = serve(int(sys.argv[1]) if len(sys.argv) > 1 else 8765)
    print(f"http://127.0.0.1:{s.server_address[1]}/", flush=True)
    s.serve_forever()
