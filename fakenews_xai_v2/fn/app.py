"""Local web UI (no extra dependencies):  python app.py   ->  http://localhost:8000"""
import json, pickle, os, sys, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
if not os.path.exists("outputs/model.pkl"):
    sys.exit("outputs/model.pkl not found. Run:  python train.py")
DET = pickle.load(open("outputs/model.pkl", "rb"))
METRICS = json.load(open("outputs/metrics.json"))
PATTERNS = pd.read_csv("outputs/discovered_patterns.csv").fillna("").to_dict("records")
PAGE = open("ui.html", encoding="utf-8").read()

class H(BaseHTTPRequestHandler):
    def _send(self, body, ctype="application/json", code=200):
        b = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code); self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == "/": self._send(PAGE, "text/html")
        elif self.path == "/api/metrics": self._send(json.dumps(METRICS))
        elif self.path == "/api/patterns": self._send(json.dumps(PATTERNS))
        else: self._send("{}", code=404)
    def do_POST(self):
        if self.path != "/api/analyze": return self._send("{}", code=404)
        try:
            d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text = (d.get("text") or "").strip()
            if len(text) < 15: return self._send(json.dumps({"error": "Please enter at least a sentence of text."}), code=400)
            r = DET.explain((d.get("title") or "").strip(), text[:6000]); r.pop("html", None)
            self._send(json.dumps(r))
        except Exception as e:
            self._send(json.dumps({"error": str(e)}), code=500)
    def log_message(self, *a): pass

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print(f"Open http://localhost:{port}   (Ctrl+C to stop)")
    try: webbrowser.open(f"http://localhost:{port}")
    except Exception: pass
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
