"""
label_grounding_web.py - same as label_grounding.py, but in a browser, so it
works over an SSH tunnel.

On the Pi:
    ~/CS687/bin/python label_grounding_web.py
On your computer:
    ssh -L 8765:localhost:8765 <user>@<pi>
    then open http://localhost:8765

Judge the reply against the PHOTO, not the detector's scene line:
    y  everything the reply says about what is in view is true in the photo
       (a reply that makes no visual claim counts as y)
    n  the photo contradicts the reply
Keys: y / n / s (skip) / b (back). Saves after every answer; backups made at start.
Listens on localhost only. Ctrl+C on the Pi to stop.
"""

import html
import mimetypes
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

from label_grounding import LOG_DIR, load, save

PORT = 8765
tables, items = load()

PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>Grounding labels</title>
<style>body{{font:16px system-ui,sans-serif;max-width:860px;margin:20px auto;padding:0 12px}}
img{{max-width:100%;max-height:520px;display:block;margin:0 auto 12px}}
td{{padding:3px 10px;vertical-align:top}} td:first-child{{color:#666}}
.bar a{{display:inline-block;padding:10px 18px;margin:4px;border:1px solid #888;border-radius:6px;
text-decoration:none;color:#000}} .y{{background:#d8f5d8}} .n{{background:#f8d8d8}}
.hint{{color:#555;font-size:14px}}</style></head><body>
<p>[{num}/{total}] {ts} &nbsp; current label: <b>{cur}</b></p>
{img}
<table><tr><td>You</td><td>{q}</td></tr><tr><td>Detector</td><td>{scene}</td></tr>
<tr><td>Robot</td><td><b>{reply}</b></td></tr></table>
<p class="bar"><a class="y" href="/answer?i={i}&v=y">y &nbsp;matches</a>
<a class="n" href="/answer?i={i}&v=n">n &nbsp;doesn't</a>
<a href="/answer?i={i}&v=">s &nbsp;skip</a><a href="/?i={prev}">b &nbsp;back</a></p>
<p class="hint">Judge the reply against the PHOTO, not the detector. y = everything it says about
the view is true (no visual claim counts as y). n = the photo contradicts it.</p>
<script>document.onkeydown=e=>{{const k={{y:'/answer?i={i}&v=y',n:'/answer?i={i}&v=n',
s:'/answer?i={i}&v=',b:'/?i={prev}'}}[e.key];if(k)location=k}}</script></body></html>"""

DONE = """<!DOCTYPE html><html><body style="font:18px system-ui;margin:40px">
<p>All done - labels saved. Stop the server on the Pi (Ctrl+C) and run
<code>~/CS687/bin/python evaluate.py</code>.</p><p><a href="/?i=0">Review from the start</a></p>
</body></html>"""


class Handler(BaseHTTPRequestHandler):
    def send(self, body, ctype="text/html; charset=utf-8", code=200):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def redirect(self, where):
        self.send_response(303)
        self.send_header("Location", where)
        self.end_headers()

    def do_GET(self):
        url = urlparse(self.path)
        qs = {k: v[0] for k, v in parse_qs(url.query, keep_blank_values=True).items()}
        if url.path == "/img":
            name = qs.get("f", "")
            path = (LOG_DIR / name).resolve()
            if path.parent != LOG_DIR.resolve() or not path.is_file():
                return self.send("not found", "text/plain", 404)
            return self.send(path.read_bytes(), mimetypes.guess_type(path.name)[0] or "image/jpeg")
        if url.path == "/answer":
            i = int(qs.get("i", 0))
            if 0 <= i < len(items) and qs.get("v") in ("y", "n"):
                path, r, col, _ = items[i]
                r[col] = qs["v"]
                save(tables, path)
            return self.redirect(f"/?i={i + 1}")
        if url.path == "/":
            i = int(qs.get("i", 0))
            if i >= len(items):
                return self.send(DONE)
            path, r, col, qcol = items[i]
            snap = r.get("snapshot", "")
            img = (f'<img src="/img?f={html.escape(snap)}">' if (LOG_DIR / snap).is_file() and snap
                   else f"<p><i>(no snapshot: {html.escape(snap)})</i></p>")
            e = html.escape
            return self.send(PAGE.format(num=i + 1, total=len(items), ts=e(r["timestamp"]),
                                         cur=e(r.get(col) or "-"), img=img, q=e(r[qcol]),
                                         scene=e(r["scene"]), reply=e(r["reply"]),
                                         i=i, prev=max(0, i - 1)))
        self.send("not found", "text/plain", 404)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    if not items:
        raise SystemExit("Every turn already has a matches_camera label.")
    print(f"{len(items)} turns to label. Backups made next to the CSVs.")
    print(f"Serving on http://localhost:{PORT}  (tunnel: ssh -L {PORT}:localhost:{PORT} <pi>)")
    print("Ctrl+C to stop.")
    try:
        HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Now run:  ~/CS687/bin/python evaluate.py")
