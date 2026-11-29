"""Write the results page as ONE self-contained HTML file.

The page in page/ loads app.js and data.json next to it, which a browser only allows
from a web server. This script inlines both, so the output opens with a double-click.

usage: python build_standalone.py [out.html]      (default: manifold-steering-lab.html)
"""
import os, sys

root = os.path.dirname(os.path.abspath(__file__))
read = lambda name: open(os.path.join(root, "page", name), encoding="utf-8").read()
html, js, data = read("index.html"), read("app.js"), read("data.json")

tag = '<script src="app.js"></script>'
loader = 'fetch("data.json").then(r => r.json())'
assert html.count(tag) == 1 and js.count(loader) == 1, "page layout changed; update build_standalone.py"
assert "</script" not in js and "<!--" not in js
js = js.replace(loader, 'Promise.resolve(JSON.parse(document.getElementById("embedded-data").textContent))')
data = data.replace("<", "\\u003c")          # '<' only occurs inside JSON strings; keeps the element from closing early
out = html.replace(tag, '<script type="application/json" id="embedded-data">' + data + "</script>\n<script>\n" + js + "\n</script>")

dest = sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, "manifold-steering-lab.html")
open(dest, "w", encoding="utf-8").write(out)
print(dest, round(os.path.getsize(dest) / 1e6, 2), "MB")
