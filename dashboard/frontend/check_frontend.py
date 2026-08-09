"""Static consistency check for the frontend: every id app.js reaches for must
exist in index.html, every class it toggles should be defined in style.css, and
braces in the CSS must balance. Cheap substitute for a browser when one isn't
available."""
import re
from pathlib import Path

D = Path(__file__).parent
html = (D / "index.html").read_text(encoding="utf-8")
js = (D / "app.js").read_text(encoding="utf-8")
css = (D / "style.css").read_text(encoding="utf-8")

html_ids = set(re.findall(r'id="([^"]+)"', html))
# Matches both document.getElementById("x") and the $("x") shorthand helper.
js_ids = set(re.findall(r'getElementById\(\s*["\']([^"\']+)', js))
js_ids |= set(re.findall(r'(?<![\w.])\$\(\s*["\']([^"\']+)', js))

if not js_ids:
    raise SystemExit("check is broken: app.js resolves no DOM ids at all")

missing = sorted(js_ids - html_ids)
unused = sorted(html_ids - js_ids)

print("=== DOM ids ===")
print(f"  in index.html : {len(html_ids)}")
print(f"  used by app.js: {len(js_ids)}")
print(f"  MISSING (js references, html lacks): {missing or 'none'}")
print(f"  present but unused by js           : {unused or 'none'}")

js_classes = set()
for m in re.findall(r'classList\.(?:add|remove|toggle)\("([^"]+)"\)', js):
    js_classes.add(m)
for m in re.findall(r'className\s*=\s*"([^"]+)"', js):
    js_classes.update(m.split())
for m in re.findall(r'class="([^"]+)"', html):
    js_classes.update(m.split())

css_classes = set(re.findall(r'\.([a-zA-Z][\w-]*)', css))
undefined = sorted(c for c in js_classes if c not in css_classes)
print("\n=== CSS classes ===")
print(f"  referenced: {len(js_classes)}")
print(f"  not styled (harmless if intentional): {undefined or 'none'}")

opens, closes = css.count("{"), css.count("}")
print(f"\n=== CSS braces ===\n  {{ = {opens}, }} = {closes}, balanced = {opens == closes}")

junk = re.findall(r':\s*#[0-9a-fA-F]*[g-zG-Z][^;]*;', css)
print(f"  malformed hex colors: {junk or 'none'}")

fetches = sorted(set(re.findall(r'fetch\(\s*["\'`]([^"\'`]+)', js)))
print("\n=== API calls in app.js ===")
for f in fetches:
    print(f"  {f}")

ok = not missing and opens == closes and not junk
print(f"\n{'PASS' if ok else 'FAIL'}")
raise SystemExit(0 if ok else 1)
