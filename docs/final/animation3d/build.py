# python build.py            -> explainer3d.html (one file, engine inlined) and explainer3d_embed.html
# python build.py 4 12:1900  -> also test/s04.html, test/s12_1900.html (opens at that step and time, in ms)
import sys, os
here = os.path.dirname(os.path.abspath(__file__))
page = open(os.path.join(here, "index.html"), encoding="utf-8").read()
eng = open(os.path.join(here, "engine.js"), encoding="utf-8").read()
tag = '<script src="engine.js"></script>'
assert tag in page
one = page.replace(tag, "<script>\n" + eng + "\n</script>")
open(os.path.join(here, "explainer3d.html"), "w", encoding="utf-8").write(one)
# embedded version (fits the width; used inside a chat or another page)
emb = one.replace("<head>", "<head>\n<script>window.EMBED = true; document.documentElement.classList.add('embed');</script>", 1)
open(os.path.join(here, "explainer3d_embed.html"), "w", encoding="utf-8").write(emb)
if len(sys.argv) > 1:
    os.makedirs(os.path.join(here, "test"), exist_ok=True)
    for arg in sys.argv[1:]:
        st, _, tm = arg.partition(":")
        t = one.replace("<head>", "<head>\n<script>window.START = {step: %s, t: %s, nobar: true};</script>" % (st, tm or 60000), 1)
        name = "s%02d%s.html" % (int(st), "_" + tm if tm else "")
        open(os.path.join(here, "test", name), "w", encoding="utf-8").write(t)
print("built")
