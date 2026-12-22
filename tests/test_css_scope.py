"""
The windows live on one page, so their styles do too: a class styled by one tool's sheet must not be styled by another's
(the tracker's stage once lost its size when the timeline panel had been opened before it). No browser needed.

    python tests/test_css_scope.py
"""

import glob
import os
import re
import sys

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "web")
SHARED = {"kksh-shelf", "kksh-card"}                  # the library is a part of the shelf's window


def styled(src):
    """The classes a file's sheets start a rule with (`.kktl-root .kkd-pill` belongs to kktl-root)."""
    out = set()
    for sel in re.findall(r"(?:^|[}`;])\s*(\.kk[^{}`]*)\{", src, re.M):
        for one in sel.split(","):
            m = re.match(r"\s*\.(kk[\w-]+)", one)
            if m:
                out.add(m[1])
    return out


owner, clashes = {}, []
for path in sorted(glob.glob(os.path.join(WEB, "*.js"))):
    name = os.path.basename(path)
    with open(path, encoding="utf-8") as f:
        for c in styled(f.read()):
            if c in owner and c not in SHARED:
                clashes.append(f"{c}: {owner[c]} and {name}")
            owner.setdefault(c, name)
ok = not clashes and len(owner) > 100
print(("ok   " if ok else "FAIL ") + f"every styled class belongs to one tool ({len(owner)} classes)" + "".join("\n     " + c for c in clashes))
sys.exit(0 if ok else 1)
