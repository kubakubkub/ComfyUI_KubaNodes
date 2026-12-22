"""
Privacy check: nothing that belongs to one machine or one person may be committed.

Flags absolute drive paths (C:\\..., D:/...), network paths, user folders (/Users/<name>, /home/<name>, \\Users\\<name>),
and e-mail addresses in every file git would commit, and in the file names. Words that are private to the owner of a checkout (names,
project names, folders) go into private/privacy_terms.txt, one per line (the private/ folder is git-ignored, so the
words themselves are never published; a second worktree uses the list of the main checkout). A hit that touches a
text of tests/privacy_allow.txt is allowed; the rest of its line is still checked.

    python tests/check_private.py            # the working tree (tracked + new files)
    python tests/check_private.py --staged   # what the next commit contains (git pre-commit hook)
    python tests/check_private.py --pushed <range>   # every commit a push sends (git pre-push hook)
The hooks are in tools/hooks (see the README there). <range> is what git rev-list takes. A push publishes every commit
of it, so each one is read, not only the last.
Exit code 1 and a list of file:line hits when something is found, or when git could not answer.
"""

import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GENERIC = [
    (r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]+(?![\\/])(?!Program Files|Windows[\\/]|ProgramData)[^\s\"'<>|]*", "absolute drive path"),
    (r"\\\\[A-Za-z0-9_.-]+\\[A-Za-z0-9_$.-]+", "network path"),
    (r"(?i)[\\/](?:Users|home)[\\/](?!Public\b|<|\{|\$|%|name\b|you\b|me\b)[A-Za-z0-9_.-]+", "user folder"),
    (r"[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9.-]+", "e-mail address"),
]
EMAIL_OK = ("noreply@anthropic.com", "@example.com", "@example.org", "git@github.com")
BINARY = (".png", ".jpg", ".jpeg", ".webp", ".exr", ".woff", ".woff2", ".ttf", ".mp4", ".mov", ".wav", ".mp3", ".glb",
          ".fbx", ".blend", ".npy", ".pdf", ".ai", ".onnx", ".safetensors", ".zip", ".ico", ".gif")


def _text(data):
    return data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8", "replace")


def _lines(path):
    p = os.path.join(ROOT, path)
    try:
        with open(p, "rb") as f:
            return _text(f.read()).splitlines()
    except OSError:                                      # deleted in the working tree
        return []


class GitError(Exception):
    pass


def _git(*args, data=None):
    """git's answer as bytes. An error is raised, never read as an empty (clean) answer."""
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, input=data)
    if r.returncode:
        raise GitError(f"git {args[0]}: {_text(r.stderr).strip()[:300] or r.returncode}")
    return r.stdout


def _names(raw):
    return [_text(n) for n in raw.split(b"\0") if n]


def _changes(raw):
    """'git diff --raw -z' -> [(file, blob)] of every file it adds or changes."""
    parts, out = raw.split(b"\0"), []
    for head, name in zip(parts[0::2], parts[1::2]):
        _m0, mode, _s0, blob, status = head.decode().lstrip(":").split()
        if status[0] != "D" and mode != "160000" and blob.strip("0"):
            out.append((_text(name), blob))
    return out


def _blobs(shas):
    """The contents of many blobs from one git call: {sha: bytes}."""
    raw, out, i = _git("cat-file", "--batch", data="\n".join(shas).encode() + b"\n") if shas else b"", {}, 0
    while i < len(raw):
        j = raw.index(b"\n", i)
        head = raw[i:j].decode().split()
        if len(head) != 3:
            raise GitError(f"git cat-file: {' '.join(head)}")
        out[head[0]] = raw[j + 1:j + 1 + int(head[2])]
        i = j + 2 + int(head[2])
    return out


def terms_file():
    """private/privacy_terms.txt of this checkout, else of the main checkout this worktree belongs to."""
    main = os.path.dirname(os.path.normpath(os.path.join(ROOT, _text(_git("rev-parse", "--git-common-dir")).strip())))
    return next((t for t in (os.path.join(r, "private", "privacy_terms.txt") for r in (ROOT, main)) if os.path.isfile(t)), None)


def rules():
    out = [(re.compile(rx), why) for rx, why in GENERIC]
    terms = terms_file()
    if terms:
        for t in open(terms, encoding="utf-8").read().splitlines():
            t = t.strip()
            if t and not t.startswith("#"):
                out.append((re.compile(re.escape(t), re.I), "private word"))
    return out


def allowed():
    p = os.path.join(HERE, "privacy_allow.txt")
    return [a.strip() for a in open(p, encoding="utf-8").read().splitlines() if a.strip() and not a.startswith("#")] \
        if os.path.isfile(p) else []


def _excused(line, m, allow):
    """The hit m overlaps an allowed text of the line."""
    for a in allow:
        i = line.find(a)
        while i >= 0:
            if i < m.end() and m.start() < i + len(a):
                return True
            i = line.find(a, i + 1)
    return False


def scan(files, reader):
    """Hits in the names and the lines of `files`; reader(file) -> its lines."""
    rs, allow, hits = rules(), allowed(), []
    for f in files:
        hits += [f"{f}: file name: {why}: {m.group(0)[:80]}" for rx, why in rs for m in rx.finditer(f)
                 if not _excused(f, m, allow)]
        if f.lower().endswith(BINARY) or f.startswith("private/") or f in ("tests/privacy_allow.txt", "tests/check_private.py"):
            continue
        for n, line in enumerate(reader(f), 1):
            for rx, why in rs:
                for m in rx.finditer(line):
                    s = m.group(0)
                    if why == "e-mail address" and any(ok in s for ok in EMAIL_OK):
                        continue
                    if _excused(line, m, allow):
                        continue
                    hits.append(f"{f}:{n}: {why}: {s[:80]}")
    return hits


def main(argv):
    if "--staged" in argv:
        got = dict(_changes(_git("diff", "--cached", "--raw", "-z", "--no-abbrev", "--no-renames")))
        files, blobs = list(got), _blobs([b for f, b in got.items() if not f.lower().endswith(BINARY)])
        hits = scan(files, lambda f: _text(blobs[got[f]]).splitlines())
    elif "--pushed" in argv:
        rng = argv[argv.index("--pushed") + 1:]
        if not rng:
            raise GitError("--pushed needs the commits to look at")
        commits = _text(_git("rev-list", "--reverse", *rng)).split()
        files, hits, seen = [], [], set()
        for c in commits:
            new = [x for x in _changes(_git("diff-tree", "-r", "-m", "--root", "--no-commit-id", "--no-renames", "--raw",
                                            "-z", "--no-abbrev", c)) if x not in seen]
            seen.update(new)
            got = dict(new)
            blobs = _blobs([b for f, b in new if not f.lower().endswith(BINARY)])
            found = scan(list(got), lambda f: _text(blobs[got[f]]).splitlines())
            msg = _text(_git("log", "-1", "--format=%B", c)).splitlines()                      # the commit message too
            found += [h.replace("<message>", "commit message") for h in scan(["<message>"], lambda f: msg)]
            hits += [f"commit {c[:9]}: {h}" for h in found]
            files += list(got)
        files = sorted(set(files))
    else:
        files = _names(_git("ls-files", "-co", "--exclude-standard", "-z"))
        hits = scan(files, _lines)
    # private/ is git-ignored, so a path from it in any of these lists is a file git tracks (e.g. after `git mv`)
    hits += [f"{f}: the private folder must never be tracked (git rm --cached)" for f in files if f.startswith("private/")]
    if hits:
        print("privacy check FAILED - these would publish something private (fix, or allow in tests/privacy_allow.txt):")
        print("\n".join("  " + h for h in hits[:200]) + (f"\n  ... {len(hits) - 200} more" if len(hits) > 200 else ""))
        return 1
    print("privacy check passed")
    return 0


if __name__ == "__main__":
    for s_ in (sys.stdout, sys.stderr):
        s_.reconfigure(errors="backslashreplace")         # file names may hold letters the console cannot print
    try:
        sys.exit(main(sys.argv[1:]))
    except GitError as e:
        print(f"privacy check FAILED - it could not read everything: {e}\n  (a commit of the other side that is not "
              "here yet: git fetch, then try again)")
        sys.exit(1)
