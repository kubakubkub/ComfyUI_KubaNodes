"""
Test of the privacy check (tests/check_private.py) in a small git repository of its own: file names git quotes, a file
that only an earlier commit of a push holds, a git error, a private word beside an allowed text, a private word in a
file name, and that clean files pass.
Run: python_embeded\\python.exe custom_nodes\\ComfyUI_KubaNodes\\tests\\test_check_private.py
"""
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
if not shutil.which("git"):
    print("skip: git is not on PATH")
    sys.exit(0)

TMP = os.path.join(tempfile.mkdtemp(prefix="kkd_private_"), "repo")
ENV = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}      # run from a hook: git's own variables
ENV.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_AUTHOR_NAME="t", GIT_COMMITTER_NAME="t",
           GIT_AUTHOR_EMAIL="t@example.com", GIT_COMMITTER_EMAIL="t@example.com")
PLACE = "E" + ":/Shows/q/m.png"               # what the check looks for, not written out here
failed = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        failed.append(name)


def git(*a, cwd=None):
    r = subprocess.run(["git", *a], cwd=cwd or TMP, env=ENV, capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        raise RuntimeError(f"git {a}: {r.stderr}")
    return r.stdout.strip()


def put(name, text, encoding="utf-8"):
    p = os.path.join(TMP, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding=encoding) as f:
        f.write(text)


def run(*a, cwd=None):
    r = subprocess.run([sys.executable, "-I", os.path.join(cwd or TMP, "tests", "check_private.py"), *a], env=ENV, cwd=cwd or TMP,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, r.stdout + r.stderr


def commit(msg="x"):
    git("add", "-A")
    git("commit", "-qm", msg)
    return git("rev-parse", "HEAD")


def blocks(name, want, *a, **k):
    code, out = run(*a, **k)
    check(name, code == 1 and want in out and "Traceback" not in out, f"{code} {out[-300:]}")


try:
    os.makedirs(os.path.join(TMP, "tests"))
    shutil.copy(os.path.join(HERE, "check_private.py"), os.path.join(TMP, "tests"))
    put("tests/privacy_allow.txt", '"C:/x/y"\n')
    put(".gitignore", "private/\n")
    put("private/privacy_terms.txt", "ClientX\n")
    git("init", "-q", "-b", "main")
    put("a.txt", 'open("C:/x/y")\n')
    start = commit()
    code, out = run()
    check("clean files pass, an allowed text too", code == 0, out)
    check("an empty commit list passes", run("--pushed", "HEAD..HEAD")[0] == 0)

    odd = "d/plik_\u0105.txt"
    put(odd, PLACE)
    git("add", "-A")
    blocks("a file name git writes in quotes, staged", "drive path", "--staged")
    blocks("the same in the working tree", "drive path")
    commit()
    blocks("the same in a push", "drive path", "--pushed", f"{start}..HEAD")
    os.remove(os.path.join(TMP, odd))
    commit()
    check("gone from the last commit: the tree is clean", run()[0] == 0)
    blocks("but the push still sends the commit that had it", "drive path", "--pushed", f"{start}..HEAD")
    blocks("a branch new on the other side", "drive path", "--pushed", "HEAD", "--not", "--remotes=origin")

    clean = git("rev-parse", "HEAD")
    put("b.txt", 'open("C:/x/y")  # the ClientX facade\n')
    git("add", "-A")
    blocks("a private word on a line with an allowed text", "private word", "--staged")
    os.remove(os.path.join(TMP, "b.txt"))
    put("ClientX_matrix.txt", "nothing\n")
    git("add", "-A")
    blocks("a private word in a file name", "file name: private word", "--staged")
    os.rename(os.path.join(TMP, "ClientX_matrix.txt"), os.path.join(TMP, "clientx.png"))
    git("add", "-A")
    blocks("also of a picture", "file name: private word", "--staged")
    os.remove(os.path.join(TMP, "clientx.png"))
    put("wide.txt", PLACE, "utf-16")
    git("add", "-A")
    blocks("a UTF-16 text file", "drive path", "--staged")
    os.remove(os.path.join(TMP, "wide.txt"))
    git("add", "-A")
    git("commit", "-q", "--allow-empty", "-m", "for clientx")
    blocks("a private word in a commit message", "commit message", "--pushed", f"{clean}..HEAD")

    blocks("a commit git does not have", "could not read", "--pushed", "1234567890" * 4 + "..HEAD")
    blocks("--pushed without commits", "could not read", "--pushed")
    second = os.path.join(os.path.dirname(TMP), "second")
    git("worktree", "add", "-q", "-b", "side", second, clean)
    with open(os.path.join(second, "c.txt"), "w") as f:
        f.write("clientx\n")
    blocks("a second worktree uses the main checkout's word list", "private word", cwd=second)

    # the hooks themselves, as a push runs them
    sh = shutil.which("sh") or shutil.which("bash")
    hooks = os.path.join(os.path.dirname(HERE), "tools", "hooks")
    with open(os.path.join(hooks, "pre-push"), "rb") as f:
        body = f.read()
    check("the hooks have Unix line ends", b"\r" not in body)
    if sh and os.path.isfile(os.path.join(hooks, "pre-push")):
        put("tests/check_release.py", "")
        remote = os.path.join(os.path.dirname(TMP), "remote.git")
        git("init", "-q", "--bare", remote)
        git("remote", "add", "origin", remote)
        for h in ("pre-commit", "pre-push"):
            shutil.copy(os.path.join(hooks, h), os.path.join(TMP, ".git", "hooks", h))
            os.chmod(os.path.join(TMP, ".git", "hooks", h), 0o755)
        ENV["PATH"] = os.path.dirname(sys.executable) + os.pathsep + ENV.get("PATH", "")

        def tries(*a):
            r = subprocess.run(["git", *a], cwd=TMP, env=ENV, capture_output=True, text=True, encoding="utf-8", errors="replace")
            return r.returncode, r.stdout + r.stderr
        code, out = tries("push", "-q", "origin", "main")
        check("pre-push stops the push", code != 0 and "push blocked by the privacy check" in out, out[-400:])
        code, out = tries("push", "-q", "origin", f"{start}:refs/heads/main")
        check("pre-push lets clean commits through", code == 0, out[-400:])
        git("branch", "backup-1", start)
        code, out = tries("push", "-q", "origin", "backup-1")
        check("pre-push keeps backup branches here", code != 0 and "local-only" in out, out[-400:])
        put("e.txt", PLACE)
        git("add", "-A")
        code, out = tries("commit", "-qm", "e")
        check("pre-commit stops the commit", code != 0 and "commit blocked" in out, out[-400:])
finally:
    def _writable(fn, path, _exc):                 # git's object files are read only
        os.chmod(path, 0o700)
        fn(path)
    shutil.rmtree(os.path.dirname(TMP), onerror=_writable)

print("all privacy check tests passed" if not failed else f"{len(failed)} FAILED: {failed}")
sys.exit(1 if failed else 0)
