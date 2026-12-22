"""A web module made runnable by node for the JavaScript checks: ComfyUI's app / api replaced by stubs, and the
shared kubakub_media.js pasted in where it is imported (so the checks need no browser and no import map)."""

import os
import re

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "web")
LIBRARY_STUB = ("class LibraryView { constructor() { this.root = { hidden: true }; this.follow = false; this.inspector = { hidden: true }; } "
                "setFollow(on) { this.follow = on; } close() {} open() {} showTag() {} }\n"
                "const library = { add: async () => ({}) }; const LIBRARY_CSS = '';")
API_STUB = 'const api = { apiURL: p => "/api" + p, addEventListener() {} };'


def _read(name):
    with open(os.path.join(WEB, name), encoding="utf-8") as f:
        return f.read()


def module_source(name):
    src = _read(name)
    src = re.sub(r"(?m)^import \{ app \} from .*$", "const app = { registerExtension() {} };", src)
    src = re.sub(r"(?m)^import \{ api \} from .*$", API_STUB, src)
    for shared in ("kubakub_media.js", "kubakub_doc.js"):
        text = re.sub(r"(?m)^import \{ api \} from .*$", "", _read(shared))
        text = re.sub(r"(?m)^export (const|function|async function) ", r"\1 ", text)
        if shared == "kubakub_doc.js":                  # its own names, so they do not meet the window's
            text = "const { segOf, srcTime, heldAt, checkVersion } = (() => {" + text + "\nreturn { segOf, srcTime, heldAt, checkVersion }; })();"
        src = re.sub(r"(?m)^import \{[^}]*\} from \"\./" + re.escape(shared) + r"\";$", lambda m, t=text: t, src)
    # the shelf's library view needs a server: a stub that only keeps the shape the shelf uses
    src = re.sub(r"(?m)^import \{[^}]*\} from \"\./kubakub_library\.js\";$", lambda m: LIBRARY_STUB, src)
    return "globalThis.location = globalThis.location || { href: 'http://127.0.0.1:8188/', origin: 'http://127.0.0.1:8188' };\n" + src


def web_tree(folder, extra=None):
    """The real web/ modules copied into `folder` as node sees them (imports untouched), with app.js / api.js stubs
    where ComfyUI has them -> the folder of the modules. extra: {file name: text added at its end}, e.g. an export of
    what a check wants to see. For windows too big to paste into one file (the director)."""
    import shutil
    pack = os.path.join(folder, "extensions", "pack")
    os.makedirs(pack, exist_ok=True)
    os.makedirs(os.path.join(folder, "scripts"), exist_ok=True)
    with open(os.path.join(folder, "package.json"), "w", encoding="utf-8") as f:
        f.write('{"type": "module"}')
    with open(os.path.join(folder, "scripts", "app.js"), "w", encoding="utf-8") as f:
        f.write("export const app = { registerExtension() {} };")
    with open(os.path.join(folder, "scripts", "api.js"), "w", encoding="utf-8") as f:
        f.write('export const api = { apiURL: p => "/api" + p, addEventListener() {}, removeEventListener() {}, '
                'fetchApi: async () => ({ ok: false, status: 404, json: async () => ({ error: "no server" }) }), '
                'storeUserData: async () => ({ ok: true }), getUserData: async () => ({ ok: false, status: 404 }), deleteUserData: async () => ({}) };')
    for name in os.listdir(WEB):
        if name.endswith(".js"):
            shutil.copyfile(os.path.join(WEB, name), os.path.join(pack, name))
    for name, text in (extra or {}).items():
        with open(os.path.join(pack, name), "a", encoding="utf-8") as f:
            f.write("\n" + text)
    return pack
