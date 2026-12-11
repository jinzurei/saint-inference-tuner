"""Hard-rule guardrails for Saint update 2 (build step 1).

Pure checks, standard library only. Nothing here changes or removes anything.
"""
import ast
import hashlib
import os
import re

README_LINE7_MD5 = "8a06796ca325bdee3c76ed18866efabb"
SAFETY_SENTENCE = ("changes no engine setting without your explicit approval each time; "
                   "every change is logged and reversible.")

# Calls that delete files or directories. Matched on the final attribute or name.
DELETE_ATTRS = {"remove", "unlink", "rmtree", "rmdir", "removedirs", "unlinkat"}
TEXT_DELETE = re.compile(r"(^|[\s;|&(\x60'\"])(rm\s+-|rm\s|rmdir\s|shred\s|unlink\s|unlink\(|std::filesystem::remove|fs::remove|"
                         r"git\s+clean|git\s+reset\s+--hard|git\s+branch\s+-[dD])")

# Pre-existing v0.1.0 code, kept as shipped and flagged to Jin: logrotate.py removes its own verified local copies,
# only with the opt-in --remove-verified flag. Every NEW delete call anywhere fails the test.
PREEXISTING_ALLOWLIST = {("src/saint_observer/logrotate.py", "os.remove"): 2}

ENABLE_ON_BOOT = re.compile(r"systemctl\s+(--user\s+)?enable|WantedBy\s*=|loginctl\s+enable-linger|@reboot")


class RootRefused(RuntimeError):
    pass


def refuse_root(geteuid=None):
    """Raise RootRefused when running as root. Apply actions call this first (Saint never uses sudo)."""
    geteuid = geteuid or getattr(os, "geteuid", None)
    if geteuid is not None and geteuid() == 0:
        raise RootRefused("Saint refuses to run apply actions as root; run it as your normal user, no sudo.")


def _dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    elif isinstance(node, ast.Call):
        parts.append(_dotted(node.func))
    return ".".join(reversed(parts))


def python_delete_calls(src):
    """Return dotted names of delete-like calls (and references, e.g. aliases) in Python source."""
    hits = []
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in DELETE_ATTRS:
            name = _dotted(node)
            # list.remove / set.remove on plain containers are not file deletes; only os/shutil/pathlib receivers
            # count for .remove, while any .unlink/.rmdir/.rmtree/.removedirs counts.
            if node.attr == "remove" and not name.startswith(("os.", "shutil.", "pathlib.")):
                continue
            hits.append(name)
        elif isinstance(node, ast.ImportFrom) and node.module in ("os", "shutil", "pathlib"):
            for a in node.names:
                if a.name in DELETE_ATTRS:
                    hits.append("%s.%s" % (node.module, a.name))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and TEXT_DELETE.search(node.value):
            hits.append("string:" + TEXT_DELETE.search(node.value).group(2).strip())
    return hits


def text_delete_hits(text):
    return [m.group(2).strip() for m in TEXT_DELETE.finditer(text)]


SELF = "src/saint_observer/guardrails.py"
SCAN_DIRS = ("src", "bin", "bench", "native", "tools")
TEXT_EXT = (".sh", ".bash", ".cpp", ".cc", ".c", ".h", ".hpp", ".cmake", ".service", ".yml", ".yaml")


def scan_repo(root):
    """Return {(relpath, call): count} for every delete-like call in shipped code under root."""
    found = {}
    for d in SCAN_DIRS:
        base = os.path.join(root, d)
        if not os.path.isdir(base):
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [x for x in dirnames if x not in ("__pycache__", ".git")]
            for fn in filenames:
                p = os.path.join(dirpath, fn)
                rel = "/".join(os.path.relpath(p, root).split(os.sep))
                if fn.endswith(".py"):
                    with open(p, encoding="utf-8") as f:
                        calls = python_delete_calls(f.read())
                elif fn.endswith(TEXT_EXT) or fn in ("Makefile", "CMakeLists.txt"):
                    with open(p, encoding="utf-8", errors="replace") as f:
                        calls = text_delete_hits(f.read())
                else:
                    continue
                for c in calls:
                    if rel == SELF and c.startswith("string:"):
                        continue  # this file holds the pattern text itself; its calls are still scanned
                    found[(rel, c)] = found.get((rel, c), 0) + 1
    return found


def new_delete_hits(root):
    """Delete calls beyond the documented pre-existing allowlist. Must be empty."""
    out = {}
    for k, n in scan_repo(root).items():
        allowed = PREEXISTING_ALLOWLIST.get(k, 0)
        if n > allowed:
            out[k] = n - allowed
    return out


def enable_on_boot_hits(root):
    hits = []
    for d in SCAN_DIRS:
        base = os.path.join(root, d)
        if not os.path.isdir(base):
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [x for x in dirnames if x not in ("__pycache__", ".git")]
            for fn in filenames:
                if not fn.endswith((".py", ".sh", ".service", ".cpp", ".txt")) or fn == "guardrails.py":
                    continue
                p = os.path.join(dirpath, fn)
                with open(p, encoding="utf-8", errors="replace") as f:
                    for i, line in enumerate(f, 1):
                        if ENABLE_ON_BOOT.search(line):
                            hits.append("%s:%d" % (os.path.relpath(p, root), i))
    return hits


def readme_line7_md5(readme_path):
    with open(readme_path, "rb") as f:
        lines = f.read().split(b"\n")
    return hashlib.md5(lines[6] + b"\n").hexdigest()


def safety_sentence_present(text):
    return SAFETY_SENTENCE in text.lower()
