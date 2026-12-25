"""Guard: no verbatim copy of katnet-ct (submodule src/external/katnet) code in this repo.

Compares function/class definitions by normalized AST (docstrings stripped),
not by name. If this fails, import from the canonical package instead:
    from KatNet.<module> import <name>
"""
import ast
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CANON = REPO / "src" / "external" / "katnet" / "KatNet"
EXCLUDE_TOP = {"experiments", ".git"}
EXCLUDE_ANY = {".git", ".venv", "venv", "env", "node_modules", "__pycache__", "site-packages", "build"}
MIN_STMTS = 3


def _strip_doc(node):
    body = node.body
    if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)):
        body = body[1:]
    return body


def _defs(tree):
    """Yield (node, name) for every def/class (top-level, nested in classes or functions)."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield node


def _fingerprint(node):
    body = _strip_doc(node)
    if len(body) < MIN_STMTS:
        return None
    clone = type(node)(**{f: getattr(node, f, None) for f in node._fields})
    clone.body = body
    return ast.dump(clone, annotate_fields=True, include_attributes=False)


def _parse(path):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError):
        return None


def _canon_index():
    idx = {}
    for p in sorted(CANON.rglob("*.py")):
        tree = _parse(p)
        if tree is None:
            continue
        for node in _defs(tree):
            fp = _fingerprint(node)
            if fp is not None:
                idx.setdefault(fp, []).append(f"{p.relative_to(CANON.parent)}:{node.name}")
    return idx


def _private_files():
    ext = REPO / "src" / "external"
    for p in sorted(REPO.rglob("*.py")):
        rel = p.relative_to(REPO)
        if rel.parts[0] in EXCLUDE_TOP or EXCLUDE_ANY & set(rel.parts):
            continue
        if ext in p.parents:
            continue
        yield p


def test_no_verbatim_copy_of_katnet_ct():
    assert CANON.is_dir(), f"canonical package missing (submodule not initialised?): {CANON}"
    idx = _canon_index()
    hits = []
    for p in _private_files():
        tree = _parse(p)
        if tree is None:
            continue
        for node in _defs(tree):
            fp = _fingerprint(node)
            if fp in idx:
                for src in idx[fp]:
                    hits.append(f"{p.relative_to(REPO)}:{node.lineno}:{node.name} <-> {src}")
    assert not hits, (
        "Verbatim copies of katnet-ct code found; use `from KatNet... import ...` instead:\n  "
        + "\n  ".join(hits)
    )
