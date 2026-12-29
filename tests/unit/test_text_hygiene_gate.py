"""Korean/English codebase hygiene: reject stray CJK/kana/Cyrillic contamination.

Background
----------
A manual audit found 15 sites across ``src/``, ``scripts/`` and ``tests/``
where Japanese/Chinese characters had been embedded *inside* Korean comments,
docstrings and messages (generation artifacts, not content): ``렌더済``,
``컴파일済``, ``좌표なし``, ``압력閾値``, ``逐차``, ``...付与``,
``Reference見出``, ``포함済み``, ``회避``, ``错误地``. They were fixed in
``4d569ad``. Nothing stopped them from being introduced — or re-introduced —
again, so this gate pins the fix.

What counts as "foreign" (the actual contamination vectors)
-----------------------------------------------------------
- CJK ideographs (Extension A / Unified / Compatibility / supplementary) —
  Chinese or Japanese kanji slipped into Korean prose.
- Hiragana / Katakana (+ phonetic extensions / supplement) — Japanese kana.
- Cyrillic — Russian and similar.

Deliberately NOT flagged, because this repo legitimately uses them and flagging
would be a false positive:
- Greek letters (β, λ, σ, Δ) used as scientific / mathematical notation in
  quoted paper excerpts and docs.
- CJK punctuation (``, 、。「」『』``, U+3000–U+303F) used in regexes and quotes.
- Fullwidth forms, emoji, arrows, middle dots, and all Latin / Hangul text.

Scan scope
----------
Every tracked text file (``git ls-files``) EXCEPT:
- ``reports/``    — dated historical report artifacts (frozen snapshots).
- ``tests/data/`` — evaluation corpus (quoted external text).
- this detector module itself — it legitimately embeds the pinned snapshots and
  the reconstructed pre-fix fixtures below, so it would trip its own scanner.
- binary / non-text extensions.
- files that are not valid UTF-8 (e.g. the UTF-16-encoded
  ``docs/api/openapi.json``): this gate polices UTF-8 text, and mis-encoded
  files are skipped rather than mangled into false positives.

Allowlist: exact character-set snapshot
---------------------------------------
A few files intentionally reference foreign scripts (the Japanese
prompt-injection defense regex in ``_generate.py``, the escaped CJK range
endpoints in ``_retrieval._RE_MEANINGFUL_WORD``, and two multilingual test
fixtures). Instead of blanket-exempting them, this gate PINS the exact set of
foreign characters each one may contain (``ALLOWED_FOREIGN_CHARS``), including
characters written as ``\\u``/``\\U`` escapes. Consequences:
- New contamination inside an allowlisted file (a character outside the pinned
  set) fails the build.
- Silently dropping intentional content from an allowlisted file (the pinned set
  no longer matches, including the file going clean) also fails, so a stale or
  abused allowlist entry cannot hide a regression.
Legitimately changing one of those files requires updating the snapshot here —
a deliberate, reviewable step.
"""

from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# This detector module (repo-relative, forward slashes). It embeds foreign
# characters on purpose (pinned snapshots + pre-fix fixtures) and must not be
# flagged by its own scanner.
_SELF = "tests/unit/test_text_hygiene_gate.py"

# Path prefixes excluded from the scan (historical artifacts / corpus data).
_EXCLUDED_PREFIXES = ("reports/", "tests/data/")

# Binary / non-text extensions are never read as text.
_BINARY_EXTENSIONS = frozenset(
    {
        ".pdf",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".ico",
        ".bmp",
        ".webp",
        ".woff",
        ".woff2",
        ".ttf",
        ".otf",
        ".eot",
        ".so",
        ".dll",
        ".dylib",
        ".exe",
        ".pyd",
        ".pyc",
        ".pyo",
        ".zip",
        ".gz",
        ".bz2",
        ".xz",
        ".7z",
        ".rar",
        ".tar",
        ".mp3",
        ".mp4",
        ".wav",
        ".avi",
        ".mov",
        ".webm",
        ".pdb",
        ".bin",
        ".dat",
        ".db",
        ".sqlite",
        ".pickle",
        ".pkl",
        ".npy",
        ".npz",
        ".pt",
        ".pth",
        ".onnx",
        ".safetensors",
    }
)

# Foreign-script ranges: CJK ideographs, kana, Cyrillic. See module docstring
# for what is intentionally excluded (Greek math, CJK punctuation, fullwidth).
_FOREIGN_RANGES = (
    (0x3400, 0x4DBF),  # CJK Extension A
    (0x4E00, 0x9FFF),  # CJK Unified Ideographs
    (0xF900, 0xFAFF),  # CJK Compatibility Ideographs
    (0x20000, 0x2FFFF),  # CJK Extensions B–F and beyond
    (0x3040, 0x309F),  # Hiragana
    (0x30A0, 0x30FF),  # Katakana
    (0x31F0, 0x31FF),  # Katakana Phonetic Extensions
    (0x1B000, 0x1B0FF),  # Kana Supplement
    (0x0400, 0x04FF),  # Cyrillic
    (0x0500, 0x052F),  # Cyrillic Supplement
)


_ESCAPE_RE = re.compile(r"\\u([0-9a-fA-F]{4})|\\U([0-9a-fA-F]{8})")


def _is_foreign(ch: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in _FOREIGN_RANGES)


def _escaped_foreign_chars(text: str) -> set[str]:
    """Decode ``\\uXXXX`` / ``\\UXXXXXXXX`` escapes so obfuscated foreign
    script inside string literals cannot bypass the scan."""
    found: set[str] = set()
    for match in _ESCAPE_RE.finditer(text):
        hexpart = match.group(1) or match.group(2)
        try:
            ch = chr(int(hexpart, 16))
        except (ValueError, OverflowError):
            ch = None
        if ch is not None and _is_foreign(ch):
            found.add(ch)
    return found


def foreign_chars_in(text: str) -> frozenset[str]:
    """Return the distinct foreign-script characters present in *text*,
    including characters hidden behind ``\\u``/``\\U`` escapes."""
    direct = {ch for ch in text if _is_foreign(ch)}
    return frozenset(direct | _escaped_foreign_chars(text))


def _read_utf8_or_none(path: Path) -> str | None:
    """Return *path*'s contents decoded as UTF-8, or ``None`` when it is not
    valid UTF-8 text (e.g. a UTF-16-encoded file). Non-UTF-8 files are out of
    scope for this gate and the caller skips them.

    Decoding strictly (never ``errors="replace"``) is deliberate: replacing bad
    bytes would *mangle* a UTF-16 file into spurious characters and manufacture
    false positives, whereas skipping it keeps the scan honest.
    """
    try:
        return path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None


# Pinned allowlist: repo-relative path -> exact set of foreign characters the
# file may contain. These are the intentional Japanese prompt-injection defense
# patterns, the multilingual test fixtures, and the CJK range endpoints in
# ``_retrieval._RE_MEANINGFUL_WORD`` (written as ``\u`` escapes so the source
# itself stays clean; the regex intentionally recognizes CJK word runs).
# Snapshots verified against the tree at the time of writing; update (after
# review) only when one of these files legitimately changes.
_ALLOWED_FOREIGN_CHARS: dict[str, frozenset[str]] = {
    "src/core/graph/_generate.py": frozenset(
        "こってにのをシステトプムロン上以効従指無示視記降"
    ),
    "src/core/graph/_retrieval.py": frozenset("一鿿"),
    "tests/unit/test_greeting_signal_gate.py": frozenset("адеиклмр"),
    "tests/unit/test_injection_defense.py": frozenset(
        "いくさしだてのを上回指無示答視記"
    ),
}


def _tracked_text_files() -> list[str]:
    """Tracked file paths (forward slashes), via git so scratch/ignored files
    (repomix dumps, brainstorm/, caches) are never scanned."""
    out = subprocess.run(
        ["git", "-c", "core.quotePath=false", "ls-files", "-z"],
        cwd=str(ROOT),
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8", errors="replace")
    return [p for p in out.split("\0") if p]


def _locate(text: str, found: frozenset[str]) -> str:
    """First few ``line L col C 'ch'`` positions of foreign chars (message aid)."""
    out: list[str] = []
    for i, line in enumerate(text.splitlines(), 1):
        for j, ch in enumerate(line, 1):
            if ch in found:
                out.append(f"line {i} col {j} {ch!r}")
        for match in _ESCAPE_RE.finditer(line):
            try:
                ch = chr(int(match.group(1) or match.group(2), 16))
            except (ValueError, OverflowError):
                ch = None
            if ch is not None and ch in found:
                out.append(f"line {i} escape {match.group(0)!r}")
        if len(out) >= 5:
            return "; ".join(out[:5]) + "; ..."
    return "; ".join(out)


def _scan() -> tuple[list[str], list[str]]:
    """Scan the tracked tree.

    Returns ``(violations, snapshot_mismatches)`` where:
    - ``violations``: non-allowlisted files containing foreign characters.
    - ``snapshot_mismatches``: allowlisted files whose foreign-character set
      drifted from the pinned snapshot (added, removed, or file went clean).
    """
    violations: list[str] = []
    mismatches: list[str] = []
    for path in _tracked_text_files():
        norm = path.replace("\\", "/")
        if norm == _SELF or norm.startswith(_EXCLUDED_PREFIXES):
            continue
        if Path(norm).suffix.lower() in _BINARY_EXTENSIONS:
            continue
        text = _read_utf8_or_none(ROOT / norm)
        if text is None:
            continue  # not valid UTF-8 text (e.g. UTF-16): out of scope
        found = foreign_chars_in(text)
        if norm in _ALLOWED_FOREIGN_CHARS:
            expected = _ALLOWED_FOREIGN_CHARS[norm]
            if found != expected:
                added = "".join(sorted(found - expected))
                removed = "".join(sorted(expected - found))
                mismatches.append(
                    f"{norm}: foreign-char snapshot drift "
                    f"(added={added!r}, removed={removed!r}; "
                    f"pinned={''.join(sorted(expected))!r})"
                )
        elif found:
            violations.append(
                f"{norm}: unexpected foreign characters "
                f"{''.join(sorted(found))!r} @ {_locate(text, found)}"
            )
    return violations, mismatches


def test_no_stray_foreign_characters() -> None:
    """The tracked tree carries no CJK/kana/Cyrillic outside the pinned allowlist.

    This is the regression gate: a Korean comment that slips a ``済``/``逐``/
    ``見出``-style character (or an allowlisted file gaining a new one) fails here.
    """
    violations, mismatches = _scan()
    assert not violations, (
        "Stray CJK/kana/Cyrillic contamination in a Korean/English codebase.\n"
        + "\n".join(f"  - {v}" for v in violations)
        + "\nFix: replace with Korean wording. If the foreign script is truly "
        "intentional, pin its exact character set in ALLOWED_FOREIGN_CHARS "
        "after review (do not blanket-exempt the file)."
    )
    assert not mismatches, "Allowlist character-set snapshot drift:\n" + "\n".join(
        f"  - {m}" for m in mismatches
    )


# --- Prove the scanner catches the real past mistakes (pre-fix 4d569ad) ------
# Each fragment is a verbatim slice of a line that existed BEFORE the fix; the
# scanner must flag the named contamination character. This pins the gate against
# the exact shapes that shipped, so the rule cannot be narrowed into silence.
_PAST_MISTAKES: list[tuple[str, str]] = [
    ("각 probe는 렌더済", "済"),  # _generate.py (was "렌더済")
    ("컴파일済 패턴 고정", "済"),  # text_utils.py
    ("호출부가 좌표なし로 남기게 한다", "な"),  # document_hydrator.py
    ("VRAM·RAM 압력閾値", "閾"),  # resource_manager.py
    ("(逐차 per-item wait_for", "逐"),  # semantic_chunker.py
    ("...付与: 발췌원 trailing", "付"),  # chat_references.py
    ("Reference見出 + 발췌/페이지", "見"),  # chat_references.py
    ("베이스라인 포함済み", "済"),  # main.css
    ("ONNX 이슈 회避를 위해", "避"),  # embedding_perf.py
    ("rather than错误地 raising", "错"),  # test_coord_cache_read_failure.py
    ("저hit율)逐차 per-item", "逐"),  # test_perf_chunk_embed.py
    ("모두 비면 見出 없이 False", "見"),  # test_reference_list.py
    ("Reference 見出이 없습니다", "見"),  # test_ui_components.py
]


@pytest.mark.parametrize(("fragment", "contamination_char"), _PAST_MISTAKES)
def test_scanner_catches_past_contamination(
    fragment: str, contamination_char: str
) -> None:
    found = foreign_chars_in(fragment)
    assert contamination_char in found, (
        f"scanner failed to catch {contamination_char!r} in pre-fix fragment "
        f"{fragment!r} (found={sorted(found)!r})"
    )


def test_scanner_ignores_korean_english_math_and_punctuation() -> None:
    """No false positives on the symbols/notations this repo legitimately uses:
    Hangul, Latin, Greek math letters, CJK punctuation, fullwidth, emoji/arrows.
    """
    clean = (
        "안녕하세요 hello world 12345 — "  # Hangul + Latin + em dash
        "β1 = 0.9, ΔscrollTop, λ, σ "  # Greek scientific notation
        "→ ✅ · … 。、「」『』 "  # arrows / emoji / midot / CJK punctuation
        "ＡＢＣ１２３"  # fullwidth forms (out of scope)
    )
    assert foreign_chars_in(clean) == frozenset()


def test_scanner_catches_escaped_foreign_chars() -> None:
    """A ``\\uXXXX``/``\\UXXXXXXXX`` escape that resolves to CJK/kana/Cyrillic
    must be caught — an obfuscated contamination cannot bypass the scan."""
    found_cjk = foreign_chars_in('chars: "\\u6e80\\u6e80\\u6e80"')
    assert found_cjk, "escaped CJK was not detected"
    assert all(0x4E00 <= ord(ch) <= 0x9FFF for ch in found_cjk)
    cyr = foreign_chars_in('cyrillic: "\\u043d\\u0435"')
    assert cyr == {"н", "е"}, cyr
    assert "を" in foreign_chars_in('kana: "\\u3092"')
    # Escaped fullwidth Latin stays clean (out of scope), and an escape
    # resolving to ASCII stays clean.
    assert foreign_chars_in("\\u0041\\u0042") == frozenset()
    # Unexcaped Korean stays clean.
    assert foreign_chars_in("한글만") == frozenset()


# --- UTF-8 / no-BOM tracked text & explicit open(..., encoding=...) gates ----
_TEXT_EXTENSIONS = frozenset(
    {
        ".py",
        ".md",
        ".yml",
        ".yaml",
        ".json",
        ".txt",
        ".toml",
        ".css",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".html",
        ".sh",
        ".ps1",
        ".cfg",
        ".ini",
        ".rst",
        ".sql",
    }
)
_BOMS = (b"\xff\xfe", b"\xfe\xff", b"\xef\xbb\xbf")


def _is_utf8_gate_path(norm: str) -> bool:
    """Whether a tracked path participates in the UTF-8/no-BOM check.

    Matches known text suffixes plus extensionless dotenv files such as
    ``.env.example`` (whose suffix is ``.example`` but which is a text file).
    """
    name = Path(norm).name.lower()
    if name.startswith(".env"):
        return True
    return Path(norm).suffix.lower() in _TEXT_EXTENSIONS


def _encoding_violation(raw: bytes) -> str | None:
    if raw.startswith(_BOMS):
        return f"BOM prefix {raw[:3].hex()}"
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        return f"invalid UTF-8 ({exc.reason} at byte {exc.start})"
    return None


def _open_calls_missing_encoding(source: str) -> list[int]:
    """Line numbers of bare text-mode ``open(...)`` calls lacking ``encoding=``."""
    return [
        line
        for line, kind in _implicit_encoding_calls(source)
        if kind in {"open()", "builtins.open()", "io.open()"}
    ]


_SUBPROCESS_TEXT_FUNCS = frozenset(
    {"run", "check_output", "check_call", "call", "Popen"}
)
_IO_MODULES = frozenset({"io", "codecs", "gzip", "builtins"})
_PATH_METHODS = frozenset(
    {"resolve", "absolute", "expanduser", "with_suffix", "with_name", "joinpath"}
)
_PATH_NAME_RE = re.compile(r"(?:^|_)path$")
# (mode_index, encoding_index, binary_default) for each text-open owner.
_OPEN_SPECS: dict[str, tuple[int, int, bool]] = {
    "builtins.open": (1, 3, False),
    "io.open": (1, 3, False),
    "codecs.open": (1, 2, True),
    "gzip.open": (1, 3, True),
    "Path.open": (0, 2, False),
}


def _collect_imports(tree: ast.AST) -> tuple[dict[str, str], dict[str, str]]:
    """Map local names to canonical module/attribute names for tracked imports."""
    module_alias: dict[str, str] = {}
    attr_alias: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in _IO_MODULES | {"pathlib", "subprocess"}:
                    module_alias[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module in (
            _IO_MODULES | {"pathlib", "subprocess"}
        ):
            for alias in node.names:
                if alias.name == "*":
                    continue
                canonical = f"{node.module}.{alias.name}"
                if node.module == "pathlib" and alias.name != "Path":
                    continue
                attr_alias[alias.asname or alias.name] = canonical
    return module_alias, attr_alias


def _canonical_name(
    expr: ast.AST, module_alias: dict[str, str], attr_alias: dict[str, str]
) -> str | None:
    if isinstance(expr, ast.Name):
        return attr_alias.get(expr.id)
    if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
        module = module_alias.get(expr.value.id)
        if module is not None:
            return f"{module}.{expr.attr}"
    return None


def _is_path_expr(
    expr: ast.AST,
    path_names: set[str],
    module_alias: dict[str, str],
    attr_alias: dict[str, str],
) -> bool:
    if isinstance(expr, ast.Name):
        return expr.id in path_names
    if isinstance(expr, ast.Attribute):
        return bool(_PATH_NAME_RE.search(expr.attr)) or expr.attr == "parent"
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div):
        return _is_path_expr(expr.left, path_names, module_alias, attr_alias)
    if isinstance(expr, ast.Call):
        canonical = _canonical_name(expr.func, module_alias, attr_alias)
        if canonical == "pathlib.Path":
            return True
        if (
            isinstance(expr.func, ast.Attribute)
            and expr.func.attr in _PATH_METHODS
            and _is_path_expr(expr.func.value, path_names, module_alias, attr_alias)
        ):
            return True
    return False


def _collect_path_names(
    tree: ast.AST, module_alias: dict[str, str], attr_alias: dict[str, str]
) -> set[str]:
    """Names that refer to pathlib.Path-like objects (receiver of ``.open``)."""
    path_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            args = node.args
            for arg in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
                if _PATH_NAME_RE.search(arg.arg):
                    path_names.add(arg.arg)
    for _ in range(8):
        changed = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                if _is_path_expr(node.value, path_names, module_alias, attr_alias):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id not in path_names:
                            path_names.add(target.id)
                            changed = True
            elif (
                isinstance(node, ast.AnnAssign)
                and node.value is not None
                and isinstance(node.target, ast.Name)
                and _is_path_expr(node.value, path_names, module_alias, attr_alias)
                and node.target.id not in path_names
            ):
                path_names.add(node.target.id)
                changed = True
        if not changed:
            break
    return path_names


def _encoding_ok(node: ast.Call, encoding_index: int) -> bool:
    for kw in node.keywords:
        if kw.arg == "encoding":
            return not (isinstance(kw.value, ast.Constant) and kw.value.value is None)
    if len(node.args) > encoding_index:
        arg = node.args[encoding_index]
        if isinstance(arg, ast.Starred):
            return False
        return not (isinstance(arg, ast.Constant) and arg.value is None)
    return False


def _mode_of(node: ast.Call, mode_index: int) -> str | None:
    mode_arg: ast.expr | None = (
        node.args[mode_index] if len(node.args) > mode_index else None
    )
    for kw in node.keywords:
        if kw.arg == "mode":
            mode_arg = kw.value
    if isinstance(mode_arg, ast.Constant) and isinstance(mode_arg.value, str):
        return mode_arg.value
    return None


def _unencoded_text_open(node: ast.Call, canonical: str) -> bool:
    mode_index, encoding_index, binary_default = _OPEN_SPECS[canonical]
    mode = _mode_of(node, mode_index)
    if isinstance(mode, str) and "b" in mode:
        return False
    if mode is None and binary_default:
        return False
    return not _encoding_ok(node, encoding_index)


def _requests_text_without_encoding(node: ast.Call) -> bool:
    requests_text = any(
        kw.arg in {"text", "universal_newlines"}
        and isinstance(kw.value, ast.Constant)
        and kw.value.value is True
        for kw in node.keywords
    )
    return requests_text and not _encoding_ok(node, 1000)


def _implicit_encoding_calls(source: str) -> list[tuple[int, str]]:
    """Text I/O calls that inherit the platform-default encoding.

    The same Windows locale-encoding bug class recurred three times for bare
    ``open()`` (UTF-16 ``openapi.json`` in ``54a0ac0``, script write in
    ``620040b``, ``vector_cache`` reads in ``753d4f0``), and the same implicit
    default applies to ``Path.read_text``/``write_text``, ``io.open``,
    ``codecs.open``, ``gzip.open`` (text mode), ``Path.open``, and
    ``subprocess(..., text=True)``. Import/local aliases are resolved so
    ``import io as iomod`` or ``from subprocess import run as r`` cannot hide
    an unencoded call, and an explicit ``encoding=None`` positional/keyword is
    treated as missing. Returns ``(line, kind)`` pairs.
    """
    tree = ast.parse(source)
    module_alias, attr_alias = _collect_imports(tree)
    for _ in range(8):
        changed = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                canonical = _canonical_name(node.value, module_alias, attr_alias)
                if canonical is None:
                    continue
                for target in node.targets:
                    if (
                        isinstance(target, ast.Name)
                        and attr_alias.get(target.id) != canonical
                    ):
                        attr_alias[target.id] = canonical
                        changed = True
        if not changed:
            break
    path_names = _collect_path_names(tree, module_alias, attr_alias)

    missing: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        canonical = _canonical_name(func, module_alias, attr_alias)
        if canonical is None and isinstance(func, ast.Name) and func.id == "open":
            canonical = "builtins.open"
        if canonical in _OPEN_SPECS:
            if _unencoded_text_open(node, canonical):
                kind = "open()" if canonical == "builtins.open" else f"{canonical}()"
                missing.append((node.lineno, kind))
            continue
        if canonical is not None and canonical.startswith("subprocess."):
            attr = canonical.split(".", 1)[1]
            if attr in _SUBPROCESS_TEXT_FUNCS and _requests_text_without_encoding(node):
                missing.append((node.lineno, f"subprocess.{attr}(text=True)"))
            continue
        if not isinstance(func, ast.Attribute):
            continue
        attr = func.attr
        if attr == "read_text":
            if not _encoding_ok(node, 0):
                missing.append((node.lineno, "read_text()"))
            continue
        if attr == "write_text":
            if not _encoding_ok(node, 1):
                missing.append((node.lineno, "write_text()"))
            continue
        if (
            attr == "open"
            and _is_path_expr(func.value, path_names, module_alias, attr_alias)
            and _unencoded_text_open(node, "Path.open")
        ):
            missing.append((node.lineno, "Path.open()"))
    return missing


def test_tracked_text_files_are_utf8_without_bom() -> None:
    """Tracked source/docs/config files must be UTF-8 without BOM (54a0ac0)."""
    violations: list[str] = []
    for path in _tracked_text_files():
        norm = path.replace("\\", "/")
        if norm.startswith(_EXCLUDED_PREFIXES):
            continue
        if not _is_utf8_gate_path(norm):
            continue
        full = ROOT / norm
        if not full.is_file():
            continue
        reason = _encoding_violation(full.read_bytes())
        if reason is not None:
            violations.append(f"{norm}: {reason}")
    assert not violations, (
        "Non-UTF-8 or BOM-prefixed tracked text files found:\n"
        + "\n".join(f"  - {v}" for v in violations)
    )


def test_utf8_gate_catches_pre_fix_utf16_openapi() -> None:
    """Prove the encoding check rejects real UTF-16 LE docs/api/openapi.json (54a0ac0^)."""
    raw = subprocess.run(
        ["git", "show", "54a0ac0^:docs/api/openapi.json"],
        cwd=str(ROOT),
        capture_output=True,
        check=True,
    ).stdout
    assert _encoding_violation(raw) is not None


def test_text_io_calls_specify_explicit_encoding() -> None:
    """Text-mode file and subprocess I/O in src/, scripts/ and tests/ sets encoding=.

    Covers bare ``open()``, ``Path.read_text``/``write_text`` and
    ``subprocess(..., text=True)``; platform-default decoding/encoding
    (cp949/cp1252/UTF-16) silently corrupts docs and fixture reads/writes.
    """
    violations: list[str] = []
    for root in (ROOT / "src", ROOT / "scripts", ROOT / "tests"):
        for path in sorted(root.rglob("*.py")):
            lines = _implicit_encoding_calls(path.read_text(encoding="utf-8"))
            if lines:
                rel = path.relative_to(ROOT).as_posix()
                detail = ", ".join(f"line {n}: {kind}" for n, kind in lines)
                violations.append(f"{rel}: {detail}")
    assert not violations, (
        "Text I/O without explicit encoding= found:\n"
        + "\n".join(f"  - {v}" for v in violations)
        + '\nFix: pass encoding="utf-8".'
    )


def test_open_encoding_gate_catches_pre_fix_vector_cache() -> None:
    """Prove the AST check flags real pre-fix open() calls in vector_cache.py."""
    old_src = subprocess.run(
        ["git", "show", "9927dca:src/cache/vector_cache.py"],
        cwd=str(ROOT),
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8")
    lines = _open_calls_missing_encoding(old_src)
    assert len(lines) >= 2, f"expected >=2 unencoded open() calls, got {lines}"


@pytest.mark.parametrize(
    ("revision", "path", "expected_kind"),
    [
        # read_text() without encoding in a test added at 6fad32e.
        (
            "6fad32e",
            "tests/unit/test_flashrank_download_timeout.py",
            "read_text()",
        ),
        # subprocess.run(..., text=True) without encoding in ci_parity preflight.
        (
            "0dc967e^",
            "scripts/maintenance/ci_parity.py",
            "subprocess.run(text=True)",
        ),
        # test-tree open("w")/open() without encoding in the real tracked test.
        (
            "38cae9f",
            "tests/unit/test_cache_signature_index_params.py",
            "open()",
        ),
    ],
)
def test_text_io_encoding_gate_catches_real_pre_fix_sources(
    revision: str, path: str, expected_kind: str
) -> None:
    """The expanded gate flags real historical unencoded I/O sites."""
    source = subprocess.run(
        ["git", "show", f"{revision}:{path}"],
        cwd=str(ROOT),
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8")
    kinds = [kind for _line, kind in _implicit_encoding_calls(source)]
    assert expected_kind in kinds, (
        f"expected {expected_kind!r} in {revision}:{path}, got {kinds}"
    )
