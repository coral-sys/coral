#!/usr/bin/env python3
"""The one form of coral's Rust files, for every program that asks for it: fmt_check.sh, the pre-push hook, ci/joined_files.py and sign_same.py.

A file with a `verus! { .. }` block: verusfmt's combined mode, which lays out the text inside the block and gives the rest to rustfmt. Any other file: rustfmt. Never both checks on one file: where a `verus!`
block stands inside a module, rustfmt alone would move it again. Behind either, wrap_comments puts the prose of `//`, `///` and `//!` within 100 columns. verusfmt is pinned by version and checksum in lint-tools.env and fetched once into the cache of the lint tools; without it nothing passes.

Usage: rust_form.py --check [-j N] [--config-path FILE] FILE..    names each file that is not in its form (exit 1), and each that cannot be read or judged (exit 2)
       rust_form.py --write [-j N] [--config-path FILE] FILE..    puts each file into its form, says what stays over 100 columns, and names a planted control whose text went along. A file whose tokens would change by more than a comma that means nothing stays as it is and is named (exit 2):
                                                                  verusfmt 0.7.5 drops the comma of a one-element tuple type, and changes a string with a `verus!` block in it where a '"' stands before
       rust_form.py --long FILE..                                 the comment lines that stay over 100 columns, counted by what keeps them
       rust_form.py [--path FILE] [--config-path FILE] < TEXT     the form of one text, on stdout; exit 2 and the cause when there is none
The configuration is coral/rustfmt.toml unless named. RUSTFMT and VERUSFMT name other programs (tests)."""
from __future__ import annotations

import argparse
import bisect
import fcntl
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TextIO

HERE = Path(__file__).resolve().parent
# Files that verusfmt cannot read yet, by their path below coral/, each with its reason: rustfmt alone lays them out. One that verusfmt reads must go from here (--check says so).
LEFT = {"std/backends/gpu/src/backend/vendor/raw/run.rs": "a `for x in &y { match .. }` that verusfmt refuses; its one-letter cure changes code that the cards' comparisons rest on"}
STR = r'b?c?r(?P<h>#*)".*?"(?P=h)|[bc]?"(?:\\.|[^"\\])*"|b?\'(?:\\(?:u\{[^}]*\}|x[0-9a-fA-F]{2}|.)|[^\'\\])\''
TOK = re.compile(r"(?P<c>//[^\n]*|/\*)|(?P<s>" + STR + r")|(?P<w>'?\w+)|(?P<p>\S)", re.S)
ENDS = re.compile(r"/\*|\*/")
KEYWORDS = set("return in if match while let mut ref else as box implies break is by requires ensures invariant decreases recommends returns for where".split())
# Before one of these, and behind a `}`, a comma means nothing (but for one-element tuples, looked at apart).
AFTER_COMMA = {")", "]", "}", ">", "|", "{", ";", "requires", "ensures", "recommends", "decreases", "returns", "opens_invariants", "no_unwind", "invariant", "via", "when", "default_ensures",
               "invariant_except_break"}


class NoForm(Exception):
    """Why a text has no form."""


def scan(text: str) -> tuple[list[str], list[str]]:
    """The tokens of `text`, strings whole, and the words of its comments but for verusfmt's own mark `// verus!`. Line comments of one kind behind each other say their kind (`//`, `///`, `//!`) once, and
    once more for each empty line of theirs: where a comment breaks its lines is layout, its kind and its paragraphs are not."""
    out, words, i, kind = [], [], 0, ""
    while m := TOK.search(text, i):
        i = m.end()
        if m["c"] and m["c"] != "/*":
            if m[0].split() != ["//", "verus!"]:
                mark = MARK.match(m[0])[0]
                said = m[0][len(mark):].split()
                words += ([mark] if mark != kind or not said else []) + said
                kind = mark
            continue
        kind = ""
        if m["c"]:
            depth = 1
            while depth and (n := ENDS.search(text, i)):
                depth, i = depth + (1 if n[0] == "/*" else -1), n.end()
            words += text[m.start():i].split()
        else:
            out.append(m[0])
    return out, words


def has_block(text: str) -> bool:
    """Whether a `verus! {` stands in the code of `text`, outside strings and comments."""
    if "verus" not in text:
        return False
    t = scan(text)[0]
    return any(t[k:k + 3] == ["verus", "!", "{"] for k in range(len(t)))


def one_tuples(tokens: list[str]) -> list[int]:
    """Where, counted without commas, a one-element tuple `(x,)` closes."""
    open_, out, n = [], [], 0
    for k, x in enumerate(tokens):
        if x in ("(", "[", "{"):
            before = tokens[k - 1] if k else ""
            arrow = before == ">" and k > 1 and tokens[k - 2] in "-="
            called = not arrow and ((re.match(r"\w", before) and before not in KEYWORDS) or before in (")", "]", ">", "!", "@", "?"))
            open_.append([0, called])
        elif x in (")", "]", "}") and open_:
            commas, called = open_.pop()
            if x == ")" and not called and commas == 1 and tokens[k - 1] == ",":
                out.append(n)
        elif x == "," and open_:
            open_[-1][0] += 1
        n += x != ","
    return out


def more_than_layout(old: str, new: str) -> str:
    """What differs between two texts besides layout and commas that mean nothing; empty when nothing does."""
    (a, said), (b, says) = scan(old), scan(new)
    if one_tuples(a) != one_tuples(b):
        return "a one-element tuple gains or loses its comma"
    if said != says:
        return "a comment"
    i = j = 0
    while i < len(a) or j < len(b):
        x, y = a[i] if i < len(a) else None, b[j] if j < len(b) else None
        if x == y:
            i, j = i + 1, j + 1
        elif y == "," and (x in AFTER_COMMA or b[j - 1] == "}"):
            j += 1
        elif x == "," and (y in AFTER_COMMA or a[i - 1] == "}"):
            i += 1
        else:
            return f"`{' '.join(a[max(0, i - 6):i + 6])[:200]}` would be `{' '.join(b[max(0, j - 6):j + 6])[:200]}`"
    return ""


# Verus's post-state `final(x)` broken over lines, `final(\n self,\n )`: the Verus parser refuses it, and with it the whole file, and so does verusfmt. Such text comes from an edit of `old(\n self,\n )`, a
# form that verusfmt writes and Verus reads. Its code goes to verusfmt whole, and whatever comes back is whole too, so a line never ends inside `final(..)`.
FINAL = re.compile(r"(?<![\w.])final\(\s*([\w.@]+)\s*,?\s*\)")


def whole_final(text: str) -> str:
    """`text` with each `final(x)` of its code on one line and without a comma; comments and strings stay."""
    if "final" not in text:
        return text
    prose, i = [], 0
    while m := TOK.search(text, i):
        i = m.end()
        if m["c"] == "/*":
            depth = 1
            while depth and (n := ENDS.search(text, i)):
                depth, i = depth + (1 if n[0] == "/*" else -1), n.end()
        if m["c"] or m["s"]:
            prose.append((m.start(), i))
    starts = [a for a, _ in prose]

    def one(m: re.Match) -> str:
        k = bisect.bisect_right(starts, m.start()) - 1
        return m[0] if k >= 0 and m.start() < prose[k][1] else f"final({m[1]})"

    return FINAL.sub(one, text)


# ---------------------------------------------------------------- the width of comments
WIDTH = 100
MARK = re.compile(r"///(?!/)|//!|//")
# A comment, or a string or a character, in which `//` is none. A lifetime is no match.
PIECE = re.compile(r"//[^\n]*|/\*|" + r'(?<!\w)b?c?r(?P<h>#*)".*?"(?P=h)|"(?:\\.|[^"\\])*"|\'(?:\\(?:u\{[^}]*\}|x[0-9a-fA-F]{2}|.)|[^\'\\])\'', re.S)
# Text that a tool reads, each with who reads it. From such a line to the end of its paragraph a comment stays as it was written.
READ = {
    r"verus-lint:": "verus-lint: the allowed rule and its reason, on the line above the item",
    r"Trust assumption `": "verus-lint, rule trust-items-one-assumption",
    r"\bSAFETY\b": "clippy (undocumented_unsafe_blocks)",
    r"could-be-proved:": "tools/could_be_proved.py",
    r"@generated|(?:begin|end) generated": "the generators of a part of a file",
    r"\btrust:|requires-only|\brlimit:|\bcoral_mut\b|-\*-": "the check's question whether a request changes prose alone: such a comment is none",
}
TOOL = re.compile("|".join(READ))
# Files whose whole text a committed digest is of, by their path below coral/: a wrapped comment would move the digest, and with it what the contracts say.
DIGESTED = re.compile(r"(?:^|/)(?:tests/cpu-kernels/src/(?:(?!(?:aux_inputs|block_need|build|code|lib|unsent)\.rs$)[^/]+|aux_inputs/(?!builds|contracts|encoder)[^/]+)|tools/operator-values/src/(?:lib|math))\.rs$")   # tests/cpu-kernels/src/code.rs
# A file whose first comment says so was written by a program, which wraps what it writes, or is under somebody's licence.
WRITTEN = re.compile(r"\bGenerated (?:by|from)\b|\b(?:Reg|G)enerated, never edited|@generated|\bCopyright\b|SPDX-License-Identifier")
FENCE = re.compile(r"\s*(`{3,}(?=[^`]*$)|~{3,})")
ITEM = re.compile(r"(\s*)([-*+]|(\d{1,9})[.)])(\s+)(?=\S)")
RULE = re.compile(r"\s*([-*_=])\s*(?:\1\s*)*$")
HEADING = re.compile(r"\s*#{1,6}(?:\s|$)")
LINK = re.compile(r"\s*\[[^\]]+\]:\s+\S+(?:\s+(?:\"[^\"]*\"|'[^']*'|\([^()]*\)))?\s*$")
HTML = re.compile(r"\s*(?:<!--|</?(?:div|p|table|t[rdh]|thead|tbody|ul|ol|li|pre|details|summary|h[1-6]|br|hr|blockquote|center|dl|d[dt])\b|</?[a-z][\w-]*(?:\s[^<>]*)?>\s*$)")
ROW = re.compile(r"\s*\|")
DELIMITER = re.compile(r"\s*\|?\s*:?-+:?\s*(?:\|\s*:?-*:?\s*)+$")
# A word that would be more than a word at the start of a line: a list item, a heading, a rule, a quote, a table, a tag, a fence, the target of a link.
STARTS = re.compile(r"[-*+]$|\d{1,9}[.)]$|#{1,6}$|[=_*-]+$|[>|]|</?[a-zA-Z!]|:?-+:?\||`{3}|~{3}|\[[^\]]+\]:")
SPAN = re.compile(r"(?<!`)(`+)(?!`).+?(?<!`)\1(?!`)|\[[^\[\]]+\](?:\([^()\s]*\)|\[[^\[\]]*\])?")
WHOLE = 60  # a code span or a link of at most so many letters is not broken


def pieces(said: str) -> list[str]:
    """The parts of a paragraph between which a line may end."""
    whole: set[int] = set()   # spaces that stay: those of a short span, and rows of them in a long one
    for m in SPAN.finditer(said):
        whole |= {k for k in range(m.start(), m.end()) if said[k] == " " and (len(m[0]) <= WHOLE or " " in (said[k - 1], said[k + 1:k + 2]))}
    out, last = [], 0
    for m in re.finditer(r" +", said):
        if whole.isdisjoint(range(*m.span())):
            out.append(said[last:m.start()])
            last = m.end()
    joined: list[str] = []
    for x in out + [said[last:]]:
        if joined and (STARTS.match(x) or joined[-1].endswith("\\")):
            joined[-1] += " " + x
        else:
            joined.append(x)
    return joined


def fill(lines: list[str], first: str, then: str) -> list[str]:
    """`lines` (without their prefixes) as one text in lines of at most WIDTH columns; a line that ends in a hard break ends there."""
    out: list[str] = []
    part: list[str] = []
    for k, x in enumerate(lines):
        hard = "  " if x.endswith("  ") else ""
        part.append(x.strip())
        if k + 1 < len(lines) and not hard and not x.endswith("\\"):
            continue
        words, now = pieces(" ".join(part)), ""
        for j, w in enumerate(words):
            if now and len(now) + 1 + len(w) + (len(hard) if j + 1 == len(words) else 0) > WIDTH:
                out.append(now)
                now = then + w
            else:
                now = now + " " + w if now else (then if out else first) + w
        out.append(now + hard)
        part = []
    return out


def wrap_block(lines: list[str], indent: str, mark: str, left: Counter) -> list[str]:
    """Comment lines of one kind behind each other, wrapped. Markdown is read as rustdoc reads it, in plain comments too; what is no prose stays."""
    out: list[str] = []
    head, doc = indent + mark, mark != "//"
    said = [x[len(head):] for x in lines]
    base = min((len(x) - len(x.lstrip()) for x in said if x.strip()), default=0)
    fence, stays = "", ""   # an open fence; why each line stays up to the end of its paragraph
    lists: list[int] = []   # where the text of each open list item begins
    unit: list[str] = []    # lines of the open paragraph that are filled together
    first = then = ""
    open_ = False           # whether a paragraph is open, which few marks of Markdown interrupt

    def end() -> None:
        # Lines before the first long one keep their breaks.
        k = next((k for k, x in enumerate(unit) if len(x) > WIDTH), None)
        if k is not None:
            texts = [x[len(head if j else first):] for j, x in enumerate(unit)]
            if any(re.search(r"\S {3,}\S", x) for x in texts[k:]):
                left["columns made of spaces"] += sum(len(x) > WIDTH for x in unit)
            else:
                unit[k:] = fill(texts[k:], then if k else first, then)
                left["one long word"] += sum(len(x) > WIDTH for x in unit)
        out.extend(unit)
        unit.clear()

    def keep(line: str, why: str) -> None:
        end()
        left[why] += len(line) > WIDTH
        out.append(line)

    for line, body, below in zip(lines, said, said[1:] + [""]):
        at = len(body) - len(body.lstrip())
        if fence:
            keep(line, "fenced code")
            if re.fullmatch(rf"\s*{re.escape(fence[0])}{{{len(fence)},}}\s*", body):
                fence = ""
            continue
        if not body.strip():
            keep(line, "")
            open_, stays = False, ""
            continue
        if m := FENCE.match(body):
            keep(line, "fenced code")
            fence, open_, stays = m[1], False, ""
            continue
        if TOOL.search(body):
            stays = "read by a tool"
        elif not stays and (ROW.match(body) or ("|" in body and DELIMITER.match(below))):
            stays = "a table"
        elif not stays and not open_ and HTML.match(body):
            stays = "HTML"
        elif not stays and body.lstrip()[0] == ">":
            stays = "a quote"
        if stays:
            keep(line, stays)
            open_ = True
            continue
        if at == 0:
            keep(line, "no space behind the slashes")
            continue
        if not open_ or not doc:
            while lists and at < lists[-1]:
                lists.pop()
            if at - (lists[-1] if lists else base) >= 4 and not (unit and at == len(then) - len(head)):
                keep(line, "indented code")
                continue
        if HEADING.match(body) or RULE.match(body) or (not open_ and LINK.match(body)):
            keep(line, "a heading or the target of a link")
            open_ = False
            continue
        m = ITEM.match(body)
        if m and (not open_ or not m[3] or m[3] == "1" or lists):
            end()
            lists = [x for x in lists if x <= at] + [m.end()]
            first, then = head + m[0], head + " " * m.end()
        elif not (unit and (at == len(then) - len(head) or (doc and lists and at < lists[-1]))):
            end()
            first = then = head + body[:at]
        unit.append(line)
        open_ = True
    end()
    return out


def wrapped(text: str, path: str = "") -> tuple[str, Counter]:
    """`text`, of the file `path`, with its comments wrapped, and how many comment lines stay over WIDTH columns, by what keeps them."""
    lines, left, i = text.split("\n"), Counter(), 0
    if not any(len(x) > WIDTH and "//" in x for x in lines):
        return text, left
    if DIGESTED.search(path):
        return text, Counter({"in a text with a committed digest": sum(len(x) > WIDTH and x.lstrip().startswith("//") for x in lines)})
    own: dict[int, tuple[str, str]] = {}   # the lines that are a line comment and nothing else: indentation and kind
    row = seen = 0
    while m := PIECE.search(text, i):
        row, seen, i = row + text.count("\n", seen, m.start()), m.start(), m.end()
        if m[0] == "/*":
            depth = 1
            while depth and (n := ENDS.search(text, i)):
                depth, i = depth + (1 if n[0] == "/*" else -1), n.end()
            if depth:
                break
        elif m[0].startswith("//"):
            before = lines[row][:len(lines[row]) - len(m[0])]
            if before.strip():
                left["behind code"] += len(lines[row]) > WIDTH
            elif m[0].startswith("////"):
                left["four slashes"] += len(lines[row]) > WIDTH
            else:
                own[row] = (before, MARK.match(m[0])[0])
    top = next(k for k, x in enumerate(lines) if x.strip())
    out: list[str] = []
    n = 0
    while n < len(lines):
        k = n
        while k in own and own[k] == own[n]:
            k += 1
        block = lines[n:k]
        if n == top and any(WRITTEN.search(x) for x in block):
            return text, Counter({"written by a program or under a licence": sum(len(lines[r]) > WIDTH for r in own)})
        if any(len(x) > WIDTH for x in block):
            block = wrap_block(block, *own[n], left)
        out += block or [lines[n]]
        n = max(k, n + 1)
    return "\n".join(out), +left


def wrap_comments(text: str, path: str = "") -> str:
    """`text` with the prose of its line comments within WIDTH columns, their indentation counted. Code, strings and block comments are never touched.

    Only a paragraph with a line over the limit is wrapped, from that line to its end; every other break stays. A list item goes on under its text, so rustdoc shows the same.
    Not wrapped, and counted by --long: a comment behind code on its line (it would have to move, or the code); what a tool reads (READ); fenced and indented code, tables, columns made of spaces, HTML,
    quotes, headings and the targets of links; a single word that is longer, such as a URL; a file that a program wrote, that is under a licence or that a committed digest is of (DIGESTED, by its `path`)."""
    return wrapped(text, path)[0]


CONTROLS = "config/planted-faults"   # below coral/: a file for each planted control
FILE = re.compile(r'(?m)^file = "([^"]+)"')   # the source that an edit of a planted control changes, by its path below coral/


def carried(said: str, texts: dict[str, tuple[str, str]], name: str) -> str:
    """`said`, the file `name` of a planted control (config/planted-faults/), which names the text that it replaces. Where the wrap broke a comment's lines inside that text, the control gets the text as it stands
    now. `texts`: each source that it edits, before and after the wrap."""
    new = said
    for file in {f for f in FILE.findall(said) if f in texts} if "//" in said else ():
        old, now = texts[file]
        for m in re.finditer(r"(?ms)^replace = ('''|\"\"\")\n?(.*?)\1", said):
            was = m[2]
            if "//" not in was or old.count(was) != 1 or now.count(was) == 1:
                continue
            words = [re.escape(w) for w in was.split() if not MARK.fullmatch(w)]
            stands = [x[0] for x in re.finditer(r"(?:\s|(?<=\s)//[/!]?(?=\s))+".join(words), now)]
            if len(stands) != 1:
                raise NoForm(f"{name}: the text that it replaces does not stand in {file} once after the wrap")
            new = new.replace(was, was[:len(was) - len(was.lstrip())] + stands[0] + was[len(was.rstrip()):])
    return new


def with_controls(changed: dict[Path, tuple[str, str]]) -> list[Path]:
    """The planted controls' files that go along (`carried`) with `changed`, each a file's text before and after; it writes them."""
    out, roots = [], {}
    for p, texts in changed.items():
        if root := next((d for d in p.resolve().parents if (d / CONTROLS).is_dir()), None):
            roots.setdefault(root, {})[p.resolve().relative_to(root).as_posix()] = texts
    for root, texts in roots.items():
        for q in sorted((root / CONTROLS).glob("*.toml")):
            said = q.read_text()
            if (new := carried(said, texts, q.name)) != said:
                q.write_text(new)
                out.append(q)
    return out


def verusfmt() -> str:
    """The pinned verusfmt's path, fetched once a checksum."""
    if named := os.environ.get("VERUSFMT"):
        return named
    pins = dict(re.findall(r"^(VERUSFMT_\w+)=(\S+)", (HERE / "lint-tools.env").read_text(), re.M))
    root = Path(os.environ.get("CI_CACHE_DIR") or Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "coral-stack") / "tools"
    home = root / f"verusfmt-{pins['VERUSFMT_SHA256'][:16]}"
    if not (home / "verusfmt").exists():
        root.mkdir(parents=True, exist_ok=True)
        with open(root / "verusfmt.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (home / "verusfmt").exists():
                with tempfile.TemporaryDirectory(dir=root) as t:
                    print(f"rust_form: fetching verusfmt {pins['VERUSFMT_VERSION']} (once)", file=sys.stderr)
                    got = Path(t, "a.tar.xz")
                    with urllib.request.urlopen(pins["VERUSFMT_URL"], timeout=60) as r:
                        got.write_bytes(r.read())
                    if hashlib.sha256(got.read_bytes()).hexdigest() != pins["VERUSFMT_SHA256"]:
                        raise NoForm("the archive of verusfmt is not the pinned one (VERUSFMT_SHA256 in lint-tools.env)")
                    with tarfile.open(got) as tar:
                        one = next(m for m in tar if m.isfile() and m.name.split("/")[-1] == "verusfmt")
                        Path(t, "new").mkdir()
                        Path(t, "new/verusfmt").write_bytes(tar.extractfile(one).read())
                    Path(t, "new/verusfmt").chmod(0o755)
                    shutil.rmtree(home, ignore_errors=True)
                    os.rename(Path(t, "new"), home)
    return str(home / "verusfmt")


class Form:
    """The two formatters over one configuration. verusfmt takes rustfmt from PATH and the configuration from the folder it runs in, so it gets a folder with both."""

    def __init__(self, config: Path):
        self.dir = tempfile.TemporaryDirectory()
        self.rustfmt = os.environ.get("RUSTFMT") or subprocess.run(["rustup", "which", "rustfmt"], cwd=HERE.parent, capture_output=True, text=True).stdout.strip() or shutil.which("rustfmt")
        if not self.rustfmt:
            raise NoForm("no rustfmt")
        Path(self.dir.name, "bin").mkdir()
        os.symlink(os.path.abspath(self.rustfmt), Path(self.dir.name, "bin/rustfmt"))
        shutil.copy(config, Path(self.dir.name, "rustfmt.toml"))
        self.env = dict(os.environ, PATH=f"{self.dir.name}/bin:{os.environ.get('PATH', '')}")
        self.verusfmt = None

    def run(self, args: list[str], text: str) -> str:
        """What a formatter makes of `text`; an empty answer to a text is a failure too."""
        r = subprocess.run(args, input=text.encode(), capture_output=True, cwd=self.dir.name, env=self.env)
        if r.returncode or (text.strip() and not r.stdout):
            raise NoForm(" ".join(r.stderr.decode(errors="replace").split())[:600] or f"exit {r.returncode}")
        return r.stdout.decode()

    def of(self, text: str, path: str = "") -> tuple[str, str]:
        """The form of `text`, its comments wrapped, and the program that laid it out."""
        out, by = self.laid_out(text, path)
        new = wrap_comments(out, path)
        if new != out and (why := more_than_layout(out, new)):
            raise NoForm(f"wrapping its comments would change more than their lines: {why}")
        return new, by

    def laid_out(self, text: str, path: str) -> tuple[str, str]:
        """What the formatter makes of `text`, and which one it is."""
        left = next((f for f in LEFT if ("/" + path).endswith("/" + f)), None)
        if has_block(text) and not left:
            self.verusfmt = self.verusfmt or verusfmt()
            return self.verus(["--edition", "2021"], text), "verusfmt"
        return self.run([self.rustfmt, "--edition", "2021"], text), "left" if left else "rustfmt"

    def changed(self, text: str) -> str:
        """What verusfmt's own part, the text inside `verus!`, would change of `text` besides its layout. rustfmt's part is trusted, as everywhere: it puts braces around the body of a closure, for one."""
        self.verusfmt = self.verusfmt or verusfmt()
        return more_than_layout(text, self.verus(["--verus-only"], text))

    def verus(self, args: list[str], text: str) -> str:
        """What verusfmt makes of `text`, each `final(x)` whole before and after (whole_final)."""
        return whole_final(self.run([self.verusfmt, *args], whole_final(text)))


def files(form: Form, paths: list[str], write: bool, jobs: int) -> int:
    """--check and --write over `paths`; every path is counted under the program that judged it."""
    if any(has_block(Path(p).read_text()) for p in paths):
        form.verusfmt = verusfmt()   # once, before the threads

    texts: dict[Path, tuple[str, str]] = {}

    def one(p: str) -> tuple[str, str]:
        try:
            old = Path(p).read_text()
            new, by = form.of(old, p)
            if by == "left" and has_block(old) and not write:
                try:
                    form.run([form.verusfmt, "--verus-only"], old)
                    return "none", f"{p}: verusfmt reads this file now: take it out of LEFT in rust_form.py"
                except NoForm:
                    pass
            if new == old:
                return by, ""
            if not write:
                return by, p
            if by == "verusfmt" and (why := form.changed(old)):
                return "none", f"{p}: stays as it is, for more than its layout would change: {why}"
            Path(p).write_text(new)
            texts[Path(p)] = (old, new)
            return by, p
        except (NoForm, OSError, UnicodeDecodeError) as e:
            return "none", f"{p}: {e}"

    with ThreadPoolExecutor(jobs) as pool:
        got = list(pool.map(one, paths))
    count = {by: sum(g[0] == by for g in got) for by in ("verusfmt", "rustfmt", "left", "none")}
    assert sum(count.values()) == len(paths)
    print(f"rust_form: {len(paths)} files: {count['verusfmt']} by verusfmt, {count['rustfmt']} by rustfmt, {count['left']} with a verus! block left to rustfmt, {count['none']} not judged", file=sys.stderr)
    for by, said in got:
        if by == "none":
            print("rust_form: " + said, file=sys.stderr)
        elif said:
            print(said)
    if write:
        for q in with_controls(texts):
            print(q)
        long_lines([p for p, (by, _) in zip(paths, got) if by != "none"], sys.stderr)
    return 2 if count["none"] else 1 if not write and any(s for by, s in got) else 0


def long_lines(paths: list[str], to: TextIO) -> int:
    """--long, and the end of --write: what stays over WIDTH columns, by what keeps it."""
    left, among = Counter(), Counter()
    for p in paths:
        got = wrapped(Path(p).read_text(), p)[1]
        left += got
        among.update(got.keys())
        if got:
            print(f"{p}: " + ", ".join(f"{c} {why}" for why, c in got.most_common()), file=to)
    print(f"rust_form: {sum(left.values())} comment lines over {WIDTH} columns stay: " + "; ".join(f"{c} {why} ({among[why]} files)" for why, c in left.most_common()), file=sys.stderr)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    how = ap.add_mutually_exclusive_group()
    how.add_argument("--check", action="store_true")
    how.add_argument("--write", action="store_true")
    how.add_argument("--long", action="store_true")
    ap.add_argument("-j", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--config-path", type=Path, default=HERE.parent / "rustfmt.toml")
    ap.add_argument("--path", default="", help="the text's path, for the files named in LEFT")
    ap.add_argument("files", nargs="*")
    a = ap.parse_args()
    if a.long:
        return long_lines(a.files, sys.stdout)
    try:
        form = Form(a.config_path)
        if a.check or a.write:
            return files(form, a.files, a.write, a.j)
        text = sys.stdin.buffer.read().decode()
        new, by = form.of(text, a.path)
        if by == "verusfmt" and new != text and (why := form.changed(text)):
            raise NoForm(f"more than its layout would change: {why}")
        sys.stdout.buffer.write(new.encode())
        return 0
    except (NoForm, OSError) as e:
        print(f"rust_form: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
