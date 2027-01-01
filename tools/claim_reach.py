"""Every definition a claim reads (spec fns, consts, structs, enums, type aliases), across the crates, by full path (`crate::module::[Type::]name`), at one git revision.

`Tree(git_dir, rev).reach(roots)` starts from the roots in tools/claim_roots.toml and follows each name a definition
uses. A name is resolved by the file's `use` lines, re-exports, globs and its own module. A name the text gives no
owner for (a method call `x.f(..)`, `x@`, a trait-generic call `T::f(..)`) is followed to EVERY definition of that name that it may mean:
of a crate that the caller's crate depends on, or an impl of a trait wherever it is; for a method call, no free fn. But a
method an `impl Type` block defines (no trait's) only once `Type` itself is reached: calling it takes a value of that
type, and one gets into the claim only through a definition that names the type. And where the signature says that `x` is of a type of ours
which has a method `f` of its own, `x.f(..)` is that one, as in Rust, and no trait's (`_receiver`). A string names nothing. The
result is a superset of what the claim reads, so an edit is never missed. A name the repository defines nowhere is followed
no further when the text says why (a local, a generic, an enum's variant, a trait, an import from another library) or
claim_roots.toml lists it under `outside`; any other is in `unknown`, which the caller must refuse. A macro of ours is a definition too,
`name!`, read also where it is used; a spec fn that a `macro_rules!` of the same file generates is read as the text of its call and of the
macro. A call by a trait's name reads every impl of it. What an impl that a macro of ours writes holds is read with the macro and with each call of
it outside tests, `name!()`: a call's names are those of the place where it stands (`_writers`).

`unread`: what the text shows and this walk does not follow, for the caller to refuse: one name imported by two paths, `when_used_as_spec`, a
`spec_index` or another operator's fn, a macro that writes a spec fn its call does not name or that another file calls, a `#[path]` module
beside a file of its plain name, a `path =` in a root or to a root's file, an import of ours that leads to nothing, a crate under another name.

`turned(t0, a, t1, b)`: the names in one definition's text that stand for another thing at the second revision. `strange(old, new)`: what
changed in a file outside all that is named here. `axioms`: the broadcast fns that are assumed and that no trust assumption names.

`shown()`: every fn that a server's root (a crate of ROOTS) shows, found and not listed.

`above(name)`: every fn that uses the theorem `name`, directly or through another such fn: what they ask and give is said of the
claim, so each is a root, and so is the trait's fn where an impl's uses it.

`open_statements(names)`: the fns without a body of each trait that one of these fns takes a type parameter of (`S: Lines`), when the trait has proof
fns only: what it is proved from and nobody has proved. An impl changes nothing: whether it is for the arguments that count, the text does not say. A
proof takes its fn out of the trait. A trait with code or words of its own (`Backend`) is one that types implement: it is read so only while none does.
An impl in a `macro_rules!` counts as one where Verus reads it, in the macro's own `verus!`, and where a call outside tests has it written, itself or
through another macro (`_called`). It counts only when no other arm of the macro may take that call (`takes`).

Not read: an exec fn's body or contract (but a root's, which is read too where `call_ensures(Owner::f, ..)` names it, and a trait's, where
`call_ensures(T::f, ..)` names it through a type parameter), and a method
(`x.f(..)`) whose name nothing here defines. A planted control's definition (`cfg(all(feature = "mutant", coral_mut = "mut-.."))`) is no definition.
"""

from __future__ import annotations

import bisect
import contextlib
import posixpath
import re
import subprocess
import tempfile
import tomllib
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from functools import lru_cache
from pathlib import Path

# What is read. A folder that is not there yet holds nothing. The three crates of tests/ hold proofs and trusted code: the simulated device, its backend and the block-diffusion plugins.
DIRS = ("coral/core", "coral/std", "coral/support", "coral/graph", "coral/plan", "coral/runtime", "coral/server", "coral/engines",
        "coral/tests/block-diffusion-plugins", "coral/tests/simulated-backend", "coral/tests/simulated-driver",
        "coral/tests/witness/tpu-root")  # the last: the theorems whose `requires` is what is believed of a mesh (claim_roots.toml, `believed`)
WORKSPACE = "coral/Cargo.toml"  # may give a crate another name
TRUST_ASSUMPTIONS = "coral/trust/assumptions/"
ROWS = "coral/core/spec/premises/"  # one row per premise of the claim
# Where a commit from before the folder's move keeps its files. They are read under today's path, so a row that only moved is no change and one edited as it
# moved is. A commit with a file at today's place is read there alone.
EARLIER = {TRUST_ASSUMPTIONS: ("coral/trust/rows/", "coral/core/tcb/TRUSTED.d/"), ROWS: ("coral/core/verify/premises/", "coral/core/verify/premises.d/")}  # the newest first
# The folders of rules that moved to config/, each with its earlier place. Who reads a commit from before the move finds a file there, and calls it by its place of
# today (as_today): so a file that only moved is no change.
MOVED_FOLDERS = {
    "coral/config/layers": "coral/strata.d",
    "coral/config/lint-rules": "coral/verus-lint.d",
    "coral/config/planted-faults": "coral/.verus-mutants.d",
}


def as_today(path: str) -> str:
    """Today's place of a file that an older commit has in one of MOVED_FOLDERS; any other path is its own."""
    return next((now + path[len(was):] for now, was in MOVED_FOLDERS.items() if path.startswith(was + "/")), path)


def as_before(path: str) -> str:
    """Where a commit from before the move has the file `path` of one of MOVED_FOLDERS; any other path is its own."""
    return next((was + path[len(now):] for now, was in MOVED_FOLDERS.items() if path.startswith(now + "/")), path)


# The config that names each folder.
ROOTS_OF = {"coral/config/layers": "coral/strata.toml", "coral/config/lint-rules": "coral/verus-lint.toml", "coral/config/planted-faults": "coral/.verus-mutants.toml"}


def home(now: str, files: Iterable[str], need: str = "") -> str | None:
    """Where the folder `now` of MOVED_FOLDERS stands in a tree that has the `files`: at its place of today, at its earlier one, or None at neither. The .toml files right in it alone count, which are
    all that the tools read. The move of a folder is one commit, so files at both places are an error, which says where each goes; so are files at neither, when `need` says who has them."""
    was, files = MOVED_FOLDERS[now], [x for x in files if x.endswith(".toml") and not x.endswith("/.toml")]
    here, left = (sorted(x for x in files if posixpath.dirname(x) == at) for at in (now, was))
    if here and left:
        raise RuntimeError(f"{was} moved to {now}, and no tool reads what stands at the old place. Move each file to the new one (git mv {left[0]} {as_today(left[0])}): "
                           + ", ".join(left[:8]) + (f" and {len(left) - 8} more" if len(left) > 8 else ""))
    if need and not here and not left:
        raise RuntimeError(f"no .toml file stands in {now}, nor in {was}, its earlier place, and {need}")
    return now if here else was if left else None


def homes(top: Path, rev: str, base: str = "", whole: bool = True) -> dict[str, str | None]:
    """{folder of MOVED_FOLDERS: where commit `rev` has it} (home). What the commit `base` has, `rev` needs. `top`: the repository, or its folder coral/ when not `whole`."""
    asked = [x if whole else x.removeprefix("coral/") for pair in MOVED_FOLDERS.items() for x in pair]
    p = subprocess.run(["git", "-C", str(top), "ls-tree", "-z", "--name-only", *(["--full-tree"] if whole else []), rev, "--", *(f"{x}/" for x in asked)], capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"git ls-tree {rev} failed: {p.stderr.decode(errors='replace').strip()}")
    files = [x if whole else f"coral/{x}" for x in p.stdout.decode(errors="surrogateescape").split("\0") if x]
    had = homes(top, base, whole=whole) if base else {}
    return {now: home(now, files, f"{base[:12]} has some" if had.get(now) else "") for now in MOVED_FOLDERS}

STRING = re.compile(r'(?<!\w)[bc]?r(#*)".*?"\1|"(?:\\.|[^"\\])*"|\'(?:\\.[^\']*|[^\'\\])\'', re.S)  # a raw one, whose `\` is no escape, first
NOISE = re.compile(r"//[^\n]*|/\*.*?\*/|" + STRING.pattern, re.S)
SPEC_FN = re.compile(r"\bspec(?:\([^)]*\))?\s+fn\s+(\w+)")
RECEIVER = re.compile(r"(?<![\w.:$@)\]>?])([a-z_]\w*)((?:\s*\.\s*\d+)*)\s*\Z")  # what stands before the `.` of a call: `x` or `x.0.1`
USE = re.compile(r"^[ \t]*(?:pub(?:\([^)]*\))?\s+)?use\s+([^;]+);", re.M)
VIS = r"[ \t]*(?:pub(?:\([^)]*\))?\s+)?"
# (the item from its keyword on, what may stand before that on its line): `starts` finds the keyword first, half the time of a
# pattern tried at every line.
DATA = (re.compile(r"\b(struct|enum|union|type|const)\s+(?!(?:fn|unsafe|async|extern)\b)([A-Za-z]\w*)"),  # a `const fn` is no const
        re.compile(VIS + r"(?:(?:open|closed|uninterp|broadcast|ghost|tracked|spec|exec|proof)\s+)*"))
BLOCK = re.compile(r"\b(impl|trait|mod)\b((?:[^][{};]|\[(?:[^][]|\[[^][]*\])*\])*)\{"), re.compile(VIS + r"(?:unsafe\s+)?")
NAME = re.compile(r"((?<!\.)\.\s*)?(?<![\w'])([A-Za-z_]\w*(?:\s*::\s*(?:<[^()]*?>\s*::\s*)?[A-Za-z_]\w*)*)(\s*(?:::\s*<[^()]*?>)?\s*\()?|(@)")
EXTERNAL = {"vstd", "std", "core", "alloc", "builtin", "verus_builtin", "clippy"}  # `clippy`: whose lints an attribute on a field names; a module of ours by that name is found first
NO_GHOST = re.compile(r"#\[cfg\((?:not\(verus_keep_ghost\)|all\(feature = \"mutant\", coral_mut = \"mut-[^\"]*\"\))\)\]\s*\Z")
# The start of a cfg that only a planted control turns on, with or without spaces: `cfg(not(..))` marks clean code.
CONTROL = r'cfg\((?:any\(|all\()?\s*all\(\s*feature\s*=\s*"mutant",\s*coral_mut\s*=\s*"mut-'
FN = re.compile(r"^([ \t]*)(?:[a-z]+(?:\([^)\n]*\))? +)*fn (\w+)", re.M)
ANY_FN = re.compile(r"^([ \t]*)(?:#\[[^\n]*\]\s*)?(?:(?:[a-z]+(?:\([^)\n]*\))?|\"[^\"\n]*\") +)*fn (\w+)", re.M)
BINDS = re.compile(r"\s*=(?![=>])")
MACRO = re.compile(r"^[ \t]*macro_rules!\s*(\w+)\s*\{", re.M)
AS = re.compile(r"\sas\s")
ANY_USE = re.compile(r"\buse\s[^;]*;")  # a `use` wherever it stands: in a macro's text too
RENAME = re.compile(r"\b(\w+)\s+as\s+(\w+)")
ARM = re.compile(r"[\s;]*([(\[{])")  # the pattern of a macro's arm, and what it writes
WRITES = re.compile(r"\s*=>\s*([(\[{])")
KIND = re.compile(r"(\$\s*\w+\s*:\s*)(block|expr|expr_2021|ident|item|lifetime|literal|meta|pat|pat_param|path|stmt|tt|ty|vis)\b")
MACRO_CALL = re.compile(r"^[ \t]*(\w+)!\s*[({\[]", re.M)
MACRO_USE = re.compile(r"\b(\w+)!\s*[({\[]")
CALLED = re.compile(r"(?<![\w$:])(?:::\s*)?((?:\$?\w+\s*::\s*)*)(\w+)\s*!\s*(?=[({\[])")  # a macro's call by any path, up to its bracket
# A `}` before one of these closes an expression or a pattern of a clause, not a fn's body.
GOES_ON = re.compile(r"\s*(?:(?:else|matches|is|as|implies|and|or|has|via|when|where|requires|recommends|ensures|returns|decreases|opens_invariants|no_unwind)\b|[^\s\w#}$/)])")
# What Verus calls without its name in the text: `x[i]` and the operators.
UNNAMED = re.compile(r"\bwhen_used_as_spec\b|\bspec\s+fn\s+spec_(?:index|neg|add|sub|mul|lt|le|gt|ge|eq|shl|shr|bitand|bitor|bitxor|euclidean_or_real_div|euclidean_mod)\b")
AXIOM = re.compile(r"\bbroadcast\s+(axiom\s+|proof\s+)?fn\s+(\w+)")
CLAUSE = re.compile(r"(?:[,=<>&|+\-*/%!~]|\b(?:requires|recommends|ensures|decreases|returns|implies|and|or))\s*\Z")  # no item of a block begins after one of these
MODS = re.compile(r"\bpub(?:\([^)]*\))?|\b(?:open|closed|uninterp|broadcast|ghost|tracked|spec|exec|proof|unsafe|default)\b(?!\s*fn\b)")
ATTR = re.compile(r"#!?\[(?:[^][]|\[(?:[^][]|\[[^][]*\])*\])*\]")
# What stands in one pair of brackets, one more pair and strings in it. A `cfg_attr` is quiet when all that it sets is an `allow`: a `cfg`, a path or `external_body` can stand beside one.
INNER = r'(?:[^()"]|"(?:\\.|[^"\\])*"|\((?:[^()"]|"(?:\\.|[^"\\])*"|\([^()]*\))*\))*'
# Attributes that change no meaning: of the compiler, of planted controls, of how a proof is found. `external_body` has a gate of its own.
QUIET = re.compile(r"#!?\[(?:trigger|auto|(?:allow|expect|deny|warn|derive|inline|must_use|doc|cold|test|repr|track_caller|used|no_mangle)\b|"
                   rf"cfg_attr\((?:\w+(?:=\"[^\"]*\")?|\w+\({INNER}\))(?:,(?:allow|expect)\({INNER}\))+,?\)\]\Z|"
                   r"cfg\((?:not\()?(?:any\(|all\()*feature=\"mutant\",coral_mut=\"mut-[^)]*\)|verifier::(?:opaque|external_body|loop_isolation|spinoff_prover|rlimit)\b)")
SIDE = ("#[cfg(test)]", "#[cfg(verus_keep_ghost)]")  # beside code that is no definition of the claim: what only tests or only proofs hold
MOD = re.compile(r"^[ \t]*(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\s*;", re.M)
SHARED = "coral/runtime/root-session/"  # the one session that every root fills in
ROOTS = ("coral/engines/shared/", "coral/engines/*/*-session/", SHARED)  # what a server's root shows: its own crate, and that session
OF_ROOT = re.compile("|".join(x.replace("*", "[^/]*") for x in ROOTS))
PATH = re.compile(r"\bpath\s*=(?!=)")
TO_ROOTS = re.compile(PATH.pattern + r'\s*r?#*"[^"]*(?:\broot-session\b|(?<![\w-])shared/|-session/)')
BLOBS: dict[str, str] = {}  # the text of each blob read: a second revision reads only the files it changes
PRIMITIVES = frozenset("u8 u16 u32 u64 u128 usize i8 i16 i32 i64 i128 isize f32 f64 bool char str int nat".split())
PRELUDE = frozenset(["vstd::prelude"])  # where a name comes from that no `use` line gives: std's own prelude has no other
WORDS = frozenset("if match let fn pub return not all any cfg cfg_attr allow doc trigger auto spec_fn is matches implies by requires ensures recommends decreases returns".split())  # no fn


def plain(text: str) -> str:
    """`text`, its comments already dropped, without whitespace and trailing commas."""
    return re.sub(r",([)\]}>])", r"\1", re.sub(r"\s+", "", text))


def starts(rule: tuple[re.Pattern, re.Pattern], text: str) -> Iterator[re.Match]:
    """The items of `rule` (DATA, BLOCK) in `text`: each match with only the rule's prefix before it on its line."""
    item, prefix = rule
    at = 0
    while m := item.search(text, at):
        ok = prefix.fullmatch(text, text.rfind("\n", 0, m.start()) + 1, m.start())
        at = m.end() if ok else m.end(1)
        if ok:
            yield m


def blank(text: str) -> str:
    """`text` with each comment blanked and each string or char literal kept (braces in one replaced), offsets kept."""
    def one(m: re.Match) -> str:
        s = m[0]
        return re.sub(r"[^\n]", " ", s) if s[0] == "/" else re.sub(r"[{}]", "_", s)
    return NOISE.sub(one, text)


def braces(text: str) -> dict[int, int]:
    """{offset of each `{`: that of the `}` closing it}."""
    out, opened = {}, []
    for m in re.finditer(r"[{}]", text):
        if m[0] == "{":
            opened.append(m.start())
        elif opened:
            out[opened.pop()] = m.start()
    return out


def head_end(text: str, at: int, close: dict[int, int]) -> int:
    """The end of a signature read from `at`: its first `;` outside brackets (`d: [u8; 32]` ends nothing), or the `{` of its body: the
    first whose `}` is not followed by more of a clause (`m matches M::A { n } && ..`, `F<{ 2 }>`); -1 for none."""
    depth, rule = 0, re.compile(r"[][(){;]")
    while m := rule.search(text, at):
        at = m.end()
        if m[0] in "([":
            depth += 1
        elif m[0] in ")]":
            depth -= 1
        elif depth <= 0:
            end = close.get(m.start())
            if m[0] == ";" or end is None or end + 1 >= len(text) or not GOES_ON.match(text, end + 1):
                return m.start()
            at = end + 1
    return -1


def attrs_at(s: str, at: int) -> tuple[int, list[str]]:
    """(where the attributes of the item at `at` start, each of them without spaces): those before it on its line and above it, however many
    lines one takes and whatever comment (`blank`) stands between."""
    i = s.rfind("\n", 0, at) + 1
    out = ATTR.findall(s[i:at]) if "#[" in s[i:at] else []
    while True:
        j = i
        while j and not (kept := s[max(0, j - 500):j].rstrip()):
            j = max(0, j - 500)
        j = max(0, j - 500) + len(kept) if j else 0
        if not j or s[j - 1] != "]":
            break
        k, depth = j, 0
        while k and (k == j or depth):
            k -= 1
            depth += (s[k] == "]") - (s[k] == "[")
        if depth or not k or s[k - 1] != "#":
            break
        i = k - 1
        out.append(s[i:j])
    return i, [re.sub(r"\s", "", x) for x in out]


def in_block(text: str, what: str) -> bool:
    """Whether `what` stands inside an `impl` or a `trait` of `text`, however its lines are laid out."""
    close = braces(text)
    spans = [(m.end(), close.get(m.end() - 1, len(text))) for m in re.finditer(r"\b(?:impl|trait)\b[^{};]*\{", text)]
    return any(a <= m.start() < b for m in re.finditer(what, text) for a, b in spans)


@lru_cache(maxsize=None)
def binds(name: str, text: str) -> bool:
    """Whether `text` binds `name`: a `let`, a parameter, a closure's variable."""
    return re.search(rf"\blet\s+(?:(?:ghost|tracked|mut)\s+)*{name}\b|[(,|]\s*(?:(?:ghost|tracked|mut)\s+)?{name}\s*(?::(?!:)|\|)|\|\s*{name}\s*[,|]", text) is not None


@lru_cache(maxsize=None)
def params(text: str) -> frozenset[str]:
    """The type parameters that `text`, what follows an item's name or an `impl`, declares: `<S: Rule, const N: u64>`. Each hides a type of its name."""
    text, out, depth, new = text.lstrip(), set(), 0, True
    for m in re.finditer(r"->|[<>(){}\[\],]|'?\w+", text) if text.startswith("<") else ():
        if m[0] in "<([{":
            depth += 1
        elif m[0] in ">)]}":
            depth -= 1
            if not depth:
                break
        elif depth == 1 and m[0] == ",":
            new = True
        elif depth == 1 and new and m[0] != "->":
            new = False
            out.add(m[0])
    return frozenset(out - {"const"})


def bounds(text: str, name: str) -> set[tuple]:
    """The paths of the traits that `text`, what follows an item's name or an `impl`, gives its type parameter `name`, in its generics and its `where`. No lifetime and no
    `?Sized`; and what stands in a body, or says something of another type's (`A::K: Tr`), is not of `name`."""
    def split(text: str, by: str) -> list[str]:  # at each `by` outside brackets
        out, depth, last = [], 0, 0
        for m in re.finditer(r"[-=]>|[][(){}<>]|" + re.escape(by), text):
            if m[0] == by and not depth:
                out.append(text[last:m.start()])
                last = m.end()
            elif len(m[0]) == 1 and m[0] != by:
                depth += 1 if m[0] in "([{<" else -1
        return [*out, text[last:]]
    text, depth, at = text.lstrip(), 0, None  # `at`: where the `where` begins
    stop = len(text)
    end = group_end(text, 0) if text.startswith("<") else 0
    parts = split(text[1:end - 1], ",") if end > 0 else []
    for m in re.compile(r"[-=]>|[][(){}<>;]|\b(?:where|requires|recommends|ensures|returns|decreases|opens_invariants|no_unwind)\b").finditer(text, max(end, 0)):
        if not depth and m[0] == "where":
            at = m.end()
        elif not depth and (m[0] in "{;" or m[0][0].isalpha()):
            stop = m.start()
            break
        elif len(m[0]) == 1:
            depth += 1 if m[0] in "([{<" else -1
    parts += split(text[at:stop], ",") if at else []
    out = set()
    for part in parts:
        if given := re.match(rf"\s*{re.escape(name)}\s*:(?!:)(.*)", part, re.S):
            for one in split(split(given[1], "=")[0], "+"):
                if path := re.match(r"\s*(?:for\s*<[^<>]*>\s*)?(?:::\s*)?([A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*)", one):
                    out.add(tuple(re.split(r"\s*::\s*", path[1])))
    return out


def group_end(text: str, at: int) -> int:
    """The place after the bracket that closes the one at `at`, `<` among them; -1 for none."""
    depth = 0
    for m in re.compile(r"[-=]>|[][(){}<>]").finditer(text, at):
        if len(m[0]) == 1:
            depth += 1 if m[0] in "([{<" else -1
            if not depth:
                return m.end()
    return -1


@lru_cache(maxsize=None)
def split_args(text: str) -> tuple[str, ...]:
    """`text`, what stands between two brackets, split at its commas outside brackets."""
    out, at, i = [], 0, 0
    while m := re.compile(r"[,(\[{<]").search(text, i):
        if m[0] == ",":
            out.append(text[at:m.start()].strip())
            at = i = m.end()
        elif (i := group_end(text, m.start())) < 0:
            break
    return (*out, *([last] if (last := text[at:].strip()) else []))


@lru_cache(maxsize=None)
def signature(text: str) -> tuple[tuple[str, ...], str] | None:
    """(the parameters, what follows them) of a fn whose text after its name is `text`; None when it does not start with them."""
    at = len(text) - len(text.lstrip())
    if text[at:at + 1] == "<":
        at = group_end(text, at)
        at = at + len(text[at:]) - len(text[at:].lstrip()) if at > 0 else len(text)
    end = group_end(text, at) if text[at:at + 1] == "(" else -1
    return (split_args(text[at + 1:end - 1]), text[end:]) if end > 0 else None


@lru_cache(maxsize=None)
def typed(name: str, places: tuple[int, ...], text: str) -> tuple[bool, tuple[str, ...]] | None:
    """(behind a `&`, the path) of the type that the signature of `text` gives `name.0.1..` (`places`: 0, 1); None when it does not say, when the
    type has arguments, or when `name` may be bound again below: by a `let`, a `match`, a `matches`, a macro or between two `|`."""
    if not (sig := signature(text)):
        return None
    said = [m[1] for p in sig[0] if (m := re.fullmatch(rf"(?:(?:ghost|tracked|mut)\s+)*{name}\s*:\s*(.*)", p, re.S))]
    if len(said) != 1 or re.search(rf"\blet\b|\bmatch(?:es)?\b|\|[^|]*\b{name}\b[^|]*\||\b\w+!\s*[(\[{{]", sig[1]):
        return None
    ty, ref = said[0], False
    for k in (*places, None):
        if m := re.match(r"&\s*(?:'\w+\s+)?(?!mut\b)", ty):
            ty, ref = ty[m.end():], k is None or ref
        if k is not None:
            if not ty.startswith("(") or group_end(ty, 0) != len(ty) or k >= len(parts := split_args(ty[1:-1])):
                return None
            ty, ref = parts[k], False
    return (ref, tuple(ty.split("::"))) if re.fullmatch(r"\w+(?:::\w+)*", ty) else None


def self_form(text: str) -> str | None:
    """How the method whose text after its name is `text` takes its receiver: `self`, `&self`; None for another form."""
    sig = signature(text)
    m = re.fullmatch(r"(?:tracked\s+)?(self|&\s*(?:'\w+\s+)?self)", sig[0][0]) if sig and sig[0] else None
    return m and ("&self" if m[1][0] == "&" else "self")


def variants(body: str) -> list[str]:
    """The variants of an enum whose text after its name is `body`."""
    s = body[body.index("{") + 1:body.rindex("}")] if "{" in body else ""
    while (cut := re.sub(r"\([^()]*\)|\{[^{}]*\}|\[[^][]*\]", " ", s)) != s:
        s = cut
    return [m[1] for v in s.split(",") if (m := re.match(r"[\s#]*(\w+)", v))]


def data_end(kind: str, text: str, at: int) -> int:
    """The end of the struct, enum, type or const whose name ends at `at`: its `;` outside brackets, or the `}` of its
    fields (a const's braces are its value's when an `=` comes first)."""
    depth, value = 0, False
    for m in re.compile(r"[][(){}=;]").finditer(text, at):
        ch = m[0]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0 and ch == "}" and not value:
                return m.end()
        elif depth == 0 and ch == ";":
            return m.end()
        elif depth == 0:
            value = kind in ("const", "type")
    return len(text)


def use_paths(uses: list[str], twice: list[str]) -> tuple[dict[str, tuple[str, ...]], list[tuple[str, ...]]]:
    """({name: path}, [glob path]) of the `use` lines `uses`. `use a::T as _` names nothing: it is kept as `_a::T`. A name that two lines give
    two paths is put in `twice`."""
    names: dict[str, tuple[str, ...]] = {}
    globs: list[tuple[str, ...]] = []

    def go(pre: tuple[str, ...], t: str) -> None:
        t = t.strip()
        if not t:
            return
        if m := re.match(r"^([\w:\s]*?)(?:::)?\s*\{(.*)\}$", t, re.S):
            pre, depth, item = pre + tuple(x for x in re.sub(r"\s", "", m[1]).split("::") if x), 0, ""
            for ch in m[2] + ",":
                if ch == "," and depth == 0:
                    go(pre, item)
                    item = ""
                else:
                    depth += (ch == "{") - (ch == "}")
                    item += ch
            return
        path, _, alias = t.partition(" as ")
        q = pre + tuple(x for x in re.sub(r"\s", "", path).split("::") if x)
        if q[-1:] == ("*",):
            globs.append(q[:-1])
            return
        if q[-1:] == ("self",):
            q = q[:-1]
        if q:
            name = "_" + "::".join(q) if alias.strip() == "_" else alias.strip() or q[-1]
            if names.setdefault(name, q) != q:
                twice.append(f"`{name}`, imported in one module as {'::'.join(names[name])} and as {'::'.join(q)},")
    for u in uses:
        go((), u)
    return names, globs


def scopes(text: str, blocks: list[tuple], close: dict[int, int]) -> dict[tuple[str, ...], list[str]]:
    """{inner modules: their own `use` lines}, () the file itself. One in a fn's body is that fn's alone: it is left out, and so is one that
    the build Verus reads has not (NO_GHOST)."""
    mods = {b[4]: b[3].strip() for b in blocks if b[2] == "mod"}
    out = {(): [], **{tuple(o[3].strip() for o in blocks if o[2] == "mod" and o[0] <= b[0] < o[1]): [] for b in blocks if b[2] == "mod"}}
    opens, wraps = sorted(close), {}
    for u in USE.finditer(text):
        if "cfg" in (above := text[max(0, u.start() - 200):u.start()]) and NO_GHOST.search(above):
            continue
        at = u.start()
        inside = [o for o in opens[:bisect.bisect(opens, at)] if close[o] > at] if opens and opens[0] < at else []
        for o in inside:  # a module's brace, that of a macro such as `verus!`, or a fn's
            if o not in mods and o not in wraps:
                wraps[o] = re.search(r"(?<!macro_rules)!\s*$", text[max(0, o - 40):o]) is not None
        if all(o in mods or wraps[o] for o in inside):
            out.setdefault(tuple(mods[o] for o in inside if o in mods), []).append(u[1])
    return out


def owner_of(kind: str, head: str) -> tuple[tuple[str, ...], tuple[str, ...] | None]:
    """(the path of the type an `impl` is for, or a trait's name; the path of the trait that `impl` is of, None when of none). `_` stands for a
    path that a macro's parameter gives; `$crate` is the crate of the macro, so of this file."""
    head = re.sub(r"\$crate\b", "crate", re.sub(r"\bwhere\b.*", "", head, flags=re.S).strip())
    if kind == "impl":
        while head.startswith("<"):  # the impl's own generics
            depth = 0
            for i, ch in enumerate(head):
                depth += (ch == "<") - (ch == ">" and head[i - 1] != "-")
                if depth == 0:
                    break
            head = head[i + 1:].strip()
    *of, head = re.split(r"\sfor\s", head) if kind == "impl" else [head]
    path = lambda x: tuple(m[1].split("::")) if (m := re.match(r"[&\s]*(\w+(?:::\w+)*)", x)) else ("_",)  # noqa: E731
    return path(head), path(of[0]) if of else None


def type_name(kind: str, head: str) -> str:
    """The type an `impl` is for, or a trait's name."""
    return owner_of(kind, head)[0][-1]


@lru_cache(maxsize=None)
def macros_of(text: str) -> tuple[str, dict[int, int], dict[str, list[tuple[int, int, list[tuple[str, int, int]]]]]]:
    """(`text`, its comments and strings blanked; {each opening bracket: the one that closes it}; {macro: (start, end, its arms: (pattern, start and end
    of what it writes)) of each definition}) of one file."""
    def one(m: re.Match) -> str:
        w = m[0]
        if w[0] != "/":
            return '"' + re.sub(r"[^\n]", " ", w[1:-1]) + '"'  # still a word of a call
        doc = re.match(r"//(/(?!/)|!)|/\*(\*(?![*/])|!)", w)  # a doc comment is an attribute to a macro: DOC stands for one
        return (("![]" if doc[0][-1] == "!" else DOC) if doc else "   "[:len(w)]) + re.sub(r"[^\n]", " ", w[3:])
    s = NOISE.sub(one, text)
    close, opened, out = {}, [], defaultdict(list)
    for m in re.finditer(r"[][(){}]", s):
        if m[0] in "([{":
            opened.append(m.start())
        elif opened:
            close[opened.pop()] = m.start()
    for m in MACRO.finditer(s):
        at, end, arms = m.end(), close.get(m.end() - 1, len(s)), []
        while (arm := re.compile(r"[\s;]*([(\[{])").match(s, at, end)) and (to := re.compile(r"\s*=>\s*([(\[{])").match(s, close.get(arm.start(1), end) + 1, end)):
            arms.append((s[arm.end():close[arm.start(1)]], to.start(1), at := close.get(to.start(1), end)))
            at += 1
        out[m[1]].append((m.start(), end, arms))
    return s, close, out


@lru_cache(maxsize=None)
def called_in(text: str) -> dict[str, list[re.Match]]:
    """{macro: each call of it, in order} of one file, over what `macros_of` leaves of its text. Every macro of the repository asks every file: read once, not once a macro."""
    out: dict[str, list[re.Match]] = defaultdict(list)
    for m in CALLED.finditer(macros_of(text)[0]) if "!" in text else ():
        out[m[2]].append(m)
    return dict(out)


@lru_cache(maxsize=None)
def renamed_in(text: str) -> dict[str, set[str]]:
    """{name: the names that a `use` of one file gives it}, a `use` that a macro writes too. A comment's "constants as fields" and a cast's `n as nat` rename nothing: followed as
    names, their words are most of the repository's."""
    out: dict[str, set[str]] = defaultdict(set)
    for item in ANY_USE.finditer(blank(text)) if AS.search(text) else ():
        for m in RENAME.finditer(item[0]):
            out[m[1]].add(m[2])
    return dict(out)


def place_in(s: str, close: dict[int, int], at: int, start: int = -1) -> tuple[bool, bool, bool]:
    """(whether each build has the item at `at` of `s`, as far as its own file shows; whether a `verus!` is around it; whether tests alone have it).
    Only the brackets after `start` count. Each build has it when they are those of a `verus!`, a `mod` or a `$( .. )+`, and no `cfg` stands above."""
    around = [o for o in close if start < o < at < close[o]]
    attrs = [x for o in (at, *around) for x in attrs_at(s, o)[1]]
    verus = [o for o in around if re.search(r"\bverus\s*!\s*\Z", s[max(0, o - 80):o])]
    plain_ones = [o for o in around if re.search(r"\bmod\s+\w+\s*\Z", s[max(0, o - 80):o]) or s[o - 1:o + 1] == "$(" and re.match(r"[^\w\s*?+]{0,2}\+", s[close[o] + 1:])]
    return len(verus) + len(plain_ones) == len(around) and not any(x.startswith("#[cfg") for x in attrs), bool(verus), SIDE[0] in attrs


DOC = "#[]"
TOKEN = re.compile(r"[bc]?\"[^\"]*\"|'\w+(?!')|r#\w+|\$\s*\w+|\w+|[^\w\s]")
FRAGMENT = re.compile(r"\$\s*\w+\s*:\s*\w+|" + TOKEN.pattern)  # so in an arm's pattern: in a call `$x: u8` is three


def trees(tokens: Iterator[str], until: str = "") -> list:
    """The tokens up to the bracket `until`, each group as (its opening bracket, [..]); `$( .. ) , +` as ("$", [..], the separator, `*`, `+` or `?`)."""
    out = []
    for w in tokens:
        if w == until:
            break
        if w in "([{" and w:
            inside = trees(tokens, {"(": ")", "[": "]", "{": "}"}[w])
            if out and out[-1] == "$":
                between = []
                for w in tokens:
                    if w in "*+?":
                        break
                    between.append(w)
                out[-1] = ("$", inside, between, w if w in "*+?" else "*")
            else:
                out.append((w, inside))
        else:
            out.append(re.sub(r"\s", "", w))
    return out


def written_out(call: list, most: int) -> list[list]:
    """What the call `call` in a macro's text may become: each `$( .. )` of it up to `most` times, or not at all when it says so. A parameter `$x` stands as it is."""
    out = [[]]
    for w in call:
        if isinstance(w, tuple) and w[0] == "$":
            some = [[*sum(([*one, *w[2]] for _ in range(n - 1)), []), *one] if n else [] 
                    for one in written_out(w[1], most) for n in range(w[3] == "+", 2 if w[3] == "?" else most + 1)]
        else:
            some = [[(w[0], one)] for one in written_out(w[1], most)] if isinstance(w, tuple) else [[w]]
        out = [[*a, *b] for a in out for b in some]
        if len(out) > 2000:
            raise OverflowError
    return out


def ends(pattern: list, call: list, start: int) -> set[int]:
    """Where in `call` the arm's `pattern` may end when it begins at `start`. In doubt it may: a fragment takes more here than in rustc, never less."""
    def on(at: set[int]) -> set[int]:  # a parameter of the macro that calls may be nothing, as a `$v:vis`
        for b in range(min(at, default=len(call)), len(call)):
            at |= {b + 1} if b in at and isinstance(call[b], str) and re.match(r"\$(?!crate\Z)", call[b]) else set()
        return at
    at = on({start})
    for w in pattern:
        to = set()
        if isinstance(w, tuple) and w[0] == "$":
            new, done = {e for a in at for e in ends(w[1], call, a)}, set()
            while new - done:  # not `to`: a round that takes nothing has a separator after it too
                done |= new
                new = {e for a in new for b in ends(w[2], call, a) for e in ends(w[1], call, b)} if w[3] != "?" else set()
            to = done | (at if w[3] != "+" else set())
        else:
            kind = w.partition(":")[2] if isinstance(w, str) and w[0] == "$" else None
            for a in at:
                b, todo = a, True
                if kind == "vis" or kind in ("item", "stmt"):
                    to.add(a)
                while todo and b < len(call):
                    t = call[b]
                    if isinstance(t, str) and t[0] == "$" and t != "$crate":  # such a parameter: anything, and more than one word of the pattern (`=>`)
                        to |= {b, b + 1}
                        b, todo = b + 1, bool(kind)
                    elif kind is None:
                        same = isinstance(w, tuple) == isinstance(t, tuple) and (len(t[1]) in ends(w[1], t[1], 0) and w[0] == t[0] if isinstance(t, tuple) else w == t or w[-1] == t[-1] == '"')
                        to |= {b + 1} if same else set()
                        todo = False
                    elif kind in ("ident", "lifetime"):
                        to |= {b + 1} if isinstance(t, str) and re.match(r"['\w$]", t) else set()
                        todo = False
                    elif kind in ("tt", "block"):  # `=>` and `1.5e-3` are one
                        b += 1
                        to.add(b)
                        todo = kind == "tt" and b < a + 5 and isinstance(t, str) and (not re.match(r"[\"'$A-Za-z_]", t))
                    else:
                        flat = [x for x in call[a:b + 1] if isinstance(x, str)]
                        if t in (",", ";") and kind in ("ty", "path", "pat", "literal", "meta", "vis") and "<" not in flat or t == ";" and kind == "expr":
                            break
                        b += 1
                        to.add(b)
        at = on(to)
    return at


def takes(pattern: str, call: str) -> bool:
    """Whether the arm `pattern` of a macro may take `call`, what stands between the call's brackets, in one of the forms that it may have."""
    words = FRAGMENT.findall(pattern.replace(DOC, ""))  # a doc comment in the arm itself asks for nothing
    arm = trees(iter(words))
    return any(len(one) in ends(arm, one, 0) for one in written_out(trees(iter(TOKEN.findall(call.replace(DOC, '#[doc = ""]')))), len(words) + 1))


def said_once(call: str, arms: list[str]) -> str:
    """`call`, what stands between a call's brackets, as it is compared between two commits: doc lines that follow one another are one, so a line that is
    wrapped changes nothing. Not when another of the macro's `arms` may take the call then: what is written depends on their number."""
    one = re.sub(rf"{re.escape(DOC)}(?:\s*{re.escape(DOC)})+", DOC, call)
    try:
        return one if one == call or all(takes(arm, one) == takes(arm, call) for arm in arms) else call
    except (OverflowError, RecursionError):
        return call


def generated(name: str, macros: dict[str, str], depth: int = 0) -> list[int]:
    """The places among the arguments of the macro `name` that name a spec fn it defines, itself or by another of `macros`."""
    text = macros[name]
    params = re.findall(r"\$(\w+)\s*:\s*\w+", text.split("=>", 1)[0])
    out = {params.index(x) for x in re.findall(r"\bspec fn \$(\w+)", text) if x in params}
    for m in re.finditer(r"\b(\w+)!\s*\(([^()]*)\)", text) if depth < 4 else ():
        if m[1] in macros and m[1] != name:
            args = [a.strip() for a in m[2].split(",")]
            out |= {params.index(args[k][1:]) for k in generated(m[1], macros, depth + 1) if k < len(args) and args[k][1:] in params}
    return sorted(out)


@lru_cache(maxsize=None)
def parsed(text: str):
    """({inner modules: (names, globs)}, [(inner modules, type or None, inherent, name, text, plain text, owner_of its block with its head, an enum, the macro whose
    impl holds it)], its traits' and its enums' variants' names, [its traits as (*inner modules, name)], [what is not followed]) of one file; cached by its text,
    so a second revision costs only the files it changes. A macro is an item too, `name!`."""
    s = blank(text)
    items, held = [], {}
    close = braces(s)
    blocks = [(b.start(), close[b.end() - 1], b[1], b[2], b.end() - 1) for b in starts(BLOCK, s)]
    odd: list[str] = []
    used = {inner: use_paths(uses, odd) for inner, uses in scopes(s, blocks, close).items()}
    traits = [(*(o[3].strip() for o in blocks if o[2] == "mod" and o[0] < b[0] < o[1]), type_name("trait", b[3])) for b in blocks if b[2] == "trait"]
    words = {t[-1] for t in traits}
    spans = [(m.start(), close[m.end() - 1], m[1]) for m in MACRO.finditer(s)] if "macro_rules!" in s else []

    def add(m: re.Match, name: str, sig: str, body: str, enum: bool = False) -> None:
        attrs = attrs_at(s, m.start())[1]
        if any(re.match(r"#\[" + CONTROL, x) for x in attrs):
            return
        around = [b for b in blocks if b[0] <= m.start(m.lastindex) < b[1]]
        owner = next((b for b in reversed(around) if b[2] != "mod"), None)
        for b in around:
            if b[0] not in held:
                held[b[0]] = attrs_at(s, b[0])[1]
            attrs = attrs + held[b[0]]
        if SIDE[0] in attrs:  # no build that serves has it, nor the one Verus reads
            return
        kept = "".join(x for x in attrs if not QUIET.match(x))  # its `cfg`s decide which build has it: a part of what it says
        inherent = bool(owner) and owner[2] == "impl" and not re.search(r"\bfor\b(?!\s*<)", owner[3])
        items.append((tuple(b[3].strip() for b in around if b[2] == "mod"), type_name(owner[2], owner[3]) if owner else None,
                      inherent, name, sig + "{" + body, kept + plain(sig) + "{" + plain(body) + "}", (*owner_of(owner[2], owner[3]), owner[3]) if owner else None, enum,
                      next((name for a, b, name in spans if owner and owner[2] == "impl" and a < owner[0] < b), None)))
    for m in SPEC_FN.finditer(s):
        end = head_end(s, m.end(), close)
        if end >= 0:
            add(m, m[1], s[m.end():end], s[end + 1:close[end]] if s[end] == "{" else "")
    for m in starts(DATA, s):
        text_of = s[m.end():data_end(m[1], s, m.end())]
        add(m, m[2], text_of, "", m[1] == "enum")
        if m[1] == "enum":
            words.update(variants(text_of))
    odd += [f"`{m[0]}` at line {s.count(chr(10), 0, m.start()) + 1}" for m in UNNAMED.finditer(s)]
    if macros := {m[1]: s[m.end():close[m.end() - 1]] for m in MACRO.finditer(s)} if "macro_rules!" in s else {}:
        for m in MACRO.finditer(s):
            add(m, m[1] + "!", macros[m[1]], "")
            if re.search(r"\bspec(?:\([^)]*\))? fn (?!\$)", macros[m[1]]):
                odd.append(f"the macro `{m[1]}!`, which writes a spec fn whose name its call does not give,")
            elif in_block(macros[m[1]], r"\bspec(?:\([^)]*\))? fn \$"):
                odd.append(f"the macro `{m[1]}!`, which writes a method,")
            if "spec fn" in macros[m[1]] and in_block(s, rf"\b{m[1]}!\s*[({{\[]"):
                odd.append(f"the macro `{m[1]}!`, which writes a spec fn, called inside an `impl` or a `trait`,")
        text_of = "\n".join(s[m.end():close[s.index("{", m.end())]] for m in re.finditer(r"\bspec fn \$\w+", s))
        for m in MACRO_CALL.finditer(s):
            if m[1] in macros and not any(b[0] < m.start() < b[1] and b[2] != "mod" for b in blocks):
                call = s[m.end():re.compile(r"[)}\]];?[ \t]*$", re.M).search(s, m.end()).start()]
                args = [a.strip() for a in call.split(",")]
                for k in generated(m[1], macros):
                    if k < len(args) and re.fullmatch(r"\w+", args[k]):
                        add(m, args[k], "", call + ";\n" + text_of)
    return used, items, words, traits, odd


@lru_cache(maxsize=None)
def fns(text: str) -> list[tuple[tuple[str, ...], str, str, str, tuple | None, str, bool]]:
    """[((inner modules, type if any), name, contract, body, owner_of its block, its `cfg`s, no code that runs)] of one file's fns; a `fn` after a `;` or a
    brace on its line is none, nor is a planted control. The contract is the signature, requires and ensures: up to the `{`
    on a line of its own at the fn's indent (rustfmt and verusfmt lay out every fn with clauses so), else up to the first
    `{` or `;` (`head_end`). The body is empty only where neither is found. One pass over the file, however many of its fns are asked for."""
    s, out = blank(text), []
    heads = list(FN.finditer(s))
    close = braces(s) if heads else {}
    blocks = [(b.start(), close[b.end() - 1], b[1], b[2]) for b in starts(BLOCK, s)] if heads else []
    for m in heads:
        above = s[max(0, m.start() - 400):m.start()].rstrip("\n").rsplit("\n", 3)[1:]
        if any(re.match(r"[ \t]*#\[" + CONTROL, x) for x in above):
            continue
        line = s.find("\n", m.end()) + 1 or len(s)
        last = re.compile(rf"^{m[1]}(?!where\b)[^\s{{)>]", re.M).search(s, line)  # its `}`, or the next item of its block
        end = last.end() if last else len(s)
        own = re.compile(rf"^{m[1]}\{{", re.M).search(s, line, end)
        first = head_end(s, m.end(), close)
        if not own and first >= end:  # a line of its head stands at its indent: read by its brackets alone
            end = close.get(first, first) + 1
        at = own.start() if own else first if first >= 0 else end
        around = [b for b in blocks if b[0] <= m.start(2) < b[1]]
        owner = next((b for b in reversed(around) if b[2] != "mod"), None)
        place = tuple(b[3].strip() for b in around if b[2] == "mod") + ((type_name(owner[2], owner[3]),) if owner else ())
        out.append((place, m[2], s[m.end():at], s[at:end], owner_of(owner[2], owner[3]) if owner else None,
                    "".join(x for x in attrs_at(s, m.start())[1] if x.startswith("#[cfg(") and not QUIET.match(x)),
                    re.search(r"\b(?:proof|spec|axiom)\b", s[m.start():m.start(2)]) is not None))
    return out


@lru_cache(maxsize=None)
def words_in(text: str) -> frozenset[str]:
    """Each word of `text`: `\\bname\\b` stands in it when `name` is one."""
    return frozenset(re.findall(r"\w+", text))


@lru_cache(maxsize=None)
def fns_by_word(text: str) -> tuple[dict[str, list[int]], str]:
    """({word: the places in `fns` of each fn that has it in its contract or body}, the file without comments and `use` lines). Read once a file, however many names are asked for."""
    out: dict[str, list[int]] = defaultdict(list)
    for i, (_, _, contract, body, *_) in enumerate(fns(text)):
        for w in words_in(contract) | words_in(body):
            out[w].append(i)
    return dict(out), USE.sub("", blank(text))


@lru_cache(maxsize=None)
def rest(text: str) -> tuple[Counter, dict[tuple, Counter]]:
    """What the walk knows nothing of in one file. ({line without spaces: how often}, {owner_of an `impl` or a trait: its headers}). The lines
    are those outside every `use`, spec fn, type, const, macro and other fn, braces and comments left out. The attributes of a spec fn, a
    type, a const and of the blocks around them are in its own text (`parsed`), those of a root in its contract (`fns`); those of a `use` and of
    a `mod x;` are a line here together with it; any other attribute is a line, but for QUIET and SIDE."""
    s = blank(text)
    odd, says = Counter(), lambda xs: "".join(sorted(x for x in xs if not QUIET.match(x) and x not in SIDE))
    close, spans, heads = braces(s), [], defaultdict(Counter)
    for rule, name in ((USE, "use"), (MOD, "mod")):
        for m in rule.finditer(s):
            start, attrs = attrs_at(s, m.start())
            spans.append((start, m.end()))
            x = says(attrs) + SIDE[1] * (name == "mod" and SIDE[1] in attrs)  # a module for proofs alone: the build can have another of its name
            if x and SIDE[0] not in attrs and (name, x) != ("use", "#[cfg(not(verus_keep_ghost))]"):  # what tests alone have; a `use` that proofs do not read
                odd[f"{x}{name} {plain(m[1])}"] += 1
    for m in starts(BLOCK, s):
        spans.append((attrs_at(s, m.start())[0], m.end()))
        if m[1] != "mod":
            heads[m[1], *owner_of(m[1], m[2])][plain(m[2])] += 1
    for rule in (SPEC_FN, ANY_FN):
        for m in rule.finditer(s):
            own = re.compile(rf"^{m[1]}\{{", re.M).search(s, m.end()) if rule is ANY_FN else None
            end = head_end(s, m.end(), close)
            if own and own.start() > end >= 0 and s[end] == "{" and not s[end:own.start()].count("\n\n"):
                end = own.end() - 1
            spans.append((attrs_at(s, m.start())[0], close.get(end, end) + 1 if end >= 0 else len(s)))
    spans += [(attrs_at(s, m.start())[0], data_end(m[1], s, m.end())) for m in starts(DATA, s)] + [
        (attrs_at(s, m.start())[0], close[m.end() - 1] + 1) for m in MACRO.finditer(s)]
    kept, at = [], 0
    for a, b in sorted(spans):
        kept.append(s[at:a] if a > at else "")
        at = max(at, b)
    left = "".join([*kept, s[at:]])
    odd.update(x for m in ATTR.finditer(left) if (x := says([re.sub(r"\s", "", m[0])])))
    lines = (re.sub(r"\s", "", re.sub(MODS, "", x)) for x in ATTR.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), left).split("\n"))
    return odd + Counter(x for x in lines if re.search(r"\w", x) and not re.match(r"verus!|mod\w+[;{]", x)), heads


OF_MODS = re.compile(r"#!\[cfg(?:\(|_attr\(.*,cfg\()|#\[.*\]mod ")  # a line of `rest` that says something of the modules under its file


def strange(old: str, new: str, mods: bool = False) -> list[str]:
    """The lines (`rest`) by which one file's two texts differ, and each `impl` or trait whose header does; a block that comes or goes whole is
    known by what it holds. With `mods`, only its `mod x;` lines and a condition on the whole of it: all that a file says of the definitions of its module's files."""
    (one, had), (two, has) = rest(old), rest(new)
    if mods:
        one, two, had, has = *(Counter({x: n for x, n in c.items() if OF_MODS.match(x)}) for c in (one, two)), {}, {}
    out = [*(f"- {x}" for x in one - two), *(f"+ {x}" for x in two - one)]
    return sorted(out + [f"{kind} {'::'.join(ty)}: {' | '.join(had[kind, ty, of] - has[kind, ty, of]) or 'one block'} -> {' | '.join(has[kind, ty, of] - had[kind, ty, of]) or 'gone'}"
                         for kind, ty, of in had.keys() & has.keys() if set(had[kind, ty, of]) != set(has[kind, ty, of])])


def conditions(new: str, lost: Counter, mods: bool = False) -> list[str]:
    """What a new file says of a build, and `lost` (the lines of `rest` that a file of before says no more) does not: a condition or another path on a
    `mod x;` or a `use`, or a condition on the whole file. Its definitions are new or moved, and none of them shows it. `mods` as in `strange`."""
    beside = re.search(r"^[ \t]*#\[.*\][ \t]*(?:pub\b.*[ \t])?mod\b", blank(new), re.M)  # on the line of its module, where `rest` takes it for a line of its own
    return sorted(f"+ {x}" for x in rest(new)[0] - lost if OF_MODS.match(x) or beside and re.match(r"#\[cfg.*\]$", x) or not mods and re.match(r"#\[.*\]use ", x))


@lru_cache(maxsize=None)
def without_kinds(text: str) -> str:
    """The text of a macro (between its outer braces, comments blanked) without the kind of each fragment in the patterns of its arms: the `ident` of `($x:ident) => { .. }` is a
    word of the language and names no definition. What an arm writes stays whole: there `$x: ident` is a type."""
    pairs, opened, at = {}, [], 0
    for m in re.finditer(r"[][(){}]", STRING.sub(lambda m: '"' + " " * (len(m[0]) - 2) + '"', text)):
        if m[0] in "([{":
            opened.append(m.start())
        elif opened:
            pairs[opened.pop()] = m.start()
    while (arm := ARM.match(text, at)) and (end := pairs.get(arm.start(1))) and (to := WRITES.match(text, end + 1)) and to.start(1) in pairs:
        text = text[:arm.end()] + KIND.sub(lambda m: m[1] + " " * len(m[2]), text[arm.end():end]) + text[end:]
        at = pairs[to.start(1)] + 1
    return text


def uses(text: str) -> list[tuple[bool, tuple[str, ...], bool, int, bool]]:
    """Each name a definition's `text` uses, once per place: (after a `.`, its path, called, offset, of a type its text does not name). `x@` is a call of `.view`."""
    text = STRING.sub(lambda m: '"' + " " * (len(m[0]) - 2) + '"', text) if '"' in text else text  # `#[doc = "The line's offset."]`
    generic = set(re.findall(r"\bconst\s+(\w+)\s*:", text)) if "const" in text else ()  # its own `<const N: u64>`
    out = []
    for m in NAME.finditer(text):
        path = m[2] or "view"
        q = (path,)
        if "::" in path:
            path, n = re.sub(r"\s", "", path), 1
            while n:  # `Map::<K, Set<V>>::empty`: the inner arguments first
                path, n = re.subn(r"<[^<>]*>", "", path)
            q = tuple(x for x in path.split("::") if x)
        if not (len(q) == 1 and (q[0] in generic or q[0] in WORDS and not m[1])):
            # After `>::`; or the bound type of `Rule<State = S>`, the one bare word that names what a block holds.
            of = not m[4] and (text[max(0, m.start() - 9):m.start()].rstrip().endswith("::") or len(q) == 1 and q[0][0].isupper() and BINDS.match(text, m.end()) is not None)
            out.append((bool(m[1] or m[4]), q, bool(m[3] or m[4]), m.start(), of))
    return out


class Tree:
    """The definitions of one revision: `defs` {full path: plain text}, `file` {full path: its file}."""

    def __init__(self, git_dir: Path, rev: str):
        self.defs: dict[str, str] = {}
        self.file: dict[str, str] = {}
        self.by_name: dict[str, list[str]] = defaultdict(list)
        self.reads: dict[str, list[tuple]] = defaultdict(list)
        self.names: dict[tuple, dict] = {}
        self.globs: dict[tuple, list] = {}
        self.loose: set[str] = set()  # names followed to every definition
        self.memo: dict[str, tuple[set[str], set[str]]] = {}
        self.always: set[str] = set()  # definitions no `impl Type` block of their own type holds
        self.types: dict[str, str | None] = {}
        self.found: dict[tuple, str | None] = {}
        self.text: dict[tuple, tuple[str, str]] = {}  # module: (its file, its text)
        self.unknown: dict[str, set[str]] = defaultdict(set)  # name nothing explains: the definitions that use it
        self.contracts: dict[tuple, set[str]] = defaultdict(set)  # (type or module, name) of a contract that is taken as a definition
        self.asked: dict[str, set[str]] = defaultdict(set)  # definition: the fns of traits whose contract it rests on (`_asked`)
        self.outside: set[str] = set()  # claim_roots.toml's names of other libraries that no `use` line shows
        self.words: set[str] = set()  # the names of traits and of enums' variants
        self.traits: set[str] = set()  # by full path; a trait is no definition, its spec fns are
        self.blocks: dict[tuple, list] = {}  # `_blocks`, by the module of the file
        self.written: dict[str, set[str]] = {}  # definition that a macro of ours which writes an impl makes: the macro, and its calls
        self.calls: dict[tuple, list] = {}  # `_calls`, by the module of the file and the name of the macro
        self.met: dict[str, bool] = {}  # `_implemented`, by the trait
        self.means: dict[str, set[tuple]] = {}  # definition read: the names in its text (after a `.`, path, module), for `stands`
        self.agree: dict[tuple, bool] = {}
        self.has: dict[str, set[tuple]] = defaultdict(set)  # name: the modules that define it or import it by name
        self.near: dict[tuple, set[tuple]] = {}
        self.picked: dict[tuple, list[str]] = {}
        self.sees: dict[str, set[str]] = {}
        self.heard: dict[tuple, str | None] = {}
        self.scope: dict[tuple, frozenset[str]] = {}
        self.unread: list[str] = []  # what the walk does not follow, each with its place: the caller must refuse
        self.owner: dict[str, tuple] = {}  # method: owner_of its block, and the block's head
        self.enums: dict[str, frozenset[str]] = {}  # enum: its variants
        files = self._files(git_dir, rev)
        self.crates = {}
        self.needs: dict[str, set[str]] = {}  # crate: the crates its manifest lists
        for path, text in files.items():
            if path.endswith("Cargo.toml") and (m := re.search(r'^\[package\][^\[]*?^name\s*=\s*"([^"]+)"', text, re.S | re.M)):
                self.crates[path[:-len("/Cargo.toml")]] = m[1].replace("-", "_")
                name, manifest = m[1].replace("-", "_"), tomllib.loads(text)
                self.needs[name] = {d.replace("-", "_") for t in (manifest, *manifest.get("target", {}).values()) for kind in ("dependencies", "dev-dependencies")
                                    for d in t.get(kind, {})}
                if manifest.get("lib", {}).get("name", name) != name:
                    self.unread.append(f"{path}: the library of {name} has another name than its package")
        self.crate_names = set(self.crates.values())
        self.unread += [f"{path} gives the crate {m[1]} another name (`package = ..`)" for path, text in files.items() if path.endswith("Cargo.toml")
                        for m in re.finditer(r'\bpackage\s*=\s*"([^"]+)"', text) if m[1].replace("-", "_") in self.crate_names]
        self.rows = {path: text for path, text in files.items() if path.startswith(ROWS)}
        self.tests = tests = self._tests({path: text for path, text in files.items() if path.endswith(".rs")})
        for path, text in files.items():
            if path.endswith(".rs") and path not in tests:
                self._add(path, text)
        self.unread += [f"{path}: a `path =` in or to a server's root is not followed" for path, text in files.items()
                        if path.endswith(".rs") and "path" in text and (PATH if OF_ROOT.match(path) else TO_ROOTS).search(blank(text))]
        trusted = "\n".join(text for path, text in files.items() if path.startswith(TRUST_ASSUMPTIONS))
        writers = {k[:-1].rsplit("::", 1)[-1]: self.file[k] for k, text in self.defs.items() if k.endswith("!") and "specfn" in text}
        self.axioms: list[str] = []
        for mod, (path, text) in self.text.items():
            self.unread += [f"the macro `{name}!` writes a spec fn, and {path} calls it from another file than its own" for name, at in writers.items()
                            if path != at and name + "!" in text and re.search(rf"\b{name}!", blank(text))]
            for name, plain_path in re.findall(r'#\[path = "([^"]*)"\]\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)', text) if "#[path" in text else ():
                if (*mod, plain_path) in self.text and not OF_ROOT.match(path):  # said above of a root
                    self.unread.append(f"{path}: the module `{plain_path}` is the file {name}, but a file has its plain name too")
            if "broadcast" in text and AXIOM.search(text):
                self._axioms(mod, path, blank(text), trusted)
        by = {k: self._writers(k) for k in [k for k in self.defs if k.endswith("!") and re.search(r"\bimpl\b", self.reads[k][0][3])]}
        for key, macros in list(self.written.items()):
            macros.update(*(by.get(k, ()) for k in list(macros)))

    @staticmethod
    def _files(git_dir: Path, rev: str) -> dict[str, str]:
        def git(*a: str, stdin: bytes | None = None) -> bytes:
            p = subprocess.run(["git", "-C", str(git_dir), *a], input=stdin, capture_output=True)
            if p.returncode != 0:
                raise RuntimeError(f"git {a[0]} {rev} failed: {p.stderr.decode(errors='replace').strip()}")
            return p.stdout
        rows = [r.split("\t", 1) for r in git("ls-tree", "-r", "-z", "--full-tree", rev, "--", *DIRS, WORKSPACE, "coral/trust/").decode().split("\0") if r]
        for now, places in EARLIER.items():
            was = next((x for x in (now, *places) if any(path.startswith(x) for _, path in rows)), now)
            if was != now:
                rows = [(meta, now + path[len(was):] if path.startswith(was) else path) for meta, path in rows]
        stray = [path for _, path in rows if path.startswith("coral/trust/") and path.endswith(".md") and path != "coral/trust/README.md" and not path.startswith(TRUST_ASSUMPTIONS)]
        if stray:
            raise RuntimeError(f"{rev[:12]}: {stray[0]} stands under coral/trust/ in no place where the trust assumptions are read")
        want = [(path, meta.split()[2]) for meta, path in rows
                if path.endswith("/Cargo.toml") or path == WORKSPACE or (path.endswith(".rs") and "/src/" in path) or path.startswith(ROWS) and path.endswith(".toml") or path.startswith(TRUST_ASSUMPTIONS)]
        new = list(dict.fromkeys(b for _, b in want if b not in BLOBS))
        raw, at = git("cat-file", "--batch", stdin="".join(b + "\n" for b in new).encode()) if new else b"", 0
        for b in new:
            eol = raw.index(b"\n", at)
            size = int(raw[at:eol].split()[2])
            BLOBS[b] = raw[eol + 1:eol + 1 + size].decode()
            at = eol + size + 2
        return {path: BLOBS[b] for path, b in want}

    def _module(self, path: str) -> tuple:
        crate_dir = path.split("/src/", 1)[0]
        if crate_dir not in self.crates:
            raise RuntimeError(f"{path}: no Cargo.toml in {crate_dir} names its crate, so what it defines is not read")
        parts = path[len(crate_dir) + len("/src/"):-len(".rs")].split("/")
        return self.crates[crate_dir], *(parts[:-1] if parts[-1] in ("lib", "main", "mod") else parts)

    def _tests(self, files: dict[str, str]) -> set[str]:
        """The files that only a `#[cfg(test)] mod x;` brings in, with the modules under them: like any `#[cfg(test)]` item, no part of what is
        served or proved. A file that another `mod` line brings in too is none."""
        only, too = set(), set()  # modules, or files a `#[path]` names
        for path, text in files.items():
            for m in MOD.finditer(s := blank(text)) if "cfg(test)" in text or "#[path" in text else ():
                attrs = attrs_at(s, m.start())[1]
                named = next((x for x in attrs if x.startswith("#[path=")), None)
                inline = m[0][:1].isspace()  # inside another `mod { }`: which one is not looked up, so it is kept
                (only if SIDE[0] in attrs and not inline else too).add(posixpath.normpath(posixpath.join(posixpath.dirname(path), named[8:-2])) if named else (*self._module(path), m[1]))
        out = {path for path in files if path in only - too and self._module(path) not in too}
        return out | {path for path in files if path not in too for mod in [self._module(path)] if any(mod[:i] in only and mod[:i] not in too for i in range(2, len(mod) + 1))}

    def _add(self, path: str, text: str, mod: tuple | None = None) -> None:
        mod = mod or self._module(path)
        used, items, words, traits, odd = parsed(text)
        self.unread += [f"{path}: {x} is not followed" for x in odd]
        self.words |= words
        self.text[mod] = path, text
        self.traits.update("::".join((*mod, *t)) for t in traits)
        for t in traits:
            self.has[t[-1]].add((*mod, *t[:-1]))
        for inner, (names, globs) in used.items():
            for name in names:
                self.has[name].add((*mod, *inner))
            self.names[(*mod, *inner)], self.globs[(*mod, *inner)] = names, globs
        for inner, ty, inherent, name, text, short, owner, enum, macro in items:
            key = "::".join((*mod, *inner, *((ty,) if ty else ()), name))
            self.defs[key] = self.defs.get(key, "") + short
            self.file[key] = path
            if key not in self.reads:
                self.by_name[name].append(key)
                self.has[name].add((*mod, *inner))
            self.reads[key].append((mod, inner, ty, text))
            self.owner[key] = owner
            if macro:
                self.written.setdefault(key, set()).add("::".join((*mod, *inner, macro + "!")))
            if enum:
                self.enums[key] = self.enums.get(key, frozenset()) | set(variants(text[:-1]))
            if not inherent:
                self.always.add(key)

    def _axioms(self, mod: tuple, path: str, s: str, trusted: str) -> None:
        """Each broadcast fn of the file that is assumed, not proved, and that no trust assumption names, as a definition: its contract and
        every place that lists or uses it."""
        for m in AXIOM.finditer(s):
            above = " ".join(attrs_at(s, m.start())[1])
            end = s.find("{", m.end())  # none after a trait's last one, which has no body
            got, body = next(((c, b) for _, f, c, b, *_ in fns(s) if f == m[2]), (s[m.end():end if end >= 0 else len(s)], ""))
            if (m[1] or "").startswith("axiom") or "external_body" in above or re.search(r"\b(?:admit|assume)\(", body):
                if not re.search(rf"`(?:\w+::)*{m[2]}(?:\(\))?`|::{m[2]}\b", trusted):  # as code or by a path, not as a word
                    key, name = "::".join((*mod, m[2])), re.compile(rf"\bbroadcast\s+(?:use|group)\b[^;}}]*\b{m[2]}\b")
                    at = sorted("::".join(k) for k, (_, t) in self.text.items() if m[2] in t and name.search(blank(t)))
                    self.defs[key], self.file[key], self.reads[key] = plain(got) + "used:" + ",".join(at), path, [(mod, (), None, got)]
                    self.axioms.append(key)

    def _absolute(self, q: tuple, mod: tuple) -> tuple | None:
        if q[0] == "crate":
            return (mod[0], *q[1:])
        if q[0] == "self":
            return (*mod, *q[1:])
        if q[0] == "super":
            while q and q[0] == "super":
                mod, q = mod[:-1], q[1:]
            return (*mod, *q)
        return q if q[0] in self.crate_names or q[0] in EXTERNAL else None

    def _find(self, q: tuple) -> str | None:
        """The definition or the trait the absolute path `q` names, through re-exports and globs."""
        if q not in self.found:
            todo, seen, hit = [q] if self._may(q) else [], set(), None
            while todo and not hit:
                at = todo.pop()
                key = "::".join(at)
                if key in self.defs or key in self.traits:
                    hit = key
                elif at not in seen and len(at) < 12:
                    seen.add(at)
                    todo += reversed(list(self._through(at)))
            self.found[q] = hit
        return self.found[q]

    def _may(self, q: tuple) -> bool:
        """False when no module that the module of `q` reads by globs, itself included, has the name: so it is for most, a local or a
        field, and asking once a module what its globs reach spares the walk each time."""
        at = q[:-1]
        if "::".join(q) in self.defs or at not in self.names:
            return True
        if at not in self.near:
            self.near[at] = {()}  # asked again while this is found: not settled here
            todo, seen = [at], {at}
            while todo:
                m = todo.pop()
                for g in self.globs.get(m, ()):
                    g = self._full(g, m)
                    if g not in self.names and g[0] not in EXTERNAL and self._find(g) not in self.defs:
                        seen.add(())  # a module by another path: not followed here
                    elif g in self.names and g not in seen:
                        seen.add(g)
                        todo.append(g)
            self.near[at] = seen
        return () in self.near[at] or not self.near[at].isdisjoint(self.has.get(q[-1], ()))

    def _through(self, q: tuple) -> Iterator[tuple]:
        """The paths the `use` lines of the modules along `q` give for it, those by name first."""
        for i in range(len(q) - 1, 0, -1):
            if to := self.names.get(q[:i], {}).get(q[i]):
                yield (*self._full(to, q[:i]), *q[i + 1:])
        for i in range(len(q) - 1, 0, -1):
            if q[:i + 1] not in self.names and "::".join(q[:i + 1]) not in self.defs:  # what the module has itself, no glob gives
                for g in self.globs.get(q[:i], ()):
                    yield (*self._full(g, q[:i]), *q[i:])

    def _full(self, q: tuple, at: tuple) -> tuple:
        """The absolute path a `use` line in the module `at` means by `q`."""
        return self._absolute(q, at) or (*at, *q)

    def _here(self, q: tuple, at: tuple) -> str | None:
        """The definition or trait that `q`, written in the module `at`, names. As in Rust: what the module defines or imports by
        name, then a crate, then a glob."""
        if (q, at) in self.heard:
            return self.heard[q, at]
        names, tries = self.names.get(at, {}), [(*at, *q)]
        if q[0] in names:
            tries.append((*self._full(names[q[0]], at), *q[1:]))
        if a := self._absolute(q, at):
            tries.append(a)
        self.heard[q, at] = next((f for t in tries if (f := self._find(t))), None) or next(
            (f for g in self.globs.get(at, []) if (f := self._find((*self._full(g, at), *q)))), None)
        return self.heard[q, at]

    def _spell(self, q: tuple, depth: int = 0) -> str:
        """The absolute path `q` with its re-exports followed and its longest part that is a definition or a trait named by its
        own path: what a name of another library, a variant or a method stands for."""
        for i in range(len(q), 0, -1):
            if f := self._find(q[:i]):
                return "::".join((f, *q[i:]))
        for i in range(len(q) - 1, 0, -1) if depth < 8 else ():
            if to := self.names.get(q[:i], {}).get(q[i]):
                a = self._full(to, q[:i])
                if a != q[:i + 1]:
                    return self._spell((*a, *q[i + 1:]), depth + 1)
        return "::".join(q)

    def meaning(self, q: tuple, at: tuple) -> str | frozenset[str] | None:
        """What `q`, written in the module `at`, stands for: a full path; or, when only a glob of another library can bring it, those
        globs; None when nothing here says."""
        if f := self._here(q, at):
            return f
        names = self.names.get(at, {})
        if q[0] in names:
            return self._spell((*self._full(names[q[0]], at), *q[1:]))
        if a := self._absolute(q, at):
            return self._spell(a)
        if len(q) > 1 and (f := self._here(q[:1], at)):
            return "::".join((f, *q[1:]))
        globs = [self._full(g, at) for g in self.globs.get(at, [])]
        for g in globs:  # `use E::*`: a variant
            f = self._find(g)
            if g[-1][:1].isupper() and f in self.defs and q[0] in self.enums.get(f, ()):
                return "::".join((f, *q))
        return frozenset("::".join(g) for g in globs if g[0] in EXTERNAL) or None

    def _by_other_name(self, q: tuple, at: tuple) -> str | None:
        """The definition that `q` means where a `pub use` gives it a name that none has: itself, or the enum of a variant."""
        to = self.meaning(q, at)
        for k, rest in ((to, ()), (to.rpartition("::")[0], q[-1:])) if isinstance(to, str) else ():
            if k in self.defs and k.rpartition("::")[2] not in q and (not rest or rest[0] in self.enums.get(k, ())):
                return k
        return None

    def stands(self, dot: bool, q: tuple, at: tuple) -> str | frozenset[str] | None:
        """What a name of a definition's text stands for: `meaning`, but of a method the traits it may be of, and of a word that may be a
        local or a field only what defines or imports it by name."""
        if dot:
            return self._traits_of(q[0], at) or None
        what = self.meaning(q, at)
        return None if len(q) == 1 and not q[0][0].isupper() and isinstance(what, frozenset) else what

    def _lost(self, to: tuple, at: tuple) -> bool:
        """Whether a `use` of a path of ours leads to nothing this walk reads: no definition, trait, variant, module or macro. A macro may
        have written what it names, and another definition of that name is not it."""
        full = self._absolute(to, at) or ((*at, *to) if (*at, to[0]) in self.names else None)
        if not full or full[0] not in self.crate_names:
            return False
        q = tuple(self._spell(full).split("::"))
        return q not in self.names and q[0] in self.crate_names and q[-1] + "!" not in self.by_name and not self._find(q) and (
            q[:-1] in self.names or not self._find(q[:-1]))

    def _traits_of(self, name: str, at: tuple) -> frozenset[str]:
        """The traits in scope in the module `at` that have a method `name`: one of them may be what `x.name(..)` calls."""
        if (name, at) not in self.scope:
            all_of = {t for k in self.by_name.get(name, ()) if (t := k.rsplit("::", 1)[0]) in self.traits}
            named = {self._find(self._full(q, at)) for q in self.names.get(at, {}).values()} if all_of else set()
            self.scope[name, at] = frozenset(t for t in all_of if t in named or self._here((t.rsplit("::", 1)[-1],), at) == t)
        return self.scope[name, at]

    def _seen(self, crate: str) -> set[str]:
        """`crate` and every crate it depends on, directly or through others: what its code can name, or hold a value of."""
        if crate not in self.sees:
            got, todo = {crate}, list(self.needs[crate])
            while todo:
                if (c := todo.pop()) in self.needs and c not in got:
                    got.add(c)
                    todo += self.needs[c]
            self.sees[crate] = got
        return self.sees[crate]

    def _any(self, name: str, crate: str, kind: str) -> list[str]:
        """The definitions of `name` that code of `crate` may mean where its text gives no owner. `kind`: a "method" call means no free fn, a
        "bare" name none that a block holds, a "path" either. A definition of a crate that `crate` does not depend on can be meant only
        through a trait: that of an `impl Trait for T`."""
        if (name, crate, kind) not in self.picked:
            self.picked[name, crate, kind] = [k for k in self.by_name.get(name, ()) if (kind == "path" or bool(self.reads[k][0][2]) == (kind == "method")) and (
                k.split("::", 1)[0] in self._seen(crate) or (self.owner.get(k) or (None, None))[1])]
        return self.picked[name, crate, kind]

    def _of(self, q: tuple, at: tuple) -> list[str] | None:
        """What `q` = `T::name` may mean when `T` is a type found here: [] for a variant, else the definitions of that name of its impls and of
        traits; None when `T` is no such type or has none, so that the text does not say."""
        if len(q) < 2 or (ty := self._real(self._here(q[:-1], at))) is None:
            return None
        if q[-1] in self.enums.get(ty, ()):
            return []
        return [k for k in self.by_name.get(q[-1], ()) if self.reads[k][0][2] and (self._type_of(k) in (ty, None) or k.rpartition("::")[0] in self.traits)] or None

    def _own(self, key: str, ty: str) -> tuple:
        """The type of the block that holds `key`, as the block writes it: `crate::a::S` where the file imports another S."""
        return self.owner[key][0] if self.owner.get(key) else (ty,)

    def _impls(self, trait: str, name: str) -> set[str]:
        """The definitions of `name` in the impls of `trait`: what a call by the trait's name, or in its own default text, may run."""
        out = set()
        for k in self.by_name[name]:
            if (of := (self.owner.get(k) or (None, None))[1]) and self._here(of, (*self.reads[k][0][0], *self.reads[k][0][1])) in (trait, None):
                out.add(k)
        return out

    def _real(self, hit: str | None) -> str | None:
        """The definition `hit`, or what it is another name of (`type U = S;`)."""
        for _ in range(8):
            at, sub, _, text = self.reads[hit][0] if hit in self.defs else ((), (), None, "")
            m = re.match(r"\s*(?:<[^=]*>)?\s*=\s*([A-Za-z_]\w*(?:::\w+)*)", text)
            if not (m and (to := self._here(tuple(m[1].split("::")), (*at, *sub))) in self.defs):
                break
            hit = to
        return hit if hit in self.defs else None

    def _type_of(self, key: str) -> str | None:
        """The definition of the type the method `key` belongs to; None when it has none or it is not found."""
        if key not in self.types:
            mod, inner, ty, _ = self.reads[key][0]
            hit = self._here(self._own(key, ty), (*mod, *inner)) if ty else None
            self.types[key] = self._real(hit)  # `impl U` of `type U = S;` is of S
        return self.types[key]

    def _receiver(self, name: str, text: str, start: int, at: tuple, hidden: set[str]) -> list[str] | None:
        """The definitions that the call `x.name(..)` whose `.` is at `start` of `text` means when they are the own methods of the type of `x`; None
        when the text does not prove it. Rust looks at a value's type before what it derefs to, there first at what takes the value as it
        stands, then at what takes a `&` of it, and each time at the type's own methods before the traits'."""
        m = RECEIVER.search(text, max(0, start - 200), start)
        got = m and m[1] != "self" and not text[:m.start()].rstrip().endswith((".", ":")) and typed(m[1], tuple(int(x) for x in re.findall(r"\d+", m[2])), text)
        if not got or got[1][0] in hidden or got[1][0] == "Self" or not (ty := self._here(got[1], at)) in self.defs:
            return None
        all_of = [k for k in self.by_name.get(name, ()) if self.reads[k][0][2]]
        of_trait = [k for k in all_of if (self.owner.get(k) or (None, None))[1] or k.rpartition("::")[0] in self.traits]
        own = [k for k in all_of if k not in of_trait and self._type_of(k) == ty]  # none for a `type U = S;`: the methods are those of S
        forms = {self_form(r[3]) for k in own for r in self.reads[k]}
        if len(own) != 1 or len(self.reads[own[0]]) != 1 or None in forms or self.defs[own[0]].startswith("#[") or not re.fullmatch(r"\s*\w+(?:::\w+)*\s*", self.owner[own[0]][2]):
            return None  # none, or some builds or some arguments have it and others not
        mod = self.reads[own[0]][0][0]
        src = blank(self.text[mod][1])
        if self._in_some(mod):
            return None
        spec = rf"spec(?:\(checked\))?\s+fn\s+{name}\b"
        shown = rf"(?:^|[{{}};\]])[ \t]*pub{r'(?:.crate.)?' if mod[0] == at[0] else ''}\s+(?:(?:open|closed|uninterp)\s+)*{spec}"
        if len(re.findall(shown, src, re.M)) != len(re.findall(rf"\b{spec}", src)):
            return None  # a private one is passed over
        behind, form = got[0], forms.pop()
        if behind and form == "self" or not behind and form == "&self" and any(self_form(r[3]) != "&self" for k in of_trait for r in self.reads[k]):
            return None  # a trait's method would be looked at before it
        return own

    def _in_some(self, mod: tuple) -> bool:
        """Whether the file of `mod` is in some builds only, by its own first lines or by a `mod x;` above it."""
        above = [(blank(self.text[mod[:k]][1]), mod[k]) for k in range(1, len(mod)) if mod[:k] in self.text]
        return re.search(r"^\s*#!\[cfg\(", blank(self.text[mod][1]), re.M) is not None or any(
            "#[cfg(" in "".join(attrs_at(b, x.start())[1]) for b, m in above for x in MOD.finditer(b) if x[1] == m)

    def _macro(self, q: tuple, mod: tuple, at: tuple) -> tuple[tuple, str] | None:
        """(the module of its file, the name) of the macro of ours that a call `q!` in the file of `mod`, in the module `at`, means; None when the text does
        not say, or when the macro has two definitions."""
        s, close, macros = macros_of(self.text[mod][1])
        if len(q) == 1 and not all(place_in(s, close, start)[2] for start, *_ in macros.get(q[0], ())):  # one for tests alone hides no other
            some = [mod]
        else:
            to = self.names.get(at, {}).get(q[0]) if len(q) == 1 else q
            full = self._spell(self._absolute(to, at) or (*at, *to) if to else (mod[0], *q)).split("::")
            q, some = full, [r[0] for k in self.by_name.get(full[-1] + "!", ()) if k.split("::", 1)[0] == full[0] for r in self.reads[k]]
        return (some[0], q[-1]) if len(some) == 1 and len(macros_of(self.text[some[0]][1])[2].get(q[-1], ())) == 1 else None

    def _calls(self, mod: tuple, name: str) -> list[tuple[tuple, tuple, str, tuple | None, bool]]:
        """[(the module of its file, the modules inside that, what stands between its brackets, (macro, arm) that writes it, whether each build has it)] of the calls,
        outside tests, of the macro `name` of the file of `mod`."""
        if (mod, name) not in self.calls:
            out = self.calls[mod, name] = []
            said, todo = {name}, [name]  # and each name that a `use` anywhere gives it, or gives that one
            while todo:
                one = todo.pop()
                more = {m for _, text in self.text.values() for m in renamed_in(text).get(one, ())} - said
                said |= more
                todo += more
            for here, (_, text) in self.text.items():
                if not any(x in text for x in said) or not (some := [m for x in said for m in called_in(text).get(x, ())]):
                    continue
                s, close, macros = macros_of(text)
                for m in sorted(some, key=lambda m: m.start()):
                    inner = tuple(x[1] for o in sorted(close) if o < m.start() < close[o] and (x := re.search(r"\bmod\s+(\w+)\s*\Z", s[max(0, o - 80):o])))
                    means = self._macro((*re.sub(r"[\s$]", "", m[1]).split("::")[:-1], m[2]), here, (*here, *inner))
                    by = [(n, next((i for i, x in enumerate(arms) if x[1] < m.start() < x[2]), None), arms) for n, all_of in macros.items() for a, b, arms in all_of if a < m.start() < b]
                    known = not by or len(by) == 1 and by[0][1] is not None
                    sure, _, tests = place_in(s, close, m.start(), by[0][2][by[0][1]][1] if by and known else -1)
                    if means in (None, (mod, name)) and not tests:  # one whose macro the text does not say may be a call of this one
                        out.append((here, inner, s[m.end() + 1:close.get(m.end(), len(s))], (here, *by[0][:2]) if by else None,
                                    sure and known and means is not None and not self._in_some(here)))
        return self.calls[mod, name]

    def _known(self, q: tuple, name: str, call: bool, mod: tuple, text: str, at: int) -> bool:  # `mod` with its inner modules
        """Whether `text` or the repository says what `q`, a name no definition here has, is: see the module's text."""
        low = not name[0].isupper()
        if low and (not call and len(q) == 1 or len(q) == 1 and name in WORDS):  # a local or a field; a keyword
            return True
        if q[0] in PRIMITIVES or name == "Self":
            return True
        path = self.names.get(mod, {}).get(q[0], q)
        full = self._absolute(path, mod) or path
        if full[0] in EXTERNAL or path is not q and full[0] not in self.crate_names and (*mod, full[0]) not in self.text and (*mod, full[0]) not in self.names:
            return True
        if text[max(0, at - 2):at] == "->" or text[max(0, at - 1):at] == "$":  # `x->Some_0`, a variant's field; a macro's parameter
            return True
        if low:  # a parameter, a closure's or a quantifier's variable, a `let`; `T::new` of a type that is none of ours
            return bool(name in self.outside and len(q) == 1 or len(q) == 1 and re.search(rf"(?:[|,(]|\blet|\bghost|\btracked)\s*{name}\s*[:,|)=]", text)
                        or len(q) > 1 and q[-2] in self.outside)
        return len(q) == 1 and re.fullmatch(r"[A-Z]\d?", name) is not None or name in self.words or name in self.outside or (
            len(q) > 1 and q[-2] in self.outside)

    def _asked(self, key: str, q: tuple, given: set[tuple], at: tuple) -> set[str]:
        """The fns of traits that `T::f` means in `call_ensures(T::f, ..)` of `key`, for a type parameter `T` whose traits are `given`: what the trait says of that fn, its
        types among it, is what the text rests on. None when no trait of `given` says it by itself (one that it extends may): the caller must refuse, for a fn of that
        name elsewhere is another's."""
        found = {f"{t}::{q[1]}" for x in given if (t := self._here(x, at)) in self.traits and self.add_contract(f"{t}::{q[1]}")} if len(q) == 2 else set()
        if found:
            self.asked[key] |= found
        return found

    def _callees(self, key: str) -> tuple[set[str], set[str]]:
        """(what `key` reads, the methods it may call: each read only once its type is)."""
        out: set[str] = set(self.written.get(key, ()))
        calls: set[str] = set()
        means = self.means[key] = set()
        macro = key.endswith("!")
        for mod, inner, ty, own in self.reads[key]:
            at = (*mod, *inner)
            own = without_kinds(own) if macro else own
            names = self.names.get(at, {})
            head = (self.owner.get(key) or ("",))[-1]
            if key.rpartition("::")[0] in self.traits:  # `trait Go<S: Rule>`; but the `S` of `impl Go<S> for T` is a type
                head = re.sub(r"^\s*\w+", "", head)
            # The words that declare an enum's variants name nothing else, unless one stands there twice: `enum U { Row(Row) }`.
            hidden = {v for v in self.enums.get(key, ()) if len(re.findall(rf"\b{v}\b", own)) == 1} | params(own) | params(head)
            texts, seen = [(own, at)], set()
            for text, home in texts:
                for word in MACRO_USE.findall(text) if "!" in text else ():  # a macro of ours: a definition, and its text is read here too
                    for k in self.by_name.get(word + "!", ()):
                        out.add(k)
                        if k not in seen and not macro:
                            seen.add(k)
                            texts += [(without_kinds(r[3]), (*r[0], *r[1])) for r in self.reads[k]]
                for dot, q, call, start, qualified in uses(text):
                    name = q[-1]
                    if dot:
                        if call and home == at and text[start:start + 1] == "." and (own_of := self._receiver(name, text, start, at, hidden)):
                            calls.update(own_of)
                            means.add((dot, q, at))
                        elif call and (some := self._any(name, mod[0], "method")):
                            self.loose.add(name)
                            calls.update(some)
                            means.add((dot, q, at))
                        continue
                    if home != at and text[start - 1:start] == "$":  # a macro's parameter, or `$crate`: read where the macro is
                        continue
                    if q[0] in hidden:  # a type parameter, whatever else has its name
                        if len(q) == 1:
                            continue
                        if re.search(r"\bcall_ensures\s*\(\s*\Z", text[:start]):
                            if asked := self._asked(key, q, bounds(own, q[0]) | bounds(head, q[0]), at):
                                out |= asked
                            elif not macro:
                                self.unknown[name].add(key)
                            continue
                        qualified = True
                    if qualified:  # `<S as Rule>::ok`: the types before it are names of their own
                        if some := self._any(name, mod[0], "method" if q[0] in hidden else "path"):  # `T::held` of a type parameter `T` is a block's fn, never a free one
                            self.loose.add(name)
                            out.update(some)
                        elif q[0] not in hidden and (named := self._by_other_name(q, at)):  # `const F: Kind = ..` has the look of `Rule<State = S>`
                            out.add(named)
                        elif not macro and not self._known(q, name, call, at, text, start):
                            self.unknown[name].add(key)
                        continue
                    local = len(q) == 1 and not call and not name[0].isupper()  # it may be a local or a field
                    if q[0] == "Self" and ty:
                        q = (*self._own(key, ty), *q[1:])
                    if local and name not in names and name not in self.by_name:
                        continue
                    if q[0] not in PRIMITIVES and q[0] != "Self":
                        means.add((dot, q, at))
                    if len(q) == 1 and name in names:
                        name = names[name][-1]  # `use a::f as g`: the text says g
                    if len(q) > 1 and not call and q[-2:] in self.contracts and (
                            owner := self._spell(self._full((*names.get(q[0], q[:1]), *q[1:]), at))) in self.contracts[q[-2:]]:
                        out.add(owner)  # `call_ensures(Owner::open, ..)`: what that fn promises; another `Owner` is another type's
                        continue
                    if name not in self.by_name:
                        if named := self._by_other_name(q, at):
                            out.add(named)
                            continue
                        if not macro and not self._known(q, name, call, at, text, start) and (home == at or not self._known(q, name, call, home, text, start)):
                            self.unknown[name].add(key)
                        continue
                    first = names.get(q[0], q)
                    if (self._absolute(first, at) or first)[0] in EXTERNAL:
                        continue
                    if len(q) > 1 and q[0] in names and q[-2] not in self.by_name and (named := self._by_other_name(q, at)):  # `Kind::Row`: a variant, and no `Row` from elsewhere
                        out.add(named)
                        continue
                    hit = self._here(q, at)
                    if not hit and not local and q[0] in names and self._lost(names[q[0]], at):
                        self.unread.append(f"`{name}`, read by {key}, is imported as {'::'.join(names[q[0]])}, and nothing this walk reads defines that")
                    if hit in self.defs:
                        out.add(hit)
                        if (trait := hit.rpartition("::")[0]) in self.traits:
                            out |= self._impls(trait, name)
                    elif call or len(q) > 1 or name[0].isupper() and len(name) > 1:  # else a local, a field or a type parameter
                        self.loose.add(name)
                        if len(q) == 1 and name not in names and binds(name, text):  # nothing in scope has the name: it is the local
                            continue
                        if (some := self._of(q, at)) is not None:
                            out.update(some)
                            continue
                        out.update(some := self._any(name, mod[0], "bare" if len(q) == 1 else "path"))
                        if not some and not macro and not self._known(q, name, call, at, text, start):
                            self.unknown[name].add(key)
        free = {k for k in calls if k in self.always or not self._type_of(k)}
        return out | free, calls - free

    def add_contract(self, key: str) -> bool:
        """Take the exec or proof fn `key`'s signature, requires and ensures as a definition: a root to reach from, never
        what a name resolves to. The first fn of that path; False, and nothing added, when there is none here. A spec fn is a definition
        already, and is read with its body."""
        if key in self.defs:
            return True
        *path, name = key.split("::")
        for i in range(len(path), 0, -1):
            if tuple(path[:i]) in self.text:
                file, text = self.text[tuple(path[:i])]
                got, body, cfgs = next(((x[2], x[3], x[5]) for x in fns(text) if x[1] == name and x[0] == tuple(path[i:])), (None, "", ""))
                if got is not None:
                    if not body:
                        self.unread.append(f"{file}: where the contract of {name} ends is not found")
                    self.defs[key], self.file[key] = cfgs + plain(got), file
                    self.contracts[tuple(key.split("::")[-2:])].add(key)
                    ty = path[-1] if len(path) > i and path[-1][:1].isupper() else None
                    self.reads[key] = [(tuple(path[:i]), tuple(path[i:len(path) - bool(ty)]), ty, got)]
                    return True
        return False

    def add_requires(self, key: str) -> bool:
        """Take what the exec or proof fn `key` asks as a definition: its head and its `requires`, not what it promises. Of a theorem whose `requires` is all that is
        believed of a machine, this is the belief. False when there is none here."""
        if not self.add_contract(key):
            return False
        (module, place, ty, got), *_ = self.reads[key]
        head = re.split(r"\b(?:ensures|returns|decreases|opens_invariants|no_unwind)\b", got, maxsplit=1)[0]
        cut = plain(got)
        self.defs[key] = self.defs[key].removesuffix(cut) + plain(head)
        self.reads[key] = [(module, place, ty, head)]
        return True

    def claims(self, crate: str, word: str) -> list[str]:
        """Every `pub fn` of `crate`, in any of its files, that promises `word` by name."""
        out = []
        for mod, (_, text) in self.text.items():
            if mod[0] == crate and word in text:
                public = set(re.findall(r"\bpub\s+(?:[a-z]+\s+)*fn\s+(\w+)", blank(text)))
                out += ["::".join((*mod, *at, name)) for at, name, got, *_ in fns(text) if name in public and re.search(rf"\bensures\b.*\b{word}\b", got, re.S)]
        return sorted(out)

    def shown(self) -> list[str]:
        """**What a server's root shows**: every `pub fn` with a contract of each crate of ROOTS, in every file that the crate compiles (one by `#[path]` too), at
        any depth, and every fn of a trait that it implements: a server calls a session through one. Nothing proved stands above them, so nothing else notices when one
        promises less, and a new root needs no line in the list. What would hide one goes to `unread`: a macro of an item, a `pub use` of another crate's, a fn behind
        something on its line, two fns of one name on one type in one file, of which only the first would be read."""
        out, roots = [], {name for folder, name in self.crates.items() if OF_ROOT.match(f"{folder}/")}
        files = [(mod, path, blank(text), fns(text)) for mod, (path, text) in self.text.items() if mod[0] in roots]
        near = {"crate", "self", "super", *roots, *(x for _, _, s, _ in files for x in re.findall(r"\bmod\s+(\w+)", s))}
        for mod, path, s, read in files:
            odd = [f"the macro `{x}!`" for either in re.findall(r"^(?!verus!)(\w+)!\s*[({\[]|\b(macro_rules|include)!", s, re.M) for x in either if x]
            odd += [f"`pub use {x}`" for x in re.findall(r"\bpub\s+use\s+(?:::\s*)?(\w+|\{)", s) if x not in near]
            odd += [f"`fn {x}`, on a line where it is not read," for x in Counter(re.findall(r"\bfn\s+(\w+)", s)) - Counter(name for _, name, *_ in read)]
            self.unread += [f"{path}: {x} in a root may show a call that nobody signs" for x in odd]
            public = set(re.findall(r"\bpub\s+(?:[a-z]+\s+)*fn\s+(\w+)", s))
            here = ["::".join((*mod, *place, name)) for place, name, _, _, owner, *_ in read if name in public or owner and owner[1]]
            self.unread += [f"{path}: {x} is there {n} times, and one contract of a name is read" for x, n in Counter(here).items() if n > 1]
            out += here
        return [key for key in out if key not in self.defs or key in self.contracts.get(tuple(key.split("::")[-2:]), ())]  # a spec fn is a definition

    def row_premises(self) -> dict[str, list[str]]:
        """{premise row: the definitions its `names` give}. A gap row states what no premise does, so it names none."""
        out = {}
        for path, text in self.rows.items():
            row = tomllib.loads(text)
            if row.get("kind") == "gap":
                continue
            for name in row["names"]:
                keys = [k for k in self.by_name.get(name.split("::")[-1], ()) if ("::" + k).endswith("::" + name)
                        and k.startswith(row["crate"].replace("-", "_") + "::" if "crate" in row else "")]
                out[path[len(ROWS):] + " " + name] = keys
        return out

    def above(self, key: str) -> list[str]:
        """The full paths of the fns that use the fn `key`, directly or through another proof fn: any fn whose contract or
        body has its name, or an alias a `use` gives it. A method counts only in a file that names its type, and
        a fn only in its own crate and in those built on it: the same name elsewhere is another fn's. A use that is in
        no fn found here is put in `unknown`. Code that runs is above the theorem when it, or the proof it calls, uses it: what it
        asks is asked about. Who calls that code is not: else the whole server would be (12,000 names, by words such as `token`)."""
        todo, seen = [(key.split("::", 1)[0], (), key.rsplit("::", 1)[-1])], {}
        done = set()
        while todo:
            crate, place, name = todo.pop()
            if (crate, place, name) in done:
                continue
            done.add((crate, place, name))
            for mod, (_, text) in self.text.items():
                if name not in words_in(text) or place and place[-1] not in words_in(text) or crate not in self._seen(mod[0]):
                    continue
                more = renamed_in(text).get(name, set()) - {"_"}
                todo += [(crate, (), a) for a in more]
                (by_word, bare), all_fns = fns_by_word(text), fns(text)
                used = {i for w in (name, *more) for i in by_word.get(w, ())}
                for at, f, _, _, owner, _, ghost in (all_fns[i] for i in sorted(used)):
                    ty = at[-1:] if at and at[-1][:1].isupper() else ()
                    seen["::".join((*mod, *at, f))] = None
                    todo += [(mod[0], ty, f)] * ghost
                    # What an impl's fn asks and gives stands in its trait: a root too, and what calls it by the trait.
                    if owner and owner[1] and (trait := self._here(owner[1], (*mod, *at[:-1]))) in self.traits:
                        seen[f"{trait}::{f}"] = None
                        todo += [(trait.split("::", 1)[0], (trait.rsplit("::", 1)[-1],), f)] * ghost
                if not used and name in bare and re.search(rf"\b{name}\b", re.sub(rf"\bfn {name}\b", "", bare)):
                    self.unknown[name].add("::".join(mod))
        seen.pop(key, None)
        return sorted(seen)

    def _writers(self, macro: str) -> set[str]:
        """The macro `macro` and each call that has its text written, itself or through another macro, with that one. A call is a definition too: `name!()`
        of the module where it stands, all of one module together. An item that stands in a call, `struct Held;`, is what the macro makes of it: it is
        read with the macro and that call."""
        got, todo, calls = set(), [macro], []
        while todo:
            if (key := todo.pop()) in got or key not in self.defs:
                continue
            got.add(key)
            name, mod = key[:-1].rsplit("::", 1)[-1], self.reads[key][0][0]
            arms = [pattern for *_, all_of in macros_of(self.text[mod][1])[2].get(name, ()) for pattern, *_ in all_of]
            for here, inner, text, by, _ in self._calls(mod, name):
                if by:  # what another macro writes is written where that one is called
                    todo += [k for k in self.by_name[by[1] + "!"] if self.reads[k][0][0] == here]
                    continue
                call = "::".join((*here, *inner, name + "!()"))
                if (here, inner, None, text) not in self.reads[call]:
                    self.defs[call], self.file[call] = self.defs.get(call, "") + plain(said_once(text, arms)) + ";", self.text[here][0]
                    self.reads[call].append((here, inner, None, text))
                calls.append((call, [k for rule, n in ((DATA, 2), (None, 1)) for m in (starts(rule, text.replace(DOC, "   ")) if rule else SPEC_FN.finditer(text))
                                     if (k := "::".join((*here, *inner, m[n]))) in self.defs]))
        for call, its in calls:
            for key in its:
                self.written.setdefault(key, set()).update(got, {call})
        return got | {call for call, _ in calls}

    def _called(self, macro: tuple[tuple, str, int], asked: tuple, seen: tuple = ()) -> bool:
        """Whether code outside tests has the arm `macro` (module of the file, name, which arm) written in every build, itself or through another macro.
        A call that names a trait of `asked`, or one that no type implements, is none: an impl may be for the types that meet it."""
        mod, name, k = macro
        s, close, macros = macros_of(self.text[mod][1])
        if macro in seen or not place_in(s, close, macros[name][0][0])[0] or self._in_some(mod):
            return False
        for here, inner, call, by, sure in self._calls(mod, name):
            named = self._named_traits(call, (*here, *inner))
            if (sure and not re.search(r"#\[(?!\])|!\[", call) and self._only(macros[name][0][2], k, call) and all(self._implemented(x, asked) for x in named)
                    and (not by or self._called(by, asked, (*seen, macro)))):
                return True
        return False

    @staticmethod
    def _only(arms: list[tuple[str, int, int]], k: int, call: str) -> bool:
        """Whether of all `arms` the `k`th alone may take `call`: with another that may, nobody knows that this one writes it."""
        try:
            return not any("![" in arm[0] for arm in arms) and [i for i, arm in enumerate(arms) if takes(arm[0], call)] == [k]  # `//!` in an arm: not read
        except (OverflowError, RecursionError):
            return False

    def _blocks(self, mod: tuple) -> list[tuple[str, str, tuple, bool, tuple | None]]:
        """[(`impl` or `trait`, its header, the module it stands in, whether only some builds have it, the macro and its arm that write it)] of the file of
        `mod`. One in a macro that Verus does not read there, by a `verus!` around it, is in no build that counts."""
        if mod not in self.blocks:
            s = blank(self.text[mod][1])
            close = braces(s)
            all_of = [(b.start(), close.get(b.end() - 1, len(s)), b[1], b[2], any(x.startswith("#[cfg(") for x in attrs_at(s, b.start())[1])) for b in starts(BLOCK, s)]
            self.blocks[mod] = []
            flat, pairs, macros = macros_of(self.text[mod][1])
            for at, _, kind, head, cfg in all_of:
                around = [b for b in all_of if b[2] == "mod" and b[0] < at < b[1]]
                by = [(name, *arm) for name, defs in macros.items() for a, b, arms in defs if a < at < b for arm in [next(((k, x[1]) for k, x in enumerate(arms) if x[1] < at < x[2]), None) or (None, a)]]
                if by:
                    cfg = cfg or len(by) > 1 or len(macros[by[0][0]]) > 1 or by[0][1] is None or place_in(flat, pairs, at, by[0][2])[:2] != (True, True)
                if kind != "mod":
                    self.blocks[mod].append((kind, head, (*mod, *(b[3].strip() for b in around)), cfg or any(b[4] for b in around), (mod, *by[0][:2]) if by else None))
        return self.blocks[mod]

    def _named_traits(self, text: str, at: tuple) -> set[str]:
        """The traits of ours that `text`, written in the module `at`, names."""
        return {hit for dot, q, *_ in uses(text) if not dot and (hit := self._here(q, at)) in self.traits}

    def _trait(self, trait: str) -> tuple[tuple, list[tuple[str, str, bool, bool]]]:
        """(the module of the file of `trait`, [(name, contract, has a body, is a proof fn)] of its fns)."""
        *place, name = trait.split("::")
        mod = next(tuple(place[:i]) for i in range(len(place), 0, -1) if tuple(place[:i]) in self.text)
        return mod, [(f, contract, body.lstrip().startswith("{"), ghost and f"{trait}::{f}" not in self.defs)
                     for inner, f, contract, body, _, _, ghost in fns(self.text[mod][1]) if (*mod, *inner) == (*place, name)]

    def unproved(self, key: str) -> bool:
        """Whether `key` is a fn without a body of a trait."""
        trait, _, name = key.rpartition("::")
        return trait in self.traits and any(f == name and not body for f, _, body, _ in self._trait(trait)[1])

    def _all_seen(self, trait: str, head: str, mod: tuple, bare: int) -> bool:
        """Whether the `bare` fns without a body that `fns` finds in `trait` are all: each ends in the block's only `;` outside brackets, but for a
        `type` or a `const`, and no macro writes one: each call stands in a clause (CLAUSE), as `seq![x]` does."""
        s = blank(self.text[mod][1])
        at = s.index("{", s.index(head))
        s = STRING.sub(lambda m: " " * len(m[0]), s)  # a bracket in one closes nothing: `#[doc = "]"]`
        end, depth, flat = braces(s).get(at, len(s)), 0, []
        for ch in s[at + 1:end]:
            depth += (ch in "([{") - (ch in ")]}")
            flat.append(ch if not depth or depth == 1 and ch in "([{" else " ")
        flat = "".join(flat)
        return flat.count(";") == bare + len(re.findall(r"\b(?:type|const)\s+(?!fn\b)\w+[^;{]*;", flat)) and all(
            CLAUSE.search(flat, 0, m.start()) for m in re.finditer(r"(?:::\s*)?(?:\$?(?:r#)?\w+\s*::\s*)*(?:r#)?\w+\s*!\s*[({\[]", flat))

    def _implemented(self, trait: str, asked: tuple = ()) -> bool:
        """Whether some type implements `trait` in every build. An impl for the types that meet a trait which no type implements is for none."""
        if trait in asked:
            return False
        if trait not in self.met:
            name = trait.rsplit("::", 1)[-1]
            self.met[trait] = any(
                kind == "impl" and not cfg and (of := owner_of(kind, head)[1]) and self._here(of, at) == trait
                and sum(not dot and self._here(q, at) == trait for dot, q, *_ in uses(head)) == 1  # else it is for the types that meet it already
                and all(self._implemented(x, (*asked, trait)) for x in self._named_traits(head, at) - {trait}) and (not by or self._called(by, (*asked, trait)))
                for mod, (_, text) in self.text.items() if name in text or f"{name} as" in text for kind, head, at, cfg, by in self._blocks(mod))
        return self.met[trait]

    def open_statements(self, keys: list[str]) -> list[str]:
        """The full paths of the fns without a body of each trait of ours that has proof fns only, or that no type implements, and that one of the
        contracts `keys` (`add_contract`), the header of its `impl`, or such a trait or fn in turn names."""
        out, seen, todo = [], set(), []
        for mod, inner, ty, text in (self.reads[k][0] for k in keys if k in self.reads):
            todo.append((text, (*mod, *inner)))
            todo += [(head, at) for kind, head, at, *_ in self._blocks(mod) if ty and kind == "impl" and type_name(kind, head) == ty]
        while todo:
            text, at = todo.pop()
            for trait in self._named_traits(text, at) - seen:
                seen.add(trait)
                mod, its = self._trait(trait)
                if not all(ghost for *_, ghost in its) and self._implemented(trait):
                    continue
                *place, name = trait.split("::")
                for head in [head for kind, head, where, *_ in self._blocks(mod) if kind == "trait" and where == tuple(place) and type_name(kind, head) == name]:
                    todo.append((head, tuple(place)))
                    if not self._all_seen(trait, head, mod, sum(not body for _, _, body, _ in its)):
                        self.unread.append(f"a fn of the trait {trait}, which a contract of the claim takes, is not laid out as rustfmt does, or a macro writes it: not followed")
                for f, contract, body, _ in its:
                    if not body and f"{trait}::{f}" not in self.defs:
                        out.append(f"{trait}::{f}")
                        todo.append((contract, tuple(place)))
        return sorted(out)

    def reach(self, roots: list[str]) -> set[str]:
        """The full paths `roots` read, themselves included; a root that is not defined here reads nothing."""
        todo = [r for r in roots if r in self.defs]
        seen, waiting = set(todo), defaultdict(set)  # type: the methods called that wait for it
        while todo:
            key = todo.pop()
            if key not in self.memo:
                self.memo[key] = self._callees(key)
            reads, calls = self.memo[key]
            new = reads | waiting.pop(key, set())
            for m in calls:
                if self._type_of(m) in seen:
                    new.add(m)
                else:
                    waiting[self._type_of(m)].add(m)
            if own := self._type_of(key):  # a method's `self` is a value of its type
                new.add(own)
            new -= seen
            seen |= new
            todo += new
        return seen


def moved(t0: Tree, x: str, t1: Tree, y: str) -> bool:
    """Whether the definition or trait `y` of `t1` is `x` of `t0` at another place: the same last name and text (of a trait, that of each of its
    spec fns), gone from its old path, new at the other."""
    def says(t: Tree, k: str) -> object:
        return t.defs.get(k) or sorted((d[len(k):], text) for d, text in t.defs.items() if d.startswith(k + "::"))
    return x.rsplit("::", 1)[-1] == y.rsplit("::", 1)[-1] and not (x in t1.defs or x in t1.traits or y in t0.defs or y in t0.traits) and says(t0, x) == says(t1, y)


def turned(t0: Tree, k0: str, t1: Tree, k1: str) -> list[str]:
    """`name: old -> new` for each name in the text of the definition `k1` of `t1` that stands for another thing than in `k0` of `t0`, or
    that `k0` has not. Something that only `moved` is no other thing. A word that is a local there asks too, when an import of its name turns."""
    def split(t: Tree, v: str) -> tuple[str, str]:
        at = v
        while at and at not in t.defs and at not in t.traits:
            at = at.rpartition("::")[0]
        return at, v[len(at):]

    def one(a: str, b: str) -> bool:
        (x, more), (y, rest) = split(t0, a), split(t1, b)
        return a == b or bool(x and y) and more == rest and moved(t0, x, t1, y)

    def same(a: str | frozenset | None, b: str | frozenset | None, traits: bool) -> bool:
        if isinstance(a, str) and isinstance(b, str):
            return one(a, b)
        if isinstance(a, str) or isinstance(b, str):
            return False
        a, b = a or PRELUDE, b or PRELUDE
        less, more = [x for x in a if not any(one(x, y) for y in b)], [y for y in b if not any(one(x, y) for x in a)]
        return not (less or more) or not traits and not (less and more)  # two globs that give one name do not compile

    for t, k in ((t0, k0), (t1, k1)):
        if k not in t.memo and k in t.defs and (t is t1 or k0 != k1 or t0.defs[k0] != t1.defs[k1]):
            t.memo[k] = t._callees(k)

    def agree(use: tuple) -> bool:
        if (id(t0), use) not in t1.agree:
            t1.agree[id(t0), use] = same(t0.stands(*use), t1.stands(*use), use[0])
        return t1.agree[id(t0), use]

    if k0 == k1 and t0.defs.get(k0) == t1.defs[k1]:
        pairs = [("." * u[0] + "::".join(u[1]), {t0.stands(*u)}, {t1.stands(*u)}) for u in t1.means[k1] if not agree(u)]
    else:
        def said(t: Tree, k: str) -> dict[str, set]:
            out = defaultdict(set)
            for dot, q, at in t.means.get(k, ()):
                out["." * dot + "::".join(q)].add(t.stands(dot, q, at))
            return out
        was, now = said(t0, k0), said(t1, k1)
        pairs = [(name, old, new) for name, new in now.items() for old in [was.get(name, {None})] if not (all(
            any(same(a, b, name[0] == ".") for a in old) for b in new) and all(any(same(a, b, name[0] == ".") for b in new) for a in old))]
    say = lambda vs: ", ".join(sorted("|".join(sorted(v)) if isinstance(v, frozenset) else v or "?" for v in vs)) or "?"  # noqa: E731
    if t1.asked.get(k1):  # by which traits: an impl's head gives them, or an import, and neither is in the text of `k1`
        if k0 not in t0.memo:
            t0.memo[k0] = t0._callees(k0)
        old, new = t0.asked.get(k0, set()), t1.asked[k1]
        if not all(any(one(a, b) for b in new) for a in old) or not all(any(one(a, b) for a in old) for b in new):
            pairs.append(("call_ensures", set(old), set(new)))
    return sorted(f"{name}: {say(old)} -> {say(new)}" for name, old, new in pairs)


# A repository whose top is the workspace, as the public one is, seen as one that has it in the folder coral/. What compares two commits by the claim names each file from the top of a repository,
# `coral/core/spec/..`; there no file has such a name, so nothing seemed to change, whatever did.
MARKS = ("Cargo.toml", "tools/claim_roots.toml")  # what a workspace of Coral's has


def _said(at: Path, *args: str, data: str = "") -> str:
    p = subprocess.run(["git", "-C", str(at), *args], input=data, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"git {' '.join(args)} failed: {p.stderr.strip()}")
    return p.stdout.strip()


def at_top(git_dir: Path, rev: str) -> bool:
    """Whether the workspace of REV is the top of its tree, and not the folder coral/. A workspace is known by its MARKS, looked for in both places, and by no name: a folder coral/ may hold anything.
    RuntimeError where REV has none, or one in each place."""
    paths = [f"{at}{m}" for at in ("", "coral/") for m in MARKS]
    rows = [r.split("\t", 1) for r in _said(git_dir, "ls-tree", "--full-tree", rev, "--", *paths).splitlines()]
    files = {path for about, path in rows if about.split()[1] == "blob"}
    top, below = (all(f"{at}{m}" in files for m in MARKS) for at in ("", "coral/"))
    if top and below:
        raise RuntimeError(f"{rev} holds two workspaces of Coral's, at its top and in the folder coral/: which of them is asked about is not clear, and nothing was compared")
    if not top and not below:
        raise RuntimeError(f"{rev} holds no workspace of Coral's, neither at its top nor in a folder coral/ ({', '.join(MARKS)}): nothing was compared")
    return top


@contextlib.contextmanager
def view(git_dir: Path, *revs: str) -> Iterator[tuple[Path, list[str]]]:
    """(a git folder, REVS there), each with the workspace in the folder coral/. Where they have it so already, they are given as they are. The folder is a repository of its own, which borrows the objects
    of the first one and is deleted afterwards; nothing is written there."""
    top = [at_top(git_dir, rev) for rev in revs]
    if not any(top):
        yield git_dir, list(revs)
        return
    with tempfile.TemporaryDirectory() as d:
        _said(Path(d), "init", "--quiet", "--bare")
        objects = _said(git_dir, "rev-parse", "--path-format=absolute", "--git-path", "objects")
        (Path(d) / "objects/info/alternates").write_text(objects + "\n")
        who = ("-c", "user.name=view", "-c", "user.email=view@example.com")
        out = []
        for rev, alone in zip(revs, top):
            tree = _said(git_dir, "rev-parse", f"{rev}^{{tree}}")
            tree = _said(Path(d), "mktree", data=f"040000 tree {tree}\tcoral\n") if alone else tree
            out.append(_said(Path(d), *who, "commit-tree", tree, *(["-p", out[-1]] if out else []), "-m", rev))
        yield Path(d), out
