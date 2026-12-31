"""sign_same.py: whether what a request changes at its head is what was signed, but for names that main itself has changed since. The lander (outside this repository) asks it, in main's own copy, before it asks the Sign-Off Deputy for a second sign.

  same(repo, signed, head, main, files)  -> (yes, why, pairs)     python3 sign_same.py [--json] REPO SIGNED HEAD MAIN [FILE ..]

What is asked of each file: main's new names are put into the signed text and into main's text that it stood on, git merges the signed change onto main's text of today, and the file at HEAD has to be that, letter for letter. So a line in another place,
another line end, a comment that takes a line of code in, one place with the old name still, each is a difference. Where that is not the text, both are laid out by rustfmt first and merged again (a longer name breaks a line anew, and a list of `use` is
sorted), and the same is asked. Where main has the program that lays out the text inside `verus!` too (OWN_FORM), both are laid out by it as well: by main's copy, with main's pins. A change that git cannot merge without a clash, another mode, a file more or less: a difference. A binary file has to be the same blob.

A pair a -> b is main's when, in one landing, every place where the one stood in the lines that it changed has the other now and nothing else in these lines is another. It counts here when
  - no line of Rust code in the whole tree has `a` any more, neither behind that landing nor where HEAD stands: else main called something else by a new name, and `a` lives on with its old meaning;
  - the request says `a` no more and never said `b` at SIGNED, and no line of its Rust code has `a` behind a quotation mark: a word in a string can name something else, as a kernel's symbol;
  - the crate of each file that it is put into had no `b` before that landing (a file outside the crates: nothing in the tree had it). When another crate has a `b` of its own, a line that would mean that one says so by a path or a `use`, which is a difference;
  - a glob import says nothing of the kind. So in a compared file with one in it, at SIGNED or at HEAD: no file of the whole tree had `b` before that landing, the landing wrote `b` in no Rust file where `a` had not stood, and no later landing brought `b` into
    another file (`two_things`). What stays open: a `b` from outside the repository.
A file that main moved is compared under its new path when git calls it the same file, and a file of the request's own in a folder that main moved whole, under the folder's new place.

It only says yes or no. For which kinds of sign the answer counts, that the counted lines are the same and that the check has passed, is the lander's to ask."""
import json, os, re, subprocess, sys, tempfile

PIECE = re.compile(r"[^\W\d]\w*|\d\w*|\s+|.", re.S)
NAME = re.compile(r"[^\W\d]\w*\Z")
OWN_FORM = "rust_form.py"  # in coral/tools: the form of a file with a `verus!` block; a tree without it has rustfmt's form alone
BLOCK = re.compile(r"\bverus\s*!\s*\{")
GLOB = re.compile(r"::\s*(?:\*|/[*/])|\buse\s[^;()]*[{,]\s*\*")  # `a::*`, `a::{b, *}`, and a comment behind the `::`, which could hide one


def git(repo, *a, ok=(0,)):
    p = subprocess.run(["git", "-C", repo, "-c", "core.quotepath=off", *a], capture_output=True)
    if p.returncode not in ok:
        raise RuntimeError(f"git {a[0]} rc {p.returncode}: {p.stderr.decode(errors='replace').strip()[:160]}")
    return p.stdout.decode(errors="surrogateescape")


def blobs(repo, ids):
    """{id: its bytes}, by one process of git."""
    ids = sorted({i for i in ids if i.strip("0")})
    data = subprocess.run(["git", "-C", repo, "cat-file", "--batch"], input="".join(f"{i}\n" for i in ids).encode(), capture_output=True, check=True).stdout
    out, at = {}, 0
    for i in ids:
        end = data.index(b"\n", at)
        said = data[at:end].split()
        if len(said) != 3 or said[1] != b"blob":
            raise RuntimeError(f"{i} is no file")
        out[i], at = data[end + 1:end + 1 + int(said[2])], end + 2 + int(said[2])
    return out


def changed(repo, a, b):
    """{file: ((mode, blob) at a, (mode, blob) at b)} of the files that a..b changes."""
    rows = git(repo, "diff", "--raw", "--no-abbrev", "--no-renames", "-z", a, b).split("\0")
    return {f: ((x[0][1:], x[2]), (x[1], x[3])) for what, f in zip(rows[::2], rows[1::2]) for x in [what.split()]}


def pieces(lines):
    """The names and all else of some lines, without the white space: a formatter breaks a line anew when a name grows."""
    return [x for x in PIECE.findall("\n".join(lines)) if not x.isspace()]


def hunks(repo, a, b, moves=False):
    """{file: [(lines taken away, lines added)]} of a..b, hunk by hunk in their order. moves: a file that git calls the same one in another place is read as one, under both names."""
    out, f = {}, None
    for ln in git(repo, "diff", "-U0", "-M" if moves else "--no-renames", "--no-color", "--no-ext-diff", "--full-index", a, b).split("\n"):
        if ln.startswith("diff --git "):
            name = ln.removeprefix("diff --git a/")
            f = out.setdefault(name if moves else name[:(len(name) - 3) // 2], [])
            f.append(([], []))
            begun = False
        elif ln.startswith("@@"):
            begun = True
            f.append(([], []))
        elif f is not None and not begun:
            if ln.startswith(("Binary files", "index ", "old mode", "new mode", "deleted file", "new file")) and not (ln.startswith("index ")):
                f[-1][0].append(re.sub(r"\b[0-9a-f]{40}\b", "", ln))  # a mode, a binary, a file that comes or goes: a change without lines
        elif f is not None and ln[:1] in "+-" and ln[:1]:
            f[-1][ln[0] == "+"].append(ln[1:])
    return out


def differ(x, y):
    """{old: new} of the names in which two rows of pieces differ, None when anything else does, or one name has two others, or two one."""
    if len(x) != len(y):
        return None
    to, back = {}, {}
    for a, b in zip(x, y):
        if NAME.match(a) and NAME.match(b):
            if to.setdefault(a, b) != b or back.setdefault(b, a) != a:
                return None
        elif a != b:
            return None
    return {a: b for a, b in to.items() if a != b}


def renamed(text, pairs):
    return "".join(pairs.get(x, x) for x in PIECE.findall(text))


def merged(ours, base, theirs):
    """git's own merge of three texts, None when they clash."""
    with tempfile.TemporaryDirectory(prefix="sign-same-") as d:
        for name, text in (("ours", ours), ("base", base), ("theirs", theirs)):
            with open(f"{d}/{name}", "wb") as f:
                f.write(text.encode(errors="surrogateescape"))
        p = subprocess.run(["git", "merge-file", "-p", *(f"{d}/{x}" for x in ("ours", "base", "theirs"))], capture_output=True)
    return p.stdout.decode(errors="surrogateescape") if p.returncode == 0 else None


def laid_out(text, settings):
    """A Rust text as rustfmt lays it out, None when it cannot."""
    with tempfile.NamedTemporaryFile("w", suffix=".toml") as f:
        f.write(settings)
        f.flush()
        try:
            p = subprocess.run(["rustfmt", "--edition", "2021", "--config-path", f.name], input=text.encode(errors="surrogateescape"), capture_output=True)
        except OSError:
            return None
    return p.stdout.decode(errors="surrogateescape") if p.returncode == 0 else None


def own_form(repo, main, settings, d):
    """The program that lays out a file with a `verus!` block, as main has it, put into the folder `d` with main's pins and settings: `f(text, path)`, None for a text that it does not take. None when main has none."""
    os.makedirs(f"{d}/tools")
    for name in (OWN_FORM, "lint-tools.env"):
        text = git(repo, "show", f"{main}:coral/tools/{name}", ok=(0, 128))
        if not text:
            return None
        with open(f"{d}/tools/{name}", "w", errors="surrogateescape") as f:
            f.write(text)
    with open(f"{d}/rustfmt.toml", "w") as f:
        f.write(settings)

    def laid(text, path):
        p = subprocess.run([sys.executable, "-B", os.path.join(d, "tools", OWN_FORM), "--path", path, "--config-path", f"{d}/rustfmt.toml"], input=text.encode(errors="surrogateescape"), capture_output=True)
        return p.stdout.decode(errors="surrogateescape") if p.returncode == 0 else None
    return laid


def differs(f, base, signed, main, head, settings, own=None):
    """Why the file at HEAD is another text than the signed change on main's text of today; None when it is that text. base and signed have main's new names already; a text is None where the file is not. own: own_form's answer."""
    if (base is None) != (main is None):
        return "main made this file or took it away since"
    if head is None or signed is None:
        if (head is None) != (signed is None):
            return "one of the two takes the file away"
        return None if base == main else "it is taken away, and main has changed it since"
    ways = [lambda x: x] + ([lambda x: laid_out(x, settings)] if f.endswith(".rs") else [])
    if own and f.endswith(".rs") and head and BLOCK.search(head):
        ways.append(lambda x: own(x, f))
    clash = True
    for way in ways:
        a, b = way(signed), way(base) if base is not None else ""
        if a is None or b is None:
            continue
        want = a if base is None else merged(a, b, main)
        if want is None:
            continue
        if want == head or way(want) == head:
            return None
        if clash:
            clash, first = False, want
    if clash:
        return "the signed change does not merge onto main's text without a clash"
    x, y = first.split("\n"), head.split("\n")
    n = next((n for n, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y)))
    return f"line {n + 1} is `{(y[n] if n < len(y) else '').strip()[:90]}`, and the signed change makes it `{(x[n] if n < len(x) else '').strip()[:90]}`"


def home(f):
    """The crate folder of a file, by where its src, tests, benches or examples begin; "" for any other file: there a name has to be new in the whole tree."""
    m = re.match(r"(.+?)/(?:src|tests|benches|examples)/", f)
    return m[1] if m else ""


def renames(repo, old, new, only):
    """{a: (b, the crates that had a `b` of their own before, the landing that made the last b)} of the names in `only` that main's landings old..new changed (the docstring's rule); a chain a -> b -> c as a -> c. "" among the crates: some file outside them had it."""
    out = {}
    for c in git(repo, "rev-list", "--first-parent", "--reverse", f"{old}..{new}").split():
        now = {b: a for a, (b, _, _) in out.items()}
        look = (only - out.keys()) | now.keys()
        told = look and git(repo, "diff", "--no-renames", "--no-color", "--name-only", "-G", r"\b(" + "|".join(sorted(map(re.escape, look))) + r")\b", f"{c}^", c).strip()
        got, bad = {}, set()
        for rows in hunks(repo, f"{c}^", c, moves=True).values() if told else ():
            for x, y in rows:
                if x and y and (d := differ(pieces(x), pieces(y))):
                    for a, b in d.items():
                        if a in look and got.setdefault(a, b) != b:
                            bad.add(a)
        got = {a: b for a, b in got.items() if a not in bad and list(got.values()).count(b) == 1}
        for a, b in got.items():
            had = {home(ln.split(":", 1)[1]) for ln in git(repo, "grep", "-lw", "--fixed-strings", b, f"{c}^", ok=(0, 1)).split("\n") if ln}
            if a in now:
                out[now[a]] = (b, out[now[a]][1] | had, c)
            else:
                out[a] = (b, had, c)
    return {a: x for a, x in out.items() if x[0] != a}


def lives(repo, a, *revs):
    """A place in Rust code where the name `a` still stands at one of these commits, else None. A comment that names the old thing gives it no meaning."""
    for rev in revs:
        for ln in git(repo, "grep", "-w", "--fixed-strings", a, rev, "--", "*.rs", ok=(0, 1)).split("\n"):
            if ln and re.search(rf"\b{a}\b", re.sub(r'^([^"]*?)//.*', r"\1", ln.split(":", 2)[2])):
                return ln.split(":", 2)[1]
    return None


def two_things(repo, a, b, had, c, new):
    """Why, where a glob import stands, `b` could be another thing than what `a` was: landing c made the one the other, and `new` is the main that the head stands on. None when it cannot."""
    def files(name, rev):
        return {ln.split(":", 1)[1] for ln in git(repo, "grep", "-lw", "--fixed-strings", name, rev, ok=(0, 1)).split("\n") if ln}
    if had:
        return f"`{b}` stood in {sorted(had)[0] or 'the tree'} before main called `{a}` so"
    moved = {}
    for ln in git(repo, "diff", "-M", "--diff-filter=R", "--name-status", f"{c}^", c).split("\n"):
        if ln.count("\t") == 2:
            _, x, y = ln.split("\t")
            moved[x] = y
    there = files(b, c)
    if more := {f for f in there - {moved.get(f, f) for f in files(a, f"{c}^")} if f.endswith(".rs")}:  # the list of what is gone names both
        return f"the landing that made `{a}` `{b}` wrote it in {sorted(more)[0]} too, where `{a}` had not stood"
    if more := files(b, new) - there:
        return f"a later landing wrote `{b}` in {sorted(more)[0]}"
    return None


def folders(repo, old, new, moved):
    """{folder: its new place} of the folders that main has moved whole: nothing stands under the old one any more, and all files that git calls moved went from it to one place. The request's own new files move with them."""
    out = {}
    for a, b in moved.items():
        x, y = a.split("/")[:-1], b.split("/")[:-1]
        while x and y:
            out.setdefault("/".join(x) + "/", set()).add("/".join(y) + "/")
            if x[-1] != y[-1]:
                break
            x, y = x[:-1], y[:-1]
    return {a: next(iter(b)) for a, b in out.items() if len(b) == 1 and a != next(iter(b)) and not git(repo, "ls-tree", "--name-only", new, "--", a).strip()}


def same(repo, signed, head, main, files=()):
    base = [git(repo, "merge-base", main, x).split()[0] for x in (signed, head)]
    if git(repo, "merge-base", "--is-ancestor", base[0], base[1], ok=(0, 1)) or subprocess.run(["git", "-C", repo, "merge-base", "--is-ancestor", *base]).returncode:
        return False, "the head stands on an older main than the signed one", {}
    moved = {}
    for ln in git(repo, "diff", "-M", "--diff-filter=R", "--name-status", *base).split("\n"):
        if ln.count("\t") == 2:
            _, a, b = ln.split("\t")
            moved[a] = b
    was, now = changed(repo, base[0], signed), changed(repo, base[1], head)
    dirs = sorted(folders(repo, *base, moved).items(), key=lambda x: -len(x[0]))

    def at(f):
        return moved.get(f) or next((b + f[len(a):] for a, b in dirs if f.startswith(a)), f)
    earlier = {at(f): f for f in was}
    if len(earlier) != len(was):
        return False, "two of its files have one place now", {}
    was = {at(f): x for f, x in was.items()}
    if files:
        want = {at(f) for f in files} | set(files)
        was, now = ({f: x for f, x in side.items() if f in want} for side in (was, now))
    if was.keys() != now.keys():
        return False, "other files: " + ", ".join(sorted(was.keys() ^ now.keys())[:4]), {}
    if not was:
        return False, "no file to compare", {}
    lines = [{f: "\n".join(ln for row in rows for side in row for ln in side) for f, rows in hunks(repo, *x).items()} for x in ((base[0], signed), (base[1], head))]
    lines = [{f: lines[0].get(earlier[f], "") for f in was}, {f: lines[1].get(f, "") for f in now}]
    words = [{x for t in side.values() for x in PIECE.findall(t) if NAME.match(x)} for side in lines]
    beside = {x for f, rows in hunks(repo, *base).items() if f in was or f in {earlier[x] for x in was} for row in rows for ln in row[0] for x in PIECE.findall(ln) if NAME.match(x)} - words[0]
    told = renames(repo, *base, words[0] - words[1] | beside)
    made = {a: x for a, x in told.items() if a in words[0] and x[0] in words[1]}
    near = {a: b for a, (b, _, _) in told.items() if a in beside}  # names of main's own lines beside the request's: git clashes over them, and what stands there at HEAD has to be main's text whatever they say
    pairs = {a: b for a, (b, _, _) in made.items()}
    for a, (b, _, c) in sorted(made.items()):
        if b in words[0]:
            return False, f"`{b}` stood in the signed change already, as another thing than what main calls so now", {}
        if where := lives(repo, a, c, base[1]):
            return False, f"main calls something `{b}` now that was `{a}`, and `{a}` still lives in {where}", {}
    data = blobs(repo, [i for side in (was, now) for ends in side.values() for _, i in ends])
    settings = git(repo, "show", f"{base[1]}:coral/rustfmt.toml", ok=(0, 128))
    seen = {}
    d = tempfile.TemporaryDirectory(prefix="sign-same-form-")
    own = own_form(repo, base[1], settings, d.name)
    for f in sorted(was):
        (_, b0), (mode, s) = was[f]
        (_, b1), (mode_now, h) = now[f]
        if mode != mode_now:
            return False, f"{f}: its mode is {mode_now}, and was {mode}", {}
        raw = [data.get(i) for i in (b0, s, b1, h)]
        if any(b"\0" in x for x in raw if x is not None):
            if raw[0] != raw[2] or raw[1] != raw[3]:
                return False, f"{f}: a binary file that is another one", {}
            continue
        text = [None if x is None else x.decode(errors="surrogateescape") for x in raw]
        here = [a for a in sorted(pairs) if re.search(rf"\b{a}\b", lines[0][f])]
        glob = next((m for x in (text[1], text[3]) if x is not None and f.endswith(".rs") and (m := GLOB.search(x))), None)
        for a in here:
            b, had, c = made[a]
            if f.endswith(".rs") and re.search(rf'"[^"\n]*\b{a}\b', lines[0][f]):
                return False, f"{f}: `{a}` stands in a string of the signed lines, where it need not be what main calls `{b}` now", {}
            if glob:
                if a not in seen:
                    seen[a] = two_things(repo, a, b, had, c, base[1])
                if seen[a]:
                    return False, f"{f} has a glob import (`{' '.join(glob[0].split())[-40:]}`), and {seen[a]}", {}
            if had & ({home(f), home(earlier[f])} if home(f) else had):
                return False, f"{f}: main calls `{a}` now `{b}`, a name that {home(f) or 'the tree'} had already for something else", {}
        text[:2] = (x if x is None else renamed(x, {**near, **pairs}) for x in text[:2])
        if why := differs(f, text[0], text[1], text[2], text[3], settings, own):
            return False, f"{f}: {why}", {}
    return True, f"{len(was)} file(s) the same" + (f" but for {len(pairs)} name(s) that main changed" if pairs else ""), pairs


def main(argv):
    as_json = argv[:1] == ["--json"]
    repo, signed, head, onto, *files = argv[as_json:]
    yes, why, pairs = same(repo, signed, head, onto, files)
    print(json.dumps({"same": yes, "why": why, "pairs": pairs}) if as_json else " ".join(["SAME" if yes else "NOT THE SAME", why, *(f"{a}->{b}" for a, b in sorted(pairs.items()))]))
    return 0 if yes else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
