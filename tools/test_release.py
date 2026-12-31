#!/usr/bin/env python3
"""Tests of the release: release_prepare.py and release_run.py against stand-ins on this machine alone, a bare git folder for the public repository and a small server for crates.io. Each refusal is shown by a planted fault.

Run: python3 coral/tools/test_release.py   (needs git; no cargo, no network)
"""
# bar-reads: coral/tools/release_prepare.py coral/tools/release_run.py coral/tools/release_manifest.py coral/tools/release_rehearsal.py coral/tools/publish.py coral/tools/export_release.py

from __future__ import annotations

import ast
import contextlib
import fcntl
import gzip
import hashlib
import http.server
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import release_manifest as rm  # noqa: E402
import release_prepare as rp  # noqa: E402
import release_run as run  # noqa: E402

Stop = rm.Stop
V = "0.1.0"
CRATES = {"coral-spec": [], "coral-ops": ["coral-spec"], "coral-sdk": ["coral-ops", "outer"], "coral-alpha": ["coral-spec"], "coral-std": ["coral-alpha", "coral-sdk"], "coral-aaa": ["coral-std"]}
ORDER = ["coral-spec", "coral-ops", "coral-sdk", "coral-alpha", "coral-std", "coral-aaa"]
OUTER = hashlib.sha256(b"outer").hexdigest()
PACE = {"new": [50, 0.01], "known": [50, 0.01], "index_wait": 0.4, "index_poll": 0.02, "timeout": 0.5}
WORDS = '''import hashlib, re
def word_hash(w): return hashlib.sha256(w.encode()).hexdigest()[:16]
HOST_HASHES = frozenset({word_hash("buildbox7")})
def findings(text, hashes=HOST_HASHES):
    return [(n, why) for n, line in enumerate(text.splitlines(), 1) for why, bad in (("names a private host", any(word_hash(w) in hashes for w in re.findall("[a-z0-9]+", line.lower()))), ("names a private path", "/ho" + "me/ann/" in line)) if bad]
'''


def git(at: Path, *args: str) -> str:
    who = {f"GIT_{r}_{k}": v for r in ("AUTHOR", "COMMITTER") for k, v in (("NAME", "one"), ("EMAIL", "one@example.com"), ("DATE", "2026-01-01T00:00:00Z"))}
    return subprocess.run(["git", "-C", str(at), *args], check=True, capture_output=True, text=True, env={**os.environ, **who}).stdout.strip()


def archive(at: Path, name: str, needs: list[str], more: dict[str, str] | None = None, version: str = V) -> None:
    deps = "".join(f'[dependencies.{d}]\nversion = "{"1.0" if d == "outer" else "=" + V}"\n' for d in needs)
    files = {"Cargo.toml": f'[package]\nname = "{name}"\nversion = "{version}"\ndescription = "d"\nlicense = "MIT"\nreadme = "README.md"\nkeywords = ["verus"]\n{deps}', "README.md": f"# {name}\n", "LICENSE": "MIT\n", "src/lib.rs": "", **(more or {})}
    with (at / f"{name}-{version}.crate").open("wb") as f, gzip.GzipFile("", "wb", fileobj=f, mtime=0) as z, tarfile.open(fileobj=z, mode="w") as tar:  # the same bytes at any hour
        for rel, text in files.items():
            info = tarfile.TarInfo(f"{name}-{version}/{rel}")
            info.size = len(text.encode())
            tar.addfile(info, io.BytesIO(text.encode()))


class CratesIo(http.server.ThreadingHTTPServer):
    """The index, the pages and the upload of a registry, with the faults that a test sets."""

    def __init__(self):
        self.reset()
        super().__init__(("127.0.0.1", 0), Answer)
        threading.Thread(target=self.serve_forever, daemon=True).start()
        self.at = {"index": f"http://127.0.0.1:{self.server_port}/index", "api": f"http://127.0.0.1:{self.server_port}", "files": f"http://127.0.0.1:{self.server_port}/files"}

    def reset(self):
        self.has = {("outer", "1.0.3"): OUTER, ("coral-spec", "0.0.1"): "00"}
        self.owner = {"outer": ["else"], "coral-spec": ["me"]}
        self.hidden, self.yanked, self.sent, self.calls, self.faults, self.tokens, self.files, self.when = set(), set(), [], [], [], set(), {}, {}

    def handle_error(self, request, client_address):
        pass  # a client that hangs up is what some tests are about


class Answer(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code: int, body, **headers):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        for k, v in headers.items():
            self.send_header(k.replace("_", "-"), v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        s, parts = self.server, self.path.strip("/").split("/")
        s.calls.append("GET")
        if parts[0] == "index":
            got = [{"name": n, "vers": v, "cksum": c, "yanked": (n, v) in s.yanked, **({"pubtime": s.when[n, v]} if (n, v) in s.when else {})} for (n, v), c in s.has.items() if n == parts[-1] and (n, v) not in s.hidden]
            return self.reply(200, "\n".join(map(json.dumps, got)).encode()) if got else self.reply(404, {})
        if parts[0] == "files":
            return self.reply(200, s.files[parts[-1]]) if parts[-1] in s.files else self.reply(404, {})
        name, rest = parts[3], parts[4:]
        if not any(n == name for n, _ in s.has):
            return self.reply(404, {})
        if rest == ["owners"]:
            return self.reply(200, {"users": [{"login": x} for x in s.owner.get(name, [])]})
        if rest:
            return self.reply(200, {"version": {"checksum": s.has[name, rest[0]]}}) if (name, rest[0]) in s.has else self.reply(404, {})
        self.reply(200, {"crate": {"id": name}})

    def do_PUT(self):
        s = self.server
        s.calls.append("PUT")
        body = self.rfile.read(int(self.headers["Content-Length"]))
        n = struct.unpack("<I", body[:4])[0]
        about, data = json.loads(body[4:4 + n]), body[8 + n:]
        assert struct.unpack("<I", body[4 + n:8 + n])[0] == len(data) and self.path == "/api/v1/crates/new"
        s.tokens.add(self.headers["Authorization"])
        s.sent.append(about["name"])
        fault = s.faults.pop(0) if s.faults else "ok"
        key = about["name"], about["vers"]
        if fault == "limit":
            return self.reply(429, {"errors": [{"detail": "too many new crates"}]}, Retry_After="0")
        if fault == "refused":
            return self.reply(403, {"errors": [{"detail": f"not yours, says {self.headers['Authorization']}"}]})
        if fault == "500":
            return self.reply(500, b"")
        if fault != "lost":
            s.has[key] = hashlib.sha256(data).hexdigest() if fault != "other" else "ff"
            s.owner.setdefault(about["name"], ["me"])
        if fault == "late":
            s.hidden.add(key)
        if fault in ("lost", "arrived", "other"):
            return self.connection.close()
        self.reply(200, {"warnings": {}})


class Base(unittest.TestCase):
    """A workspace of six crates in a repository, a public repository with one commit, and a registry that has one of the names."""

    @classmethod
    def setUpClass(cls):
        cls.io = CratesIo()
        cls.addClassCleanup(cls.io.server_close)
        cls.addClassCleanup(cls.io.shutdown)

    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.io.reset()
        self.top = Path(t.name).resolve()
        self.repo, self.ws, self.public, self.out = self.top / "repo", self.top / "repo/coral", self.top / "public", self.top / "staged"
        for rel, text in {".gitignore": "__pycache__/\n", "ci/public_text_check.py": WORDS, "secret-notes.md": "of the private repository\n", "coral/LICENSE": "MIT\n", "coral/README.md": "# Coral\nTABLE\n", "coral/CLAUDE.md": "for agents\n",
                          "coral/Cargo.toml": f'[workspace.package]\nversion = "{V}"\nrepository = "{self.public}"\n', "coral/tools/hygiene.py": "print('clean')\n", "coral/src/run.sh": "true\n",
                          "coral/release/not-public.toml": '[[left_out]]\npath = "CLAUDE.md"\nwhy = "for agents"\n'}.items():
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / rel).write_text(text)
        (self.ws / "src/run.sh").chmod(0o755)
        (self.ws / "src/link").symlink_to("../LICENSE")
        git(self.repo, "init", "-q", "-b", "main")
        self.commit()
        old = self.top / "old"
        (old / "crates").mkdir(parents=True)
        (old / "crates/one.rs").write_text("old\n")
        (old / "README.md").write_text("old\n")
        git(old, "init", "-q", "-b", "main")
        git(old, "add", "-A")
        git(old, "commit", "-qm", "alpha")
        git(self.top, "clone", "-q", "--bare", str(old), str(self.public))
        self.head = git(self.public, "rev-parse", "main")
        self.crates, self.more, self.names, self.passes = dict(CRATES), {}, {}, 0
        for at, name, new in ((rp.publish, "metadata", lambda ws: {}), (rp.publish, "check", lambda meta: ([], sorted(self.crates))), (rp.publish, "fill", self.fill), (rp.publish, "stage", self.stage),
                              (rp.rr, "Tree", lambda *a, **k: types.SimpleNamespace(release=lambda: sorted(self.crates), gpus=k["gpus"])), (rp.rr, "archives", self.rehearse), (rp.rr, "users", self.rehearse),
                              (rp.replay_sources, "coverage", lambda root: ["h100: a line"])):
            p = mock.patch.object(at, name, new)
            p.start()
            self.addCleanup(p.stop)

    def commit(self) -> None:
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-qm", "x", "--allow-empty")
        self.sha = git(self.repo, "rev-parse", "HEAD")
        git(self.repo, "update-ref", "refs/remotes/origin/main", self.sha)

    def fill(self, tree: Path) -> list[str]:
        (tree / "README.md").write_text((tree / "README.md").read_text().replace("TABLE", "| a table |"))
        return ["README.md"]

    def stage(self, tree, names, out) -> int:
        (out / "archives").mkdir(parents=True)
        for n in names:
            archive(out / "archives", n, self.crates[n], self.more.get(n))
        for d, cksum in {**{f"{n}-{V}": rm.sha256(out / f"archives/{n}-{V}.crate") for n in names}, "outer-1.0.3": OUTER}.items():
            (out / "crates" / d).mkdir(parents=True)
            (out / "crates" / d / "Cargo.toml").write_text(f'[package]\nname = "{d.rsplit("-", 1)[0]}"\nversion = "{d.rsplit("-", 1)[1]}"\n')
            (out / "crates" / d / ".cargo-checksum.json").write_text(json.dumps({"package": cksum}))
        return 0

    def published(self, name: str, needs: list[str], more: dict[str, str] | None = None) -> Path:
        """Uploads NAME, as somebody did by hand before, and gives the list that names it."""
        at = self.top / "before"
        at.mkdir(exist_ok=True)
        archive(at, name, needs, more)
        data = (at / f"{name}-{V}.crate").read_bytes()
        self.io.files[f"{name}-{V}.crate"], self.io.has[name, V], self.io.owner[name] = data, hashlib.sha256(data).hexdigest(), ["me"]
        (at / "list").write_text("".join(f"{hashlib.sha256(d).hexdigest()} {f}\n" for f, d in self.io.files.items()))
        return at / "list"

    def rehearse(self, t, work, *part) -> int:
        print("PASS a crate builds\nrehearsal: 1 of 1 passed" if not self.passes else "FAIL coral-std: builds from its archive\nrehearsal: 0 of 1 passed")
        return self.passes

    def prepare(self, **more) -> dict:
        """The manifest; what is printed goes to self.said."""
        with contextlib.redirect_stdout(io.StringIO()) as said, mock.patch.object(sys, "__stdout__", io.StringIO()):
            self.digest = rp.prepare(more.pop("ws", self.ws), more.pop("commit", self.sha), more.pop("out", self.out), more.pop("owners", ["me"]), registry=self.io.at, pace=PACE, **more)
        self.said = said.getvalue()
        return json.loads((self.out / "manifest.json").read_text())

    def refused(self, words: str, call, *args, **more) -> str:
        with self.assertRaises(Stop) as e:
            call(*args, **more)
        self.assertIn(words, str(e.exception))
        return str(e.exception)


class Prepare(Base):
    def test_a_whole_release_is_staged_and_nothing_is_written_elsewhere(self):
        calls, real = [], subprocess.run
        with mock.patch.object(subprocess, "run", lambda cmd, *a, **k: calls.append(cmd) or real(cmd, *a, **k)):
            m = self.prepare()
        self.assertGreater(len([c for c in calls if c[0] == "git"]), 10)
        self.assertFalse([c for c in calls if {"push", "publish", "login", "send-pack"} & set(map(str, c))])
        self.assertEqual(set(self.io.calls), {"GET"})
        self.assertEqual(git(self.public, "for-each-ref", "--format=%(objectname) %(refname)"), f"{self.head} refs/heads/main")
        self.assertEqual([a["name"] for a in m["archives"]], ORDER)
        self.assertEqual([a["group"] for a in m["archives"]], ["coral-sdk"] * 3 + ["coral-std"] * 2 + ["rest"])
        self.assertEqual([a["known"] for a in m["archives"]], [True] + [False] * 5)
        self.assertEqual(m["changes"], {"Cargo.toml": {"added": 1, "changed": 0, "deleted": 0}, "LICENSE": {"added": 1, "changed": 0, "deleted": 0}, "README.md": {"added": 0, "changed": 1, "deleted": 0},
                                        "crates/": {"added": 0, "changed": 0, "deleted": 1}, "release/": {"added": 1, "changed": 0, "deleted": 0}, "src/": {"added": 2, "changed": 0, "deleted": 0}, "tools/": {"added": 1, "changed": 0, "deleted": 0}})
        self.assertIn("D\tcrates/one.rs\n", (self.out / "changes.tsv").read_text())
        self.assertEqual((m["left_out"], m["filled"], m["source"]["commit"]), ([{"path": "CLAUDE.md", "why": "for agents"}], ["README.md"], self.sha))
        self.assertGreater(len(m["checks"]), 12)

    def test_the_public_commit_stands_on_the_public_history_and_holds_nothing_private(self):
        c = self.prepare(with_=["Two <two@example.com>"])["commit"]
        g = self.out / "public.git"
        self.assertEqual(git(g, "rev-list", "release").split(), [c["id"], self.head])
        self.assertEqual(git(g, "log", "-1", "--format=%an <%ae>|%B", "release"), f"one <one@example.com>|{c['message'].strip()}")
        self.assertTrue(c["message"].endswith("\n\nCo-Authored-By: Two <two@example.com>\n"))
        self.assertNotIn(self.sha, c["message"])
        files = git(g, "ls-tree", "-r", "--name-only", "release").split()
        self.assertEqual(sorted(files), ["Cargo.toml", "LICENSE", "README.md", "release/not-public.toml", "src/link", "src/run.sh", "tools/hygiene.py"])
        for private in (self.sha, git(self.repo, "rev-parse", f"{self.sha}:secret-notes.md"), git(self.repo, "rev-parse", f"{self.sha}:coral/CLAUDE.md")):
            self.assertNotEqual(subprocess.run(["git", "-C", str(g), "cat-file", "-e", private], capture_output=True).returncode, 0)

    def test_nothing_of_what_it_imports_can_write_to_a_remote(self):
        """By reading: no word of git's or cargo's that writes to a remote, no request with a body, no login, and not the other command. The other command is found by the same reading."""
        def writes(name: str) -> list[str]:
            out, seen, todo = [], set(), [name]
            while todo:
                m = todo.pop()
                if m in seen or not (HERE / f"{m}.py").is_file():
                    continue
                seen.add(m)
                for n in ast.walk(ast.parse((HERE / f"{m}.py").read_text(encoding="utf-8"))):
                    todo += [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module] if isinstance(n, ast.ImportFrom) and n.module else []
                    if isinstance(n, (ast.List, ast.Tuple)) and {"push", "login", "publish", "yank", "send-pack"} & {x.value for x in n.elts if isinstance(x, ast.Constant)}:
                        out.append(f"{m}:{n.lineno} a command")
                    if isinstance(n, ast.Call) and any(k.arg in ("data", "method") for k in n.keywords) and "Request" in ast.unparse(n.func):
                        out.append(f"{m}:{n.lineno} a request")
                    if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.endswith("REGISTRY_TOKEN"):
                        out.append(f"{m}:{n.lineno} a login")
            self.assertIn("release_manifest", seen)
            return out + (["release_run"] if "release_run" in seen and name != "release_run" else [])
        self.assertEqual(writes("release_prepare"), [])
        self.assertEqual({w.split(" ", 1)[1] for w in writes("release_run")}, {"a command", "a request", "a login"})

    def test_a_folder_that_is_there_is_never_written_over(self):
        self.prepare()
        was = rm.sha256(self.out / "manifest.json")
        self.refused("never written over", self.prepare)
        self.assertEqual(rm.sha256(self.out / "manifest.json"), was)
        self.refused("lies in a git repository", self.prepare, out=self.repo / "x")

    def test_control_a_source_that_is_not_what_it_says(self):
        self.refused("unnamed", self.prepare, commit=self.sha[:12])
        self.refused("--owner is wanted", self.prepare, owners=[])
        (self.ws / "new.txt").write_text("x")
        self.refused("the source is dirty, 1 file(s)", self.prepare)
        (self.ws / "new.txt").unlink()
        first = self.sha
        self.commit()
        self.refused("the checkout stands at", self.prepare, commit=first)
        git(self.repo, "update-ref", "refs/remotes/origin/main", first)
        self.refused("is no commit of origin/main", self.prepare)
        self.assertFalse(self.out.exists())

    def test_control_each_private_thing_and_each_file_that_no_release_holds(self):
        """In the tree. Every word is made of parts, so that this file holds none."""
        for rel, text, words in (("a.md", "on buildbox7\n", "a.md:1: names a private host"), ("a.md", "/ho" + "me/ann/x\n", "a.md:1: names a private path"), ("a.md", "gh" + "p_" + "a1B2" * 9 + "\n", "a.md:1: holds a credential"),
                                 ("a.md", "10." + "2.3.4\n", "a.md:1: names a private IPv4"), ("a.md", "ann@" + "corp.com\n", "a.md:1: names a mail address"), ("a.md", "github.com/uw-syfi/" + "llm-eq/pull/1\n", "a.md:1: links into the private"),
                                 ("buildbox7.md", "x\n", "its path names a private host"), (".env", "x\n", ".env: a release never holds"), ("keys/id_rsa", "x\n", "keys/id_rsa: a release never holds"), ("Cargo.lock", "x\n", "Cargo.lock: a release never holds"),
                                 ("a.md", "[x](CLAUDE" + ".md)\n", "a.md: links to CLAUDE.md"), ("src/a.rs", 'const X: &str = include_str!("../CLAUDE' + '.md");\n', "src/a.rs: links to CLAUDE.md")):
            with self.subTest(words):
                p = self.ws / rel
                p.parent.mkdir(exist_ok=True)
                p.write_text(text)
                self.commit()
                self.refused(words, self.prepare)
                self.assertFalse((self.out / "manifest.json").exists())
                shutil.rmtree(self.out)
                p.unlink()
        self.commit()
        self.prepare()
        self.assertIn("clean\ttree/src/run.sh\n", (self.out / "search.tsv").read_text())

    def test_control_the_tree(self):
        def without(rel, words):
            text = (self.ws / rel).read_bytes()
            (self.ws / rel).unlink()
            self.commit()
            self.refused(words, self.prepare)
            shutil.rmtree(self.out, ignore_errors=True)
            (self.ws / rel).write_bytes(text)
        without("LICENSE", "LICENSE: missing")
        without("CLAUDE.md", "is no `path` of a file that is there")
        (self.ws / "out").symlink_to("../../secret-notes.md")
        self.commit()
        self.refused("out: a link that leads nowhere in the tree", self.prepare)
        shutil.rmtree(self.out)
        (self.ws / "out").unlink()
        for text, words in (("import sys\nprint('error[x]: no', file=sys.stderr)\nraise SystemExit(1)\n", "error[x]: no"), ("raise RuntimeError('it broke')\n", "it broke"), ("pass\n", "exit status 0")):
            with self.subTest(words):
                (self.ws / "tools/hygiene.py").write_text(text)
                self.commit()
                self.refused(words, self.prepare)
                shutil.rmtree(self.out)

    def test_git_starts_no_upkeep_behind_a_command(self):
        """The upkeep of a repository with many new files goes on behind the commit, and its files come and go while the copy is deleted. The control: git's own way starts it."""
        def started(call) -> bool:
            trace = self.top / "trace"
            trace.write_text("")
            with mock.patch.dict(os.environ, {"GIT_TRACE": str(trace), "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "gc.auto", "GIT_CONFIG_VALUE_0": "1"}):
                call()
            return " maintenance run" in trace.read_text() or " gc --auto" in trace.read_text()
        who = ("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "--quiet", "--allow-empty", "--message", "x")
        self.assertTrue(started(lambda: git(self.repo, *who)))
        self.assertFalse(started(lambda: rm.git(self.repo, *who)))

    def test_hygiene_is_asked_in_a_repository_of_its_own(self):
        """As a visitor has the tree: a clone. Some of its rules read a path otherwise there."""
        (self.ws / "tools/hygiene.py").write_text("import subprocess\nprint(subprocess.run(['git', 'status', '--porcelain'], cwd=__file__.rsplit('/tools/', 1)[0], check=True, capture_output=True).stdout, 'clean')\n"
                                                  "raise SystemExit(0 if __import__('os').path.isdir(__file__.rsplit('/tools/', 1)[0] + '/.git') else 'no repository')\n")
        self.commit()
        self.prepare()
        self.assertIn("b'' clean", (self.out / "checks/hygiene.log").read_text())

    def test_the_link_to_the_skills_and_nothing_else_of_its_folder(self):
        """`.claude/skills` as a link to `../.agents/skills` is staged. Everything else of that name is refused, and the link itself where it leads elsewhere, nowhere, or stands lower down."""
        never = "a release never holds such a file"

        def errors(link: str | None, skills: bool = True, at: str = ".claude/skills", **files: str) -> list[str]:
            tree = Path(tempfile.mkdtemp(dir=self.top))
            for rel, text in {"LICENSE": "MIT", "docs/a.md": "a", **({".agents/skills/one/SKILL.md": "one"} if skills else {}), **files}.items():
                (tree / rel).parent.mkdir(parents=True, exist_ok=True)
                (tree / rel).write_text(text)
            if link:
                (tree / at).parent.mkdir(parents=True, exist_ok=True)
                (tree / at).symlink_to(link)
            return rp.tree_errors(tree)
        good = "../.agents/skills"
        self.assertEqual(errors(good), [])
        for name in ("settings.json", "settings.local.json"):
            self.assertEqual(errors(good, **{f".claude/{name}": "{}"}), [f".claude/{name}: {never}"])
        self.assertEqual(errors(None, **{".claude/skills": "a file"}), [f".claude/skills: {never}"])
        self.assertEqual(errors(None, **{".claude/skills/one/SKILL.md": "a folder with files of its own"}), [f".claude/skills/one/SKILL.md: {never}"])
        for other in ("../docs", "../.agents/../.agents/skills", "../.agents/skills/one"):
            self.assertEqual(errors(other), [f".claude/skills: {never}"], other)
        self.assertEqual(errors(good, skills=False), [f".claude/skills: {never}", ".claude/skills: a link that leads nowhere in the tree"])
        self.assertEqual(errors("../../../elsewhere"), [f".claude/skills: {never}", ".claude/skills: a link that leads nowhere in the tree"])
        self.assertEqual(errors(good, at="docs/.claude/skills", **{"docs/.agents/skills/one/SKILL.md": "one"}), [f"docs/.claude/skills: {never}"])
        archive(self.top, "coral-ops", [], {".claude/skills/one/SKILL.md": "one"})
        self.assertIn(f"coral-ops-{V}.crate: holds coral-ops-{V}/.claude/skills/one/SKILL.md, and a release never holds such a file", rp.archive_errors(self.top / f"coral-ops-{V}.crate", V))
        (self.ws / ".agents/skills/one").mkdir(parents=True)
        (self.ws / ".agents/skills/one/SKILL.md").write_text("one\n")
        (self.ws / ".claude").mkdir()
        (self.ws / ".claude/skills").symlink_to(good)
        self.commit()
        self.prepare()
        self.assertEqual(git(self.out / "public.git", "ls-tree", "release", ".claude/skills").split()[0], "120000")

    def test_control_a_table_that_comes_out_otherwise_the_second_time_and_a_file_that_nobody_named(self):
        n = iter(range(9))
        with mock.patch.object(rp.publish, "fill", lambda tree: (tree / "README.md").write_text(str(next(n))) and ["README.md"]):
            self.refused("the second making gave other text", self.prepare)
        shutil.rmtree(self.out)

        def two(tree):
            (tree / "LICENSE").write_text("none\n")
            return self.fill(tree)
        with mock.patch.object(rp.publish, "fill", two):
            self.refused("LICENSE: is not the source's, and no generated table stands in it", self.prepare)

    def test_control_the_archives(self):
        for more, words in (({".cargo_vcs_info.json": "{}"}, "names the commit of the repository"), ({"src/x.rs": "// buildbox7\n"}, "archives/coral-ops-0.1.0/src/x.rs:1: names a private host"), ({".env": "x"}, "holds coral-ops-0.1.0/.env"),
                            ({"README.md": f"see {self.public}/blob/main/gone.md\n"}, "the public tree has no such file")):
            with self.subTest(words):
                self.more = {"coral-ops": more}
                self.refused(words, self.prepare)
                shutil.rmtree(self.out)
        self.more = {}
        self.passes = 1
        self.refused("FAIL coral-std: builds from its archive", self.prepare)
        shutil.rmtree(self.out)
        with mock.patch.object(rp.publish, "stage", lambda *a: 1):
            self.refused("the archives were not made", self.prepare)
        shutil.rmtree(self.out)
        with mock.patch.object(rp.publish, "check", lambda meta: (["coral-ops: no `license`"], sorted(CRATES)[1:])):
            self.assertIn("coral-aaa: a crate of the release needs it", self.refused("coral-ops: no `license`", self.prepare))

    def test_control_what_the_registry_says(self):
        def plant(**what):
            self.io.reset()
            for k, v in what.items():
                getattr(self.io, k).update(v)
        for what, words in (({"has": {("coral-ops", V): "ff"}, "owner": {"coral-ops": ["me"]}}, "coral-ops-0.1.0.crate: the registry has it with ff, and the list of published crates (--published) does not name it"),
                            ({"has": {("coral-ops", V): "ff"}, "owner": {"coral-ops": ["me"]}, "hidden": {("coral-ops", V)}}, "coral-ops 0.1.0: is on crates.io with other bytes, ff"),
                            ({"owner": {"coral-spec": ["else"]}}, "coral-spec: is owned by else, and not by me"), ({"owner": {"coral-spec": []}}, "crates.io names no owner"),
                            ({"has": {("outer", "1.0.3"): "ff"}}, "outer 1.0.3: is on the index with other bytes"), ({"yanked": {("outer", "1.0.3")}}, "outer 1.0.3: was yanked"), ({"hidden": {("outer", "1.0.3")}}, "outer 1.0.3: is not on the index")):
            with self.subTest(words):
                plant(**what)
                self.refused(words, self.prepare)
                shutil.rmtree(self.out)
        plant()
        self.crates["coral-ops"] = ["coral-gone"]
        self.refused("coral-ops: needs coral-gone, which is neither", self.prepare)

    def test_a_crate_that_was_published_before_is_taken_over(self):
        """Its published file is what is staged and what the others are built against, also where its Cargo.lock is of another day; the run sends it no more."""
        self.published("coral-spec", [])
        given = self.published("coral-ops", ["coral-spec"], {"Cargo.lock": "of that day\n"})
        self.more = {"coral-ops": {"Cargo.lock": "of today\n"}}
        built = {}
        with mock.patch.object(rp.rr, "archives", lambda t, work: built.update({n: (work / f"stage/crates/{n}-{V}/Cargo.lock").read_text() for n in ["coral-ops"]}) or self.rehearse(t, work)):
            m = self.prepare(published=given)
        self.assertEqual(built, {"coral-ops": "of that day\n"})
        self.assertEqual({a["name"]: a["sha256"] for a in m["archives"] if a["published_before"]}, {n: self.io.has[n, V] for n in ("coral-spec", "coral-ops")})
        self.assertEqual((self.out / f"archives/coral-ops-{V}.crate").read_bytes(), self.io.files[f"coral-ops-{V}.crate"])
        self.assertIn("another Cargo.lock", (self.out / "checks/published-before.log").read_text())
        (self.top / "go").write_text(f"release {V} {self.digest}")
        with mock.patch.dict(os.environ, {run.BY: "me", run.TOKEN: "planted-token"}), contextlib.redirect_stdout(io.StringIO()):
            run.release(self.ws, self.out / "manifest.json", self.digest, True, True, True, self.top / "go")
        self.assertEqual(self.io.sent, ORDER[2:])

    def test_control_a_crate_that_was_published_otherwise(self):
        for more, change, words in (({"src/lib.rs": "// other\n"}, None, "was published with other files than the tree has now: coral-ops-0.1.0/src/lib.rs"), ({"src/new.rs": ""}, None, "coral-ops-0.1.0/src/new.rs"),
                                    ({}, lambda p: p.write_text(""), "does not name it"), ({}, lambda p: p.write_text(f"{'0' * 64} coral-ops-{V}.crate\n"), "says " + "0" * 64),
                                    ({}, lambda p: self.io.files.update({f"coral-ops-{V}.crate": b"x"}), "the registry's file has the checksum"), ({}, lambda p: self.io.has.pop(("coral-ops", V)), "and not on the registry's index")):
            with self.subTest(words):
                self.io.reset()
                given = self.published("coral-ops", ["coral-spec"], more)
                if change:
                    change(given)
                self.refused(words, self.prepare, published=given)
                shutil.rmtree(self.out)

    def test_the_order(self):
        with self.assertRaisesRegex(Stop, "need each other"):
            rp.ordered({"coral-sdk": {"a"}, "a": {"b"}, "b": {"a"}, "coral-std": set()}, set())
        with self.assertRaisesRegex(Stop, "coral-std is no crate of the release"):
            rp.ordered({"coral-sdk": set()}, set())
        self.assertEqual(rp.ordered({"coral-sdk": {"a", "b"}, "a": set(), "b": set(), "coral-std": set(), "0": set()}, {"b"}), [("b", "coral-sdk"), ("a", "coral-sdk"), ("coral-sdk", "coral-sdk"), ("coral-std", "coral-std"), ("0", "rest")])

    def test_a_public_main_that_has_the_tree_already_gets_no_commit(self):
        c = self.prepare()["commit"]
        git(self.out / "public.git", "push", "-q", str(self.public), f"{c['id']}:refs/heads/main")
        self.out = self.top / "again"
        m = self.prepare()
        self.assertEqual((m["commit"], m["destination"]["head"], (self.out / "public.git").exists()), (None, c["id"], False))

    def test_the_public_repository_stages_its_own_next_release(self):
        """There the workspace is the top of the repository, nothing is left out or filled in, and there is no copy to make."""
        c = self.prepare()["commit"]
        git(self.out / "public.git", "push", "-q", str(self.public), f"{c['id']}:refs/heads/main")
        clone = self.top / "clone/coral"
        clone.parent.mkdir()
        git(self.top, "clone", "-q", str(self.public), str(clone))
        self.out = self.top / "own"
        m = self.prepare(ws=clone, commit=c["id"])
        self.assertEqual((m["source"]["kind"], m["commit"], m["left_out"], m["filled"], m["destination"]["head"]), ("standalone", None, [], [], c["id"]))
        self.assertIn("NOT ASKED: private host names", (self.out / "checks/private-things.log").read_text())
        (clone / "README.md").write_text("more\n")
        git(clone, "commit", "-qam", "not public yet")
        ahead = git(clone, "rev-parse", "HEAD")
        git(clone, "update-ref", "refs/remotes/origin/main", ahead)
        self.out = self.top / "ahead"
        self.refused("the source of a release from the public repository is the head of its main", self.prepare, ws=clone, commit=ahead)


class Release(Base):
    def setUp(self):
        super().setUp()
        self.m = self.prepare()
        self.new = self.m["commit"]["id"]
        self.io.calls.clear()
        self.go = self.top / "go"
        self.go.write_text(f"release {V} {self.digest}\n")
        for p in (mock.patch.dict(os.environ, {run.BY: "me", run.TOKEN: "planted-token"}),):
            p.start()
            self.addCleanup(p.stop)

    def release(self, copy=False, upload=False, live=True, go=True, digest=None, published=None, alone=None) -> str:
        with contextlib.redirect_stdout(io.StringIO()) as out:
            try:
                run.release(self.ws, self.out / "manifest.json", digest or self.digest, copy, upload, live, self.go if go else None, published, alone)
            finally:
                self.said = out.getvalue()
        return self.said

    def public_head(self) -> str:
        return git(self.public, "rev-parse", "main")

    def untouched(self) -> None:
        self.assertEqual((self.public_head(), "PUT" in self.io.calls), (self.head, False))

    def there(self) -> list[str]:
        return [n for n in ORDER if (n, V) in self.io.has]

    def test_without_live_every_step_is_printed_and_none_done(self):
        said = self.release(live=False)
        self.untouched()
        for words in (f"copy: would push {self.new} to main of", "upload: NOT YET: the public main is at", "6 left (5 new names, 1 new versions of known ones)", "upload 6 of 6: coral-aaa 0.1.0", "nothing was done"):
            self.assertIn(words, said)
        self.assertEqual(said.count("would be sent"), 6)
        self.assertFalse((self.out / "release.log").exists())

    def test_the_copy_and_the_uploads(self):
        said = self.release(copy=True, upload=True)
        self.assertEqual(self.public_head(), self.new)
        self.assertEqual(git(self.public, "for-each-ref", "--format=%(refname)"), "refs/heads/main")
        self.assertEqual(self.io.sent, ORDER)
        for a in self.m["archives"]:
            self.assertEqual(self.io.has[a["name"], V], a["sha256"], "the staged file's bytes")
        self.assertIn("coral-sdk 0.1.0 can be used", said)
        self.assertIn("done, all 6 are on the index", said)
        self.assertEqual(self.io.tokens, {"planted-token"})
        self.assertNotIn("planted-token", said + (self.out / "release.log").read_text())
        said = self.release(copy=True, upload=True)  # once more: all is passed over
        self.assertEqual(len(self.io.sent), 6)
        self.assertIn("has " + self.new + " already, passed over", said)

    def test_control_each_thing_that_a_live_run_asks_for(self):
        for words, more, env in (("names its stages", {}, {}), ("the manifest's digest is", {"copy": True, "digest": "0" * 64}, {}), ("the manifest's digest is", {"copy": True, "digest": self.digest[:12]}, {}), ("the go was not given", {"copy": True, "go": False}, {}),
                                 ("RELEASE_BY is not set", {"copy": True}, {run.BY: ""}), ("owners are me", {"upload": True}, {run.BY: "else"}), ("CARGO_REGISTRY_TOKEN is not set", {"upload": True}, {run.TOKEN: ""})):
            with self.subTest(words), mock.patch.dict(os.environ, env):
                self.refused(words, self.release, **more)
                self.untouched()
        self.go.write_text(f"release {V} {'0' * 64}\n")
        self.refused("the go was not given", self.release, copy=True)
        self.untouched()

    def test_the_go_at_the_terminal(self):
        with mock.patch.object(run.sys, "stdin", types.SimpleNamespace(isatty=lambda: True)):
            for typed, given in ((f"release {V}", True), ("yes", False), ("", False)):
                with mock.patch("builtins.input", lambda _: typed):
                    self.assertEqual(run.go_given(self.m, self.digest, None), given)

    def test_a_stage_without_its_flag_is_not_done(self):
        self.release(copy=True)
        self.assertEqual((self.public_head(), self.io.sent), (self.new, []))

    def test_control_the_uploads_before_the_copy(self):
        self.refused("make the copy first", self.release, upload=True)
        self.untouched()

    def test_control_a_page_that_a_stranger_does_not_get(self):
        self.release(copy=True)
        with mock.patch.object(run.rm, "answers", lambda url: False):
            self.refused("is not public", self.release, upload=True)
        self.assertEqual(self.io.sent, [])

    def test_control_a_destination_that_moved_on(self):
        clone = self.top / "other"
        git(self.top, "clone", "-q", str(self.public), str(clone))
        git(clone, "commit", "-q", "--allow-empty", "-m", "somebody else's")
        git(clone, "push", "-q", "origin", "HEAD:main")
        moved = self.public_head()
        self.refused("the destination moved on", self.release, copy=True)
        self.assertEqual(self.public_head(), moved)
        with mock.patch.object(run.rm, "destination_head", side_effect=[self.head, moved]):  # it moves between the look and the push: git refuses, for nothing is forced
            self.refused("the push did not arrive", self.release, copy=True)
        self.assertEqual(self.public_head(), moved)

    def test_control_a_staged_byte_that_changed(self):
        def change(p: Path):
            p.chmod(0o644)
            p.write_bytes(p.read_bytes() + b" ")
        for rel, words in (("tree/LICENSE", "a staged file was changed: tree/"), ("archives/coral-ops-0.1.0.crate", "archives/coral-ops-0.1.0.crate"), ("changes.tsv", "changes.tsv"), ("checks/names.log", "checks/names.log"), ("manifest.json", "the manifest's digest is")):
            with self.subTest(rel):
                shutil.copytree(self.out, self.top / "kept", symlinks=True)
                change(self.out / rel)
                self.refused(words, self.release, copy=True)
                self.untouched()
                shutil.rmtree(self.out)
                (self.top / "kept").rename(self.out)
        (self.out / "tree/more").write_text("x")
        self.refused("tree/", self.release, copy=True)
        (self.out / "tree/more").unlink()
        (self.out / "more").write_text("x")
        self.refused("more is new or gone", self.release, copy=True)
        (self.out / "more").unlink()
        git(self.out / "public.git", "update-ref", "refs/heads/release", self.head)
        self.refused("the prepared commit was changed", self.release, copy=True)
        self.untouched()

    def test_control_a_source_that_changed(self):
        (self.ws / "LICENSE").write_text("other\n")
        self.refused("the source is dirty", self.release, copy=True)
        self.commit()
        self.refused("the checkout stands at", self.release, copy=True)
        self.untouched()

    def test_a_run_that_broke_off_is_taken_up_again(self):
        self.release(copy=True)
        for k in range(1, 6):
            with self.subTest(k):
                self.setUp()
                self.release(copy=True)
                self.io.faults = ["ok"] * k + ["refused"]
                said = self.refused("the registry refused", self.release, upload=True)
                self.assertNotIn("planted-token", (self.out / "release.log").read_text())
                self.assertIn("not yours", said)
                self.assertEqual(self.there(), ORDER[:k])
                said = self.release(upload=True)
                self.assertIn(f"{k} of 6 are there, {6 - k} left", said)
                self.assertEqual(self.io.sent, ORDER[:k + 1] + ORDER[k:], "none that was there is sent again")

    def test_a_break_by_hand_in_the_middle_of_an_upload(self):
        self.release(copy=True)
        real = run.Run.send

        def cut(me, a):
            got = real(me, a)
            if a["name"] == "coral-ops":
                raise KeyboardInterrupt
            return got
        with mock.patch.object(run.Run, "send", cut), self.assertRaises(KeyboardInterrupt):
            self.release(upload=True)
        self.release(upload=True)
        self.assertEqual(self.io.sent, ORDER)

    def test_control_a_crate_that_is_there_with_other_bytes(self):
        self.release(copy=True)
        self.io.has["coral-aaa", V] = "ff"
        self.refused("coral-aaa 0.1.0 is on the registry with other bytes, ff", self.release, upload=True)
        self.assertEqual(self.io.sent, [], "the last crate's fault is found before the first is sent")
        self.io.has.pop(("coral-aaa", V))
        self.io.faults = ["other"]
        self.refused("coral-spec 0.1.0 is on the registry with other bytes, ff", self.release, upload=True)
        self.assertEqual(self.io.sent, ["coral-spec"])

    def test_a_crate_that_somebody_uploads_beside_the_run(self):
        """With our files and another Cargo.lock: taken as done, also where it comes in the middle of the run. The list is read anew each time."""
        self.release(copy=True)
        given, real = self.published("coral-spec", [], {"Cargo.lock": "x"}), run.Run.send

        def beside(me, a):
            if a["name"] == "coral-ops":
                self.published("coral-sdk", CRATES["coral-sdk"], {"Cargo.lock": "x"})
            return real(me, a)
        self.refused("on the registry with other bytes", self.release, upload=True)
        with mock.patch.object(run.Run, "send", beside):
            said = self.release(upload=True, published=given)
        self.assertEqual(self.io.sent, ["coral-ops", "coral-alpha", "coral-std", "coral-aaa"])
        self.assertEqual(said.count("was uploaded beside this run"), 2)

    def test_control_a_crate_that_somebody_uploads_beside_the_run_otherwise(self):
        self.release(copy=True)
        given = self.published("coral-ops", ["coral-spec"], {"src/lib.rs": "// other\n"})
        self.refused("was published with other files than the tree has now", self.release, upload=True, published=given)
        given.write_text("")
        self.refused("does not name it", self.release, upload=True, published=given)
        self.assertEqual(self.io.sent, [])

    def test_control_alone_an_upload_that_is_under_way_elsewhere(self):
        """Seen at the start by the hour of the last upload, and in between by a crate that nobody here sent. An upload that rested long enough is taken up."""
        self.release(copy=True)
        self.published("coral-spec", [])
        when = lambda minutes: run.time.strftime("%Y-%m-%dT%H:%M:%SZ", run.time.gmtime(run.time.time() - 60 * minutes))  # noqa: E731
        self.io.when["coral-spec", V] = when(3)
        self.refused("an upload may be under way elsewhere", self.release, upload=True, alone=20)
        self.assertEqual(self.io.sent, [])
        self.io.when["coral-spec", V] = when(21)
        real = run.Run.send

        def beside(me, a):
            if a["name"] == "coral-ops":
                self.published("coral-sdk", CRATES["coral-sdk"])
            return real(me, a)
        with mock.patch.object(run.Run, "send", beside):
            self.refused("this run did not send it: another upload is under way", self.release, upload=True, alone=20)
        self.assertEqual(self.io.sent, ["coral-ops"])
        self.release(upload=True, alone=20)
        self.assertEqual(self.there(), ORDER)

    def test_an_interrupt_ends_a_run_as_a_hand_does(self):
        """What the workflow sends before GitHub's own limit ends the job: exit status 130, and the same command goes on."""
        self.release(copy=True)
        code = ("import os, signal, sys, threading; sys.path.insert(0, sys.argv[1]); import release_run as r; from pathlib import Path\n"
                "r.Run.hold = lambda me: threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGINT)).start() or r.time.sleep(5)\n"
                "r.HERE = Path(sys.argv[2]) / 'tools'; sys.exit(r.main(sys.argv[3:]))")
        p = subprocess.run([sys.executable, "-B", "-c", code, str(HERE), str(self.ws), str(self.out / "manifest.json"), "--digest", self.digest, "--upload", "--live", "--go", str(self.go)], capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 130, p.stdout + p.stderr)
        self.assertIn("goes on where this one ended", p.stdout)
        self.release(upload=True)
        self.assertEqual(self.there(), ORDER)

    def test_a_limit_is_waited_for_and_the_same_crate_goes_again(self):
        self.release(copy=True)
        self.io.faults = ["ok", "limit", "limit"]
        said = self.release(upload=True)
        self.assertEqual(self.io.sent, [ORDER[0], *[ORDER[1]] * 3, *ORDER[2:]])
        self.assertIn("the registry's limit: ", said)

    def test_the_wait_that_a_limit_names(self):
        r = run.Run(self.ws, self.out / "manifest.json", self.digest, False)
        a = {"known": False}
        self.assertEqual(r.named("17", a), 17)
        self.assertEqual(r.named(None, a), PACE["new"][1])
        self.assertAlmostEqual(r.named(run.email.utils.formatdate(run.time.time() + 100, usegmt=True), a), 100, delta=3)

    def test_an_open_answer_whose_upload_had_arrived(self):
        self.release(copy=True)
        self.io.faults = ["arrived"]
        said = self.release(upload=True)
        self.assertEqual(self.io.sent, ORDER, "it is not sent again")
        self.assertIn("it is open whether the upload arrived", said)

    def test_control_an_open_answer_whose_upload_had_not_arrived(self):
        self.release(copy=True)
        for fault in ("lost", "500"):
            with self.subTest(fault):
                self.io.sent.clear()
                self.io.faults = [fault]
                self.refused("the registry does not have it", self.release, upload=True)
                self.assertEqual(self.io.sent, ["coral-spec"], "one try alone")
        self.release(upload=True)
        self.assertEqual(self.there(), ORDER)

    def test_control_an_index_that_is_late(self):
        self.release(copy=True)
        self.io.faults = ["late"]
        self.refused("its index does not show it", self.release, upload=True)
        self.refused("its index does not show it", self.release, upload=True)
        self.assertEqual(self.io.sent, ["coral-spec"], "what the registry accepted is not sent again")
        self.io.hidden.clear()
        self.release(upload=True)
        self.assertEqual(self.io.sent, ORDER)

    def push(self, *commits: str, onto: str) -> str:
        """Somebody else's commits on ONTO, made the public main, whatever stood there."""
        clone = Path(tempfile.mkdtemp(dir=self.top))
        git(self.top, "clone", "-q", str(self.public), str(clone))
        git(clone, "reset", "-q", "--hard", onto)
        for c in commits:
            git(clone, "commit", "-q", "--allow-empty", "-m", c)
        git(clone, "push", "-q", "--force", "origin", "HEAD:main")
        return self.public_head()

    def during(self, call):
        """The uploads, with CALL done right after the first crate went up."""
        real = run.Run.send

        def send(me, a):
            got = real(me, a)
            if a["name"] == ORDER[0]:
                call()
            return got
        return mock.patch.object(run.Run, "send", send)

    def test_a_public_main_that_goes_on_during_the_uploads(self):
        self.release(copy=True)
        with self.during(lambda: self.push("a page", "another", onto=self.new)):
            self.release(upload=True)
        self.assertNotEqual(self.public_head(), self.new)
        self.assertEqual(self.io.sent, ORDER)
        self.release(upload=True)  # and a run that begins then

    def test_control_a_public_main_that_loses_the_release_during_the_uploads(self):
        """Put back to what stood there before, and written anew on another line."""
        for commits in ((), ("another line",)):
            with self.subTest(commits):
                self.setUp()
                self.release(copy=True)
                with self.during(lambda: self.push(*commits, onto=self.head)):
                    self.refused("is not in its history any more", self.release, upload=True)
                self.assertEqual(self.io.sent, ORDER[:1])
                self.refused("is not in its history", self.release, upload=True)

    def test_control_a_dependency_that_was_yanked_since(self):
        self.release(copy=True)
        self.io.yanked.add(("outer", "1.0.3"))
        self.refused("outer 1.0.3: was yanked", self.release, upload=True)
        self.assertEqual(self.io.sent, [])

    def test_control_a_second_run_beside_the_first(self):
        with (self.out / "release.lock").open("a") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            self.refused("another run of this release goes on", self.release, copy=True)
        self.untouched()
        self.release(copy=True)

    def test_control_a_push_that_fails(self):
        hook = self.public / "hooks/pre-receive"
        hook.parent.mkdir(exist_ok=True)
        hook.write_text("#!/bin/sh\nexit 1\n")
        hook.chmod(0o755)
        self.refused("the push did not arrive", self.release, copy=True)
        self.untouched()
        hook.unlink()
        self.release(copy=True)
        self.assertEqual(self.public_head(), self.new)

    def test_the_limits_as_the_registry_counts_them(self):
        """Five new names at once and one every ten minutes: the 63rd begins 58 times ten minutes after the first."""
        limit, t = run.Limit(rm.PACE, 0.0), 0.0
        begins = [t := limit.take("new", t) for _ in range(63)]
        self.assertEqual(begins[:6], [0, 0, 0, 0, 0, 600])
        self.assertAlmostEqual(begins[-1], 58 * 600, places=3)
        self.assertEqual(limit.take("known", t), t)

    def test_what_was_uploaded_before_uses_up_the_limits(self):
        """Five new names at the hour 0 by somebody's hand: the sixth is due ten minutes later, and after an hour the five are there again. A second version of a name is no new name."""
        self.assertAlmostEqual(run.Limit.after(rm.PACE, [(1000.0, "new")] * 5, 1060.0).take("new", 1060.0), 1600)
        self.assertEqual([run.Limit.after(rm.PACE, [(1000.0, "new")] * 5, 4100.0).take("new", 4100.0 + i) for i in (0, 1)], [4100.0, 4101.0])
        self.io.when = {("coral-spec", "0.0.1"): "2026-12-10T21:38:56Z", ("coral-spec", V): "2026-12-31T00:45:00Z", ("coral-ops", V): "2026-12-31T00:46:00Z"}
        self.io.has.update({("coral-spec", V): "a", ("coral-ops", V): "b"})
        r = run.Run(self.ws, self.out / "manifest.json", self.digest, False)
        self.assertEqual([k for _, k in sorted(r.uploads())], ["new", "known", "new"])

    def test_the_command_line(self):
        for args in ([], ["m"], ["m", "--dig", "x"], ["m", "--digest", "x", "--force"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as e:
                run.main(args)
            self.assertEqual(e.exception.code, 2)
        with contextlib.redirect_stdout(io.StringIO()) as said:
            self.assertEqual(run.main([str(self.top / "none"), "--digest", "x"]), 1)
        self.assertIn("a preparation that did not end", said.getvalue())


if __name__ == "__main__":
    unittest.main()
