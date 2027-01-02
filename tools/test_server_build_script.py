#!/usr/bin/env python3
"""coral-server-command judges itself by the premise rows and the decode rules that its build script reads. A build can start from another tree's target directory, as the pool's warm
copies and node-build.sh make them: a server that is compiled then has the rows of its own tree, or it does not compile. The real script and the real file
that includes what it writes, with real cargo, in two small trees.
Not covered, and no crate can: when every file of the new tree is older than the copied directory, cargo compiles nothing, and the whole program is the other
tree's. Who copies a target directory gives the sources new times (tar -m in node-build.sh, ci/sync_mtimes.py) or leaves our own crates out."""
# bar-reads: coral/Cargo.toml coral/server/command/Cargo.toml coral/runtime/requests/Cargo.toml coral/server/frontends/traits/Cargo.toml coral/server/frontends/openai/Cargo.toml coral/server/command/build coral/server/command/src/unverified.rs coral/server/command/decode coral/server/command/ops coral/server/command/rewrites coral/server/command/premises coral/core/spec/premises coral/std/decode coral/std/ops coral/std/rewrites

import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
import unittest
from pathlib import Path

SERVER = Path(__file__).resolve().parents[1] / "server/command"
AT = "server/command"
NOW = 'var("CARGO_MANIFEST_DIR")?'
FIXED = 'env!("CARGO_MANIFEST_DIR").to_string()'  # planted: the folder of the tree in which the script is compiled
ASKS = 'same(WRITTEN.0.as_bytes(), env!("CARGO_MANIFEST_DIR").as_bytes())'
LINKS = ("premises", "decode/rules", "ops/dense", "rewrites/dense")  # what the script reads: links in the crate's folder, which cargo packages as what they lead to
OTHER = "the premises were read in another tree"


def cut(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, f"{old!r} is gone: this control plants nothing"
    return text.replace(old, new)


class ItsOwnTree(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.tmp = Path(t.name).resolve()
        ours = ("RUSTFLAGS", "RUSTC", "CARGO_BUILD", "CARGO_TARGET", "CARGO_PROFILE")
        self.env = {**{k: v for k, v in os.environ.items() if not any(o in k for o in ours)}, "CARGO_NET_OFFLINE": "true"}

    def tree(self, name: str, row: str, script, reads) -> Path:
        """A tree whose one open premise row is `row`, with a program that prints the rows that the server's file has."""
        crate = self.tmp / name / AT
        shutil.copytree(SERVER / "build", crate / "build")
        main = crate / "build/main.rs"
        main.write_text(script(main.read_text()))
        (crate / "src").mkdir()
        (crate / "src/unverified.rs").write_text(reads((SERVER / "src/unverified.rs").read_text()))
        (crate / "src/main.rs").write_text('mod unverified;\nfn main() {\n    println!("built in {}", env!("CARGO_MANIFEST_DIR"));\n    unverified::PREMISES.open.iter().for_each(|r| println!("{}", r.name));\n}\n')
        (crate / "Cargo.toml").write_text('[package]\nname = "server"\nversion = "0.0.0"\nedition = "2021"\nbuild = "build/main.rs"\n\n[workspace]\n')
        rows = self.tmp / name / "core/spec/premises"
        rows.mkdir(parents=True)
        (rows / f"{row}.toml").write_text('status = "Unresolved"\n')
        rules = self.tmp / name / "std/decode/rules/src"
        rules.mkdir(parents=True)
        ops = self.tmp / name / "std/ops/dense/src"
        ops.mkdir(parents=True)
        rewrites = self.tmp / name / "std/rewrites/dense/src"
        rewrites.mkdir(parents=True)
        for link in LINKS:  # as they stand in the server's folder
            (crate / link).parent.mkdir(exist_ok=True)
            (crate / link).symlink_to(os.readlink(SERVER / link))
        (rules / "lib.rs").write_text('impl StepRule<O> for R {}\nimpl Named for R { fn id_exec() -> (s: &\'static str) { "coral/r" } }\n')
        (ops / "lib.rs").write_text('impl OpSpec for Op {}\nimpl Named for Op { fn id_exec() -> (s: &\'static str) { "coral/op" } }\n')
        (rewrites / "lib.rs").write_text('impl<O> LawSpec<O> for L {}\nimpl Named for L { fn id_exec() -> (s: &\'static str) { "coral/law" } }\n')
        return crate

    def built(self, crate: Path) -> str:
        """The rows of the server that cargo builds, or its error. The server says itself that it was compiled here."""
        r = subprocess.run(["cargo", "run", "--quiet"], cwd=crate, env=self.env, capture_output=True, text=True)
        if r.returncode != 0:
            return r.stderr
        here, *rows = r.stdout.splitlines()
        self.assertEqual(here, f"built in {crate}", "cargo took the whole program over: this case shows nothing")
        return " ".join(rows)

    def copied(self, rows: int, gone: bool = False, script=lambda s: s, reads=lambda s: s) -> str:
        """What is built in a second tree from the first one's target directory, its times kept. The script's files are older than that, so it is not
        compiled again; the crate's own are younger, so it is; the rows are `rows` seconds younger."""
        shutil.rmtree(self.tmp / "one", ignore_errors=True)
        shutil.rmtree(self.tmp / "two", ignore_errors=True)
        one, two = (self.tree(name, f"of.{name}", script, reads) for name in ("one", "two"))
        self.assertEqual(self.built(one), "of.one")
        shutil.copytree(one / "target", two / "target")
        made = max(p.stat().st_mtime for p in (two / "target").rglob("*"))
        at = made + rows
        for p in [two, *two.rglob("*")]:
            if "target" not in p.relative_to(two).parts:
                os.utime(p, (made + 5, made + 5) if p.name in ("main.rs", "unverified.rs") and p.parent.name == "src" else (1, 1))
        for p in ((self.tmp / "two/core/spec/premises"), *(self.tmp / "two/core/spec/premises").iterdir()):
            os.utime(p, (at, at))
        if gone:
            shutil.rmtree(self.tmp / "one")
        return self.built(two)

    def test_younger_rows_are_read(self):
        for gone in (False, True):
            with self.subTest(gone=gone):
                self.assertEqual(self.copied(5, gone), "of.two")
        # And cargo watches this tree's rows from then on.
        rows = self.tmp / "two/core/spec/premises"
        (rows / "of.two.toml").rename(rows / "of.three.toml")
        os.utime(rows, (2**31 - 1,) * 2)
        self.assertEqual(self.built(self.tmp / "two" / AT), "of.three")

    def test_older_rows_are_never_the_other_trees(self):
        """Cargo compiles the crate and does not run the script: the crate refuses."""
        for gone in (False, True):
            with self.subTest(gone=gone):
                self.assertIn(OTHER, self.copied(-1000, gone))

    def test_a_rule_that_changes_or_comes_is_read_again(self):
        """Cargo looks at every file below the folder that the script names: a second rule with the first one's id stops the next build."""
        for name in ("lib.rs", "deep/er/new.rs"):
            with self.subTest(name=name):
                shutil.rmtree(self.tmp / "one", ignore_errors=True)
                crate = self.tree("one", "of.one", lambda s: s, lambda s: s)
                self.assertEqual(self.built(crate), "of.one")
                file = self.tmp / "one/std/decode/rules/src" / name
                file.parent.mkdir(parents=True, exist_ok=True)
                with file.open("a") as f:
                    f.write('impl StepRule<O> for S {}\nimpl Named for S { fn id_exec() -> (s: &\'static str) { "coral/r" } }\n')
                os.utime(file, (2**31 - 1,) * 2)
                self.assertIn("two decode rules register the id coral/r", self.built(crate))

    def test_every_decode_crate_and_the_rows_are_linked(self):
        """The server reads our rules, operators and laws through one link for each crate of std/decode, std/ops and std/rewrites, and the rows through one."""
        coral = Path(__file__).resolve().parents[1]
        self.assertEqual((SERVER / "premises").resolve(), coral / "core/spec/premises")
        self.assertEqual({p.resolve() for p in (SERVER / "decode").iterdir()}, {p.parent / "src" for p in (coral / "std/decode").glob("*/Cargo.toml")})
        self.assertEqual({p.resolve() for p in (SERVER / "ops").iterdir()}, {p.parent / "src" for p in (coral / "std/ops").glob("*/Cargo.toml")})
        self.assertEqual({p.resolve() for p in (SERVER / "rewrites").iterdir()}, {p.parent / "src" for p in (coral / "std/rewrites").glob("*/Cargo.toml")})

    def test_a_folder_that_was_not_packaged_stops_the_build(self):
        """No row, no rule, no operator, no law and no part of them is taken for none: the build ends and names the folder."""
        crate = self.tree("one", "of.one", lambda s: s, lambda s: s)
        self.assertEqual(self.built(crate), "of.one")
        for link, why in (
            (LINKS[0], "premises: No such file or directory"),
            (LINKS[1], "no decode rule"),
            (LINKS[2], "no operator"),
            (LINKS[3], "no rewrite law"),
        ):
            with self.subTest(link=link):
                (crate / link).unlink()
                self.assertIn(why, self.built(crate))
                (crate / link).symlink_to(os.readlink(SERVER / link))
        (crate / "decode/more").symlink_to("../nowhere")
        self.assertIn("decode/more: not the folder of a crate's sources", self.built(crate))

    def test_control_without_the_question_the_other_trees_rows_are_served(self):
        self.assertEqual(self.copied(-1000, reads=lambda s: cut(s, ASKS, "!WRITTEN.0.is_empty()")), "of.one")

    def test_control_a_folder_that_is_fixed_when_the_script_is_compiled(self):
        self.assertIn(OTHER, self.copied(5, script=lambda s: cut(s, NOW, FIXED)))
        self.assertIn("decode: No such file or directory", self.copied(5, True, script=lambda s: cut(s, NOW, FIXED)))

    def test_verus_plugin_stamps_are_read_and_invalid_ones_stop_the_build(self):
        """CORAL_VERUS_STAMPS is optional; when set, valid stamps are embedded and malformed or coral/-prefixed ones stop the build."""
        crate = self.tree("stamps", "of.stamps", lambda s: s, lambda s: s)
        (crate / "src/main.rs").write_text(
            'mod unverified;\nfn main() {\n    println!("built in {}", env!("CARGO_MANIFEST_DIR"));\n'
            '    for s in unverified::PREMISES.plugin_stamps { println!("{}:{}:{}", s.kind.label(), s.id, s.crate_name); }\n}\n'
        )
        self.assertEqual(self.built(crate), "")
        manifest = self.tmp / "stamps.toml"
        sha = "0123456789abcdef" * 4
        manifest.write_text(
            f'[[stamp]]\nkind = "law"\nid = "external.session/whole-slice-is-negation"\n'
            f'crate = "coral-external-session"\nsource_sha256 = "{sha}"\nverus_version = "0.2026.01.01"\n'
        )
        old_env = self.env
        try:
            self.env = {**old_env, "CORAL_VERUS_STAMPS": str(manifest)}
            self.assertEqual(self.built(crate), "law:external.session/whole-slice-is-negation:coral-external-session")
            manifest.write_text(
                f'[[stamp]]\nkind = "law"\nid = "coral/spoofed"\n'
                f'crate = "coral-external-session"\nsource_sha256 = "{sha}"\nverus_version = "0.2026.01.01"\n'
            )
            os.utime(manifest, (2**31 - 1,) * 2)
            self.assertIn("must not begin with coral/", self.built(crate))
        finally:
            self.env = old_env


def digests(folder: Path) -> dict[str, str]:
    """The SHA-256 of each file under FOLDER, by its path there."""
    return {f.relative_to(folder).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(folder.rglob("*")) if f.is_file()}


def from_both(graph: dict) -> list[str]:
    """The packages that cargo's resolved GRAPH (`cargo metadata`) has from a folder and from an archive too, by name, wherever in the graph they stand. Two such copies are two crates:
    their types differ, and each server has the premise rows and decode rules of its own place."""
    used = {n["id"] for n in graph["resolve"]["nodes"]}
    places = {(p["name"], p["source"] is None) for p in graph["packages"] if p["id"] in used}
    return sorted(name for name, folder in places if folder and (name, False) in places)


class ItsArchive(unittest.TestCase):
    """The crate as cargo packages it: the real manifest and files, in a workspace of its own with every Coral crate that it builds on. Only the crates from outside are left out.
    Each says in its own manifest that it may be published, else cargo packages none that needs another."""

    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.tmp = Path(t.name).resolve()
        self.env = {**{k: v for k, v in os.environ.items() if k != "CARGO_TARGET_DIR"}, "CARGO_NET_OFFLINE": "true"}
        self.coral = Path(__file__).resolve().parents[1]
        self.canonical = {"premises": digests(self.coral / "core/spec/premises"),
                          **{f"decode/{m.parent.name}": digests(m.parent / "src") for m in (self.coral / "std/decode").glob("*/Cargo.toml")},
                          **{f"ops/{m.parent.name}": digests(m.parent / "src") for m in (self.coral / "std/ops").glob("*/Cargo.toml")},
                          **{f"rewrites/{m.parent.name}": digests(m.parent / "src") for m in (self.coral / "std/rewrites").glob("*/Cargo.toml")}}
        self.crate = self.tmp / "coral" / AT
        todo, self.crates = [SERVER.resolve()], {}
        while todo:
            at = todo.pop()
            manifest = (at / "Cargo.toml").read_text()
            said = tomllib.loads(manifest)
            if said["package"]["name"] not in self.crates:
                self.crates[said["package"]["name"]] = rel = at.relative_to(self.coral.resolve())
                todo += [(at / d["path"]).resolve() for d in said.get("dependencies", {}).values() if isinstance(d, dict) and "path" in d]
                shutil.copytree(at, self.tmp / "coral" / rel, symlinks=True, ignore=shutil.ignore_patterns("target"))
                own = "".join(ln + "\n" for ln in re.search(r"(?ms)^\[dependencies\]\n(.*?)(?=^\[|\Z)", manifest + "[dependencies]\n")[1].splitlines() if "path = " in ln)
                self.assertIs(said["package"].get("publish"), True, f"{rel}: the server builds on it, so who may have the server from a registry needs it there")
                bare = re.sub(r"(?ms)^\[(dev-)?dependencies\]\n.*?(?=^\[|\Z)", "", manifest)
                (self.tmp / "coral" / rel / "Cargo.toml").write_text(bare + f"\n[dependencies]\n{own}")
        for d in ("core/spec/premises", "std/decode", "std/ops", "std/rewrites"):
            shutil.copytree(self.coral / d, self.tmp / "coral" / d)
        for link in sorted(x for x in (self.tmp / "coral").rglob("*") if x.is_symlink() and not x.exists()):  # what else a crate here reads through a link
            to = Path(os.path.normpath(link.parent / os.readlink(link))).relative_to(self.tmp / "coral")
            (self.tmp / "coral" / to).parent.mkdir(parents=True, exist_ok=True)
            (shutil.copytree if (self.coral / to).is_dir() else shutil.copy)(self.coral / to, self.tmp / "coral" / to)
        whole = (self.coral / "Cargo.toml").read_text()
        members = ", ".join(f'"{rel}"' for rel in self.crates.values())
        (self.tmp / "coral/Cargo.toml").write_text(re.sub(r"(?ms)^members = \[.*?^\]\n", f"members = [{members}]\n", whole))

    def cargo(self, cwd: Path, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["cargo", *args], cwd=cwd, env=self.env, capture_output=True, text=True)

    def packaged(self) -> Path:
        """The folder of the server out of its archive; beside it those of the crates that it builds on, as a cargo directory source has them."""
        shutil.rmtree(self.tmp / "archives", ignore_errors=True)
        r = self.cargo(self.tmp / "coral", "package", "--no-verify", "--allow-dirty", "--quiet", "--workspace")
        self.assertEqual(r.returncode, 0, r.stderr)
        archives = sorted((self.tmp / "coral/target/package").glob("*.crate"))
        self.assertEqual(len(archives), len(self.crates))
        for archive in archives:
            with tarfile.open(archive) as tar:
                tar.extractall(self.tmp / "archives", filter="data")
            (self.tmp / "archives" / archive.stem / ".cargo-checksum.json").write_text(json.dumps({"files": {}, "package": hashlib.sha256(archive.read_bytes()).hexdigest()}))
        (at,) = (self.tmp / "archives").glob("coral-server-*")
        return at

    def stale(self, at: Path) -> list[str]:
        """The rows and rules' sources of the crate AT that are not those of this checkout, by their digests: another text, one missing, one too many."""
        return sorted(f"{d}/{f}" for d, want in self.canonical.items() for got in [digests(at / d)] for f in want.keys() | got.keys() if want.get(f) != got.get(f))

    def test_the_archive_has_the_rows_and_rules_of_this_checkout(self):
        self.assertTrue(all(self.canonical.values()) and len(self.canonical) > 1, self.canonical)
        self.assertEqual(self.stale(self.packaged()), [])

    def test_control_a_stale_copy_in_place_of_a_link(self):
        """A copy in the crate's folder packages without a word: one text of it is old, one file is gone, one was deleted at its source."""
        for link, other in (("premises", "device_ok.toml"), ("decode/rules", "lib.rs")):
            with self.subTest(link=link):
                copy = self.crate / link
                source, target = copy.resolve(), os.readlink(copy)
                copy.unlink()
                shutil.copytree(source, copy)
                self.assertEqual(self.stale(self.packaged()), [], "a copy that is not stale")
                (copy / other).write_text((copy / other).read_text() + "\n")
                self.assertEqual(self.stale(self.packaged()), [f"{link}/{other}"])
                (copy / other).unlink()
                (copy / "old.toml").write_text("")
                self.assertEqual(self.stale(self.packaged()), sorted([f"{link}/{other}", f"{link}/old.toml"]))
                shutil.rmtree(copy)
                copy.symlink_to(target)

    def graph(self, **wanted: str) -> dict:
        """What cargo resolves for a program outside that has the dependencies WANTED, each as its manifest says it. The archives stand in the place of crates.io."""
        user = self.tmp / "user"
        shutil.rmtree(user, ignore_errors=True)
        (user / "src").mkdir(parents=True)
        (user / "src/main.rs").write_text("fn main() {}\n")
        (user / ".cargo").mkdir()
        (user / ".cargo/config.toml").write_text(f'[source.crates-io]\nreplace-with = "archives"\n[source.archives]\ndirectory = "{self.tmp / "archives"}"\n')
        (user / "Cargo.toml").write_text('[package]\nname = "user"\nversion = "0.0.0"\nedition = "2021"\n[workspace]\n[dependencies]\n'
                                         + "".join(f"{name.replace('_', '-')} = {{ {how} }}\n" for name, how in wanted.items()))
        r = self.cargo(user, "metadata", "--format-version", "1")
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout)

    def test_the_servers_coral_crates_come_from_one_place(self):
        """From the checkout alone and from the archives alone: each Coral crate that the server builds on is there once, and none comes from both."""
        self.packaged()
        for how, archive in ((f'path = "{self.crate}"', False), ('version = "0.1.0"', True)):
            with self.subTest(how=how):
                graph = self.graph(coral_server_command=how)
                ours = [p for p in graph["packages"] if p["name"] in self.crates]
                self.assertEqual(sorted(p["name"] for p in ours), sorted(self.crates))
                self.assertEqual({p["source"] is not None for p in ours}, {archive})
                self.assertEqual(from_both(graph), [])

    def test_control_a_crate_from_both_places_is_found(self):
        """Cargo resolves each of these graphs without a word."""
        self.packaged()
        checkout = f'path = "{self.crate}"'
        # The program itself names one crate twice.
        twice = self.graph(coral_server_command=checkout, archived='package = "coral-server-command", version = "0.1.0"')
        self.assertEqual(from_both(twice), sorted(self.crates))
        # The program names the server alone; a crate from elsewhere brings coral-runtime-requests out of an archive.
        between = self.tmp / "between"
        (between / "src").mkdir(parents=True)
        (between / "src/lib.rs").write_text("")
        (between / "Cargo.toml").write_text('[package]\nname = "between"\nversion = "0.0.0"\nedition = "2021"\n[workspace]\n[dependencies]\ncoral-runtime-requests = "0.1.0"\n')
        self.assertEqual(from_both(self.graph(coral_server_command=checkout, between=f'path = "{between}"')), ["coral-runtime-requests"])


if __name__ == "__main__":
    unittest.main()
