#!/usr/bin/env python3
"""Release what release_prepare.py staged. docs/releasing.md is the page for whoever does it. (Python 3 standard library, git.)

  release_run.py DIR/manifest.json --digest HEX [--copy] [--upload]                        prints each step and does none
  release_run.py DIR/manifest.json --digest HEX [--copy] [--upload] --live [--go FILE]     does them

--copy pushes the prepared commit to the public repository's main, as a plain step forward: never by force, and no tag. --upload hands the staged .crate files to crates.io, their very bytes, by the
registry's documented way (PUT /api/v1/crates/new), one after another in the manifest's order: `cargo publish` would pack them anew. An uploaded version cannot be taken back or replaced.

A live run asks for all of these: the manifest's digest typed in full; a flag for each stage; the go of whoever may give it, typed at the terminal, or --go FILE, a file with the one line
`release VERSION DIGEST`; RELEASE_BY in the environment, the login that it runs under, for the uploads an owner that the manifest names; and that login itself: git's own for the push,
CARGO_REGISTRY_TOKEN for the uploads. No variable gives the go, and there is no default.

Before every step it holds against the manifest: the source commit, each staged byte, the public repository's head, and what the registry has. A difference ends it. What is done is read from the
repository and the registry alone (and from --published, for crates that somebody uploaded beside this run: each has to hold what the staged archive holds), so the same command goes on after any end: what is there with the manifest's checksum is passed over, what is there with other bytes ends the run. An answer that leaves
open whether an upload arrived is never followed by a second try: the registry is asked, and where it does not have the crate the run ends. DIR/release.log says what was done; nothing reads it.
Exit status: 0 all steps done or printed, 1 stopped with the reason, 130 broken off by hand."""

from __future__ import annotations

import argparse
import datetime
import email.utils
import fcntl
import http.client
import json
import os
import struct
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import release_manifest as rm  # noqa: E402
from release_manifest import Stop  # noqa: E402

TOKEN = "CARGO_REGISTRY_TOKEN"
BY = "RELEASE_BY"


def hm(seconds: float) -> str:
    return f"{int(seconds) // 3600} h {int(seconds) % 3600 // 60:02} min"


class Limit:
    """The registry's limits as it counts them: so many uploads at once, then one every so long. It starts behind what the index says of our own crates; of others under the same login only the registry knows, and its answer corrects it."""

    def __init__(self, pace: dict, now: float):
        self.pace, self.has, self.at = pace, {k: float(pace[k][0]) for k in ("new", "known")}, {k: now for k in ("new", "known")}

    @classmethod
    def after(cls, pace: dict, uploads: list[tuple[float, str]], now: float) -> "Limit":
        """The limits at NOW, behind the UPLOADS that the registry's index names, each (when, kind)."""
        limit = cls(pace, min([now, *(t for t, _ in uploads)]))
        for t, k in sorted(uploads):
            limit.take(k, t)
        return limit

    def take(self, kind: str, now: float) -> float:
        """Takes the place of one upload that begins at NOW or later, and says when it may begin."""
        most, every = self.pace[kind]
        self.has[kind] = min(most, self.has[kind] + max(0.0, now - self.at[kind]) / every)
        now = max(now, self.at[kind])
        begin = now + max(0.0, 1 - self.has[kind]) * every
        self.has[kind] = self.has[kind] + (begin - now) / every - 1
        self.at[kind] = begin
        return begin


def kind(a: dict) -> str:
    return "known" if a["known"] else "new"


class Run:
    def __init__(self, ws: Path, path: Path, digest: str, live: bool, published: Path | None = None, alone: float | None = None):
        self.ws, self.path, self.out, self.digest, self.live = ws, path, path.absolute().parent, digest, live
        self.m = rm.load(path, digest)
        self.reg = rm.Registry(self.m["registry"])
        self.token, self.published, self.same = "", published, set()
        self.alone, self.absent, self.sent = alone, set(), set()
        self.stood = ""  # the last head of the public main that was seen to hold the release

    def say(self, line: str) -> None:
        line = line.replace(self.token, "<token>") if self.token else line
        print(f"release: {line}", flush=True)
        if self.live:
            with (self.out / "release.log").open("a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {line}\n")

    def hold(self) -> None:
        """The manifest, the staged bytes and the source are what they were."""
        rm.load(self.path, self.digest)
        rm.hold_staged(self.out, self.m)
        rm.hold_source(self.ws, self.m)

    def done_at(self) -> str:
        """The commit that the public main has once the copy is made."""
        return (self.m["commit"] or {"id": self.m["destination"]["head"]})["id"]

    def off_main(self) -> str:
        """What is wrong with the public main for an upload: the release's commit has to be its head or to stand before it, so that what the crates were made of stays public. Later commits do no harm:
        what goes up is the staged file."""
        head = rm.destination_head(self.m["destination"]["url"])
        if head != self.stood and not rm.in_history(self.m["destination"]["url"], self.done_at(), head):
            return f"the public main is at {head}, and the release's commit {self.done_at()} is not in its history"
        self.stood = head
        return ""

    # The copy.

    def copy(self) -> None:
        d, c = self.m["destination"], self.m["commit"]
        if not c:
            return self.say(f"copy: none to make, {d['url']} has the staged tree already")
        self.hold()
        head = rm.destination_head(d["url"])
        if head == c["id"]:
            return self.say(f"copy: {d['url']} has {head} already, passed over")
        if head != d["head"]:
            raise Stop(f"the destination moved on: its main is at {head}, and the commit was prepared on {d['head']}. Prepare anew")
        what = f"{c['id']} to main of {d['url']}, on top of {d['head']}"
        if not self.live:
            return self.say(f"copy: would push {what}")
        self.say(f"copy: pushing {what}")
        r = subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "push.followTags=false", "-c", "push.gpgSign=false", "-C", str(self.out / "public.git"), "push", "--no-force", "--no-follow-tags", d["url"],
                            f"{c['id']}:{d['branch']}"], capture_output=True, text=True, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
        head = rm.destination_head(d["url"])  # what counts, also where the push says that it failed
        if head != c["id"]:
            raise Stop(f"the push did not arrive, the public main is at {head}: {r.stderr.strip()[-600:]}\n  Nothing is half done: put right what git names and start the same command again")
        self.say(f"copy: done, {d['url']} has {head}")

    # The uploads.

    def state(self, a: dict) -> str:
        """`there` (on the index with our bytes, or uploaded by somebody else with our files, --published), `accepted` (the registry has it, its index not yet) or `absent`. Other bytes end the run."""
        v = self.reg.versions(a["name"]).get(a["version"])
        has = v["cksum"] if v else self.reg.accepted(a["name"], a["version"])
        if has not in (None, a["sha256"]) and (a["name"], has) not in self.same and self.published:
            _, _, wrong = rm.published_as_ours(self.reg, a["name"], a["version"], has, rm.published_list(self.published), self.out / "archives" / a["file"])  # the list is read anew each time
            if wrong:
                raise Stop(wrong)
            self.say(f"{a['name']} {a['version']}: was uploaded beside this run with {has}; it is on the list and holds what the staged archive holds, but for its Cargo.lock")
            self.same.add((a["name"], has))
        if has not in (None, a["sha256"]) and (a["name"], has) not in self.same:
            raise Stop(f"{a['name']} {a['version']} is on the registry with other bytes, {has}, and the manifest says {a['sha256']}. A version cannot be replaced: find out who uploaded it, then raise the version and prepare anew")
        if v and v.get("yanked"):
            raise Stop(f"{a['name']} {a['version']} was yanked: find out why, then raise the version and prepare anew")
        return "there" if v else "accepted" if has else "absent"

    def somebody_else(self, states: dict[str, str]) -> None:
        """--alone: ends the run where a crate of this release went up a short time ago. The index says when, not by whom: a run of one's own that ended has to rest that long too."""
        self.absent = {n for n, s in states.items() if s == "absent"}
        for a in self.m["archives"]:
            v = self.reg.versions(a["name"]).get(a["version"]) if a["name"] not in self.absent else None
            if v and v.get("pubtime") and (ago := time.time() - datetime.datetime.fromisoformat(v["pubtime"]).timestamp()) < self.alone * 60:
                raise Stop(f"{a['name']} {a['version']} went up {max(0, int(ago // 60))} minutes ago, so an upload may be under way elsewhere. Look for it; if there is none, start the same command again when {self.alone:g} minutes have passed without an upload")

    def uploads(self) -> list[tuple[float, str]]:
        """When each version of our crates was uploaded, and whether its name was new then, by the index."""
        out = []
        for a in self.m["archives"]:
            times = sorted(datetime.datetime.fromisoformat(v["pubtime"]).timestamp() for v in self.reg.versions(a["name"]).values() if v.get("pubtime"))
            out += [(t, "known" if i else "new") for i, t in enumerate(times)]
        return out

    def wait_for_index(self, a: dict) -> bool:
        """Whether the index has the crate with our bytes within the manifest's time."""
        end = time.monotonic() + self.m["pace"]["index_wait"]
        while self.state(a) != "there":
            if time.monotonic() >= end:
                return False
            time.sleep(self.m["pace"]["index_poll"])
        return True

    def body(self, a: dict) -> bytes:
        """What the registry's upload takes: what the archive's own Cargo.toml says, and the staged file."""
        path = self.out / "archives" / a["file"]
        data, m = path.read_bytes(), rm.archive_manifest(path)
        p = m["package"]
        readme = p.get("readme") if isinstance(p.get("readme"), str) else None
        with tarfile.open(path, "r:gz") as tar:
            text = tar.extractfile(f"{a['file'].removesuffix('.crate')}/{readme}").read().decode() if readme else None
        about = {"name": p["name"], "vers": p["version"], "deps": rm.archive_deps(m), "features": m.get("features", {}), "authors": p.get("authors", []), "readme": text, "readme_file": readme,
                 "keywords": p.get("keywords", []), "categories": p.get("categories", []), "badges": {}, "links": p.get("links"), "rust_version": p.get("rust-version"),
                 **{k: p.get(k) for k in ("description", "documentation", "homepage", "license", "repository")}, "license_file": p.get("license-file")}
        said = json.dumps(about).encode()
        if (p["name"], p["version"], rm.hashlib.sha256(data).hexdigest()) != (a["name"], a["version"], a["sha256"]):
            raise Stop(f"{a['file']} is not the archive of the manifest. Prepare anew in another folder")
        return struct.pack("<I", len(said)) + said + struct.pack("<I", len(data)) + data

    def send(self, a: dict) -> tuple[str, str, float]:
        """(answer, words, seconds): `yes`, `later` (a limit, with the seconds that it names), `no` (refused), or `open` (nobody knows whether it arrived)."""
        ask = urllib.request.Request(f"{self.m['registry']['api']}/api/v1/crates/new", data=self.body(a), method="PUT",
                                     headers={"Authorization": self.token, "Content-Type": "application/octet-stream", "Accept": "application/json", "User-Agent": "release-run/1"})
        try:
            with urllib.request.urlopen(ask, timeout=self.m["pace"]["timeout"]) as r:
                said = json.loads(r.read())
                errors = said.get("errors")
                return ("open", "; ".join(e["detail"] for e in errors), 0) if errors else ("yes", "; ".join((said.get("warnings") or {}).get("other", [])), 0)
        except urllib.error.HTTPError as e:
            try:
                text = e.read().decode(errors="replace")[:600]
            except (OSError, http.client.HTTPException):
                text = ""
            if e.code == 429:
                return "later", text, self.named(e.headers.get("Retry-After"), a)
            return "no" if 400 <= e.code < 500 and e.code != 408 else "open", f"{e.code} {text}", 0
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, AttributeError) as e:
            return "open", f"{type(e).__name__}: {e}", 0

    def named(self, after: str | None, a: dict) -> float:
        """The seconds that a limit's Retry-After names: a number, or a date."""
        if after and after.strip().isdigit():
            return float(after)
        try:
            return max(0.0, email.utils.parsedate_to_datetime(after).timestamp() - time.time()) + 1
        except (TypeError, ValueError):
            return float(self.m["pace"][kind(a)][1])

    def upload(self) -> None:
        self.hold()
        d, all_ = self.m["destination"], self.m["archives"]
        lacks = [f"{off}: make the copy first (--copy), or prepare anew if main went another way"] if (off := self.off_main()) else []
        if not rm.answers(d["url"]):
            lacks.append(f"{d['url']} is not public, and every crate's page links to it: its owner makes it public first")
        elif not off:
            lacks += [f"{x} does not answer a stranger, and a crate's page links to it" for x in self.m["links"] if not rm.answers(x)]
        lacks += [f"a dependency is not to be had: {x}" for x in self.lost_outside()]
        if self.live and lacks:
            raise Stop("; ".join(lacks))
        for x in lacks:
            self.say(f"upload: NOT YET: {x}")
        states = {a["name"]: self.state(a) for a in all_}  # all, before anything is sent
        if self.alone and self.live:
            self.somebody_else(states)
        left = [a for a in all_ if states[a["name"]] == "absent"]
        begin = now = time.time()
        limit = Limit.after(self.m["pace"], self.uploads(), now)
        ready = {}
        for a in left:
            begin = limit.take(kind(a), begin)
            ready[a["group"]] = begin
        begin -= now
        ready = {g: t - now for g, t in ready.items()}
        self.say(f"upload: {len(all_) - len(left)} of {len(all_)} are there, {len(left)} left ({sum(kind(a) == 'new' for a in left)} new names, {sum(kind(a) == 'known' for a in left)} new versions of known ones)"
                 f", about {hm(begin)} by the registry's limits: the end about {time.strftime('%Y-%m-%d %H:%M %Z', time.localtime(time.time() + begin))}")
        for g in dict.fromkeys(a["group"] for a in all_):
            self.say(f"upload: {g} " + ("is there" if g not in ready else f"about {time.strftime('%H:%M %Z', time.localtime(time.time() + ready[g]))}, after {hm(ready[g])}"))
        limit = Limit.after(self.m["pace"], self.uploads(), now)
        for i, a in enumerate(all_, 1):
            what = f"upload {i} of {len(all_)}: {a['name']} {a['version']} ({kind(a)} name, group {a['group']}, {a['size']} bytes, sha256 {a['sha256']})"
            if not self.live:
                self.say(f"{what}: " + ("there, passed over" if states[a["name"]] != "absent" else "would be sent"))
                continue
            self.one(a, what, limit)
            if i == len(all_) or all_[i]["group"] != a["group"]:
                self.say(f"upload: the group {a['group']} is whole" + ("" if a["group"] == "rest" else f": {a['group']} {a['version']} can be used"))
        if self.live:
            self.say(f"upload: done, all {len(all_)} are on the index")

    def not_from_elsewhere(self, a: dict, state: str) -> None:
        """--alone: ends the run where a crate is there that was absent at its start and that it did not send."""
        if self.alone and state != "absent" and a["name"] in self.absent - self.sent:
            raise Stop(f"{a['name']} {a['version']} went up while this run waited, and this run did not send it: another upload is under way. Let one of them end, then start the same command again")

    def one(self, a: dict, what: str, limit: Limit) -> None:
        """One crate, until the index has it. Each way out but that is a Stop."""
        state = self.state(a)
        self.not_from_elsewhere(a, state)
        while state == "absent":
            time.sleep(max(0.0, limit.take(kind(a), now := time.time()) - now))
            self.hold()
            if off := self.off_main():
                raise Stop(f"{off} any more: it was put back or written anew. Its owner decides what stands there; then start the same command again")
            if (state := self.state(a)) != "absent":
                self.not_from_elsewhere(a, state)
                break
            self.say(f"{what}: sending")
            self.sent.add(a["name"])
            answer, words, seconds = self.send(a)
            if answer == "later":
                self.say(f"{a['name']}: the registry's limit: {words}. Waiting {hm(seconds)}, then the same crate again")
                time.sleep(seconds)
                continue
            if answer == "yes":
                self.say(f"{a['name']}: accepted" + (f", with the note: {words}" if words else ""))
                state = "accepted"
            elif answer == "no":
                if (state := self.state(a)) == "absent":
                    raise Stop(f"the registry refused {a['name']}: {words}\n  It was not uploaded. Put right what it names (a login, an owner's right, a confirmed mail address), then start the same command again; if it is the archive that it refuses, prepare anew")
            else:
                self.say(f"{a['name']}: it is open whether the upload arrived ({words}). It is not sent again; the registry is asked")
                if not self.wait_for_index(a):
                    raise Stop(f"{a['name']}: its upload ended with {words!r}, and the registry does not have it {hm(self.m['pace']['index_wait'])} later. Look at the crate's page; if it is not there, start the same command again, which sends it once more")
                state = "there"
        if state == "accepted" and not self.wait_for_index(a):
            raise Stop(f"{a['name']}: the registry accepted it, and its index does not show it after {hm(self.m['pace']['index_wait'])}. The next crate may need it. Start the same command again later: it goes on behind this crate")
        self.say(f"{what}: on the index")

    def lost_outside(self) -> list[str]:
        import release_prepare  # noqa: PLC0415  (it reads all of the workspace's tools)
        return release_prepare.on_index(self.reg, self.m["outside"])


def go_given(m: dict, digest: str, file: Path | None) -> bool:
    """The word of whoever may give it: typed at the terminal, or in a file that was written for this manifest."""
    want = f"release {m['version']} {digest}"
    if file:
        try:
            return file.read_text(encoding="utf-8").strip() == want
        except OSError as e:
            raise Stop(f"--go {file}: {e.strerror}") from e
    if not sys.stdin.isatty():
        return False
    try:
        return input(f"An uploaded version cannot be taken back. To go, type: release {m['version']}\n> ").strip() == f"release {m['version']}"
    except EOFError:
        return False


def release(ws: Path, path: Path, digest: str, copy: bool, upload: bool, live: bool, go: Path | None = None, published: Path | None = None, alone: float | None = None) -> None:
    run = Run(ws, path, digest, live, published, alone)
    m = run.m
    if not live:
        for stage, on in ((run.copy, copy), (run.upload, upload)):
            if on or not (copy or upload):
                stage()
        return run.say("nothing was done: this was the list of steps. --live does those of the stages that are named (--copy, --upload)")
    if not (copy or upload):
        raise Stop("a live run names its stages: --copy, --upload or both")
    by, run.token = os.environ.get(BY, ""), os.environ.get(TOKEN, "") if upload else ""
    if not by:
        raise Stop(f"{BY} is not set: the login that this runs under")
    if upload and by not in m["owners"]:
        raise Stop(f"{BY} is {by}, and the manifest's owners are {', '.join(m['owners'])}")
    if upload and not run.token:
        raise Stop(f"{TOKEN} is not set: the crates.io token of {by}")
    if upload and not m["registry"]["api"].startswith(("https://", "http://127.0.0.1:")):
        raise Stop(f"a token goes to an https address alone, not to {m['registry']['api']}")
    if not go_given(m, digest, go):
        raise Stop(f"the go was not given: type it at the terminal, or --go FILE with the one line `release {m['version']} {digest}`, written on the word of whoever may give it")
    with (run.out / "release.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise Stop("another run of this release goes on: let it end, or end it, first") from e
        run.say(f"live run by {by}: Coral {m['version']}, manifest {digest}")
        try:
            if copy:
                run.copy()
            if upload:
                run.upload()
        except (Stop, KeyboardInterrupt) as e:
            run.say(f"STOPPED: {e or 'broken off by hand. The same command goes on'}")
            raise


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--digest", required=True, metavar="HEX", help="the manifest's SHA-256, all 64 digits")
    ap.add_argument("--copy", action="store_true", help="the public copy")
    ap.add_argument("--upload", action="store_true", help="the uploads to crates.io")
    ap.add_argument("--live", action="store_true", help="do the steps; without it they are printed")
    ap.add_argument("--go", type=Path, metavar="FILE", help="the go for a live run without a terminal")
    ap.add_argument("--published", type=Path, metavar="FILE", help="a line `<sha256> <name>-<version>.crate` for each crate that somebody uploads beside this run; read anew at each crate")
    ap.add_argument("--alone", type=float, metavar="MINUTES", help="end where another upload of this release may be under way: a crate went up less than so many minutes before the start, or one appears that this run did not send")
    a = ap.parse_args(argv)
    try:
        release(HERE.parent, a.manifest, a.digest, a.copy, a.upload, a.live, a.go, a.published, a.alone)
    except Stop as e:
        print(f"release: STOPPED: {e}")
        return 1
    except KeyboardInterrupt:
        print("release: broken off by hand. The same command goes on where this one ended")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
