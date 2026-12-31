#!/usr/bin/env python3
"""Is coral's crates.io set publishable? (Python 3 standard library; needs `cargo`.)

  publish.py [--workspace coral]             metadata check only (cargo metadata, about 1 s)
  publish.py [--workspace coral] --package   then `cargo package --no-verify` every publishable crate
                                             It ends with what the comparisons on each GPU cover of this version (replay_sources.py). That is told and
                                             changes no exit status, but a record that cannot be read is an error. Nothing here uploads
  publish.py [--workspace coral] --stage DIR [--stage-package NAME ..]
                                             the named members (default: STANDALONE), published or not, as crates.io would
                                             hand them out: a folder in place of crates.io, made from their archives (stage())
  publish.py [--workspace coral] --link      create the missing license links (see below), then check
  publish.py [--workspace coral] --pins      put the toolchain marker in each published readme (see below), then check
  publish.py [--workspace coral] --fill      put the generated tables (fill()) in the readmes and THIRD_PARTY.md of a tree of coral/ alone, then check
  publish.py [--workspace coral] --doc       then `cargo doc --no-deps` every workspace member with warnings denied
                                             (parked crates excluded unless CORAL_PARKED=1)
  publish.py [--workspace coral] --doc-package NAME [--doc-package NAME ...]
                                             the same, for only the named members (tools/bar.sh's pre-merge run for a
                                             change scoped to those crates; coral-next documents every member)
  publish.py [--workspace coral] --findings-for "NAME ..."
                                             the metadata check, failing only on the named crates' findings (lint.sh's
                                             meta gate in tools/bar.sh's pre-merge run: the edited crates); any other
                                             finding (another crate's, or a workspace-wide one such as `pins:`) is
                                             counted on one line and does not fail: coral-main-quick checks every crate
                                             on main. An empty list fails on nothing.
  publish.py [--workspace coral] --no-metadata --doc | --doc-package NAME ..
                                             rustdoc without the metadata check (lint.sh ran it as its meta gate)
  publish.py [--workspace coral] --inputs    print the paths whose edit can change the metadata check (inputs();
                                             tools/bar.sh runs tools/test_publish.py when a diff touches one)

A crate is publishable when its manifest says `publish = true` (the workspace default is `publish = false`). The
metadata check fails, naming the crate and field, unless every publishable crate

  - carries crates.io metadata: description, license, repository, homepage, keywords, categories, and a readme file
    that exists;
  - depends on workspace crates only by `path` plus `version` (a path-only dependency cannot be published), and only
    on publishable ones; except a path-only dev-dependency, which `cargo package` drops (test-only code, such as
    tests/ffi-fakes, stays unpublished);
  - is everything that a facade (FACADES) builds on, optional dependencies too: each crate of the workspace that one reaches says
    `publish = true`, or it is named with the way that leads to it (facade_errors);
  - depends on vstd, when it does, by one version of crates.io (`=`), as every build here does;
  - ships Coral's license: a `LICENSE` file in the crate directory with the bytes of coral/LICENSE (a symbolic link
    to it; cargo package stores the content);
  - ships the license text of every third-party file it vendors: for each SPDX id in the `license` fields of the
    UPSTREAM.toml files under the crate (coral/THIRD_PARTY.md), `LICENSES/<id>.txt` with the bytes of
    coral/LICENSES/<id>.txt (also a link);
  - when it is a Core crate (under core/), reaches no host-only crate (serde, serde_json) through normal or build
    dependencies, workspace crates followed: the receipt key codec is host-side build tooling (host_only_errors);
  - has a `[package.metadata.docs.rs]` table with `all-features = false` and no `mutant` entry in its `features`,
    so docs.rs never builds a planted negative control (that feature stops a plain build with `compile_error!`);
  - has a manifest `without_test_support` can strip: what is left names no `test-support` feature and requests none
    (below);
  - ships a readme holding the one-line toolchain marker (`--pins` writes it) and no toolchain block. The block is
    never committed: `--package` and `--stage` put it in place of the marker in the archives, so a
    pin bump cannot leave a committed readme stale. The block lists the Verus release
    (`[workspace.metadata.verus] release`) and the vstd version (the `vstd` pin) in coral/Cargo.toml,
    the Rust channel in coral/rust-toolchain.toml, and each gate tool's commit and version in coral/tools/lint-tools.env
    (`<TOOL>_REV=<commit>  # vX.Y.Z`; a REV without its version comment is a finding, so a bump cannot leave the
    version stale), each linked to its pin file by an absolute URL (the
    workspace's `repository`, the release repository whose root is coral/, then the file's path). The pin files
    are the single source of truth. A readme without the marker, or with a committed block, fails here. The `vstd` pin is one version of
    crates.io, never a git commit (its number can stand for other sources there than crates.io's), and in the llm-eq repository the CI image's VERUS_RELEASE (ci/verus-oracle/Dockerfile) must be that release, with the checksum of its archive that .devcontainer/Dockerfile has;
and every workspace member with the feature `mutant`, published or not and wherever it lives,
refuses to compile its planted negative controls (.verus-mutants.toml) outside Verus: each is a file of config/planted-faults/, planted in a copy of the source, and the library root holds
`#[cfg(not(coral_mutant_check))]`, then `#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]`, then
`compile_error!`. So a new control is no line in Cargo.toml and no list in the source. Plain `cargo build --features
mutant` (or `--all-features`) then fails instead of building sabotaged code; `cargo verus` sets `verus_keep_ghost`, so
the controls still run. Nothing
sets the cfg `coral_mutant_check` of the first line (two separate attributes, since verus-lint's ghost-cfg rule allows `verus_keep_ghost` in the guard only
in the second one's exact shape). A control is declared in the crate that owns the code it sabotages: no feature of
any member turns on a dependency's switch (`dep/mutant`, `dep?/mutant`), because the
dependency's own guard then refuses the build before the control's crate compiles, and the mutate gate, which turns
off the guard of the checked crate only, counts that control as broken.

A crate's `test-support` feature (fakes and unchecked constructors for coral's own tests; strata.toml's
`dev_only_features`) is never published, so no feature unification on crates.io can turn one on in someone else's
build: --package packages every publishable crate from its manifest with the feature's definition and every request
for one (a dependency's `features`, another feature's `x/test-support`) removed (`without_test_support`; the committed
manifests are restored afterwards), and refuses an archive whose `Cargo.toml` or `Cargo.toml.orig` still names one.
Crates are published only as the archives that release_prepare.py stages with `stage` (release_run.py uploads those bytes), never by `cargo publish` from the tree.

--package then runs `cargo package --no-verify` on all publishable crates in one invocation: cargo resolves each
package's dependencies against crates.io plus the packages being built, so a dependency crates.io lacks, an unpackaged
workspace dependency or a bad manifest fails here, before anything is published. It then opens every packaged .crate
archive and checks that it holds `LICENSE` and each required `LICENSES/<id>.txt` with the expected bytes. The
published readmes get the toolchain block in place of their marker for the packaging run only (the committed files are
restored afterwards), and every archive's readme must hold the block.

--doc then documents every workspace member, published or not, as docs.rs would build a published one (default
features, no Verus) with RUSTDOCFLAGS="-D warnings", in one `cargo doc --workspace --no-deps --keep-going` run. A
broken doc link in an unpublished crate misleads its readers as much as one in a published crate, so the whole
workspace is held to the same bar. A link to an item a plain build does not have (a spec or proof function, which
only Verus keeps) or to a private item fails it: write such a name as code (`name`), not as a link. An ambiguous link
(a module and a function of one name) takes a disambiguator (`mod@name`, `fn@name`).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tarfile
import tomllib
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import affected  # noqa: E402
import hygiene  # noqa: E402
import parked  # noqa: E402
from sync_tree import sync_tree  # noqa: E402

FIELDS = ["description", "license", "repository", "homepage", "keywords", "categories"]
SPDX_ID = re.compile(r"[A-Za-z0-9.+-]+")
# The one guard shape: keyed on `mutant`, which every planted control needs.
MUT_GUARD = re.compile(r'#\[cfg\(all\(\s*feature\s*=\s*"mutant"\s*,\s*not\(verus_keep_ghost\)\s*,?\s*\)\)\]\s*'
                       r"(?:::core::)?compile_error!")
# The same guard with its line for `coral_mutant_check`, which nothing sets.
MUT_GUARD_OFF = re.compile(r"#\[cfg\(not\(\s*coral_mutant_check\s*\)\)\]\s*" + MUT_GUARD.pattern)
# The feature only planted controls enable.
SWITCH = "mutant"


def metadata(ws: Path) -> dict:
    out = subprocess.run(["cargo", "metadata", "--manifest-path", str(ws / "Cargo.toml"), "--no-deps",
                          "--format-version", "1", "--offline"], capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"publish: cargo metadata failed:\n{out.stderr}")
    return json.loads(out.stdout)


def publishable(p: dict) -> bool:
    """`publish = true` reads back as null (any registry); `publish = false` as []."""
    return p["publish"] is None or "crates-io" in p["publish"]


def cargo_package_list(crate_dir: Path) -> list[str]:
    """The crate-relative paths `cargo package --list` prints for the crate at `crate_dir`: cargo's own reading of its
    `include` and `exclude` patterns."""
    out = subprocess.run(["cargo", "package", "--list", "--allow-dirty", "--offline", "--manifest-path",
                          str(crate_dir / "Cargo.toml")], capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"publish: cargo package --list failed for {crate_dir}:\n{out.stderr}")
    return out.stdout.split()


def packaged_upstreams(crate_dir: Path, lister=cargo_package_list) -> list[Path]:
    """The UPSTREAM.toml files the crate's package ships. A manifest with neither `include` nor `exclude` ships every
    file under the crate, so each UPSTREAM.toml under it counts (less target/ dirs; nested packages are kept, a
    superset). One with either ships what `lister` (cargo package --list) names: else vendored trees beside the shipped
    sources would count, and their UPSTREAM.toml files would demand license texts for files the package never
    carries. It is not asked when no `include` pattern reaches any of them (affected.packaged, which takes a pattern that it cannot read for a match)."""
    pkg = tomllib.loads((crate_dir / "Cargo.toml").read_text(encoding="utf-8")).get("package", {})
    if "include" not in pkg and "exclude" not in pkg:
        linked = [crate_dir / f for f in linked_files(crate_dir) if f.rsplit("/", 1)[-1] == "UPSTREAM.toml"]  # rglob does not follow a link to a folder
        return sorted({up for up in crate_dir.rglob("UPSTREAM.toml") if "target" not in up.relative_to(crate_dir).parts} | set(linked))
    include = affected.manifest_include(crate_dir / "Cargo.toml")
    if include is not None and not any(affected.packaged(include, up.relative_to(crate_dir).as_posix()) for up in crate_dir.rglob("UPSTREAM.toml")):
        return []
    return [crate_dir / f for f in sorted(lister(crate_dir)) if f.rsplit("/", 1)[-1] == "UPSTREAM.toml"]


def third_party_licenses(crate_dir: Path, lister=cargo_package_list) -> set[str]:
    """SPDX ids of the vendored files the crate ships (the `license` fields of its packaged UPSTREAM.toml files)."""
    ids: set[str] = set()
    for up in packaged_upstreams(crate_dir, lister):
        for f in tomllib.loads(up.read_text(encoding="utf-8")).get("file", []):
            ids |= {t for t in SPDX_ID.findall(f.get("license", "")) if t not in ("AND", "OR", "WITH")}
    return ids


def spdx_terms(expr: str) -> set[str]:
    """The whole terms of SPDX license expression `expr`: split on `AND` and `OR`, parentheses dropped, each
    `X WITH Y` kept as one term (an exception narrows its license: `Apache-2.0 WITH LLVM-exception` is not
    `Apache-2.0`). Whitespace inside a term is normalized to single spaces."""
    terms = set()
    for t in re.split(r"\s+(?:AND|OR)\s+", expr.replace("(", " ").replace(")", " ")):
        t = " ".join(t.split())
        if t:
            terms.add(t)
    return terms


def third_party_terms(crate_dir: Path, lister=cargo_package_list) -> set[str]:
    """The whole SPDX terms (`spdx_terms`) of the vendored files the crate ships, from its packaged UPSTREAM.toml
    files."""
    terms: set[str] = set()
    for up in packaged_upstreams(crate_dir, lister):
        for f in tomllib.loads(up.read_text(encoding="utf-8")).get("file", []):
            terms |= spdx_terms(f.get("license", ""))
    return terms


def license_files(ws: Path, crate_dir: Path) -> dict[str, Path]:
    """The license files a publishable crate must ship: path inside the crate -> the coral/ file with its bytes."""
    coral = ws
    need = {"LICENSE": coral / "LICENSE"}
    for spdx in sorted(third_party_licenses(crate_dir)):
        need[f"LICENSES/{spdx}.txt"] = coral / "LICENSES" / f"{spdx}.txt"
    return need


def license_errors(n: str, ws: Path, crate_dir: Path, declared_license: str | None = None) -> list[str]:
    errs = []
    for rel, src in license_files(ws, crate_dir).items():
        if not src.is_file():
            errs.append(f"{n}: needs `{rel}`, but {src.relative_to(ws.parent)} does not exist")
        elif not (crate_dir / rel).is_file():
            errs.append(f"{n}: no `{rel}` (run `tools/publish.py --link`)")
        elif (crate_dir / rel).read_bytes() != src.read_bytes():
            errs.append(f"{n}: `{rel}` differs from {src.relative_to(ws.parent)}")
    if declared_license:
        # Whole terms, not ids: a declared `Apache-2.0 WITH LLVM-exception` does not cover vendored plain `Apache-2.0`.
        missing = sorted(third_party_terms(crate_dir) - spdx_terms(declared_license))
        if missing:
            errs.append(f"{n}: Cargo.toml `license` ({declared_license!r}) omits vendored SPDX id(s) {', '.join(missing)}")
    return errs


PINS_BEGIN = "<!-- toolchain-pins: generated by coral/tools/publish.py --pins from the pin files; do not edit -->"
PINS_END = "<!-- /toolchain-pins -->"
PINS_MARKER = ("<!-- toolchain-pins: the toolchain table is put here at package and export time by coral/tools/publish.py "
               "from the pin files -->")
VERUS_RELEASE = re.compile(r"^ENV\s+VERUS_RELEASE=(\S+)\s*$", re.M)
VERUS_SHA256 = re.compile(r"^(?:ENV|ARG)\s+VERUS_X86_LINUX_SHA256=([0-9a-f]{64})\s*$", re.M)
# The gate tools in tools/lint-tools.env: (tool, its variable prefix). The tool name is the crate `cargo install`s.
LINT_TOOLS = (("cargo-strata", "CARGO_STRATA"), ("verus-lint-ast", "VERUS_LINT"), ("cargo-verus-mutants", "VERUS_MUTANTS"))
TOOL_REV = re.compile(r"^([A-Z0-9_]+)_REV=([0-9a-f]{40})\s*(?:#\s*v(\d+\.\d+\.\d+\S*))?\s*$", re.M)


def pins(ws: Path) -> tuple[dict[str, str], list[str]]:
    """The toolchain pins, read from their pin files inside coral/: (values, findings). The Verus release and vstd
    in Cargo.toml, the Rust channel in rust-toolchain.toml. When coral/ sits in the llm-eq repository, the CI
    image's VERUS_RELEASE (ci/verus-oracle/Dockerfile) must be the same release, and its checksum of the Verus archive
    the one in .devcontainer/Dockerfile, which reads the release itself from Cargo.toml."""
    errs: list[str] = []
    out: dict[str, str] = {}
    ws_toml = tomllib.loads((ws / "Cargo.toml").read_text(encoding="utf-8")).get("workspace", {})
    release = ws_toml.get("metadata", {}).get("verus", {}).get("release")
    if release:
        out["verus_release"] = release
    else:
        errs.append("pins: coral/Cargo.toml has no `[workspace.metadata.verus] release`")
    vstd = ws_toml.get("dependencies", {}).get("vstd", {})
    vstd = {"version": vstd} if isinstance(vstd, str) else vstd
    if set(vstd) <= {"version", "features", "default-features"} and re.fullmatch(r"=\S+", vstd.get("version", "")):
        out["vstd"] = vstd["version"].lstrip("=")
    else:
        errs.append("pins: coral/Cargo.toml `[workspace.dependencies] vstd` is not one version of crates.io (`\"=<version>\"`, no git or path)")
    tc = ws / "rust-toolchain.toml"
    channel = tomllib.loads(tc.read_text(encoding="utf-8")).get("toolchain", {}).get("channel") if tc.is_file() \
        else None
    if channel:
        out["rust"] = channel
    else:
        errs.append("pins: no `[toolchain] channel` in coral/rust-toolchain.toml")
    env = ws / "tools" / "lint-tools.env"
    revs = {m.group(1): (m.group(2), m.group(3)) for m in TOOL_REV.finditer(env.read_text(encoding="utf-8"))} \
        if env.is_file() else {}
    for tool, var in LINT_TOOLS:
        rev, version = revs.get(var, (None, None))
        if rev is None:
            errs.append(f"pins: coral/tools/lint-tools.env has no `{var}_REV=<40-hex commit>` line ({tool})")
        elif version is None:
            errs.append(f"pins: coral/tools/lint-tools.env `{var}_REV` has no `# vX.Y.Z` version comment ({tool}); "
                        "write the version the commit builds")
        else:
            out[f"{tool}:rev"], out[f"{tool}:version"] = rev, version
    docker = ws.parent / "ci" / "verus-oracle" / "Dockerfile"
    if docker.is_file() and "verus_release" in out:
        m = VERUS_RELEASE.search(docker.read_text(encoding="utf-8"))
        if not m or m.group(1) != out["verus_release"]:
            errs.append(f"pins: ci/verus-oracle/Dockerfile VERUS_RELEASE {m.group(1) if m else '(none)'} is not "
                        f"coral/Cargo.toml's Verus release {out['verus_release']}")
    dev = ws / ".devcontainer" / "Dockerfile"
    own = VERUS_SHA256.findall(dev.read_text(encoding="utf-8")) if dev.is_file() else []
    if len(own) != 1:
        errs.append(f"pins: coral/.devcontainer/Dockerfile has {len(own)} lines `ARG VERUS_X86_LINUX_SHA256=<64 hex>`, not one")
    elif docker.is_file() and VERUS_SHA256.findall(docker.read_text(encoding="utf-8")) != own:
        errs.append("pins: coral/.devcontainer/Dockerfile and ci/verus-oracle/Dockerfile have different VERUS_X86_LINUX_SHA256")
    return out, errs


def pins_block(ws: Path, v: dict[str, str]) -> str:
    """The toolchain block. Its links are absolute (crates.io renders a readme away from the repository): the
    workspace's `repository` URL (the release repository, whose root is coral/), then the pin file's path."""
    url = tomllib.loads((ws / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]["package"]["repository"]
    base = f"{url.rstrip('/')}/blob/main"
    cargo, tc, env = f"{base}/Cargo.toml", f"{base}/rust-toolchain.toml", f"{base}/tools/lint-tools.env"
    tools = [f"| {t} | `{v[f'{t}:version']}`, commit `{v[f'{t}:rev']}` | [tools/lint-tools.env]({env}) (`{var}_REV`) |"
             for t, var in LINT_TOOLS]
    return "\n".join([
        PINS_BEGIN,
        "## Toolchain",
        "",
        "Built and verified with exactly these versions. The linked pin files are the single source of truth.",
        "",
        "| Tool | Version | Pinned in |",
        "| --- | --- | --- |",
        f"| Verus | release `{v['verus_release']}` | [Cargo.toml]({cargo}) (`[workspace.metadata.verus] release`) |",
        f"| Rust | `{v['rust']}` | [rust-toolchain.toml]({tc}) (`channel`) |",
        f"| vstd | `={v['vstd']}`, from crates.io | [Cargo.toml]({cargo}) (`vstd`) |",
        *tools,
        "",
        "To prove a crate of your own on this one, set `VERUS_Z3_PATH` to the full path of the `z3` that the Verus release has beside its `verus` program. "
        "`cargo verus` works without it, but then builds `vstd` and every crate above it again at each call.",
        "",
        "The gates (crate layering, source rules, planted controls) run these tools at these commits. Install one with "
        "`cargo install --locked --git <repository> --rev <commit> <tool>`; each repository is the `_GIT` line beside "
        "its `_REV` in lint-tools.env.",
        PINS_END,
    ])


def readme_path(p: dict) -> Path | None:
    """The readme cargo packages for `p`: the declared one, except that a declared readme outside the crate directory
    is shadowed by a file of the same name inside it (cargo ships the crate's own file; `readme.workspace = true` with a
    crate README.md does this)."""
    r = p.get("readme")
    if not r:
        return None
    crate = Path(p["manifest_path"]).parent
    declared = (crate / r).resolve()
    own = crate / declared.name
    return own if not declared.is_relative_to(crate.resolve()) and own.is_file() else crate / r


def pins_errors(n: str, ws: Path, readme: Path) -> list[str]:
    """A published readme holds the toolchain marker on a line of its own, once, and no committed toolchain block. In a tree of coral/ alone (hygiene.alone) it may hold the block, as `--fill` makes it."""
    text = readme.read_text(encoding="utf-8")
    rel = readme.resolve().relative_to(ws) if readme.resolve().is_relative_to(ws) else readme
    if hygiene.alone(ws) and PINS_BEGIN in text:
        v, errs = pins(ws)
        return [] if errs or inject(text, pins_block(ws, v), True) == text else [f"{n}: readme {rel} has another toolchain block than the pin files give (run `tools/publish.py --fill`)"]
    if PINS_BEGIN in text or PINS_END in text:
        return [f"{n}: readme {rel} commits the toolchain block; it is put in at package and export time "
                "(run `tools/publish.py --pins` to put the marker back)"]
    if text.splitlines().count(PINS_MARKER) != 1:
        return [f"{n}: readme {rel} needs the toolchain marker on a line of its own, once "
                "(run `tools/publish.py --pins`)"]
    return []


def readme_decl_errors(ws: Path, p: dict) -> list[str]:
    """A crate with its own README.md declares it: `readme.workspace = true` beside a crate README.md names a file
    cargo never ships (cargo packages the crate's own file in its place)."""
    man = Path(p["manifest_path"])
    decl = tomllib.loads(man.read_text(encoding="utf-8")).get("package", {}).get("readme")
    if decl == {"workspace": True} and (man.parent / "README.md").is_file():
        return [f"{p['name']}: {man.relative_to(ws)} says `readme.workspace = true` but the crate has its own "
                "README.md, which is what cargo ships; declare `readme = \"README.md\"`"]
    return []


def inject(text: str, block: str, again: bool = False) -> str | None:
    """`text` with its one marker line replaced by the toolchain block, or with AGAIN the block that stands there; None without exactly one of these."""
    if again and text.count(PINS_BEGIN) == text.count(PINS_END) == 1 and PINS_MARKER not in text:
        return text[:text.index(PINS_BEGIN)] + block + text[text.index(PINS_END) + len(PINS_END):]
    lines = text.split("\n")
    if lines.count(PINS_MARKER) != 1:
        return None
    lines[lines.index(PINS_MARKER)] = block
    return "\n".join(lines)


def published_readmes(meta: dict) -> list[tuple[str, Path]]:
    """(a crate naming it, path) for each distinct readme of a publishable workspace member, in name order, then the
    workspace's own README.md (named "workspace"): the release repository's front page."""
    members, seen, out = set(meta["workspace_members"]), set(), []
    for p in sorted(meta["packages"], key=lambda p: p["name"]):
        r = readme_path(p) if p["id"] in members and publishable(p) else None
        if r is not None and r.is_file() and r.resolve() not in seen:
            seen.add(r.resolve())
            out.append((p["name"], r.resolve()))
    root = (Path(meta["workspace_root"]) / "README.md").resolve()
    if root.is_file() and root not in seen:
        out.append(("workspace", root))
    return out


def injected_readmes(meta: dict) -> tuple[dict[Path, str], list[str]]:
    """Each published readme's text with the toolchain block in place of its marker: ({path: text}, findings). Any
    finding (a pin file error, a readme without its one marker line) means nothing may be shipped."""
    ws = Path(meta["workspace_root"])
    v, errs = pins(ws)
    if errs:
        return {}, errs
    if len(v) < 3 + 2 * len(LINT_TOOLS):
        return {}, ["pins: incomplete pin files (see the findings of `tools/publish.py`)"]
    block, out = pins_block(ws, v), {}
    for n, r in published_readmes(meta):
        text = inject(r.read_text(encoding="utf-8"), block, hygiene.alone(ws))
        if text is None:
            errs.append(f"{n}: readme {r.name} has no toolchain marker line to put the toolchain block in")
            continue
        # The workspace README's crate table is generated, never committed (tools/hygiene.py check 6 requires its
        # marker line): it goes in here, built from the tree being shipped.
        if n == "workspace":
            text = hygiene.inject_crate_table(ws, text) or text
        out[r] = text
    return out, errs


def fill(ws: Path) -> list[str]:
    """Puts the generated tables in a tree of coral/ alone, the public repository's: the toolchain block in each published readme, the crate table in README.md, the vendored files in THIRD_PARTY.md. The
    paths that they stand in. Filling again changes nothing; after a pin, a crate or a vendored file changed it makes the tables new."""
    if not hygiene.alone(ws):
        raise SystemExit("publish: --fill is for a tree of coral/ alone: here the tables are never committed")
    texts, errs = injected_readmes(metadata(ws))
    third = ws / "THIRD_PARTY.md"
    texts[third] = hygiene.inject_third_party(ws, third.read_text(encoding="utf-8")) if third.is_file() else None
    errs += [f"{p.relative_to(ws)}: has no place for its generated table" for p in (third, ws / "README.md") if not texts.get(p) or any(m in texts[p] for m in (hygiene.CRATES_MARKER, hygiene.THIRD_PARTY_MARKER))]
    if errs:
        raise SystemExit("publish: nothing filled:\n  " + "\n  ".join(errs))
    for p, text in texts.items():
        p.write_text(text, encoding="utf-8")
    return sorted(p.relative_to(ws).as_posix() for p in texts)


def write_pins(meta: dict) -> int:
    """Put the toolchain marker in every published readme: in place of a committed block, else before its `License`
    line, else at the end."""
    wrote = 0
    for _, r in published_readmes(meta):
        text = r.read_text(encoding="utf-8")
        if PINS_BEGIN in text and PINS_END in text:
            a = text.index(PINS_BEGIN)
            new = text[:a] + PINS_MARKER + text[text.index(PINS_END, a) + len(PINS_END):]
        elif text.splitlines().count(PINS_MARKER) == 1:
            new = text
        else:
            m = re.search(r"^License\b", text, re.M)
            at = m.start() if m else len(text)
            new = (text[:at].rstrip("\n") + "\n\n" + PINS_MARKER + "\n\n" + text[at:]).rstrip("\n") + "\n"
        if new != text:
            r.write_text(new, encoding="utf-8")
            wrote += 1
    return wrote


def docs_rs_errors(p: dict) -> list[str]:
    """docs.rs must build the default features only: never a planted control."""
    n = p["name"]
    table = ((p.get("metadata") or {}).get("docs") or {}).get("rs")
    if not isinstance(table, dict):
        return [f"{n}: no `[package.metadata.docs.rs]` table (add `all-features = false`)"]
    errs = []
    if table.get("all-features") is not False:
        errs.append(f"{n}: `[package.metadata.docs.rs]` must set `all-features = false`")
    if SWITCH in table.get("features", []):
        errs.append(f"{n}: `[package.metadata.docs.rs]` enables `{SWITCH}`, the switch of the planted controls")
    return errs


# The dev-only feature no published crate carries (module docs), and one request for it in a TOML string array.
TEST_SUPPORT = "test-support"
TS_ITEM = re.compile(r'"(?:[A-Za-z0-9_-]+/)?test-support"')


def without_test_support(text: str) -> str:
    """A manifest's text with its `test-support` definition (a `[features]` line, its array possibly over several lines)
    and every request for one (an item of any string array) removed; everything else as it was. Text-level, so
    `test_support_left` judges the result."""
    text = re.sub(r'(?m)^test-support[ \t]*=[ \t]*\[[^\]]*\][ \t]*\n', "", text)

    def drop(m: re.Match) -> str:
        kept = [i.strip() for i in m.group(1).split(",") if i.strip() and not TS_ITEM.fullmatch(i.strip())]
        return "[" + ", ".join(kept) + "]"

    return re.sub(r'\[([^\[\]]*"(?:[A-Za-z0-9_-]+/)?test-support"[^\[\]]*)\]', drop, text)


def test_support_left(toml: dict) -> list[str]:
    """Where a parsed manifest still defines or requests a `test-support` feature: `features.<name>` for a definition
    or a feature that forwards to one, `<table>.<dep>` for a dependency that requests one (every dependency table,
    target-specific ones included)."""
    out = [f"features.{k}" for k, v in (toml.get("features") or {}).items()
           if k == TEST_SUPPORT or any(TS_ITEM.fullmatch(f'"{x}"') for x in v)]
    tables = [("", toml)] + [(f"target.{t}.", v) for t, v in (toml.get("target") or {}).items() if isinstance(v, dict)]
    for prefix, t in tables:
        for kind in ("dependencies", "dev-dependencies", "dev_dependencies", "build-dependencies", "build_dependencies"):
            for name, dep in (t.get(kind) or {}).items():
                if isinstance(dep, dict) and any(TS_ITEM.fullmatch(f'"{x}"') for x in dep.get("features", [])):
                    out.append(f"{prefix}{kind}.{name}")
    return out


def strip_errors(p: dict) -> list[str]:
    """The crate's manifest strips clean (`without_test_support`): what --package would publish still parses and names
    no `test-support` feature."""
    n, path = p["name"], Path(p["manifest_path"])
    try:
        left = test_support_left(tomllib.loads(without_test_support(path.read_text(encoding="utf-8"))))
    except tomllib.TOMLDecodeError as e:
        return [f"{n}: its manifest without `test-support` does not parse ({e}); --package could not publish it"]
    return [f"{n}: its manifest without `test-support` still names it ({', '.join(left)}); write the feature as one "
            f"`test-support = [..]` line of `[features]` and each request as an item of a string array"] if left else []


def lib_root(p: dict) -> Path | None:
    return next((Path(t["src_path"]) for t in p["targets"] if "lib" in t["kind"] or "rlib" in t["kind"]), None)


def declares_planted(p: dict) -> bool:
    return SWITCH in p.get("features", {})


# What code_only reads as one piece: a comment's start, a string or a char literal (a `/*` in a string starts nothing).
RUST_PIECE = re.compile(r"""//[^\n]*|/\*|r(#*)".*?"\1|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])'""", re.S)


def code_only(src: str) -> str:
    """Rust source `src` without its comments (block comments nest) and raw strings: a guard in one of them guards nothing."""
    out, at = [], 0
    while m := RUST_PIECE.search(src, at):
        out.append(src[at:m.start()])
        at = m.end()
        if m[0] == "/*":
            depth = 1
            while depth and (e := re.compile(r"/\*|\*/").search(src, at)):
                depth += 1 if e[0] == "/*" else -1
                at = e.end()
            if depth:
                return "".join(out)
            out.append(" ")
        elif m[0][0] in "\"'":
            out.append(m[0])
    return "".join(out) + src[at:]


def guard_errors(p: dict) -> list[str]:
    """A crate with the feature `mutant` refuses to compile its planted controls without Verus (see the module docs)."""
    n, errs = p["name"], []
    if not declares_planted(p):
        return []
    root = lib_root(p)
    if root is None:
        return [f"{n}: has the feature `mutant` but no library target to hold its guard"]
    src = code_only(root.read_text(encoding="utf-8"))
    if not MUT_GUARD.search(src):
        errs.append(f"{n}: plain cargo can build its planted controls; add "
                    "`#[cfg(not(coral_mutant_check))] #[cfg(all(feature = \"mutant\", not(verus_keep_ghost)))] "
                    f"::core::compile_error!(..)` to {root.name} (tools/publish.py docs)")
    elif not MUT_GUARD_OFF.search(src):
        errs.append(f"{n}: its planted-control guard stays on in lint.sh's mutate gate, where rustc then hides the "
                    "controls' unresolved imports; put `#[cfg(not(coral_mutant_check))]` directly above its "
                    f"`#[cfg(all(feature = \"mutant\", ..))]` in {root.name} (tools/publish.py docs)")
    return errs


def forward_errors(ws: Path, p: dict) -> list[str]:
    """No feature turns on a dependency's `mutant` (see the module docs): the dependency's guard would stop the
    control's build in the mutate gate."""
    n, errs = p["name"], []
    rel = os.path.relpath(p["manifest_path"], ws)
    for f, enables in sorted(p.get("features", {}).items()):
        for e in enables:
            dep, sep, feat = e.partition("/")
            if sep and feat == SWITCH:
                errs.append(f"{n}: {rel} feature `{f}` forwards `{e}`, the switch of the planted controls of dependency "
                            f"`{dep.rstrip('?')}`, whose guard then refuses the build; declare the control in the crate "
                            "that owns the mutated code, and drop the forward (tools/publish.py docs)")
    return errs


# Core (coral-spec, coral-runtime, coral-tcb and the internal crates under core/ they re-export) links no host-side
# tooling: no Core crate reaches serde or serde_json through its normal or build dependencies, workspace crates followed.
HOST_ONLY = ("serde", "serde_json")


def host_only_errors(meta: dict) -> list[str]:
    """Each Core crate (a workspace member under core/ or support/) that reaches a host-only crate (HOST_ONLY)
    through normal or build dependencies, with the dependency chain that reaches it."""
    ws = Path(meta["workspace_root"])
    members = set(meta["workspace_members"])
    by_name = {p["name"]: p for p in meta["packages"] if p["id"] in members}
    core = sorted(n for n, p in by_name.items()
                  if Path(p["manifest_path"]).relative_to(ws).as_posix().startswith(("core/", "runtime/submission/", "tests/simulated-driver/", "std/kernels/manifest/", "support/", "graph/ir/", "plan/ir/", "std/drivers/")))
    errs = []
    for m in core:
        seen, todo = {m}, [(m, [m])]
        while todo:
            name, chain = todo.pop(0)
            for d in by_name[name]["dependencies"] if name in by_name else []:
                if (d.get("kind") or "normal") == "dev":
                    continue
                if d["name"] in HOST_ONLY:
                    errs.append(f"{m} ({Path(by_name[m]['manifest_path']).relative_to(ws).parts[0]}/) reaches host-only {d['name']} ({' -> '.join(chain + [d['name']])}): "
                                "host-side tooling stays out of Core")
                elif d["name"] in by_name and d["name"] not in seen:
                    seen.add(d["name"])
                    todo.append((d["name"], chain + [d["name"]]))
    return sorted(set(errs))


# The crates that a user can build on alone: neither needs another crate of this workspace. They are not published yet. Their archives are built, tested and
# proved against before anything is (tools/external_build.sh --packaged), so what an archive must not do is asked of them already.
STANDALONE = ("coral-plan-schema", "coral-spec")
# The crates whose archive is to be whole: they read nothing outside their folder but through a link. A crate that was cured of such reads comes in here,
# and its folder in config/lint-rules/archive-reads.toml, which refuses a path that climbs in their sources (its control holds the two lists against each other).
WHOLE = (*STANDALONE, "coral-server-command", "coral-server-startup", "coral-frontend-openai")


def outside_reads_errors(p: dict) -> list[str]:
    """A folder outside the crate that it reads (its declared `reads`, which verus-lint's rule declared-reads keeps complete) is not in its archive, unless a
    link in the crate leads there: cargo packages what a link leads to (linked_files). A second file there that is read past the link is refused in the source,
    by verus-lint's rule archive-reads."""
    crate, reads = Path(p["manifest_path"]).parent, ((p.get("metadata") or {}).get("coral") or {}).get("reads", [])
    linked = [f.resolve() for f in linked_files(crate).values()] if reads else []
    return [f"{p['name']}: reads `{r}`, which its archive does not hold; put a link to what it needs in the crate and read that (linked_files)"
            for r in reads if not any(f.is_relative_to((crate / r).resolve()) for f in linked)]


def standalone_errors(pkgs: dict[str, dict], own: tuple[str, ...] = ()) -> list[str]:
    """What keeps the archive of a WHOLE crate from being whole, and a STANDALONE one from being used alone. A crate that is gone is a finding too, never left
    out. OWN: another workspace's crates (--standalone), asked in place of both lists."""
    alone, whole = (own, own) if own else (STANDALONE, WHOLE)
    errs = [e for n in whole if n in pkgs for e in outside_reads_errors(pkgs[n])]
    errs += [f"{n}: asked {'to stand alone (tools/publish.py, STANDALONE)' if n in alone else 'for a whole archive (tools/publish.py, WHOLE)'} and no workspace member"
             for n in whole if n not in pkgs]
    for n in alone:
        errs += [] if n not in pkgs else [f"{n}: depends on `{d['name']}` of this workspace, and a user builds on it alone (tools/publish.py, STANDALONE)"
                 for d in pkgs[n]["dependencies"] if d.get("path")]
    return errs


# The crates that a user names. Every workspace crate that one of them builds on is published with it, whatever feature it sits behind.
FACADES = ("coral-sdk", "coral-std")


def facade_errors(pkgs: dict[str, dict]) -> list[str]:
    """Each workspace crate that a facade reaches by normal and build dependencies, optional ones too, and that is not publishable, with the shortest way to it.
    The finding is the reached crate's own, so a scoped run (--findings-for) refuses the change that takes the mark away."""
    errs = []
    for f in FACADES:
        way, todo = {f: [f]} if f in pkgs else {}, [f] if f in pkgs else []
        while todo:
            n = todo.pop(0)
            if not publishable(pkgs[n]):
                errs.append(f"{n}: the facade {f} needs it ({' -> '.join(way[n])}) and it is not publishable (no `publish = true`)")
            for d in pkgs[n]["dependencies"]:
                if d.get("kind") != "dev" and d.get("path") and d["name"] in pkgs and d["name"] not in way:
                    way[d["name"]] = [*way[n], d["name"]]
                    todo.append(d["name"])
    return errs


def check(meta: dict, standalone: tuple[str, ...] = ()) -> tuple[list[str], list[str]]:
    """(findings, publishable package names)."""
    members = set(meta["workspace_members"])
    pkgs = [p for p in meta["packages"] if p["id"] in members]
    pub = {p["name"] for p in pkgs if publishable(p)}
    ws = Path(meta["workspace_root"])
    errs: list[str] = []
    for p in sorted(pkgs, key=lambda p: p["name"]):
        errs += guard_errors(p)
        errs += forward_errors(ws, p)
    errs += pins(ws)[1] if pub else []
    for p in sorted((p for p in pkgs if p["name"] in pub), key=lambda p: p["name"]):
        n = p["name"]
        errs += license_errors(n, ws, Path(p["manifest_path"]).parent, p.get("license"))
        errs += docs_rs_errors(p)
        errs += strip_errors(p)
        for f in FIELDS:
            if not p.get(f):
                errs.append(f"{n}: no `{f}`")
        readme = p.get("readme")
        if not readme:
            errs.append(f"{n}: no `readme`")
        elif not (Path(p["manifest_path"]).parent / readme).is_file():
            errs.append(f"{n}: readme `{readme}` does not exist")
        else:
            errs += pins_errors(n, ws, readme_path(p))
        for d in p["dependencies"]:
            kind = d.get("kind") or "normal"
            if d.get("path"):
                if kind == "dev" and d["req"] == "*":
                    # `cargo package` drops a dev-dependency that has no version, so test-only code (a workspace
                    # crate's fakes) stays out of the published crate and need not be published itself.
                    continue
                if d["req"] == "*":
                    errs.append(f"{n}: {kind} dependency `{d['name']}` has a path but no version")
                if d["name"] not in pub:
                    errs.append(f"{n}: {kind} dependency `{d['name']}` is not publishable (no `publish = true`)")
            elif d["name"] == "vstd" and d["req"] == "*":
                errs.append(f"{n}: dependency `vstd` has no version")
    errs += standalone_errors({p["name"]: p for p in pkgs}, standalone)
    errs += facade_errors({p["name"]: p for p in pkgs})
    errs += host_only_errors(meta)
    for p in sorted(pkgs, key=lambda p: p["name"]):
        errs += readme_decl_errors(ws, p)
    root = Path(meta["workspace_root"]) / "README.md"
    if pub and root.is_file():
        errs += pins_errors("workspace", ws, root)
    return errs, sorted(pub)


def inputs(meta: dict) -> list[str]:
    """The paths (relative to the directory holding the workspace, the llm-eq repository root; directories end in /)
    whose edit can change what check() finds on this tree: this tool and the modules it imports, the workspace
    manifest, readme and license texts, the pin files pins() reads, and per member its manifest and its README.md (any
    member: readme_decl_errors), per member with the feature `mutant` its library root (guard_errors), and per
    publishable crate its LICENSE, LICENSES/ and the UPSTREAM.toml files it ships, and per WHOLE crate all of its folder and what its links lead to. tools/test_publish.py plants its controls in a copy of
    this tree and asserts facts about it (which crates carry `test-support`, which features a manifest names), so
    tools/bar.sh runs it when a diff touches one of these paths (its `# bar-reads-from:` line)."""
    ws = Path(meta["workspace_root"])
    up = ws.parent
    out = {ws / "tools" / f for f in ("publish.py", "test_publish.py", "hygiene.py", "claim_ledger.py", "parked.py", "rust_items.py", "sync_tree.py", "affected.py")}
    out |= {ws / "Cargo.toml", ws / "README.md", ws / "LICENSE", ws / "LICENSES", ws / "rust-toolchain.toml",
            ws / "tools" / "lint-tools.env", ws / ".devcontainer" / "Dockerfile", up / "ci" / "verus-oracle" / "Dockerfile"}
    members = set(meta["workspace_members"])
    for p in (p for p in meta["packages"] if p["id"] in members):
        crate = Path(p["manifest_path"]).parent
        out |= {crate / "Cargo.toml", crate / "README.md"}
        if declares_planted(p) and (root := lib_root(p)):
            out.add(root)
        if publishable(p):
            out |= {crate / "LICENSE", crate / "LICENSES"} | set(packaged_upstreams(crate))
            if (r := readme_path(p)) is not None:
                out.add(r)
    whole = {Path(p["manifest_path"]).parent for p in meta["packages"] if p["id"] in members and p["name"] in WHOLE}
    out |= whole | {f.resolve() for crate in whole for f in linked_files(crate).values()}
    dirs = {ws / "LICENSES"} | whole | {Path(p["manifest_path"]).parent / "LICENSES" for p in meta["packages"]}
    return sorted(f"{os.path.relpath(f, up)}/" if f in dirs else os.path.relpath(f, up) for f in out)


def link(meta: dict) -> int:
    """Create each publishable crate's missing license files as relative symbolic links into coral/."""
    ws, made = Path(meta["workspace_root"]), 0
    members = set(meta["workspace_members"])
    for p in meta["packages"]:
        if p["id"] not in members or not publishable(p):
            continue
        d = Path(p["manifest_path"]).parent
        for rel, src in license_files(ws, d).items():
            dst = d / rel
            if not dst.exists() and not dst.is_symlink() and src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.symlink_to(os.path.relpath(src, dst.parent))
                made += 1
    return made


def linked_files(crate_dir: Path) -> dict[str, Path]:
    """What the crate reads through a link, by its path inside the crate: each linked file, and each file under a linked folder. A crate names a source
    that lives elsewhere this way (coral-server-command's premise rows), so the checkout and the archive are read at one path. A crate with `include` or `exclude`
    says itself what it ships, and has none here."""
    pkg = tomllib.loads((crate_dir / "Cargo.toml").read_text(encoding="utf-8")).get("package", {})
    if "include" in pkg or "exclude" in pkg:
        return {}
    out = {}
    for d, dirs, files in os.walk(crate_dir):
        dirs[:] = sorted(x for x in dirs if x != "target" and not (Path(d) / x / "Cargo.toml").is_file())
        for link in sorted(Path(d) / x for x in [*dirs, *files] if (Path(d) / x).is_symlink()):
            under = [f for f in link.rglob("*") if f.is_file()] if link.is_dir() else [link]
            out |= {f.relative_to(crate_dir).as_posix(): f for f in under}
    return out


def archive_errors(meta: dict, pub: list[str]) -> list[str]:
    """Every packaged .crate archive holds its license files with the expected bytes, the bytes of every file that the
    crate reads through a link (linked_files), a readme holding the toolchain block, and a manifest (`Cargo.toml`, and `Cargo.toml.orig` when packaged) that names no `test-support` feature."""
    ws, target = Path(meta["workspace_root"]), Path(meta["target_directory"])
    errs = []
    for p in sorted((p for p in meta["packages"] if p["name"] in pub), key=lambda p: p["name"]):
        base = f"{p['name']}-{p['version']}"
        path = target / "package" / f"{base}.crate"
        if not path.is_file():
            errs.append(f"{p['name']}: {path} was not packaged")
            continue
        with tarfile.open(path, "r:gz") as tar:
            names = set(tar.getnames())
            for rel, src in license_files(ws, Path(p["manifest_path"]).parent).items():
                member = f"{base}/{rel}"
                if member not in names:
                    errs.append(f"{p['name']}: the packaged {path.name} has no `{rel}`")
                    continue
                info = tar.getmember(member)
                fh = tar.extractfile(info) if info.isfile() else None
                if fh is None or fh.read() != src.read_bytes():
                    errs.append(f"{p['name']}: the packaged {path.name} has a `{rel}` that is not "
                                f"{src.relative_to(ws.parent)} (a link stored as a link?)")
            for rel, src in linked_files(Path(p["manifest_path"]).parent).items():
                info = tar.getmember(f"{base}/{rel}") if f"{base}/{rel}" in names else None
                fh = tar.extractfile(info) if info is not None and info.isfile() else None
                if fh is None or fh.read() != src.read_bytes():
                    errs.append(f"{p['name']}: the packaged {path.name} does not hold `{rel}` as {src.resolve().relative_to(ws)} "
                                "has it, which the crate reads through a link")
            readme = f"{base}/{Path(p['readme']).name}" if p.get("readme") else None
            fh = tar.extractfile(readme) if readme in names else None
            if fh is None or PINS_BEGIN not in fh.read().decode("utf-8", errors="replace"):
                errs.append(f"{p['name']}: the packaged {path.name} has no readme with the toolchain block")
            for rel in ("Cargo.toml", "Cargo.toml.orig"):
                fh = tar.extractfile(f"{base}/{rel}") if f"{base}/{rel}" in names else None
                try:
                    left = test_support_left(tomllib.loads(fh.read().decode("utf-8"))) if fh else []
                except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
                    left = [f"unreadable: {e}"]
                if left:
                    errs.append(f"{p['name']}: the packaged {path.name}'s `{rel}` names `test-support` "
                                f"({', '.join(left)}); a published crate never carries it")
    return errs


# The files rustdoc shares between crates in `<target>/doc`: each crate's rustdoc run reads all of them and rewrites them
# with its own entries added. Everything else at the top of doc/ is per crate (`<crate>/`, `src/<crate>/`) or a fixed
# asset (DOC_ASSETS); test_publish.py fails when a toolchain adds a top-level entry that is in neither list.
DOC_SHARED = ("search.index", "crates.js", "src-files.js", "trait.impl", "type.impl")
DOC_ASSETS = (".lock", "src", "static.files", "help.html", "settings.html")


def clear_doc_shared(target: Path) -> None:
    """Delete the cross-crate files of `<target>/doc` (DOC_SHARED) and nothing else: the per-crate pages stay, so cargo
    still treats an unchanged crate's docs as fresh."""
    for name in DOC_SHARED:
        f = target / "doc" / name
        if f.is_dir() and not f.is_symlink():
            shutil.rmtree(f)
        elif f.exists() or f.is_symlink():
            f.unlink()


def doc_command(ws: Path, pkgs: list[str] | None, environ=os.environ) -> list[str]:
    """The rustdoc command: `pkgs`, or (None) every workspace member except the parked crates (coral/parked.list,
    tools/parked.py; CORAL_PARKED=1 keeps them, as coral-main-quick's rustdoc job does)."""
    cmd = ["cargo", "doc", "--manifest-path", str(ws / "Cargo.toml"), "--no-deps", "--keep-going", "--quiet"]
    if pkgs is None:
        cmd += parked.cargo_workspace_args(ws, environ)
    for n in pkgs or []:
        cmd += ["-p", n]
    if (pkgs is None or "coral-std" in pkgs) and (ws / "std/Cargo.toml").is_file():  # its names stand behind features
        cmd += ["--features", "coral-std/full"]
    return cmd


def doc(ws: Path, pkgs: list[str] | None, target: Path, **run) -> subprocess.CompletedProcess:
    """`cargo doc --no-deps` of `pkgs` (None: every workspace member but the parked crates, doc_command) as docs.rs builds a crate (default features, no
    Verus), rustdoc warnings denied. `target`: cargo metadata's `target_directory` (it follows CARGO_TARGET_DIR).

    The cross-crate files (DOC_SHARED) are deleted first, so each crate rustdoc documents merges into an index that
    holds only this run's crates. Kept, every crate's rustdoc rereads and rewrites the index of every crate any earlier
    run documented. A CI runner's doc/ holds the whole workspace, which made rustdoc of 112 crates take 120 to 157 s
    instead of 47 to 73 s on the same warm target, and three times the CPU. Deleting them also drops a half-written
    `search.index` left by a doc build cut off mid-write (a CI timeout or cancel), which otherwise fails every later
    rustdoc run in that target ("failed to read column from disk"). An unchanged crate stays fresh (its pages are
    kept), so a rerun with no change takes about 2 s; its entries are missing from the index, which no gate reads."""
    clear_doc_shared(target)
    cmd = doc_command(ws, pkgs, run.get("env", os.environ))
    env = dict(run.pop("env", os.environ))
    env["RUSTDOCFLAGS"] = (env.get("RUSTDOCFLAGS", "") + " -D warnings").strip()
    t0 = time.monotonic()
    r = subprocess.run(cmd, env=env, **run)
    print(f"publish: cargo doc of {len(pkgs) if pkgs is not None else 'every'} member(s) took "
          f"{time.monotonic() - t0:.0f} s", flush=True)
    return r


def judged(errs: list[str], names: set[str], scope: set[str] | None) -> tuple[list[str], list[str]]:
    """(the findings that fail, the ones left to the whole-tree check). Each crate finding starts with `<crate>: `;
    with a scope, a finding fails only when its crate is in the scope, so a workspace-wide one (`pins: `,
    `workspace: `) or another crate's is left. No scope: every finding fails."""
    if scope is None:
        return errs, []
    own = [e for e in errs if e.split(":", 1)[0] in names and e.split(":", 1)[0] in scope]
    return own, [e for e in errs if e not in own]


@contextlib.contextmanager
def lockfile_aside(lock: Path):
    """Move the workspace's untracked Cargo.lock aside while `cargo package` runs, and put it back after.

    The lock is not committed (.gitignore), so it exists only where an earlier cargo run made it, never in a fresh CI
    checkout. Made by a build of the whole workspace (`--doc` runs first), it records every member's resolution, and
    `cargo package` then re-resolves the workspace against the stripped published manifests: a member that is not
    published but asks a published crate for `test-support` (a dev-dependency) fails it ("does not have that
    feature"), so `--package --doc` failed where `--package` alone passed. Without the lock, cargo resolves the
    packaged crates alone, as crates.io will."""
    aside = lock.with_name(lock.name + ".publish-aside")
    moved = lock.is_file()
    if moved:
        lock.replace(aside)
    try:
        yield
    finally:
        if moved:
            aside.replace(lock)
        elif lock.is_file():
            lock.unlink()  # cargo package wrote one; the tree had none before


def package(ws: Path, meta: dict, pub: list[str]) -> int:
    """`cargo package --no-verify` of the crates `pub`, then a look into each archive (archive_errors). The exit code."""
    cmd = ["cargo", "package", "--manifest-path", str(ws / "Cargo.toml"), "--no-verify", "--allow-dirty",
           "--quiet", "--target-dir", meta["target_directory"]]
    for n in pub:
        cmd += ["-p", n]
    injected, errs = injected_readmes(meta)
    for e in errs:
        print(f"publish: {e}")
    if errs:
        print("publish: refused: the toolchain block cannot be put in the published readmes; nothing packaged")
        return 1
    manifests = [Path(p["manifest_path"]) for p in meta["packages"] if p["name"] in pub]
    stripped = {m: without_test_support(m.read_text(encoding="utf-8")) for m in manifests}
    committed = {r: r.read_text(encoding="utf-8") for r in [*injected, *stripped]}
    lock = ws / "Cargo.lock"
    try:
        for r, text in [*injected.items(), *stripped.items()]:
            r.write_text(text, encoding="utf-8")
        with lockfile_aside(lock):
            res = subprocess.run(cmd)
    finally:
        for path, text in committed.items():
            path.write_text(text, encoding="utf-8")
    if res.returncode != 0:
        print("publish: cargo package failed")
        return 1
    errs = archive_errors(meta, pub)
    for e in errs:
        print(f"publish: {e}")
    if errs:
        print(f"publish: {len(errs)} archive finding(s)")
        return 1
    print(f"publish: cargo package --no-verify ok for {len(pub)} crates, each archive holds its license files and "
          "the toolchain block, and no manifest names `test-support`")
    return 0


def closure(meta: dict, names: list[str]) -> list[str]:
    """`names` and every workspace member that they build on, by normal and build dependencies."""
    by_name = {p["name"]: p for p in meta["packages"] if p["id"] in set(meta["workspace_members"])}
    unknown = sorted(set(names) - set(by_name))
    if unknown:
        raise SystemExit(f"publish: --stage-package names no workspace member: {' '.join(unknown)}")
    seen, todo = set(), list(names)
    while todo:
        n = todo.pop()
        if n not in seen:
            seen.add(n)
            todo += [d["name"] for d in by_name[n]["dependencies"] if d.get("kind") != "dev" and d["name"] in by_name]
    return sorted(seen)


def as_published(text: str) -> tuple[str, list[str]]:
    """A private crate's manifest text as one of a published crate, and the fields that it lacked for that: those that every crate has from the workspace,
    its readme and the docs.rs table. Not its description, which is its author's to write."""
    toml = tomllib.loads(text)
    lacks = [f for f in (*FIELDS, "readme") if f != "description" and f not in toml["package"]]
    lines = ["publish = true", *('readme = "README.md"' if f == "readme" else f"{f}.workspace = true" for f in lacks)]
    text = re.sub(r"(?m)^publish = false$", "\n".join(lines), text, count=1)
    if "docs" not in toml["package"].get("metadata", {}):
        lacks.append("the docs.rs table")
        text += "\n[package.metadata.docs.rs]\nall-features = false\n"
    return text, lacks


def stage(ws: Path, names: list[str], out: Path) -> int:
    """Make `out` what a user of the crates `names` gets from crates.io before anything is published: `out/crates`, a cargo directory source with the crates out of
    their archives (`names` and what they build on in this workspace) and every crate from outside; `out/config.toml`, which puts it in the place of
    crates.io; `out/archives`, the .crate files themselves; and `out/packages`, a line `<name> <version>` for each crate of this workspace. tools/external_build.sh --packaged builds against it.

    The crates are packaged in a copy of the workspace, which is deleted afterwards. Only there they say `publish = true`, and have the
    metadata of a published crate (as_published, --link, --pins): cargo packages crates that need each other only when they may be published. So the checkout does not change, and the
    crates join the crates.io set only by their own manifests (publish_freeze.py). The metadata check judges them as published ones."""
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"publish: --stage {out}: not an empty folder")
    copy, crates, root = out / "checkout", out / "crates", out / "Cargo.toml"
    sync_tree(ws, copy, frozenset({"target", ".git"}))
    crates.mkdir()
    staged = closure(metadata(copy), names)
    for p in metadata(copy)["packages"]:
        if p["name"] in staged:
            man = Path(p["manifest_path"])
            text, lacks = as_published(man.read_text(encoding="utf-8"))
            man.write_text(text, encoding="utf-8")
            if lacks:
                print(f"publish: note: {p['name']}: before it is published its own manifest needs {', '.join(lacks)}; filled in here")
    meta = metadata(copy)
    meta["target_directory"] = str(out / "target")
    link(meta)
    write_pins(meta)
    errs, pub = check(meta)
    errs = judged(errs, {p["name"] for p in meta["packages"]}, set(staged))[0]
    errs += [f"{n}: its manifest does not say `publish = false` on a line of its own" for n in staged if n not in pub]
    for e in errs:
        print(f"publish: {e}")
    if errs or package(copy, meta, staged) != 0:
        print(f"publish: nothing staged ({len(errs)} metadata finding(s))")
        return 1
    versions = {p["name"]: p["version"] for p in meta["packages"] if p["name"] in staged}
    for n, v in versions.items():
        archive = out / "target" / "package" / f"{n}-{v}.crate"
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(crates, filter="data")
        (crates / f"{n}-{v}" / ".cargo-checksum.json").write_text(
            json.dumps({"files": {}, "package": hashlib.sha256(archive.read_bytes()).hexdigest()}), encoding="utf-8")
    # The crates from outside, as the archives' own manifests ask for them: cargo resolves a workspace of the archives alone.
    root.write_text(
        '[workspace]\nresolver = "2"\nmembers = [' + ", ".join(f'"crates/{n}-{v}"' for n, v in versions.items()) + "]\n\n[patch.crates-io]\n"
        + "".join(f'{n} = {{ path = "crates/{n}-{v}" }}\n' for n, v in versions.items()), encoding="utf-8")
    if (ws / "Cargo.lock").is_file():
        shutil.copy(ws / "Cargo.lock", out / "Cargo.lock")
    got = subprocess.run(["cargo", "vendor", "--quiet", "--versioned-dirs", "--no-delete", "--manifest-path", str(root), str(crates)], stdout=subprocess.DEVNULL)
    if got.returncode != 0:
        print("publish: cargo vendor of the crates from outside failed")
        return 1
    (out / "archives").mkdir()
    for n, v in versions.items():
        (out / f"target/package/{n}-{v}.crate").replace(out / f"archives/{n}-{v}.crate")
    for d in (copy, out / "target"):
        shutil.rmtree(d)
    root.unlink()
    (out / "Cargo.lock").unlink()
    (out / "packages").write_text("".join(f"{n} {v}\n" for n, v in versions.items()), encoding="utf-8")
    (out / "config.toml").write_text(f'[source.crates-io]\nreplace-with = "staged"\n\n[source.staged]\ndirectory = "{crates}"\n\n'
                                     "[net]\noffline = true\n", encoding="utf-8")
    print(f"publish: staged {len(staged)} crate(s) from their archives in {out}: {' '.join(staged)}")
    return 0


def gpu_coverage(ws: Path) -> tuple[int, list[str]]:
    """What the comparisons on each GPU cover of the workspace `ws` (replay_sources.py), for whoever uploads its archives: 0 and the lines, or 1 where the record cannot be read.
    A missing or old comparison is told and refuses nothing. A workspace that is not Coral's has no such record."""
    if not (ws / "tools/replay_sources.py").is_file():
        return 0, []
    import replay_sources  # noqa: PLC0415  (here: a copy of this file that packages nothing has no other file of it)
    try:
        return 0, [f"publish: GPU comparison, no check: {x}" for x in replay_sources.coverage(ws.parent)]
    except replay_sources.Unreadable as e:
        return 1, [f"publish: what the GPUs compared cannot be read:\n{e}"]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workspace", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--package", action="store_true", help="also run cargo package --no-verify on the set")
    ap.add_argument("--link", action="store_true", help="first create the missing license links")
    ap.add_argument("--pins", action="store_true", help="first put the toolchain marker in the published readmes")
    ap.add_argument("--fill", action="store_true", help="first put the generated tables in a tree of coral/ alone")
    ap.add_argument("--doc", action="store_true", help="also cargo doc every workspace member, rustdoc warnings denied")
    ap.add_argument("--doc-package", action="append", default=[], metavar="NAME",
                    help="like --doc, for only this workspace member (repeatable)")
    ap.add_argument("--findings-for", metavar="'NAME ..'",
                    help="fail only on these crates' metadata findings (space-separated; empty: none)")
    ap.add_argument("--no-metadata", action="store_true",
                    help="skip the metadata check (with --doc or --doc-package: lint.sh's meta gate ran it)")
    ap.add_argument("--stage", type=Path, metavar="DIR", help="put the archives of --stage-package in place of crates.io in this empty folder")
    ap.add_argument("--stage-package", action="append", default=[], metavar="NAME", help="a workspace member for --stage (repeatable; default: the STANDALONE crates)")
    ap.add_argument("--standalone", action="append", default=[], metavar="NAME",
                    help="for a workspace that is not Coral's: its members that have to work from their archive alone (repeatable; default: Coral's own, STANDALONE and WHOLE). "
                         "Their manifests are asked, not their sources: a file outside the crate that a source reads is found by `cargo package`, which builds the archive, "
                         "and one that a test reads by `cargo test` in the unpacked archive")
    ap.add_argument("--inputs", action="store_true",
                    help="print the paths whose edit can change the metadata check (inputs()) and exit")
    a = ap.parse_args(argv)
    if a.inputs:
        print("\n".join(inputs(metadata(Path(a.workspace).resolve()))))
        return 0
    if a.no_metadata and (not (a.doc or a.doc_package) or a.findings_for is not None or a.package):
        ap.error("--no-metadata goes with --doc or --doc-package only")
    if a.stage_package and a.stage is None:
        ap.error("--stage-package goes with --stage")
    ws = Path(a.workspace).resolve()
    if a.stage is not None:
        a.stage.mkdir(parents=True, exist_ok=True)
        return stage(ws, a.stage_package or list(STANDALONE), a.stage.resolve())
    meta = metadata(ws)
    if a.link:
        print(f"publish: created {link(meta)} license link(s)")
    if a.pins:
        print(f"publish: wrote the toolchain marker in {write_pins(meta)} readme(s)")
    if a.fill:
        print(f"publish: {len(fill(ws))} files hold their generated tables")
    if a.no_metadata:
        print("publish: metadata check not run here (lint.sh's meta gate ran it)")
    else:
        if not (docker := ws.parent / "ci" / "verus-oracle" / "Dockerfile").is_file():
            print(f"publish: NOT ASKED: whether the CI image of llm-eq has this Verus release and checksum ({docker} is not there: a tree of coral/ alone)")
        errs, pub = check(meta, tuple(a.standalone))
        if gone := [f for f in FACADES if not a.standalone and f not in {p["name"] for p in meta["packages"]}]:
            print(f"publish: no workspace member, so what it needs was not looked at: {', '.join(gone)}")
        scope = None if a.findings_for is None else set(a.findings_for.split())
        errs, left = judged(errs, {p["name"] for p in meta["packages"]}, scope)
        for e in errs:
            print(f"publish: {e}")
        if left:
            owners = sorted({e.split(":", 1)[0] for e in left})
            print(f"publish: {len(left)} finding(s) outside the checked crates, not judged here (coral-main-quick "
                  f"checks every crate on main): {' '.join(owners)}")
        if errs:
            what = f"the checked crates ({' '.join(sorted(scope))})" if scope is not None else f"{len(pub)} publishable crates"
            print(f"publish: {len(errs)} finding(s) in {what}")
            return 1
        if scope is not None:
            print(f"publish: metadata ok for the checked crates: {' '.join(sorted(scope)) or '(none)'}")
        else:
            print(f"publish: {len(pub)} publishable crates, metadata and dependencies ok")
    if a.doc:
        if doc(ws, None, Path(meta["target_directory"])).returncode != 0:
            print("publish: cargo doc --workspace failed (rustdoc warnings are errors; see above)")
            return 1
        print(f"publish: cargo doc ok for all {len(meta['packages'])} workspace members, no rustdoc warnings")
    elif a.doc_package:
        names = {p["name"] for p in meta["packages"]}
        unknown = sorted(set(a.doc_package) - names)
        if unknown:
            print(f"publish: --doc-package names no workspace member: {' '.join(unknown)}")
            return 1
        if doc(ws, a.doc_package, Path(meta["target_directory"])).returncode != 0:
            print(f"publish: cargo doc of {' '.join(a.doc_package)} failed (rustdoc warnings are errors; see above)")
            return 1
        print(f"publish: cargo doc ok for {' '.join(a.doc_package)}, no rustdoc warnings")
    if a.package:
        rc = package(ws, meta, pub)
        unread, lines = gpu_coverage(ws)
        print("\n".join(lines))
        return rc or unread
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
