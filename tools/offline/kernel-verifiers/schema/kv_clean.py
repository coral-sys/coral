"""The clean engine's deployed rows for `kv_schema.py record` and `kv_schema.py receipt-table` (`--deployed DIR`).

The deployed rows are the clean boot's generated key directory (`std/kernels/receipts/receipt_keys.d/`, one file
`<target-slug>-<family>.txt` per target and family, written by the clean receipt runner's `receipt_key_line`): one
line `<target> <entry> <key_hex>` per row, where key_hex is the
lowercase hex of the row's key (the seven RECEIPT_KEY fields, and RECEIPT_KEY_DECL's when keyed) as canonical JSON, and its SHA-256 is the key digest boot
looks a receipt up by. No contracts.json row and no `kv-export deployed` report is read for a clean row: the line
carries the whole key.

The runner, its exporter and boot are not on `main` (the tag archive/pre-v11-cutover has them). Every checked-in line
holds a typed key, read by the "typed keys" section below, and nothing on `main` writes these files.

- `record_clean`: each RESULT line of a run log is matched to the deployed line whose key bytes equal the canonical
  JSON of the line's key, byte for byte. A line with no deployed line for its entry, or whose key differs from the
  deployed key in any field, is refused by name (the differing fields), and nothing is written for it. The receipt is
  sealed (result_receipt, with the log's SHA-256) into `<root>/evidence/clean/<target>/<entry>.litmus`, `:` in the
  target written as `-` (`<entry>@<group>.litmus` for a member line of an entry in several launch groups,
  `<entry>~<order>.litmus` for a judging line of an entry with several member orders, clean_receipt_path).
- `receipt_table_clean`: the compiled receipt table's entries `(key_sha256, receipt_sha256, log_sha256,
  statement_sha256)`, one per deployed line whose sealed receipt backs it (clean_receipt_gaps empty). The statement is boot's `coral-receipt 1` form for a row with no launch group and
  no vendor library (`coral_boot::receipt::key_evidence`'s form).

Launch groups: one call of several launches on shared scratch is deployed as one line per launch. The group's line (an
ordinary entry, its key judging the call's outputs) is backed by its own receipt like any line. A member's line (key
output_match_summary {"mode": "member", "group": <group entry>}, no relations) is backed when its receipt passes every
obligation but rho_ok, which must be `not_applicable` (a member judges no output), passes every admissible arm, and
its group's line on the same target is backed: the group judges the call's outputs, so a member is only as good as its
group. A RESULT line carrying `member_rho` (a group's own receipt with per-member verdicts) is still refused.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

import kv_schema as kv

HEX40 = re.compile(r"[0-9a-f]{40}")


def run_errors(r: dict) -> list[str]:
    """Why receipt `r` does not name the run that made it: `measured.run` must carry the runner's tool commit (40
    lowercase hex; an empty or unset one is refused: the receipt could not be traced to the code that judged it) and
    the runner binary's SHA-256."""
    run = r.get("measured", {}).get("run") if isinstance(r.get("measured"), dict) else None
    if not isinstance(run, dict):
        return ["the receipt records no measured.run (tool commit, runner binary)"]
    errs = []
    if not (isinstance(run.get("tool_commit"), str) and HEX40.fullmatch(run["tool_commit"])):
        errs.append(f"measured.run.tool_commit {run.get('tool_commit')!r} is not a 40-hex commit (an unset tool commit "
                    "is refused)")
    if not (isinstance(run.get("runner_sha256"), str) and kv.HEX64.fullmatch(run["runner_sha256"])):
        errs.append(f"measured.run.runner_sha256 {run.get('runner_sha256')!r} is not 64 lowercase hex digits")
    return errs


@dataclass(frozen=True)
class CleanRow:
    """One deployed line: its target and entry, its key (parsed), the key's canonical JSON bytes and their SHA-256.
    `split`: the line's entry has lines in more than one launch group on its target (set by clean_rows), so a member
    line's receipt path names its group (clean_receipt_path). `variant`: the line's (target, entry, group) has lines
    with several member orders (a MoE sum's judging line per call variant), so its receipt path names its order (the
    first 12 hex digits of the SHA-256 of its group_members as compact JSON; set by clean_rows); empty otherwise."""
    target: str
    entry: str
    key: dict
    key_bytes: bytes
    key_sha256: str
    split: bool = False
    variant: str = ""
    typed: bool = False

    @property
    def members(self) -> str:
        """The member order a judging line's key records (group_members as compact JSON), empty for a key with none:
        a group's judging entry has one line per order it runs (boot follows one backed judging line's order per
        run: the discharge's member binding, discharge::key_bind)."""
        if self.typed:
            return ""  # a typed key names its whole ordered run in `members`; its receipts are keyed by the key itself
        gm = self.key.get(kv.RECEIPT_KEY_GROUP_MEMBERS)
        return "" if gm is None else json.dumps(gm, separators=(",", ":"), ensure_ascii=True)

    @property
    def group(self) -> str:
        """The launch group the line's key is a member of (output_match_summary.group), empty for a non-member line:
        the same reading as the clean receipt runner's `key_group` and boot's member binding (the judging key's `members`).
        A typed key is a judging key (its `group` is null: boot reads a member key not at all)."""
        if self.typed:
            return ""
        return kv.key_group(self.key)


# The typed receipt key (`coral_receipt_key::ReceiptKey`, written by the clean receipt runner through
# its codec; every deployed key): exactly these fields.
TYPED_KEY = ("cases", "code_sha256", "decl_digest", "entry", "group", "judged", "launch", "members", "ops", "symbol",
             "target", "version", "view_digest")


def typed_row(n: int, target: str, entry: str, key: dict, b: bytes) -> CleanRow:
    """Deployed line `n` holding a typed key `key` (bytes `b`). Raises ValueError naming the line: a field of the wrong
    type (version an integer; entry, symbol and target strings; code_sha256, decl_digest and view_digest 64 lowercase hex;
    cases a non-empty list; members a non-empty list; launch and judged objects; ops a list; group null or an object), a
    key that is not canonical JSON, or a key naming another entry or target than its line. The key-table generator decodes the
    same bytes with the one reader of keys, which also validates the key's members and cases."""
    def bad(why: str) -> ValueError:
        return ValueError(f"line {n} ({entry}): typed key: {why}")
    if not isinstance(key["version"], int) or isinstance(key["version"], bool):
        raise bad("version is not an integer")
    for f in ("entry", "symbol", "target"):
        if not isinstance(key[f], str) or not key[f]:
            raise bad(f"{f} is not a non-empty string")
    for f in ("code_sha256", "decl_digest", "view_digest"):
        if not isinstance(key[f], str) or not kv.HEX64.fullmatch(key[f]):
            raise bad(f"{f} is not 64 lowercase hex digits")
    for f in ("cases", "members"):
        if not isinstance(key[f], list) or not key[f]:
            raise bad(f"{f} is not a non-empty list")
    for f in ("launch", "judged"):
        if not isinstance(key[f], dict):
            raise bad(f"{f} is not an object")
    if not isinstance(key["ops"], list):
        raise bad("ops is not a list")
    if key["group"] is not None and not isinstance(key["group"], dict):
        raise bad("group is neither null nor an object")
    if kv.canonical(key) != b:
        raise bad("not canonical JSON (sorted keys, no spaces, ASCII)")
    if key["entry"] != entry or key["target"] != target:
        raise bad(f"names entry {key['entry']!r} and target {key['target']!r}")
    return CleanRow(target, entry, key, b, hashlib.sha256(b).hexdigest(), typed=True)


def parse_line(n: int, line: str) -> CleanRow:
    """Deployed line `n`. Raises ValueError naming the line: not three words, key_hex not hex of canonical JSON, a key
    that is not exactly the seven RECEIPT_KEY fields with or without all of RECEIPT_KEY_DECL (and with those, with or
    without RECEIPT_KEY_VIEW), with or without a well-formed group_members (kv.group_members_errors), a grid rule boot cannot read (kv.grid_rule_errors: boot would drop the line as malformed),
    or a key naming another entry or target than its line."""
    words = line.split()
    if len(words) != 3:
        raise ValueError(f"line {n}: not `<target> <entry> <key_hex>`")
    target, entry, hx = words
    try:
        b = bytes.fromhex(hx)
        key = json.loads(b.decode("utf-8"))
    except ValueError as e:
        raise ValueError(f"line {n} ({entry}): key_hex is not hex of a JSON key ({e})") from None
    if isinstance(key, dict) and set(key) == set(TYPED_KEY):
        return typed_row(n, target, entry, key, b)
    keyed = set(kv.RECEIPT_KEY + kv.RECEIPT_KEY_DECL)
    fields = set(key) - {kv.RECEIPT_KEY_GROUP_MEMBERS} if isinstance(key, dict) else None
    if fields not in (set(kv.RECEIPT_KEY), keyed, keyed | {kv.RECEIPT_KEY_VIEW}):
        raise ValueError(f"line {n} ({entry}): the key is not exactly the fields {', '.join(kv.RECEIPT_KEY)}, with or "
                         f"without {', '.join(kv.RECEIPT_KEY_DECL)} (and then with or without {kv.RECEIPT_KEY_VIEW}), "
                         f"with or without {kv.RECEIPT_KEY_GROUP_MEMBERS}")
    if kv.group_members_errors(key):
        raise ValueError(f"line {n} ({entry}): {'; '.join(kv.group_members_errors(key))}")
    if kv.key_decl_errors(key):
        raise ValueError(f"line {n} ({entry}): {'; '.join(kv.key_decl_errors(key))}")
    if kv.grid_rule_errors(key):
        raise ValueError(f"line {n} ({target} {entry}): {'; '.join(kv.grid_rule_errors(key))}")
    if kv.canonical(key) != b:
        raise ValueError(f"line {n} ({entry}): the key is not canonical JSON (sorted keys, no spaces, ASCII)")
    if key["entry"] != entry or key["target"] != target:
        raise ValueError(f"line {n} ({entry}): the key names entry {key['entry']!r} and target {key['target']!r}")
    return CleanRow(target, entry, key, b, hashlib.sha256(b).hexdigest())


# A library pick's entry: `lt_<family>_m<rows>_<library digest prefix>`.
_PICK = re.compile(r"^(lt_.+)_m[0-9]+_[0-9a-f]{8}$")


def family_of(entry: str) -> str:
    """The clean receipt runner's family name of row `entry`: a library pick's family (its entry without
    `_m<rows>_<library>`), else the entry itself (each kernel row is its own family)."""
    m = _PICK.match(entry)
    return m.group(1) if m else entry


def key_file_name(target: str, entry: str) -> str:
    """The key file of row (`target`, `entry`) in the key directory: `<target, : as ->-<family>.txt`."""
    return f"{target.replace(':', '-')}-{family_of(entry)}.txt"


def clean_rows(path: Path) -> list[CleanRow]:
    """The deployed lines of key directory `path` (every `*.txt` in sorted file-name order; its README.md skipped) or of one key file `path`
    (blank lines and `#` comments skipped). Raises ValueError: a missing path; in a directory, a file that is not
    `*.txt`, a file with no key line, or a line in a file not named for its target and family (key_file_name); a
    malformed line (parse_line); one (target, entry, group) on two lines (an entry may have one line per launch group
    it belongs to, CleanRow.group, as boot keeps one row per key line and matches a launch by entry and group); or two
    lines with one key digest."""
    if path.is_dir():
        # The directory's README.md is its one file that is not a key file (the key-table generator skips it too).
        files = sorted((f for f in path.iterdir() if f.name != "README.md"), key=lambda f: f.name)
        for f in files:
            if f.suffix != ".txt" or not f.is_file():
                raise ValueError(f"{f}: the key directory holds only `<target-slug>-<family>.txt` key files")
    elif path.is_file():
        files = [path]
    else:
        raise ValueError(f"{path}: the clean deployed rows (receipt_keys.d) are missing")
    rows: list[CleanRow] = []
    seen: dict[str, str] = {}
    seen_row: dict[tuple[str, str, str, str], str] = {}
    for f in files:
        mine = 0
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            at = f"{f.name}:{n}"
            row = parse_line(n, line)
            if path.is_dir() and key_file_name(row.target, row.entry) != f.name:
                raise ValueError(f"{at} ({row.entry}): belongs in {key_file_name(row.target, row.entry)}")
            slot = (row.target, row.entry, row.group, row.members)
            if slot in seen_row:
                again = (f" in group {row.group}" if row.group else "") + \
                    (f" with members {row.members}" if row.members else "")
                raise ValueError(f"{at} ({row.entry}): {row.target} {row.entry} is keyed again{again} (first at "
                                 f"{seen_row[slot]})")
            if row.key_sha256 in seen:
                raise ValueError(f"{at} ({row.entry}): the same key as {seen[row.key_sha256]}")
            seen_row[slot] = at
            seen[row.key_sha256] = at
            rows.append(row)
            mine += 1
        if path.is_dir() and mine == 0:
            raise ValueError(f"{f}: a key file with no key line")
    groups: dict[tuple[str, str], int] = {}
    orders: dict[tuple[str, str, str], int] = {}
    for row in rows:
        groups[(row.target, row.entry)] = groups.get((row.target, row.entry), 0) + 1
        orders[(row.target, row.entry, row.group)] = orders.get((row.target, row.entry, row.group), 0) + 1

    def variant(row: CleanRow) -> str:
        if orders[(row.target, row.entry, row.group)] < 2:
            return ""
        return hashlib.sha256(row.members.encode()).hexdigest()[:12]
    return [replace(row, split=groups[(row.target, row.entry)] > 1, variant=variant(row)) for row in rows]


def clean_receipt_path(root: Path, row: CleanRow) -> Path:
    """Where deployed line `row`'s sealed receipt lives: `<root>/evidence/clean/<target, : as ->/<entry>.litmus`, or
    `<entry>@<group>.litmus` for a member line whose entry has lines in more than one launch group (CleanRow.split),
    then `~<order>` for a line whose (entry, group) has lines with several member orders (CleanRow.variant). An entry
    with one line keeps the plain name, as does an entry's non-member line, so no receipt moves until its entry gains
    a second group or member order."""
    name = f"{row.entry}@{row.group}" if row.split and row.group else row.entry
    name += f"~{row.variant}" if row.variant else ""
    return root / "evidence" / "clean" / row.target.replace(":", "-") / f"{name}.litmus"


def clean_row_for(rows: list[CleanRow], r: dict) -> tuple[CleanRow | None, str]:
    """The deployed line receipt `r` backs: the one whose key bytes are the canonical JSON of `r`'s key. Else None and
    why: no deployed line has `r`'s entry, or each line of its entry differs in the named fields."""
    want = kv.canonical(r["key"])
    for row in rows:
        if row.key_bytes == want:
            return row, ""
    same = [row for row in rows if row.entry == r.get("entry")]
    if not same:
        return None, f"no deployed line for entry {r.get('entry')}"
    diffs = "; ".join(f"{row.target} {row.entry} differs in "
                      + ", ".join(f for f in kv.RECEIPT_KEY_ALL if r["key"].get(f) != row.key.get(f)) for row in same)
    return None, f"the key is no deployed line's ({diffs})"


def record_clean(rows: list[CleanRow], lines: list[str], root: Path, *, log_sha256: str) -> tuple[list[str], list[str]]:
    """Record every RESULT line of `lines` against the deployed lines `rows` (clean_row_for); returns (recorded rows,
    refusals). A planted line records only into a scratch root, never the repository's evidence (kv_schema.ROOT). The
    lines of one row merge into one receipt (kv_schema.RowLines.settle: any failing line fails the row)."""
    done: list[str] = []
    refused: list[str] = []
    targets: dict[Path, kv.RowLines] = {}
    for n, line in enumerate(lines, 1):
        line = line.rstrip("\n")
        if not line.startswith(kv.RESULT_PREFIX):
            continue
        plant = kv.planted_line(line)
        if plant is not None and root.resolve() == kv.ROOT.resolve():
            refused.append(f"line {n}: a planted RESULT line (plant {plant!r}) never records into the repository's "
                           "evidence; record it into a scratch --root")
            continue
        if '"member_rho"' in line:
            refused.append(f"line {n}: a launch group's own line with per-member verdicts (member_rho); a clean "
                           "group's members are backed by their own lines, through the group's line")
            continue
        try:
            r, _ = kv.result_receipt(line, log_sha256)
        except ValueError as e:
            refused.append(f"line {n}: {e}")
            continue
        errs = kv.receipt_errors(r) or run_errors(r)
        if errs:
            refused.append(f"line {n} ({r.get('entry')}): " + "; ".join(errs))
            continue
        row, why = clean_row_for(rows, r)
        if row is None:
            refused.append(f"line {n} ({r['entry']}): {why}")
            continue
        label = f"{row.target} {row.entry}"
        why = targets.setdefault(clean_receipt_path(root, row), kv.RowLines({}, label)).add(n, r, line)
        if why:
            refused.append(why)
    kv.record_rows(targets, done, refused)
    return done, refused


def clean_receipt_gaps(r, row: CleanRow) -> list[str]:
    """Every reason sealed receipt `r` does not back deployed line `row` (empty: backed): a malformed or unsealed
    receipt (receipt_errors), no tool commit or runner digest (run_errors), a planted run, a key other than the deployed key byte for byte, the `cpu-reference`
    runner, an obligation (or, with PDL enabled, an early-start check) not `pass` (a launch-group member's rho_ok is
    `not_applicable` instead, which receipt_errors requires: its group judges its outputs), or a required numeric
    plant not refused (numeric_control_gaps), or an admissible arm (controls, locality_ok, nonfinite_ok) not `pass` or
    an uncovered-operand list missing or non-empty (kv_schema.admissible_arm_gaps; unconditional: no row class, family or
    runner is exempt). The relation each output is judged by is the key's own (rel_spec_runtime_encoding,
    fixed by the key digest, decided by the clean judge from the declaration). Whether a member's group line is
    backed is clean_backing's check, not this one's."""
    errs = kv.receipt_errors(r) or run_errors(r)
    if errs:
        return errs
    if kv.planted_receipt_error(r):
        errs.append(kv.planted_receipt_error(r))
    if kv.canonical(r["key"]) != row.key_bytes:
        errs.append("the receipt's key is not the deployed key byte for byte")
    if r["runner"] == kv.LITMUS_CPU_RUNNER:
        errs.append(f"the `{kv.LITMUS_CPU_RUNNER}` litmus runner never runs the binary, so it cannot pass a kernel")
    obs = r["obligations"]
    member = kv.is_member_key(r["key"])
    errs += [f"{ob} is `{obs[ob]['status']}`, not `pass`" for ob in kv.OBLIGATIONS if obs[ob]["status"] != "pass"
             and not (member and ob == "rho_ok" and obs[ob]["status"] == "not_applicable")]
    if kv.pdl_enabled(row.key):
        errs += [f"PDL early-start check {c} is `{r['pdl'][c]['status']}`, not `pass`" for c in kv.PDL_CHECKS
                 if r["pdl"][c]["status"] != "pass"]
    return errs + kv.numeric_control_gaps(r) + kv.admissible_arm_gaps(r)


def clean_backing(rows: list[CleanRow], root: Path) -> dict[str, tuple[dict, list[str]]]:
    """Each deployed line of `rows` that has a sealed receipt, by key digest: its receipt and every reason it does not
    back the line (empty: backed). The reasons: clean_receipt_gaps, a receipt or log digest that is not 64 lowercase
    hex, and for a launch-group member's line, a group (the key's output_match_summary.group) with no deployed line
    on the member's target, or whose line is not backed (a member line never backs another member), or whose backed
    lines record member orders (group_members) none of which lists the member. A line with no receipt is absent."""
    out: dict[str, tuple[dict, list[str]]] = {}
    typed = typed_records(root)[0] if any(row.typed for row in rows) else {}
    for row in rows:
        if row.typed:
            b = typed_backing(row, typed.get(row.entry, []))
            if b is not None:
                out[row.key_sha256] = b
            continue
        path = clean_receipt_path(root, row)
        if not path.is_file():
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        gaps = clean_receipt_gaps(r, row)
        if not gaps and not all(isinstance(r.get(x), str) and kv.HEX64.fullmatch(r[x])
                                for x in ("receipt_sha256", "log_sha256")):
            gaps = ["receipt_sha256 or log_sha256 is not 64 lowercase hex digits"]
        out[row.key_sha256] = (r, gaps)
    judging = [row for row in rows if row.key_sha256 in out and not out[row.key_sha256][1]
               and not kv.is_member_key(row.key)]
    backed = {(row.target, row.entry) for row in judging}
    # The member orders the group's backed judging lines record (group_members): a member is backed only through a
    # line whose order lists it. A group none of whose backed lines records an order is checked by membership alone
    # for a group none of whose lines was keyed with its order.
    orders: dict[tuple[str, str], list[list[str]]] = {}
    for row in judging:
        if isinstance(row.key.get(kv.RECEIPT_KEY_GROUP_MEMBERS), list):
            orders.setdefault((row.target, row.entry), []).append(row.key[kv.RECEIPT_KEY_GROUP_MEMBERS])
    for row in rows:
        if row.key_sha256 not in out or out[row.key_sha256][1] or not kv.is_member_key(row.key):
            continue
        group = row.key["output_match_summary"]["group"]
        listed = orders.get((row.target, group))
        if (row.target, group) in backed and (listed is None or any(row.entry in o for o in listed)):
            continue
        if (row.target, group) in backed:
            why = f"member of group {group}, whose backed member order(s) do not list it"
        elif any(x.target == row.target and x.entry == group for x in rows):
            why = f"member of group {group}, whose line is not backed"
        else:
            why = f"member of group {group}, which has no deployed line"
        out[row.key_sha256] = (out[row.key_sha256][0], [why])
    return out


# The deployed receipt-key census's inputs (relative to the coral workspace): the key rows (DEPLOYED_KEYS below), the CPU
# reference device's rows (one manifest per entry) and the refused paper deployments' pending keys, a recorded list beside
# the keys (no code of the tree regenerates it). This census alone makes a sealed receipt stale rather than refused.
CPU_MANIFESTS = Path("std/kernels/cpu-ref/kernels/ref/manifests")
REFUSED_KEYS = Path("std/kernels/receipts/refused_deployment_keys.txt")
CPU_TARGET = "cpu:ref:1"


def _workspace_path(root: Path, rel: Path) -> Path:
    """`rel` of the coral workspace `root` (the kernel-verifiers directory) belongs to, else of this tool's own
    workspace (a test's temporary copy of the receipts alone). Refused (FileNotFoundError) when neither has it: a
    missing census input is never read as no deployed pair."""
    for ws in (root.parent.parent.parent, Path(__file__).resolve().parents[4]):
        if (ws / rel).exists():
            return ws / rel
    raise FileNotFoundError(f"{rel}: in neither the workspace of {root} nor this tool's")


def _lines(text: str) -> list[str]:
    """The non-blank, non-comment lines of `text`, stripped."""
    return [x.strip() for x in text.splitlines() if x.strip() and not x.startswith("#")]


def deployed_pairs(key_lines: list[str], cpu_manifests: list[str], refused_keys: str) -> set[tuple[str, str]]:
    """**The deployed receipt-key census** from its inputs: each key row's `<target> <entry>` (`<target> <entry>
    <hex>` lines), each `<entry>.manifest` of the CPU device under cpu:ref:1, and each refused deployment's pending
    `<target> <entry>`. A key line of another shape is refused
    (ValueError), so a changed key format cannot be read as no pair."""
    out: set[tuple[str, str]] = set()
    for line in _lines("\n".join(key_lines)):
        w = line.split()
        if len(w) != 3:
            raise ValueError(f"receipt key line: not `<target> <entry> <hex>`: {line[:80]!r}")
        out.add((w[0], w[1]))
    out |= {(CPU_TARGET, n[: -len(".manifest")]) for n in cpu_manifests if n.endswith(".manifest")}
    for line in _lines(refused_keys):
        t, _, e = line.partition(" ")
        out.add((t, e.strip()))
    return out


def _dir_lines(d: Path) -> list[str]:
    """Every line of every `*.txt` file of directory `d`, files in name order."""
    return [ln for f in sorted(d.glob("*.txt")) for ln in f.read_text(encoding="utf-8").splitlines()]


def stale_pairs(root: Path) -> set[tuple[str, str]]:
    """**The (target, entry) pairs whose sealed receipt is stale, not refused, while it backs no deployed line**:
    a pair of the deployed receipt-key census (deployed_pairs: a kernel some strict deployment launches or a refused
    deployment's pending key). Backing no deployed line, such a pair has no key row, so boot refuses its kernel NoKey;
    its receipt is kept and counted stale, never an error, until a new key is resealed. Any other receipt that backs
    no line is an error (delete it or re-record it)."""
    keys = _dir_lines(_workspace_path(root, DEPLOYED_KEYS))
    manifests = sorted(p.name for p in _workspace_path(root, CPU_MANIFESTS).iterdir())
    refused = _workspace_path(root, REFUSED_KEYS).read_text(encoding="utf-8")
    return deployed_pairs(keys, manifests, refused)


def _receipt_pair(base: Path, p: Path, r: dict) -> tuple[str, str]:
    """The (target, entry) a sealed receipt at `p` under `base` names: its directory's target and its entry."""
    slug = p.relative_to(base).parts[0]
    target = next((t for t in BACKEND_OF_TARGET if t.replace(":", "-") == slug), slug)
    return target, str(r.get("entry", p.stem))


def stale_receipts(rows: list[CleanRow], root: Path) -> dict[str, int]:
    """The stale sealed receipts under `root`'s evidence/clean/ (stale_pairs, backing no deployed line): target ->
    count."""
    base = root / "evidence" / "clean"
    pairs = stale_pairs(root)
    out: dict[str, int] = {}
    for p in sorted(base.rglob("*.litmus")) if base.is_dir() else []:
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(r, dict) or clean_row_for(rows, r)[0] is not None:
            continue
        t, e = _receipt_pair(base, p, r)
        if (t, e) in pairs:
            out[t] = out.get(t, 0) + 1
    return out


def clean_check(rows: list[CleanRow], root: Path, production: bool) -> list[str]:
    """Why the sealed clean receipts under `root` are not the evidence of the deployed lines `rows` (empty: they are):
    every receipt under evidence/clean/ reads, is well formed and sealed
    (receipt_errors), and is the receipt of a deployed line at that line's own path (clean_row_for, clean_receipt_path), or a stale receipt (stale_pairs), so no
    orphaned or misplaced receipt sits in the tree. With `production`, every deployed line is also backed (clean_backing: a sealed receipt with no gap, a
    launch-group member through its backed group's line)."""
    errs: list[str] = []
    base = root / "evidence" / "clean"
    pairs = stale_pairs(root)
    for p in sorted(base.rglob("*.litmus")) if base.is_dir() else []:
        rel = p.relative_to(root).as_posix()
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            errs.append(f"{rel}: unreadable ({e})")
            continue
        bad = kv.receipt_errors(r) if isinstance(r, dict) else ["not a JSON object"]
        if bad:
            errs.append(f"{rel}: " + "; ".join(bad))
            continue
        row, why = clean_row_for(rows, r)
        if row is None and _receipt_pair(base, p, r) in pairs:
            continue  # stale: kept, backing nothing (stale_pairs)
        if row is None:
            errs.append(f"{rel}: backs no deployed line ({why}): delete it or re-record it")
        elif clean_receipt_path(root, row) != p:
            errs.append(f"{rel}: the receipt of {row.target} {row.entry} belongs at "
                        f"{clean_receipt_path(root, row).relative_to(root).as_posix()}")
    if production:
        backing = clean_backing(rows, root)
        for row in rows:
            if row.key_sha256 not in backing:
                errs.append(f"{row.target} {row.entry}: no sealed receipt ({clean_receipt_path(root, row).relative_to(root).as_posix()})")
            elif backing[row.key_sha256][1]:
                errs.append(f"{row.target} {row.entry}: not backed: " + "; ".join(backing[row.key_sha256][1]))
    return errs


def receipt_table_clean(rows: list[CleanRow], root: Path) -> tuple[list[tuple[str, str, str, str]], list[str]]:
    """The receipt table entries of the deployed lines `rows` whose sealed receipt backs them (clean_backing: a
    launch-group member only with its group's line backed), sorted by key digest, and why each line with a receipt that
    does not back it gets no entry (a line with no receipt is simply absent)."""
    entries: list[tuple[str, str, str, str]] = []
    refused: list[str] = []
    backing = clean_backing(rows, root)
    for row in sorted(rows, key=lambda x: x.key_sha256):
        if row.key_sha256 not in backing:
            continue
        r, gaps = backing[row.key_sha256]
        if gaps:
            refused.append(f"{row.target} {row.entry}: " + "; ".join(gaps))
            continue
        rsha, lsha = r["receipt_sha256"], r["log_sha256"]
        st = kv.receipt_statement(row.key_sha256, row.key["code_sha256"], row.target, rsha, lsha)
        entries.append((row.key_sha256, rsha, lsha, hashlib.sha256(st).hexdigest()))
    return entries, refused


# The deployed rows, relative to the coral workspace (the clean boot's generated key directory).
DEPLOYED_KEYS = Path("std/kernels/receipts/receipt_keys.d")
# The kernel-evidence table's backend name for each clean target (the runner that tests it: litmus).
BACKEND_OF_TARGET = {"hip:gfx90a:64": "mi210", "cuda:sm_90:32": "h100", "cpu:ref:1": "cpu:ref:1"}


def keys_path(root: Path) -> Path:
    """The deployed rows (key directory) of the workspace `root` (the kernel-verifiers directory) belongs to."""
    return root.parent.parent.parent / DEPLOYED_KEYS


def backend_of(target: str) -> str:
    """The kernel-evidence table's backend for clean target `target`: its device name, else the target itself."""
    return BACKEND_OF_TARGET.get(target, target)


def clean_summary(rows: list[CleanRow], root: Path) -> dict[tuple[str, str, str], dict[str, int]]:
    """The kernel-evidence counts of the deployed lines `rows`: (backend, obligation, "litmus") -> status -> count.
    A line whose sealed receipt backs it (clean_backing: no gaps) counts `pass` for each of the four obligations; a
    line with a receipt that does not back it counts each obligation the receipt records as `fail` or `unsupported` so,
    and the rest `pending`; a line with no receipt counts `pending` for each. The clean runner discharges every
    obligation by a live run (litmus)."""
    out: dict[tuple[str, str, str], dict[str, int]] = {}
    backing = clean_backing(rows, root)
    for row in rows:
        r, gaps = backing.get(row.key_sha256, (None, []))
        backed = r is not None and not gaps
        for ob in kv.OBLIGATIONS:
            if backed:
                st = "pass"
            else:
                rec = (r or {}).get("obligations", {}).get(ob, {}) if isinstance(r, dict) else {}
                st = rec.get("status") if isinstance(rec, dict) and rec.get("status") in ("fail", "unsupported") \
                    else "pending"
            counts = out.setdefault((backend_of(row.target), ob, "litmus"), {s: 0 for s in kv.STATUSES})
            counts[st] += 1
    return out

# ---------------------------------------------------------------- typed keys: their sealed records (receipts.d)

# The sealed typed receipts, relative to the coral workspace: one family file per key family, each a JSON line per
# distinct log (`log_sha256`, `log`) and per record (`record`, `log_sha256`), as `clean-receipts receipt-table` wrote
# them.
TYPED_RECEIPTS = Path("std/kernels/receipts/receipts.d")
# The obligations and measured arms every passing record states `pass` (receipt_table.rs OBLIGATIONS, ARMS).
TYPED_OBLIGATIONS = ("exec_ok", "frame_ok", "read_ok", "rho_ok")
TYPED_ARMS = ("controls", "locality_ok", "nonfinite_ok")


def typed_records(root: Path) -> tuple[dict[str, list[tuple[str, str, str]]], list[str]]:
    """Every sealed typed record under the workspace of evidence root `root`, by its entry: (record line, log text, log
    digest), in file order; and why a family file does not read (a line neither a log nor a record, a tampered log, a
    log sealed twice, a record citing a log the file does not seal), as receipt_table.rs's `read_family` refuses."""
    out: dict[str, list[tuple[str, str, str]]] = {}
    errs: list[str] = []
    base = root.parent.parent.parent / TYPED_RECEIPTS
    for f in sorted(base.glob("*.jsonl")) if base.is_dir() else []:
        logs: dict[str, str] = {}
        recs: list[tuple[str, str]] = []
        ok = True
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            at = f"{TYPED_RECEIPTS / f.name}:{i}"
            try:
                o = json.loads(line)
            except ValueError as e:
                errs.append(f"{at}: {e}")
                ok = False
                continue
            fields = sorted(o) if isinstance(o, dict) else None
            if fields == ["log", "log_sha256"]:
                if hashlib.sha256(o["log"].encode("utf-8")).hexdigest() != o["log_sha256"]:
                    errs.append(f"{at}: log {o['log_sha256']} is tampered")
                    ok = False
                elif o["log_sha256"] in logs:
                    errs.append(f"{at}: log {o['log_sha256']} is sealed twice")
                    ok = False
                else:
                    logs[o["log_sha256"]] = o["log"]
            elif fields == ["log_sha256", "record"]:
                recs.append((o["record"], o["log_sha256"]))
            else:
                errs.append(f"{at}: fields {fields}, neither a log (log, log_sha256) nor a record")
                ok = False
        for rec, h in recs:
            if h not in logs:
                errs.append(f"{TYPED_RECEIPTS / f.name}: a record cites log {h}, which the family does not seal")
                ok = False
                continue
            try:
                entry = json.loads(rec.strip().removeprefix("RESULT "))["entry"]
            except (ValueError, KeyError, TypeError):
                errs.append(f"{TYPED_RECEIPTS / f.name}: a record that names no entry")
                ok = False
                continue
            if ok:
                out.setdefault(entry, []).append((rec.strip(), logs[h], h))
    return out, errs


def typed_backing(row: CleanRow, records: list[tuple[str, str, str]]) -> tuple[dict, list[str]] | None:
    """Typed line `row`'s backing by its entry's sealed records `records` (receipt_table.rs `backed_row`): None when no
    record embeds the key byte for byte (no receipt); else the receipt's digests and every reason the records do not
    back the line: an obligation or measured arm not `pass` (locality `not_applicable` with why `single_row` exempt on
    a record every case of which runs one row), no passing locality arm while the key runs more than one row. The
    records' cases against the key's were clean-receipts' check; they are not checked here."""
    mine = []
    for rec, log, h in records:
        try:
            v = json.loads(rec.removeprefix("RESULT "))
        except ValueError:
            continue
        if isinstance(v, dict) and isinstance(v.get("key"), dict) and kv.canonical(v["key"]) == row.key_bytes:
            mine.append((rec, log, h, v))
    if not mine:
        return None
    gaps: list[str] = []
    for _, _, _, v in mine:
        for ob in TYPED_OBLIGATIONS:
            st = ((v.get("obligations") or {}).get(ob) or {}).get("status")
            if st != "pass":
                gaps.append(f"obligation {ob} is {st!r}, not pass")
        arms = (v.get("measured") or {}).get("admissible") or {}
        rows = [c.get("rows") for c in v.get("cases") or [] if isinstance(c, dict)]
        single = bool(rows) and all(r == 1 for r in rows)
        for arm in TYPED_ARMS:
            a = arms.get(arm) or {}
            exempt = arm == "locality_ok" and a.get("status") == "not_applicable" and a.get("why") == "single_row" \
                and single
            if a.get("status") != "pass" and not exempt:
                gaps.append(f"arm {arm} is {a.get('status')!r} (why {a.get('why')!r}), not pass")
    if any(isinstance(c, dict) and c.get("rows", 0) > 1 for c in row.key["cases"]) and not any(
            ((v.get("measured") or {}).get("admissible") or {}).get("locality_ok", {}).get("status") == "pass"
            for *_, v in mine):
        gaps.append("no record's locality arm passed, yet the key runs more than one row")
    lines = "".join(f"{rec}\n" for rec, *_ in mine)
    logs = "".join(log for _, log, *_ in mine)
    r = {"receipt_sha256": hashlib.sha256(lines.encode("utf-8")).hexdigest(),
         "log_sha256": hashlib.sha256(logs.encode("utf-8")).hexdigest(),
         "obligations": {ob: {"status": "pass" if not gaps else "fail"} for ob in TYPED_OBLIGATIONS}}
    return r, sorted(set(gaps))

