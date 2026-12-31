"""Shared helpers of the kv_schema.py controls (schema/test_kv_schema.py runs them all; each control file
kv_schema_tests/test_<name>.py also runs alone): the fixtures, the real manifest and report, `GateCase` (the
manifest fixture methods) and the helpers more than one control file uses. A helper only one file
uses lives in that file. Change this file rarely: an edit here runs every control."""

from __future__ import annotations

import atexit
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent  # schema/
sys.path.insert(0, str(HERE))
import kv_schema as kv  # noqa: E402

ROOT = HERE.parent
FAKE_OBJECT = "ab" * 32


def real_contracts() -> dict:
    return json.loads((ROOT / "schema" / "contracts.json").read_text())


# The deployed backends: the blocks the checked-in manifest flags `deployed` (coral-model-programs' program table).
LIVE = [b["backend"] for b in json.loads((ROOT / "schema" / "contracts.json").read_text())["backends"]
        if b.get("deployed") is True]


def report_for(contracts: dict) -> dict:
    """A `kv-export deployed` report consistent with `contracts`: each deployed row's pinned key as a reported entry
    (every entry the report lists is pinned; an all-zero row names no pinned bytes and is not reported)."""
    rows = []
    for b in contracts["backends"]:
        if b["backend"] not in LIVE:
            continue
        for r in b["kernels"]:
            prog, sha = r["deployed"]["deployments"][0], r["deployed"]["key"]["code_sha256"]
            if sha != kv.UNPINNED_SHA256:
                rows.append({"program": prog, "backend": b["backend"], "target": r["deployed"]["key"]["target"],
                             "symbol": r["symbol"], "code_sha256": sha})
    return {"schema": kv.DEPLOYED_REPORT_SCHEMA, "backends": LIVE, "rows": rows}


def write_report(rep: dict) -> Path:
    """`rep` in a temporary file that lives as long as the test run."""
    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(rep, f)
    f.close()
    _REPORTS.append(Path(f.name))
    return Path(f.name)


_REPORTS: list[Path] = []
atexit.register(lambda: [r.unlink(missing_ok=True) for r in _REPORTS])
# The deployed report the real tree's checks read, and `kv_schema.py check` run against it.
REPORT = write_report(report_for(real_contracts()))


KID, ENTRY, SYMBOL = "h100/gemm_qkv", "gemm_qkv", "cublaslt_gemm_qkv_n4608"


def deployed_key(pdl: bool = False) -> dict:
    lc = {"grid": "rows", "block": [256, 1, 1], "shared": 0}
    if pdl:
        lc["pdl"] = {"enabled": True, "early_reads": [1]}
    return {"entry": ENTRY, "code_sha256": FAKE_OBJECT, "target": "cuda:sm_90:32", "launch_config": lc,
            "vendor_config_bytes": "", "output_match_summary": {"mode": "approximate", "cases": 26},
            "rel_spec_runtime_encoding": kv.canonical({"extents": {}, "written": {}, "relations": {
                "out": {"kind": "fn", "oracle": "exact", "accept": "bitwise"}}}).hex()}


def v(status: str = "pass", cases: list | None = None) -> dict:
    """A verdict: its status and the cases the run checked."""
    return {"status": status, "cases": ["rows_1", "rows_4096"] if cases is None else cases}


# A fixture receipt's covered_rows: from 1 step row to u64::MAX.
U64_MAX = 2**64 - 1


def receipt(key: dict, obligations: dict | None = None, pdl: dict | None = None, runner: str = "h100-live") -> dict:
    """A sealed receipt; `obligations` and `pdl` map a name to a status string (expanded to a verdict) or a verdict."""
    obligations = obligations or {ob: "pass" for ob in kv.OBLIGATIONS}
    r = {"schema": kv.RECEIPT_SCHEMA, "entry": ENTRY, "key": copy.deepcopy(key), "runner": runner,
         "report_sha256": "cd" * 32, "log_sha256": "ef" * 32, "covered_rows": [1, U64_MAX],
         "obligations": {ob: v(x) if isinstance(x, str) else x for ob, x in obligations.items()}}
    if pdl is not None:
        r["pdl"] = {c: v(x) if isinstance(x, str) else x for c, x in pdl.items()}
    return kv.seal_receipt(r)




# The deployed backend the launch-group tests use.
GROUP_BACKEND = "h100-live"
# The contract members every deployed row carries (kv_schema.DEPLOYED_ROW_KEYS), at test values.
ROW_FORM = {"rows_lo": 1, "rows_hi": 1, "comm": False, "exact": [], "ins": [], "outs": [], "scratch": [], "pre": [],
            "fixes": []}


def group_controls(key: dict) -> dict:
    """The runner controls a passing group receipt for `key` carries (kv.group_control_errors): every row count its key
    names, the repeat count a footprint count, the rest depth-only (depth moved under each shift); the oracle control
    refused."""
    lc = key.get("launch_config") or {}
    rep = lc.get("repeat") or {}
    ids = [rep["count"]] if rep.get("count") else []
    for st in list(lc.get("stages") or []) + list(rep.get("stages") or []):
        for mt in kv.ROW_COUNT_IN_DEPTH.finditer(st.get("depth_fn", "")):
            if mt.group(1) not in ids:
                ids.append(mt.group(1))
    cc = {i: dict(kv.FOOTPRINT_CONTROL if i == rep.get("count") else kv.DEPTH_ONLY_CONTROL) for i in ids}
    return {"count_controls": cc, "oracle_control": {"status": "refused", "output": "out", "element": 0}}


def group_contracts(member_shas=("ab" * 32, "cd" * 32)) -> dict:
    """The real manifest plus a launch group in the deployed backend: two member rows (keyed mode member) and the
    group row, whose key is made from the members' keys as `kv-export contracts` makes it."""
    contracts = real_contracts()
    live = next(b for b in contracts["backends"] if b["backend"] == GROUP_BACKEND)
    members = []
    for i, (role, sha) in enumerate(zip(("k_a@g", "k_b@g"), member_shas)):
        key = {"entry": role, "code_sha256": sha, "target": "cuda:sm_90:32",
               "launch_config": {"block": [128 * (i + 1), 1, 1]},
               "vendor_config_bytes": "", "output_match_summary": {"mode": "member", "group": "grp@g"},
               "rel_spec_runtime_encoding": kv.canonical({"extents": {}, "relations": {}, "written": {}}).hex()}
        # standalone_key: the same launch run on its own (kv-export's EntryDecl::key(.., None)), its own relations.
        solo = {**key, "output_match_summary": {"mode": "exact", "outputs": {}}}
        members.append({"id": i + 1, "role": role, "symbol": role.split("@")[0], **ROW_FORM,
                        "deployed": {"deployments": ["deepseek-v2-lite-tp1"], "key": key}, "standalone_key": solo})
    gkey = {"entry": "grp@g", "code_sha256": kv.GROUP_CODE_SHA256, "target": "cuda:sm_90:32",
            "launch_config": {"members": [{"entry": r["role"], "code_sha256": r["deployed"]["key"]["code_sha256"],
                                           "launch_config": r["deployed"]["key"]["launch_config"]} for r in members],
                              "stages": [{"member": "k_a@g", "output": "mid", "unit": "h100_tc", "depth_fn": "seq(8)",
                                          "d": 8},
                                         {"member": "k_b@g", "output": "out", "unit": "h100_tc", "depth_fn": "seq(4)",
                                          "d": 4}]},
            "vendor_config_bytes": "", "output_match_summary": {"mode": "exact", "outputs": {"out": "bitwise"}},
            "rel_spec_runtime_encoding": kv.canonical({"extents": {}, "written": {}, "relations": {
                "out": {"kind": "fn", "oracle": "exact", "accept": "bitwise"}}}).hex()}
    group = {"id": 3, "role": "grp@g", "symbol": "grp@g", **ROW_FORM, "family": "mla", "members": ["k_a@g", "k_b@g"],
             "discharges": [],
             "member_ops": [{"member": "k_a@g", "reads": ["x"], "writes": ["s"]},
                            {"member": "k_b@g", "reads": ["x", "s"], "writes": ["out"]}],
             "outputs": ["out"],
             "deployed": {"deployments": ["deepseek-v2-lite-tp1"], "key": gkey}}
    live["kernels"] = members + [group]
    return contracts


def live_pins(rows: list, symbols=None) -> dict:
    """The deployed pins of `rows` as `kv.deployed_pins` keys them, (key target, program, symbol) -> each row's own
    key digest, for every program in its deployments (only `symbols`, when given; no all-zero digest)."""
    return {(r["deployed"]["key"]["target"], d, r["symbol"]): r["deployed"]["key"]["code_sha256"] for r in rows
            for d in r["deployed"]["deployments"]
            if (symbols is None or r["symbol"] in symbols) and r["deployed"]["key"]["code_sha256"] != kv.UNPINNED_SHA256}


def group_manifest(contracts: dict, pinned=("k_a", "k_b")) -> kv.Manifest:
    """`contracts` with `pinned` pinned in the group's backend, and every other deployed backend's rows pinned as
    `report_for` reports them (their real rows stay in `group_contracts`, so they must not read as unpinned)."""
    pins = {}
    for b in contracts["backends"]:
        if b["backend"] == GROUP_BACKEND:
            pins[GROUP_BACKEND] = live_pins(b["kernels"], pinned)
        elif b.get("deployed") is True:
            pins[b["backend"]] = live_pins(b["kernels"])
    return kv.Manifest(contracts, {"schema": kv.CODE_OBJECTS_SCHEMA, "backends": pins})


class GateCase(unittest.TestCase):
    """The base of the manifest test classes (no test of its own): the real contract manifest with one deployed row
    (`manifest`) and the refusal assertion (`refused`)."""

    def manifest(self, key: dict | None, pinned: bool = True) -> kv.Manifest:
        """The real manifest with row KID marked deployed with `key` (None: no row marked) and pinned, as the only
        deployed row: the release programs' own rows (the backends marked `deployed`) are dropped, since they have no
        receipts here and each test here plants one defect in an otherwise all-pass deployment."""
        contracts = real_contracts()
        for b in contracts["backends"]:
            if b.get("deployed") is True:
                b["kernels"] = []
        if key is not None:
            row = next(r for r in contracts["backends"][0]["kernels"] if r["role"] == ENTRY)
            row["deployed"] = {"deployments": ["deepseek-v2-lite-tp1"], "key": key}
        pins = {"h100": {SYMBOL: FAKE_OBJECT}} if pinned else {}
        return kv.Manifest(contracts, {"schema": kv.CODE_OBJECTS_SCHEMA, "backends": pins})

    def refused(self, errs: list[str], needle: str) -> None:
        self.assertTrue(any(needle in e for e in errs), f"no error mentions {needle!r}: {errs}")
        print(f"  [{self._testMethodName}] refused as expected: {next(e for e in errs if needle in e)}")


# --- the suite's layout (schema/test_kv_schema.py checks it before it loads a control) ------------------------------

KV_TESTS = Path(__file__).resolve().parent
HARNESS = Path(__file__).resolve().name


def control_files(d: Path = KV_TESTS) -> list[Path]:
    """The control files, found by glob: every kv_schema_tests/test_*.py. There is no list of them to edit."""
    return sorted(p.resolve() for p in d.glob("test_*.py"))


def layout_problems(runner: Path, d: Path = KV_TESTS) -> list[str]:
    """Why the suite's layout breaks its rules, or []: the runner and this harness define no test (a `test*` method of
    a class with a base); every .py file here is this harness or a control file; a control file imports no other
    control file (its tests are exactly its classes', so running it alone runs all of them); and no two control files
    define a class of the same name (a test is named `Class.test_name` on the runner's command line)."""
    import ast
    errs: list[str] = []
    for p in (runner, d / HARNESS):
        for c in ast.walk(ast.parse(p.read_text(encoding="utf-8"), str(p))):
            if isinstance(c, ast.ClassDef) and c.bases:
                errs += [f"{p.name}:{n.lineno}: defines test `{c.name}.{n.name}`; put it in a control file "
                         f"{d.name}/test_<name>.py" for n in c.body
                         if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test")]
    errs += [f"{d.name}/{p.name}: not a control file (test_*.py) or {HARNESS}" for p in sorted(d.glob("*.py"))
             if p.name != HARNESS and not p.name.startswith("test_")]
    local = {p.stem for p in d.glob("*.py")} - {Path(HARNESS).stem}
    owner: dict[str, str] = {}
    for p in control_files(d):
        tree = ast.parse(p.read_text(encoding="utf-8"), str(p))
        for n in ast.walk(tree):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else \
                [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            errs += [f"{d.name}/{p.name}:{n.lineno}: imports control file {m}; move what both use into {HARNESS}"
                     for m in mods if m.split(".")[0] in local]
        for n in tree.body:
            if isinstance(n, ast.ClassDef):
                if n.name in owner:
                    errs.append(f"{d.name}/{p.name}:{n.lineno}: class {n.name} is also defined in {owner[n.name]}")
                owner.setdefault(n.name, f"{d.name}/{p.name}")
    return errs


# The clean canary's RESULT line and key line, as coral-clean-receipts writes them (kv_schema_tests/clean_canary.txt).
CLEAN_RESULT, CLEAN_KEY_LINE = [x for x in (KV_TESTS / "clean_canary.txt").read_text(encoding="utf-8").splitlines()
                                if not x.startswith("#")]


def with_arms(line: str, arms: dict | None = None, uncovered: dict | None = None) -> str:
    """RESULT line `line` with its measured.admissible record replaced: every ADMISSIBLE_ARMS arm `pass` unless `arms`
    says otherwise (an arm mapped to None is left out), and each ADMISSIBLE_UNCOVERED list empty unless `uncovered` says
    otherwise (None: left out)."""
    res = json.loads(line[len(kv.RESULT_PREFIX):])
    rec = {arm: {"status": "pass", "cases": ["rows4"]} for arm in kv.ADMISSIBLE_ARMS}
    for arm, st in (arms or {}).items():
        if st is None:
            rec.pop(arm)
        else:
            rec[arm] = {"status": st, "cases": [], "why": "not run"}
    for field in kv.ADMISSIBLE_UNCOVERED:
        rec[field] = []
    for field, names in (uncovered or {}).items():
        if names is None:
            rec.pop(field)
        else:
            rec[field] = names
    res["measured"]["admissible"] = rec
    return kv.RESULT_PREFIX + json.dumps(res, sort_keys=True, separators=(",", ":"))


def planted_clean_tree(root: Path) -> tuple[list, Path]:
    """**A key directory and a sealed receipt planted under `root`**: the positive case of the controls that need a
    deployed line with a seven-field key backed by a passing receipt: the checked-in key directory holds typed keys only. The clean canary's key line (CLEAN_KEY_LINE, as coral-clean-receipts writes
    it) as `root`/receipt_keys.d/<its key file>, and the receipt of the canary's RESULT line (every admissible arm
    passing) sealed at that line's receipt path. Returns the planted rows and the key directory."""
    import kv_clean  # noqa: PLC0415 (kv_clean imports kv_schema, which the harness puts on the path above)
    keys = root / "receipt_keys.d"
    keys.mkdir(parents=True)
    target, entry = CLEAN_KEY_LINE.split()[:2]
    (keys / kv_clean.key_file_name(target, entry)).write_text(CLEAN_KEY_LINE + "\n", encoding="utf-8")
    rows = kv_clean.clean_rows(keys)
    receipt = kv.seal_receipt(kv.result_receipt(with_arms(CLEAN_RESULT), "ef" * 32)[0])
    path = kv_clean.clean_receipt_path(root, rows[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(receipt), encoding="utf-8")
    return rows, keys
