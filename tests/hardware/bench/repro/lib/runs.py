#!/usr/bin/env python3
"""runs.py fetch TRAJECTORIES.parquet LOAD_DIR OUT/runs.json.gz
    the agent runs of the session pool, out of the public file alone (nebius/SWE-rebench-openhands-trajectories, CC BY 4.0). LOAD_DIR/runs.tsv names each run by its place in the file, its id and its SHA-256; another file, a missing run or another byte is refused by name.
runs.py list POOL.json TRAJECTORIES.parquet LOAD_DIR
    writes LOAD_DIR/runs.tsv: the runs that the pool uses. No text is in it.
Needs pyarrow. Mail addresses are replaced, fields without a value left out."""
import gzip, hashlib, json, os, re, sys

import pyarrow.parquet as pq

MAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def file_sum(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def run_sum(run):
    return hashlib.sha256(json.dumps(run, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items() if v is not None}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return MAIL.sub("dev@example.com", x) if isinstance(x, str) else x


def read_run(table, row, issue, name):
    messages = clean(table["trajectory"][row].as_py())
    for m in messages:
        m.setdefault("content", "")
        m.pop("name", None)
        if not m.get("tool_calls"):
            m.pop("tool_calls", None)
    if messages[0]["role"] == "system":
        messages[0]["tools"] = clean(table["tools"][row].as_py())
    return dict(instance=issue, run=name, messages=messages)


def groups(path, rows):
    """(row, its table) for each row of the whole file that is asked, one row group in memory at a time."""
    f, first = pq.ParquetFile(path), 0
    for g in range(f.num_row_groups):
        n = f.metadata.row_group(g).num_rows
        mine = [r for r in rows if first <= r < first + n]
        if mine:
            yield first, mine, f.read_row_group(g)
        first += n


def fetch(parquet, folder, out):
    with open(folder + "/runs.tsv") as f:
        source = f.readline().rstrip("\n").split("\t")
        rows = [l.rstrip("\n").split("\t") for l in f if not l.startswith("#")]
    if (got := file_sum(parquet)) != source[1]:
        sys.exit(f"REFUSED: {os.path.basename(parquet)} is {got}, not the pinned {source[1]}")
    want = {int(r[0]): r for r in rows}
    runs = {}
    for first, mine, table in groups(parquet, want):
        for r in mine:
            runs[r] = read_run(table, r - first, want[r][1], want[r][2])
    for r, (_, issue, name, total) in want.items():
        if r not in runs or run_sum(runs[r]) != total:
            sys.exit(f"REFUSED: the run {issue} is not the pinned one")
    with open(out, "wb") as f, gzip.GzipFile("", "wb", 6, f, 0) as z:
        z.write(json.dumps([runs[int(r[0])] for r in rows]).encode())
    print(f"{len(rows)} of {len(rows)} runs right")


def write_list(pool, parquet, folder):
    with open(pool) as f:
        names = {name for s in json.load(f) for name, _ in s["pieces"]}
    f, first, place = pq.ParquetFile(parquet), 0, {}
    for g in range(f.num_row_groups):
        ids = f.read_row_group(g, columns=["trajectory_id"])["trajectory_id"].to_pylist()
        for k, name in enumerate(ids):
            if name in names:
                assert name not in place, f"{name} stands twice in the public file"
                place[name] = first + k
        first += len(ids)
    if lost := sorted(names - set(place)):
        sys.exit(f"REFUSED: {len(lost)} runs of the pool are not in the public file, the first {lost[0]}")
    name_at, lines = {r: name for name, r in place.items()}, []
    for first, mine, table in groups(parquet, set(name_at)):
        for r in mine:
            issue = table["instance_id"][r - first].as_py()
            lines.append((r, issue, name_at[r], run_sum(read_run(table, r - first, issue, name_at[r]))))
    os.makedirs(folder, exist_ok=True)
    with open(folder + "/runs.tsv", "w") as f:
        f.write(f"source\t{file_sum(parquet)}\n# row of the public file, issue, run, SHA-256 of the run as runs.py reads it\n")
        for line in sorted(lines):
            f.write("\t".join(map(str, line)) + "\n")
    print(f"{len(lines)} of {len(names)} runs pinned")


if __name__ == "__main__":
    what = sys.argv[1:2]
    if what == ["fetch"] and len(sys.argv) == 5:
        fetch(*sys.argv[2:])
    elif what == ["list"] and len(sys.argv) == 5:
        write_list(*sys.argv[2:])
    else:
        sys.exit(__doc__)
