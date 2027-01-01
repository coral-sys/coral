"""`python -m kernels.packed.fetch LIST DIR`: the published bytes of one expert and one FP8 weight of DeepSeek-V4-Flash, by their places in the public
files, each held to its SHA-256. LIST: rows of `file`, `at`, `shape` (a byte an element), `sha256` and `out`."""
import hashlib
import json
import math
import pathlib
import sys
import urllib.request

WHERE = "https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/resolve/main/"

rows, folder = json.loads(pathlib.Path(sys.argv[1]).read_text()), pathlib.Path(sys.argv[2])
folder.mkdir(parents=True, exist_ok=True)
for row in rows:
    size = math.prod(row["shape"])
    asked = urllib.request.Request(WHERE + row["file"], headers={"Range": f"bytes={row['at']}-{row['at'] + size - 1}", "User-Agent": "python"})
    with urllib.request.urlopen(asked, timeout=60) as answer:
        data = answer.read(size + 1)
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        sys.exit(f"{row['out']}: {len(data)} bytes that are not the published ones")
    (folder / row["out"]).write_bytes(data)
print(f"fetch: {len(rows)} of {len(rows)} pieces with their digests")
