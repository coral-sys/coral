"""Reference files on disk: JSON, stored gzip-compressed when the name ends in `.gz` (every reference over 1 MB is,
test_reference_files.py). The compressed form is deterministic (no file name, mtime 0, level 9), so regenerating a
reference with the same content gives the same bytes. Standard library only (no torch), so tests import it."""

import gzip
import io
import json
import os

LIMIT = 1 << 20  # a reference whose JSON is larger is committed as .json.gz
# The files of a checkpoint, other than its weights, that a server reads (the model's shape and the tokenizer). A hashed reference's
# files_sha256 holds those present, and must hold CHECKPOINT_FILES_REQUIRED (`hash_errors`).
CHECKPOINT_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                    "chat_template.jinja")
CHECKPOINT_FILES_REQUIRED = ("config.json", "tokenizer.json")
# Each served model's references, by its served name:
# the short-prompt greedy reference and the long-prompt one.
SERVED_REFERENCE = {"llama31-8b": "llama31_hf21_fp32.json", "gemma3": "gemma3_hf21_fp32.json",
                    "qwen36-35b-a3b": "qwen36_hf21_bf16.json", "qwen36-35b-a3b-fp8": "qwen36_hf21_fp8.json",
                    "deepseek-v2-lite": "deepseek_hf21_fp32.json"}
SERVED_LONG_REFERENCE = {"llama31-8b": "llama31_long_fp32.json.gz", "gemma3": "gemma3_long_fp32.json.gz",
                         "qwen36-35b-a3b": "qwen36_long_bf16.json.gz", "qwen36-35b-a3b-fp8": "qwen36_long_fp8.json.gz",
                         "deepseek-v2-lite": "deepseek_long_fp32.json.gz"}


def write_bytes(path, raw: bytes):
    """Write `raw` to `path`, gzip-compressed (deterministically) when `path` ends in `.gz`."""
    if path.endswith(".gz"):
        buf = io.BytesIO()
        with gzip.GzipFile(filename="", mode="wb", compresslevel=9, fileobj=buf, mtime=0) as g:
            g.write(raw)
        raw = buf.getvalue()
    with open(path, "wb") as f:
        f.write(raw)


def write_json(path, obj):
    """The reference JSON as hf_reference.py writes it (indent 1), compressed when `path` ends in `.gz`."""
    write_bytes(path, json.dumps(obj, indent=1).encode())


def read_bytes(path) -> bytes:
    with (gzip.open if path.endswith(".gz") else open)(path, "rb") as f:
        return f.read()


def read_json(path):
    return json.loads(read_bytes(path))


def ids_path(out):
    """The `.ids` file beside reference `out`: its name without `.json` / `.json.gz`, plus `.ids`."""
    base = out[: -len(".gz")] if out.endswith(".gz") else out
    return os.path.splitext(base)[0] + ".ids"


def hash_errors(raw: bytes) -> None:
    """Raise ValueError unless the reference `raw` (JSON, or gzip of it) names its checkpoint completely: a non-empty
    weights_sha256, a files_sha256 holding CHECKPOINT_FILES_REQUIRED and nothing outside CHECKPOINT_FILES, and every
    hash one lowercase sha256."""
    import re
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    try:
        ref = json.loads(raw)
    except ValueError as e:
        raise ValueError(f"the reference is not JSON: {e}") from None
    want, idx = (ref.get("weights_sha256"), ref.get("weights_index_sha256")) if isinstance(ref, dict) else (None, None)
    if not isinstance(want, dict) or not want:
        raise ValueError("the reference records no weights_sha256 (hf_reference.py --hash-weights)")
    files = ref.get("files_sha256")
    if not isinstance(files, dict) or any(n not in files for n in CHECKPOINT_FILES_REQUIRED):
        raise ValueError(f"the reference records no files_sha256 with {', '.join(CHECKPOINT_FILES_REQUIRED)} (the "
                         "model config and tokenizer a server reads; hf_reference.py --hash-weights)")
    if extra := sorted(set(files) - set(CHECKPOINT_FILES)):
        raise ValueError(f"the reference's files_sha256 names {extra}, not among {list(CHECKPOINT_FILES)}")
    for v in [*want.values(), *([idx] if idx is not None else []), *files.values()]:
        if not (isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v)):
            raise ValueError(f"the reference's weight hash {v!r} is not one sha256")
