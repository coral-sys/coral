"""Pinned kernels. A kernel is one private StableHLO function, which a module holds byte for byte and calls with `func.call`.

Two lists name them, with file and SHA-256: `calls/calls.json` here, and that of the emitter's crate, for those that a server takes. Only a pinned text may hold a `custom_call`, whose body no reader of the
module can judge.
"""
import hashlib
import json
import pathlib

from tpubuild.folder import Refused

FOLDER = pathlib.Path(__file__).resolve().parent.parent / "calls"
#: Those that a server takes stand in the emitter's crate, which has them built in.
CRATE = FOLDER.parent.parent.parent / "std" / "lowerings" / "stablehlo"
SERVED = CRATE / "calls"


def pinned(*folders: pathlib.Path) -> dict[str, str]:
    """Name -> text of every pinned kernel, each compared with its pin."""
    texts = {}
    for folder, row in rows(*folders):
        data = (folder / row["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise Refused(f"kernel {row['name']}: the text is not the pinned one")
        if row["name"] in texts:
            raise Refused(f"kernel {row['name']}: listed twice")
        texts[row["name"]] = data.decode("utf-8")
    return texts


def rows(*folders: pathlib.Path) -> list[tuple[pathlib.Path, dict]]:
    """Every entry of the lists of `folders`, by default of both lists, with the folder where its text stands."""
    lists = [(folder, json.loads((folder / "calls.json").read_text())["calls"]) for folder in folders or (FOLDER, SERVED)]
    return [(folder, row) for folder, listed in lists for row in listed]


def check(text: str, kernels: dict[str, str]) -> list[str]:
    """The pinned kernels that `text` holds. Refuses a `custom_call` outside them."""
    held = []
    for name, body in kernels.items():
        if body in text:
            text = text.replace(body, "")
            held.append(name)
    if "custom_call" in text:
        at = text.index("custom_call")
        raise Refused(f"a custom_call that is in no pinned kernel: {text[max(0, at - 60):at + 60]!r}")
    return held
