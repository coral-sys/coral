"""The MI210 device-kernel lane ceiling: every kernel and library product an MI210 deployment launches per decode row
must admit LANES rows (one row per lane at the widest decode class).

- Own kernels: every entry of the gfx90a families whose dims name `rows`: the tightest constant `AtMost rows N` / `Less rows N` must be at least LANES (none means unbounded).
- The skinny GEMM (`wvsplitk.family`) has no row dim: it runs 1 to 4 rows by design (vLLM's selection rule in the clean lowering), and
  wider classes run on hipBLASLt.
- hipBLASLt products (`kernels/hipblaslt/products.txt`): each product's row limit must be at least LANES, with a pick
  manifest for every power-of-two bucket up to it. BELOW lists the products recorded only up to a smaller limit today;
  it may only shrink (a listed product that now reaches LANES fails, so the list stays exact). NO_STEP lists the buckets
  that no step has, one by one: one of them with a pick, or below LANES, fails too.

Run: python3 coral/tools/kbuild/test_mi210_lanes.py
"""
# bar-reads: coral/std/kernels/mi210/kernels/gfx90a coral/std/kernels/mi210/kernels/hipblaslt
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from family import parse_family  # noqa: E402

CORAL = Path(__file__).resolve().parents[2]
GFX90A = CORAL / "std/kernels/mi210/kernels/gfx90a"
HIPBLASLT = CORAL / "std/kernels/mi210/kernels/hipblaslt"

# The lane ceiling an MI210 deployment builds for.
LANES = 256

# hipBLASLt products whose picks are recorded only up to a row limit below LANES: none.
BELOW: set = set()

# Buckets that need no pick, for no step has so many rows: Llama's longest steps on two GPUs have 2,432 and 4,864.
NO_STEP = {("l31_tp2_qkv", 4096), ("l31_tp2_o", 4096), ("l31_tp2_gate_up", 4096), ("l31_tp2_down", 4096)}


def without_pick(prods: dict, names: set) -> set:
    """The (product, bucket) pairs up to each product's limit that have no pick manifest of their own."""
    return {(p, m) for p, rows in prods.items() for m in buckets(rows) if not any(n.startswith(f"lt_{p}_m{m}_") for n in names)}


def row_cap(rels: list) -> int | None:
    """The tightest constant upper bound on dim `rows` (`AtMost rows N`, `Less rows N`), or None."""
    caps = []
    for toks in rels:
        if len(toks) == 3 and toks[1] == "rows" and re.fullmatch(r"[0-9]+", toks[2]):
            if toks[0] == "AtMost":
                caps.append(int(toks[2]))
            elif toks[0] == "Less":
                caps.append(int(toks[2]) - 1)
    return min(caps) if caps else None


def own_entries() -> list:
    """(where, entry name, dims, rels) of every gfx90a family entry."""
    out = []
    for f in sorted(GFX90A.glob("*.family")):
        out += [(f.name, e.name, e.dims, [t for _, t in e.rels]) for e in parse_family(f.read_text(), str(f))]
    return out


def own_below(entries: list, lanes: int) -> list:
    """The entries with a `rows` dim whose row cap is under `lanes`, as 'entry (cap)'."""
    caps = [(n, row_cap(r)) for _, n, d, r in entries if "rows" in d]
    return [f"{n} ({c})" for n, c in caps if c is not None and c < lanes]


def products(text: str) -> dict:
    """Each product's row limit from products.txt (`<form> <name> ... <max_rows>`, `#` comments)."""
    out = {}
    for line in text.splitlines():
        w = line.split("#")[0].split()
        if w:
            out[w[1]] = int(w[-1])
    return out


def buckets(limit: int) -> list:
    """The power-of-two row buckets up to `limit`: 1, 2, 4, ... limit."""
    out, m = [], 1
    while m <= limit:
        out.append(m)
        m *= 2
    return out


def products_below(prods: dict, lanes: int) -> set:
    return {p for p, rows in prods.items() if rows < lanes}


class Lanes(unittest.TestCase):
    def test_every_own_kernel_admits_the_lanes(self):
        entries = own_entries()
        self.assertGreaterEqual(len([e for e in entries if "rows" in e[2]]), 25, "the families read")
        self.assertEqual(own_below(entries, LANES), [])

    def test_the_skinny_gemm_has_no_row_dim(self):
        wv = [e for e in own_entries() if e[0] == "wvsplitk.family"]
        self.assertTrue(wv and all("rows" not in e[2] for e in wv))

    def test_hipblaslt_products_reach_the_lanes_but_the_listed_heads(self):
        prods = products((HIPBLASLT / "products.txt").read_text())
        self.assertEqual(len(prods), 15)
        self.assertEqual(products_below(prods, LANES), BELOW, "BELOW must name exactly the products under LANES")
        names = {m.name for m in (HIPBLASLT / "manifests").glob("*.manifest")}
        self.assertEqual(without_pick(prods, names), NO_STEP, "NO_STEP must name exactly the buckets without a pick")
        self.assertTrue(all(m > LANES for _, m in NO_STEP))

    def test_controls_a_narrow_kernel_or_product_is_named(self):
        narrow = [("x.family", "k_narrow", ["rows"], [["AtMost", "rows", "128"]]),
                  ("x.family", "k_less", ["rows"], [["Less", "rows", "256"]]),
                  ("x.family", "k_wide", ["rows"], [["AtMost", "rows", "256"]]),
                  ("x.family", "k_free", ["rows"], []),
                  ("x.family", "k_norows", ["k"], [["AtMost", "k", "8"]])]
        self.assertEqual(own_below(narrow, LANES), ["k_narrow (128)", "k_less (255)"])
        prods = products("dense_ld a 1 2 2 bf16 4096\ndense_ld b 1 2 2 bf16 64  # narrow\n")
        self.assertEqual(products_below(prods, LANES), {"b"})
        self.assertEqual(buckets(8), [1, 2, 4, 8])
        self.assertEqual(without_pick({"a": 4}, {"lt_a_m1_x", "lt_a_m4_x", "lt_ab_m2_x"}), {("a", 2)})


if __name__ == "__main__":
    unittest.main()
