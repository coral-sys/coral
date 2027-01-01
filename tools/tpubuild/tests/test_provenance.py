"""Every pinned text that is made out of upstream's kernel is listed with its origin and licence (`std/lowerings/stablehlo/UPSTREAM.toml`), and nothing else is."""
import pathlib
import tomllib
import unittest

#: The emitter's crate, by its place and not by the build tool's word, so that this starts anywhere.
CRATE = pathlib.Path(__file__).resolve().parents[3] / "std" / "lowerings" / "stablehlo"
SERVED = CRATE / "calls"

#: role -> the folder of upstream whose kernel the body is made of, or none for a body of Coral's own. A new role has to be put in here.
ORIGIN = {
    "attend_paged": "ragged_paged_attention/v3",
    "attend_paged_read": "ragged_paged_attention/v3",
    "attend_runs_read": "ragged_paged_attention/v3",
    "attend_latent_read": "mla/v1",
    "attend_latent_part": "mla/v1",
    "experts_tiled": None,
}


def wrong(names, entries) -> list[str]:
    """The texts whose entry is missing, too many or of another origin, and the entries without a text."""
    listed = {pathlib.PurePath(e["path"]).stem: e for e in entries}
    out = sorted(listed.keys() - set(names)) + ["listed twice"] * (len(listed) != len(entries))
    for name in names:
        role = max((r for r in ORIGIN if name.startswith(r + "_")), key=len, default=None)
        origin = ORIGIN.get(role)
        entry = listed.get(name)
        right = role is not None and (entry is None if origin is None else entry is not None and f"/{origin}/" in entry["upstream_path"] and entry["license"] == "Apache-2.0")
        if not right:
            out.append(name)
    return out


class Provenance(unittest.TestCase):
    def test_every_text_out_of_upstreams_kernel_says_so(self):
        names = sorted(p.stem for p in SERVED.glob("*.mlir"))
        entries = tomllib.loads((CRATE / "UPSTREAM.toml").read_text())["file"]
        self.assertGreater(len(names), 0)
        self.assertEqual(wrong(names, entries), [])
        print(f"provenance: {len(names)} texts, {len(entries)} out of upstream's kernels, all listed")
        # Planted: an entry left out, a text that is gone, another origin, a role that nobody put in.
        first = entries[0]
        name = pathlib.PurePath(first["path"]).stem
        self.assertEqual(wrong(names, entries[1:]), [name])
        self.assertEqual(wrong([n for n in names if n != name], entries), [name])
        self.assertEqual(wrong(names, [{**first, "upstream_path": "tpu_inference/kernels/other/kernel.py"}, *entries[1:]]), [name])
        self.assertEqual(wrong([*names, "new_role_r32"], entries), ["new_role_r32"])


if __name__ == "__main__":
    unittest.main()
