#!/usr/bin/env python3
"""Controls for tools/rust_items.py, the reader of Rust text under tools/stop_list.py (whose own controls are lint_tests/test_stop_list.py).
Run: python3 coral/tools/test_rust_items.py"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rust_items as ri  # noqa: E402

WS = HERE.parent


class Words(unittest.TestCase):
    def test_word_aware_split(self):
        v = {"qwen", "cuda", "deepseek", "moe", "fa3", "gdn", "h100", "gfx90a", "hip", "mi210", "mla"}
        for ident, want in [("Qwen9", ["qwen"]), ("launch_cuda_x", ["cuda"]), ("DeepSeekV3", ["deepseek"]),
                            ("MoE", ["moe"]), ("fa3_decode", ["fa3"]), ("GDNState", ["gdn"]), ("H100Cfg", ["h100"]),
                            ("gfx90a", ["gfx90a"]), ("HipComm", ["hip"]), ("MI210", ["mi210"])]:
            self.assertEqual(ri.words_hit(ident, v), want, ident)
        for ident in ("chip", "ship", "Chip", "ShipIt", "cudart", "moment", "smla", "hipster"):
            self.assertEqual(ri.words_hit(ident, v), [], ident)

    def test_comments_strings_and_test_code_are_not_definitions(self):
        src = '''
// fn qwen_comment() {}
/* nested /* fn cuda_block() {} */ fn moe_block() {} */
const NOTE: &str = "fn gemma_string() {}";
const RAW: &str = r#"fn llama_raw() {}"#;
fn lifetimes<'a>(x: &'a u8) -> char { 'h' }
#[cfg(test)]
mod tests { fn qwen_in_test() {} }
#[cfg(test)]
mod helper_tests;
pub struct S { pub chip: u8, pub(crate) mla_dim: u8 }
pub enum E { A, Gdn { moe_x: u8 }, B(u8) }
'''
        s = ri.Scan(ri.tokens(src))
        names = [d[2] for d in s.defs]
        for gone in ("qwen_comment", "cuda_block", "moe_block", "gemma_string", "llama_raw", "qwen_in_test"):
            self.assertNotIn(gone, names)
        for kept in ("NOTE", "RAW", "lifetimes", "S", "chip", "mla_dim", "E", "A", "Gdn", "moe_x", "B"):
            self.assertIn(kept, names)
        self.assertEqual(s.enums, {"E": 3})
        self.assertEqual(s.test_mods, ["helper_tests"])
        self.assertIn(("field", "E::Gdn", "moe_x"), s.defs)

    def test_a_comparison_is_not_generics(self):  # planted: each clause stood between the scan and what follows
        for clause in ("requires a < b,", "requires a < b && c < d,", "ensures r ==> a < b,", "requires a <= b, c < d", "decreases a << 2,",
                       "requires a < b <==> c > d,", "requires (a < b), v[i] < n,", "requires a < b || c >= d,", "requires a < b == c,",
                       "requires forall|i: int| 0 <= i < n ==> v[i] < w[i],", "requires a < b, c > d,"):
            src = f"verus! {{ proof fn first(a: int, b: int) {clause} {{ let x = Seq::<int>::empty(); }}\nenum Late {{ Moe, B }}\nstruct S {{ f: u8 }} }}"
            with self.subTest(clause=clause):
                s = ri.Scan(ri.tokens(src))
                self.assertEqual(s.enums, {"Late": 2})
                self.assertEqual([d[2] for d in s.defs], ["first", "Late", "Moe", "B", "S", "f"])
        s = ri.Scan(ri.tokens("impl<T> X<T> where T: P<u8> { fn f(&self) -> bool { self.a < self.b } fn g() -> u8 where T: Q<[u8; 4]> { 0 } }\nfn h() {}"))
        self.assertEqual(s.defs, [("fn", "impl X", "f"), ("fn", "impl X", "g"), ("fn", "", "h")])

    def test_generics_are_passed_over(self):
        for text, rest in (("<T> x", "x"), ("<'a, T: Fn(u8) -> Vec<u8>> x", "x"), ("<[u8; 32], (A, B)> x", "x"), ("<I: Iterator<Item = u8>> x", "x"),
                           ("<T, const N: usize = 4> x", "x"), ("< b { }", "b"), ("< b ) > c", "b"), ("<= b > c", "="), ("x <T>", "x")):
            with self.subTest(text=text):
                toks = ri.tokens(text)
                self.assertEqual(toks[ri.skip_generics(toks, 0)], rest)

    def test_every_enum_of_the_real_tree_is_seen(self):
        """What a plain search finds outside test code, the scan has; a scan that goes blind in some file is red here."""
        import re
        seen, lost = 0, []
        for f in ri.rust_files(WS, ("core", "plan", "runtime", "server", "std", "support")):
            text = (WS / f).read_text(encoding="utf-8")
            names = re.findall(r"^\s*(?:pub(?:\([^)]*\))? )?enum (\w+)", text, re.M)
            if names:
                scan = ri.Scan(ri.tokens(text))
                seen += len(scan.enums)
                lost += [f"{f}: {n}" for n in names if n not in scan.enums and not re.search(rf"#\[cfg\(test\)\]\s*(?:#\[[^\n]*\]\s*)*(?:pub(?:\([^)]*\))? )?enum {n}\b", text)]
        self.assertEqual(lost, [])
        self.assertGreater(seen, 200)


if __name__ == "__main__":
    unittest.main()
