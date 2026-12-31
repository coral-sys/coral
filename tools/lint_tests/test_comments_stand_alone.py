"""Lint controls: class CommentsStandAlone (run by tools/test_lint.py; shared harness in lint_harness.py). A comment sends no
reader to our own requests, decisions or numbered sections: config/lint-rules/comments-stand-alone.toml."""

from __future__ import annotations

from lint_harness import Base, crate_path, rule_config, rule_of

RULE = "comments-stand-alone"
LIB = crate_path("coral-runtime-executor", "src/lib.rs")
# Each refused form, with the part of it that the finding names.
FORMS = {
    "(#25016: red for an hour)": "#25016", "since PR #758": "#758", "see issue 14570 for why": "issue 14570",
    "llm-eq#25016 says why": "llm-eq#25016", "github.com/uw-syfi/llm-eq/pull/25016": "llm-eq/pull/25016",
    "as D1226 decided": "D1226", "as D-845 decided": "D-845",
    "The validator (spec section 1.5).": "spec section 1.5", "the design, section 3, has it": "design, section 3",
    "docs/architecture.md, section 3": ".md, section 3", "It is section 4.2 of the guarantee.": "section 4.2 of the guarantee",
    "the guarantee (section 05) says": "section 05", "every op (section 3.6)": "section 3.6", "as in § 4": "§ 4",
    "OCP MX has it; the rest is spec section 2.1": "spec section 2.1",
}
ALLOWED = (
    "FP4 E2M1 (OCP MX section 5.3.3, table 5, by the rule of section 5.3)", "OFP8 section 5.1, tables 1 and 2",
    "IEEE 754-2019 section 5.10", "FIPS 180-4, section 6.2.2", "RFC 9110 section 15.5", "Implements section 2.2 of https://www.arxiv.org/pdf/2501.01005",
    "vllm-project/vllm#12345", "uw-syfi/verus-lint#135", "vLLM #12345", "vLLM's PR #12345", "FlashInfer's pull request 10900", "Verus issue 2981", "arXiv 2501.01005",
    "rows of sections 1, 3 and 2 wide", "`#[path]`, #1 of 3, colour #123456, f32 and D3D12", "docs/architecture.md says",
    "the legacy form is read now, and a freed page no longer",
)
# How each kind of file writes a comment: a new file, and what stands around the text.
KINDS = {
    f"{LIB.removesuffix('lib.rs')}planted.rs": ("//! {}\n/* {} */\npub fn f() {{}} // {}\n", (1, 2, 3)),
    "tools/planted.rs.txt": ("/// {}\nfn f() {{}}\n", (1,)),
    "tools/planted.py": ('"""{}"""\nX = 1  # {}\n\n\ndef f():\n    """One.\n\n    {}"""\n', (1, 2, 8)),
    "tools/planted.sh": ("#!/bin/sh\n# {}\nx=1 # {}\n", (2, 3)),
    "config/layers/planted.toml": ("# {}\na = 1  # {}\n", (1, 2)),
    "std/kernels/h100/kernels/planted/k.cu": ("// {}\nint a; /* {} */\n", (1, 2)),
    "std/kernels/h100/kernels/planted/k.cuh": ("// {}\n", (1,)),
    "std/kernels/mi210/kernels/planted/k.hip": ("// {}\n", (1,)),
    "std/kernels/mi210/kernels/planted/k.hpp": ("/*\n * {}\n */\n", (2,)),
}


class CommentsStandAlone(Base):
    def found(self) -> list[str]:
        """Every finding of the run, unfiltered."""
        self.t.whole = True  # an entry of `counts` names a file that the plant does not touch
        return self.new_findings((RULE,))

    def test_each_form_is_refused(self):
        self.t.write("tools/planted.py", "".join(f"# {f}\n\n" for f in FORMS))
        found = self.found()
        self.assertEqual({rule_of(e) for e in found}, {RULE}, found)
        for i, (form, named) in enumerate(FORMS.items()):
            at = [e for e in found if f"tools/planted.py:{2 * i + 1}:" in e]
            with self.subTest(form=form):
                self.assertTrue(any(f"`{named}`" in e for e in at), at)

    def test_each_kind_of_file_is_read(self):
        """One form in every place where a file of the kind can hold a comment."""
        for rel, (text, _) in KINDS.items():
            self.t.write(rel, text.format(*["as #25016 says"] * text.count("{}")))
        want = sorted(f"{rel}:{line}:" for rel, (_, lines) in KINDS.items() for line in lines)
        found = self.found()
        self.assertEqual({rule_of(e) for e in found}, {RULE}, found)
        self.assertEqual(sorted(w for w in want if any(w in e for e in found)), want)
        self.assertEqual(len(found), len(want), found)

    def test_a_form_over_two_lines_is_refused(self):
        self.t.append(LIB, "\n// The rule stands in the spec, section\n// 1.5, for all.\n")
        self.assertEqual(len(self.found()), 1)

    def test_what_stands_alone_or_names_an_outside_source_passes(self):  # positive control
        self.t.write("tools/planted.py", "".join(f"# {a}\n\n" for a in ALLOWED) + 'X = "#25016, spec section 1.5"\n')
        self.t.append(LIB, 'pub const PLANTED: &str = "#25016 // D1226";\n')
        self.t.write("std/kernels/h100/vendor/planted.h", "// #25016\n")
        self.t.write("std/kernels/h100/kernels/planted/UPSTREAM.toml", '[[file]]\npath = "up/k.cu"\n')
        self.t.write("std/kernels/h100/kernels/planted/up/k.cu", "// #25016\n")
        self.assertEqual(self.found(), [])

    def test_the_files_not_mended_yet_only_become_fewer(self):
        """One finding more in a counted file is refused."""
        for rel, n in list(rule_config(RULE).get("counts", {}).items())[:1]:
            self.t.append(rel, f"\n{'//' if rel.endswith(('.rs', '.cu', '.cuh')) else '#'} as #25016 says\n")
            self.assertTrue(any(f"holds {n + 1} findings, `counts` allows {n}" in e for e in self.found()))
