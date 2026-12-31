"""Lint controls: class RawStreamInCapture (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import Base, module_of, siblings

RULE = "raw-stream-in-capture"
CONFIG = "config/lint-rules/raw-stream-in-capture.toml"
HOME = module_of("coral-driver-ffi", "pub fn matmul_call")


def plant(body: str) -> str:
    return ("\n#[allow(dead_code, reason = \"a planted control\")]\n"
            f"fn planted_raw(s: &DriverRuntime, record: bool) -> Result<(), VendorError> {{\n{body}\n}}\n")


class RawStreamInCapture(Base):
    """config/lint-rules/raw-stream-in-capture.toml (kind scoped_calls): a vendor call on the raw stream runs only inside a
    closure that `run_lib_call` runs, which records it in an open capture."""

    def test_a_direct_raw_stream_call_is_refused(self):
        # Negative control: the vendor call issued on the raw handle with no recording.
        self.t.append(HOME, plant("    let _ = s.raw_stream();\n    Ok(())"))
        self.only_vla(RULE, "planted_raw: `raw_stream()` called outside a closure that only `run_lib_call`")

    def test_an_unrecorded_arm_is_refused(self):
        # Negative control: a wrapper whose unrecorded arm runs the closure bare.
        self.t.append(HOME, plant("    let call = || { let _ = s.raw_stream(); Ok(()) };\n"
                                  "    if record {\n        unsafe { s.run_lib_call(call) }\n"
                                  "    } else {\n        call()\n    }"))
        self.only_vla(RULE, "in closure `call`, which line")

    def test_an_unrecorded_call_refused_in_capture_passes(self):
        # Must pass: the unrecorded arm through `run_unrecorded_lib_call`, which refuses the call while a capture is open.
        self.t.append(HOME, plant("    let call = || { let _ = s.raw_stream(); Ok(()) };\n"
                                  "    if record {\n        unsafe { s.run_lib_call(call) }\n"
                                  "    } else {\n        unsafe { s.run_unrecorded_lib_call(call) }\n    }"))
        self.assertEqual([e for e in self.t.vla(rules=siblings(RULE)) if f"[{RULE}]" in e], [])

    def test_a_carrier_called_bare_is_refused(self):
        # Negative control: a carrier (a thin raw-stream wrapper) called outside both wrappers.
        self.t.append(module_of("coral-driver-ffi", "fn library_call"),
                      "\n#[allow(dead_code, reason = \"a planted control\")]\nfn planted_bare(r: &CollEntries) "
                      "{ let _ = unsafe { r.library_call() }; }\n")
        self.only_vla(RULE, "planted_bare: `library_call()` called outside a closure")

    def test_a_recorded_call_passes(self):
        # Must pass: the closure only `run_lib_call` runs.
        self.t.append(HOME, plant("    let _ = record;\n"
                                  "    unsafe { s.run_lib_call(|| { let _ = s.raw_stream(); Ok(()) }) }"))
        self.assertEqual([e for e in self.t.vla(rules=siblings(RULE)) if f"[{RULE}]" in e], [])

    def test_a_fixed_function_must_leave_the_baseline(self):
        # Negative control: a baseline entry whose function no longer makes an unscoped call is a finding.
        cfg = (self.t.root / CONFIG).read_text()
        self.assertNotIn("allow =", cfg)
        self.t.write(CONFIG, cfg + f'allow = [{{ file = "{HOME}", item = "planted_gone" }}]\n')
        errs = [e for e in self.t.vla(rules=siblings(RULE)) if f"[{RULE}]" in e]
        self.assertTrue(any("allow entry `planted_gone` keeps out no finding" in e for e in errs), "\n".join(errs))
