"""Lint controls: class SessionMakers (run by tools/test_lint.py; shared harness in lint_harness.py). Only the files that open a verified root make the session that a server runs:
config/lint-rules/session-makers.toml. That what they hand over is a root's: test_serving_surface.py (no root has a session of its own), test_zone_rules.py (ImplInVerus: no plain
crate has one) and test_boundary_layers.py (no plain crate links another checked one). That a listed target is an application: a doc-test of coral-cli (`openers`)."""

from __future__ import annotations

from lint_harness import Base, crate_path

RULE = "session-makers"
APP = crate_path("coral-llama31-mi210", "src/lib.rs")
MAKERS = [crate_path(name, "src/session.rs") for name in ("coral-server-device-h100", "coral-server-device-mi210", "coral-qwen36-h100-fp8", "coral-deepseek4-h100")]


class SessionMakers(Base):
    def test_a_session_made_elsewhere_is_refused(self):
        for text in self.cases(["coral_server_startup::LoadedSession::new(own, late)", "LoadedSession::new(own, late)", "<LoadedSession>::new(own, late)", "own.map(LoadedSession::new)"]):
            with self.subTest(text):
                self.t.append(APP, f"\nfn planted() {{ let _ = {text}; }}\n")
                self.only_vla(RULE, "LoadedSession::new")

    def test_its_type_goes_by_no_other_name(self):
        self.t.append(APP, "\nuse coral_server_startup::LoadedSession as PlantedSession;\nfn planted() { let _ = PlantedSession::new(own, late); }\n")
        self.only_vla(RULE, "LoadedSession")

    def test_each_file_of_the_list_makes_one(self):  # so none stands there that a reviewer need not look at
        rule = f"config/lint-rules/{RULE}.toml"
        for file in self.cases(MAKERS):
            with self.subTest(file):
                self.t.judges = (file,)
                self.t.edit(rule, f'"{file}"', '"none.rs"')
                self.only_vla(RULE, "LoadedSession::new")
