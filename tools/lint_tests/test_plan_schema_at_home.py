"""Lint controls: class PlanSchemaAtHome (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import Base, crate_path

RULE = "plan-schema-at-home"
HOME = crate_path("coral-plan-ir", "src/program_types.rs")
DATA = crate_path("coral-plan-ir", "src/data.rs")
BACKEND = crate_path("coral-runtime-plugin", "src/plugin/backend.rs")
TARGET = crate_path("coral-runtime-plugin", "src/plugin/target.rs")
PLUGIN = crate_path("coral-runtime-plugin", "src/plugin/planted.rs")
NEW = crate_path("coral-plan-ir", "src/planted.rs")
OTHER = crate_path("coral-plan-verifier", "src/planted.rs")


class PlanSchemaAtHome(Base):
    """config/lint-rules/plan-schema-at-home.toml: of coral-plan-ir and of coral-runtime-plugin one file alone names coral-plan-schema."""

    def test_a_second_file_that_names_it_is_refused(self):
        # Negative controls: a file that is there and a new one, by a `use`, another name and a path in full.
        for file, code in self.cases((
            (DATA, "use coral_plan_schema::program::ProgramWire as Planted;"),
            (NEW, "use coral_plan_schema as planted;"),
            (NEW, "fn planted(w: &coral_plan_schema::program::ProgramWire) {}"),
            (TARGET, "use coral_plan_schema::program::ProgramWire as Planted;"),
            (PLUGIN, "fn planted(w: &coral_plan_schema::program::ProgramWire) {}"),
        )):
            with self.subTest(file=file, code=code):
                self.t.append(file, f"\n{code}\n") if file in (DATA, TARGET) else self.t.write(file, f"{code}\n")
                self.only_vla(RULE, file)

    def test_its_two_homes_and_another_crate_pass(self):
        for home in (HOME, BACKEND):
            self.t.append(home, "\nuse coral_plan_schema::program::ProgramWire as Planted;\n")
        self.t.write(OTHER, "use coral_plan_schema::program::ProgramWire;\n")
        self.assertEqual([e for e in self.t.vla(rules=(RULE,)) if RULE in str(e)], [])
