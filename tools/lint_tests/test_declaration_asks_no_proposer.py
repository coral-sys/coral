"""Lint controls: class DeclarationAsksNoProposer (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import Base, crate_path

RULE = "declaration-asks-no-proposer"
DECLARED = crate_path("coral-plan-schema", "src/declared.rs")
TYPES = crate_path("coral-plan-schema", "src/contract_data.rs")
PART = crate_path("coral-kernel-contract-parts", "src/facts.rs")
PICKED = crate_path("coral-plan-contract-builders", "src/card.rs")
NAMES = crate_path("coral-plan-schema", "src/normal/names.rs")
HANDED = crate_path("coral-plan-kernel-declarations", "src/turned.rs")
ROW = crate_path("coral-plan-contract-builders", "src/variant.rs")
CARD = crate_path("coral-kernel-h100", "src/declared.rs")
MESH = crate_path("coral-kernel-tpu", "src/declared.rs")
MESH_HANDED = crate_path("coral-kernel-tpu-declarations", "src/lib.rs")


class DeclarationAsksNoProposer(Base):
    """config/lint-rules/declaration-asks-no-proposer.toml: nothing of a card's declaration is made by the code that writes a plan's contract."""

    def test_a_declaration_made_by_the_proposers_code_is_refused(self):
        # Negative controls: a file of plan/schema that the declaration goes through, and the crate and the table outside it, by a path in full, a `use`, another name and a whole module.
        for file, code in self.cases((
            (DECLARED, "fn planted(c: ContractWire) { let _ = crate::plan_numbers::filled; }"),
            (DECLARED, "use crate::contract_entry::{built as planted};"),
            (TYPES, "use crate::kernel::NeedWire as Planted;"),
            (TYPES, "use crate::*;"),
            (DECLARED, "use crate::data::PlanWire as Planted;"),
            (DECLARED, "use crate::binary::place as planted;"),
            (ROW, "use coral_plan_schema::contract_entry::EntryOrigin as Planted;"),
            (TYPES, "use super::kernel::NeedWire as Planted;"),
            (DECLARED, "fn planted(c: ContractWire) { let _ = super::plan_numbers::filled; }"),
            (NAMES, "use super::super::origin as planted;"),
            (PICKED, "use coral_plan_schema::text_read::TextRead as Planted;"),
            (HANDED, "use coral_plan_schema::origin::DeclarationOriginWire as Planted;"),
            (CARD, "use coral_plan_schema::plan_numbers as planted;"),
            (PICKED, "use coral_plan_schema::contract_form::digested as planted;"),
            (DECLARED, "use crate::contract_form::digested as planted;"),
            (PART, "use crate::need::joins_its_parts as planted;"),
            (CARD, "use coral_kernel_contract_parts::need::joins_its_parts as planted;"),
            (MESH, "use coral_plan_schema::plan_numbers as planted;"),
            (MESH_HANDED, "use coral_plan_schema::contract_entry::EntryOrigin as Planted;"),
        )):
            with self.subTest(file=file, code=code):
                self.t.append(file, f"\n{code}\n")
                self.only_vla(RULE, file)
