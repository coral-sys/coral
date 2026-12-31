# coral-control-evidence

## Role
The refusal controls' executed evidence. `control(site, variant, baseline, planted)` runs one negative control of a
refusal site: the baseline must be accepted and the planted change refused with exactly that variant. When
`CORAL_CONTROL_EVIDENCE` names a directory, it records the row `site, type-qualified variant, test`. No job collects the
rows and no tool reads them.

## Trust
Test code, outside the trusted base. It has no dependencies, so any crate holding refusal controls can name it as a
[dev-dependency], the trusted crates included. No crate reaches it through a normal edge (strata.toml `deny_reach`), so
it never compiles into a serving build.

## Entry points
`coral_control_evidence::{control, variant_key, variant_name, evidence_row, EVIDENCE_ENV}`.
