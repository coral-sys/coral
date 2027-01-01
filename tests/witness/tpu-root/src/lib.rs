//! coral-witness-tpu-root: what a session of the TPU's serving roots (`coral-shared-tpu` and
//! `coral-shared-tpu-v6e`) says of the programs on its chips, drawn from the roots' contracts
//! alone. The claim's page quotes it.
//!
//! It stands beside the roots and not in them: plain Rust calls a root, whose own words may name
//! nothing without a meaning (`check-api-safety`), and the words of a whole running session reach
//! the operators' `exp`, `sin`, `cos` and `pi`. No running code, and nothing that ships depends on
//! this crate.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "spec-only imports erased by plain cargo")
)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_variables,
        reason = "a ghost argument, read by proofs alone, erased by plain cargo"
    )
)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub mod deepseek4;
pub mod story;
pub mod texts;
pub mod together;

use coral_device_tpu::{CheckedPrograms, ChipKind, MeshDevices, MeshOpeners, MeshTarget, V5e, V6e};
#[cfg(verus_keep_ghost)]
use coral_device_tpu::{mesh_fits, mesh_pinned};
use coral_plan_ir::data::DeploymentData;
use coral_plan_schema::open::OpenConfig;
#[cfg(verus_keep_ghost)]
use coral_runtime_serving::opened::{devices_from, opened_by, plan_suits};
use coral_shared_tpu::{LmRunningSession, MeshV5e};
use coral_shared_tpu_v6e::MeshV6e;
use coral_device_tpu_vendor::TpuVendor;
use vstd::prelude::*;

verus! {

/// **A mesh that was opened for `c` to run plan `d` goes by programs that fit their launches in
/// `d`.** None of them cuts a value over the chips inside itself (`cut_inside`), and none copies
/// floats (`copies_floats`): so the plan says what each chip has. **And each runs the file that the
/// target's pins name for its text, compiled for chips of the kind `K`** (`mesh_pinned`). That a
/// program does what is said of it stays believed (assumption `xla-program-data`), and that the
/// file was compiled from the text (`xla-file-of-text`).
///
/// `opened_by` is the word of the claim: a session that is `claimed` has it of its own target, its
/// own plan and the devices that it runs on.
pub proof fn theorem_programs_fit<K: ChipKind>(
    t: MeshTarget<TpuVendor<K>, K>,
    f: CheckedPrograms,
    os: MeshOpeners<TpuVendor<K>>,
    devs: MeshDevices<TpuVendor<K>>,
    d: DeploymentData,
    c: OpenConfig,
)
    requires
        opened_by::<MeshTarget<TpuVendor<K>, K>>(t, f, os, devs, d, c),
    ensures
        forall|i: int| 0 <= i < devs.len() ==> mesh_fits::<TpuVendor<K>>(d, #[trigger] devs[i]),
        forall|i: int|
            0 <= i < devs.len() ==> mesh_pinned::<TpuVendor<K>, K>(t.pins(), #[trigger] devs[i]),
{
    reveal(devices_from);
    reveal(plan_suits);
    t.theorem_opened_fit(&f, &d, os, devs);
    t.theorem_opened_pinned(&f, devs.len(), os, devs);
}

/// The same of a running session on v5e chips: the files, the openers and the devices that it was
/// opened with for `c`.
pub proof fn theorem_v5e_session_programs_fit(s: &LmRunningSession<MeshV5e>, c: OpenConfig) -> (x: (
    CheckedPrograms,
    MeshOpeners<TpuVendor<V5e>>,
    MeshDevices<TpuVendor<V5e>>,
))
    requires
        s.opened_for(c),
    ensures
        opened_by::<MeshTarget<TpuVendor<V5e>, V5e>>(
            s.target(),
            x.0,
            x.1,
            x.2,
            s.session().execution_state().startup().served().raw(),
            c,
        ),
        forall|i: int|
            0 <= i < x.2.len() ==> mesh_fits::<TpuVendor<V5e>>(
                s.session().execution_state().startup().served().raw(),
                #[trigger] x.2[i],
            ),
        forall|i: int|
            0 <= i < x.2.len() ==> mesh_pinned::<TpuVendor<V5e>, V5e>(
                s.target().pins(),
                #[trigger] x.2[i],
            ),
{
    s.lemma_session();
    let x = s.session().lemma_opened_from(c);
    let d = s.session().execution_state().startup().served().raw();
    theorem_programs_fit(x.0, x.1, x.2, x.3, d, c);
    (x.1, x.2, x.3)
}

/// The same of a running session on v6e chips.
pub proof fn theorem_v6e_session_programs_fit(s: &LmRunningSession<MeshV6e>, c: OpenConfig) -> (x: (
    CheckedPrograms,
    MeshOpeners<TpuVendor<V6e>>,
    MeshDevices<TpuVendor<V6e>>,
))
    requires
        s.opened_for(c),
    ensures
        opened_by::<MeshTarget<TpuVendor<V6e>, V6e>>(
            s.target(),
            x.0,
            x.1,
            x.2,
            s.session().execution_state().startup().served().raw(),
            c,
        ),
        forall|i: int|
            0 <= i < x.2.len() ==> mesh_fits::<TpuVendor<V6e>>(
                s.session().execution_state().startup().served().raw(),
                #[trigger] x.2[i],
            ),
        forall|i: int|
            0 <= i < x.2.len() ==> mesh_pinned::<TpuVendor<V6e>, V6e>(
                s.target().pins(),
                #[trigger] x.2[i],
            ),
{
    s.lemma_session();
    let x = s.session().lemma_opened_from(c);
    let d = s.session().execution_state().startup().served().raw();
    theorem_programs_fit(x.0, x.1, x.2, x.3, d, c);
    (x.1, x.2, x.3)
}

} // verus!
