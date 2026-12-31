//! **The deployment goes through the real checks** (`one_opens`): the plan verifier with the
//! kernels that the library names, and the session's startup, which are proved code, run on the
//! plan data of `data::deployment`. When they accept it, everything that a session knows from its
//! startup holds of a startup of `one_d()`: that is this function's contract, and Verus proves it.
//! That they do accept it is no theorem: `tests/accepted.rs` runs the function and sees `true`.
//!
//! So a lemma may take a startup `o` with `startup_is(o)`. The origins and the checkpoint are the
//! caller's, and the checkpoint has a format of its own.
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_execution::session::{
        opened::leaf_shapes,
        opened_ok::{ctx_of, opened_ok},
        opened_plans::{kinds_opened, plans_opened},
        premises::rule_checked,
        producer::plans_accepted,
        serves::accepted,
    },
    coral_runtime_plugin::plugin::step_rule::rule_of_row,
    coral_plan_verifier::output_fact::output_fact_ok,
    coral_plan_ir::plugin::decode::DecodeSpec,
    coral_plan_ir::model::model_matches,
    coral_plan_devices::copy::copies_ok,
    coral_plan_dataflow::{
        entry_kinds::entry_kinds_known,
        std_stores::StdStores,
        kept_buffer_parts::buffer_parts_followed,
        kept_whole::{lasting_fits, lasting_stated},
        param_parts::parts_kept,
        kept_cache_writes::cache_writes_at_slots,
    },
    coral_plan_verifier::verify::{lemma_plan_rule_facts, name_facts, readout_facts, verified},
    super::{data::*, deploy::*, env::*},
    vstd::view::View as _,
};
use super::data::{deployment, model};
use super::plan_numbers::{LOAD_PLAN, OUTBOX, TOKEN_PLAN};
use super::linked::{Formats, OneLinked, OneOps, OneRule};
use coral_runtime_execution::session::startup::{VerifiedStartup, Sources};
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_kernel_host::fill::FillKernel;
use coral_plan_ir::bounds::check_input_bounds;
use coral_plan_ir::model::ModelData;
use coral_plan_verifier::output_fact::{output_fact, OutputFact};
use coral_plan_ir::data::DeploymentData;
use coral_plan_devices::contract_bytes::placed::OriginData;
use coral_plan_verifier::verify::verify_deployment;
use coral_runtime_plugin::plugin::backend::Backend;
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::StepRule;
pub use super::startup::*;
use vstd::prelude::*;

verus! {

/// Where the token plan hands its output to the host: exit fact 1, eight bytes from byte 0 of the
/// outbox, brought there by unit 4 and read by unit 5 on row 2.
pub open spec fn outbox_fact() -> OutputFact {
    OutputFact { exit: 1, unit: 5, writer: 4, host: 2, buffer: OUTBOX, at: 0, n: 1, width: 8 }
}

/// Whether two places of an output are the same.
pub(crate) fn same_fact(f: &OutputFact) -> (r: bool)
    ensures
        r ==> *f == outbox_fact(),
{
    f.exit == 1 && f.unit == 5 && f.writer == 4 && f.host == 2 && f.buffer == OUTBOX && f.at == 0
        && f.n == 1 && f.width == 8
}

/// **The deployment `on.0` goes through the plan verifier and the session's startup**, with `on.1`,
/// the origins of its contracts. `None`: one of them refused.
pub(crate) fn opened<'a, F: CheckpointFormat, B: Backend + 'a>(
    m: &'a ModelData,
    on: (&'a DeploymentData, &[Option<OriginData>]),
    files: &[CheckpointFile<F>],
    pins: &[[u8; 32]],
) -> (r: Option<Opens<'a, F, B>>)
    requires
        on.0.den() == one_d() && rows_right(on.0.policy),
    ensures
        r matches Some(o) ==> startup_is(o) && o.spec_opened_plans().units_own()
            && o.opened_from().files == files@,
        r matches Some(o) ==> o.served().raw() == *on.0,
{
    hide(one_d);
    let (d, origins) = on;
    let verified = verify_deployment::<OneLinked>(m, d, origins).ok()?;
    verified.declared_facts();
    proof {
        lemma_plan_rule_facts::<OneLinked>(verified.raw(), verified.keys());
    }
    let mut steps: u64 = 0;
    if check_input_bounds(d, &mut steps).is_err() {
        return None;
    }
    if d.plans.len() != 2 {
        return None;
    }
    let out = output_fact(d, TOKEN_PLAN, 5, &mut steps)?;
    if !same_fact(&out) {
        return None;
    }
    let from = Sources { load_plan: LOAD_PLAN, files, pins, row_shape: &[], arguments: &[] };
    let o = VerifiedStartup::<OneLinked, OneRule, F, B, FillKernel>::open::<_, ()>(
        verified,
        FillKernel,
        &from,
    ).ok()?;
    o.facts();
    let plans = o.plans();
    proof {
        reveal(plans_opened);
    }
    if !matches!(plans.plan(LOAD_PLAN).plan_invocation_kind(), InvocationKind::Load)
        || !matches!(plans.plan(TOKEN_PLAN).plan_invocation_kind(), InvocationKind::Tokens) {
        return None;
    }
    proof {
        lemma_env(*d);
        lemma_startup(o);
        from.lemma_view();
        assert(startup_is(o));
    }
    Some(o)
}

} // verus!
