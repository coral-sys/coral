//! **The deployment goes through the real checks** (`one_opens`): the plan verifier with what
//! `kernels` declares, and the session's startup, which are proved code, run on the plan data of
//! `data::deployment`. When they accept it, everything that a session knows from its startup holds
//! of a startup of `one_d()`: that is this function's contract, and Verus proves it. That they do
//! accept it is no theorem: a test runs the function and sees `true`.
//!
//! So a lemma may take a startup `o` with `startup_is(o)`. The checkpoint and what is said of where
//! the contracts come from are the caller's: the test takes `kernels::origins`, and its checkpoint
//! is one array in a real file format. The kernel is made up, and so is what is declared of it
//! (`kernels`).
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
    coral_plan_devices::{copy::copies_ok, declared::all_declared},
    coral_plan_dataflow::{
        entry_kinds::entry_kinds_known,
        stores::KeepsStores,
        kept_buffer_parts::buffer_parts_followed,
        kept_whole::{lasting_fits, lasting_stated},
        param_parts::parts_kept,
        kept_cache_writes::cache_writes_at_slots,
    },
    coral_plan_verifier::verify::{lemma_plan_rule_facts, name_facts, readout_facts, verified},
    super::{deploy::one_d, env::*},
    crate::model::block_words,
    coral_decode_rules::block::graph::{node, round_links},
    vstd::view::View as _,
};
use super::data::*;
use super::linked::{Formats, OneLinked, OneOps, OneRule};
use coral_runtime_execution::session::startup::{VerifiedStartup, Sources};
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_kernel_host::fill::FillKernel;
use coral_plan_ir::bounds::check_input_bounds;
use coral_plan_ir::model::ModelData;
use coral_plan_verifier::output_fact::{output_fact, OutputFact};
use coral_plan_devices::contract_bytes::placed::OriginData;
use coral_plan_verifier::verify::verify_deployment;
use coral_plan_ir::data::DeploymentData;
use coral_runtime_plugin::plugin::backend::Backend;
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::StepRule;
use vstd::prelude::*;

verus! {

/// Where a round hands its block to the host: exit fact 3, two words of four bytes from byte 0 of
/// the outbox (3), brought there by unit 1 and read by unit 2 on row 2.
pub open spec fn outbox_fact() -> OutputFact {
    OutputFact { exit: 3, unit: 2, writer: 1, host: 2, buffer: 3, at: 0, n: 2, width: 4 }
}

/// A startup of the deployment.
pub(crate) type Opens<'a, F, B> = VerifiedStartup<'a, OneLinked, OneRule, F, B, FillKernel>;

/// **What a session knows of its startup, at a startup of this deployment.**
pub open spec fn startup_is<'a, F: CheckpointFormat, B: Backend>(o: Opens<'a, F, B>) -> bool {
    let (v, rule, from) = (o.served(), o.step_rule(), o.opened_from());
    let leaves = (
        <OneRule as DecodeSpec<OneOps>>::links(<OneRule as DecodeSpec<OneOps>>::words(&rule)),
        leaf_shapes::<OneOps, OneRule>(rule, from.row_shape),
    );
    // It is this deployment, with this meaning, rule and load plan.
    &&& v.raw().den() == one_d() && v.d() == one_d() && v.pe() == one_env() && rows_right(
        v.raw().policy,
    )
    &&& <OneRule as DecodeSpec<OneOps>>::words(&rule) == block_words() && from.load_plan
        == 2
    // What the plan verifier found.
    &&& accepted::<OneLinked, OneRule>(v, rule) && rule_checked::<OneOps, OneRule>(
        v.d(),
        v.pe(),
        rule,
    )
    &&& verified(v.d(), v.pe()) && readout_facts(v.raw()) && name_facts(v.raw(), v.keys())
        && plans_accepted(v.raw(), v.pe())
    &&& parts_kept(v.raw()) && buffer_parts_followed(v.raw(), v.keys().parts)
        && cache_writes_at_slots(v.raw()) && entry_kinds_known::<
        <OneLinked as KeepsStores>::Stores,
    >(v.raw())
    &&& lasting_stated(v.raw()) && lasting_fits(v.raw()) && model_matches(v.model(), v.raw())
    &&& copies_ok(v.raw()) && all_declared::<OneLinked>(
        v.raw(),
    )
    // What verified startup found.
    &&& o.spec_opened_plans().spec_checked_checkpoint().checked::<F, Formats>(
        v.model(),
        v.raw(),
        from.load_plan,
        from.files,
        from.pins,
    )
    &&& plans_opened::<F, OneLinked, B, FillKernel>(
        o.spec_opened_plans(),
        v,
        o.host_kernel(),
        from.load_plan,
        (from.files, from.pins),
        leaves,
    )
    &&& opened_ok::<B, FillKernel>(
        o.spec_opened_plans(),
        ctx_of(v, from.load_plan, leaves),
        o.host_kernel(),
    )
    &&& o.spec_opened_plans().spec_plans().len() == 3
        && o.spec_opened_plans().spec_plans()[0].spec_plan_invocation_kind() is TakesInput
        && o.spec_opened_plans().spec_plans()[1].spec_plan_invocation_kind() is RunsStep
    &&& o.spec_opened_plans().spec_plans()[2].spec_plan_invocation_kind() is Load
    // Where the block leaves the plan.
    &&& output_fact_ok(one_d(), 1, node(4), outbox_fact())
}

/// Whether two places of an output are the same.
fn same_fact(f: &OutputFact) -> (r: bool)
    ensures
        r ==> *f == outbox_fact(),
{
    f.exit == 3 && f.unit == 2 && f.writer == 1 && f.host == 2 && f.buffer == 3 && f.at == 0 && f.n
        == 2 && f.width == 4
}

/// The rule has no kind of value.
pub(crate) proof fn lemma_no_kinds(rule: OneRule)
    ensures
        <OneRule as DecodeSpec<OneOps>>::links(
            <OneRule as DecodeSpec<OneOps>>::words(&rule),
        ).aux_input_kinds.len() == 0,
{
    reveal(round_links);
}

/// The facts of a startup whose load plan opened to the load kind: the load plan is plan 2, and the
/// rule's words are the row's.
proof fn lemma_startup<'a, F: CheckpointFormat, B: Backend>(o: Opens<'a, F, B>)
    requires
        o.served().raw().den() == one_d() && rows_right(o.served().raw().policy),
        rule_of_row::<OneOps, OneRule>(o.served().raw(), o.step_rule(), o.spec_rule_index()),
        plans_opened::<F, OneLinked, B, FillKernel>(
            o.spec_opened_plans(),
            o.served(),
            o.host_kernel(),
            o.opened_from().load_plan,
            (o.opened_from().files, o.opened_from().pins),
            (
                <OneRule as DecodeSpec<OneOps>>::links(
                    <OneRule as DecodeSpec<OneOps>>::words(&o.step_rule()),
                ),
                leaf_shapes::<OneOps, OneRule>(o.step_rule(), o.opened_from().row_shape),
            ),
        ),
        o.spec_opened_plans().spec_plans().len() == 3
            && o.spec_opened_plans().spec_plans()[2].spec_plan_invocation_kind() is Load,
    ensures
        o.opened_from().load_plan == 2,
        <OneRule as DecodeSpec<OneOps>>::words(&o.step_rule()) == block_words(),
{
    reveal(plans_opened);
    reveal(kinds_opened);
    assert(o.spec_opened_plans().spec_plans()[2].spec_plan_invocation_kind() is Load);
    assert(rule_spec(o.served().raw().policy.decode@[0]));
}

/// **The deployment `d` goes through the plan verifier and the session's startup**; `origins` says
/// of each contract from which declaration it comes. `None`: one of them refused.
pub(crate) fn opened<'a, F: CheckpointFormat, B: Backend + 'a>(
    m: &'a ModelData,
    d: &'a DeploymentData,
    origins: &[Option<OriginData>],
    files: &[CheckpointFile<F>],
    pins: &[[u8; 32]],
) -> (r: Option<Opens<'a, F, B>>)
    requires
        d.den() == one_d() && rows_right(d.policy),
    ensures
        r matches Some(o) ==> startup_is(o) && o.spec_opened_plans().units_own()
            && o.opened_from().files == files@,
        r matches Some(o) ==> o.served().raw() == *d,
{
    let verified = verify_deployment::<OneLinked>(m, d, origins).ok()?;
    verified.declared_facts();
    proof {
        lemma_plan_rule_facts::<OneLinked>(verified.raw(), verified.keys());
    }
    let mut steps: u64 = 0;
    if check_input_bounds(d, &mut steps).is_err() {
        return None;
    }
    if d.plans.len() != 3 {
        return None;
    }
    let out = output_fact(d, 1, 4, &mut steps)?;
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
    if !matches!(plans.plan(0).plan_invocation_kind(), InvocationKind::TakesInput)
        || !matches!(plans.plan(1).plan_invocation_kind(), InvocationKind::RunsStep) {
        return None;
    }
    if !matches!(plans.plan(2).plan_invocation_kind(), InvocationKind::Load) {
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

/// **Runs the plan verifier, the check of the kernels' declarations and the session's startup on
/// the deployment.** `true`: they accepted it, and there is a startup of `one_d()` of which all
/// that they check holds.
pub fn one_opens<F: CheckpointFormat, B: Backend>(
    origins: &[Option<OriginData>],
    files: &[CheckpointFile<F>],
    pins: &[[u8; 32]],
) -> (r: bool)
    ensures
        r ==> exists|o: Opens<'static, F, B>| #[trigger] startup_is(o),
{
    let (d, m) = (deployment(), model());
    opened::<F, B>(&m, &d, origins, files, pins).is_some()
}

} // verus!
