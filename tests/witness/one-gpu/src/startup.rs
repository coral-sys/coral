//! **Verified startup of the deployment and what it proves** (`one_opens`), from the checks that
//! `opens` runs: one text for each example.
use super::opens::*;
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_execution::session::{
        opened::{leaf_shapes, LeafShapes},
        opened_ok::{ctx_of, opened_ok},
        opened_plans::{kinds_opened, plans_opened, OpenedPlans},
        premises::rule_checked,
        producer::plans_accepted,
        serves::accepted,
    },
    coral_plan_verifier::output_fact::output_fact_ok,
    coral_decode_rules::token::rule::{kind_count, lemma_token_links, steps_in},
    coral_runtime_plugin::plugin::step_rule::rule_of_row,
    coral_plan_ir::plugin::decode::DecodeSpec,
    coral_plan_ir::{data::DeploymentData, model::model_matches},
    coral_runtime_table_checks::session_library::SessionLibrary,
    coral_runtime_plugin::plugin::backend::HostKernel,
    coral_spec::serving::links::LinksV,
    coral_spec::model::value::RuleIx,
    coral_plan_ir::served_rewrite::operators_linked,
    coral_plan_devices::{copy::copies_ok, declared::all_declared},
    coral_plan_dataflow::{
        entry_kinds::entry_kinds_known,
        stores::KeepsStores,
        kept_buffer_parts::buffer_parts_followed,
        kept_whole::{lasting_fits, lasting_stated},
        param_parts::parts_kept,
        kept_cache_writes::cache_writes_at_slots,
    },
    coral_plan_verifier::verify::{name_facts, readout_facts, verified, VerifiedDeployment},
    super::{data::*, deploy::*, env::*, size::*},
    vstd::view::View as _,
};
use super::data::{deployment, model};
#[cfg(verus_keep_ghost)]
use super::plan_numbers::{LOAD_PLAN, TOKEN_PLAN};
use super::linked::{Formats, OneLinked, OneOps, OneRule};
use coral_runtime_execution::session::startup::{VerifiedStartup, Sources};
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_kernel_host::fill::FillKernel;
use coral_plan_ir::bounds::check_input_bounds;
use coral_plan_ir::model::ModelData;
use coral_plan_verifier::output_fact::{output_fact, OutputFact};
use coral_plan_devices::contract_bytes::placed::OriginData;
use coral_plan_verifier::verify::verify_deployment;
use coral_runtime_plugin::plugin::backend::Backend;
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::StepRule;
use vstd::prelude::*;

verus! {

/// A startup of the deployment.
pub type Opens<'a, F, B> = VerifiedStartup<'a, OneLinked, OneRule, F, B, FillKernel>;

/// **What a session knows of its startup, at a startup of this deployment.**
pub open spec fn startup_is<'a, F: CheckpointFormat, B: Backend>(o: Opens<'a, F, B>) -> bool {
    let (v, rule, from) = (o.served(), o.step_rule(), o.opened_from());
    let leaves = (
        OneRule::links(rule.words()),
        leaf_shapes::<OneOps, OneRule>(rule, from.row_shape),
    );
    // It is this deployment, with this meaning, rule and load plan.
    &&& v.raw().den() == one_d() && v.d() == one_d() && v.pe() == one_env() && rows_right(
        v.raw().policy,
    )
    &&& rule.words() == one_words() && rule.width() == rule_width() && from.load_plan
        == LOAD_PLAN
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
        && operators_linked::<OneOps>(v.raw(), v.pe().policy)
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
    &&& o.spec_opened_plans().spec_plans().len() == 2
        && o.spec_opened_plans().spec_plans()[LOAD_PLAN as int].spec_plan_invocation_kind() is Load
        && o.spec_opened_plans().spec_plans()[TOKEN_PLAN as int].spec_plan_invocation_kind() is Tokens
    // Where the token leaves the plan.
    &&& output_fact_ok(one_d(), TOKEN_PLAN as nat, node_id(5), outbox_fact())
}

/// The rule's words name no kind of value.
pub(crate) proof fn lemma_no_kinds(rule: OneRule)
    requires
        rule.words() == one_words(),
    ensures
        OneRule::links(rule.words()).aux_input_kinds.len() == 0,
{
    rule.lemma_reads();
    assert(17 <= one_words().len() <= 18 && kind_count(one_words()) == 0);
    lemma_token_links(one_words());
}

/// The rule of the deployment's one decode row has the row's words, and so its width.
proof fn lemma_rule_words(d: DeploymentData, rule: OneRule, ix: RuleIx)
    requires
        rows_right(d.policy) && rule_of_row::<OneOps, OneRule>(d, rule, ix),
    ensures
        rule.words() == one_words() && rule.width() == rule_width(),
{
    assert(row_is(d.policy.decode@[0], (rule_name(), one_words())));
    lemma_steps_named();
    rule.lemma_width();
}

/// The words of the step rule name as many steps a record as the rule is wide.
proof fn lemma_steps_named()
    ensures
        steps_in(one_words()) == rule_width(),
{
}

/// The plan that opened to the load kind is the load plan. It is said of every library, so that no
/// word of this one's is read here.
proof fn lemma_load_plan<'a, F: CheckpointFormat, L: SessionLibrary, B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    v: VerifiedDeployment<'a, L>,
    k: K,
    load: int,
    ck: (Seq<CheckpointFile<F>>, Seq<[u8; 32]>),
    leaves: (LinksV, LeafShapes),
)
    requires
        plans_opened::<F, L, B, K>(o, v, k, load, ck, leaves),
        LOAD_PLAN < o.spec_plans().len()
            && o.spec_plans()[LOAD_PLAN as int].spec_plan_invocation_kind() is Load,
    ensures
        load == LOAD_PLAN,
{
    reveal(plans_opened);
    reveal(kinds_opened);
}

/// The facts of a startup whose load plan opened to the load kind: the load plan is `LOAD_PLAN`,
/// and the rule's words are the row's.
pub(crate) proof fn lemma_startup<'a, F: CheckpointFormat, B: Backend>(o: Opens<'a, F, B>)
    requires
        rows_right(o.served().raw().policy),
        rule_of_row::<OneOps, OneRule>(o.served().raw(), o.step_rule(), o.spec_rule_index()),
        plans_opened::<F, OneLinked, B, FillKernel>(
            o.spec_opened_plans(),
            o.served(),
            o.host_kernel(),
            o.opened_from().load_plan,
            (o.opened_from().files, o.opened_from().pins),
            (
                OneRule::links(o.step_rule().words()),
                leaf_shapes::<OneOps, OneRule>(o.step_rule(), o.opened_from().row_shape),
            ),
        ),
        o.spec_opened_plans().spec_plans().len() == 2
            && o.spec_opened_plans().spec_plans()[LOAD_PLAN as int].spec_plan_invocation_kind() is Load,
    ensures
        o.opened_from().load_plan == LOAD_PLAN,
        o.step_rule().words() == one_words() && o.step_rule().width() == rule_width(),
{
    let (v, rule, from) = (o.served(), o.step_rule(), o.opened_from());
    let leaves = (
        OneRule::links(rule.words()),
        leaf_shapes::<OneOps, OneRule>(rule, from.row_shape),
    );
    lemma_load_plan::<F, OneLinked, B, FillKernel>(
        o.spec_opened_plans(),
        v,
        o.host_kernel(),
        from.load_plan,
        (from.files, from.pins),
        leaves,
    );
    lemma_rule_words(v.raw(), rule, o.spec_rule_index());
}

/// **Runs the plan verifier, the check of the kernels and the session's startup on the
/// deployment.** `true`: they accepted it, and there is a startup of `one_d()` of which all that
/// they check holds.
pub fn one_opens<F: CheckpointFormat, B: Backend>(
    origins: &[Option<OriginData>],
    files: &[CheckpointFile<F>],
    pins: &[[u8; 32]],
) -> (r: bool)
    ensures
        r ==> exists|o: Opens<'static, F, B>| #[trigger] startup_is(o),
{
    hide(one_d);
    let (d, m) = (deployment(), model());
    opened::<F, B>(&m, (&d, origins), files, pins).is_some()
}

} // verus!
