//! **What a session holds from its startup on** (`VerifiedStartup`): the verified deployment, the
//! step rule made from its decode table (`open_rule`), the links of that rule, the host kernel, and
//! the plans opened with those links (`open_plans`). One value holds them all, so the leaves whose
//! lengths were checked (`leaves_fit`) are those of the rule that runs, and not of another rule's
//! links. `VerifiedStartup::facts` gives the session's proofs their facts of verified startup.
use super::names::edges::{check_edges, EdgeRefused};
#[cfg(verus_keep_ghost)]
use coral_plan_units::group_inputs::no_group_read;
#[cfg(verus_keep_ghost)]
use super::names::edges::edges_fit;
use super::names::every_plan::{check_plans, PlanRefused};
use super::names::readers::check_readers;
#[cfg(verus_keep_ghost)]
use super::names::readers::readers_serve;
#[cfg(verus_keep_ghost)]
use super::names::every_plan::{plan_serves, plans_serve};
use super::opened_plans::{open_plans, OpenRefusal, OpenedPlans};
#[cfg(verus_keep_ghost)]
use super::opened::leaf_shapes;
#[cfg(verus_keep_ghost)]
use super::opened_ok::{ctx_of, lemma_opened_ok, opened_ok};
#[cfg(verus_keep_ghost)]
use super::opened_plans::{
    kept_apart::one_place_each, lemma_plans_moved, plans_opened,
    states_named_by_record::states_named_by_record, units_listed,
};
#[cfg(verus_keep_ghost)]
use super::opened_rule::{lemma_opened_rule_checked, no_last_picks, width_opens};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::rule_of_row;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::states_by_rows::states_named_by_rows;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_picks::picks_followed;
use super::leaves_given::plain_places;
use super::opened_rule::{open_rule, RuleRefusal};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::reference_node_id;
use coral_graph_ir::ids::NodeIx;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::plain_place;
#[cfg(verus_keep_ghost)]
use super::premises::rule_checked;
#[cfg(verus_keep_ghost)]
use super::producer::plans_accepted;
#[cfg(verus_keep_ghost)]
use super::serves::{accepted, lemma_accepted, lemma_accepted_plans};
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_spec::model::value::RuleIx;
use coral_plan_ir::each_part::{CheckExecutor, Sequential};
use coral_plan_ir::plugin::decode::DecodeAt;
use coral_plan_ir::plugin::links::Links;
use coral_plan_units::group_inputs::{check_no_group_read, GroupInput};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::aux_inputs::all_meant;
use coral_runtime_plugin::plugin::aux_inputs::check_formats;
use coral_plan_units::window_stages::{check_windows_held, SourceNotHeld};
use coral_runtime_table_checks::session_library::SessionLibrary;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::stores::StoreList;
use coral_plan_dataflow::table_writer::NamedArguments;
use coral_plan_verifier::verify::VerifiedDeployment;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::model::model_matches;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::served_rewrite::operators_linked;
#[cfg(verus_keep_ghost)]
use coral_plan_units::window_stages::windows_held;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    entry_kinds::entry_kinds_known,
    kept_buffer_parts::buffer_parts_followed,
    kept_whole::{lasting_fits, lasting_stated},
    param_parts::parts_kept,
    kept_cells_kind::kept_cells,
    kept_cache_writes::cache_writes_at_slots,
};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::{lemma_plan_rule_facts, name_facts, readout_facts, verified};
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel, HostKernelIn};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
use coral_runtime_plugin::plugin::StepRule;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::stages_apart;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
use std::sync::Arc;
use vstd::prelude::*;

pub mod counts;
pub mod fed_token;
pub mod step_facts;

use counts::{CountRefused, PlanCounts};
use fed_token::{check_fed_token, FedOutputRefused};
#[cfg(verus_keep_ghost)]
use fed_token::fed_token_ok;
pub use refusal::VerifiedStartupError;
use step_facts::StepFacts;

/// Why a deployment was not opened. It is a module of its own because Verus generates undocumented
/// accessors for variants with data, and only this module allows them.
mod refusal {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use super::{
        CountRefused, EdgeRefused, FedOutputRefused, GroupInput, OpenRefusal, PlanRefused,
        RuleRefusal, SourceNotHeld,
    };
    use coral_plan_ir::word_join::JoinRefusal;
    use vstd::prelude::*;

    verus! {

/// Why a deployment was not opened.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VerifiedStartupError {
    /// The decode table gives no rule of the session's kind, or one that the session does not serve
    /// (`open_rule`).
    Rule(RuleRefusal),
    /// An input reads its step's whole group, and the rule has no kind of value whose rows are
    /// computed together, so nothing says which rows form a group (`check_no_group_read`).
    Group(GroupInput),
    /// Values of this kind may have bytes without a meaning, as in a float format, so nothing
    /// could be said of what a step holds that takes one in (`check_formats`).
    Format(usize),
    /// A node reads over a window something that an earlier step may not hold
    /// (`check_windows_held`).
    Windows(SourceNotHeld),
    /// A plan takes in a token on the device, and the token reaches a value by another way than the
    /// node that takes it in (`check_join_apart`).
    Join(JoinRefusal),
    /// A plan computes the token of a later step and does not promise that it leaves one number for
    /// it, in one place (`check_fed_outputs_promised`).
    FedOutput(FedOutputRefused),
    /// The key of a port stands for another edge than the rule's (`check_edges`).
    Edges(EdgeRefused),
    /// The checkpoint, the length of a client leaf, or a plan was refused (`open_plans`).
    Plans(OpenRefusal),
    /// A stage does not serve what the records of a plan name with it (`check_plans`).
    Stages(PlanRefused),
    /// A leaf that the rule cannot give a value, or a plan that hands over its output in words
    /// that are not integers or that its one host read does not read (`StepFacts::find`).
    Outputs,
    /// A plan whose devices may decide differently, and the host would not hear of it
    /// (`PlanCounts::find`).
    Counts(CountRefused),
}

} // verus!
    /// What the check found, in its `Debug` form, such as `Places { plan: 0, why: ExitIndex }`, or
/// the name of the check if it found nothing more to say. It contains only numbers and names of
/// the plan.
impl core::fmt::Display for VerifiedStartupError {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            match self {
                VerifiedStartupError::Rule(x) => write!(f, "{x:?}"),
                VerifiedStartupError::Group(x) => write!(f, "{x:?}"),
                VerifiedStartupError::Format(_) => write!(f, "{self:?}"),
                VerifiedStartupError::Windows(x) => write!(f, "{x:?}"),
                VerifiedStartupError::Join(x) => write!(f, "{x:?}"),
                VerifiedStartupError::FedOutput(x) => write!(f, "{x:?}"),
                VerifiedStartupError::Edges(x) => write!(f, "{x:?}"),
                VerifiedStartupError::Plans(x) => write!(f, "{x:?}"),
                VerifiedStartupError::Stages(x) => write!(f, "{x:?}"),
                VerifiedStartupError::Outputs => write!(f, "{self:?}"),
                VerifiedStartupError::Counts(x) => write!(f, "{x:?}"),
            }
        }
    }
}

verus! {

/// The checkpoint that a session serves from, and what its plans do not say.
pub struct Sources<'c, F: CheckpointFormat> {
    /// The plan that loads the weights.
    pub load_plan: usize,
    /// The checkpoint's files.
    pub files: &'c [CheckpointFile<F>],
    /// The digest that each file must have.
    pub pins: &'c [[u8; 32]],
    /// The shape of one row of a request's input.
    pub row_shape: &'c [u64],
    /// Where the kernels that the library's writer of tables knows take their arguments. These are
    /// hints that no proof relies on.
    pub arguments: &'c [NamedArguments],
}

/// What a session was opened from.
pub ghost struct GhostStartupInputs<F: CheckpointFormat> {
    /// The plan that loads the weights.
    pub load_plan: int,
    /// The checkpoint's files.
    pub files: Seq<CheckpointFile<F>>,
    /// The digest that each file must have.
    pub pins: Seq<[u8; 32]>,
    /// The shape of one row of a request's input.
    pub row_shape: Seq<nat>,
}

impl<F: CheckpointFormat> Sources<'_, F> {
    /// The sources as a specification reads them.
    pub closed spec fn view(&self) -> GhostStartupInputs<F> {
        GhostStartupInputs {
            load_plan: self.load_plan as int,
            files: self.files@,
            pins: self.pins@,
            row_shape: nats(self.row_shape@),
        }
    }

    /// The fields of the view.
    pub proof fn lemma_view(&self)
        ensures
            self@.load_plan == self.load_plan && self@.files == self.files@ && self@.pins
                == self.pins@ && self@.row_shape == nats(self.row_shape@),
    {
    }
}

/// A copy of `x`.
fn copy_pins(x: &[[u8; 32]]) -> (r: Vec<[u8; 32]>)
    ensures
        r@ == x@,
{
    let mut v: Vec<[u8; 32]> = Vec::with_capacity(x.len());
    let mut i: usize = 0;
    while i < x.len()
        invariant
            i == v@.len() && i <= x@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] v@[j] == x@[j],
        decreases x@.len() - i,
    {
        v.push(x[i]);
        i += 1;
    }
    proof {
        assert(v@ =~= x@);
    }
    v
}

/// A copy of `x`. These are hints, so nothing is ensured of them.
fn copy_named_arguments(x: &[NamedArguments]) -> (r: Vec<NamedArguments>) {
    let mut v: Vec<NamedArguments> = Vec::with_capacity(x.len());
    let mut i: usize = 0;
    while i < x.len()
        decreases x@.len() - i,
    {
        v.push(NamedArguments { digest: x[i].digest, places: x[i].places });
        i += 1;
    }
    v
}

/// What a session holds from its startup on.
pub struct VerifiedStartup<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> {
    /// The accepted deployment. The threads that open the plans share it, the links and the kernel.
    deployment: Arc<VerifiedDeployment<'a, L>>,
    /// The step rule. The engine holds the only one (`take_rule`).
    #[allow(dead_code, reason = "ghost: only the proofs read it")]
    rule: Ghost<R>,
    /// The step rule, until the engine takes it.
    made: Option<R>,
    rule_index: RuleIx,
    links: Arc<Links>,
    kernel: Arc<K>,
    plans: OpenedPlans<K::Unit>,
    /// What the steps read again and again, computed once.
    step: StepFacts,
    /// Where the counts stand by which the host hears that the devices decided alike.
    counts: PlanCounts,
    /// The leaves that the rule gives the steps' positions.
    places: Vec<NodeIx>,
    /// The digest that each checkpoint file must have, for the load.
    pins: Vec<[u8; 32]>,
    /// The shape of one row of a request's input.
    row_shape: Vec<u64>,
    /// Where the kernels that the library's writer of tables knows take their arguments.
    arguments: Vec<NamedArguments>,
    /// What it was opened from.
    #[allow(dead_code, reason = "ghost: only the invariant reads it")]
    from: Ghost<GhostStartupInputs<F>>,
    device: core::marker::PhantomData<B>,
}

/// The rule has a kind of value whose rows are computed together. Those rows are the session's
/// groups, and each group is one value of its request.
// verus-lint: allow(no-new-open-spec): one look over the rule's kinds
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn groups_said(l: LinksV) -> bool {
    exists|k: int|
        0 <= k < l.aux_input_kinds.len() && ((#[trigger] l.aux_input_kinds[k]).places matches Some(
            p,
        ) && p.together)
}

/// Decides `groups_said`. A false answer proves nothing.
fn says_groups(l: &Links) -> (b: bool)
    ensures
        b ==> groups_said(l@),
{
    let mut k: usize = 0;
    while k < l.aux_input_kinds.len()
        decreases l.aux_input_kinds@.len() - k,
    {
        if let Some(p) = &l.aux_input_kinds[k].places {
            if p.together {
                assert(l@.aux_input_kinds[k as int] == l.aux_input_kinds@[k as int]@);
                return true;
            }
        }
        k += 1;
    }
    false
}

impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> VerifiedStartup<'a, L, R, F, B, K> {
    /// What every value of this type satisfies.
    #[verifier::type_invariant]
    closed spec fn inv(&self) -> bool {
        &&& self.made matches Some(x) ==> x == self.rule@
        &&& rule_of_row::<L::Ops, R>(self.deployment.raw(), self.rule@, self.rule_index)
        &&& rule_checked::<L::Ops, R>(self.deployment.d(), self.deployment.pe(), self.rule@)
        &&& width_opens(self.rule@.width(), self.links@) && stages_apart(self.links@)
        &&& self.links@ == R::links(self.rule@.words())
        &&& self.step.right(
            self.deployment.d(),
            self.deployment.pe().codecs,
            self.links@,
            self.plans,
        )
        &&& self.counts.right(self.deployment.raw(), self.deployment.pe(), self.plans)
        &&& forall|j: int|
            0 <= j < self.places@.len() ==> plain_place::<L::Ops, R>(
                self.rule@,
                reference_node_id((#[trigger] self.places@[j]).0),
            )
        &&& self.pins@ == self.from@.pins && nats(self.row_shape@) == self.from@.row_shape
        &&& windows_held(optimized_graph(self.deployment.d()), self.links@) && (groups_said(
            self.links@,
        ) || no_group_read(self.deployment.d().reference_graph)) && all_meant(self.links@)
        &&& fed_token_ok(self.deployment.pe().codecs, self.deployment.d(), self.links@)
        &&& edges_fit(
            self.deployment.d(),
            self.deployment.keys().parts,
            self.links@,
            self.from@.load_plan,
        )
        &&& plans_serve(self.plans.spec_plans(), self.deployment.keys(), self.links@)
        &&& readers_serve(
            self.deployment.raw(),
            self.plans.spec_plans(),
            self.deployment.keys(),
            self.links@,
        )
        &&& self.links@.feed is None ==> no_last_picks(self.deployment.raw())
        &&& self.links@.across != self.links@.input_edge ==> states_named_by_rows::<L::Kinds>(
            self.deployment.raw(),
        )
        &&& entry_kinds_known::<L::Stores>(self.deployment.raw())
            && <L::Stores as StoreList>::all_kept(
            self.deployment.raw(),
            self.deployment.keys().parts,
        )
        &&& plans_opened::<F, L, B, K>(
            self.plans,
            *self.deployment,
            *self.kernel,
            self.from@.load_plan,
            (self.from@.files, self.from@.pins),
            (self.links@, leaf_shapes::<L::Ops, R>(self.rule@, self.from@.row_shape)),
        )
    }

    /// **Opens `deployment`** as `open_by` does, one plan behind the other.
    pub fn open<I, J: 'a>(
        deployment: VerifiedDeployment<'a, L>,
        kernel: K,
        s: &Sources<'_, F>,
    ) -> (r: Result<Self, VerifiedStartupError>) where
        L::Decodes: DecodeAt<L::Ops, R, I>,
        B: 'a,
        K: HostKernelIn<B, L::Ops, L::Codecs, J>,

        ensures
            r matches Ok(o) ==> o.served() == deployment && o.host_kernel() == kernel
                && o.opened_from() == s.view() && o.spec_opened_plans().units_own(),
    {
        Self::open_by::<I, J, Sequential>(deployment, kernel, s, &Sequential)
    }

    /// **Opens `deployment`** with host kernel `kernel` on the checkpoint and row form `s`: its
    /// rule from its decode table, then, with that rule's links, the windows, the token that a step
    /// takes on the device, the edges of the keys, the plans and their stages. `hands` open the
    /// plans (`open_plans`). `Err` names the check that refused.
    pub fn open_by<I, J: 'a, H: CheckExecutor<'a>>(
        deployment: VerifiedDeployment<'a, L>,
        kernel: K,
        s: &Sources<'_, F>,
        hands: &H,
    ) -> (r: Result<Self, VerifiedStartupError>) where
        L::Decodes: DecodeAt<L::Ops, R, I>,
        B: 'a,
        K: HostKernelIn<B, L::Ops, L::Codecs, J>,

        ensures
            r matches Ok(o) ==> o.served() == deployment && o.host_kernel() == kernel
                && o.opened_from() == s.view() && o.spec_opened_plans().units_own(),
    {
        let d = deployment.data();
        let (rule, rule_index) = match open_rule::<L, R, I>(d) {
            Ok(x) => x,
            Err(e) => return Err(VerifiedStartupError::Rule(e)),
        };
        // The length, a machine word, bounds the row's number, so the cast keeps it.
        let _rows = d.policy.decode.len();
        let links = R::links_exec(d.policy.decode[rule_index.0 as usize].attributes.as_slice());
        deployment.sealed_facts();
        if let Err(k) = check_formats(&links) {
            return Err(VerifiedStartupError::Format(k));
        }
        if !says_groups(&links) {
            if let Err(e) = check_no_group_read(&d.reference_graph) {
                return Err(VerifiedStartupError::Group(e));
            }
        }
        if let Err(e) = check_windows_held(d, &links, &mut 0) {
            return Err(VerifiedStartupError::Windows(e));
        }
        check_fed_token::<L, R, I>(&deployment, &links, Ghost(rule), rule_index)?;
        if let Err(e) = check_edges(d, &deployment.key_forms().parts, &links, s.load_plan) {
            return Err(VerifiedStartupError::Edges(e));
        }
        let (deployment, kernel, links) = (Arc::new(deployment), Arc::new(kernel), Arc::new(links));
        let plans = match open_plans::<F, L, R, B, J, K, H>(
            &deployment,
            &kernel,
            s.load_plan,
            s.files,
            s.pins,
            (&rule, &links, s.row_shape),
            hands,
        ) {
            Ok(x) => x,
            Err(e) => return Err(VerifiedStartupError::Plans(e)),
        };
        proof {
            reveal(plans_opened);
        }
        if let Err(e) = check_plans(&plans, d.plans.len(), deployment.key_forms(), &links) {
            return Err(VerifiedStartupError::Stages(e));
        }
        if let Err(e) = check_readers(d, &plans, deployment.key_forms(), &links) {
            return Err(VerifiedStartupError::Stages(e));
        }
        deployment.rule_facts();
        proof {
            lemma_plan_rule_facts::<L>(deployment.raw(), deployment.keys());
        }
        let Some(formats) = L::formats(d) else {
            return Err(VerifiedStartupError::Outputs);
        };
        let Some(step) = StepFacts::find(
            d,
            &links,
            formats.as_slice(),
            &plans,
            Ghost(deployment.pe().codecs),
        ) else {
            return Err(VerifiedStartupError::Outputs);
        };
        let counts = match PlanCounts::find::<L::Ops, L::Codecs, K::Unit>(
            d,
            formats.as_slice(),
            &plans,
            Ghost(deployment.pe()),
        ) {
            Ok(x) => x,
            Err(e) => return Err(VerifiedStartupError::Counts(e)),
        };
        proof {
            lemma_opened_rule_checked::<L, R, I>(
                deployment.d(),
                deployment.pe(),
                deployment.raw(),
                rule,
                rule_index,
            );
        }
        let pins = copy_pins(s.pins);
        let mut row_shape: Vec<u64> = Vec::with_capacity(s.row_shape.len());
        row_shape.extend_from_slice(s.row_shape);
        let from = Ghost(s.view());
        proof {
            assert(row_shape@ =~= s.row_shape@);
        }
        assert(links@ == R::links(rule.words()));
        let places = plain_places::<L::Ops, R>(&rule, &links);
        let ghost one = rule;
        Ok(
            VerifiedStartup {
                deployment,
                rule: Ghost(one),
                made: Some(rule),
                rule_index,
                links,
                kernel,
                plans,
                step,
                counts,
                places,
                pins,
                row_shape,
                arguments: copy_named_arguments(s.arguments),
                from,
                device: core::marker::PhantomData,
            },
        )
    }

    /// Moves the host kernel's units of every plan to the end of `list`
    /// (`OpenedPlans::give_units`). The result is still a startup of the same deployment: moving a
    /// unit list does not change what it says of its plan.
    pub fn give_units(self, list: &mut Vec<K::Unit>) -> (r: Self)
        requires
            self.spec_opened_plans().units_own(),
        ensures
            r.served() == self.served() && r.step_rule() == self.step_rule() && r.spec_rule_index()
                == self.spec_rule_index() && r.host_kernel() == self.host_kernel(),
            r.opened_from() == self.opened_from() && r.spec_opened_plans().spec_checked_checkpoint()
                == self.spec_opened_plans().spec_checked_checkpoint(),
            r.spec_step_facts() == self.spec_step_facts() && r.counts_v() == self.counts_v(),
            r.spec_opened_plans().spec_hosts() == self.spec_opened_plans().spec_hosts()
                && r.spec_opened_plans().spec_plans().len()
                == self.spec_opened_plans().spec_plans().len(),
            old(list)@.is_prefix_of(final(list)@),
            forall|p: int|
                0 <= p < self.spec_opened_plans().spec_plans().len() ==> units_listed(
                    self.spec_opened_plans().spec_plans()[p],
                    #[trigger] r.spec_opened_plans().spec_plans()[p],
                    final(list)@,
                ),
    {
        proof {
            use_type_invariant(&self);
        }
        let _data = self.deployment.data();
        let ghost s0 = self;
        let plans = self.plans.give_units(list);
        proof {
            let leaves = (s0.links@, leaf_shapes::<L::Ops, R>(s0.rule@, s0.from@.row_shape));
            let ck = (s0.from@.files, s0.from@.pins);
            lemma_plans_moved::<F, L, B, K>(
                (s0.plans, plans),
                list@,
                s0.served(),
                s0.host_kernel(),
                s0.from@.load_plan,
                ck,
                leaves,
            );
            assert(plans_serve(plans.spec_plans(), s0.deployment.keys(), s0.links@)) by {
                reveal(plans_serve);
                assert forall|q: int|
                    0 <= q < plans.spec_plans().len() implies #[trigger] plan_serves(
                    plans.spec_plans(),
                    s0.deployment.keys(),
                    s0.links@,
                    q,
                ) by {
                    assert(plan_serves(s0.plans.spec_plans(), s0.deployment.keys(), s0.links@, q));
                    assert(units_listed(s0.plans.spec_plans()[q], plans.spec_plans()[q], list@));
                    reveal(units_listed);
                }
            }
            assert(readers_serve(
                s0.deployment.raw(),
                plans.spec_plans(),
                s0.deployment.keys(),
                s0.links@,
            )) by {
                reveal(readers_serve);
                assert forall|q: int| 0 <= q < plans.spec_plans().len() implies (
                #[trigger] plans.spec_plans()[q]).spec_plan_invocation_kind()
                    == s0.plans.spec_plans()[q].spec_plan_invocation_kind() by {
                    assert(units_listed(s0.plans.spec_plans()[q], plans.spec_plans()[q], list@));
                    reveal(units_listed);
                }
            }
            // Each plan still hands over its output in the same place: its host read and the row of
            // that read stay.
            let d = s0.deployment.d();
            assert(d.plans.len() == s0.plans.spec_plans().len()) by {
                reveal(plans_opened);
            }
            assert forall|q: int| 0 <= q < d.plans.len() implies (
            #[trigger] plans.spec_plans()[q]).spec_plan_host_reads()
                == s0.plans.spec_plans()[q].spec_plan_host_reads()
                && plans.spec_plans()[q].spec_read_hosts()
                == s0.plans.spec_plans()[q].spec_read_hosts() && plans.spec_plans()[q].spec_output()
                == s0.plans.spec_plans()[q].spec_output() by {
                assert(units_listed(s0.plans.spec_plans()[q], plans.spec_plans()[q], list@));
                reveal(units_listed);
            }
            s0.step.lemma_right_moved(d, s0.deployment.pe().codecs, s0.links@, s0.plans, plans);
            assert forall|q: int| 0 <= q < d.plans.len() implies (
            #[trigger] plans.spec_plans()[q]).spec_plan_invocation_kind()
                == s0.plans.spec_plans()[q].spec_plan_invocation_kind() by {
                assert(units_listed(s0.plans.spec_plans()[q], plans.spec_plans()[q], list@));
                reveal(units_listed);
            }
            s0.counts.lemma_right_moved(s0.deployment.raw(), s0.deployment.pe(), s0.plans, plans);
        }
        // The other fields stay, including any that is added later.
        VerifiedStartup { plans, ..self }
    }

    /// Brings the facts of verified startup into the caller's proof, with no runtime effect. The
    /// plan verifier accepted the deployment (`verified`). The keys and staged tables of its plans
    /// have the forms that a record's names need (`name_facts`), and its graph and weight rows are
    /// the model's (`model_matches`). The rule is the one that its row describes and was checked
    /// against the deployment (`rule_checked`). If a record may add several steps of the rule to a
    /// request, the host feeds each (`width_opens`), and the rule's output stages are its own
    /// (`stages_apart`). What a window reads at an earlier step, that step holds (`windows_held`).
    /// Under a rule with a feed edge the plans keep the token apart (`fed_token_ok`).
    /// The keys of the plans stand for the rule's edges (`edges_fit`). The plans opened with that
    /// rule's own links (`plans_opened`), and the stages of each plan serve what its records name
    /// (`plans_serve`). What the session keeps of them follows (`opened_ok`).
    ///
    /// It also gives what `lemma_session_serves` takes of a startup: `accepted`, which includes
    /// that the kernel of every unit is declared, and the checked checkpoint and load plan
    /// (`CheckedLoadPlan::checked`).
    pub fn facts(&self)
        ensures
            accepted::<L, R>(self.served(), self.step_rule()),
            self.spec_opened_plans().spec_checked_checkpoint().checked::<F, L::Codecs>(
                self.served().model(),
                self.served().raw(),
                self.opened_from().load_plan,
                self.opened_from().files,
                self.opened_from().pins,
            ),
            self.served().raw().den() == self.served().d(),
            verified(self.served().d(), self.served().pe()),
            readout_facts(self.served().raw()),
            plans_accepted(self.served().raw(), self.served().pe()),
            parts_kept(self.served().raw()),
            buffer_parts_followed(self.served().raw(), self.served().keys().parts),
            cache_writes_at_slots(self.served().raw()) && kept_cells(self.served().raw()),
            entry_kinds_known::<L::Stores>(self.served().raw()),
            <L::Stores as StoreList>::all_kept(self.served().raw(), self.served().keys().parts),
            lasting_stated(self.served().raw()) && lasting_fits(self.served().raw()),
            name_facts(self.served().raw(), self.served().keys()),
            model_matches(self.served().model(), self.served().raw()),
            // What each operator number of the plans means, by the operator's name in the linked
            // list.
            operators_linked::<L::Ops>(self.served().raw(), self.served().pe().policy),
            rule_of_row::<L::Ops, R>(self.served().raw(), self.step_rule(), self.spec_rule_index()),
            rule_checked::<L::Ops, R>(self.served().d(), self.served().pe(), self.step_rule()),
            width_opens(self.step_rule().width(), R::links(self.step_rule().words()))
                && stages_apart(R::links(self.step_rule().words())),
            windows_held(optimized_graph(self.served().d()), R::links(self.step_rule().words())),
            // A step that takes its token on the device takes the one that the host reads, and no
            // other value sees where it came from.
            fed_token_ok(
                self.served().pe().codecs,
                self.served().d(),
                R::links(self.step_rule().words()),
            ),
            edges_fit(
                self.served().d(),
                self.served().keys().parts,
                R::links(self.step_rule().words()),
                self.opened_from().load_plan,
            ),
            plans_serve(
                self.spec_opened_plans().spec_plans(),
                self.served().keys(),
                R::links(self.step_rule().words()),
            ),
            readers_serve(
                self.served().raw(),
                self.spec_opened_plans().spec_plans(),
                self.served().keys(),
                R::links(self.step_rule().words()),
            ),
            // Any bytes that a request brings for a value have a meaning.
            all_meant(R::links(self.step_rule().words())),
            // Under a rule without a feed edge no plan starts from an output kept for the next
            // record.
            R::links(self.step_rule().words()).feed is None ==> no_last_picks(self.served().raw()),
            // Where the answers are blocks that rounds write, a row of its record names every value
            // of a state.
            R::links(self.step_rule().words()).across != R::links(
                self.step_rule().words(),
            ).input_edge ==> states_named_by_rows::<L::Kinds>(self.served().raw()),
            // Some plan computes each output that such a fact is about, and each plan that computes
            // it leaves it where the fact reads it.
            picks_followed(self.served().raw(), self.served().keys().parts),
            // If copies run on the copy stream, each buffer that keeps pages or states has an
            // address range of its own, and a step names states only by its record's words.
            self.spec_opened_plans().spec_uses_copy_stream() ==> one_place_each::<L::Kinds>(
                self.served().raw(),
            ) && states_named_by_record::<L::Kinds, K::Unit>(
                self.served().raw(),
                self.spec_opened_plans().spec_plans(),
            ),
            plans_opened::<F, L, B, K>(
                self.spec_opened_plans(),
                self.served(),
                self.host_kernel(),
                self.opened_from().load_plan,
                (self.opened_from().files, self.opened_from().pins),
                (
                    R::links(self.step_rule().words()),
                    leaf_shapes::<L::Ops, R>(self.step_rule(), self.opened_from().row_shape),
                ),
            ),
            opened_ok::<B, K>(
                self.spec_opened_plans(),
                ctx_of(
                    self.served(),
                    self.opened_from().load_plan,
                    (
                        R::links(self.step_rule().words()),
                        leaf_shapes::<L::Ops, R>(self.step_rule(), self.opened_from().row_shape),
                    ),
                ),
                self.host_kernel(),
            ),
    {
        proof {
            use_type_invariant(self);
        }
        self.deployment.sealed_facts();
        self.deployment.rule_facts();
        proof {
            lemma_plan_rule_facts::<L>(self.deployment.raw(), self.deployment.keys());
        }
        self.deployment.declared_facts();
        let _data = self.deployment.data();
        let _keys = self.deployment.key_forms();
        let _model = self.deployment.model_data();
        proof {
            reveal(operators_linked);
            lemma_accepted::<L, R>(self.served(), self.rule@);
            lemma_accepted_plans::<L, R>(self.served(), self.rule@);
            reveal(plans_opened);
            self.counts.lemma_plans_counted(
                self.deployment.raw(),
                self.deployment.pe(),
                self.plans,
            );
            lemma_opened_ok::<F, L, B, K>(
                self.plans,
                self.served(),
                self.host_kernel(),
                self.from@.load_plan,
                (self.from@.files, self.from@.pins),
                (self.links@, leaf_shapes::<L::Ops, R>(self.rule@, self.from@.row_shape)),
            );
        }
    }

    /// The accepted deployment.
    pub closed spec fn served(&self) -> VerifiedDeployment<'a, L> {
        *self.deployment
    }

    /// The step rule.
    pub closed spec fn step_rule(&self) -> R {
        self.rule@
    }

    /// The row of the decode table that describes the rule.
    pub closed spec fn spec_rule_index(&self) -> RuleIx {
        self.rule_index
    }

    /// The host kernel.
    pub closed spec fn host_kernel(&self) -> K {
        *self.kernel
    }

    /// The opened plans.
    pub closed spec fn spec_opened_plans(&self) -> OpenedPlans<K::Unit> {
        self.plans
    }

    /// What it was opened from.
    pub closed spec fn opened_from(&self) -> GhostStartupInputs<F> {
        self.from@
    }

    /// The accepted deployment.
    pub fn deployment(&self) -> (r: &VerifiedDeployment<'a, L>)
        ensures
            *r == self.served(),
    {
        &self.deployment
    }

    /// **Hands over the step rule**, once: the engine that runs has the rule that was checked, not
    /// another one made from the same words. Everything else in the startup stays. `None`: it was
    /// handed over before.
    pub fn take_rule(self) -> (r: (Self, Option<R>))
        ensures
            r.0.served() == self.served() && r.0.step_rule() == self.step_rule()
                && r.0.spec_rule_index() == self.spec_rule_index(),
            r.0.host_kernel() == self.host_kernel() && r.0.spec_opened_plans()
                == self.spec_opened_plans() && r.0.opened_from() == self.opened_from(),
            r.0.spec_step_facts() == self.spec_step_facts() && r.0.counts_v() == self.counts_v(),
            r.1 matches Some(x) ==> x == self.step_rule(),
    {
        proof {
            use_type_invariant(&self);
        }
        let made = self.made;
        // The other fields stay, including any that is added later.
        (VerifiedStartup { made: None, ..self }, made)
    }

    /// The row of the decode table that describes the rule. It is the only row that a request may
    /// name.
    pub fn row(&self) -> (r: RuleIx)
        ensures
            r == self.spec_rule_index(),
    {
        self.rule_index
    }

    /// The rule's links.
    pub fn links(&self) -> (r: &Links)
        ensures
            r@ == R::links(self.step_rule().words()),
    {
        proof {
            use_type_invariant(self);
        }
        &self.links
    }

    /// **The leaves that the rule gives the steps' positions.**
    pub fn leaves_by_place(&self) -> (r: &[NodeIx])
        ensures
            forall|j: int|
                0 <= j < r@.len() ==> plain_place::<L::Ops, R>(
                    self.step_rule(),
                    reference_node_id((#[trigger] r@[j]).0),
                ),
    {
        proof {
            use_type_invariant(self);
        }
        self.places.as_slice()
    }

    /// What the steps read again and again, computed once.
    pub closed spec fn spec_step_facts(&self) -> StepFacts {
        self.step
    }

    /// Where each plan's counts stand in what the host reads.
    pub closed spec fn counts_v(&self) -> PlanCounts {
        self.counts
    }

    /// **Where each plan's counts stand in what the host reads**, right for the deployment that
    /// runs.
    pub fn counts(&self) -> (r: &PlanCounts)
        ensures
            *r == self.counts_v(),
            r.right(self.served().raw(), self.served().pe(), self.spec_opened_plans()),
    {
        proof {
            use_type_invariant(self);
        }
        &self.counts
    }

    /// The digest that each checkpoint file must have.
    pub fn pins(&self) -> (r: &[[u8; 32]])
        ensures
            r@ == self.opened_from().pins,
    {
        proof {
            use_type_invariant(self);
        }
        self.pins.as_slice()
    }

    /// Where the kernels that the library's writer of tables knows take their arguments: hints,
    /// which verified startup checks against the plans' launches.
    pub fn arguments(&self) -> (r: &[NamedArguments]) {
        self.arguments.as_slice()
    }

    /// The shape of one row of a request's input.
    pub fn row_shape(&self) -> (r: &[u64])
        ensures
            nats(r@) == self.opened_from().row_shape,
    {
        proof {
            use_type_invariant(self);
        }
        self.row_shape.as_slice()
    }

    /// **What the steps read again and again, computed once**: right for the rule and the
    /// deployment that run.
    pub fn step_facts(&self) -> (r: &StepFacts)
        ensures
            *r == self.spec_step_facts(),
            r.right(
                self.served().d(),
                self.served().pe().codecs,
                R::links(self.step_rule().words()),
                self.spec_opened_plans(),
            ),
    {
        proof {
            use_type_invariant(self);
        }
        &self.step
    }

    /// The host kernel.
    pub fn kernel(&self) -> (r: &K)
        ensures
            *r == self.host_kernel(),
    {
        &self.kernel
    }

    /// The opened plans.
    pub fn plans(&self) -> (r: &OpenedPlans<K::Unit>)
        ensures
            *r == self.spec_opened_plans(),
    {
        &self.plans
    }
}

} // verus!
#[cfg(test)]
mod says_why;
