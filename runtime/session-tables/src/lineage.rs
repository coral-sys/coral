//! Lineage: which steps exist, what each one follows, and what token IDs its chain took in.
//!
//! It owns the step graph of the run and one entry for each live step, from which every fact about
//! that step is read. A [`StepHandle`] is only a name for an entry: a slot and the slot's
//! generation, which rises each time a step is dropped, so an old token names nothing. Code that
//! Verus does not check may hand back any token it likes. Looking it up is one array access: it
//! either names no live step, or names a live step of this session, whose own facts then count.
//!
//! Verified code that keeps a step from one call to the next claims it ([`ClaimedStep`]). It then
//! owns the entry's one fragment of a ghost table, which proves the step's facts with no lookup
//! (`Lineage::lemma_held`), and no token can drop the step.
//!
//! `link` adds steps after live ones. It asks for exact equality of token IDs, never of a hash, so
//! a step shared between two requests was computed from the very token IDs of both.
use crate::numbers::ValueNumbers;
use crate::refused::{Refused, CallRefusal};
use crate::ids::StoreId;
use coral_spec::serving::request::{ReqId, ReqInput};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{ancestor, step_graph_wf, parent, EdgeId, StageId, Step};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::{lemma_lone_wf, steps_lone};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
use coral_spec::model::value::TensorDataV;
use coral_spec::model::graph::{StepGraph, StepId};
use vstd::prelude::*;
use vstd::resource::map::*; // glob: a named import of a ghost item breaks plain cargo
#[cfg(verus_keep_ghost)]
use vstd::resource::map::GhostPersistentSubmap;
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;

mod after;
mod resumption;
mod ahead;
mod find;
mod first_end;
mod chain;
mod chain_ends;
mod check;
mod ends;
mod feed;
mod form;
mod given;
mod groups;
mod growth;
pub mod plain_lines;
mod record;
pub mod requests;
mod rows;
mod step_schema;
mod steps;
mod stage;
mod stages;
mod seen;
mod history;
mod late_token;
pub mod keys;
mod valued;
mod lines;
mod learn;
mod link;
mod fed_token;
mod says;
mod one_name;
mod delivered;
mod delivered_places;
mod open;
pub mod linked_steps;
mod take;
#[cfg(test)]
mod cost_tests;
#[cfg(test)]
mod tests;
use coral_collections::few::Few;
use history::History;
use lines::{
    count_of, new_live_step, Form, InSlot, Line, Lines, UnplacedLiveStep, Numbers, TakenIn,
    INLINE_EDGES,
};
#[cfg(verus_keep_ghost)]
use lines::{form_of, goes_on, next_of, live_steps_in, decoded_count};
#[cfg(verus_keep_ghost)]
pub use chain_ends::{chain_ends, lemma_window_ends};
#[cfg(verus_keep_ghost)]
pub use chain::{
    chain_window, lemma_chain_before, lemma_chain_first, lemma_chain_parent, lemma_chain_parent_at,
    lemma_chain_prefix, lemma_chain_low, lemma_chain_take, lemma_chain_unique, lemma_chains_agree,
    lemma_one_position, lemma_parent_prefix, lemma_parents_known_prefix, lemma_window_chain,
};
#[cfg(verus_keep_ghost)]
pub(crate) use chain::*;
#[cfg(verus_keep_ghost)]
use rows::*;
#[cfg(verus_keep_ghost)]
use record::*;
#[cfg(verus_keep_ghost)]
use one_name::*;
#[cfg(verus_keep_ghost)]
use growth::*;
#[cfg(verus_keep_ghost)]
use stages::*;
#[cfg(verus_keep_ghost)]
pub use requests::learned::{input_tokens_from_parent, with_took, with_token, without_edge};
#[cfg(verus_keep_ghost)]
use seen::*;
#[cfg(verus_keep_ghost)]
pub use late_token::same_place;
#[cfg(verus_keep_ghost)]
pub use one_name::{lemma_new_names, all_handles_claimed};
#[cfg(verus_keep_ghost)]
pub use seen::{lemma_seen, lemma_seen_none, seen_step_graph};
#[cfg(verus_keep_ghost)]
pub use ahead::{lemma_grows_through, lemma_turn_same, same_history};
#[cfg(verus_keep_ghost)]
pub use ends::{
    lemma_chained, lemma_fact_through, lemma_fed_step, lemma_first_parent, lemma_new_step_parent,
    lemma_live_later, lemma_row_outputs, lemma_row_stages, linked_each,
};
#[cfg(verus_keep_ghost)]
pub use ends::only_input_parent::{lemma_one_before, lemma_parents_len, only_input_parent};
#[cfg(verus_keep_ghost)]
pub use first_end::{
    last_step_as_foretold, last_step_line_ok, end_step, lemma_first_before, lemma_feed_is_fed,
    lemma_first_ends, lemma_first_of_batched_request, may_link, batched_request_ends_at,
    batched_request_made, links_compatible, step_made, handle_names_marked_step,
    all_handles_name_steps,
};
#[cfg(verus_keep_ghost)]
pub use stages::{lemma_follow_prefix, lemma_links_of, links_of, steps_follow};
#[cfg(verus_keep_ghost)]
use steps::*;
#[cfg(verus_keep_ghost)]
use given::*;
#[cfg(verus_keep_ghost)]
pub use given::{last_ok, lemma_client_base_on_chain, step_owners_ok, own_part_ok};
#[cfg(verus_keep_ghost)]
pub use steps::{is_value_stage, step_asked, steps_asked};
#[cfg(verus_keep_ghost)]
pub use growth::{
    in_form, lemma_linked_in_turn, lemma_linked_more, lemma_linking_teaches_none,
    lemma_linked_none, lemma_links_later, lemma_prefix_trans, lines_in_form, linked_in_turn,
    linked_through, reqs_later, reqs_same,
};
#[cfg(verus_keep_ghost)]
pub use requests::{step_graph_links, lemma_step_graph_links, line, run_matches_log_inputs, ReqLine};
pub(crate) use requests::StepLine;
#[cfg(verus_keep_ghost)]
pub use steps::schema_links;
#[cfg(verus_keep_ghost)]
pub use record::{input_token_at, input_tokens_of, lemma_input_tokens_push};
#[cfg(verus_keep_ghost)]
pub use requests::{register_req, input_tokens_mean_same};
#[cfg(verus_keep_ghost)]
use requests::*;
pub use requests::LineageLog;
#[cfg(verus_keep_ghost)]
pub use requests::record_below::record_below;
#[cfg(verus_keep_ghost)]
pub use requests::cut::same_below;
#[cfg(verus_keep_ghost)]
pub use requests::{
    entry_agrees, first_out_ok, lemma_agrees_at, lemma_ok_len, map_agrees, own_steps_of, req_ok,
    requests_ok,
};
#[cfg(verus_keep_ghost)]
pub use requests::map::lemma_row_step;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::input_tokens;
#[cfg(verus_keep_ghost)]
pub use form::step_inputs_of_form;
pub use form::StepInputForm;
#[cfg(verus_keep_ghost)]
pub use feed::{feeds_input_tokens, from_step, host_knows};
pub use feed::{leaf_bytes, DeviceFeed};
pub use step_schema::{RuleStages, StepEdge, StepSchema, StepWindow};
pub use take::{FedToken, LinkInputs};
pub use valued::{AuxValueKind, ValueHolder};
use valued::RequestAuxiliaryInputs;
#[cfg(verus_keep_ghost)]
pub use valued::{
    lemma_names_none, lemma_link_kinds, lemma_plain_token, lemma_plain_token_ids_none, names_one,
    names_say, one_named, plain_token_ids, value_edges_ok,
};
#[cfg(verus_keep_ghost)]
pub(crate) use valued::*;
#[cfg(verus_keep_ghost)]
pub use coral_plan_units::window_stages::follows_value;
#[cfg(verus_keep_ghost)]
pub use stages::value_stage;
#[cfg(verus_keep_ghost)]
use keys::ValueLink;
#[cfg(verus_keep_ghost)]
use requests::values::*;

verus! {

impl StepSchema {
    /// The bytes that the leaf of a step fed on the GPU holds.
    // verus-lint: allow(no-new-open-spec): one field, or nothing
    pub open spec fn filler(self) -> Seq<u8> {
        match self.rule.feed {
            Some(f) => f.filler@,
            None => Seq::empty(),
        }
    }
}

/// The bytes that go into the leaf for the fed tokens `w`. The leaf of a token that is fed on the
/// GPU holds `filler`.
// verus-lint: allow(no-new-open-spec): a choice between two lists of bytes
pub open spec fn fed_bytes(filler: Seq<u8>, w: FedToken) -> Seq<u8> {
    match w {
        FedToken::Known(b) => b@,
        FedToken::FromStep(_) => filler,
    }
}

/// What the session knows of a live step.
pub ghost struct StepFact {
    /// The request.
    pub req: ReqId,
    /// The step in the run's step graph. `None`: the request's root, which comes before its first
    /// step.
    pub step: Option<StepId>,
    /// The bytes of the request's registered input: its input tokens one after the other, each as
    /// wide as the schema says (`row.width`).
    pub input: Seq<u8>,
    /// The bytes of the input tokens that the chain took in, up to and including this step. `None`:
    /// one of them is an output that the host has not read yet.
    pub token_ids: Option<Seq<u8>>,
    /// The chain has taken in all of the request's input.
    pub input_done: bool,
    /// The token that the engine fed at this step (`LinkInputs::Fed` or `LinkInputs::Delivered`).
    /// `None`: it took in a token of the input, or nothing.
    pub fed: Option<Seq<u8>>,
    /// The steps from the request's first step to this one along the input edge, first step first
    /// (`is_chain_to`). Empty at a root.
    pub chain: Seq<StepId>,
    /// At the root of a later run of a request's text: the bytes of the tokens that were already
    /// delivered to its client. Empty at every other root, and at a step.
    pub delivered: Seq<u8>,
    /// Its run has still to take in some of these. Until then no output of the run is read, and the
    /// run takes in nothing else after its input, so the client gets no token twice.
    pub owes: bool,
}

/// The name of a live step: a slot of the session's step table and the slot's generation. Not
/// `Clone`.
///
/// `session` is there for a clear refusal, and no proof reads it. A token of another session whose
/// number, slot and generation all match a live step of this one is taken as that step.
pub struct StepHandle {
    session: u64,
    slot: usize,
    generation: u64,
}

impl StepHandle {
    /// What it names: a slot and a generation.
    pub closed spec fn place(&self) -> (nat, u64) {
        (self.slot as nat, self.generation)
    }
}

/// A step that verified code claimed: it stays live, with these facts, until its owner releases it.
/// Not `Clone`.
pub struct ClaimedStep {
    token: StepHandle,
    live: Tracked<GhostPointsTo<nat, (u64, StepFact)>>,
}

impl ClaimedStep {
    #[verifier::type_invariant]
    spec fn wf(&self) -> bool {
        self.live@.key() == self.token.slot as nat && self.live@.value().0 == self.token.generation
    }

    /// The ghost name of the session it belongs to.
    pub closed spec fn name(&self) -> Loc {
        self.live@.id()
    }

    /// The step's facts.
    pub closed spec fn fact(&self) -> StepFact {
        self.live@.value().1
    }

    /// The token of the step.
    pub closed spec fn named(&self) -> StepHandle {
        self.token
    }

    /// The token of the step.
    pub fn step_handle(&self) -> (t: &StepHandle)
        ensures
            *t == self.named(),
    {
        &self.token
    }

    /// The step's name again, for a caller that goes on from the step while it stays held. No token
    /// can drop a held step, and after its release the slot's generation tells an old name.
    pub fn name_again(&self) -> (t: StepHandle)
        ensures
            t == self.named(),
    {
        StepHandle {
            session: self.token.session,
            slot: self.token.slot,
            generation: self.token.generation,
        }
    }
}

/// New steps to add after live ones.
pub struct StepsToLink<'t> {
    /// The parents on each parent edge of the graph, in the graph's order. The core's step graph
    /// has one parent for each edge, so a list of any other length is refused. A root stands for no
    /// parent on that edge. The tokens that a new step's chain took in are those of its parent on
    /// the input edge, then its own.
    pub parents: &'t [(u64, &'t [&'t StepHandle])],
    /// What the new steps take in.
    pub take: LinkInputs<'t>,
    /// The new steps the caller wants a token for, increasing, without the last one, whose token
    /// always comes last.
    pub marks: &'t [u32],
}

impl StepsToLink<'_> {
    /// The parent on the `k`-th edge.
    // verus-lint: allow(no-new-open-spec): a verified policy proves the link predicates with it
    pub open spec fn parent(self, k: int) -> StepHandle {
        *self.parents@[k].1@[0]
    }
}

// ---------------------------------------------------------------- What a link means
/// How many steps `l` adds.
// verus-lint: allow(no-new-open-spec): callers compute it for their own link
pub open spec fn new_steps(g: StepSchema, l: StepsToLink) -> nat {
    match l.take {
        LinkInputs::Input { root, lo, hi } => (hi - lo) as nat,
        LinkInputs::Fed { token_count: rows, .. } => rows as nat,
        LinkInputs::Delivered { root, lo, hi } => (hi - lo) as nat,
        LinkInputs::Parent => 1,
    }
}

/// The link names every parent edge of the schema, adds at least one step, and its marks are
/// increasing and before the last step.
pub closed spec fn shape_ok(g: StepSchema, l: StepsToLink) -> bool {
    &&& l.parents@.len() == g.edges@.len()
    &&& forall|k: int| 0 <= k < l.parents@.len() ==> (#[trigger] l.parents@[k]).1@.len() == 1
    &&& forall|k: int| 0 <= k < l.parents@.len() ==> (#[trigger] l.parents@[k]).0 == g.edges@[k].id
    &&& match l.take {
        LinkInputs::Input { root, lo, hi } => lo < hi,
        LinkInputs::Fed { token_count: rows, .. } => rows > 0,
        LinkInputs::Delivered { root, lo, hi } => lo < hi,
        LinkInputs::Parent => true,
    }
    &&& forall|i: int|
        0 <= i < l.marks@.len() ==> #[trigger] l.marks@[i] + 1 < new_steps(g, l) && (i > 0
            ==> l.marks@[i - 1] < l.marks@[i])
}

/// The bytes `f`'s chain took in are the first of `token_ids`, at most `lo` of them.
// verus-lint: allow(no-new-open-spec): a verified policy proves it of its link
pub open spec fn began_with(token_ids: Seq<u8>, lo: int, f: StepFact) -> bool {
    f.token_ids matches Some(w) && w.len() <= lo && w == token_ids.subrange(0, w.len() as int)
}

// ---------------------------------------------------------------- The live steps
/// What the session knows of one live step: a value of the proof. The host has a line of it
/// ([`Line`]).
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost data, read only by specifications"))]
ghost struct LiveStep {
    req: ReqId,
    /// The request's input, if this is its root.
    root: Option<Seq<u8>>,
    /// The tokens the chain took in; `None`: the host does not know them all.
    history: Option<Seq<u8>>,
    input_done: bool,
    step: Option<StepId>,
    input: Seq<u8>,
    chain: Seq<StepId>,
    /// The token that the engine fed at the step.
    fed: Option<Seq<u8>>,
    /// The tokens delivered to the client before a later run, at its root.
    delivered: Seq<u8>,
    /// The run has still to take in some of them.
    owes: bool,
    /// What the session counts of the step, for constant-time readers.
    nums: LiveStepCounts,
}

/// What the session counts of a live step, each while it fits or is known.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost data, read only by specifications"))]
ghost struct LiveStepCounts {
    /// The step's number in the step graph; `None` at a root.
    number: Option<usize>,
    /// Its parent's number on each edge (`None`: no parent there), when all are known.
    parents: Option<Seq<Option<usize>>>,
    /// The length of its chain.
    len: Option<usize>,
    /// The step's stage; `None` at a root.
    stage: Option<u64>,
    /// How many tokens of the request's input its chain took in, when its tokens are exactly those.
    input_rows: Option<usize>,
}

/// What a later run of a request's text is registered with: the bytes of its input tokens, and
/// those of the tokens already delivered to its client.
pub type ResumptionInput = (Vec<u8>, Vec<u8>);

impl LiveStep {
    spec fn wf(&self) -> bool {
        match self.root {
            Some(w) => {
                &&& self.step is None && self.input == w
                &&& self.chain == Seq::<StepId>::empty()
                &&& !self.input_done
                &&& self.history == Some(Seq::<u8>::empty()) && self.owes == (self.delivered.len()
                    > 0)
            },
            None => self.step is Some && self.delivered == Seq::<u8>::empty(),
        }
    }

    spec fn fact(&self) -> StepFact {
        StepFact {
            req: self.req,
            step: self.step,
            input: self.input,
            token_ids: self.history,
            input_done: self.input_done,
            fed: self.fed,
            chain: self.chain,
            delivered: self.delivered,
            owes: self.owes,
        }
    }
}

/// One slot of the step table, as the proofs see it.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost data, read only by specifications"))]
ghost struct Slot {
    generation: u64,
    step: Option<LiveStep>,
}

/// The live steps and the step graph.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read its ghost fields"))]
pub struct Lineage {
    number: u64,
    schema: StepSchema,
    next_req: u64,
    /// The live steps, one cache line each.
    slots: Lines,
    /// For each slot, whether verified code holds its step.
    claimed: Vec<bool>,
    /// For each slot that holds a request's root, whether the request has its last input step
    /// ([`ends_ok`]).
    input_complete: Vec<bool>,
    free: Vec<usize>,
    step_graph: Ghost<StepGraph>,
    /// The steps whose token the host has read since they took it on the GPU
    /// ([`Lineage::outputs_read`]).
    learned: Ghost<Set<StepId>>,
    /// The number of steps in the step graph, while it fits.
    steps: Option<usize>,
    /// Each registered request's input: every live step of a request has its input.
    inputs: Ghost<Map<ReqId, Seq<u8>>>,
    /// What the host knows of every step of the step graph, and every registered request
    /// ([`Lineage::known_requests`]).
    known_requests: Ghost<LineageLog>,
    /// What each step was given when it was linked ([`Lineage::requests`]).
    given: Ghost<Seq<StepLine>>,
    /// The steps that hold a value, by kind and number: of each the last one that was linked. Empty
    /// in a session without a kind of value.
    valued: Vec<ValueHolder>,
    /// What each number names, of all that the ledger of its numbers gave the session: facts that
    /// stay true.
    known: Tracked<GhostPersistentSubmap<nat, TensorDataV>>,
    /// The auxiliary inputs of each request that is not over.
    aux_inputs: Vec<RequestAuxiliaryInputs>,
    /// One entry per claimed slot.
    table: Tracked<GhostMapAuth<nat, (u64, StepFact)>>,
}

impl Lineage {
    /// The ghost name of the session.
    pub closed spec fn name(&self) -> Loc {
        self.table@.id()
    }

    /// The number that the session was opened with. Its tokens carry it, for a clear refusal.
    pub closed spec fn number(&self) -> u64 {
        self.number
    }

    /// The schema.
    pub closed spec fn schema(&self) -> StepSchema {
        self.schema
    }

    /// The bytes of one input token, the same for every request.
    // verus-lint: allow(no-new-open-spec): a verified policy reads the row width with it
    pub open spec fn width(&self) -> nat {
        self.schema().input_form.width as nat
    }

    /// What every step of the run was given when it was linked, and every registered request. A run
    /// holds these input tokens; at a step that took its token on the GPU it is a filler. No line
    /// of it ever changes.
    pub closed spec fn requests(&self) -> LineageLog {
        LineageLog { steps: self.given@, reqs: self.known_requests@.reqs }
    }

    /// What the host knows of every step: [`Lineage::requests`], with the token that it has read
    /// since in place of the filler. It is right for the step graph as the host has read it
    /// ([`Lineage::seen`]).
    pub closed spec fn known_requests(&self) -> LineageLog {
        self.known_requests@
    }

    /// The steps of the run so far.
    pub closed spec fn step_graph(&self) -> StepGraph {
        self.step_graph@
    }

    /// The steps whose token the host has read since they took it on the GPU.
    pub closed spec fn learned(&self) -> Set<StepId> {
        self.learned@
    }

    /// **The step whose value each unit holds**, by kind and unit, once every record that was made
    /// from this lineage has run. It lists only values whose units were not given to another value
    /// since.
    pub closed spec fn step_in_unit(&self) -> Map<(nat, nat), StepId> {
        steps_by_unit(self.valued@)
    }

    /// What the session knows that each number names.
    pub closed spec fn names(&self) -> Map<nat, TensorDataV> {
        self.known@@
    }

    spec fn row(&self, t: StepHandle) -> Option<LiveStep> {
        if t.slot < self.slots@.len() && self.slots@[t.slot as int].generation == t.generation {
            self.slots@[t.slot as int].step
        } else {
            None
        }
    }

    /// The facts of the live step `t` names. `None`: it names none.
    pub closed spec fn fact(&self, t: StepHandle) -> Option<StepFact> {
        match self.row(t) {
            Some(r) => Some(r.fact()),
            None => None,
        }
    }

    /// Verified code holds the step `t` names.
    pub closed spec fn is_claimed(&self, t: StepHandle) -> bool {
        self.row(t) is Some && self.claimed@[t.slot as int]
    }

    /// The step graph and every live step are well formed, a free slot is empty, and the table has
    /// one entry for each claimed step.
    pub closed spec fn inv(&self) -> bool {
        &&& step_graph_wf(self.step_graph@)
        &&& schema_ok(self.schema)
        &&& self.steps matches Some(n) ==> n == self.step_graph@.steps.len()
        &&& self.steps is None ==> self.step_graph@.steps.len() > usize::MAX
        &&& kept_ok(self.step_graph@, self.schema)
        &&& load_ok(self.step_graph@, self.schema)
        &&& values_right(self.step_graph@, schema_links(self.schema), self.known_requests@)
        &&& valued_right(self.valued@, self.known_requests@) && names_right(
            self.known@@,
            self.known_requests@,
        )
        &&& self.known@.id() == self.schema.numbers.id() && aux_inputs_named(
            self.aux_inputs@,
            self.known@@,
        )
        &&& self.claimed@.len() == self.slots@.len()
        &&& self.slots.form() == form_of(self.schema)
        &&& inputs_ok(self.slots@, self.inputs@, self.next_req, self.schema.input_form.width)
        &&& record_ok(self.slots@, self.known_requests@, self.step_graph@, self.schema)
        &&& lines_in_form(self.known_requests@.steps, self.schema)
        &&& ends_ok(self.slots@, self.input_complete@, self.known_requests@)
        &&& one_slot_each(self.slots@)
        &&& steps_wf(self.seen(), self.schema, self.known_requests@, self.next_req)
        &&& learned_below(self.learned@, self.known_requests@.steps.len())
        &&& given_like(self.given@, self.known_requests@.steps, self.learned@) && lines_in_form(
            self.given@,
            self.schema,
        )
        &&& step_stages_ok(self.step_graph@, self.schema, self.known_requests@)
        &&& delivered_places::delivered_places(
            self.step_graph@,
            self.schema,
            LineageLog { steps: self.given@, reqs: self.known_requests@.reqs },
        )
        &&& self.live_steps_ok()
        &&& self.table_ok()
        &&& self.free_ok()
    }

    spec fn live_step_ok(&self, r: LiveStep) -> bool {
        &&& r.wf() && r.counted()
        &&& r.step matches Some(s) ==> s.0 < self.step_graph@.steps.len()
        &&& r.step matches Some(s) ==> (input_edge(self.schema) matches Some(e) ==> is_chain_to(
            self.step_graph@,
            s,
            e,
            r.chain,
        ))
        &&& r.nums.number matches Some(n) ==> r.step == Some(StepId(n as nat))
        &&& r.nums.len matches Some(n) ==> n == r.chain.len()
        &&& r.nums.parents matches Some(ps) ==> (r.step matches Some(s) && parents_known(
            self.step_graph@,
            self.schema,
            s,
            ps,
        ))
        &&& r.nums.stage matches Some(x) ==> (r.step matches Some(s)
            && self.step_graph@.steps[s.0 as int].stage == StageId(x as nat))
    }

    spec fn live_steps_ok(&self) -> bool {
        forall|k: int|
            0 <= k < self.slots@.len() ==> ((#[trigger] self.slots@[k]).step matches Some(r)
                ==> self.live_step_ok(r))
    }

    spec fn in_table(&self, k: nat) -> bool {
        k < self.slots@.len() && self.slots@[k as int].step is Some && self.claimed@[k as int]
    }

    spec fn table_ok(&self) -> bool {
        &&& forall|k: nat| #[trigger] self.table@@.contains_key(k) <==> self.in_table(k)
        &&& forall|k: nat| #[trigger]
            self.table@@.contains_key(k) ==> self.table@@[k] == (
                self.slots@[k as int].generation,
                self.slots@[k as int].step->0.fact(),
            )
    }

    spec fn free_ok(&self) -> bool {
        &&& forall|i: int|
            0 <= i < self.free@.len() ==> #[trigger] self.free@[i] < self.slots@.len()
                && self.slots@[self.free@[i] as int].step is None
        &&& self.free@.no_duplicates()
    }

    /// The session, its schema, its step graph and its requests, with what each step took in, are
    /// those of `old`.
    // verus-lint: allow(no-new-open-spec): a verified policy reads each part of it
    pub open spec fn same_run(&self, old: Lineage) -> bool {
        self.name() == old.name() && self.number() == old.number() && self.schema() == old.schema()
            && self.step_graph() == old.step_graph() && self.next_req() == old.next_req()
            && self.requests() == old.requests() && self.known_requests() == old.known_requests()
            && self.learned() == old.learned() && self.step_in_unit() == old.step_in_unit()
    }

    /// The steps, their graph and what each took in are those of `old`: a request may have been
    /// registered since.
    // verus-lint: allow(no-new-open-spec): admission's caller reads each part of it
    pub open spec fn same_steps(&self, old: Lineage) -> bool {
        self.schema() == old.schema() && self.step_graph() == old.step_graph()
            && self.requests().steps == old.requests().steps && self.known_requests().steps
            == old.known_requests().steps && self.learned() == old.learned() && self.step_in_unit()
            == old.step_in_unit()
    }

    /// The smallest id that a request may still register with: one above the last. Only registering
    /// changes it.
    pub closed spec fn next_req(&self) -> u64 {
        self.next_req
    }

    /// `u` names a live step in `old`, and the same facts and holder now.
    // verus-lint: allow(no-new-open-spec): a verified policy reads each part of it
    pub open spec fn keeps(&self, old: Lineage, u: StepHandle) -> bool {
        old.fact(u) is Some ==> self.fact(u) == old.fact(u) && self.is_claimed(u) == old.is_claimed(
            u,
        )
    }

    /// Every step live in `old` keeps its facts.
    pub closed spec fn all_steps_unchanged(&self, old: Lineage) -> bool {
        forall|u: StepHandle| #[trigger] old.fact(u) is Some ==> self.keeps(old, u)
    }

    /// A state with the same slots keeps every step's facts, and so does what follows it.
    proof fn lemma_keeps(mid: Lineage, old: Lineage, new: Lineage)
        requires
            mid.slots == old.slots,
            mid.claimed == old.claimed,
            new.all_steps_unchanged(mid),
        ensures
            new.all_steps_unchanged(old),
    {
        assert forall|u: StepHandle| #[trigger] old.fact(u) is Some implies new.keeps(old, u) by {
            assert(mid.fact(u) == old.fact(u));
            assert(mid.is_claimed(u) == old.is_claimed(u));
            assert(new.keeps(mid, u));
        }
    }

    /// Two tokens for one place name one step.
    pub proof fn lemma_same_place(&self, a: StepHandle, b: StepHandle)
        requires
            a.place() == b.place(),
        ensures
            self.fact(a) == self.fact(b) && self.is_claimed(a) == self.is_claimed(b),
    {
    }

    /// Owning a claimed step of this session proves its facts.
    pub proof fn lemma_held(tracked &self, tracked s: &ClaimedStep)
        requires
            self.inv(),
            s.name() == self.name(),
        ensures
            self.fact(s.named()) == Some(s.fact()),
            self.is_claimed(s.named()),
    {
        use_type_invariant(s);
        s.live.borrow().agree(self.table.borrow());
        assert(self.table@@.contains_key(s.token.slot as nat));
    }

    /// The step graph is well formed.
    pub proof fn lemma_step_graph_wf(&self)
        requires
            self.inv(),
        ensures
            step_graph_wf(self.step_graph()),
    {
    }

    /// **The first steps of the run are well formed by themselves** if they end where a group does.
    /// They do when they end with the last step of a record (`no_group_crosses`). Without a kind of
    /// value every step is computed alone, and they may end anywhere.
    pub proof fn lemma_prefix_wf(&self, d: StepGraph)
        requires
            self.inv(),
            d.steps.is_prefix_of(self.step_graph().steps) && d.group == self.step_graph().group,
            self.no_group_crosses(d.steps.len()),
        ensures
            step_graph_wf(d),
            self.schema().values@.len() == 0 ==> steps_lone(d),
    {
        if self.schema().values@.len() == 0 {
            self.lemma_steps_alone();
            reveal(steps_lone);
            assert forall|i: int| 0 <= i < d.steps.len() implies #[trigger] d.steps[i]
                == self.step_graph().steps[i] by {
                assert(d.steps[i] == self.step_graph().steps.subrange(0, d.steps.len() as int)[i]);
            }
            assert forall|i: int, x: EdgeId|
                0 <= i < d.steps.len() && #[trigger] d.steps[i].parents.contains_key(
                    x,
                ) implies d.steps[i].parents[x].0 < i by {
                assert(self.step_graph().steps[i].parents.contains_key(x));
            }
            lemma_lone_wf(d);
        } else {
            self.lemma_prefix_groups(d);
        }
    }

    /// No group of the run goes on after its first `n` steps.
    #[verifier::opaque]
    pub open spec fn no_group_crosses(&self, n: nat) -> bool {
        self.schema().values@.len() > 0 ==> forall|i: int|
            0 <= i < n && i < self.step_graph().steps.len() ==> (
            #[trigger] self.step_graph().steps[i]).last.0 < n
    }

    /// The groups' edge is the input edge of the rule at `l`.
    pub proof fn lemma_group_edge(&self, l: LinksV)
        requires
            self.inv(),
            schema_links(self.schema()) == step_graph_links(l),
        ensures
            self.step_graph().group == l.input_edge,
    {
        self.lemma_values();
        lemma_step_graph_links(l);
        self.lemma_load(StepId(0));
        lemma_record_len(self.slots@, self.known_requests@, self.step_graph@, self.schema);
        lemma_values_at(
            self.step_graph(),
            schema_links(self.schema()),
            self.known_requests(),
            StepId(0),
        );
    }

    /// What lineage keeps of the auxiliary inputs of its requests.
    pub proof fn lemma_values(&self)
        requires
            self.inv(),
        ensures
            values_right(self.step_graph(), schema_links(self.schema()), self.known_requests()),
    {
    }

    /// Without a kind of value each step of the run is computed alone and holds none, and the
    /// groups' edge is the input edge.
    pub proof fn lemma_steps_alone(&self)
        requires
            self.inv(),
            self.schema().values@.len() == 0,
        ensures
            steps_lone(self.step_graph()) && self.step_graph().group == schema_links(
                self.schema(),
            ).input_edge && no_value_held(self.known_requests()),
    {
        lemma_record_len(self.slots@, self.known_requests@, self.step_graph@, self.schema);
        lemma_link_kinds(self.schema());
        lemma_lone_values(self.step_graph(), schema_links(self.schema()), self.known_requests());
    }

    /// The session's graph is well formed: one proof call gives a policy the graph half of
    /// `parents_ok`.
    pub proof fn lemma_schema(&self)
        requires
            self.inv(),
        ensures
            schema_ok(self.schema()),
    {
    }

    /// A link's shape, read back: one parent per edge, in the schema's order; at least one new
    /// step.
    pub proof fn lemma_shape(g: StepSchema, l: StepsToLink)
        requires
            shape_ok(g, l),
        ensures
            l.parents@.len() == g.edges@.len(),
            forall|k: int|
                0 <= k < l.parents@.len() ==> (#[trigger] l.parents@[k]).1@.len() == 1
                    && l.parents@[k].0 == g.edges@[k].id,
            new_steps(g, l) >= 1,
            l.take matches LinkInputs::Fed { token_count: rows, .. } ==> rows > 0,
    {
    }

    /// **A fresh input link is available and takes in the request's own next input tokens**: one
    /// parent per edge in the graph's order and no marks; the request's root on every edge but the
    /// input edge, and there a live step whose tokens are the first `lo` of the input; a link that
    /// takes in the last input token is the request's first to.
    pub proof fn lemma_input_link(&self, l: StepsToLink, root: StepHandle, lo: u32, hi: u32)
        requires
            self.inv(),
            l.parents@.len() == self.schema().edges@.len(),
            forall|k: int|
                0 <= k < l.parents@.len() ==> (#[trigger] l.parents@[k]).1@.len() == 1
                    && l.parents@[k].0 == self.schema().edges@[k].id,
            forall|i: int| 0 <= i < l.marks@.len() ==> #[trigger] l.marks@[i] + 1 < hi - lo,
            forall|i: int| 0 < i < l.marks@.len() ==> l.marks@[i - 1] < #[trigger] l.marks@[i],
            l.take matches LinkInputs::Input { root: r, lo: a, hi: b } && *r == root && a == lo && b
                == hi,
            lo < hi,
            !self.schema().edges@[self.schema().input as int].chains ==> hi == lo + 1,
            self.fact(root) is Some,
            self.fact_of(root).step is None,
            hi * self.width() <= self.fact_of(root).input.len(),
            hi * self.width() == self.fact_of(root).input.len()
                ==> self.requests().reqs[self.fact_of(root).req].last is None,
            self.fact(l.parent(self.input_parent_index(l))) is Some,
            self.fact_of(l.parent(self.input_parent_index(l))).token_ids == Some(
                self.fact_of(root).input.subrange(0, lo * self.width()),
            ),
            forall|k: int|
                0 <= k < l.parents@.len() && k != self.input_parent_index(l)
                    ==> #[trigger] l.parent(k) == root,
            self.values_ready(l),
        ensures
            shape_ok(self.schema(), l),
            self.live_ok(l),
            self.parents_ok(l),
            self.inputs_continue_request(l),
    {
        let f = self.fact_of(root);
        let r = self.slots@[root.slot as int].step->0;
        assert(self.live_step_ok(r));
        vstd::arithmetic::mul::lemma_mul_inequality(lo as int, hi as int, self.width() as int);
        assert forall|k: int| 0 <= k < l.parents@.len() implies began_with(
            f.input,
            lo * self.width(),
            self.fact_of(#[trigger] l.parent(k)),
        ) by {
            if k != self.input_parent_index(l) {
                assert(f.token_ids == Some(Seq::<u8>::empty()));
                assert(Seq::<u8>::empty() =~= f.input.subrange(0, 0));
            }
        }
    }

    /// A fed link that follows all of its request's input, and all that was delivered to its client
    /// before, takes in what lineage allows when it feeds whole tokens.
    pub proof fn lemma_fed_tokens(&self, l: StepsToLink)
        requires
            self.after_input(l),
            self.parent_owes_none(l),
            l.take matches LinkInputs::Fed { token_count: rows, token_id } && (
            token_id matches FedToken::Known(bytes) && bytes@.len() == rows * self.width()
                && plain_token_ids(self.schema(), bytes@)),
            self.schema().rule.fed,
            !self.schema().edges@[self.schema().input as int].chains ==> (
            l.take matches LinkInputs::Fed { token_count: rows, .. } && rows == 1),
        ensures
            self.inputs_continue_request(l),
            l.parents@.len() > 0,
    {
    }

    /// Step 0 is the load step; every later step is at another stage and has the load step as
    /// parent on the load edge.
    pub proof fn lemma_load(&self, s: StepId)
        requires
            self.inv(),
        ensures
            self.step_graph().steps.len() >= 1,
            self.step_graph().steps[0] == load_step(self.schema()),
            1 <= s.0 < self.step_graph().steps.len() ==> self.step_graph().steps[s.0 as int].stage
                != StageId(self.schema().load_stage as nat) && parent(
                self.step_graph(),
                s,
                EdgeId(self.schema().load_edge as nat),
            ) == Some(StepId(0)),
    {
        if 1 <= s.0 < self.step_graph().steps.len() {
            assert(load_parent(self.step_graph@.steps[s.0 as int], self.schema));
        }
    }

    /// The steps of a link keep the load step first and have it as parent on the load edge.
    proof fn lemma_load_after(&self, l: StepsToLink)
        requires
            self.inv(),
        ensures
            load_ok(self.step_graph_after(l), self.schema()),
    {
        let d1 = self.step_graph_after(l);
        let base = self.step_graph().steps.len();
        lemma_load_no_value(self.schema());
        assert(d1.steps[0] == self.step_graph().steps[0]);
        assert forall|i: int| 1 <= i < d1.steps.len() implies #[trigger] load_parent(
            d1.steps[i],
            self.schema(),
        ) by {
            if i < base {
                assert(d1.steps[i] == self.step_graph().steps[i]);
            } else {
                self.lemma_step_graph_after_at(l, i - base);
                self.lemma_linked_parent(l, i - base, EdgeId(self.schema().load_edge as nat));
            }
        }
    }

    /// Whether `g` is well formed, for the session to test before it opens.
    pub fn check_schema(g: &StepSchema) -> (ok: bool)
        ensures
            ok == schema_ok(*g),
    {
        let n = g.edges.len();
        if g.input >= n || g.chain >= n || g.rule.across >= n || g.rule.within >= n
            || g.input_form.width == 0 {
            return false;
        }
        if !feed::check_feed_edge(g) || !valued::check_value_edges(g) {
            return false;
        }
        if g.load_stage == g.rule.stage || g.load_stage == g.rule.input_stage || g.load_stage
            == g.rule.first_stage {
            return false;
        }
        let mut a: usize = 0;
        while a < n
            invariant
                n == g.edges@.len(),
                a <= n,
                forall|x: int, y: int|
                    0 <= x < a && 0 <= y < n && x != y ==> g.edges@[x].id != g.edges@[y].id,
                g.chain < n,
                forall|x: int|
                    0 <= x < a ==> !(#[trigger] g.edges@[x]).kept || !g.edges@[x].chains
                        || !g.edges@[g.chain as int].chains,
                g.chain == g.input ==> forall|x: int| 0 <= x < a ==> !(#[trigger] g.edges@[x]).kept,
                forall|x: int| 0 <= x < a ==> (#[trigger] g.edges@[x]).id != g.load_edge,
            decreases n - a,
        {
            if g.edges[a].id == g.load_edge || g.edges[a].kept && (g.edges[a].chains
                && g.edges[g.chain].chains || g.chain == g.input) {
                return false;
            }
            let mut b: usize = 0;
            while b < n
                invariant
                    n == g.edges@.len(),
                    a < n,
                    b <= n,
                    forall|y: int| 0 <= y < b && y != a ==> g.edges@[a as int].id != g.edges@[y].id,
                decreases n - b,
            {
                if b != a && g.edges[a].id == g.edges[b].id {
                    return false;
                }
                b += 1;
            }
            a += 1;
        }
        true
    }

    /// The registered input, if `t` names a live root.
    pub fn input_token_ids(&self, t: &StepHandle) -> (w: Option<&[u8]>)
        requires
            self.inv(),
        ensures
            match w {
                Some(w) => self.fact(*t) matches Some(f) && f.step is None && f.input == w@
                    && f.token_ids == Some(Seq::<u8>::empty()) && w@.len() % self.width() == 0,
                None => self.fact(*t) matches Some(f) ==> f.step is Some,
            },
    {
        proof {
            if t.slot < self.slots@.len() {
                lemma_inputs_at(
                    self.slots@,
                    self.inputs@,
                    self.next_req,
                    self.schema.input_form.width,
                    t.slot as int,
                );
            }
        }
        let _ = self.find(t)?;
        match self.slots.root(t.slot) {
            Some(w) => Some(w.as_slice()),
            None => None,
        }
    }

    /// The bytes of one input token: the same for every request of the session.
    pub fn step_input_bytes(&self) -> (w: usize)
        ensures
            w as nat == self.width(),
    {
        self.schema.input_form.width
    }

    /// The form of one token of a request's input.
    pub fn step_input_form(&self) -> (r: &StepInputForm)
        ensures
            *r == self.schema().input_form,
            self.inv() ==> r.width > 0,
    {
        &self.schema.input_form
    }

    /// How many steps the run has, while it fits.
    #[allow(clippy::len_without_is_empty, reason = "the number of steps ever made, not a collection to test for emptiness")]
    pub fn len(&self) -> (n: Option<usize>)
        requires
            self.inv(),
        ensures
            n matches Some(n) ==> n == self.step_graph().steps.len(),
    {
        self.steps
    }

    /// A live step is a step of the run.
    pub proof fn lemma_step_in_run(&self, t: StepHandle)
        requires
            self.inv(),
            self.fact(t) matches Some(f) && f.step is Some,
        ensures
            (self.fact(t)->0.step->Some_0).0 < self.step_graph().steps.len(),
    {
        assert(self.slots@[t.slot as int].step is Some);
        assert(self.live_step_ok(self.slots@[t.slot as int].step->0));
    }

    /// The number of a live step in the step graph, while it fits: one array access.
    pub fn step_number(&self, t: &StepHandle) -> (n: Option<usize>)
        requires
            self.inv(),
        ensures
            n matches Some(x) ==> (self.fact(*t) matches Some(f) && f.step == Some(
                StepId(x as nat),
            )),
            n is None ==> (self.fact(*t) matches Some(f) ==> (f.step matches Some(s) ==> s.0
                > usize::MAX)),
    {
        let r = self.find(t)?;
        proof {
            assert(self.live_step_ok(self.slots@[t.slot as int].step->0));
        }
        r.step()
    }

    /// The number of a live step's parent on the input edge (`None` inside: it has none there),
    /// when the step's line knows it: two array accesses.
    pub fn input_parent_number(&self, t: &StepHandle) -> (p: Option<Option<usize>>)
        requires
            self.inv(),
        ensures
            p matches Some(n) ==> (self.fact(*t) matches Some(f) && f.step matches Some(s)
                && num_is(n, parent(self.step_graph(), s, input_edge(self.schema())->Some_0))),
    {
        let r = self.find(t)?;
        let ghost step = self.slots@[t.slot as int].step->0;
        proof {
            assert(self.live_step_ok(step));
            lemma_input_edge(self.schema);
        }
        if !r.numbered {
            return None;
        }
        let ip = self.schema.input;
        proof {
            assert(num_is(
                step.nums.parents->0[ip as int],
                parent(self.step_graph(), step.step->Some_0, edge(self.schema(), ip as int)),
            ));
        }
        Some(self.slots.parent(t.slot, ip))
    }

    /// **A live step's chain follows the input edge**: it ends at the step, its first step has no
    /// parent there, and each other step has the one before it as parent there.
    pub proof fn lemma_chain_parents(&self, t: StepHandle)
        requires
            self.inv(),
            self.fact(t) matches Some(f) && f.step is Some,
        ensures
            ({
                let f = self.fact_of(t);
                let e = input_edge(self.schema())->Some_0;
                &&& f.chain.len() > 0 && f.chain.last() == f.step->Some_0
                &&& forall|k: int|
                    0 <= k < f.chain.len() ==> parent(self.step_graph(), #[trigger] f.chain[k], e)
                        == if k == 0 {
                        None
                    } else {
                        Some(f.chain[k - 1])
                    }
            }),
    {
        let f = self.fact_of(t);
        let r = self.slots@[t.slot as int].step->0;
        assert(self.live_step_ok(r));
        lemma_input_edge(self.schema);
        let e = input_edge(self.schema())->Some_0;
        let s = f.step->Some_0;
        lemma_chain_back(self.step_graph(), s, e, f.chain, 0);
        assert forall|k: int| 0 <= k < f.chain.len() implies parent(
            self.step_graph(),
            #[trigger] f.chain[k],
            e,
        ) == if k == 0 {
            None
        } else {
            Some(f.chain[k - 1])
        } by {
            lemma_chain_parent_at(self.step_graph(), s, e, f.chain, k);
        }
    }

    /// How many tokens of its request's input the chain of live step `t` took in, when its tokens
    /// are exactly those and `root` names the root of the same request: one array access each.
    pub fn input_token_count(&self, t: &StepHandle, root: &StepHandle) -> (r: Option<usize>)
        requires
            self.inv(),
        ensures
            r matches Some(n) ==> (self.fact(*t) matches Some(f) && self.fact(*root) matches Some(g)
                && g.step is None && f.token_ids == Some(g.input.subrange(0, n * self.width()))),
    {
        let a = self.find(t)?;
        let b = self.find(root)?;
        proof {
            assert(self.live_step_ok(self.slots@[t.slot as int].step->0));
            assert(self.live_step_ok(self.slots@[root.slot as int].step->0));
            lemma_inputs_at(
                self.slots@,
                self.inputs@,
                self.next_req,
                self.schema.input_form.width,
                t.slot as int,
            );
            lemma_inputs_at(
                self.slots@,
                self.inputs@,
                self.next_req,
                self.schema.input_form.width,
                root.slot as int,
            );
        }
        if a.req != b.req || !b.is_root() {
            return None;
        }
        count_of(a.input_rows)
    }

    /// The request of a live step.
    #[allow(clippy::manual_map, reason = "Verus has no specification for Option::map with a closure")]
    pub fn request(&self, t: &StepHandle) -> (r: Option<ReqId>)
        ensures
            match r {
                Some(q) => self.fact(*t) matches Some(f) && f.req == q,
                None => self.fact(*t) is None,
            },
    {
        match self.find(t) {
            Some(r) => Some(ReqId(r.req)),
            None => None,
        }
    }

    /// The numbers of a live step's parents, one per edge of the graph. `None`: no live step, or a
    /// step whose number does not fit.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "submit_plan (e3-control) reads it"))]
    pub fn step_parents(&self, t: &StepHandle) -> (p: Option<Few<Option<usize>>>)
        requires
            self.inv(),
        ensures
            p matches Some(p) ==> self.fact(*t) matches Some(f) && f.step matches Some(s) && s.0
                < self.step_graph().steps.len() && parents_known(
                self.step_graph(),
                self.schema(),
                s,
                p@,
            ),
            p is None ==> (self.fact(*t) matches Some(f) ==> (f.step matches Some(s) ==> s.0
                > usize::MAX)),
    {
        let _ = self.find(t)?;
        proof {
            assert(self.live_step_ok(self.slots@[t.slot as int].step->0));
        }
        self.slots.parents(t.slot)
    }

    /// Whether the tokens that the chain of `t` took in are exactly `token_ids`.
    pub fn took(&self, t: &StepHandle, token_ids: &[u8]) -> (ok: bool)
        requires
            self.inv(),
        ensures
            ok == (self.fact(*t) matches Some(f) && f.token_ids == Some(token_ids@)),
    {
        if self.find(t).is_none() {
            return false;
        }
        let Some(h) = self.slots.token_ids(t.slot) else {
            return false;
        };
        let n = token_ids.len();
        proof {
            assert(token_ids@.subrange(0, n as int) =~= token_ids@);
        }
        match h.prefix_of(token_ids, n) {
            Some(k) => k == n,
            None => false,
        }
    }

    /// The schema.
    pub fn step_schema(&self) -> (g: &StepSchema)
        ensures
            *g == self.schema(),
    {
        &self.schema
    }

    /// Request `q` is registered with no last input step, and it has no live step: its first root
    /// may be minted.
    spec fn fresh_root(&self, q: ReqId) -> bool {
        &&& self.known_requests@.reqs.contains_key(q)
        &&& self.known_requests@.reqs[q].last is None
        &&& forall|k: int|
            0 <= k < self.slots@.len() ==> ((#[trigger] self.slots@[k]).step matches Some(r)
                ==> r.req != q)
    }

    /// Puts a new live step into an empty slot.
    #[allow(clippy::len_zero, reason = "Verus has no specification for Vec::is_empty")]
    fn mint(&mut self, step: UnplacedLiveStep) -> (t: StepHandle)
        requires
            old(self).inv(),
            step.right(old(self).slots.form()),
            old(self).live_step_ok(step.step@),
            input_ok(step.step@, old(self).inputs@, old(self).schema.input_form.width),
            live_step_tied(step.step@, old(self).known_requests@, old(self).schema),
            step.step@.root is Some ==> old(self).fresh_root(step.step@.req),
            step.step@.step matches Some(s) ==> steps_below(old(self).slots@, s.0),
        ensures
            final(self).known_requests == old(self).known_requests && final(self).given == old(
                self,
            ).given && final(self).known == old(self).known,
            final(self).inputs == old(self).inputs,
            final(self).next_req == old(self).next_req,
            final(self).inv(),
            final(self).same_run(*old(self)),
            final(self).all_steps_unchanged(*old(self)),
            final(self).slots.form() == old(self).slots.form(),
            final(self).row(t) == Some(step.step@),
            old(self).fact(t) is None,
            !final(self).is_claimed(t),
            final(self).unchanged_except_handle(*old(self), t),
            step.step@.step matches Some(s) ==> steps_below(final(self).slots@, s.0 + 1),
    {
        if self.free.len() > 0 {
            self.mint_free(step)
        } else {
            self.mint_new(step)
        }
    }

    /// Puts a new live step into the last free slot.
    fn mint_free(&mut self, step: UnplacedLiveStep) -> (t: StepHandle)
        requires
            old(self).inv(),
            old(self).free@.len() > 0,
            step.right(old(self).slots.form()),
            old(self).live_step_ok(step.step@),
            input_ok(step.step@, old(self).inputs@, old(self).schema.input_form.width),
            live_step_tied(step.step@, old(self).known_requests@, old(self).schema),
            step.step@.root is Some ==> old(self).fresh_root(step.step@.req),
            step.step@.step matches Some(s) ==> steps_below(old(self).slots@, s.0),
        ensures
            final(self).known_requests == old(self).known_requests && final(self).given == old(
                self,
            ).given && final(self).known == old(self).known,
            final(self).inputs == old(self).inputs,
            final(self).next_req == old(self).next_req,
            final(self).inv(),
            final(self).same_run(*old(self)),
            final(self).all_steps_unchanged(*old(self)),
            final(self).slots.form() == old(self).slots.form(),
            final(self).row(t) == Some(step.step@),
            old(self).fact(t) is None,
            !final(self).is_claimed(t),
            final(self).unchanged_except_handle(*old(self), t),
            step.step@.step matches Some(s) ==> steps_below(final(self).slots@, s.0 + 1),
    {
        let Some(slot) = self.free.pop() else { return vstd::pervasive::unreached() };
        proof {
            let before = old(self).free@;
            assert(before[before.len() - 1] == slot);
            assert(self.free@ =~= before.drop_last());
        }
        let generation = self.slots.generation(slot);
        let ghost s = Slot { generation, step: Some(step.step@) };
        proof {
            lemma_inputs_set(
                self.slots@,
                self.inputs@,
                self.next_req,
                self.schema.input_form.width,
                slot as int,
                s,
            );
            lemma_record_set(
                self.slots@,
                self.known_requests@,
                self.step_graph@,
                self.schema,
                slot as int,
                s,
            );
        }
        proof {
            lemma_ends_set(
                self.slots@,
                self.input_complete@,
                self.known_requests@,
                slot as int,
                s,
                false,
            );
            lemma_name_set(self.slots@, slot as int, s);
        }
        self.slots.put(slot, generation, step);
        self.claimed.set(slot, false);
        self.input_complete.set(slot, false);
        let t = StepHandle { session: self.number, slot, generation };
        proof {
            assert(self.unchanged_except_handle(*old(self), t)) by {
                reveal(Lineage::unchanged_except_handle);
            }
        }
        t
    }

    /// Puts a new live step into a new slot.
    fn mint_new(&mut self, step: UnplacedLiveStep) -> (t: StepHandle)
        requires
            old(self).inv(),
            old(self).free@.len() == 0,
            step.right(old(self).slots.form()),
            old(self).live_step_ok(step.step@),
            input_ok(step.step@, old(self).inputs@, old(self).schema.input_form.width),
            live_step_tied(step.step@, old(self).known_requests@, old(self).schema),
            step.step@.root is Some ==> old(self).fresh_root(step.step@.req),
            step.step@.step matches Some(s) ==> steps_below(old(self).slots@, s.0),
        ensures
            final(self).known_requests == old(self).known_requests && final(self).given == old(
                self,
            ).given && final(self).known == old(self).known,
            final(self).inputs == old(self).inputs,
            final(self).next_req == old(self).next_req,
            final(self).inv(),
            final(self).same_run(*old(self)),
            final(self).all_steps_unchanged(*old(self)),
            final(self).slots.form() == old(self).slots.form(),
            final(self).row(t) == Some(step.step@),
            old(self).fact(t) is None,
            !final(self).is_claimed(t),
            final(self).unchanged_except_handle(*old(self), t),
            step.step@.step matches Some(s) ==> steps_below(final(self).slots@, s.0 + 1),
    {
        let slot = self.slots.len();
        let ghost s = Slot { generation: 0, step: Some(step.step@) };
        proof {
            lemma_inputs_set(
                self.slots@,
                self.inputs@,
                self.next_req,
                self.schema.input_form.width,
                slot as int,
                s,
            );
            lemma_record_set(
                self.slots@,
                self.known_requests@,
                self.step_graph@,
                self.schema,
                slot as int,
                s,
            );
        }
        proof {
            lemma_ends_set(
                self.slots@,
                self.input_complete@,
                self.known_requests@,
                slot as int,
                s,
                false,
            );
            lemma_name_set(self.slots@, slot as int, s);
        }
        self.slots.push(step);
        self.claimed.push(false);
        self.input_complete.push(false);
        let t = StepHandle { session: self.number, slot, generation: 0 };
        proof {
            assert(self.unchanged_except_handle(*old(self), t)) by {
                reveal(Lineage::unchanged_except_handle);
            }
        }
        t
    }

    /// **`register`, for a later run of a request's text**: `asked.1` is the bytes of the tokens
    /// already delivered to its client, and its root has them.
    ///
    /// Registers the input `asked.0` of request `req`: at least one input token, each of the
    /// graph's width, one after the other, and each the key of a token that the request asks for
    /// (`keys`). `aux_inputs`: what the numbers in the keys name. Ids rise, so none is used twice.
    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    pub fn register_resumption(
        &mut self,
        req: ReqId,
        asked: ResumptionInput,
        Ghost(input_q): Ghost<ReqInput>,
        Ghost(seed): Ghost<u64>,
        Ghost(aux_inputs): Ghost<Map<(nat, nat), TensorDataV>>,
    ) -> (r: Result<StepHandle, Refused<ResumptionInput>>)
        requires
            old(self).inv(),
            input_tokens_keyed(
                old(self).schema().links(),
                input_q,
                input_tokens_of(old(self).schema(), asked.0@),
                aux_inputs,
            ) && names_say(old(self).names(), aux_inputs),
        ensures
            r is Ok ==> final(self).requests() == register_req(
                old(self).requests(),
                req,
                input_tokens_of(old(self).schema(), asked.0@),
                input_q,
                seed,
                aux_inputs,
                input_tokens_of(old(self).schema(), asked.1@),
            ),
            r is Err ==> final(self).requests() == old(self).requests(),
            final(self).known_requests().steps == old(self).known_requests().steps
                && final(self).step_in_unit() == old(self).step_in_unit() && final(self).names()
                == old(self).names() && final(self).ledger() == old(self).ledger(),
            final(self).inv(),
            final(self).name() == old(self).name() && final(self).number() == old(self).number(),
            final(self).schema() == old(self).schema() && final(self).step_graph() == old(
                self,
            ).step_graph() && final(self).learned() == old(self).learned(),
            final(self).all_steps_unchanged(*old(self)) && final(self).no_old_step_unclaimed(
                *old(self),
            ),
            match r {
                Ok(t) => is_root_of(*final(self), t, req, asked.0@) && final(self).next_req()
                    == req.0 + 1 && final(self).fact_of(t).delivered == asked.1@,
                Err(e) => {
                    &&& *final(self) == *old(self) && e.back == asked
                    &&& asked.0@.len() == 0 || asked.0@.len() % (old(self).width() as nat) != 0
                        || asked.1@.len() % (old(self).width() as nat) != 0 || req.0 < old(
                        self,
                    ).next_req() || req.0 == u64::MAX
                },
            },
    {
        proof {
            self.lemma_freed_itself();
        }
        let width = self.schema.input_form.width;
        let (token_ids, delivered) = asked;
        if token_ids.is_empty() || width == 0 || token_ids.len() % width != 0 || delivered.len()
            % width != 0 {
            return Err(Refused { why: CallRefusal::OutOfRange, back: (token_ids, delivered) });
        }
        if req.0 < self.next_req {
            return Err(Refused { why: CallRefusal::OutOfRange, back: (token_ids, delivered) });
        }
        if req.0 == u64::MAX {
            return Err(Refused { why: CallRefusal::Full, back: (token_ids, delivered) });
        }
        let ghost input = token_ids@;
        let ghost said = input_tokens_of(self.schema, delivered@);
        let ghost rl = ReqLine {
            input: input_q,
            resolved_seed: seed,
            tokens: input_tokens_of(self.schema, input),
            last: None,
            aux_inputs,
            delivered: said,
        };
        proof {
            lemma_inputs_register(
                self.slots@,
                self.inputs@,
                self.next_req,
                self.schema.input_form.width,
                req,
                input,
            );
            lemma_inputs_fresh(
                self.slots@,
                self.inputs@,
                self.next_req,
                self.schema.input_form.width,
                req,
            );
            lemma_record_register(
                self.slots@,
                self.known_requests@,
                self.step_graph@,
                self.schema,
                req,
                rl,
            );
            lemma_record_len(self.slots@, self.known_requests@, self.step_graph@, self.schema);
            self.lemma_kept();
            lemma_steps_register(
                self.seen(),
                self.schema,
                self.known_requests@,
                self.next_req,
                req,
                rl,
            );
            lemma_stages_register(
                self.step_graph@,
                self.schema,
                self.known_requests@,
                register_req(
                    self.known_requests@,
                    req,
                    input_tokens_of(self.schema, input),
                    input_q,
                    seed,
                    aux_inputs,
                    said,
                ),
            );
            assert(!self.known_requests@.reqs.contains_key(req));
            delivered_places::lemma_places_register(
                self.step_graph@,
                self.schema,
                LineageLog { steps: self.given@, reqs: self.known_requests@.reqs },
                req,
                rl,
            );
            lemma_link_kinds(self.schema);
            lemma_names_alike(self.known@@, self.known_requests@, aux_inputs);
            lemma_names_register(self.known@@, self.known_requests@, req, rl);
            lemma_register_values(
                self.step_graph@,
                schema_links(self.schema),
                self.known_requests@,
                req,
                rl,
            );
            lemma_valued_register(self.valued@, self.known_requests@, req, rl);
            lemma_ends_register(
                self.slots@,
                self.input_complete@,
                self.known_requests@,
                req,
                register_req(
                    self.known_requests@,
                    req,
                    input_tokens_of(self.schema, input),
                    input_q,
                    seed,
                    aux_inputs,
                    said,
                ),
            );
        }
        self.next_req = req.0 + 1;
        self.inputs = Ghost(self.inputs@.insert(req, input));
        self.known_requests = Ghost(
            register_req(
                self.known_requests@,
                req,
                input_tokens_of(self.schema, input),
                input_q,
                seed,
                aux_inputs,
                said,
            ),
        );
        proof {
            assert(input.subrange(0, 0) =~= Seq::<u8>::empty());
            assert(0 * width == 0);
        }
        proof {
            delivered_places::lemma_root_owes_delivered_tokens(
                req,
                self.known_requests@.reqs,
                self.schema,
                delivered@,
            );
        }
        let step = lines::new_live_root(self.slots.read_layout(), req, token_ids, delivered);
        let ghost mid = *self;
        let t = self.mint(step);
        proof {
            let n = old(self).step_graph().steps.len();
            Lineage::lemma_keeps(mid, *old(self), *self);
            Lineage::lemma_freed_new(*old(self), mid, *self, t, n);
        }
        Ok(t)
    }

    /// Registers the input of request `req`: at least one input token, each of the graph's width,
    /// one after the other, and each the key of a token that the request asks for (`keys`).
    /// `aux_inputs`: what the numbers in the keys name. Ids rise, so none is used twice.
    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    pub fn register(
        &mut self,
        req: ReqId,
        token_ids: Vec<u8>,
        Ghost(input_q): Ghost<ReqInput>,
        Ghost(seed): Ghost<u64>,
        Ghost(aux_inputs): Ghost<Map<(nat, nat), TensorDataV>>,
    ) -> (r: Result<StepHandle, Refused<Vec<u8>>>)
        requires
            old(self).inv(),
            input_tokens_keyed(
                old(self).schema().links(),
                input_q,
                input_tokens_of(old(self).schema(), token_ids@),
                aux_inputs,
            ) && names_say(old(self).names(), aux_inputs),
        ensures
            r is Ok ==> final(self).requests() == register_req(
                old(self).requests(),
                req,
                input_tokens_of(old(self).schema(), token_ids@),
                input_q,
                seed,
                aux_inputs,
                Seq::empty(),
            ),
            r is Err ==> final(self).requests() == old(self).requests(),
            final(self).known_requests().steps == old(self).known_requests().steps
                && final(self).step_in_unit() == old(self).step_in_unit() && final(self).names()
                == old(self).names() && final(self).ledger() == old(self).ledger(),
            final(self).inv(),
            final(self).name() == old(self).name() && final(self).number() == old(self).number(),
            final(self).schema() == old(self).schema() && final(self).step_graph() == old(
                self,
            ).step_graph() && final(self).learned() == old(self).learned(),
            final(self).all_steps_unchanged(*old(self)) && final(self).no_old_step_unclaimed(
                *old(self),
            ),
            match r {
                Ok(t) => is_root_of(*final(self), t, req, token_ids@) && final(self).next_req()
                    == req.0 + 1 && final(self).fact_of(t).delivered == Seq::<u8>::empty(),
                Err(e) => {
                    &&& *final(self) == *old(self) && e.back == token_ids
                    &&& token_ids@.len() == 0 || token_ids@.len() % (old(self).width() as nat) != 0
                        || req.0 < old(self).next_req() || req.0 == u64::MAX
                },
            },
    {
        proof {
            // An empty list of bytes is a whole number of input tokens: none.
            vstd::arithmetic::div_mod::lemma_mod_multiples_basic(
                0,
                self.schema.input_form.width as int,
            );
            vstd::arithmetic::div_mod::lemma_div_basics(self.schema.input_form.width as int);
            assert(input_tokens_of(self.schema(), Seq::empty()) =~= Seq::empty());
        }
        match self.register_resumption(
            req,
            (token_ids, Vec::new()),
            Ghost(input_q),
            Ghost(seed),
            Ghost(aux_inputs),
        ) {
            Ok(t) => Ok(t),
            Err(e) => Err(Refused { why: e.why, back: e.back.0 }),
        }
    }

    // ------------------------------------------------------------ Linking
    /// The index of the link's parent on the input edge: the parent whose tokens and chain new
    /// steps continue.
    // verus-lint: allow(no-new-open-spec): a verified policy proves the link predicates with it
    pub open spec fn input_parent_index(&self, l: StepsToLink) -> int {
        self.schema().input as int
    }

    /// The facts of a step a link names.
    // verus-lint: allow(no-new-open-spec): a verified policy proves the link predicates with it
    pub open spec fn fact_of(&self, t: StepHandle) -> StepFact {
        self.fact(t)->0
    }

    /// Every step `l` names is live.
    pub closed spec fn live_ok(&self, l: StepsToLink) -> bool {
        &&& forall|k: int| 0 <= k < l.parents@.len() ==> self.fact(#[trigger] l.parent(k)) is Some
        &&& l.take matches LinkInputs::Input { root, lo, hi } ==> self.fact(*root) is Some
        &&& l.take matches LinkInputs::Delivered { root, lo, hi } ==> self.fact(*root) is Some
    }

    /// All parents are of one request, one of them follows all of its input, and so does every
    /// parent that is a step, not the request's root: a step after a request's input reads no input
    /// step that stopped short of the last input token.
    pub closed spec fn after_input(&self, l: StepsToLink) -> bool {
        &&& l.parents@.len() > 0
        &&& forall|k: int|
            0 <= k < l.parents@.len() ==> self.fact_of(#[trigger] l.parent(k)).req == self.fact_of(
                l.parent(0),
            ).req
        &&& exists|k: int|
            0 <= k < l.parents@.len() && self.fact_of(#[trigger] l.parent(k)).input_done
        &&& forall|k: int|
            0 <= k < l.parents@.len() && (#[trigger] self.fact_of(l.parent(k))).step is Some
                ==> self.fact_of(l.parent(k)).input_done
    }

    /// The tokens `l` takes in continue the request's own input, or follow it once all of it is
    /// taken in. What a fed token must equal is the step rule's to say, not lineage's.
    pub closed spec fn inputs_continue_request(&self, l: StepsToLink) -> bool {
        match l.take {
            LinkInputs::Input { root, lo, hi } => {
                let token_ids = self.fact_of(*root).input;
                let w = self.width();
                &&& self.fact_of(*root).step is None
                &&& hi * w <= token_ids.len()
                &&& !self.schema().edges@[self.schema().input as int].chains ==> hi == lo + 1
                &&& hi * w == token_ids.len() ==> self.known_requests@.reqs[self.fact_of(
                    *root,
                ).req].last is None
                &&& l.parents@.len() == 0 ==> lo == 0
                &&& l.parents@.len() > 0 ==> self.fact_of(
                    l.parent(self.input_parent_index(l)),
                ).token_ids == Some(token_ids.subrange(0, lo * w))
                &&& forall|k: int|
                    0 <= k < l.parents@.len() ==> began_with(
                        token_ids,
                        lo * w,
                        self.fact_of(#[trigger] l.parent(k)),
                    )
                &&& self.values_ready(l)
            },
            LinkInputs::Fed { token_count: rows, token_id } => {
                &&& self.after_input(l)
                &&& token_id matches FedToken::Known(b) ==> plain_token_ids(self.schema(), b@)
                &&& fed_bytes(self.schema().filler(), token_id).len() == rows * self.width()
                &&& self.schema().rule.fed
                &&& !self.schema().edges@[self.schema().input as int].chains ==> rows
                    == 1
                // One input token, which is the output of the very step that it follows.
                &&& token_id matches FedToken::FromStep(n) ==> rows == 1
                    && self.schema().rule.feed is Some && self.fact_of(
                    l.parent(self.input_parent_index(l)),
                ).step == Some(StepId(n as nat))
                &&& self.parent_owes_none(l)
            },
            LinkInputs::Delivered { root, lo, hi } => {
                &&& self.after_input(l) && self.schema().rule.fed
                &&& !self.schema().edges@[self.schema().input as int].chains ==> hi - lo == 1
                &&& self.delivered_tokens_next(l, *root, lo as int, hi as int)
            },
            LinkInputs::Parent => self.after_input(l) && self.parent_owes_none(l),
        }
    }

    /// **The delivered tokens `lo..hi` that `root` has stand at their places**: the link goes on
    /// from the root's own request, after its whole input and the `lo` delivered tokens before
    /// them. So no such token can be left out, come twice or stand at another's place, and none can
    /// be changed, because a link names only their places.
    pub closed spec fn delivered_tokens_next(
        &self,
        l: StepsToLink,
        root: StepHandle,
        lo: int,
        hi: int,
    ) -> bool {
        let (f, p, w) = (
            self.fact_of(root),
            self.fact_of(l.parent(self.input_parent_index(l))),
            self.width() as int,
        );
        &&& f.step is None && p.req == f.req && hi * w <= f.delivered.len() && plain_token_ids(
            self.schema(),
            f.delivered,
        )
        &&& p.owes && p.chain.len() * w == f.input.len() + lo * w
    }

    /// The run that the link goes on has taken in all that was delivered to its client.
    pub closed spec fn parent_owes_none(&self, l: StepsToLink) -> bool {
        !self.fact_of(l.parent(self.input_parent_index(l))).owes
    }

    /// The run has still to take in delivered tokens after new step `j`.
    pub closed spec fn owes_delivered_tokens_after(&self, l: StepsToLink, j: int) -> bool {
        match l.take {
            LinkInputs::Input { root, .. } => self.fact_of(*root).owes,
            LinkInputs::Delivered { root, lo, hi } => (lo + j + 1) * self.width() != self.fact_of(
                *root,
            ).delivered.len(),
            _ => false,
        }
    }

    /// **The link's parents are where the graph's edges ask.** A link that takes in tokens (of the
    /// input, delivered or fed) has its request's root on every edge but the input edge. When only
    /// the GPU has its token, it has its input-edge parent on the feed edge too. A link that takes
    /// in nothing (`LinkInputs::Parent`) has, on each kept edge, the parent that its predecessor on
    /// the chain edge has there, when that predecessor is a step. It has its request's root on the
    /// feed edge, and it follows the steps that `goes_on_ok` says. So a step has a parent on the
    /// feed edge only when it reads that parent's output on the GPU (`lemma_linked_feed`).
    pub closed spec fn parents_ok(&self, l: StepsToLink) -> bool {
        let g = self.schema();
        &&& !(l.take is Parent) ==> forall|k: int|
            0 <= k < l.parents@.len() && k != self.input_parent_index(l) ==> self.other_parent_ok(
                l,
                #[trigger] l.parent(k),
                k,
            )
        &&& l.take is Parent && g.chain < l.parents@.len() ==> forall|k: int|
            0 <= k < l.parents@.len() && #[trigger] kept_edge(g, k) ==> (self.fact_of(
                l.parent(g.chain as int),
            ).step matches Some(p) ==> self.fact_of(l.parent(k)).step == parent(
                self.step_graph(),
                p,
                edge(g, k),
            ))
        &&& l.take is Parent ==> self.feed_at_root(l)
        &&& l.take is Parent ==> self.goes_on_ok(l)
    }

    /// The request whose last input token `l` takes in, if it takes one in: an input link whose
    /// tokens end where its root's input does.
    // verus-lint: allow(no-new-open-spec): a verified policy states which rows of a record may still be linked with it
    pub open spec fn completed_input_request(&self, l: StepsToLink) -> Option<ReqId> {
        match l.take {
            LinkInputs::Input { root, lo, hi } => if hi * self.width() == self.fact_of(
                *root,
            ).input.len() {
                Some(self.fact_of(*root).req)
            } else {
                None
            },
            _ => None,
        }
    }

    /// The bytes of the input tokens that the chain of new step `j` took in.
    pub closed spec fn consumed_token_bytes_after(&self, l: StepsToLink, j: int) -> Option<
        Seq<u8>,
    > {
        match l.take {
            LinkInputs::Input { root, lo, hi } => Some(
                self.fact_of(*root).input.subrange(
                    0,
                    self.consumed_input_tokens(l, j) * self.width(),
                ),
            ),
            LinkInputs::Fed { token_count: rows, token_id } => match self.fact_of(
                l.parent(self.input_parent_index(l)),
            ).token_ids {
                Some(before) if host_knows(token_id) => Some(
                    before + fed_bytes(self.schema().filler(), token_id).subrange(
                        0,
                        (j + 1) * self.width(),
                    ),
                ),
                _ => None,
            },
            LinkInputs::Delivered { root, lo, hi } => match self.fact_of(
                l.parent(self.input_parent_index(l)),
            ).token_ids {
                Some(before) => Some(
                    before + self.fact_of(*root).delivered.subrange(
                        lo * self.width(),
                        (lo + j + 1) * self.width(),
                    ),
                ),
                None => None,
            },
            LinkInputs::Parent => None,
        }
    }

    /// How many tokens of the input the chain of new step `j` took in, when the link takes in
    /// input.
    // verus-lint: allow(no-new-open-spec): callers read the tokens of the steps they get back
    pub open spec fn consumed_input_tokens(&self, l: StepsToLink, j: int) -> int {
        match l.take {
            LinkInputs::Input { root, lo, hi } => lo + j + 1,
            _ => 0,
        }
    }

    /// The facts of new step `j`.
    pub closed spec fn fact_after(&self, l: StepsToLink, j: int) -> StepFact {
        let from = match l.take {
            LinkInputs::Input { root, lo, hi } => self.fact_of(*root),
            _ => self.fact_of(l.parent(self.input_parent_index(l))),
        };
        StepFact {
            req: from.req,
            step: Some(StepId((self.step_graph().steps.len() + j) as nat)),
            input: from.input,
            token_ids: self.consumed_token_bytes_after(l, j),
            input_done: l.take is Input ==> self.consumed_input_tokens(l, j) * self.width()
                == from.input.len(),
            fed: match l.take {
                LinkInputs::Fed { token_count: rows, token_id } => Some(
                    fed_bytes(self.schema().filler(), token_id).subrange(
                        j * self.width(),
                        (j + 1) * self.width(),
                    ),
                ),
                LinkInputs::Delivered { root, lo, hi } => Some(
                    self.fact_of(*root).delivered.subrange(
                        (lo + j) * self.width(),
                        (lo + j + 1) * self.width(),
                    ),
                ),
                _ => None,
            },
            chain: self.chain_after(l, j),
            delivered: Seq::empty(),
            owes: self.owes_delivered_tokens_after(l, j),
        }
    }

    /// The chain of new step `j`: that of the link's parent on the input edge, then the link's
    /// steps up to `j` when the input edge chains inside the link, else `j` alone.
    pub closed spec fn chain_after(&self, l: StepsToLink, j: int) -> Seq<StepId> {
        let g = self.schema();
        let base = self.step_graph().steps.len();
        if g.input < l.parents@.len() {
            let pc = self.fact_of(l.parent(g.input as int)).chain;
            if g.edges@[g.input as int].chains {
                pc + Seq::new((j + 1) as nat, |x: int| StepId((base + x) as nat))
            } else {
                pc.push(StepId((base + j) as nat))
            }
        } else {
            Seq::empty()
        }
    }

    /// The parents of new step `j` on the first `k` edges.
    pub closed spec fn parents_after(&self, l: StepsToLink, j: int, k: nat) -> IMap<EdgeId, StepId>
        decreases k,
    {
        if k == 0 {
            IMap::empty()
        } else {
            let rest = self.parents_after(l, j, (k - 1) as nat);
            let edge = EdgeId(l.parents@[k - 1].0 as nat);
            if j > 0 && self.schema().edges@[k - 1].chains {
                rest.insert(edge, StepId((self.step_graph().steps.len() + j - 1) as nat))
            } else {
                match self.fact_of(l.parent(k - 1)).step {
                    Some(s) => rest.insert(edge, s),
                    None => rest,
                }
            }
        }
    }

    /// The stage of new step `j`.
    /// A step that takes in the input is at the input stage. But if the first output step takes in
    /// the last input token, the step that takes that token in is at the first output step's stage.
    /// A step that goes on from an output is at the stage for that. But if the first output step
    /// does not take in the last input token, a step whose parent on the input edge is the
    /// request's last input step is at the first output step's stage. On a kept input edge every
    /// later step has that parent, so all of them are.
    pub closed spec fn stage_after(&self, l: StepsToLink, j: int) -> StageId {
        let g = self.schema();
        match l.take {
            LinkInputs::Input { root, lo, hi } => if g.rule.input_first
                && self.consumed_input_tokens(l, j) * self.width() == self.fact_of(
                *root,
            ).input.len() {
                StageId(g.rule.first_stage as nat)
            } else {
                StageId(g.rule.input_stage as nat)
            },
            LinkInputs::Parent => if !g.rule.input_first && j == 0 && self.after_last_input(l) {
                StageId(g.rule.first_stage as nat)
            } else {
                StageId(g.rule.stage as nat)
            },
            LinkInputs::Fed { .. } | LinkInputs::Delivered { .. } => StageId(g.rule.stage as nat),
        }
    }

    /// The link's parent on the input edge is its request's last input step: an input step whose
    /// chain took in all of the input.
    pub closed spec fn after_last_input(&self, l: StepsToLink) -> bool {
        let f = self.fact_of(l.parent(self.schema().input as int));
        &&& f.input_done
        &&& f.step matches Some(p) && p.0 < self.step_graph().steps.len()
            && self.step_graph().steps[p.0 as int].stage == StageId(
            self.schema().rule.input_stage as nat,
        )
    }

    /// The step graph with the steps of `l` appended.
    pub closed spec fn step_graph_after(&self, l: StepsToLink) -> StepGraph {
        StepGraph {
            group: self.step_graph().group,
            steps: self.step_graph().steps + Seq::new(
                new_steps(self.schema(), l),
                |j: int|
                    Step {
                        stage: self.stage_after(l, j),
                        parents: self.linked_parents(l, j),
                        last: StepId(
                            (self.step_graph().steps.len() + j + self.group_steps_after_new(
                                l,
                                j,
                            )) as nat,
                        ),
                    },
            ),
        }
    }

    /// The new step of `l` that the `i`-th token returned names: each marked one, then the last.
    // verus-lint: allow(no-new-open-spec): callers read which step each token names
    pub open spec fn marked(&self, l: StepsToLink, i: int) -> int {
        if i < l.marks@.len() {
            l.marks@[i] as int
        } else {
            new_steps(self.schema(), l) - 1
        }
    }

    /// `self` is `old` with the steps of `l` appended, and `o` names the marked ones, then the
    /// last.
    pub closed spec fn linked(&self, old: Lineage, l: StepsToLink, o: Seq<StepHandle>) -> bool {
        &&& self.name() == old.name() && self.number() == old.number()
        &&& self.schema() == old.schema()
        &&& self.step_graph() == old.step_graph_after(l) && self.learned() == old.learned()
        &&& self.next_req() == old.next_req() && self.step_in_unit() == old.step_in_unit()
        &&& self.known_requests() == old.record_after(l) && self.requests().steps
            == old.given_after(l)
        &&& self.all_steps_unchanged(old) && self.no_old_step_unclaimed(old)
        &&& o.len() == l.marks@.len() + 1
        &&& forall|i: int|
            0 <= i < o.len() ==> self.fact(#[trigger] o[i]) == Some(
                old.fact_after(l, old.marked(l, i)),
            ) && !self.is_claimed(o[i])
    }

    /// `r` is the live step that new step `pos` of `l` becomes.
    spec fn made_live_step(&self, l: StepsToLink, pos: int, r: LiveStep) -> bool {
        &&& r.wf() && r.counted()
        &&& r.fact() == self.fact_after(l, pos)
        &&& r.nums.number matches Some(n) ==> n == self.step_graph().steps.len() + pos
        &&& input_ok(r, self.inputs@, self.schema.input_form.width)
        &&& r.nums.len matches Some(n) ==> n == self.chain_after(l, pos).len()
        &&& r.nums.stage matches Some(x) ==> self.stage_after(l, pos) == StageId(x as nat)
        &&& r.nums.parents matches Some(ps) ==> parents_known(
            self.step_graph_after(l),
            self.schema(),
            StepId((self.step_graph().steps.len() + pos) as nat),
            ps,
        )
    }

    /// The link's parent on the input edge is an earlier step whose chain lists the steps before it
    /// there, or a root with no chain.
    spec fn input_parent_ok(&self, l: StepsToLink) -> bool {
        let t = l.parent(self.schema().input as int);
        let f = self.fact_of(t);
        &&& f.step matches Some(p) ==> p.0 < self.step_graph().steps.len() && is_chain_to(
            self.step_graph(),
            p,
            input_edge(self.schema())->Some_0,
            f.chain,
        )
        &&& f.step is None ==> f.chain == Seq::<StepId>::empty()
    }

    /// The length of new step `pos`'s chain, while it fits: one read of the line of the input-edge
    /// parent.
    fn chain_len_at(&self, l: &StepsToLink, pos: usize) -> (n: Option<usize>)
        requires
            self.inv(),
            self.live_ok(*l),
            shape_ok(self.schema(), *l),
            pos < new_steps(self.schema(), *l),
        ensures
            n matches Some(x) ==> x == self.chain_after(*l, pos as int).len(),
    {
        let ip = self.schema.input;
        proof {
            assert(self.fact(l.parent(ip as int)) is Some);
            assert(self.slots@[l.parent(ip as int).slot as int].step is Some);
        }
        let line = self.find(l.parents[ip].1[0])?;
        proof {
            assert(self.live_step_ok(self.slots@[l.parent(ip as int).slot as int].step->0));
        }
        let before = count_of(line.len)?;
        let more = if self.schema.edges[ip].chains {
            pos.checked_add(1)?
        } else {
            1
        };
        before.checked_add(more)
    }

    /// The token that the engine fed at a live step: one array access.
    pub fn fed_input_token(&self, t: &StepHandle) -> (r: Option<&[u8]>)
        ensures
            r matches Some(b) ==> (self.fact(*t) matches Some(f) && f.fed == Some(b@)),
            r is None ==> (self.fact(*t) matches Some(f) ==> f.fed is None),
    {
        let _ = self.find(t)?;
        self.slots.fed(t.slot)
    }

    /// The position of the step `t` names in its request: its chain's length less one. `None`: no
    /// live step, a root, or a chain too long to count. One array access.
    pub fn position(&self, t: &StepHandle) -> (p: Option<usize>)
        requires
            self.inv(),
        ensures
            p matches Some(x) ==> self.fact(*t) matches Some(f) && f.chain.len() >= 1 && x
                == position_of(f),
    {
        let line = self.find(t)?;
        proof {
            assert(self.live_step_ok(self.slots@[t.slot as int].step->0));
        }
        match count_of(line.len) {
            Some(n) => if n >= 1 {
                Some(n - 1)
            } else {
                None
            },
            None => None,
        }
    }

    /// The number of the `pos`-th step a link appends, while it fits.
    fn number_at(&self, pos: usize) -> (n: Option<usize>)
        requires
            self.inv(),
        ensures
            n matches Some(x) ==> x == self.step_graph().steps.len() + pos,
            n is None ==> self.step_graph().steps.len() + pos > usize::MAX,
    {
        match self.steps {
            Some(k) => k.checked_add(pos),
            None => None,
        }
    }
}

/// `t` names the live root of request `req`, whose input is `token_ids`: no step yet, and no token
/// taken in.
// verus-lint: allow(no-new-open-spec): a verified policy reads each part of it
pub open spec fn is_root_of(s: Lineage, t: StepHandle, req: ReqId, token_ids: Seq<u8>) -> bool {
    &&& s.fact(t) matches Some(f) && f.req == req && f.step is None && f.input == token_ids
        && f.token_ids == Some(Seq::<u8>::empty()) && !f.input_done
    &&& !s.is_claimed(t)
}

/// **The schema is well formed**. Its input edge, its chain edge and the edges between and inside
/// records are edges of its list, and no two edges have one id. No kept edge chains if the chain
/// edge does, and a schema whose chain edge is its input edge keeps no edge. The load step's edge
/// is none of the edges, and its stage is none of the links' stages. An input token has at least
/// one byte, and the feed edge and the edges of the kinds of value are well formed (`feed_edge_ok`,
/// `value_edges_ok`). Fixed when the session opens.
///
/// Why a kept edge may chain when the chain edge does not: a kept edge speaks of a step's
/// predecessor on the chain edge. A link that takes in tokens has its request's root there, so none
/// of its steps has a predecessor; a link that takes in nothing adds one step.
pub closed spec fn schema_ok(g: StepSchema) -> bool {
    &&& g.input < g.edges@.len()
    &&& g.chain < g.edges@.len()
    &&& ids_unique(g)
    &&& forall|k: int|
        0 <= k < g.edges@.len() ==> !(#[trigger] g.edges@[k]).kept || !g.edges@[k].chains
            || !g.edges@[g.chain as int].chains
    &&& g.chain == g.input ==> forall|k: int|
        0 <= k < g.edges@.len() ==> !(#[trigger] g.edges@[k]).kept
    &&& load_apart(g)
    &&& g.input_form.width > 0
    &&& g.rule.across < g.edges@.len() && g.rule.within < g.edges@.len()
    &&& feed::feed_edge_ok(g)
    &&& valued::value_edges_ok(g)
}

/// The load step's edge is none of the schema's edges, and its stage is none of the stages links
/// add steps at.
pub closed spec fn load_apart(g: StepSchema) -> bool {
    &&& g.load_stage != g.rule.stage && g.load_stage != g.rule.input_stage && g.load_stage
        != g.rule.first_stage
    &&& forall|k: int| 0 <= k < g.edges@.len() ==> (#[trigger] g.edges@[k]).id != g.load_edge
}

/// The load step: step 0 of the step graph, at the load stage, with no parent.
// verus-lint: allow(no-new-open-spec): `parents_stay` and the request map read the load step
pub open spec fn load_step(g: StepSchema) -> Step {
    Step { stage: StageId(g.load_stage as nat), parents: IMap::empty(), last: StepId(0) }
}

/// The step graph of a new session: the load step alone. Its groups follow the input edge.
// verus-lint: allow(no-new-open-spec): what an opened session's step graph is, read as stated
pub open spec fn load_step_graph(g: StepSchema) -> StepGraph {
    StepGraph { steps: seq![load_step(g)], group: edge(g, g.input as int) }
}

/// A step after the load step: not at the load stage, and with the load step as parent on the load
/// edge.
spec fn load_parent(s: Step, g: StepSchema) -> bool {
    &&& s.stage != StageId(g.load_stage as nat)
    &&& s.parents.contains_key(EdgeId(g.load_edge as nat))
    &&& s.parents[EdgeId(g.load_edge as nat)] == StepId(0)
}

/// **Step 0 is the load step, and every later step has it as parent on the load edge.**
spec fn load_ok(d: StepGraph, g: StepSchema) -> bool {
    &&& d.steps.len() >= 1
    &&& d.steps[0] == load_step(g)
    &&& forall|i: int| 1 <= i < d.steps.len() ==> #[trigger] load_parent(d.steps[i], g)
}

/// A step's position in its request: the length of its chain less one (its first step is at 0).
// verus-lint: allow(no-new-open-spec): the step table and a policy read a step's position with it
pub open spec fn position_of(f: StepFact) -> int {
    f.chain.len() - 1
}

/// Edge `k` of the schema as an edge of the step graph.
// verus-lint: allow(no-new-open-spec): a verified policy reads the edges with it
pub open spec fn edge(g: StepSchema, k: int) -> EdgeId {
    EdgeId(g.edges@[k].id as nat)
}

/// No two edges of the schema have one id.
pub closed spec fn ids_unique(g: StepSchema) -> bool {
    forall|a: int, b: int|
        0 <= a < g.edges@.len() && 0 <= b < g.edges@.len() && a != b ==> g.edges@[a].id
            != g.edges@[b].id
}

/// Edge `k` is a kept edge, judged from the chain edge.
// verus-lint: allow(no-new-open-spec): a verified policy proves its links with it
pub open spec fn kept_edge(g: StepSchema, k: int) -> bool {
    &&& g.chain < g.edges@.len()
    &&& k != g.chain
    &&& g.edges@[k].kept
}

/// **Every step keeps, on each kept edge, the parent of its predecessor on the chain edge**, when
/// it has one there.
pub closed spec fn kept_ok(d: StepGraph, g: StepSchema) -> bool {
    ids_unique(g) ==> forall|i: int, k: int|
        #![trigger d.steps[i], kept_edge(g, k)]
        0 <= i < d.steps.len() && 0 <= k < g.edges@.len() && kept_edge(g, k) ==> (parent(
            d,
            StepId(i as nat),
            edge(g, g.chain as int),
        ) matches Some(p) ==> parent(d, StepId(i as nat), edge(g, k)) == parent(d, p, edge(g, k)))
}

/// The number `n` names the parent `p`: `None` for no parent.
// verus-lint: allow(no-new-open-spec): proofs read a row's parents with it
pub open spec fn num_is(n: Option<usize>, p: Option<StepId>) -> bool {
    match n {
        Some(x) => p == Some(StepId(x as nat)),
        None => p is None,
    }
}

/// `ps` names step `s`'s parent on each edge of the schema.
pub closed spec fn parents_known(
    d: StepGraph,
    g: StepSchema,
    s: StepId,
    ps: Seq<Option<usize>>,
) -> bool {
    &&& ps.len() == g.edges@.len()
    &&& forall|k: int| 0 <= k < ps.len() ==> #[trigger] num_is(ps[k], parent(d, s, edge(g, k)))
}

/// `parents_known`, for one edge.
pub proof fn lemma_parent_known(
    d: StepGraph,
    g: StepSchema,
    s: StepId,
    ps: Seq<Option<usize>>,
    k: int,
)
    requires
        parents_known(d, g, s, ps),
        0 <= k < g.edges@.len(),
    ensures
        ps.len() == g.edges@.len(),
        num_is(ps[k], parent(d, s, edge(g, k))),
{
}

/// `parents_known`, from what the list has on each edge.
pub proof fn lemma_parents_from(d: StepGraph, g: StepSchema, s: StepId, ps: Seq<Option<usize>>)
    requires
        ps.len() == g.edges@.len(),
        forall|k: int| 0 <= k < ps.len() ==> num_is(#[trigger] ps[k], parent(d, s, edge(g, k))),
    ensures
        parents_known(d, g, s, ps),
{
}

/// The schema's input edge, when its index names an edge whose id no other edge has.
pub closed spec fn input_edge(g: StepSchema) -> Option<EdgeId> {
    if g.input < g.edges@.len() && forall|k: int|
        0 <= k < g.edges@.len() && k != g.input ==> #[trigger] g.edges@[k].id
            != g.edges@[g.input as int].id {
        Some(EdgeId(g.edges@[g.input as int].id as nat))
    } else {
        None
    }
}

/// The step `back` before `s` on `e`, read off a chain that lists them.
pub proof fn lemma_chain_back(d: StepGraph, s: StepId, e: EdgeId, chain: Seq<StepId>, back: nat)
    requires
        is_chain_to(d, s, e, chain),
    ensures
        ancestor(d, s, e, back) == (if back < chain.len() {
            Some(chain[chain.len() - 1 - back])
        } else {
            None
        }),
{
}

/// A well-formed schema's input edge is the edge its input index names.
pub proof fn lemma_input_edge(g: StepSchema)
    requires
        schema_ok(g),
    ensures
        g.input < g.edges@.len() && g.chain < g.edges@.len(),
        input_edge(g) == Some(EdgeId(g.edges@[g.input as int].id as nat)),
        g.rule.across < g.edges@.len(),
{
}

/// `chain` lists the steps before `s` on edge `e`, and `s`, first step first: the step `back`
/// before `s` is `chain[len - 1 - back]`, and there is none past the chain.
pub closed spec fn is_chain_to(d: StepGraph, s: StepId, e: EdgeId, chain: Seq<StepId>) -> bool {
    forall|back: nat| #[trigger]
        ancestor(d, s, e, back) == (if back < chain.len() {
            Some(chain[chain.len() - 1 - back])
        } else {
            None
        })
}

/// A live step's request is registered with the step's input, and when the step counts the input
/// tokens that its chain took in, its tokens are exactly those.
spec fn input_ok(r: LiveStep, inputs: Map<ReqId, Seq<u8>>, width: usize) -> bool {
    &&& inputs.contains_key(r.req) && inputs[r.req] == r.input && r.input.len() % (width as nat)
        == 0
    &&& r.nums.input_rows matches Some(n) ==> r.history == Some(r.input.subrange(0, n * width))
}

/// Every registered request's id is below the next one, and every live step is [`input_ok`].
#[verifier::opaque]
spec fn inputs_ok(
    slots: Seq<Slot>,
    inputs: Map<ReqId, Seq<u8>>,
    next_req: u64,
    width: usize,
) -> bool {
    &&& forall|q: ReqId| #[trigger] inputs.contains_key(q) ==> q.0 < next_req
    &&& forall|k: int|
        0 <= k < slots.len() ==> ((#[trigger] slots[k]).step matches Some(r) ==> input_ok(
            r,
            inputs,
            width,
        ))
}

} // verus!
