//! The one interface through which the session drives the engine.
//!
//! Only the session calls the engine: its [`EngineHandle`] is lent to nobody, and nothing here
//! calls back. [`EngineHandle::open`] makes the handle of a new session, never a second one for an
//! existing session: it takes a [`SessionNumber`], which the process gives out only once.
//!
//! The value that a caller holds only names a step ([`StepHandle`]). The name is looked up in the
//! session's own tables. So a wrong, old or foreign value is refused or names something live of
//! this session, and never brings in a fact from outside.
//!
//! The pages of the request slots say what is in a store's cells
//! (`coral_runtime_table_checks::request_cells`): which request a page belongs to, and which step
//! each cell holds.
#[cfg(verus_keep_ghost)]
pub use coral_runtime_session_tables::lineage::{schema_ok, lemma_input_edge};
#[cfg(verus_keep_ghost)]
pub use coral_runtime_session_tables::ids::{asked_shapes, given};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    input_edge, input_token_at, is_root_of, lemma_parent_known, lemma_plain_token, line, new_steps,
    num_is, parents_known, schema_links, shape_ok, with_took,
};
pub use coral_runtime_session_tables::lineage::{
    FedToken, ClaimedStep, Lineage, StepsToLink, StepInputForm, StepEdge, RuleStages, StepFact,
    StepSchema, StepHandle, StepWindow, LinkInputs,
};
pub use coral_runtime_session_tables::lineage::keys::ledger_for_kinds;
pub use coral_runtime_session_tables::refused::{CallErr, SessionFault, Refused, CallRefusal};
pub use coral_runtime_output_streams::release::ReleasedItems;
pub use coral_runtime_output_streams::stream::Stream;
pub use coral_runtime_session_tables::ids::{
    count_allocatable_units, SessionNumber, StepSlot, StoreId, StoreShape,
};
pub use coral_graph_ir::plugin::op::OpList;
pub use coral_runtime_plugin::plugin::step_rule::StepRule;
use coral_runtime_plugin::plugin::tensor::TensorRef;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
use coral_spec::model::value::TensorDataV;
use coral_spec::serving::request::{ReqId, ReqInput};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    input_tokens_of, load_step, register_req, names_one, names_say, one_named,
    requests::{step_graph_feed_parent, values::input_tokens_keyed, HeldValue},
    ReqLine,
};
use coral_runtime_session_tables::lineage::ValueHolder;
use coral_runtime_session_tables::numbers::{AuxiliaryInput, ValueNumbers};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::numbers::named_by;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{parent, StageId, StepGraph, StepId};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::{all_sourced, lemma_padded, padded, InvocationCellUse};
use std::sync::Arc;
use vstd::prelude::*;
use vstd::resource::Loc;

pub mod admission;
pub mod apart;
pub mod built;
pub mod deliver;
mod fed_lists;
pub mod find;
pub mod item_lines;
pub mod for_session;
pub mod outputs;
pub mod pass_positions;
pub mod owned_sizes;
pub mod marks;
pub mod prefix_cache;
pub mod planned;
pub mod policy;
pub mod inbox_given;
pub mod intake;
pub mod read_tokens;
pub mod record_works;
pub mod rows;
pub mod request_buffers;
pub mod request_slot_ops;
pub mod single;
#[cfg(verus_keep_ghost)]
pub use single::{ends::lemma_single_ends, lemma_one_rows, last_step_of_link, runs_one};
pub use single::single;
#[cfg(verus_keep_ghost)]
pub use apart::last_input_tokens_once;
pub mod batched_requests;
pub mod apart_rows;
pub mod ahead;
pub mod full;
pub mod seen;
mod value_step;
pub use batched_requests::in_table_order;
#[cfg(verus_keep_ghost)]
pub use batched_requests::table_order;
pub mod taken;
pub mod writes;
use rows::ChainStore;
#[cfg(verus_keep_ghost)]
pub use request_buffers::{left_by, lemma_listed_push, uses_listed};
#[cfg(verus_keep_ghost)]
pub(crate) use request_buffers::{
    lemma_left_by_records, lemma_request_buffers_inv_of, BufferAssignment,
};
#[cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "a ghost struct's field")
)]
pub use request_buffers::BufferUse;
pub use request_buffers::RequestBuffers;
#[cfg(verus_keep_ghost)]
pub use rows::reads_input_chains;
pub use rows::InvocationPart;
pub use policy::PageReusePolicy;
pub use outputs::Outputs;

use coral_runtime_table_checks::request_cells::states_seen::{StatesOwnerHalf, StatesStoreHalf};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::request_cells::states_seen::{no_state_in, units_of, units_since};

verus! {

/// The chain stores `s` have as many units, and as many reserved pages, as the stores that a
/// session is opened for.
#[verifier::opaque]
pub open spec fn units_fit(s: Seq<ChainStore>, stores: Seq<StoreShape>) -> bool {
    forall|e: int|
        0 <= e < s.len() ==> (#[trigger] s[e]).store.0 < stores.len() && s[e].units
            == stores[s[e].store.0 as int].units && s[e].reserved_pages
            == stores[s[e].store.0 as int].reserved_pages
}

/// What distinguishes one session from another: the ghost names of its tables, by which a policy's
/// invariant says whose steps it holds, and the number that a caller's names carry.
pub ghost struct SessionName {
    /// The name for claimed steps (a [`ClaimedStep`]'s `name`).
    pub steps: Loc,
    /// The name for what the session's prefix cache saw last (`seen::Seen`).
    pub cache: Loc,
    /// The number that the session was opened with. By it another session's name is refused, and no
    /// fact rests on it. If two sessions had one number, each would accept the other's names
    /// wherever the slot and the generation are live there, and act on its own step at that place.
    /// That the numbers differ rests on the one counter that gives them ([`SessionNumber::next`]);
    /// no theorem states it.
    pub number: u64,
}

/// The session's whole state, for code that Verus checks.
pub struct EngineHandle<O: OpList, R: StepRule<O>> {
    steps: Lineage,
    outs: Outputs,
    stores: Vec<ChainStore>,
    /// The sizes of these stores, which a step lends to the writer of its block. Computed once.
    owned: Vec<coral_runtime_table_checks::staged_facts::owned_rows::OwnedPages>,
    /// `reads_input_chains` of the graph. If it is false, no batched request can be checked or run.
    whole: bool,
    rule: R,
    /// The session has stopped on a fault: what its last records left in memory is not known.
    broken: bool,
    /// The stores that the session was opened for: the units of each, and the cells of a unit.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
    shapes: Ghost<Seq<(nat, nat)>>,
    /// The pages of the request slots, and what is in them.
    pages: coral_runtime_table_checks::request_cells::RequestSlotPages,
    /// Which recurrent states the session's store saw last: this side's half of the record.
    recurrent_states: coral_runtime_table_checks::request_cells::states_seen::StatesOwnerHalf,
    /// The run and the pages as the session's prefix cache saw them last. The cache has the other
    /// half.
    seen: seen::SeenHere,
    /// The full pages that wait to be offered to the prefix cache, each with the step at its end.
    full: full::WaitingPages,
    /// Which requests leave a mid-prompt state.
    leaving: apart_rows::Leaving,
    _ops: core::marker::PhantomData<O>,
}

/// `last` for a batched request that feeds `n` steps: the first follows a step whose output is
/// `last`, and the others follow each other.
// verus-lint: allow(no-new-open-spec): a verified policy proves the step rule's `feed_ok` of it
pub open spec fn fed_last(last: TensorDataV, n: nat) -> Seq<Option<TensorDataV>> {
    Seq::new(
        n,
        |j: int|
            if j == 0 {
                Some(last)
            } else {
                None
            },
    )
}

/// `up` for a batched request that feeds `n` steps: each follows the one before it.
// verus-lint: allow(no-new-open-spec): a verified policy proves the step rule's `feed_ok` of it
pub open spec fn fed_up(n: nat) -> Seq<Option<u32>> {
    Seq::new(
        n,
        |j: int|
            if j == 0 {
                None
            } else {
                Some((j - 1) as u32)
            },
    )
}

/// `fed` for the rows that `t` feeds: each is a row of the form `f`. It is empty if `t` feeds none.
// verus-lint: allow(no-new-open-spec): a verified policy proves the step rule's `feed_ok` of it
pub open spec fn fed_rows(f: StepInputForm, t: LinkInputs) -> Seq<TensorDataV> {
    match t {
        LinkInputs::Fed { token_count: tokens, token_id: FedToken::Known(bytes) } => Seq::new(
            tokens as nat,
            |j: int|
                TensorDataV {
                    codec: f.codec,
                    shape: nats(f.shape@),
                    bytes: bytes@.subrange(j * f.width, j * f.width + f.width),
                },
        ),
        _ => Seq::empty(),
    }
}

/// The run `b` has the steps, the graph and the requests of `a`, as they were given: what the host
/// has read since of the tokens that steps took on the device may differ.
// verus-lint: allow(no-new-open-spec): the part of read_since that the session's clauses read
pub open spec fn given_same(b: Lineage, a: Lineage) -> bool {
    &&& b.name() == a.name() && b.number() == a.number() && b.schema() == a.schema()
    &&& b.step_graph() == a.step_graph() && b.next_req() == a.next_req() && b.requests()
        == a.requests() && b.step_in_unit() == a.step_in_unit()
}

/// Step `x` took its token on the device from the step that `before` names.
// verus-lint: allow(no-new-open-spec): what learn_token says of the steps that learn
pub open spec fn took_from(s: Lineage, x: StepId, before: StepHandle) -> bool {
    s.fact(before) is Some && s.fact(before)->0.step is Some && step_graph_feed_parent(
        s.step_graph(),
        schema_links(s.schema()),
        x,
    ) == s.fact(before)->0.step
}

/// The step that `a` tells of knows its tokens in `b`, which it did not in `a`. All else that is
/// told of it is the same.
// verus-lint: allow(no-new-open-spec): the case of read_since
pub open spec fn knows_since(a: Option<StepFact>, b: Option<StepFact>) -> bool {
    match (a, b) {
        (Some(f), Some(g)) => f.token_ids is None && g == (StepFact {
            token_ids: g.token_ids,
            fed: g.fed,
            ..f
        }),
        _ => false,
    }
}

/// **The record `b` is `a` but for what the host has read since**: the same steps, given the same,
/// and the same live names. A live step whose tokens were not known may have them now.
pub closed spec fn read_since(b: Lineage, a: Lineage) -> bool {
    &&& given_same(b, a)
    &&& forall|u: StepHandle| #[trigger] b.fact(u) == a.fact(u) || knows_since(a.fact(u), b.fact(u))
}

/// **The steps that take the token of step `p` have learned it** once it was read: `mid` is `was`
/// with that one output read. `t` names such a step, and learned the same token if it was told
/// before.
proof fn lemma_told(was: Lineage, t: StepHandle, before: StepHandle, p: StepId, v: TensorDataV)
    requires
        was.inv(),
        was.token_ids_like_input(IMap::empty().insert(p, v)),
        was.fact(before) matches Some(b) && b.step == Some(p),
        was.fact(t) matches Some(f) && f.step matches Some(x) && took_from(was, x, before),
        forall|x: StepId|
            #![trigger was.learned().contains(x)]
            was.learned().contains(x) && took_from(was, x, before) ==> line(
                was.known_requests().steps,
                x,
            ).token == Some(v),
    ensures
        ({
            let mid = was.with_outputs_read(IMap::empty().insert(p, v));
            &&& mid.inv() && read_since(mid, was) && mid.fed_token_known(t, v)
            &&& (mid.fact(t)->0.step->0).0 < mid.known_requests().steps.len()
            &&& mid.known_requests().steps.len() == was.known_requests().steps.len()
            &&& forall|x: StepId| #[trigger]
                mid.learned().contains(x) ==> x.0 < mid.known_requests().steps.len()
            &&& forall|x: StepId| #[trigger]
                mid.learned().contains(x) ==> if took_from(was, x, before) {
                    line(mid.known_requests().steps, x).token == Some(v)
                } else {
                    was.learned().contains(x) && line(mid.known_requests().steps, x).token == line(
                        was.known_requests().steps,
                        x,
                    ).token
                }
        }),
{
    let read = IMap::<StepId, TensorDataV>::empty().insert(p, v);
    let mid = was.with_outputs_read(read);
    was.lemma_outputs_learned(read);
    mid.lemma_same_except_learned(was);
    was.lemma_learned_have_lines();
    mid.lemma_learned_have_lines();
    assert forall|x: StepId| #[trigger] mid.learned().contains(x) implies if took_from(
        was,
        x,
        before,
    ) {
        line(mid.known_requests().steps, x).token == Some(v)
    } else {
        was.learned().contains(x) && line(mid.known_requests().steps, x).token == line(
            was.known_requests().steps,
            x,
        ).token
    } by {
        assert(mid.learned().contains(x) == (was.learned().contains(x) || was.token_for(
            read,
            x,
        ) is Some));
        assert(x.0 < was.known_requests().steps.len());
        assert(read.contains_key(p) && read[p] == v);
    }
    let x = was.fact(t)->0.step->0;
    was.lemma_filler(x);
    assert(was.learned().contains(x) || was.token_for(read, x) is Some);
    assert(mid.learned().contains(x));
}

/// The step that `t` names learned its chain's tokens, and every other line and fact is as it was.
proof fn lemma_learned_one_more(was: Lineage, mid: Lineage, new: Lineage, t: StepHandle)
    requires
        read_since(mid, was),
        new.inv() && given_same(new, mid) && new.learned() == mid.learned(),
        forall|x: StepId| #[trigger]
            mid.learned().contains(x) ==> x.0 < mid.known_requests().steps.len(),
        new == mid || {
            &&& mid.fact(t) matches Some(f) && f.step matches Some(s) && f.token_ids is None && s.0
                < mid.known_requests().steps.len() && (exists|tokens: Seq<TensorDataV>|
                new.known_requests() == #[trigger] with_took(mid.known_requests(), s, tokens))
            &&& knows_since(mid.fact(t), new.fact(t))
            &&& forall|u: StepHandle| #[trigger] new.fact(u) is Some ==> mid.fact(u) is Some
            &&& forall|u: StepHandle| #[trigger]
                mid.fact(u) is Some && u.place() != t.place() ==> new.keeps(mid, u)
        },
        forall|u: StepHandle| #[trigger] mid.fact(u) == was.fact(u),
    ensures
        read_since(new, was),
        forall|x: StepId| #[trigger]
            new.learned().contains(x) ==> line(new.known_requests().steps, x).token == line(
                mid.known_requests().steps,
                x,
            ).token,
        new != mid ==> forall|u: StepHandle|
            u.place() != t.place() ==> #[trigger] new.fact(u) == was.fact(u),
{
    if new != mid {
        assert forall|u: StepHandle| #[trigger]
            new.fact(u) == was.fact(u) || knows_since(was.fact(u), new.fact(u)) by {
            if u.place() == t.place() {
                new.lemma_same_place(u, t);
                mid.lemma_same_place(u, t);
            } else if mid.fact(u) is Some {
                assert(new.keeps(mid, u));
            }
        }
        assert forall|u: StepHandle| u.place() != t.place() implies #[trigger] new.fact(u)
            == was.fact(u) by {
            if mid.fact(u) is Some {
                assert(new.keeps(mid, u));
            }
        }
        reveal(with_took);
        let s = mid.fact(t)->0.step->0;
        let tokens = choose|tokens: Seq<TensorDataV>|
            new.known_requests() == #[trigger] with_took(mid.known_requests(), s, tokens);
        assert forall|x: StepId| #[trigger] new.learned().contains(x) implies line(
            new.known_requests().steps,
            x,
        ).token == line(mid.known_requests().steps, x).token by {
            assert(mid.learned().contains(x));
            let l = mid.known_requests().steps;
            assert(x.0 < l.len());
            let l2 = with_took(mid.known_requests(), s, tokens).steps;
            assert(l2.len() == l.len());
            if x.0 == s.0 {
                assert(l2[x.0 as int].token == line(l, s).token);
            } else {
                assert(l2[x.0 as int] == l[x.0 as int]);
            }
        }
    }
}

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// The live steps and the run's step graph.
    pub closed spec fn steps(&self) -> Lineage {
        self.steps
    }

    /// **What each record took**, one entry per record: the steps of its batched requests, and the
    /// pages that they lie in. The request slots' pages keep the list.
    // verus-lint: allow(no-new-open-spec): a name for a part of `pages`
    pub open spec fn taken(&self) -> Seq<InvocationCellUse> {
        self.pages().log().taken
    }

    /// How many of the first records were noted as over (`note_collected`): what only these records
    /// used may be freed. The session shows that this is at most the number it collected.
    // verus-lint: allow(no-new-open-spec): a name for a part of `pages`
    pub open spec fn finished_record_count(&self) -> nat {
        self.pages().stores().last_invocations().1
    }

    /// The outputs that requests may continue from.
    pub closed spec fn outputs(&self) -> Outputs {
        self.outs
    }

    /// The output delivered at the live step `t`, while its request may continue from it. The
    /// output of a step of a later run is stored under the number of the client's request
    /// (`Outputs::client`).
    pub closed spec fn output(&self, t: StepHandle) -> Option<TensorDataV> {
        match self.steps.fact(t) {
            Some(f) => match f.step {
                Some(s) => self.outs.of_step(self.outs.client(f.req), s),
                None => None,
            },
            None => None,
        }
    }

    /// The deployment's step rule.
    pub closed spec fn rule(&self) -> R {
        self.rule
    }

    /// Whether the session has stopped on a fault (`note_broken`).
    pub closed spec fn broken(&self) -> bool {
        self.broken
    }

    /// The request slots' pages.
    pub closed spec fn pages(&self) -> coral_runtime_table_checks::request_cells::RequestSlotPages {
        self.pages
    }

    /// The invariant that every primitive keeps.
    pub closed spec fn inv(&self) -> bool {
        &&& self.steps.inv()
        &&& forall|i: int| 0 <= i < self.stores@.len() ==> (#[trigger] self.stores@[i]).size > 0
        &&& rows::has_stores(self.stores@, self.steps.schema()) && rows::stores_once(self.stores@)
        &&& rows::only_stores(
            self.stores@,
            self.steps.schema(),
            self.shapes@,
            self.steps.schema().windows@.len() as int,
        )
        &&& self.pages_stand() && owned_sizes::sizes_are(self.owned@, self.stores@)
        &&& forall|n: int|
            0 <= n < self.pages.log().taken.len() ==> (#[trigger] self.pages.log().taken[n]).cells
                == taken::cells_of(self.stores@)
        &&& self.whole ==> reads_input_chains(self.steps.schema())
        &&& self.seen.since(self.steps, self.pages) && self.full.right(
            self.pages,
        )
        // The request slots' units have no state that the store did not see.
        &&& self.recurrent_states.since(units_of(self.pages))
    }

    /// The ghost name of the record of which states the session's store saw last. The session has
    /// the other half ([`StatesStoreHalf`]).
    pub closed spec fn states_name(&self) -> vstd::resource::Loc {
        self.recurrent_states.name()
    }

    /// Gives the session its half, once. `None`: it was already given.
    pub fn take_recurrent_states_half(&mut self) -> (t: Option<StatesStoreHalf>)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).same_session(*old(self)) && final(self).steps() == old(
                self,
            ).steps() && final(self).pages() == old(self).pages(),
            t matches Some(t) ==> t.name() == final(self).states_name() && no_state_in(t.seen()),
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

        }
        self.recurrent_states.give(Ghost(units_of(self.pages)))
    }

    /// **What the session learns of the units from its half**: they hold no state that its store
    /// did not see.
    pub fn states_agree(&self, there: &StatesStoreHalf)
        requires
            self.inv() && there.name() == self.states_name(),
        ensures
            units_since(there.seen(), units_of(self.pages())),
    {
        self.recurrent_states.agree(there, Ghost(units_of(self.pages)))
    }

    /// The ghost name of what the session's prefix cache saw last.
    pub closed spec fn cache_name(&self) -> Loc {
        self.seen.name()
    }

    /// The ghost names of the session, and its number. A policy's own invariant uses them.
    // verus-lint: allow(no-new-open-spec): a name for parts of `steps`
    pub open spec fn name(&self) -> SessionName {
        SessionName {
            steps: self.steps().name(),
            cache: self.cache_name(),
            number: self.steps().number(),
        }
    }

    /// The session, its graph, its rule, its next request number, its outputs, its stores and its
    /// count of finished records are those of `old`, what copies in flight held is still held, and
    /// no record was linked since.
    // verus-lint: allow(no-new-open-spec): a verified policy reads each part of it
    pub open spec fn same_session(&self, old: Self) -> bool {
        self.same_except_records(old) && self.taken() == old.taken()
    }

    /// `same_session`, except that the end of a copy may have been noted.
    // verus-lint: allow(no-new-open-spec): `same_session` without the pages that the copies hold
    pub open spec fn same_except_copies(&self, old: Self) -> bool {
        self.same_rest(old) && self.taken() == old.taken()
    }

    /// `same_session`, except that records may have been linked.
    ///
    /// What a copy in flight holds is still held (`RequestSlotPages::copy_holds`).
    // verus-lint: allow(no-new-open-spec): a verified policy reads each part of it
    pub open spec fn same_except_records(&self, old: Self) -> bool {
        self.same_rest(old) && old.pages().copy_holds().subset_of(self.pages().copy_holds())
    }

    /// `same_except_records` without what the copies in flight hold, so it also holds after the end
    /// of a copy was noted.
    // verus-lint: allow(no-new-open-spec): the part of `same_except_records` that says nothing about the copies
    pub open spec fn same_rest(&self, old: Self) -> bool {
        self.name() == old.name() && self.rule() == old.rule() && self.outputs() == old.outputs()
            && self.steps().next_req() == old.steps().next_req() && self.steps().schema()
            == old.steps().schema() && self.finished_record_count() == old.finished_record_count()
            && self.broken() == old.broken() && self.chain_stores() == old.chain_stores()
            && self.issuer() == old.issuer() && self.states_name() == old.states_name()
            && self.names_stay(old)
    }

    /// **No row of a page names a pass that it did not name in `old`** (`Stores::names_stay`). This
    /// holds of every call except the one that notes a pass
    /// ([`EngineHandle::record_pass_positions`]).
    // verus-lint: allow(no-new-open-spec): the frame that the session's list of passes is read by
    pub open spec fn names_stay(&self, old: Self) -> bool {
        pass_positions::names_on(self.pages().stores(), old.pages().stores())
    }

    /// The ghost name of the issuer that numbers the request slots' lists
    /// (`RequestSlotPages::issuer`).
    // verus-lint: allow(no-new-open-spec): one constant of a session
    pub open spec fn issuer(&self) -> Loc {
        self.pages().issuer()
    }

    /// The handle is `old`, but some of its steps may know their token since (`read_since`).
    pub closed spec fn only_read(&self, old: Self) -> bool {
        &&& *self == (EngineHandle { steps: self.steps, ..old })
        &&& read_since(self.steps, old.steps)
    }

    /// What `only_read` says of the parts that a session reads.
    pub proof fn lemma_only_read(self, old: Self)
        requires
            self.only_read(old),
        ensures
            self.same_except_copies(old) && self.pages() == old.pages(),
            given_same(self.steps(), old.steps()) && read_since(self.steps(), old.steps()),
    {
        broadcast use pass_positions::group_names;

    }

    /// Nothing was read since: and twice is as once.
    pub proof fn lemma_only_read_since(self, b: Self, c: Self)
        ensures
            self.only_read(self),
            b.only_read(self) && c.only_read(b) ==> c.only_read(self),
    {
        if b.only_read(self) && c.only_read(b) {
            assert forall|u: StepHandle| #[trigger]
                c.steps.fact(u) == self.steps.fact(u) || knows_since(
                    self.steps.fact(u),
                    c.steps.fact(u),
                ) by {
                let _ = b.steps.fact(u);
            }
        }
    }

    /// `t` names a live step.
    // verus-lint: allow(no-new-open-spec): a verified policy proves it of its tokens
    pub open spec fn holds_step(&self, t: StepHandle) -> bool {
        self.steps().fact(t) is Some
    }

    /// `l` fits the graph, and every step it names is live. Its parents need not have run, or even
    /// been submitted: submitting a record requires that it runs after its steps' parents.
    // verus-lint: allow(no-new-open-spec): a verified policy proves it of its link
    pub open spec fn available(&self, l: StepsToLink) -> bool {
        shape_ok(self.steps().schema(), l) && self.steps().live_ok(l) && self.steps().parents_ok(l)
    }

    /// The tokens that `l` takes in are the next tokens of the request's own input, or tokens that
    /// the step rule allows after the output delivered at the parent.
    // verus-lint: allow(no-new-open-spec): a verified policy proves it of its link
    pub open spec fn takes_ok(&self, l: StepsToLink) -> bool {
        self.steps().inputs_continue_request(l) && (l.take is Fed ==> self.feed_ok(l))
    }

    /// The step rule allows the rows that `l` feeds after the step that `l` continues from, which
    /// is the parent on the edge from a step to its predecessor. They are at most as many as the
    /// rule judges at once. The host has read their tokens: a token that only the GPU has is not
    /// allowed.
    // verus-lint: allow(no-new-open-spec): a verified policy proves it of its link
    pub open spec fn feed_ok(&self, l: StepsToLink) -> bool {
        let g = self.steps().schema();
        &&& l.take matches LinkInputs::Fed { token_count: tokens, token_id: FedToken::Known(bytes) }
            && bytes@.len() == tokens * g.input_form.width && tokens <= self.rule().width()
        &&& g.chain < l.parents@.len()
        &&& self.output(l.parent(g.chain as int)) matches Some(last) && self.rule().feed_ok(
            fed_last(last, new_steps(g, l)),
            fed_up(new_steps(g, l)),
            fed_rows(g.input_form, l.take),
        )
    }

    /// **Link `l` feeds a token that only the GPU has, and may do so.** It feeds one row, whose
    /// token is the output of the very step that it follows, and with the new step the request's
    /// chain has at most the rule's `max_steps`. The host does not compare the token, since it does
    /// not have it.
    // verus-lint: allow(no-new-open-spec): one case of what a link may feed
    pub open spec fn gpu_feed_ok(&self, l: StepsToLink) -> bool {
        let g = self.steps().schema();
        &&& g.chain < l.parents@.len()
        &&& self.steps().fact(l.parent(g.chain as int)) matches Some(f) && {
            &&& l.take matches LinkInputs::Fed {
                token_count: tokens,
                token_id: FedToken::FromStep(n),
            } && tokens == 1 && f.step == Some(StepId(n as nat))
            &&& self.steps().requests().reqs.contains_key(f.req) && f.chain.len() + 1
                <= self.rule().max_steps(self.steps().requests().reqs[f.req].input)
        }
    }

    /// A claimed step of this session proves its facts, with no lookup.
    pub proof fn lemma_held(tracked &self, tracked s: &ClaimedStep)
        requires
            self.inv(),
            s.name() == self.name().steps,
        ensures
            self.steps().fact(s.named()) == Some(s.fact()),
            self.steps().is_claimed(s.named()),
    {
        self.steps.lemma_held(s);
    }

    /// The session's step schema is well formed. A policy needs this for every link.
    pub proof fn lemma_schema(&self)
        requires
            self.inv(),
        ensures
            schema_ok(self.steps().schema()),
    {
        self.steps.lemma_schema();
    }

    /// The step table keeps its invariant, which a policy needs for the lineage's lemmas about its
    /// links.
    pub proof fn lemma_steps(&self)
        requires
            self.inv(),
        ensures
            self.steps().inv(),
    {
    }

    /// The stores that steps read across steps are listed once each, and their units have cells.
    pub proof fn lemma_stores(&self)
        requires
            self.inv(),
        ensures
            rows::stores_once(self.chain_stores()),
            forall|i: int|
                0 <= i < self.chain_stores().len() ==> (#[trigger] self.chain_stores()[i]).size > 0,
    {
    }

    /// **How far back the graph reads each store**: no read of a store with a window goes farther
    /// back than the window.
    pub proof fn lemma_windows(&self)
        requires
            self.inv(),
        ensures
            forall|j: int, i: int|
                0 <= j < self.chain_stores().len() && 0 <= i < self.steps().schema().windows@.len()
                    && (#[trigger] self.steps().schema().windows@[i]).store
                    == self.chain_stores()[j].store ==> ((
                #[trigger] self.chain_stores()[j]).window matches Some(w) ==> (
                self.steps().schema().windows@[i].hi matches Some(hi) && hi <= w)),
    {
        rows::lemma_store_windows(self.stores@, self.steps.schema(), self.shapes@);
    }

    /// **Every store that the graph reads is one of the session's, and a store without a window is
    /// read back to the first step.**
    pub proof fn lemma_stores_read(&self)
        requires
            self.inv(),
        ensures
            forall|i: int|
                0 <= i < self.steps().schema().windows@.len() ==> exists|k: int|
                    0 <= k < self.chain_stores().len() && (#[trigger] self.chain_stores()[k]).store
                        == (#[trigger] self.steps().schema().windows@[i]).store,
            forall|k: int|
                0 <= k < self.chain_stores().len() && (
                #[trigger] self.chain_stores()[k]).window is None
                    ==> rows::reads_from_request_start(
                    self.steps().schema(),
                    self.chain_stores()[k].store,
                ),
    {
        rows::lemma_stores_read(self.stores@, self.steps.schema(), self.shapes@);
    }

    /// **Each record read what the records before it had left**: when record `k` below `n` was
    /// linked, each held cell had its last writer among the records before `k`, and the older steps
    /// of its batched requests were in their cells. All entries count the cells of a unit alike.
    pub proof fn lemma_records_sourced(&self, n: int)
        requires
            self.inv(),
        ensures
            all_sourced(padded(self.taken(), n, taken::cells_of(self.chain_stores()))),
            forall|k: int|
                0 <= k < self.taken().len() ==> (#[trigger] self.taken()[k]).cells
                    == taken::cells_of(self.chain_stores()),
    {
        self.lemma_sourced(n, taken::cells_of(self.chain_stores()));
    }

    /// The first conclusion of `lemma_records_sourced`, for any count of the cells of a unit.
    pub proof fn lemma_sourced(&self, n: int, cells: spec_fn(int) -> int)
        requires
            self.inv(),
        ensures
            all_sourced(padded(self.taken(), n, cells)),
    {
        self.lemma_pages();
        let x = self.pages;
        x.lemma_parts();
        lemma_padded(x.log().taken, n, cells, x.log().held);
    }

    /// **Notes that records `0..records` finished on every device and that their outputs were
    /// collected**: a page or a unit that no later record uses may be freed. The number is never
    /// lowered.
    ///
    /// **It trusts the caller's number**: nothing here requires that these records finished. The
    /// session's `observe`, which calls this, has to prove that of its own records.
    ///
    /// Only the session may call it, after it collected a record. A policy holds the handle too,
    /// and must not say what has finished.
    pub fn note_collected(&mut self, records: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            // At most `records` records are noted as over, unless more were already.
            final(self).finished_record_count() <= records || final(self).finished_record_count()
                == old(self).finished_record_count(),
            final(self).broken() == old(self).broken(),
            final(self).steps() == old(self).steps() && final(self).outputs() == old(self).outputs()
                && final(self).rule() == old(self).rule(),
            final(self).chain_stores() == old(self).chain_stores() && final(self).issuer() == old(
                self,
            ).issuer() && final(self).states_name() == old(self).states_name(),
            final(self).name() == old(self).name() && final(self).taken() == old(self).taken(),
            apart_rows::pages_waited(old(self).pages(), final(self).pages())
                && final(self).names_stay(*old(self)),
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

        }
        // Record `n` of the session is record `n + 1` of the pages.
        proof {
            old(self).lemma_pages();
        }
        self.pages.complete_records_through(records);
        proof {
            old(self).lemma_pages_waited(*self);
            self.seen.lemma_pages_kept(self.steps, old(self).pages, self.pages);
            full::lemma_same_steps(old(self).pages, self.pages);
            self.full.lemma_stays(old(self).pages, self.pages);
            self.recurrent_states.lemma_stay(old(self).pages, self.pages);
        }
    }

    /// Notes that the session has stopped on a fault, for good. Only the session may call it,
    /// before it ends any client's stream.
    pub fn note_broken(&mut self)
        ensures
            old(self).inv() ==> final(self).inv(),
            final(self).broken(),
            final(self).steps() == old(self).steps(),
            final(self).outputs() == old(self).outputs() && final(self).rule() == old(self).rule(),
            final(self).chain_stores() == old(self).chain_stores() && final(self).pages() == old(
                self,
            ).pages() && final(self).issuer() == old(self).issuer() && final(self).name() == old(
                self,
            ).name() && final(self).states_name() == old(self).states_name(),
    {
        self.broken = true;
    }

    /// The ledger of the numbers of auxiliary inputs, for the code that receives requests.
    pub fn numbers(&self) -> (n: Arc<ValueNumbers>)
        ensures
            n.id() == self.steps().ledger(),
    {
        self.steps.step_schema().numbers.clone()
    }

    /// Records what the numbers of a request's auxiliary inputs name ([`Lineage::learn_names`]).
    pub(crate) fn register_value_names(&mut self, vs: &[AuxiliaryInput])
        requires
            old(self).inv(),
            forall|i: int|
                0 <= i < vs@.len() ==> (#[trigger] vs@[i]).value.ledger() == old(
                    self,
                ).steps().ledger(),
        ensures
            final(self).inv(),
            final(self).name() == old(self).name() && final(self).states_name() == old(
                self,
            ).states_name() && final(self).rule() == old(self).rule() && final(self).outputs()
                == old(self).outputs(),
            final(self).pages() == old(self).pages() && final(self).broken() == old(self).broken()
                && final(self).chain_stores() == old(self).chain_stores() && final(self).issuer()
                == old(self).issuer(),
            final(self).steps().same_run(old(self).steps())
                && final(self).steps().all_steps_unchanged(old(self).steps())
                && final(self).steps().ledger() == old(self).steps().ledger(),
            names_say(final(self).steps().names(), named_by(vs@)) && forall|j: int|
                0 <= j < vs@.len() ==> one_named(#[trigger] vs@[j], final(self).steps().names()),
    {
        self.steps.learn_names(vs);
        proof {
            self.seen.lemma_run_same(old(self).steps, self.steps, self.pages);
        }
    }

    /// Keeps the auxiliary inputs of request `q`, and its tokens ([`Lineage::keep_aux_inputs`]).
    pub(crate) fn keep_aux_inputs(&mut self, q: ReqId, vs: Vec<AuxiliaryInput>, token_ids: Vec<u8>)
        requires
            old(self).inv(),
            forall|j: int|
                0 <= j < vs@.len() ==> one_named(#[trigger] vs@[j], old(self).steps().names()),
        ensures
            final(self).inv(),
            final(self).name() == old(self).name() && final(self).states_name() == old(
                self,
            ).states_name() && final(self).rule() == old(self).rule() && final(self).outputs()
                == old(self).outputs(),
            final(self).pages() == old(self).pages() && final(self).broken() == old(self).broken()
                && final(self).chain_stores() == old(self).chain_stores() && final(self).issuer()
                == old(self).issuer(),
            final(self).steps().same_run(old(self).steps())
                && final(self).steps().all_steps_unchanged(old(self).steps())
                && final(self).steps().ledger() == old(self).steps().ledger(),
    {
        self.steps.keep_aux_inputs(q, vs, token_ids);
        proof {
            self.seen.lemma_run_same(old(self).steps, self.steps, self.pages);
        }
    }

    /// The requests whose auxiliary inputs are kept ([`Lineage::requests_with_aux_inputs`]).
    pub fn requests_with_aux_inputs(&self) -> Vec<ReqId> {
        self.steps.requests_with_aux_inputs()
    }

    /// The tokens of the prompt of request `q`, as they were received
    /// ([`Lineage::aux_input_prompt_token_ids`]).
    pub fn aux_input_prompt_token_ids(&self, q: ReqId) -> Option<&Vec<u8>> {
        self.steps.aux_input_prompt_token_ids(q)
    }

    /// The auxiliary inputs of request `q`, in the order of its prompt
    /// ([`Lineage::aux_inputs_of`]).
    pub fn aux_inputs_of(&self, q: ReqId) -> (r: Option<&Vec<AuxiliaryInput>>)
        requires
            self.inv(),
        ensures
            r matches Some(vs) ==> forall|j: int|
                0 <= j < vs@.len() ==> one_named(#[trigger] vs@[j], self.steps().names()),
    {
        self.steps.aux_inputs_of(q)
    }

    /// The auxiliary input values that the units hold, the one computed first in front.
    pub fn values_held(&self) -> &[ValueHolder] {
        self.steps.values_held()
    }

    /// The unit that holds the value with number `number`, and the step that left it there, if a
    /// unit does ([`Lineage::value_unit`]).
    pub fn value_unit(&self, kind: usize, number: u32) -> (r: Option<(u32, usize)>)
        requires
            self.inv(),
        ensures
            r matches Some((u, s)) ==> self.steps().holder(kind as nat, number as nat) == Some(
                StepId(s as nat),
            ) && s < self.steps().step_graph().steps.len(),
            r matches Some((u, s)) ==> self.steps().step_in_unit().contains_key(
                (kind as nat, u as nat),
            ) && self.steps().step_in_unit()[(kind as nat, u as nat)] == StepId(s as nat),
    {
        self.steps.value_unit(kind, number)
    }

    /// **Links a step that computes the value of an auxiliary input** ([`Lineage::link_value`]).
    /// The step belongs to no request, touches no page and no recurrent state, and gives no output.
    pub fn link_value(
        &mut self,
        kind: usize,
        number: u32,
        unit: u32,
        Ghost(data): Ghost<TensorDataV>,
    ) -> (r: Result<usize, CallRefusal>)
        requires
            old(self).inv() && names_one(old(self).steps().names(), number as nat, data),
        ensures
            final(self).inv(),
            final(self).name() == old(self).name() && final(self).states_name() == old(
                self,
            ).states_name() && final(self).rule() == old(self).rule() && final(self).outputs()
                == old(self).outputs(),
            final(self).pages() == old(self).pages() && final(self).broken() == old(self).broken()
                && final(self).chain_stores() == old(self).chain_stores() && final(self).issuer()
                == old(self).issuer(),
            final(self).taken() == old(self).taken() && final(self).steps().names() == old(
                self,
            ).steps().names(),
            match r {
                Ok(s) => s == old(self).steps().step_graph().steps.len() && kind < old(
                    self,
                ).steps().schema().values@.len() && final(self).steps().value_linked(
                    old(self).steps(),
                    HeldValue { kind: kind as nat, number: number as nat, data },
                    unit as nat,
                ),
                Err(_) => *final(self) == *old(self),
            },
    {
        let r = self.steps.link_value(kind, number, unit, Ghost(data));
        proof {
            if r is Ok {
                self.lemma_value_step(
                    *old(self),
                    HeldValue { kind: kind as nat, number: number as nat, data },
                    unit as nat,
                );
            }
        }
        r
    }

    /// Drops the auxiliary inputs of request `q`, which is over ([`Lineage::release_aux_inputs`]).
    pub fn let_go(&mut self, q: ReqId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).name() == old(self).name() && final(self).states_name() == old(
                self,
            ).states_name() && final(self).rule() == old(self).rule() && final(self).outputs()
                == old(self).outputs(),
            final(self).pages() == old(self).pages() && final(self).broken() == old(self).broken()
                && final(self).chain_stores() == old(self).chain_stores() && final(self).issuer()
                == old(self).issuer(),
            final(self).steps().same_run(old(self).steps())
                && final(self).steps().all_steps_unchanged(old(self).steps())
                && final(self).steps().ledger() == old(self).steps().ledger(),
    {
        self.steps.release_aux_inputs(q);
        proof {
            self.seen.lemma_run_same(old(self).steps, self.steps, self.pages);
        }
    }

    /// Registers the input of request `req`, rows of the graph's row width, and names its root.
    /// Refused: a request id that is not above every earlier one, an empty input, and bytes that
    /// are not whole rows.
    ///
    /// `asked` is what the request asked for, as admitted, `seed` its resolved seed, and
    /// `aux_inputs` what the numbers in its rows name. The rows of `asked` mean the same as the
    /// rows whose keys are `token_ids`.
    pub(crate) fn register_input(
        &mut self,
        req: ReqId,
        token_ids: Vec<u8>,
        Ghost(asked): Ghost<ReqInput>,
        Ghost(seed): Ghost<u64>,
        Ghost(aux_inputs): Ghost<Map<(nat, nat), TensorDataV>>,
    ) -> (r: Result<StepHandle, Refused<Vec<u8>>>)
        requires
            old(self).inv(),
            input_tokens_keyed(
                old(self).steps().schema().links(),
                asked,
                input_tokens_of(old(self).steps().schema(), token_ids@),
                aux_inputs,
            ) && names_say(old(self).steps().names(), aux_inputs),
        ensures
            final(self).inv(),
            final(self).name() == old(self).name() && final(self).states_name() == old(
                self,
            ).states_name() && final(self).rule() == old(self).rule() && final(self).outputs()
                == old(self).outputs(),
            final(self).pages() == old(self).pages() && final(self).broken() == old(self).broken(),
            final(self).chain_stores() == old(self).chain_stores(),
            final(self).steps().same_steps(old(self).steps()) && final(self).steps().ledger()
                == old(self).steps().ledger() && final(self).steps().names() == old(
                self,
            ).steps().names(),
            r is Ok ==> final(self).steps().requests() == register_req(
                old(self).steps().requests(),
                req,
                input_tokens_of(old(self).steps().schema(), token_ids@),
                asked,
                seed,
                aux_inputs,
                Seq::empty(),
            ),
            final(self).steps().all_steps_unchanged(old(self).steps()),
            match r {
                Ok(t) => is_root_of(final(self).steps(), t, req, token_ids@)
                    && final(self).steps().next_req() == req.0 + 1,
                Err(e) => {
                    &&& *final(self) == *old(self) && e.back == token_ids
                    &&& token_ids@.len() == 0 || token_ids@.len() % (old(
                        self,
                    ).steps().width() as nat) != 0 || req.0 < old(self).steps().next_req() || req.0
                        == u64::MAX
                },
            },
    {
        let r = self.steps.register(req, token_ids, Ghost(asked), Ghost(seed), Ghost(aux_inputs));
        proof {
            self.seen.lemma_run_same(old(self).steps, self.steps, self.pages);
        }
        r
    }

    /// Forgets a step that nobody will continue from. Refused: a token that names no live step, and
    /// a step that a verified policy holds.
    pub fn drop_step(&mut self, t: StepHandle) -> (r: Result<(), Refused<StepHandle>>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).same_session(*old(self)),
            final(self).pages() == old(self).pages(),
            final(self).steps().same_run(old(self).steps()),
            forall|u: StepHandle| #[trigger]
                old(self).steps().fact(u) is Some && u.place() != t.place()
                    ==> final(self).steps().keeps(old(self).steps(), u),
            old(self).holds_step(t) && !old(self).steps().is_claimed(t) ==> r is Ok,
            match r {
                Ok(_) => !final(self).holds_step(t) && !old(self).steps().is_claimed(t),
                Err(e) => *final(self) == *old(self) && e.back == t,
            },
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

        }
        let r = self.steps.forget_live_step(t);
        proof {
            self.seen.lemma_run_same(old(self).steps, self.steps, self.pages);
        }
        r
    }

    /// The registered input, if `root` names a live root.
    pub fn input_token_ids(&self, root: &StepHandle) -> (w: Option<&[u8]>)
        requires
            self.inv(),
        ensures
            match w {
                Some(w) => self.steps().fact(*root) matches Some(f) && f.step is None && f.input
                    == w@ && f.token_ids == Some(Seq::<u8>::empty()) && w@.len()
                    % self.steps().width() == 0,
                None => self.steps().fact(*root) matches Some(f) ==> f.step is Some,
            },
    {
        self.steps.input_token_ids(root)
    }

    /// **The live step `t` learns the token that it took on the device**, `token_id`, which the
    /// step `before` gave and the host has read (`Lineage::outputs_read`, `Lineage::learn`). From
    /// then on its text is known too. Refused if `t` did not take its token from `before`, if its
    /// text is known, or if that of `before` is not; then no live step knows more than before.
    pub fn learn_token(&mut self, t: &StepHandle, before: &StepHandle, token_id: &[u8]) -> (r:
        Result<(), CallRefusal>)
        requires
            old(self).inv(),
            // Where a step was told before of the token that it took from `before`, it was this
            // one.
            forall|x: StepId|
                #![trigger old(self).steps().learned().contains(x)]
                old(self).steps().learned().contains(x) && took_from(old(self).steps(), x, *before)
                    ==> line(old(self).steps().known_requests().steps, x).token == Some(
                    input_token_at(old(self).steps().schema(), token_id@, 0),
                ),
        ensures
            final(self).inv() && final(self).only_read(*old(self)),
            // Only a step that took this token from `before` has learned one.
            forall|x: StepId| #[trigger]
                final(self).steps().learned().contains(x) ==> if took_from(
                    old(self).steps(),
                    x,
                    *before,
                ) {
                    line(final(self).steps().known_requests().steps, x).token == Some(
                        input_token_at(old(self).steps().schema(), token_id@, 0),
                    )
                } else {
                    old(self).steps().learned().contains(x) && line(
                        final(self).steps().known_requests().steps,
                        x,
                    ).token == line(old(self).steps().known_requests().steps, x).token
                },
            match r {
                Ok(_) => {
                    &&& old(self).steps().fact(*before) matches Some(b) && b.step is Some
                    &&& old(self).steps().fact(*before)->0.token_ids matches Some(w)
                        && final(self).steps().fact(*t) == Some(
                        StepFact {
                            token_ids: Some(w + token_id@),
                            fed: Some(token_id@),
                            ..old(self).steps().fact(*t)->0
                        },
                    )
                    &&& forall|u: StepHandle|
                        u.place() != t.place() ==> #[trigger] final(self).steps().fact(u) == old(
                            self,
                        ).steps().fact(u)
                },
                Err(_) => forall|u: StepHandle| #[trigger]
                    final(self).steps().fact(u) == old(self).steps().fact(u),
            },
    {
        proof {
            self.steps.lemma_schema();
            lemma_input_edge(self.steps.schema());
        }
        if token_id.len() != self.steps.step_input_bytes() {
            return Err(CallRefusal::OutOfRange);
        }
        let Some(from) = self.steps.step_number(before) else {
            return Err(CallRefusal::NotLive);
        };
        let Some(parents) = self.steps.step_parents(t) else {
            return Err(CallRefusal::NotLive);
        };
        let schema = self.steps.step_schema();
        let at = match &schema.rule.feed {
            Some(feed) => feed.at,
            None => return Err(CallRefusal::BadBinding),
        };
        let parents = parents.as_slice();
        if at >= parents.len() || parents[at] != Some(from) || !schema.plain_input_token(token_id) {
            return Err(CallRefusal::BadBinding);
        }
        let ghost was = *self;
        let ghost p = StepId(from as nat);
        let ghost token = input_token_at(self.steps.schema(), token_id@, 0);
        let ghost read = IMap::<StepId, TensorDataV>::empty().insert(p, token);
        proof {
            let g = self.steps.schema();
            assert(self.steps.token_ids_like_input(read)) by {
                lemma_plain_token(g, token_id@);
                reveal(Lineage::token_ids_like_input);
            }
            assert(self.steps.fact(*t) matches Some(f) && f.step matches Some(x) && took_from(
                self.steps,
                x,
                *before,
            )) by {
                let (d, x) = (self.steps.step_graph(), self.steps.fact(*t)->0.step->0);
                lemma_parent_known(d, g, x, parents@, g.input as int);
                lemma_parent_known(d, g, x, parents@, at as int);
                reveal(schema_links);
            }
        }
        self.steps.outputs_read(Ghost(read));
        let ghost mid = self.steps;
        proof {
            was.steps.lemma_outputs_learned(read);
            mid.lemma_same_except_learned(was.steps);
            was.steps.lemma_went_on_read(read);
            self.seen.lemma_run_on(was.steps, mid, self.pages);
            lemma_told(was.steps, *t, *before, p, token);
        }
        let r = self.steps.learn(t, before, token_id);
        proof {
            self.seen.lemma_run_on(mid, self.steps, self.pages);
            if r is Ok {
                let (x, w) = (mid.fact(*t)->0.step->0, mid.fact(*before)->0.token_ids->0);
                let tokens = input_tokens_of(mid.schema(), w + token_id@);
                assert(self.steps.known_requests() == with_took(mid.known_requests(), x, tokens));
            }
            lemma_learned_one_more(was.steps, mid, self.steps, *t);
        }
        r
    }

    /// The tokens delivered to the client before the later run whose root is `root`, as rows.
    /// `None`: `root` is no such root.
    pub fn delivered_tokens(&self, root: &StepHandle) -> (w: Option<&[u8]>)
        requires
            self.inv(),
        ensures
            w matches Some(w) ==> self.steps().fact(*root) matches Some(f) && f.step is None
                && f.delivered == w@,
            w is None ==> (self.steps().fact(*root) matches Some(f) ==> f.delivered == Seq::<
                u8,
            >::empty()),
    {
        self.steps.delivered_tokens(root)
    }

    /// The number of a live step in the step graph, if it fits a `usize`: one array access.
    pub fn step_number(&self, t: &StepHandle) -> (n: Option<usize>)
        requires
            self.inv(),
        ensures
            n matches Some(x) ==> (self.steps().fact(*t) matches Some(f) && f.step == Some(
                StepId(x as nat),
            )),
            n is None ==> (self.steps().fact(*t) matches Some(f) ==> (f.step matches Some(s) ==> s.0
                > usize::MAX)),
    {
        self.steps.step_number(t)
    }

    /// The number of a live step's parent on the input edge, if known (`Some(None)`: the step has
    /// none there): two array accesses.
    pub fn input_parent_number(&self, t: &StepHandle) -> (p: Option<Option<usize>>)
        requires
            self.inv(),
        ensures
            p matches Some(n) ==> (self.steps().fact(*t) matches Some(f) && f.step matches Some(s)
                && num_is(
                n,
                parent(self.steps().step_graph(), s, input_edge(self.steps().schema())->Some_0),
            )),
    {
        self.steps.input_parent_number(t)
    }

    /// The stage of a live step.
    pub fn step_stage(&self, t: &StepHandle) -> (r: Option<u64>)
        requires
            self.inv(),
        ensures
            r matches Some(x) ==> (self.steps().fact(*t) matches Some(f) && f.step matches Some(s)
                && s.0 < self.steps().step_graph().steps.len()
                && self.steps().step_graph().steps[s.0 as int].stage == StageId(x as nat)),
            r is None ==> (self.steps().fact(*t) matches Some(f) ==> f.step is None),
    {
        self.steps.step_stage(t)
    }

    /// How many rows of the input of `root`'s request the chain of live step `t` took in, when its
    /// tokens are exactly those rows and `t` is a step of the same request: one array access each.
    /// For a kept step of another request, compare the tokens with `took`.
    pub fn input_token_count(&self, t: &StepHandle, root: &StepHandle) -> (r: Option<usize>)
        requires
            self.inv(),
        ensures
            r matches Some(n) ==> (self.steps().fact(*t) matches Some(f) && self.steps().fact(
                *root,
            ) matches Some(g) && g.step is None && f.token_ids == Some(
                g.input.subrange(0, n * self.steps().width()),
            )),
    {
        self.steps.input_token_count(t, root)
    }

    /// The numbers of a live step's parents, one per edge of the graph.
    pub fn step_parents(&self, t: &StepHandle) -> (p: Option<
        coral_collections::few::Few<Option<usize>>,
    >)
        requires
            self.inv(),
        ensures
            p matches Some(p) ==> self.steps().fact(*t) matches Some(f) && f.step matches Some(s)
                && s.0 < self.steps().step_graph().steps.len() && parents_known(
                self.steps().step_graph(),
                self.steps().schema(),
                s,
                p@,
            ),
            p is None ==> (self.steps().fact(*t) matches Some(f) ==> (f.step matches Some(s) ==> s.0
                > usize::MAX)),
    {
        self.steps.step_parents(t)
    }

    /// The row that the engine fed at a live step: one array access.
    pub fn fed_input_token(&self, t: &StepHandle) -> (r: Option<&[u8]>)
        ensures
            r matches Some(b) ==> (self.steps().fact(*t) matches Some(f) && f.fed == Some(b@)),
            r is None ==> (self.steps().fact(*t) matches Some(f) ==> f.fed is None),
    {
        self.steps.fed_input_token(t)
    }

    /// How many steps precede a live step in its request's chain.
    pub fn position(&self, t: &StepHandle) -> (p: Option<usize>)
        requires
            self.inv(),
        ensures
            p matches Some(x) ==> self.steps().fact(*t) matches Some(f) && f.chain.len() == x + 1,
    {
        self.steps.position(t)
    }

    /// The number of bytes of one row of a request's input, the same for every request of the
    /// session.
    pub fn step_input_bytes(&self) -> (w: usize)
        ensures
            w as nat == self.steps().width(),
    {
        self.steps.step_input_bytes()
    }

    /// The form of one row of a request's input: the same for every request of the session.
    pub fn step_input_form(&self) -> (r: &StepInputForm)
        ensures
            *r == self.steps().schema().input_form,
            self.inv() ==> r.width > 0,
    {
        self.steps.step_input_form()
    }

    /// The request of a live step.
    pub fn request_of(&self, t: &StepHandle) -> (r: Option<ReqId>)
        ensures
            match r {
                Some(q) => self.steps().fact(*t) matches Some(f) && f.req == q,
                None => !self.holds_step(*t),
            },
    {
        self.steps.request(t)
    }

    /// The outputs that the session's requests may continue from, to read.
    pub fn outputs_ref(&self) -> (o: &Outputs)
        ensures
            *o == self.outputs(),
    {
        &self.outs
    }

    /// The number under which the outputs of request `q` are stored (`Outputs::client`): one
    /// lookup.
    pub fn client_of(&self, q: &ReqId) -> (c: ReqId)
        ensures
            c == self.outputs().client(*q),
    {
        self.outs.client_at(q)
    }

    /// If request number `q` is a later run of a request, the number of the client's request.
    pub fn later_for(&self, q: u64) -> (c: Option<u64>)
        ensures
            match c {
                Some(c) => self.outputs().client_by_later_run().contains_key(q) && c
                    == self.outputs().client_by_later_run()[q],
                None => !self.outputs().client_by_later_run().contains_key(q),
            },
    {
        #[allow(clippy::manual_map, reason = "Verus reads a plain match")]
        match self.outs.client_by_later_run.get(&q) {
            Some(c) => Some(*c),
            None => None,
        }
    }

    /// Whether the rows that the chain of `t` took in are exactly the bytes `token_ids`. With it a
    /// verified policy tests a step that plain Rust linked, before it keeps the step under those
    /// rows.
    pub fn has_input_token_ids(&self, t: &StepHandle, token_ids: &[u8]) -> (ok: bool)
        requires
            self.inv(),
        ensures
            ok == (self.steps().fact(*t) matches Some(f) && f.token_ids == Some(token_ids@)),
    {
        self.steps.took(t, token_ids)
    }

    /// The output delivered at a live step that its request may continue from.
    pub fn output_of_step(&self, t: &StepHandle) -> (w: Option<TensorRef<'_>>)
        requires
            self.inv(),
        ensures
            w matches Some(w) ==> self.output(*t) == Some(w@) && (self.steps().fact(
                *t,
            ) matches Some(f) && f.step matches Some(s) && self.outputs().of_step(
                self.outputs().client(f.req),
                s,
            ) == Some(w@)),
    {
        let q = self.steps.request(t)?;
        let n = self.steps.step_number(t)?;
        let c = self.outs.client_at(&q);
        Some(self.outs.find(&c, n)?.as_ref())
    }

    /// The step schema, which linking reads.
    pub fn schema(&self) -> (g: &StepSchema)
        ensures
            *g == self.steps().schema(),
    {
        self.steps.step_schema()
    }

    /// Checks that the step rule allows the rows that `l` feeds, for a policy that does not know
    /// the rule. The bytes are read as rows of the graph's input.
    pub fn check_feed(&self, l: &StepsToLink) -> (r: Result<(), CallRefusal>)
        requires
            self.inv(),
            shape_ok(self.steps().schema(), *l),
        ensures
            r is Ok ==> self.feed_ok(*l),
            r matches Err(why) ==> !(why is Faulted),
    {
        proof {
            Lineage::lemma_shape(self.steps().schema(), *l);
        }
        let fed = self.fed_token_ids(l)?;
        let chain = self.schema().chain;
        if chain >= l.parents.len() {
            return Err(CallRefusal::BadBinding);
        }
        let Some(before) = self.output_of_step(l.parents[chain].1[0]) else {
            return Err(CallRefusal::NotCompleted);
        };
        self.check_follows(l, fed, before)
    }

    /// The rows that `l` feeds and their bytes, if the host has them: whole rows of the graph's
    /// input, at most as many as the rule judges at once.
    fn fed_token_ids<'t>(&self, l: &StepsToLink<'t>) -> (r: Result<(u32, &'t [u8]), CallRefusal>)
        ensures
            r matches Ok(x) ==> (l.take matches LinkInputs::Fed {
                token_count: tokens,
                token_id: FedToken::Known(bytes),
            } && x.0 == tokens && x.1@ == bytes@) && x.1@.len() == x.0
                * self.steps().schema().input_form.width && x.0 <= self.rule().width(),
            r matches Err(why) ==> !(why is Faulted),
    {
        let (rows, w) = match &l.take {
            LinkInputs::Fed { token_count: tokens, token_id: FedToken::Known(bytes) } => (
                *tokens,
                *bytes,
            ),
            LinkInputs::Fed { token_id: FedToken::FromStep(_), .. } => return Err(
                CallRefusal::Unsupported,
            ),
            _ => return Err(CallRefusal::BadBinding),
        };
        // Row 0 is compared with the output before it. The rule may take the others as proposed
        // tokens, up to its width.
        if rows > self.rule.width_exec() {
            return Err(CallRefusal::OutOfRange);
        }
        match (rows as usize).checked_mul(self.schema().input_form.width) {
            Some(b) if b == w.len() => Ok((rows, w)),
            _ => Err(CallRefusal::BadBinding),
        }
    }

    /// Checks that the step rule allows the rows that `l` feeds after the output `before`,
    /// delivered or not. `fed`: those rows (`fed_token_ids`).
    fn check_follows(&self, l: &StepsToLink, fed: (u32, &[u8]), before: TensorRef<'_>) -> (r:
        Result<(), CallRefusal>)
        requires
            l.take matches LinkInputs::Fed { token_count: tokens, token_id: FedToken::Known(bytes) }
                && fed.0 == tokens && fed.1@ == bytes@,
            fed.1@.len() == fed.0 * self.steps().schema().input_form.width,
        ensures
            r is Ok ==> self.rule().feed_ok(
                fed_last(before@, new_steps(self.steps().schema(), *l)),
                fed_up(new_steps(self.steps().schema(), *l)),
                fed_rows(self.steps().schema().input_form, l.take),
            ),
            r matches Err(why) ==> !(why is Faulted),
    {
        let (rows, w) = fed;
        let form = &self.schema().input_form;
        let ok = if rows == 1 {
            let (last, up, fed) = fed_lists::one_fed(form, w, before);
            proof {
                assert(fed_rows(*form, l.take) =~= fed_rows(
                    *form,
                    LinkInputs::Fed { token_count: rows, token_id: FedToken::Known(w) },
                ));
            }
            self.rule.feed_check(last.as_slice(), up.as_slice(), fed.as_slice())
        } else {
            let (last, up, fed) = fed_lists::all_fed(form, w, before, rows);
            proof {
                assert(fed_rows(*form, l.take) =~= fed_rows(
                    *form,
                    LinkInputs::Fed { token_count: rows, token_id: FedToken::Known(w) },
                ));
            }
            self.rule.feed_check(last.as_slice(), up.as_slice(), fed.as_slice())
        };
        if ok {
            Ok(())
        } else {
            Err(CallRefusal::TokensDiffer)
        }
    }

    /// How many candidate steps one record may add to a request.
    pub fn max_candidate_steps(&self) -> (n: u32)
        ensures
            n == self.rule().width(),
            n >= 1,
    {
        self.rule.width_exec()
    }

    /// The number of steps of the run, if it fits a `usize`.
    pub fn steps_made(&self) -> (n: Option<usize>)
        requires
            self.inv(),
        ensures
            n matches Some(n) ==> n == self.steps().step_graph().steps.len(),
    {
        self.steps.len()
    }

    /// The stores that the graph's steps read across steps.
    pub closed spec fn chain_stores(&self) -> Seq<ChainStore> {
        self.stores@
    }

    /// The stores that the graph's steps read across steps.
    pub fn chain_stores_ref(&self) -> (s: &[ChainStore])
        requires
            self.inv(),
        ensures
            s@ == self.chain_stores(),
            forall|i: int| 0 <= i < s@.len() ==> (#[trigger] s@[i]).size > 0,
    {
        self.stores.as_slice()
    }
}

} // verus!
