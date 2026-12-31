//! **The store of recurrent states** (`StateStore`). The request slots have its units: a record's
//! words come from them ([`RequestStateWords`]), and the store checks only that each word names a
//! unit that it has.
#![allow(
    missing_docs,
    reason = "Verus generates undocumented accessors for variants that carry data"
)]
use super::by_request_slot::*;
#[cfg(verus_keep_ghost)]
use super::kept::lemma_untouched;
use super::*;
use crate::{batch::Batch, staged_facts::record_states::RequestStateRead};
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_digits, lemma_index_digits};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use crate::{
    frame_names::BatchedRequest,
    staged_facts::record_states::SpecUnitWords,
    state_records::{
        left_step, request_leaves, request_reads, says_batch, step_before, word_said, written_word,
    },
};

verus! {

/// **The store**: how many units it has, and which records have ended. The states that it holds
/// exist only in the proof.
pub struct StateStore {
    units: usize,
    /// How many requests the store has room for, until the request slots take the units over.
    places: Option<u64>,
    ended: u64,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only the proofs read it"))]
    cells: Ghost<CellContents>,
}

/// What a record does in the store.
pub enum StateStoreActions {
    /// The record has nothing to do with the store.
    Nothing,
    /// The request slots gave the units.
    ByRequestSlot(RequestSlotActions),
    /// The record brought one state back from the host's memory. It has no batched request.
    Back(RestoredState),
}

/// **One state that a record brought back**: the unit that the request slots took for it, and the
/// step after which the state is.
pub struct RestoredState {
    /// The unit.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only the proofs read it"))]
    pub(super) unit: u32,
    /// The step.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only the proofs read it"))]
    pub(super) step: u64,
    /// What the units held before the record, as the request slots have it.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only the proofs read it"))]
    pub(super) held: Ghost<CellContents>,
}

impl RestoredState {
    /// The record's entry in the store's history: that unit with that step, and nothing else.
    // verus-lint: allow(no-new-open-spec): the record's one pair
    pub open(super) spec fn entry(self) -> InvocationCellAccess {
        one_left(self.unit as int, self.step as nat)
    }

    /// What the units hold after the record.
    // verus-lint: allow(no-new-open-spec): one unit more
    pub open(super) spec fn units_after_restore(self) -> CellContents {
        held_back(self.held@, self.unit as int, self.step)
    }

    /// **The actions of a record that brings the state after step `step` back into unit `unit`.**
    /// `held`: what the units hold, as the request slots have it. The unit is empty, because the
    /// request slots gave it to nobody else.
    pub fn restore_actions(unit: u32, step: u64, Ghost(held): Ghost<CellContents>) -> (r:
        StateStoreActions)
        requires
            held(unit_of(unit as int)) is None,
        ensures
            r matches StateStoreActions::Back(b) && b.leaves_one(unit as int, step, held),
    {
        StateStoreActions::Back(RestoredState { unit, step, held: Ghost(held) })
    }

    /// This is the record that brings the state after step `step` into unit `unit`, which was empty
    /// in `held`.
    pub closed spec fn leaves_one(self, unit: int, step: u64, held: CellContents) -> bool {
        self.unit == unit && self.step == step && self.held@ == held && held(unit_of(unit)) is None
    }
}

/// **What a record that brings a state back lists**: it reads nothing, and leaves that one state.
pub proof fn lemma_back_lists(b: RestoredState, unit: int, step: u64, held: CellContents)
    requires
        b.leaves_one(unit, step, held),
    ensures
        forall|p: CellStep| !#[trigger] StateStore::lists(StateStoreActions::Back(b)).reads(p),
        forall|p: CellStep| #[trigger]
            StateStore::lists(StateStoreActions::Back(b)).leaves(p) <==> p == (
                unit_of(unit),
                StepId(step as nat),
            ),
{
    lemma_one_left(unit, step as nat);
}

/// The record that brings a state back goes into the units (`links`).
proof fn lemma_back_links(b: RestoredState)
    requires
        b.held@(unit_of(b.unit as int)) is None,
    ensures
        links(b.held@, b.units_after_restore(), b.entry(), own_cell()),
{
    let (held, rec, u) = (b.held@, b.entry(), unit_of(b.unit as int));
    lemma_one_left(b.unit as int, b.step as nat);
    let cleared = cleared_by(held, rec, own_cell());
    assert(cleared =~= held);
    assert(reads_are_held(held, rec)) by {
        reveal(reads_are_held);
    }
    assert(steps_new(rec)) by {
        reveal(steps_new);
    }
    assert(overwritten_cells_empty(cleared, rec, own_cell())) by {
        reveal(overwritten_cells_empty);
        reveal(cell_overwritten);
    }
    assert(linked(cleared, b.units_after_restore(), rec)) by {
        reveal(linked);
    }
    reveal(links);
}

impl StateStore {
    /// **A store of `units` units with nothing in them.** Unit 0 belongs to nobody, and a record
    /// takes at most `spare` units beside one for each request, so that many requests less have
    /// room.
    pub fn new(units: usize, spare: usize) -> (r: StateStore)
        ensures
            r.ready() && r.frontier() == 0 && r.units() == units && forall|c: StoreCell|
                (#[trigger] (r.holds())(c)) is None,
    {
        let places = units.saturating_sub(1).saturating_sub(spare) as u64;
        StateStore { units, places: Some(places), ended: 0, cells: Ghost(|c: StoreCell| None) }
    }
}

/// An empty batch says nothing, and a record that touches nothing lists that.
proof fn lemma_nothing_said(batch: Seq<BatchedRequest>, keeps: int)
    requires
        batch.len() == 0,
    ensures
        says_batch(untouched(), SpecUnitWords::nothing(), batch, keeps),
{
    lemma_one_run(ISet::<CellStep>::empty(), ISet::<CellStep>::empty());
    vstd::arithmetic::mul::lemma_mul_basics(keeps);
    reveal(says_batch);
}

/// **What the record lists is what its words say** of each batched request
/// (`state_records::says_batch`).
pub proof fn lemma_states_say(actions: StateStoreActions, batch: Seq<BatchedRequest>, most: nat)
    requires
        StateStore::names(actions, batch, most),
        forall|b: int| 0 <= b < batch.len() ==> (#[trigger] batch[b]).wf(),
    ensures
        says_batch(StateStore::lists(actions), StateStore::words_of(actions), batch, most as int),
{
    if actions is Nothing {
        lemma_nothing_said(batch, most as int);
    }
}

/// If a record lists what its words say, the words name each unit in which it leaves or reads
/// something. State `j` of batched request `b` is word `b * keeps + j`.
proof fn lemma_says_named(
    rec: InvocationCellAccess,
    words: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    keeps: int,
)
    requires
        says_batch(rec, words, batch, keeps) && 0 <= keeps,
    ensures
        units_named(rec, words) && words.writes.len() == batch.len() * keeps,
{
    reveal(says_batch);
    reveal(units_named);
    assert forall|p: CellStep| #[trigger] rec.leaves(p) implies exists|i: int|
        0 <= i < words.writes.len() && #[trigger] words.writes[i] == p.0.unit by {
        let x = choose|x: (int, int)| #[trigger] request_leaves(words, batch, keeps, x, p);
        let i = x.0 * keeps + x.1;
        vstd::arithmetic::mul::lemma_mul_nonnegative(x.0, keeps);
        lemma_digits(x.0 as nat, batch.len(), x.1 as nat, keeps as nat);
        assert(0 <= i < batch.len() * keeps);
        assert(words.writes[i] == p.0.unit);
    }
    assert forall|p: CellStep| #[trigger] rec.leaves(p) implies 0 < p.0.unit by {
        let x = choose|x: (int, int)| #[trigger] request_leaves(words, batch, keeps, x, p);
        assert(word_said(words, batch, keeps, x.0, x.1));
    }
    assert forall|p: CellStep| #[trigger] rec.reads(p) implies exists|b: int|
        0 <= b < words.reads.len() && (#[trigger] words.reads[b]).has && words.reads[b].from
            == p.0.unit by {
        let b = choose|b: int| #[trigger] request_reads(words, batch, b, p);
        assert(words.reads[b].has && words.reads[b].from == p.0.unit);
    }
}

/// **The record leaves something in each unit that the words tell a batched request to write**:
/// word `b * keeps + j` is state `j` of batched request `b`.
proof fn lemma_says_listed(
    rec: InvocationCellAccess,
    words: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    keeps: int,
)
    requires
        says_batch(rec, words, batch, keeps) && 0 <= keeps,
    ensures
        units_listed(rec, words),
{
    reveal(says_batch);
    reveal(units_listed);
    reveal(leaves_in);
    assert forall|b: int, j: int|
        0 <= b < batch.len() && 0 <= j < keeps && #[trigger] written_word(words, keeps, b, j)
            > 0 implies leaves_in(rec, written_word(words, keeps, b, j)) by {
        assert(word_said(words, batch, keeps, b, j));
        let p = (unit_of(words.writes[b * keeps + j] as int), left_step(batch, keeps, b, j));
        assert(request_leaves(words, batch, keeps, (b, j), p));
        assert(rec.leaves(p));
    }
    assert forall|i: int|
        0 <= i < words.writes.len() && #[trigger] words.writes[i] > 0 implies leaves_in(
        rec,
        words.writes[i] as int,
    ) by {
        let (b, j) = (i / keeps, i % keeps);
        lemma_index_digits(i as nat, batch.len(), keeps as nat);
        assert(0 <= b < batch.len() && 0 <= j < keeps && i == b * keeps + j);
        assert(written_word(words, keeps, b, j) == words.writes[i]);
    }
}

impl StoreDriver for StateStore {
    type Actions = StateStoreActions;

    open spec fn ready(&self) -> bool {
        true
    }

    closed spec fn holds(&self) -> CellContents {
        self.cells@
    }

    open spec fn destroys() -> OverwriteRule {
        own_cell()
    }

    closed spec fn units(&self) -> nat {
        self.units as nat
    }

    closed spec fn frontier(&self) -> u64 {
        self.ended
    }

    closed spec fn lists(actions: StateStoreActions) -> InvocationCellAccess {
        match actions {
            StateStoreActions::Nothing => untouched(),
            StateStoreActions::ByRequestSlot(r) => r.entry(),
            StateStoreActions::Back(r) => r.entry(),
        }
    }

    /// The caller shows that the words of the request slots may go, from states that the store has.
    closed spec fn takes(&self, actions: StateStoreActions) -> bool {
        match actions {
            StateStoreActions::Nothing => true,
            StateStoreActions::ByRequestSlot(r) => no_steps_added(self.cells@, r.at@.held)
                && words_match_transition(r.words.said(), r.at@, r.keeps@),
            StateStoreActions::Back(r) => no_steps_added(self.cells@, r.held@) && r.held@(
                unit_of(r.unit as int),
            ) is None,
        }
    }

    closed spec fn follows(&self, cells: CellContents) -> bool {
        no_steps_added(self.cells@, cells)
    }

    closed spec fn made_from_request_slots(
        &self,
        actions: StateStoreActions,
        held: CellContents,
        after: CellContents,
    ) -> bool {
        match actions {
            StateStoreActions::Nothing => false,
            StateStoreActions::ByRequestSlot(r) => r.at@.held == held && r.at@.after == after,
            StateStoreActions::Back(r) => r.held@ == held && r.units_after_restore() == after,
        }
    }

    fn submit(&mut self, actions: &StateStoreActions, record: u64) {
        proof {
            reveal(no_steps_added);
            match actions {
                StateStoreActions::Nothing => {
                    lemma_untouched(own_cell(), self.cells@);
                    lemma_forgets_nothing(self.cells@, self.cells@, untouched(), own_cell());
                },
                StateStoreActions::ByRequestSlot(r) => {
                    let a = r.at@;
                    lemma_entry_links(a.held, r.words.said(), a.batch, r.keeps@);
                    lemma_forgets(self.cells@, a.held, a.after, r.entry(), own_cell());
                    self.cells@ = a.after;
                },
                StateStoreActions::Back(r) => {
                    lemma_back_links(*r);
                    lemma_forgets(
                        self.cells@,
                        r.held@,
                        r.units_after_restore(),
                        r.entry(),
                        own_cell(),
                    );
                    self.cells@ = r.units_after_restore();
                },
            }
        }
    }

    fn complete_records_below(&mut self, n: u64) {
        proof {
            reveal(no_steps_added);
        }
        self.ended = n;
    }
}

impl RequestStore for StateStore {
    closed spec fn names(
        actions: StateStoreActions,
        batch: Seq<BatchedRequest>,
        keeps: nat,
    ) -> bool {
        match actions {
            StateStoreActions::Nothing => batch.len() == 0,
            StateStoreActions::ByRequestSlot(r) => r.at@.batch == batch && r.keeps@ == keeps
                && says_batch(r.entry(), r.words.said(), batch, keeps as int),
            // Such a record has no batched request, but it is not one of an empty batch either,
            // because it leaves something.
            StateStoreActions::Back(_) => false,
        }
    }

    closed spec fn words_of(actions: StateStoreActions) -> SpecUnitWords {
        match actions {
            StateStoreActions::ByRequestSlot(r) => r.words.said(),
            StateStoreActions::Nothing | StateStoreActions::Back(_) => SpecUnitWords::nothing(),
        }
    }

    proof fn lemma_has(actions: StateStoreActions, batch: Seq<BatchedRequest>, keeps: nat) {
        match actions {
            StateStoreActions::Nothing => reveal(has_words_match_batch),
            StateStoreActions::ByRequestSlot(_) => {
                reveal(says_batch);
                reveal(has_words_match_batch);
            },
            StateStoreActions::Back(_) => {},
        }
    }

    proof fn lemma_units_named(actions: StateStoreActions, batch: Seq<BatchedRequest>, keeps: nat) {
        match actions {
            StateStoreActions::Nothing => {
                lemma_nothing_said(batch, keeps as int);
                lemma_says_named(untouched(), SpecUnitWords::nothing(), batch, keeps as int);
            },
            StateStoreActions::ByRequestSlot(r) => lemma_says_named(
                r.entry(),
                r.words.said(),
                batch,
                keeps as int,
            ),
            StateStoreActions::Back(_) => {},
        }
    }

    proof fn lemma_units_listed(
        actions: StateStoreActions,
        batch: Seq<BatchedRequest>,
        keeps: nat,
    ) {
        match actions {
            StateStoreActions::Nothing => {
                lemma_nothing_said(batch, keeps as int);
                lemma_says_listed(untouched(), SpecUnitWords::nothing(), batch, keeps as int);
            },
            StateStoreActions::ByRequestSlot(r) => lemma_says_listed(
                r.entry(),
                r.words.said(),
                batch,
                keeps as int,
            ),
            StateStoreActions::Back(_) => {},
        }
    }

    proof fn lemma_follows(&self, a: CellContents, b: CellContents) {
        reveal(no_steps_added);
    }

    /// The request slots refuse a request for which they have no unit.
    closed spec fn room(&self) -> bool {
        true
    }

    fn places(&self) -> Option<u64> {
        self.places
    }

    fn has_unit(&self, unit: u32, Ghost(cells): Ghost<CellContents>) -> (ok: bool) {
        (unit as usize) < self.units
    }

    fn has_room(&self) -> (ok: bool) {
        true
    }

    fn enter(&mut self, request: u64) {
        proof {
            reveal(no_steps_added);
        }
    }

    fn leave(&mut self, request: u64) {
        proof {
            reveal(no_steps_added);
        }
    }

    fn no_actions() -> (r: StateStoreActions) {
        StateStoreActions::Nothing
    }

    /// The request slots have the units, so no caller asks for actions this way.
    fn actions(&self, batch: &Batch, whose: &[RequestAndLastStep], keeps: u32) -> (r: Option<
        StateStoreActions,
    >) {
        None
    }

    open spec fn supports_request_slots(&self) -> bool {
        true
    }

    fn can_use_request_slots(&self) -> (ok: bool) {
        true
    }

    fn unit_total(&self) -> (n: usize) {
        self.units
    }

    fn does_offer_units(&self) -> (ok: bool) {
        self.can_use_request_slots()
    }

    fn use_request_slots(&mut self) {
        proof {
            reveal(no_steps_added);
        }
        self.places = None;
        self.cells = Ghost(|c: StoreCell| None);
    }

    /// Refuses a plan that does not have the store. Its record would leave no state after the steps
    /// that it ran, but the request slots would say that it did.
    fn actions_for_request_slots(
        &self,
        said: Option<RequestStateWords>,
        keeps: Option<u32>,
        Ghost(a): Ghost<RequestStateTransition>,
    ) -> (r: Option<StateStoreActions>) {
        match (said, keeps) {
            (Some(words), Some(k)) if words.inside(self.units) => {
                proof {
                    reveal(says_batch);
                }
                Some(
                    StateStoreActions::ByRequestSlot(
                        RequestSlotActions { words, at: Ghost(a), keeps: Ghost(k as int) },
                    ),
                )
            },
            _ => None,
        }
    }

    closed spec fn restore_role(&self) -> RestoreRole {
        RestoreRole::Takes
    }

    fn restore_role_and_units(&self) -> (h: (RestoreRole, usize)) {
        (RestoreRole::Takes, self.units)
    }

    fn restore_actions(
        &self,
        b: Option<(u32, u64)>,
        Ghost(held): Ghost<CellContents>,
        Ghost(after): Ghost<CellContents>,
    ) -> (r: StateStoreActions) {
        match b {
            Some((unit, step)) => RestoredState::restore_actions(unit, step, Ghost(held)),
            None => Self::no_actions(),
        }
    }

    fn words(actions: &StateStoreActions) -> (w: (Vec<RequestStateRead>, Vec<usize>, Vec<usize>)) {
        match actions {
            StateStoreActions::ByRequestSlot(r) => r.words.copied(),
            StateStoreActions::Nothing | StateStoreActions::Back(_) => (
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ),
        }
    }
}

} // verus!
