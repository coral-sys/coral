//! **The requests that are served, by request slot** ([`ActiveRequestTable`]): what a step has of
//! each, which request slot has which batch index in the record, and the records in flight with the
//! request slots that they ran for.
//!
//! A request keeps its request slot as long as it is served. Its batch index changes when another
//! request ends: the last batched request takes the free place. A record in flight names request
//! slots, so its tokens still find their requests.
//!
//! **A request slot is reassigned only when nothing in flight belongs to its last request**
//! ([`UnfinishedInvocations::is_over`]). Until then it is neither served nor free.
use super::super::rows_ahead::UpcomingBatchedRequest;
use super::super::submit::early::Early;
#[cfg(verus_keep_ghost)]
use super::super::steps::observe::waited;
#[cfg(verus_keep_ghost)]
use super::go::{
    all_wait, ledger, names_prompt, nothing_new, on_stand, batched_requests_stand, waits_as_before,
};
#[cfg(verus_keep_ghost)]
use super::super::submit::no_request_slot_twice;
use super::completed::{stays, BatchedRequestResult};
#[cfg(verus_keep_ghost)]
use super::super::grown::lemma_grew_same;
#[cfg(verus_keep_ghost)]
use super::go::{
    asked_of, in_order, none_over, order_right, same_active_requests, steps_let_go, still_right,
};
#[cfg(verus_keep_ghost)]
use super::paged::{lemma_let_go_none, lemma_let_go_twice};
use super::go::{
    EdgeStep, GoRoom, SubmitRefusal, BatchRefusal, KeptStep, PageEnd, ActiveRequest, StepEdges,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::request_slots::flights::{
    has_batched_request, distinct_request_slots_in_batch_order,
};
#[cfg(verus_keep_ghost)]
use super::completed::who_of;
use super::*;
use coral_runtime_session_tables::request_slots::flights::UnfinishedInvocations;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::request_slots::rows::slot_entry_right;
use coral_runtime_session_tables::request_slots::rows::{RequestSlotTable, RuleVerdict};
use coral_plan_ir::plugin::links::Links;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::EdgeId;

mod counts;
mod edges;
mod heard;
/// Launches the next record once the last one's tokens are read, then delivers those tokens.
pub mod wait_and_submit;

#[cfg(verus_keep_ghost)]
pub use counts::outputs_for;
use counts::{outputs_of, release_request_steps};
#[cfg(verus_keep_ghost)]
use counts::{lemma_owed_once, owed_by};
#[cfg(verus_keep_ghost)]
pub use edges::followed;
pub use edges::{follows, form_of};
use edges::{has_prompt, times};

mod learned;
#[cfg(verus_keep_ghost)]
pub use learned::tokens_learned;
#[cfg(verus_keep_ghost)]
use learned::lemma_tokens_learned;
mod slot_list;
mod served;
#[cfg(verus_keep_ghost)]
use slot_list::{
    lemma_in_front, lemma_left_freed, lemma_left_on, lemma_no_more, lemma_one_in, lemma_one_out,
    lemma_where,
};

verus! {

/// The request slots, and the buffers that a step writes, allocated at verified startup.
pub struct ActiveRequestTable<W> {
    /// The numbers and the tokens of each request slot's request, which request slot has which
    /// batch index, and which request slots are free.
    request_slot_table: RequestSlotTable<()>,
    /// What a step has of each request slot beside them: names, and the pages. The entry of a
    /// request slot without a request still has what its last request left.
    active_requests: Vec<ActiveRequest>,
    /// The request slots whose request is over while a batched request of it is still in flight.
    leaving: Vec<u16>,
    /// The request slots into which a copy brings pages, until its end was seen. None of them is
    /// reassigned before, whatever became of its request.
    held: Vec<u16>,
    /// The held request slots whose request is over, until the caller takes the list
    /// (`take_abandoned_held_slots`).
    given_up: Vec<u16>,
    /// The last steps of requests that are over, held by nobody else. They are released while the
    /// devices work.
    owed: Vec<StepName>,
    /// The records in flight.
    flights: UnfinishedInvocations,
    /// The buffers that a record is written in.
    room: GoRoom,
    /// What a record needs of the graph and the pages.
    shape: StepEdges,
    /// The results of the last record that came back.
    back: Vec<BatchedRequestResult<W>>,
    /// The request slots that were left and that nothing in flight names any more, whose pages were
    /// not given back yet.
    left: Vec<u16>,
    /// The steps at the ends of the pages that the last record's batched requests with proposed
    /// tokens filled, of the steps that stay.
    ends: Vec<PageEnd>,
    /// If the session keeps the prefix cache: the steps at the ends of full pages that the cache
    /// was not offered yet, in the order of their records. `None`: they belong to the caller
    /// (`page_ends`, `kept_ends`).
    pub(super) waits: Option<Vec<PageEnd>>,
    /// Whether the oldest record is back and its tokens were read but not delivered
    /// (`CheckedExecution::deliver_completed_tokens`). It counts as in flight until then, so none
    /// of its request slots is reassigned.
    read: bool,
    /// How many records may be in flight, not counting one that was read and not delivered.
    depth: usize,
    /// How many pages went into the cache as records came back, since the last `cache_full_pages`,
    /// which reports them: a prefix that was found before that is out of date.
    early: usize,
    /// How often a request lost the text of its steps (`ActiveRequest::text_lost`), so that no
    /// later page of it went to the cache. A request whose output was no token counts too, though
    /// it ends with that output.
    texts_lost: u64,
}

/// **The output tokens of a batched request with proposed tokens are back, and `m` of its steps
/// stay.** Request slot `s`, which had made `old_steps` steps, goes on from the last step that
/// stays, whose token came as `last_token`. The other steps are to be released, and so is the step
/// that it went on from. A step that stays and is at the end of a page goes to `ends` instead.
/// `at`: the request slot and its steps.
fn settles(
    x: &mut ActiveRequest,
    at: (u16, u32),
    m: usize,
    last_token: Option<HostOutputName>,
    page: u32,
    owed: &mut Vec<StepName>,
    ends: &mut Vec<PageEnd>,
)
    requires
        page > 0 && m <= old(x).open@.len(),
    ensures
        final(x).open@.len() == 0 && final(x).who == old(x).who && final(x).root == old(x).root,
        m == 0 ==> final(x).step == old(x).step && final(x).last_token == old(x).last_token,
        m > 0 ==> final(x).step == old(x).open@[m - 1] && final(x).last_token == last_token,
{
    let (s, old_steps) = at;
    let n = x.open.len();
    if m > 0 && x.own {
        owed.push(x.step);
    }
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n == x.open@.len() && m <= n && page > 0 && x.open@ == old(x).open@,
            x.who == old(x).who && x.root == old(x).root && x.last_token == old(x).last_token,
            i < m || m == 0 ==> x.step == old(x).step,
            i >= m > 0 ==> x.step == old(x).open@[m - 1],
        decreases n - i,
    {
        let step = x.open[i];
        // How many steps the request has after this one.
        let len = more(old_steps, i + 1);
        let end = i < m && len.is_multiple_of(page);
        if end {
            ends.push(PageEnd { request_slot: s, len, step });
        }
        if i + 1 == m {
            x.step = step;
            x.own = !end;
        } else if !end {
            owed.push(step);
        }
        i += 1;
    }
    x.open.clear();
    if m > 0 {
        x.last_token = last_token;
    }
    // Its client has room for the tokens that did not stay.

    x.room = more(x.room, n - m);
}

/// The place in `l` of the page end of request slot `s` at `len` tokens.
pub(super) fn place_of(l: &[PageEnd], s: u16, len: u32) -> (i: Option<usize>)
    ensures
        i matches Some(i) ==> i < l@.len(),
{
    let mut i: usize = 0;
    while i < l.len()
        invariant
            i <= l@.len(),
        decreases l@.len() - i,
    {
        if l[i].request_slot == s && l[i].len == len {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Adds the page ends `new` to those that wait for the cache, where the session has one (`waits`).
fn wait_too(waits: &mut Option<Vec<PageEnd>>, new: &mut Vec<PageEnd>)
    ensures
        *old(waits) is None ==> *final(waits) is None && *final(new) == *old(new),
{
    if let Some(l) = waits {
        l.append(new);
    }
}

/// Request slot `s` is left: the steps at its pages' ends that the cache was not offered go to
/// `owed`, to be let go.
fn none_waits(waits: &mut Option<Vec<PageEnd>>, s: u16, owed: &mut Vec<StepName>)
    ensures
        *old(waits) is None ==> *final(waits) is None && *final(owed) == *old(owed),
{
    if let Some(l) = waits {
        let mut i: usize = 0;
        while i < l.len()
            decreases l@.len() - i,
        {
            if l[i].request_slot == s {
                let end = l.remove(i);
                owed.push(end.step);
            } else {
                i += 1;
            }
        }
    }
}

/// `n` is one of `l`.
fn is_among(l: &[StepName], n: StepName) -> (b: bool)
    ensures
        b ==> l@.contains(n),
{
    let mut i: usize = 0;
    while i < l.len()
        invariant
            i <= l@.len(),
        decreases l@.len() - i,
    {
        if l[i].session == n.session && l[i].slot == n.slot && l[i].generation == n.generation {
            assert(l@[i as int] == n);
            return true;
        }
        i += 1;
    }
    false
}

/// The step `n`, at the end of a page that is withdrawn, is the request slot's own again, if it
/// waits in request `x` for a token to be read. `false`: it does not.
fn owns_again(x: &mut ActiveRequest, n: StepName) -> (b: bool)
    ensures
        final(x).unread@.len() == old(x).unread@.len(),
        final(x).open == old(x).open && final(x).step == old(x).step,
{
    let mut i: usize = 0;
    while i < x.unread.len()
        invariant
            i <= x.unread@.len() == old(x).unread@.len(),
            x.open == old(x).open && x.step == old(x).step,
        decreases x.unread@.len() - i,
    {
        let k = x.unread[i];
        if k.step.session == n.session && k.step.slot == n.slot && k.step.generation
            == n.generation {
            x.unread[i] = KeptStep { step: k.step, own: true };
            return true;
        }
        i += 1;
    }
    false
}

/// **Withdraws the pages of request slot `s` that wait for the cache**; its request `x` goes on.
/// The step that the request stands on is its own again, and the others are to be released. The
/// steps of a batched request with proposed tokens that is in flight stay: the next record goes on
/// from one of them.
fn withdraw_page_ends(
    waits: &mut Option<Vec<PageEnd>>,
    s: u16,
    x: &mut ActiveRequest,
    owed: &mut Vec<StepName>,
)
    ensures
        final(x).open == old(x).open && final(x).step == old(x).step && final(x).unread@.len()
            == old(x).unread@.len(),
        *old(waits) is None ==> *final(waits) is None && *final(x) == *old(x),
        *final(waits) matches Some(l) ==> forall|i: int|
            0 <= i < l@.len() && (#[trigger] l@[i]).request_slot == s ==> final(x).open@.contains(
                l@[i].step,
            ),
{
    let Some(l) = waits else {
        return;
    };
    let mut i: usize = 0;
    while i < l.len()
        invariant
            i <= l@.len() && x.open == old(x).open && x.step == old(x).step && x.unread@.len()
                == old(x).unread@.len(),
            forall|j: int|
                0 <= j < i && (#[trigger] l@[j]).request_slot == s ==> x.open@.contains(l@[j].step),
        decreases l@.len() - i,
    {
        if l[i].request_slot != s || is_among(x.open.as_slice(), l[i].step) {
            i += 1;
        } else {
            let end = l.remove(i);
            if end.step.slot == x.step.slot && end.step.generation == x.step.generation {
                x.own = true;
            } else if !owns_again(x, end.step) {
                owed.push(end.step);
            }
        }
    }
}

/// For each batched request of `back` with a fault, no page of its request waits for the cache any
/// more.
fn faults_wait_not<W>(
    back: &[BatchedRequestResult<W>],
    waits: &mut Option<Vec<PageEnd>>,
    owed: &mut Vec<StepName>,
)
    ensures
        *old(waits) is None ==> *final(waits) is None,
{
    let mut i: usize = 0;
    while i < back.len()
        invariant
            i <= back@.len() && (*old(waits) is None ==> *waits is None),
        decreases back@.len() - i,
    {
        if !back[i].pages_reusable {
            none_waits(waits, back[i].request_slot, owed);
        }
        i += 1;
    }
}

/// `a + n`, or the largest 32-bit number if that is too large.
fn more(a: u32, n: usize) -> (b: u32)
    ensures
        a + n <= u32::MAX ==> b == a + n,
{
    if n > u32::MAX as usize {
        return u32::MAX;
    }
    a.saturating_add(n as u32)
}

/// The tokens in `b`, four bytes each, the lowest byte first.
fn token_ids_in(b: &[u8]) -> (w: Vec<u32>) {
    let len = b.len();
    let n = len / 4;
    let mut w: Vec<u32> = Vec::with_capacity(n);
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n && n == len / 4 && len == b@.len(),
        decreases n - i,
    {
        let at = 4 * i;
        w.push(u32_of(b[at], b[at + 1], b[at + 2], b[at + 3]));
        i += 1;
    }
    w
}

/// The token of these four bytes, the lowest first.
fn u32_of(a: u8, b: u8, c: u8, d: u8) -> (x: u32) {
    a as u32 + 0x100 * (b as u32) + 0x1_0000 * (c as u32) + 0x100_0000 * (d as u32)
}

/// The smaller of the two.
pub(super) fn least(a: usize, b: usize) -> (c: usize)
    ensures
        c <= a && c <= b && (c == a || c == b),
{
    if a <= b {
        a
    } else {
        b
    }
}

/// Request slot `s` is one of `l`.
pub closed spec fn among(l: Seq<u16>, s: int) -> bool {
    exists|i: int| 0 <= i < l.len() && #[trigger] l[i] == s
}

/// No request slot is in `l` twice, and all are below `n`.
spec fn each_once(l: Seq<u16>, n: nat) -> bool {
    &&& forall|i: int| 0 <= i < l.len() ==> (#[trigger] l[i]) < n
    &&& forall|i: int, j: int| 0 <= i < j < l.len() ==> (#[trigger] l[i]) != (#[trigger] l[j])
}

/// None of the request slots of `l` has a batched request or is free.
spec fn none_live_or_free(l: Seq<u16>, r: RequestSlotTable<()>) -> bool {
    forall|i: int|
        0 <= i < l.len() ==> !r.row((#[trigger] l[i]) as int).live && !r.free().contains(l[i])
}

impl<W> ActiveRequestTable<W> {
    /// Each batched request has a request slot of its own. A request slot that is free or being
    /// left has none, nothing in flight belongs to a free request slot, and no request that is over
    /// has a batched request.
    pub closed spec fn inv(&self) -> bool {
        self.lists_right() && none_over(self.request_slot_table)
    }

    /// `inv`, except for whether a request is over.
    spec fn lists_right(&self) -> bool {
        let n = self.active_requests@.len();
        &&& self.request_slot_table.inv() && self.request_slot_table.sizes().0 == self.shape.page
            && self.request_slot_table.form() == self.shape.form
            && self.request_slot_table.request_slots() == n && n == self.flights.request_slots()
            && n <= u16::MAX && self.room.requests@.len() == 0 && self.shape.page > 0
        &&& self.ledger_right() && each_once(self.leaving@, n)
        &&& forall|i: int|
            0 <= i < self.leaving@.len() ==> !self.request_slot_table.row(
                (#[trigger] self.leaving@[i]) as int,
            ).live && !self.request_slot_table.free().contains(
                self.leaving@[i],
            )
            // A request slot that a copy holds is given to nobody.
        &&& forall|i: int|
            0 <= i < self.held@.len() ==> !self.request_slot_table.free().contains(
                #[trigger] self.held@[i],
            )
            // A request slot on the `given_up` list is still held, so no new request can be in it
            // by then.
        &&& forall|i: int|
            0 <= i < self.given_up@.len() ==> self.held@.contains(#[trigger] self.given_up@[i])
        &&& self.flights.inv()
        &&& forall|i: int|
            0 <= i < self.request_slot_table.free().len() ==> self.flights.last(
                (#[trigger] self.request_slot_table.free()[i]) as int,
            )
                < self.flights.oldest()
        // No record in flight has a batched request of a request slot that does not exist.
        &&& forall|k: int, i: int|
            0 <= k < self.flights.records_in_flight() && 0 <= i < self.flights.flight(
                k,
            ).requests@.len() ==> (#[trigger] self.flights.flight(k).requests@[i]).request_slot
                < n
            // A record that was read and not delivered is still on the list.
        &&& self.read ==> self.flights.records_in_flight() > 0
    }

    /// **Where rounds follow the prompt's last step, each request slot has each step that it is to
    /// let go only once** (`ledger`), and no page end of any request waits or is given out: a step
    /// that the scheduler or the cache had could go between two rounds.
    spec fn ledger_right(&self) -> bool {
        &&& self.shape.form.apart == !self.shape.form.words
        &&& self.shape.form.apart ==> names_prompt(self.shape.edges@) && ledger(
            self.active_requests@,
            self.request_slot_table,
        ) && self.waits is None && self.ends@.len() == 0 && self.room.ends@.len() == 0
    }

    /// How many outputs the request of slot `s` may still be given.
    pub closed spec fn left(&self, s: int) -> int {
        self.request_slot_table.row(s).left as int
    }

    /// How many tokens stand before the answer of the request in slot `s`.
    pub closed spec fn prompt(&self, s: int) -> int {
        self.request_slot_table.row(s).prompt as int
    }

    /// The oldest record was read, and its tokens were not delivered yet.
    pub closed spec fn has_read(&self) -> bool {
        self.read
    }

    /// The request slot of each batch index.
    pub closed spec fn order(&self) -> Seq<u16> {
        self.request_slot_table.order()
    }

    /// What request slot `s` has.
    pub closed spec fn active_request(&self, s: int) -> ActiveRequest {
        self.active_requests@[s]
    }

    /// The results of the last record that came back.
    pub closed spec fn returned_requests(&self) -> Seq<BatchedRequestResult<W>> {
        self.back@
    }

    /// The graph's parent edges, each with whom a step follows on it.
    pub closed spec fn edges(&self) -> Seq<(u64, EdgeStep)> {
        self.shape.edges@
    }

    /// How many records are in flight.
    pub closed spec fn records_in_flight(&self) -> nat {
        self.flights.records_in_flight()
    }

    /// **How many records in flight can still be waited for**: all but one that was read, whose
    /// tokens were not delivered yet.
    pub closed spec fn unread_records(&self) -> int {
        self.flights.records_in_flight() - if self.read {
            1int
        } else {
            0
        }
    }

    /// `inv`, except that the request of slot `s` may be over.
    spec fn but_over(&self, s: int) -> bool {
        self.lists_right() && forall|x: int|
            0 <= x < self.request_slot_table.request_slots() && x != s && (
            #[trigger] self.request_slot_table.row(x)).live ==> !self.request_slot_table.row(x).over
    }

    /// The tokens of the request in slot `s` that are on its list: the start of its text, with at
    /// most the last three missing. If the cells of a page are a multiple of four, all tokens of a
    /// page are there once its last one was judged. `None`: there is no such request slot.
    pub fn token_ids_of(&self, s: u16) -> (w: Option<&[u32]>)
        requires
            self.inv(),
    {
        if (s as usize) < self.active_requests.len() {
            Some(self.request_slot_table.list(s))
        } else {
            None
        }
    }

    /// A request slot has a batched request exactly if its request is live.
    proof fn lemma_has_batched_request(&self)
        requires
            self.request_slot_table.inv(),
        ensures
            forall|s: int| #[trigger]
                among(self.order(), s) == (0 <= s < self.request_slot_table.request_slots()
                    && self.request_slot_table.row(s).live),
            each_once(self.order(), self.request_slot_table.request_slots()),
    {
        self.request_slot_table.lemma_order();
        let (o, r) = (self.request_slot_table.order(), self.request_slot_table);
        assert forall|s: int| #[trigger]
            among(self.order(), s) == (0 <= s < r.request_slots() && r.row(s).live) by {
            if 0 <= s < r.request_slots() && r.row(s).live {
                assert(o[r.row(s).place as int] == s);
            }
        }
        assert forall|p: int, q: int| 0 <= p < q < o.len() implies (#[trigger] o[p]) != (
        #[trigger] o[q]) by {
            assert(r.row(o[p] as int).place == p && r.row(o[q] as int).place == q);
        }
    }

    /// Room for `depth` records of at most `requests` batched requests, and for `request_slots`
    /// request slots, each with room for a text of `token_limits.1` tokens, each token below
    /// `token_limits.0`.
    pub fn new(
        depth: usize,
        requests: usize,
        request_slots: u16,
        shape: StepEdges,
        token_limits: (u32, usize),
    ) -> (s: Self)
        requires
            0 < depth && depth + 1 < usize::MAX / 2 && 0 < shape.page <= u16::MAX
                && shape.form.first == shape.form.words && shape.form.apart == !shape.form.words,
            shape.form.apart ==> names_prompt(shape.edges@),
        ensures
            s.inv() && s.order().len() == 0 && s.records_in_flight() == 0 && s.edges()
                == shape.edges@,
    {
        let n = request_slots as usize;
        let mut all: Vec<ActiveRequest> = Vec::with_capacity(n);
        while all.len() < n
            invariant
                all@.len() <= n && forall|i: int|
                    0 <= i < all@.len() ==> !(#[trigger] all@[i]).own && !all@[i].input_own
                        && all@[i].open@.len() == 0 && all@[i].unread@.len() == 0,
            decreases n - all@.len(),
        {
            all.push(ActiveRequest::nobody());
        }
        let list: RequestSlotTable<()> = RequestSlotTable::new(
            request_slots,
            shape.page as u16,
            token_limits.0,
            token_limits.1,
            shape.form,
        );
        proof {
            list.lemma_order();
        }
        ActiveRequestTable {
            request_slot_table: list,
            active_requests: all,
            leaving: Vec::with_capacity(n),
            held: Vec::new(),
            given_up: Vec::new(),
            owed: Vec::with_capacity(n),
            // One place more than may be submitted: a record that was read keeps its own until its
            // tokens are delivered.
            flights: UnfinishedInvocations::new(depth + 1, requests, request_slots),
            room: GoRoom {
                requests: Vec::with_capacity(requests),
                marks: Vec::new(),
                ends: Vec::with_capacity(requests),
                gone: Vec::with_capacity(requests),
                on: Vec::with_capacity(requests),
                made: super::super::names::BlockOrigin::Never,
                flies: false,
            },
            shape,
            back: Vec::with_capacity(requests),
            left: Vec::new(),
            ends: Vec::with_capacity(requests),
            waits: None,
            read: false,
            depth,
            early: 0,
            texts_lost: 0,
        }
    }

    /// The results of the last record that came back, one entry for each batched request.
    pub fn completed_results(&self) -> (b: &[BatchedRequestResult<W>])
        ensures
            b@ == self.returned_requests(),
    {
        self.back.as_slice()
    }

    /// The steps at the ends of the pages that the batched requests with proposed tokens filled in
    /// the last record that came back, of the steps that stay. They belong to the caller from here
    /// on.
    pub fn kept_ends(&self) -> (e: &[PageEnd]) {
        self.ends.as_slice()
    }

    /// The steps at the ends of the pages that the last record filled, except those of its batched
    /// requests with proposed tokens (`kept_ends`). They belong to the caller from here on.
    pub fn page_ends(&self) -> (e: &[PageEnd]) {
        self.room.ends.as_slice()
    }

    /// From here on the steps at the ends of full pages stay here until the cache is offered them,
    /// and no caller is given them.
    pub(super) fn keep_page_ends_for_cache(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).order() == old(self).order()
                && final(self).records_in_flight() == old(self).records_in_flight(),
    {
        // With a rule whose rounds follow the prompt's last step no page end is told, so none
        // waits.
        if self.waits.is_none() && !self.shape.form.apart {
            self.waits = Some(Vec::with_capacity(self.active_requests.len()));
        }
    }

    /// The root of the request in request slot `s`, if it has run nothing yet.
    fn unstarted_request_root(&self, s: u16) -> (r: Option<StepName>)
        requires
            self.inv(),
    {
        if s as usize >= self.active_requests.len() {
            return None;
        }
        let r = self.request_slot_table.request_slot_entry(s);
        let x = &self.active_requests[s as usize];
        if r.live && r.old == 0 && x.open.is_empty() {
            Some(x.root)
        } else {
            None
        }
    }

    /// Withdraws the pages of request slot `s` that wait for the cache. The request goes on.
    fn withdraw_slot_page_ends(&mut self, s: u16)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
    {
        if (s as usize) < self.active_requests.len() {
            withdraw_page_ends(
                &mut self.waits,
                s,
                &mut self.active_requests[s as usize],
                &mut self.owed,
            );
        }
    }

    /// How many request slots there are.
    pub fn request_slot_count(&self) -> (n: usize) {
        self.active_requests.len()
    }

    /// The request slot of each batched request of the next record.
    pub fn request_slots_in_batch(&self) -> (o: &[u16])
        ensures
            o@ == self.order(),
    {
        self.request_slot_table.request_slots_in_order()
    }

    /// What request slot `s` has. `None`: there is no such request slot.
    pub fn of(&self, s: u16) -> (r: Option<&ActiveRequest>)
        ensures
            r matches Some(x) ==> *x == self.active_request(s as int),
    {
        if (s as usize) < self.active_requests.len() {
            Some(&self.active_requests[s as usize])
        } else {
            None
        }
    }

    /// How many records are in flight.
    pub fn count(&self) -> (n: usize)
        ensures
            n == self.records_in_flight(),
    {
        self.flights.count()
    }

    /// How many records in flight can still be waited for.
    pub(super) fn unread_record_count(&self) -> (n: usize)
        requires
            self.inv(),
        ensures
            n == self.unread_records(),
    {
        if self.read {
            self.flights.count() - 1
        } else {
            self.flights.count()
        }
    }

    /// **Admits a request**: it gets a request slot that nothing in flight names, and the last
    /// batch index. `prompt`: its tokens, which are swapped with the request slot's old list.
    /// `most`: the tokens that it may be given. `cached_pages`: how many pages of its prompt it
    /// goes on from. `None`: no request slot is free, or these numbers fit no request.
    pub fn admit(
        &mut self,
        r: ActiveRequest,
        prompt: &mut Vec<u32>,
        most: u32,
        cached_pages: u32,
    ) -> (s: Option<u16>)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).records_in_flight() == old(self).records_in_flight(),
            match s {
                Some(s) => final(self).order() == old(self).order().push(s)
                    && final(self).active_request(s as int) == r && !among(
                    old(self).order(),
                    s as int,
                ) && final(self).left(s as int) == most && final(self).prompt(s as int) == old(
                    prompt,
                )@.len(),
                None => final(self).order() == old(self).order(),
            },
    {
        let len = prompt.len();
        if len == 0 || most == 0 || len >= u32::MAX as usize || most >= u32::MAX - len as u32 {
            return None;
        }
        match cached_pages.checked_mul(self.shape.page) {
            Some(cells) => if cells as usize >= len {
                return None;
            },
            None => return None,
        }
        // A request that comes has no step yet.
        if self.shape.form.apart && (r.own || r.input_own || !r.open.is_empty()
            || !r.unread.is_empty()) {
            return None;
        }
        let ghost was = *self;
        proof {
            self.lemma_has_batched_request();
            self.request_slot_table.lemma_order();
        }
        let mut own = Some(());
        let s = self.request_slot_table.admit(prompt, &mut own, most, cached_pages)?;
        self.active_requests[s as usize] = r;
        proof {
            reveal(RequestSlotTable::but);
            let (f, g) = (was.request_slot_table.free(), self.request_slot_table.free());
            assert(f[f.len() - 1] == s);
            assert forall|i: int| 0 <= i < g.len() implies self.flights.last(
                (#[trigger] g[i]) as int,
            ) < self.flights.oldest() by {
                assert(g[i] == f[i]);
            }
            assert forall|i: int| 0 <= i < self.leaving@.len() implies !self.request_slot_table.row(
                (#[trigger] self.leaving@[i]) as int,
            ).live && !g.contains(self.leaving@[i]) by {
                let x = self.leaving@[i];
                assert(!f.contains(x));
                assert(x != s);
                if g.contains(x) {
                    lemma_in_front(f, x);
                }
            }
        }
        Some(s)
    }

    /// **The request in slot `s`, which has run nothing yet, goes on after the first `token_count`
    /// tokens of its prompt**, whole pages that others computed: `step` took in the last of them.
    /// That step belongs to the cache, and this request slot does not release it. `false`: the
    /// request has already run, or its prompt has no more than `token_count` tokens, or they are
    /// not whole pages. Then nothing changed.
    pub(super) fn resume_after_cached_prefix(
        &mut self,
        s: u16,
        step: StepName,
        token_count: u32,
    ) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).order() == old(self).order()
                && final(self).records_in_flight() == old(self).records_in_flight(),
            !ok ==> *final(self) == *old(self),
    {
        proof {
            self.lemma_has_batched_request();
            self.request_slot_table.lemma_order();
            reveal(RequestSlotTable::but);
        }
        if s as usize >= self.active_requests.len() || !self.request_slot_table.request_slot_entry(
            s,
        ).live {
            return false;
        }
        let r = self.request_slot_table.request_slot_entry(s);
        if r.old != 0 || token_count == 0 || token_count >= r.prompt || !token_count.is_multiple_of(
            self.shape.page,
        ) || !self.active_requests[s as usize].open.is_empty() {
            return false;
        }
        let ghost was = *self;
        proof {
            self.request_slot_table.lemma_live(s as int);
            reveal(slot_entry_right);
        }
        let _full = self.request_slot_table.note_launched_steps(s, token_count);
        self.active_requests[s as usize].step = step;
        self.active_requests[s as usize].own = false;
        proof {
            assert(self.ledger_right());
            self.lemma_only_slot_changed(was, s as int);
        }
        true
    }

    /// **The steps on which requests stand and that do not belong to their request slots**: one at
    /// a page's end, which the cache may have, or the one that a request began after. A request
    /// whose batched request with proposed tokens is in flight is left out.
    pub(super) fn last_steps_not_owned_by_slots(&self) -> (on: Vec<StepName>)
        requires
            self.inv(),
    {
        let order = self.request_slot_table.request_slots_in_order();
        let mut on: Vec<StepName> = Vec::with_capacity(order.len());
        let mut i: usize = 0;
        while i < order.len()
            invariant
                self.inv() && order@ == self.order(),
            decreases order@.len() - i,
        {
            let s = order[i];
            if (s as usize) < self.active_requests.len() {
                let x = &self.active_requests[s as usize];
                if !x.own && x.open.is_empty() && self.request_slot_table.request_slot_entry(s).old
                    > 0 {
                    on.push(x.step);
                }
            }
            i += 1;
        }
        on
    }

    /// **Batch indices `a` and `b` change places**, so that the batched requests that run come
    /// first. Nothing else moves. If one of them does not exist, nothing happens.
    pub fn swap_batched_requests(&mut self, a: usize, b: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).records_in_flight() == old(self).records_in_flight()
                && final(self).returned_requests() == old(self).returned_requests(),
            final(self).order() == if a < old(self).order().len() && b < old(self).order().len() {
                old(self).order().update(a as int, old(self).order()[b as int]).update(
                    b as int,
                    old(self).order()[a as int],
                )
            } else {
                old(self).order()
            },
            forall|x: int| #[trigger] among(final(self).order(), x) == among(old(self).order(), x),
            forall|x: int| final(self).active_request(x) == old(self).active_request(x),
    {
        if a >= self.request_slot_table.live() || b >= self.request_slot_table.live() {
            return;
        }
        let ghost was = *self;
        proof {
            self.lemma_has_batched_request();
            lemma_no_more(self.order(), self.request_slot_table.request_slots());
        }
        self.request_slot_table.swap(a as u16, b as u16);
        proof {
            self.lemma_has_batched_request();
        }
    }

    /// **The request of slot `s` is over**: it has no batched request any more, and the last one
    /// takes its place. The request slot is reassigned only once nothing in flight names it.
    pub fn remove_from_batch(&mut self, s: u16) -> (there: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).records_in_flight() == old(self).records_in_flight(),
            there == among(old(self).order(), s as int),
            !there ==> *final(self) == *old(self),
            !among(final(self).order(), s as int) && forall|x: int|
                x != s ==> #[trigger] among(final(self).order(), x) == among(old(self).order(), x),
            forall|x: int| final(self).active_request(x) == old(self).active_request(x),
            final(self).returned_requests() == old(self).returned_requests(),
    {
        self.goes_out(s)
    }

    /// `ActiveRequestTable::remove_from_batch`, for a request that may be over because of its last
    /// token.
    fn goes_out(&mut self, s: u16) -> (there: bool)
        requires
            old(self).but_over(s as int),
        ensures
            final(self).inv() && final(self).records_in_flight() == old(self).records_in_flight(),
            there == among(old(self).order(), s as int),
            !there ==> *final(self) == *old(self),
            !among(final(self).order(), s as int) && forall|x: int|
                x != s ==> #[trigger] among(final(self).order(), x) == among(old(self).order(), x),
            forall|x: int| final(self).active_request(x) == old(self).active_request(x),
            final(self).returned_requests() == old(self).returned_requests() && final(self).read
                == old(self).read,
            final(self).shape == old(self).shape,
            // What it had to let go is to go now, each step once.
            there && old(self).shape.form.apart ==> final(self).owed@ == old(self).owed@ + owed_by(
                old(self).active_requests@[s as int],
            ) && owed_by(old(self).active_requests@[s as int]).no_duplicates(),
    {
        let ghost was = *self;
        proof {
            self.lemma_has_batched_request();
            self.request_slot_table.lemma_order();
        }
        if s as usize >= self.active_requests.len() || !self.request_slot_table.request_slot_entry(
            s,
        ).live {
            return false;
        }
        proof {
            if self.shape.form.apart {
                lemma_owed_once(
                    self.active_requests@[s as int],
                    self.request_slot_table.row(s as int),
                );
            }
        }
        let _moved = self.request_slot_table.leave(s);
        release_request_steps(&self.active_requests[s as usize], &mut self.owed);
        none_waits(&mut self.waits, s, &mut self.owed);
        proof {
            self.lemma_has_batched_request();
            lemma_left_on(was.leaving@, was.request_slot_table, self.request_slot_table, s);
        }
        self.free_or_mark_leaving(s);
        true
    }

    /// Request slot `s`, whose request has just left, becomes free, or is marked as being left
    /// until the last record that names it is over.
    fn free_or_mark_leaving(&mut self, s: u16)
        requires
            old(self).inv() && s < old(self).request_slot_table.request_slots() && !old(
                self,
            ).request_slot_table.row(s as int).live && !old(
                self,
            ).request_slot_table.free().contains(s),
            forall|i: int|
                0 <= i < old(self).leaving@.len() ==> #[trigger] old(self).leaving@[i] != s,
        ensures
            final(self).inv() && final(self).records_in_flight() == old(self).records_in_flight()
                && final(self).order() == old(self).order(),
            forall|x: int| final(self).active_request(x) == old(self).active_request(x),
            final(self).returned_requests() == old(self).returned_requests() && final(self).read
                == old(self).read && final(self).owed == old(self).owed && final(self).shape == old(
                self,
            ).shape,
    {
        // The request slot of a request whose copy is in flight is reassigned only after the end of
        // that copy was seen.
        let held = self.is_held(s);
        if held {
            self.given_up.push(s);
        }
        let ghost was = *self;
        if self.flights.is_over(s) && !held {
            self.left.push(s);
            self.request_slot_table.freed(s);
            proof {
                self.lemma_has_batched_request();
                lemma_left_freed(self.leaving@, was.request_slot_table, self.request_slot_table, s);
            }
        } else {
            // Its pages stay its own till then, for the tokens in flight may be a fault: then the
            // cache gives up what the request slot lists.
            proof {
                if among(self.leaving@, s as int) {
                    let _i = lemma_where(self.leaving@, s as int);
                }
                lemma_one_in(was.leaving@, s, was.active_requests@.len());
            }
            self.leaving.push(s);
        }
    }

    /// Notes that the client of request slot `s` can take `n` more tokens, beside those in flight.
    pub fn set_client_token_room(&mut self, s: u16, n: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).order() == old(self).order()
                && final(self).records_in_flight() == old(self).records_in_flight(),
    {
        if (s as usize) < self.active_requests.len() {
            self.active_requests[s as usize].room = n;
        }
    }

    /// **Sets the proposed tokens that follow the last token of request slot `s`, only for its next
    /// record**: the batched request then makes one more step for each. They are hints: none is
    /// given out as a token unless the step before it gave that very token.
    pub fn set_proposed_tokens(&mut self, s: u16, token_ids: &[u32])
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).order() == old(self).order()
                && final(self).records_in_flight() == old(self).records_in_flight(),
    {
        if (s as usize) < self.active_requests.len() {
            self.active_requests[s as usize].proposed_tokens.clear();
            self.active_requests[s as usize].proposed_tokens.extend_from_slice(token_ids);
        }
    }

    /// Whether a copy brings pages for request slot `s`.
    fn is_held(&self, s: u16) -> (b: bool)
        ensures
            b == self.held@.contains(s),
    {
        let mut i: usize = 0;
        while i < self.held.len()
            invariant
                i <= self.held@.len() && forall|j: int| 0 <= j < i ==> self.held@[j] != s,
            decreases self.held@.len() - i,
        {
            if self.held[i] == s {
                assert(self.held@[i as int] == s);
                return true;
            }
            i += 1;
        }
        false
    }

    /// **A copy brings pages for the request of slot `s`** (after
    /// `ActiveRequestTable::resume_after_cached_prefix`): the request slot is not reassigned before
    /// `ActiveRequestTable::copy_over`, even if its request is over by then.
    pub(super) fn hold_slot_for_copy(&mut self, s: u16)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).order() == old(self).order()
                && final(self).records_in_flight() == old(self).records_in_flight(),
    {
        if s as usize >= self.active_requests.len() || !self.request_slot_table.request_slot_entry(
            s,
        ).live || self.is_held(s) {
            return;
        }
        let ghost was = *self;
        proof {
            // A free request slot is not live.
            self.request_slot_table.lemma_order();
        }
        self.held.push(s);
        assert forall|i: int|
            0 <= i < self.held@.len() implies !self.request_slot_table.free().contains(
            #[trigger] self.held@[i],
        ) by {
            if i < was.held@.len() {
                assert(self.held@[i] == was.held@[i]);
            }
        }
        assert forall|k: int| 0 <= k < self.given_up@.len() implies self.held@.contains(
            #[trigger] self.given_up@[k],
        ) by {
            let j = was.held@.index_of(self.given_up@[k]);
            assert(self.held@[j] == self.given_up@[k]);
        }
    }

    /// **The end of the copy for request slot `s` was seen.** If its request is still there, it may
    /// run. If it is over, the request slot is free once nothing else in flight names it. If the
    /// slot is still on the `given_up` list, it is taken off: the next request there has a transfer
    /// of its own. What a request lacks may come in several copies, but the pools report only the
    /// end of the last one, so there is one such call.
    pub(super) fn copy_over(&mut self, s: u16)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).order() == old(self).order()
                && final(self).records_in_flight() == old(self).records_in_flight(),
    {
        let mut i: usize = 0;
        while i < self.given_up.len()
            invariant
                i <= self.given_up@.len() && self.inv() && self.order() == old(self).order()
                    && self.records_in_flight() == old(self).records_in_flight(),
                forall|k: int| 0 <= k < i ==> #[trigger] self.given_up@[k] != s,
            decreases self.given_up@.len() - i,
        {
            if self.given_up[i] == s {
                let ghost was = *self;
                let _s = self.given_up.swap_remove(i);
                assert forall|k: int| 0 <= k < self.given_up@.len() implies self.held@.contains(
                    #[trigger] self.given_up@[k],
                ) by {
                    assert(self.given_up@[k] == was.given_up@[k] || self.given_up@[k]
                        == was.given_up@.last());
                }
            } else {
                i += 1;
            }
        }
        i = 0;
        while i < self.held.len()
            invariant
                self.inv() && self.order() == old(self).order() && self.records_in_flight() == old(
                    self,
                ).records_in_flight(),
                forall|k: int| 0 <= k < self.given_up@.len() ==> #[trigger] self.given_up@[k] != s,
            decreases self.held@.len() - i,
        {
            if self.held[i] == s {
                let ghost was = *self;
                let _s = self.held.swap_remove(i);
                assert forall|k: int|
                    0 <= k < self.held@.len() implies !self.request_slot_table.free().contains(
                    #[trigger] self.held@[k],
                ) by {
                    assert(self.held@[k] == was.held@[k] || self.held@[k] == was.held@.last());
                }
                assert forall|k: int| 0 <= k < self.given_up@.len() implies self.held@.contains(
                    #[trigger] self.given_up@[k],
                ) by {
                    let j = was.held@.index_of(self.given_up@[k]);
                    assert(self.held@[if j == was.held@.len() - 1 {
                        i as int
                    } else {
                        j
                    }] == self.given_up@[k]);
                }
            } else {
                i += 1;
            }
        }
        self.free_up();
    }

    /// Frees the request slots that were being left and that nothing in flight names any more.
    fn free_up(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).order() == old(self).order()
                && final(self).records_in_flight() == old(self).records_in_flight(),
            forall|x: int| final(self).active_request(x) == old(self).active_request(x),
            final(self).returned_requests() == old(self).returned_requests() && final(self).read
                == old(self).read,
    {
        let mut i: usize = 0;
        while i < self.leaving.len()
            invariant
                self.read == old(self).read && self.inv() && self.order() == old(self).order()
                    && self.flights == old(self).flights && self.active_requests == old(
                    self,
                ).active_requests && self.returned_requests() == old(self).returned_requests(),
            decreases self.leaving@.len() - i,
        {
            let s = self.leaving[i];
            if !self.flights.is_over(s) || self.is_held(s) {
                i += 1;
                continue;
            }
            let ghost was = *self;
            proof {
                lemma_one_out(was.leaving@, i as int, was.active_requests@.len());
            }
            let _s = self.leaving.swap_remove(i);
            self.left.push(s);
            self.request_slot_table.freed(s);
            proof {
                let l = self.leaving@;
                assert(l =~= was.leaving@.update(i as int, was.leaving@.last()).drop_last());
                assert forall|k: int| 0 <= k < l.len() implies !self.request_slot_table.row(
                    (#[trigger] l[k]) as int,
                ).live && !self.request_slot_table.free().contains(l[k]) by {
                    assert(among(l, l[k] as int));
                    let m = lemma_where(was.leaving@, l[k] as int);
                    assert(!was.request_slot_table.free().contains(was.leaving@[m]) && l[k] != s);
                }
            }
        }
    }

    /// What a record that goes asks of the lists (`CheckedExecution::go`).
    proof fn lemma_can_go(&self)
        requires
            self.inv(),
        ensures
            self.request_slot_table.inv() && none_over(self.request_slot_table)
                && self.request_slot_table.request_slots() == self.active_requests@.len()
                && order_right(self.request_slot_table.order(), self.active_requests@.len()),
            self.flights.inv() && self.flights.request_slots() == self.active_requests@.len() && (
            self.read ==> self.flights.records_in_flight() > 0),
            self.room.requests@.len() == 0 && self.shape.page > 0 && self.shape.form
                == self.request_slot_table.form() && self.ledger_right(),
    {
        self.lemma_has_batched_request();
        self.request_slot_table.lemma_order();
        lemma_no_more(self.order(), self.active_requests@.len());
    }

    /// The ends of pages that a record filled wait for the cache (`wait_too`).
    fn ends_wait(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).returned_requests() == old(self).returned_requests()
                && final(self).read == old(self).read,
    {
        wait_too(&mut self.waits, &mut self.room.ends);
    }

    /// **After a record the lists are as right as before it.** Only batched requests that have a
    /// request slot ran, so no free request slot has one in flight.
    proof fn lemma_after_go(self, b: Self)
        requires
            self.inv(),
            still_right(self.request_slot_table, b.request_slot_table) && b.ledger_right(),
            b.leaving == self.leaving && b.held == self.held && b.given_up == self.given_up
                && b.shape == self.shape && b.room.requests@.len() == 0 && b.read == self.read,
            b.active_requests@.len() == self.active_requests@.len() && b.flights.inv()
                && b.flights.request_slots() == self.flights.request_slots(),
            b.flights == self.flights || ({
                let n = self.flights.records_in_flight() as int;
                &&& b.flights.records_in_flight() == n + 1 && b.flights.oldest()
                    == self.flights.oldest()
                &&& forall|k: int|
                    0 <= k < n ==> #[trigger] b.flights.flight(k) == self.flights.flight(k)
                &&& distinct_request_slots_in_batch_order(
                    b.flights.flight(n).requests@,
                    self.active_requests@.len(),
                )
                &&& forall|s: int|
                    0 <= s < self.flights.request_slots() && !in_order(self.order(), s)
                        ==> #[trigger] b.flights.last(s) == self.flights.last(s)
            }),
        ensures
            b.inv(),
    {
        reveal(distinct_request_slots_in_batch_order);
        reveal(still_right);
        self.lemma_has_batched_request();
        self.request_slot_table.lemma_order();
        assert forall|i: int| 0 <= i < b.request_slot_table.free().len() implies b.flights.last(
            (#[trigger] b.request_slot_table.free()[i]) as int,
        ) < b.flights.oldest() by {
            let s = self.request_slot_table.free()[i] as int;
            assert(!among(self.order(), s));
            assert(!in_order(self.order(), s));
        }
        assert forall|k: int, i: int|
            0 <= k < b.flights.records_in_flight() && 0 <= i < b.flights.flight(
                k,
            ).requests@.len() implies (#[trigger] b.flights.flight(k).requests@[i]).request_slot
            < b.active_requests@.len() by {
            if b.flights != self.flights && k < self.flights.records_in_flight() {
                assert(b.flights.flight(k) == self.flights.flight(k));
                assert(self.flights.flight(k).requests@[i].request_slot
                    < self.active_requests@.len());
            }
        }
    }

    /// Only the entry of request slot `s` changed. Which slots are live, which are free and what is
    /// in flight stay as they were.
    proof fn lemma_only_slot_changed(&self, was: Self, s: int)
        requires
            was.inv() && 0 <= s < was.request_slot_table.request_slots(),
            self.request_slot_table.inv() && self.request_slot_table.but(was.request_slot_table, s)
                && self.request_slot_table.order() == was.request_slot_table.order()
                && self.request_slot_table.free() == was.request_slot_table.free(),
            self.request_slot_table.row(s).live == was.request_slot_table.row(s).live,
            self.active_requests@.len() == was.active_requests@.len() && self.leaving == was.leaving
                && self.held == was.held && self.given_up == was.given_up && self.flights
                == was.flights && self.room == was.room && self.shape == was.shape && self.read
                == was.read,
            self.ledger_right(),
        ensures
            self.but_over(s) && (!self.request_slot_table.row(s).over ==> self.inv()),
    {
        reveal(RequestSlotTable::but);
        assert forall|x: int| 0 <= x < self.request_slot_table.request_slots() implies (
        #[trigger] self.request_slot_table.row(x)).live == was.request_slot_table.row(x).live && (x
            != s ==> self.request_slot_table.row(x).over == was.request_slot_table.row(x).over) by {
            if x != s {
                assert(self.request_slot_table.row(x) == was.request_slot_table.row(x));
            }
        }
    }

    /// Each request slot stands where it stood in `a`, with the same batched request, though it may
    /// have taken another token in since.
    spec fn stands_as(&self, a: Self) -> bool {
        &&& self.active_requests@.len() == a.active_requests@.len()
            && self.request_slot_table.order() == a.request_slot_table.order() && self.room
            == a.room && self.shape == a.shape && self.depth == a.depth
        &&& all_wait(
            a.active_requests@,
            a.request_slot_table,
            self.active_requests@,
            self.request_slot_table,
        )
    }

    /// Whether the request slot `s` has a request that may go on.
    fn goes_on(&self, s: u16) -> (b: bool)
        requires
            self.inv(),
        ensures
            b ==> s < self.request_slot_table.request_slots() && self.request_slot_table.row(
                s as int,
            ).live && !self.request_slot_table.row(s as int).over,
    {
        (s as usize) < self.active_requests.len() && self.request_slot_table.request_slot_entry(
            s,
        ).live && !self.request_slot_table.request_slot_entry(s).over
    }

    /// **Batched request `i` of what was read takes its token in** before the delivery, so that its
    /// next step can be submitted; `taken` says whether it did. Only a batched request without
    /// proposed tokens that may be given another token after this one does so, and only with what
    /// the rule calls a token. The last token of a request, an output that is no token, and a
    /// batched request with proposed tokens wait for the delivery (`hears_tokens`).
    fn takes_in(&mut self, i: usize)
        requires
            old(self).inv() && i < old(self).returned_requests().len(),
        ensures
            final(self).inv() && final(self).order() == old(self).order()
                && final(self).records_in_flight() == old(self).records_in_flight()
                && final(self).has_read() == old(self).has_read(),
            final(self).flights == old(self).flights && final(self).returned_requests().len()
                == old(self).returned_requests().len() && final(self).stands_as(*old(self)),
            forall|k: int|
                0 <= k < old(self).returned_requests().len()
                    ==> #[trigger] final(self).returned_requests()[k] == (BatchedRequestResult {
                    taken: final(self).returned_requests()[k].taken,
                    ..old(self).returned_requests()[k]
                }),
            forall|k: int|
                0 <= k < old(self).returned_requests().len() && k != i
                    ==> #[trigger] final(self).returned_requests()[k] == old(
                    self,
                ).returned_requests()[k],
            final(self).returned_requests()[i as int].taken ==> old(
                self,
            ).returned_requests()[i as int].taken,
    {
        let ghost was = *self;
        let taken = self.take_token(i);
        let ghost mid = *self;
        self.back[i].taken = taken;
        proof {
            assert(mid.returned_requests() == was.returned_requests());
        }
    }

    /// Puts the token of batched request `i` into its request slot, if it may go there. Returns
    /// whether it did.
    fn take_token(&mut self, i: usize) -> (taken: bool)
        requires
            old(self).inv() && i < old(self).returned_requests().len(),
        ensures
            final(self).inv() && final(self).order() == old(self).order()
                && final(self).returned_requests() == old(self).returned_requests()
                && final(self).flights == old(self).flights && final(self).read == old(self).read
                && final(self).stands_as(*old(self)),
            taken ==> old(self).returned_requests()[i as int].taken,
            // Nothing of a round is taken in before its delivery.
            !old(self).shape.form.words ==> !taken,
    {
        let ghost was = *self;
        let j = &self.back[i];
        let s = j.request_slot;
        // Of a round nothing is taken in before it was told.
        if !self.shape.form.words || !j.taken || j.gone || j.delivered.is_some() || !self.goes_on(s)
            || !self.active_requests[s as usize].open.is_empty() {
            return false;
        }
        let (ids, outs) = (j.ids.as_slice(), j.token_ids.as_slice());
        let r = self.request_slot_table.request_slot_entry(s);
        if ids.len() != 1 || outs.len() != 1 || r.left <= 1 || r.old < r.prompt
            || self.request_slot_table.token_count(s) > r.old || outs[0]
            >= self.request_slot_table.below() {
            return false;
        }
        // With a later step in flight the next one goes on from that one's token.

        let (last_token, x) = (
            if self.request_slot_table.token_count(s) == r.old {
                Some(ids[0])
            } else {
                None
            },
            outs[0],
        );
        proof {
            self.request_slot_table.lemma_order();
            reveal(RequestSlotTable::but);
        }
        proof {
            self.request_slot_table.lemma_live(s as int);
            reveal(slot_entry_right);
        }
        let _goes = self.request_slot_table.judge(s, x, RuleVerdict::Goes);
        self.active_requests[s as usize].last_token = last_token;
        proof {
            assert(self.ledger_right());
            self.lemma_only_slot_changed(was, s as int);
            assert forall|x: int| 0 <= x < was.active_requests@.len() implies waits_as_before(
                was.active_requests@[x],
                #[trigger] self.active_requests@[x],
            ) && self.request_slot_table.row(x).old == was.request_slot_table.row(x).old
                && self.request_slot_table.row(x).prompt == was.request_slot_table.row(x).prompt
                && self.request_slot_table.form() == was.request_slot_table.form() by {
                reveal(RequestSlotTable::but);
                if x != s {
                    assert(self.request_slot_table.row(x) == was.request_slot_table.row(x));
                }
            }
        }
        true
    }

    /// The oldest record is over: nothing of it is in flight any more.
    fn record_over(&mut self)
        requires
            old(self).inv() && old(self).records_in_flight() > 0,
        ensures
            final(self).inv() && final(self).order() == old(self).order()
                && final(self).returned_requests() == old(self).returned_requests()
                && !final(self).has_read(),
    {
        let ghost was = *self;
        self.flights.over();
        self.read = false;
        proof {
            self.request_slot_table.lemma_order();
            assert forall|i: int|
                0 <= i < self.request_slot_table.free().len() implies self.flights.last(
                (#[trigger] self.request_slot_table.free()[i]) as int,
            ) < self.flights.oldest() by {
                assert(was.flights.last(was.request_slot_table.free()[i] as int)
                    < was.flights.oldest());
            }
            assert forall|k: int, i: int|
                0 <= k < self.flights.records_in_flight() && 0 <= i < self.flights.flight(
                    k,
                ).requests@.len() implies (#[trigger] self.flights.flight(
                k,
            ).requests@[i]).request_slot < self.active_requests@.len() by {
                assert(self.flights.flight(k) == was.flights.flight(k + 1));
                assert(was.flights.flight(k + 1).requests@[i].request_slot
                    < was.active_requests@.len());
            }
        }
    }
}

/// **The request slots of a server**, for its loop. A call takes them out and puts them back, so
/// after a panic in between there are none.
pub struct ServedActiveRequests<W> {
    of: Option<Box<ActiveRequestTable<W>>>,
}

impl<W> ServedActiveRequests<W> {
    #[verifier::type_invariant]
    closed spec fn right(&self) -> bool {
        self.of matches Some(s) ==> s.inv()
    }

    /// Whether the request slots are there.
    pub closed spec fn there(&self) -> bool {
        self.of is Some
    }

    /// The request slots.
    pub closed spec fn ghost_slot_table(&self) -> ActiveRequestTable<W> {
        *self.of->0
    }

    /// On each edge a step follows whom the links `l` of a step rule say (`followed`).
    #[verifier::opaque]
    pub open spec fn edges_by(&self, l: LinksV) -> bool {
        forall|k: int|
            0 <= k < self.ghost_slot_table().edges().len() ==> (
            #[trigger] self.ghost_slot_table().edges()[k]).1 == followed(
                l,
                EdgeId(self.ghost_slot_table().edges()[k].0 as nat),
            )
    }

    /// Room for `depth` records of at most `requests` batched requests and for `request_slots`
    /// requests. `edges`: the graph's parent edges, each with whom a step follows on it
    /// ([`follows`]), and `links` the step rule's. `cells`: how many cells a page has.
    /// `token_limits`: how many tokens there are, and how long a request's text is at most. `None`:
    /// there is room for no record, a page has no cell or more than 16 bits count, the request
    /// slots cannot serve the rule ([`form_of`]), or `edges` does not have each edge that the
    /// rule's steps follow exactly once.
    pub fn new(
        depth: usize,
        requests: usize,
        request_slots: u16,
        edges: Vec<(u64, EdgeStep)>,
        links: &Links,
        cells: u32,
        token_limits: (u32, usize),
    ) -> (s: Option<Self>)
        ensures
            s matches Some(s) ==> s.there() && s.ghost_slot_table().edges() == edges@,
    {
        if depth == 0 || depth >= usize::MAX / 2 - 1 || cells == 0 || cells > u16::MAX as u32 {
            return None;
        }
        let form = form_of(links)?;
        if form.apart && !has_prompt(edges.as_slice()) {
            return None;
        }
        if times(edges.as_slice(), links.across) != 1 || times(edges.as_slice(), links.input_edge)
            != 1 {
            return None;
        }
        Some(
            ServedActiveRequests {
                of: Some(
                    Box::new(
                        ActiveRequestTable::new(
                            depth,
                            requests,
                            request_slots,
                            StepEdges { edges, page: cells, form },
                            token_limits,
                        ),
                    ),
                ),
            },
        )
    }

    /// Takes the request slots out.
    fn out(&mut self) -> (s: Option<Box<ActiveRequestTable<W>>>)
        ensures
            s == old(self).of && final(self).of is None,
            s matches Some(s) ==> s.inv(),
    {
        proof {
            use_type_invariant(&*self);
        }
        let mut s = None;
        core::mem::swap(&mut s, &mut self.of);
        s
    }

    /// Puts the request slots back.
    fn put(&mut self, s: Box<ActiveRequestTable<W>>)
        requires
            s.inv(),
        ensures
            final(self).of == Some(s),
    {
        self.of = Some(s);
    }

    /// Since `was` no request left its request slot and none came free; those that a copy holds are
    /// still held.
    pub closed spec fn slots_unchanged_since(&self, was: &Self) -> bool {
        self.there() == was.there() && (self.there() ==> self.ghost_slot_table().request_slot_table
            == was.ghost_slot_table().request_slot_table && self.ghost_slot_table().held
            == was.ghost_slot_table().held)
    }
}

/// **A free request slot has no batched request in flight**: the next request there meets nothing
/// of the last one.
proof fn lemma_free_request_slot_runs_nothing<W>(x: ActiveRequestTable<W>, i: int)
    requires
        x.inv() && 0 <= i < x.request_slot_table.free().len(),
    ensures
        forall|k: int|
            0 <= k < x.flights.records_in_flight() ==> !has_batched_request(
                (#[trigger] x.flights.flight(k)).requests@,
                x.request_slot_table.free()[i] as int,
            ),
{
    x.request_slot_table.lemma_order();
    assert(x.flights.last(x.request_slot_table.free()[i] as int) < x.flights.oldest());
    x.flights.lemma_over(x.request_slot_table.free()[i] as int);
}

/// `asked` are the batched requests that the request slots ask for, with `takes` steps each
/// (`asked_of`).
pub closed spec fn batched_requests_asked<W>(
    a: ServedActiveRequests<W>,
    takes: Seq<u32>,
    asked: Seq<NamedBatchedRequest>,
) -> bool {
    asked_of(
        a.ghost_slot_table().active_requests@,
        a.ghost_slot_table().request_slot_table,
        takes,
        a.ghost_slot_table().shape,
        asked,
    )
}

/// **What asking for a record did** (`CheckedExecution::submit_batch`), from session `a` to `b`, by
/// the request slots `s`; `r` is the answer.
#[verifier::opaque]
pub open spec fn submit_batch_ensures<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    a: ExecutionState<'a, P, L, R, F, B, K, W>,
    b: ExecutionState<'a, P, L, R, F, B, K, W>,
    s: ServedActiveRequests<W>,
    plan: u32,
    takes: Seq<u32>,
    r: Result<InvocationId, BatchRefusal>,
) -> bool {
    match r {
        Ok(record) => s.there() && exists|
            mid: ExecutionState<'a, P, L, R, F, B, K, W>,
            asked: Seq<NamedBatchedRequest>,
            x: SentInvocation,
        | #[trigger]
            mid.submit_plan_right(&a, plan, asked, Ok(x)) && steps_let_go(mid, b) && record
                == x.invocation && batched_requests_asked(s, takes, asked),
        Err(BatchRefusal::Gone) => !s.there() && b == a,
        Err(BatchRefusal::Row(SubmitRefusal::Engine(e))) => s.there() && exists|
            asked: Seq<NamedBatchedRequest>,
        | #[trigger]
            b.submit_plan_right(&a, plan, asked, Err(e)) && batched_requests_asked(s, takes, asked),
        Err(BatchRefusal::Row(_)) => s.there() && nothing_new(a, b),
    }
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
> CheckedExecution<'a, P, L, R, F, B, K, W> {
    /// **A request that was let in takes a request slot**
    /// (`ActiveRequestTable::try_admit_request`): `root` is its root, from which the session has
    /// whose it is, its tokens and how many it may come to; `room`: the tokens that its client can
    /// take. `None`: no request slot is free, or there is no such request any more. A request whose
    /// steps are rounds gets none either if it has a round in flight or was told one, in this run
    /// or an earlier one: it would begin again.
    pub fn try_admit_request(
        &self,
        active_requests: &mut ServedActiveRequests<W>,
        root: StepName,
        room: u32,
    ) -> (s: Option<u16>)
        ensures
            final(active_requests).there() == old(active_requests).there(),
            // As many outputs as the request has places after its prompt, and one more where the
            // prompt's last step gives one.
            s matches Some(s) ==> exists|places: u64|
                self.execution_state().max_tokens_of_request_ensures(root, Some(places))
                    && final(active_requests).ghost_slot_table().left(s as int)
                    == #[trigger] outputs_for(
                    places,
                    final(active_requests).ghost_slot_table().prompt(s as int),
                    R::links(self.execution_state().startup().step_rule().words()).input_first,
                ),
            // A round takes no token in, so a request whose client has an output of it cannot go on
            // in another slot: it would begin again.
            !R::links(self.execution_state().startup().step_rule().words()).fed && (
            self.execution_state().has_output(root) || (self.execution_state().step(
                root,
            ) matches Some(f) && f.delivered.len() > 0)) ==> s is None,
    {
        proof {
            use_type_invariant(self);
        }
        let who = self.state.request_of(root)?;
        let places = self.state.max_places(root)?;
        let t = self.state.token_of(root)?;
        proof {
            self.state.lemma_engine_inv();
            self.state.lemma_step_of(root, t);
        }
        if self.state.handle.step_input_form().width != 4 {
            return None;
        }
        let links = self.state.path.startup_ref().links();
        if !links.fed && (self.state.handle.delivered_tokens(&t).is_some()
            || self.state.has_an_output(root, &t)) {
            return None;
        }
        let mut prompt = token_ids_in(self.state.handle.input_token_ids(&t)?);
        let asked = prompt.len();
        // A later run of a text takes in, after the prompt, what was delivered to its client
        // before.
        if let Some(delivered) = self.state.handle.delivered_tokens(&t) {
            let mut client_tokens = token_ids_in(delivered);
            prompt.append(&mut client_tokens);
        }
        let len = prompt.len();
        if len >= u32::MAX as usize || asked > len {
            return None;
        }
        let most = outputs_of(places, len as u32, links.input_first);
        let active_request = ActiveRequest {
            who,
            root,
            own_prompt_len: asked as u32,
            step: root,
            own: false,
            input: root,
            input_own: false,
            last_token: None,
            unread: Vec::new(),
            text_lost: false,
            room,
            proposed_tokens: Vec::new(),
            open: Vec::new(),
            upcoming: UpcomingBatchedRequest::blank(),
        };
        let s = active_requests.admit(active_request, &mut prompt, most, 0);
        proof {
            if s is Some {
                let (x, l) = (
                    s->0 as int,
                    R::links(self.execution_state().startup().step_rule().words()),
                );
                assert(l == links@ && l.input_first == links.input_first);
                assert(self.execution_state().max_tokens_of_request_ensures(root, Some(places)));
                assert(active_requests.ghost_slot_table().prompt(x) == len as int
                    && len as u32 as int == len as int);
                assert(active_requests.ghost_slot_table().left(x) == outputs_for(
                    places,
                    active_requests.ghost_slot_table().prompt(x),
                    l.input_first,
                ));
            }
        }
        s
    }

    /// Sends the record of the request slots `s`. `early`: what was looked up of its batched
    /// requests before their tokens came, and `look` when that was.
    #[allow(clippy::type_complexity, reason = "for the proof: the session and the rows when they were looked up")]
    fn steps_go(
        self,
        s: &mut ActiveRequestTable<W>,
        of: (u32, &[u32]),
        early: Option<Early<L>>,
        Ghost(look): Ghost<(ExecutionState<'a, P, L, R, F, B, K, W>, Seq<NamedBatchedRequest>)>,
    ) -> (o: (Self, Result<InvocationId, SubmitRefusal>))
        requires
            old(s).inv(),
            early matches Some(e) ==> look.0.holds() && look.0.early_right(
                look.1,
                old(s).room.on@,
                e,
            ) && waited(look.0, self.execution_state()) && no_request_slot_twice(old(s).room.on@)
                && batched_requests_stand(
                old(s).active_requests@,
                old(s).request_slot_table,
                of.1@,
                old(s).shape,
                look.1,
                e.fed@,
            ) && on_stand(old(s).request_slot_table.order(), of.1@, old(s).room.on@),
        ensures
            final(s).inv() && final(s).returned_requests() == old(s).returned_requests()
                && final(s).read == old(s).read,
            Gate::same_server(&o.0.gate(), &self.gate()),
            o.0.execution_state().grew(&self.execution_state()) && o.0.execution_state().submitted()
                == self.execution_state().submitted(),
            o.0.execution_state().history() == self.execution_state().history(),
            // A record that was read and not delivered has a place of its own in the ring, and no
            // other record gets it.
            o.1 is Ok ==> old(s).records_in_flight() < old(s).depth + if old(s).read {
                1int
            } else {
                0
            },
            match o.1 {
                Ok(record) => exists|
                    mid: ExecutionState<'a, P, L, R, F, B, K, W>,
                    asked: Seq<NamedBatchedRequest>,
                    x: SentInvocation,
                | #[trigger]
                    mid.submit_plan_right(&self.execution_state(), of.0, asked, Ok(x))
                        && steps_let_go(mid, o.0.execution_state()) && record == x.invocation
                        && asked_of(
                        old(s).active_requests@,
                        old(s).request_slot_table,
                        of.1@,
                        old(s).shape,
                        asked,
                    ),
                Err(SubmitRefusal::Engine(e)) => exists|asked: Seq<NamedBatchedRequest>| #[trigger]
                    o.0.execution_state().submit_plan_right(
                        &self.execution_state(),
                        of.0,
                        asked,
                        Err(e),
                    ) && asked_of(
                        old(s).active_requests@,
                        old(s).request_slot_table,
                        of.1@,
                        old(s).shape,
                        asked,
                    ),
                Err(_) => nothing_new(self.execution_state(), o.0.execution_state()) && (
                early is None ==> o.0.execution_state() == self.execution_state()),
            },
    {
        proof {
            use_type_invariant(&self);
            reveal(ExecutionState::submit_plan_right);
            lemma_grew_same(self.execution_state());
            reveal(Gate::same_server);
            s.lemma_can_go();
            look.0.lemma_early_block_on_side(self.execution_state(), look.1, s.room.on@, early);
        }
        let ghost was = *s;
        // The place of a record that was read is not counted for others. With proposed tokens
        // nothing is submitted between the reading and the delivery.
        let others = s.unread_record_count();
        if others >= s.depth || s.read && self.adds_several_steps() {
            proof {
                reveal(nothing_new);
            }
            return (self.gives_back(early), Err(SubmitRefusal::Full));
        }
        // Batched requests that were looked up before their tokens were there go on from the host's
        // tokens.

        s.room.flies = others > 0 && early.is_none();
        let (owner, r) = {
            let ActiveRequestTable {
                request_slot_table: lines,
                active_requests: active,
                flights: ring,
                room: space,
                shape: form,
                ..
            } = &mut *s;
            self.go((of.0, of.1, form), lines, active, ring, space, (early, Ghost(look)))
        };
        proof {
            assert forall|x: int| in_order(s.order(), x) == among(s.order(), x) by {}
            assert(s.inv()) by {
                was.lemma_after_go(*s);
            }
        }
        // If the record did not go, there is nothing new: the lists are those of the last record,
        // which the request slots had.
        if r.is_ok() {
            s.ends_wait();
        }
        (owner, r)
    }

    /// **A record goes**: batched request `p` makes `takes[p]` steps (`CheckedExecution::go`).
    pub fn submit_batch(
        self,
        active_requests: &mut ServedActiveRequests<W>,
        plan: u32,
        takes: &[u32],
    ) -> (o: (Self, Result<InvocationId, BatchRefusal>))
        ensures
            Gate::same_server(&o.0.gate(), &self.gate()),
            o.0.execution_state().grew(&self.execution_state()) && o.0.execution_state().submitted()
                == self.execution_state().submitted(),
            // No client is given anything.
            o.0.execution_state().history() == self.execution_state().history(),
            final(active_requests).there() == old(active_requests).there(),
            match o.1 {
                Ok(record) => old(active_requests).there() && exists|
                    mid: ExecutionState<'a, P, L, R, F, B, K, W>,
                    asked: Seq<NamedBatchedRequest>,
                    x: SentInvocation,
                | #[trigger]
                    mid.submit_plan_right(&self.execution_state(), plan, asked, Ok(x))
                        && steps_let_go(mid, o.0.execution_state()) && record == x.invocation
                        && batched_requests_asked(*old(active_requests), takes@, asked),
                Err(BatchRefusal::Gone) => !old(active_requests).there() && o.0.execution_state()
                    == self.execution_state(),
                Err(BatchRefusal::Row(SubmitRefusal::Engine(e))) => old(active_requests).there()
                    && exists|asked: Seq<NamedBatchedRequest>| #[trigger]
                    o.0.execution_state().submit_plan_right(
                        &self.execution_state(),
                        plan,
                        asked,
                        Err(e),
                    ) && batched_requests_asked(*old(active_requests), takes@, asked),
                Err(BatchRefusal::Row(_)) => old(active_requests).there() && o.0.execution_state()
                    == self.execution_state(),
            },
            submit_batch_ensures(
                self.execution_state(),
                o.0.execution_state(),
                *old(active_requests),
                plan,
                takes@,
                o.1,
            ),
            old(active_requests).there()
                ==> final(active_requests).ghost_slot_table().returned_requests() == old(
                active_requests,
            ).ghost_slot_table().returned_requests()
                && final(active_requests).ghost_slot_table().has_read() == old(
                active_requests,
            ).ghost_slot_table().has_read(),
    {
        proof {
            use_type_invariant(&self);
            reveal(ExecutionState::submit_plan_right);
            reveal(submit_batch_ensures);
            lemma_grew_same(self.execution_state());
        }
        let Some(mut s) = active_requests.out() else {
            return (self, Err(BatchRefusal::Gone));
        };
        let ghost was = *s;
        proof {
            s.lemma_has_batched_request();
            lemma_no_more(s.order(), s.active_requests@.len());
        }
        let (owner, r) = self.steps_go(
            &mut s,
            (plan, takes),
            None,
            Ghost((self.execution_state(), Seq::empty())),
        );
        active_requests.put(s);
        match r {
            Ok(k) => (owner, Ok(k)),
            Err(no) => (owner, Err(BatchRefusal::Row(no))),
        }
    }
}

} // verus!
#[cfg(test)]
mod withdrawn_tests;

#[cfg(test)]
mod held_by_copies_tests;
