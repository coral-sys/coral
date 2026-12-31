//! **What a step tells its clients, let out in one call.**
//!
//! The step's thread has the [`Outgoing`], each client an [`Inbox`]. An item that was pushed waits
//! in the outgoing list of its request, which only the step's thread uses: a push takes no lock and
//! is never refused. [`Outgoing::release_all_pending`] makes a token of each waiting item, for all
//! requests, and shows the tokens to the clients. At the same time it reads which clients left and
//! how much room each has. A client takes all that lies there by swapping two lists, and then reads
//! its own.
//!
//! **Nobody waits for a client.** Each request has a small lock of its own ([`TryLock`]), and the
//! step's thread only tries it. If the system put a client to sleep while it held the lock, that
//! client's own items wait until the next call, and no other client and no step is held up.
//! `release_all_pending` says whether that happened: a thread that is about to sleep calls it again
//! first.
//!
//! **What is proved.** A client gets a prefix of what was pushed for its request, in order, each
//! token made by the owner of the gate ([`LetsOut`]). No token is lost or shown twice. A client's
//! list never holds more than its bound and the last item. **What is not proved, only tested:**
//! that a client is woken, that it hears of a token soon, and what `left` says.
//!
//! During a step nothing here asks the heap: each list gets its full size when its request starts.
#![allow(
    clippy::len_zero,
    reason = "Verus has no specification for a queue's is_empty"
)]
#[cfg(verus_keep_ghost)]
use super::{
    as_map, carry, covers, kept_of, lemma_as_map_push, lemma_kept_next, lemma_read_prefix,
    lemma_reads_prefix,
};
use super::{EndsReading, ReaderState, LetsOut, OfBook, OneEach, QueuedItem, TokenOwner};
use coral_collections::try_lock::TryLock;
use coral_spec::serving::request::ReqId;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use vstd::prelude::*;
use vstd::resource::ghost_var::{GhostVar, GhostVarAuth};
use vstd::resource::map::{GhostMapAuth, GhostPersistentSubmap, GhostPointsTo};
use vstd::resource::Loc;
use vstd::rwlock::RwLockPredicate;

verus! {

/// How many times the step's thread tries for a list that its client holds, before it goes on
/// without it. A client holds it only for a swap; one that holds it longer was put to sleep.
pub const MAX_LOCK_TRIES: u32 = 100;

/// **Takes the wakers** of the clients that got something. It promises nothing: that a client is
/// woken is tested.
pub trait WakerSink<W> {
    /// The client of `w` got something.
    fn wake(&mut self, w: W);
}

/// The wakers of a whole step, one after the other.
impl<W> WakerSink<W> for Vec<W> {
    fn wake(&mut self, w: W) {
        self.push(w);
    }
}

/// The waker of one request, which has one client: there is no list, so nothing asks the heap.
impl<W> WakerSink<W> for Option<W> {
    fn wake(&mut self, w: W) {
        *self = Some(w);
    }
}

/// **Gives what [`LetsOut`] needs for each request** of a step.
pub trait Shows<C> {
    /// What it shows for request `q`.
    spec fn each(&self, q: ReqId) -> C;

    /// `each`, executable.
    fn show(&self, q: &ReqId) -> (c: C)
        ensures
            c == self.each(*q),
    ;
}

/// **[`LetsOut`] for several requests at once.**
pub trait LetsOutAll<T, U: QueuedItem<T>, C>: LetsOut<T, U, C> {
    /// It is `old`, except for what the readers of the requests `who` were given since.
    spec fn only_those(&self, old: &Self, who: spec_fn(ReqId) -> bool) -> bool;

    /// Changing nothing changes nothing for any reader.
    proof fn lemma_those_same(&self, who: spec_fn(ReqId) -> bool)
        ensures
            self.only_those(self, who),
    ;

    /// A change for one more of the requests `who` keeps `only_those`.
    proof fn lemma_those_next(a: &Self, b: &Self, first: &Self, who: spec_fn(ReqId) -> bool, c: C)
        requires
            b.only_those(first, who) && a.only(b, c) && who(b.of(c).req),
        ensures
            a.only_those(first, who),
    ;

    /// What it gave one reader changes nothing for the reader of another request.
    proof fn lemma_another(a: &Self, b: &Self, c: C, d: C, given: Seq<T>, sent: Seq<T>)
        requires
            a.only(b, c) && b.of(c).req != b.of(d).req,
            b.gave(d, given) && b.may(d, sent),
        ensures
            a.of(d) == b.of(d) && a.gave(d, given) && a.may(d, sent),
    ;
}

/// What a client and the step's thread share: the tokens that were let out and not taken so far.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost halves, erased by plain cargo"))]
struct Shown<T, U, W> {
    /// Oldest first. **For a client that left it is empty and has no memory**: the lock never drops
    /// what it holds, and it is not known which of its two ends goes last. So the client takes the
    /// list as it leaves ([`Inbox::leave`]), and nothing is put there after that ([`out_one`]).
    words: VecDeque<U>,
    /// How the client left.
    reader_state: ReaderState,
    /// The waker that the client parked.
    waiting: Option<W>,
    shown: Tracked<GhostVar<Seq<T>>>,
    fetched: Tracked<GhostVar<Seq<T>>>,
    freed: Tracked<GhostVar<nat>>,
    /// The book entries of all that was let out.
    marks: Tracked<GhostPersistentSubmap<nat, T>>,
}

/// The invariant of one client's lock: the names of its ghosts, whose tokens it gives, and its
/// bound.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost struct, whose fields plain cargo does not see read"))]
ghost struct ShownInv {
    /// What was let out.
    shown: Loc,
    /// What its client took from it.
    fetched_items_id: Loc,
    /// The lower bound that the step knows on how much the client took.
    freed_count_id: Loc,
    /// The request's book.
    book_id: Loc,
    /// Whose tokens it gives.
    of: TokenOwner,
    /// The most tokens it holds before the last one.
    cap: usize,
}

/// The shared list is in order.
#[verifier::opaque]
closed spec fn shown_ok<T, U: QueuedItem<T>, W>(n: ShownInv, s: Shown<T, U, W>) -> bool {
    let (o, q) = (s.shown@@, s.fetched@@);
    &&& s.shown@.id() == n.shown && s.fetched@.id() == n.fetched_items_id && s.freed@.id()
        == n.freed_count_id && s.marks@.id() == n.book_id
    &&& q.len() <= o.len() && q == o.take(q.len() as int)
    &&& if s.reader_state is StillReading {
        carry(s.words@, n.of, q.len(), o.skip(q.len() as int))
    } else {
        s.words@.len() == 0
    }
    &&& s.marks@@ == as_map(o)
    &&& s.freed@@ <= q.len()
    &&& s.words@.len() <= n.cap + 1
}

impl<T, U: QueuedItem<T>, W> RwLockPredicate<Shown<T, U, W>> for ShownInv {
    closed spec fn inv(self, s: Shown<T, U, W>) -> bool {
        shown_ok(self, s)
    }
}

/// The step's side of one request.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost halves, erased by plain cargo"))]
struct Side<T, U: QueuedItem<T>, W> {
    lock: Arc<TryLock<Shown<T, U, W>, ShownInv>>,
    mine: Mine<T>,
}

/// The part of a request's state that only the step's thread uses.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost halves, erased by plain cargo"))]
struct Mine<T> {
    /// The request.
    q: ReqId,
    /// Its last item was pushed.
    last_pushed: bool,
    /// How its client left, as of the last look.
    reader_state: ReaderState,
    /// How many items it may still push.
    room: usize,
    /// What was pushed and not let out.
    pending: VecDeque<T>,
    shown: Tracked<GhostVarAuth<Seq<T>>>,
    freed: Tracked<GhostVarAuth<nat>>,
    /// What was let out. The owner of the gate has the other half ([`ReleasedItemsOf`]).
    released: Tracked<GhostVarAuth<Seq<T>>>,
    /// The book entries of all that was pushed.
    marks: Tracked<GhostPersistentSubmap<nat, T>>,
}

/// A side is in order, with the bound `cap`.
closed spec fn side_ok<T, U: QueuedItem<T>, W>(d: Side<T, U, W>, cap: usize) -> bool {
    mine_ok(d.lock.pred(), d.mine, cap)
}

/// The step's part is in order and agrees with the invariant `n` of the lock.
#[verifier::opaque]
closed spec fn mine_ok<T>(n: ShownInv, d: Mine<T>, cap: usize) -> bool {
    &&& d.shown@.id() == n.shown && d.freed@.id() == n.freed_count_id && d.marks@.id() == n.book_id
        && n.cap == cap
    &&& d.released@@ == d.shown@@
    &&& n.of.req == d.q
    &&& d.marks@@ == as_map(d.shown@@ + d.pending@)
    &&& d.freed@@ <= d.shown@@.len()
    &&& d.shown@@.len() - d.freed@@ + d.pending@.len() + d.room <= cap + (if d.last_pushed {
        1int
    } else {
        0
    })
}

/// **One request's place**, as the step knows it.
pub ghost struct GhostOutputQueue<T> {
    /// Whose tokens it gives.
    pub owner: TokenOwner,
    /// The request's book.
    pub book_id: Loc,
    /// The name of the request's released items, which the owner of the gate holds.
    pub released_items_id: Loc,
    /// What was let out, in order.
    pub shown: Seq<T>,
    /// What was pushed and not let out, in order. No client sees any of it.
    pub pending: Seq<T>,
    /// Its last item was pushed.
    pub last_pushed: bool,
    /// How many items may still be pushed before the last.
    pub room: nat,
}

/// What a side says of its place.
closed spec fn ghost_output_queue<T, U: QueuedItem<T>, W>(d: Side<T, U, W>) -> GhostOutputQueue<T> {
    ghost_output_queue_of_parts(d.lock.pred(), d.mine)
}

/// The same place, from the invariant of the lock and the step's part.
closed spec fn ghost_output_queue_of_parts<T>(n: ShownInv, d: Mine<T>) -> GhostOutputQueue<T> {
    GhostOutputQueue {
        owner: n.of,
        book_id: n.book_id,
        released_items_id: d.released@.id(),
        shown: d.shown@@,
        pending: d.pending@,
        last_pushed: d.last_pushed,
        room: d.room as nat,
    }
}

/// Its request can still be told something.
// verus-lint: allow(no-new-open-spec): one line, which every statement about places reads
pub open spec fn active<T>(p: GhostOutputQueue<T>) -> bool {
    !p.last_pushed || p.pending.len() > 0
}

/// The places in use are of different requests.
#[verifier::opaque]
pub open spec fn queues_of_distinct_requests<T>(v: Seq<GhostOutputQueue<T>>) -> bool {
    forall|i: int, j: int|
        #![trigger v[i], v[j]]
        0 <= i < v.len() && 0 <= j < v.len() && i != j && active(v[i]) && active(v[j])
            ==> v[i].owner.req != v[j].owner.req
}

/// All that waited was let out, and nothing else changed but the room. The room did not shrink if
/// the last item was not pushed.
// verus-lint: allow(no-new-open-spec): what a letting out promises of a place; its callers read each part
pub open spec fn shown_all<T>(a: GhostOutputQueue<T>, b: GhostOutputQueue<T>) -> bool {
    &&& b.owner == a.owner && b.book_id == a.book_id && b.released_items_id == a.released_items_id
        && b.last_pushed == a.last_pushed
    &&& b.shown == a.shown + a.pending && b.pending == Seq::<T>::empty()
    &&& !a.last_pushed ==> b.room >= a.room
}

/// **A request's released items**: what was let out for it, for the owner of the gate. It changes
/// only when both halves are at hand, which is only in [`Outgoing::release_all_pending`].
pub type ReleasedItemsOf<T> = GhostVar<Seq<T>>;

/// **The books of the requests**, which hold all that was ever pushed for each, and their contents.
pub type Books<'a, T> = (Tracked<&'a Map<ReqId, GhostMapAuth<nat, T>>>, Ghost<Map<ReqId, Seq<T>>>);

/// **What a new request gets**: its place, what its client reads from, and its released items.
pub type GivenPlace<T, U, W, N> = (usize, Inbox<T, U, W, N>, Tracked<ReleasedItemsOf<T>>);

/// Place `i` is one of those to let out: the one that `only` names, or any if it names none.
// verus-lint: allow(no-new-open-spec): one line, which the promise of let_out is written in
pub open spec fn picked(only: Option<usize>, i: int) -> bool {
    only matches Some(k) ==> k == i
}

/// The requests that have a waiting item in a picked place.
#[verifier::opaque]
pub open spec fn requests_with_pending<T>(
    v: Seq<GhostOutputQueue<T>>,
    only: Option<usize>,
) -> spec_fn(ReqId) -> bool {
    |q: ReqId|
        exists|i: int|
            0 <= i < v.len() && picked(only, i) && (#[trigger] v[i]).pending.len() > 0
                && v[i].owner.req == q
}

/// Only the released items of the requests `who` may have changed. Those of all others are as they
/// were, and each keeps its name.
#[verifier::opaque]
pub open spec fn released_items_changed_only_for<T>(
    old: Map<ReqId, ReleasedItemsOf<T>>,
    new: Map<ReqId, ReleasedItemsOf<T>>,
    who: spec_fn(ReqId) -> bool,
) -> bool {
    &&& new.dom() == old.dom()
    &&& forall|q: ReqId| #[trigger]
        new.contains_key(q) ==> new[q].id() == old[q].id() && (!who(q) ==> new[q] == old[q])
}

/// Writing the released items of one more request of `who` keeps `released_items_changed_only_for`.
proof fn lemma_released_items_changed_only_for<T>(
    a: Map<ReqId, ReleasedItemsOf<T>>,
    b: Map<ReqId, ReleasedItemsOf<T>>,
    c: Map<ReqId, ReleasedItemsOf<T>>,
    who: spec_fn(ReqId) -> bool,
    q: ReqId,
)
    requires
        released_items_changed_only_for(a, b, who) && who(q) && b.contains_key(q) && c == b.insert(
            q,
            c[q],
        ) && c[q].id() == b[q].id(),
    ensures
        released_items_changed_only_for(a, c, who),
{
    reveal(released_items_changed_only_for);
    assert(c.dom() =~= b.dom());
    assert forall|k: ReqId| #[trigger] c.contains_key(k) implies c[k].id() == a[k].id() && (!who(k)
        ==> c[k] == a[k]) by {
        assert(b.contains_key(k));
    }
}

/// The map has the released items of `p`'s request.
// verus-lint: allow(no-new-open-spec): one line, which the needs of let_out are written in
pub open spec fn has_released_items<T>(
    released_by_request: Map<ReqId, ReleasedItemsOf<T>>,
    p: GhostOutputQueue<T>,
) -> bool {
    released_by_request.contains_key(p.owner.req) && released_by_request[p.owner.req].id()
        == p.released_items_id
}

/// `books` has the book of the request of `p`, with all that was sent to it, `sents`.
// verus-lint: allow(no-new-open-spec): one line, which the needs of let_out are written in
pub open spec fn booked<T>(
    books: Map<ReqId, GhostMapAuth<nat, T>>,
    sents: Map<ReqId, Seq<T>>,
    p: GhostOutputQueue<T>,
) -> bool {
    books.contains_key(p.owner.req) && sents.contains_key(p.owner.req) && books[p.owner.req].id()
        == p.book_id && books[p.owner.req]@ == as_map(sents[p.owner.req])
}

/// `by` may give the client of `p` all that was sent to it, and so far gave it `given`.
// verus-lint: allow(no-new-open-spec): what the gate's owner has to show for a place, and what it gets back
pub open spec fn release_allowed<T, U: QueuedItem<T>, C, G: LetsOutAll<T, U, C>, S: Shows<C>>(
    by: G,
    show: S,
    sents: Map<ReqId, Seq<T>>,
    p: GhostOutputQueue<T>,
    given: Seq<T>,
) -> bool {
    let c = show.each(p.owner.req);
    by.of(c) == p.owner && by.gave(c, given) && by.may(c, sents[p.owner.req])
}

/// What became of place `a`, now `b`, whose request had the released items `was` and now has `now`:
/// all that waited was let out, or the client was using its list and nothing changed.
// verus-lint: allow(no-new-open-spec): what a letting out promises of a place; its callers read both cases
pub open spec fn released_or_unchanged<T>(
    a: GhostOutputQueue<T>,
    b: GhostOutputQueue<T>,
    was: ReleasedItemsOf<T>,
    now: ReleasedItemsOf<T>,
) -> bool {
    ||| b == a && now == was
    ||| shown_all(a, b) && was@ == a.shown && now@ == a.shown + a.pending
}

/// What `release_all_pending` did to a place. A place that was not picked is unchanged. In a picked
/// place the client was only looked at (or its list was in use and nothing changed), or all that
/// waited is shown.
// verus-lint: allow(no-new-open-spec): what a letting out promises of a place; its callers read each case
pub open spec fn kept_or_shown<T>(
    a: GhostOutputQueue<T>,
    b: GhostOutputQueue<T>,
    picked: bool,
) -> bool {
    b == a || picked && (only_room_changed(a, b) && a.pending.len() == 0 || shown_all(a, b))
}

/// The end of the step's thread: what waits for each client, and what the thread knows of each.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost halves, erased by plain cargo"))]
pub struct Outgoing<T, U: QueuedItem<T>, W> {
    sides: Vec<Side<T, U, W>>,
    /// The bound of each list.
    cap: usize,
    /// How often a client was using its list when this end tried for it. A number to read; nothing
    /// depends on it.
    lock_misses: AtomicU64,
}

/// After the tokens of place `i` are made, the gate is as before for every other place, and the map
/// still has the released items of each.
proof fn lemma_others_stand<T, U: QueuedItem<T>, C, G: LetsOutAll<T, U, C>, S: Shows<C>>(
    now: (&G, Map<ReqId, ReleasedItemsOf<T>>),
    was: (&G, Map<ReqId, ReleasedItemsOf<T>>),
    show: &S,
    sents: Map<ReqId, Seq<T>>,
    v: Seq<GhostOutputQueue<T>>,
    i: int,
    c: C,
)
    requires
        0 <= i < v.len() && queues_of_distinct_requests(v) && active(v[i]) && now.0.only(was.0, c)
            && was.0.of(c) == v[i].owner,
        now.1 == was.1.insert(v[i].owner.req, now.1[v[i].owner.req]),
    ensures
        forall|j: int|
            #![trigger v[j]]
            0 <= j < v.len() && j != i && v[j].pending.len() > 0 && has_released_items(was.1, v[j])
                && release_allowed(*was.0, *show, sents, v[j], was.1[v[j].owner.req]@)
                ==> has_released_items(now.1, v[j]) && now.1[v[j].owner.req]
                == was.1[v[j].owner.req] && release_allowed(
                *now.0,
                *show,
                sents,
                v[j],
                now.1[v[j].owner.req]@,
            ),
{
    reveal(queues_of_distinct_requests);
    assert forall|j: int|
        #![trigger v[j]]
        0 <= j < v.len() && j != i && v[j].pending.len() > 0 && has_released_items(was.1, v[j])
            && release_allowed(
            *was.0,
            *show,
            sents,
            v[j],
            was.1[v[j].owner.req]@,
        ) implies has_released_items(now.1, v[j]) && now.1[v[j].owner.req] == was.1[v[j].owner.req]
        && release_allowed(*now.0, *show, sents, v[j], now.1[v[j].owner.req]@) by {
        assert(active(v[j]) && active(v[i]));
        G::lemma_another(
            now.0,
            was.0,
            c,
            show.each(v[j].owner.req),
            was.1[v[j].owner.req]@,
            sents[v[j].owner.req],
        );
    }
}

/// **Lets out all that waits for one place.** Returns the waker that its client parked.
fn out_one<T, U: QueuedItem<T>, W, C, G: LetsOut<T, U, C>>(
    n: Ghost<(ShownInv, usize)>,
    d: &mut Mine<T>,
    s: &mut Shown<T, U, W>,
    by: &mut G,
    c: &C,
    said: (Tracked<&GhostMapAuth<nat, T>>, Ghost<Seq<T>>),
    released_items: Tracked<ReleasedItemsOf<T>>,
) -> (r: (Option<W>, Tracked<ReleasedItemsOf<T>>))
    requires
        mine_ok(n@.0, *old(d), n@.1) && shown_ok(n@.0, *old(s)) && released_items@.id() == old(
            d,
        ).released@.id(),
        said.0@.id() == n@.0.book_id && said.0@@ == as_map(said.1@),
        old(by).of(*c) == n@.0.of && old(by).gave(*c, released_items@@) && old(by).may(*c, said.1@),
    ensures
        released_items@@ == old(d).shown@@ && r.1@.id() == released_items@.id() && r.1@@
            == final(d).shown@@,
        mine_ok(n@.0, *final(d), n@.1) && shown_ok(n@.0, *final(s)),
        final(d).released@.id() == old(d).released@.id() && final(d).last_pushed == old(
            d,
        ).last_pushed && final(d).room == old(d).room,
        final(d).shown@@ == old(d).shown@@ + old(d).pending@ && final(d).pending@ == Seq::<
            T,
        >::empty(),
        final(by).only(old(by), *c) && final(by).of(*c) == old(by).of(*c) && final(by).gave(
            *c,
            final(d).shown@@,
        ) && final(by).may(*c, said.1@),
{
    let ghost first = *by;
    let ghost n = n@.0;
    let ghost sent = said.1@;
    let ghost all = d.shown@@ + d.pending@;
    let ghost start = d.shown@@;
    let ghost q = s.fetched@@;
    let tracked mut released_items = released_items.get();
    // The tokens for a client that left are dropped here.
    let live = matches!(s.reader_state, ReaderState::StillReading);
    proof {
        reveal(mine_ok);
        reveal(shown_ok);
        d.released.borrow().agree(&released_items);
        by.lemma_only_same(*c);
        d.shown.borrow().agree(s.shown.borrow());
        d.freed.borrow().agree(s.freed.borrow());
        d.marks.borrow().agree(said.0.get());
        assert(all =~= all.take(all.len() as int));
        lemma_reads_prefix(all, all);
        lemma_read_prefix(d.marks@@, all, sent);
    }
    while let Some(x) = d.pending.pop_front()
        invariant
            d.last_pushed == old(d).last_pushed && d.room == old(d).room && d.q == old(d).q,
            d.shown@.id() == n.shown && s.shown@.id() == n.shown && d.shown@@ == s.shown@@,
            d.freed@ == old(d).freed@ && s.freed@ == old(s).freed@ && d.marks@ == old(d).marks@
                && d.released@ == old(d).released@,
            s.fetched@ == old(s).fetched@ && s.marks@.id() == n.book_id && q == s.fetched@@,
            d.shown@@ + d.pending@ == all && start.len() <= d.shown@@.len(),
            q.len() <= start.len() && start == all.take(start.len() as int),
            all.len() <= sent.len() && all == sent.take(all.len() as int) && sent == said.1@,
            live == (s.reader_state is StillReading) && s.reader_state == old(s).reader_state,
            live ==> carry(s.words@, n.of, q.len(), d.shown@@.skip(q.len() as int)),
            !live ==> s.words@.len() == 0,
            by.of(*c) == n.of && by.only(&first, *c) && by.gave(*c, d.shown@@) && by.may(*c, sent),
        ensures
            d.pending@.len() == 0,
        decreases d.pending@.len(),
    {
        let ghost o = d.shown@@;
        let ghost words0 = s.words@;
        proof {
            assert(x == all[o.len() as int]);
            assert(all[o.len() as int] == sent[o.len() as int]);
            assert(o =~= sent.take(o.len() as int)) by {
                assert forall|i: int| 0 <= i < o.len() implies o[i] == sent[i] by {
                    assert(all[i] == o[i]);
                }
            }
        }
        let u = by.open(x, c, Ghost(first), Ghost(o), said.1);
        let ghost u0 = u;
        if live {
            s.words.push_back(u);
        }
        proof {
            d.shown.borrow_mut().update(s.shown.borrow_mut(), o.push(x));
            assert(o.push(x) + d.pending@ =~= all);
            assert(o.push(x).skip(q.len() as int) =~= o.skip(q.len() as int).push(x));
            assert(live ==> s.words@ == words0.push(u0));
        }
    }
    proof {
        assert(d.shown@@ =~= all);
        assert(d.pending@ =~= Seq::<T>::empty());
        assert(d.shown@@ + d.pending@ =~= all);
        d.released.borrow_mut().update(&mut released_items, d.shown@@);
        let tracked k = d.marks.borrow().duplicate();
        s.marks = Tracked(k);
        assert(q =~= all.take(q.len() as int)) by {
            assert forall|i: int| 0 <= i < q.len() implies q[i] == all[i] by {
                assert(q[i] == start[i]);
            }
        }
    }
    (s.waiting.take(), Tracked(released_items))
}

/// **Reads the client's side**: how it left, and how much it took.
fn look_one<T, U: QueuedItem<T>, W>(
    n: Ghost<ShownInv>,
    d: &mut Mine<T>,
    s: &mut Shown<T, U, W>,
    cap: usize,
)
    requires
        mine_ok(n@, *old(d), cap) && shown_ok(n@, *old(s)),
    ensures
        mine_ok(n@, *final(d), cap) && shown_ok(n@, *final(s)) && only_room_changed(
            ghost_output_queue_of_parts(n@, *old(d)),
            ghost_output_queue_of_parts(n@, *final(d)),
        ),
{
    proof {
        reveal(mine_ok);
        reveal(shown_ok);
        d.shown.borrow().agree(s.shown.borrow());
        d.freed.borrow().agree(s.freed.borrow());
        d.freed.borrow_mut().update(s.freed.borrow_mut(), s.fetched@@.len());
    }
    d.reader_state = s.reader_state;
    if d.last_pushed {
        d.room = 0;
    } else if matches!(s.reader_state, ReaderState::StillReading) {
        d.room = cap - s.words.len() - d.pending.len();
    }
}

/// **Serves one place**: lets out all that waits for it, and looks at its client. `false`: the
/// client was using its list, and nothing changed.
fn serve_one<T, U: QueuedItem<T>, W, C, G: LetsOutAll<T, U, C>, S: Shows<C>>(
    d: &mut Side<T, U, W>,
    by: &mut G,
    show: &S,
    said: Books<'_, T>,
    released_by_request: &mut Tracked<Map<ReqId, ReleasedItemsOf<T>>>,
    wake: &mut impl WakerSink<W>,
    cap: usize,
) -> (all: bool)
    requires
        side_ok(*old(d), cap) && old(d).mine.pending@.len() > 0,
        booked(*said.0@, said.1@, ghost_output_queue(*old(d))) && has_released_items(
            old(released_by_request)@,
            ghost_output_queue(*old(d)),
        ),
        release_allowed(
            *old(by),
            *show,
            said.1@,
            ghost_output_queue(*old(d)),
            old(released_by_request)@[ghost_output_queue(*old(d)).owner.req]@,
        ),
    ensures
        side_ok(*final(d), cap),
        ({
            let (a, b, q) = (
                ghost_output_queue(*old(d)),
                ghost_output_queue(*final(d)),
                ghost_output_queue(*old(d)).owner.req,
            );
            &&& released_or_unchanged(
                a,
                b,
                old(released_by_request)@[q],
                final(released_by_request)@[q],
            ) && (all ==> shown_all(a, b))
            &&& final(released_by_request)@ == old(released_by_request)@.insert(
                q,
                final(released_by_request)@[q],
            ) && final(released_by_request)@[q].id() == old(released_by_request)@[q].id()
            &&& final(by).only(old(by), show.each(q)) && old(by).of(show.each(q)) == a.owner
            &&& release_allowed(*final(by), *show, said.1@, a, final(released_by_request)@[q]@)
        }),
{
    proof {
        by.lemma_only_same(show.each(ghost_output_queue(*d).owner.req));
        assert(released_by_request@ =~= released_by_request@.insert(
            d.lock.pred().of.req,
            released_by_request@[d.lock.pred().of.req],
        ));
    }
    let Some((mut s, held)) = d.lock.take_within(MAX_LOCK_TRIES) else {
        return false;
    };
    let ghost r = d.mine.q;
    let ghost n = d.lock.pred();
    proof {
        reveal(mine_ok);
    }
    let c = show.show(&d.mine.q);
    let tracked book = said.0.get().tracked_borrow(r);
    let tracked released_items = released_by_request.borrow_mut().tracked_remove(r);
    let (w, back) = out_one(
        Ghost((n, cap)),
        &mut d.mine,
        &mut s,
        by,
        &c,
        (Tracked(book), Ghost(said.1@[r])),
        Tracked(released_items),
    );
    proof {
        released_by_request.borrow_mut().tracked_insert(r, back.get());
        assert(released_by_request@ =~= old(released_by_request)@.insert(
            r,
            released_by_request@[r],
        ));
    }
    look_one(Ghost(n), &mut d.mine, &mut s, cap);
    held.put(s);
    if let Some(w) = w {
        wake.wake(w);
    }
    true
}

/// **Keeps `x` back** for a place, with its book entry.
fn keep_one<T>(
    n: Ghost<ShownInv>,
    d: &mut Mine<T>,
    x: T,
    mark: Tracked<GhostPointsTo<nat, T>>,
    last: bool,
    cap: Ghost<usize>,
)
    requires
        mine_ok(n@, *old(d), cap@) && !old(d).last_pushed && (last || old(d).room >= 1),
        mark@.id() == n@.book_id && mark@.key() == old(d).shown@@.len() + old(d).pending@.len()
            && mark@.value() == x,
    ensures
        mine_ok(n@, *final(d), cap@) && final(d).released@ == old(d).released@
            && final(d).last_pushed == last,
        final(d).shown@@ == old(d).shown@@ && final(d).pending@ == old(d).pending@.push(x),
        final(d).room == (if last {
            0
        } else {
            old(d).room - 1
        }),
{
    let ghost all = d.shown@@ + d.pending@;
    let ghost x0 = x;
    proof {
        reveal(mine_ok);
    }
    d.pending.push_back(x);
    d.room = if last {
        0
    } else {
        d.room - 1
    };
    d.last_pushed = last;
    proof {
        lemma_as_map_push(all, x0);
        let tracked m = mark.get().persist();
        d.marks.borrow_mut().combine_points_to(m);
        assert(d.shown@@ + d.pending@ =~= all.push(x0));
    }
}

/// A look changed nothing but the room. The room did not shrink if the last item was not pushed.
// verus-lint: allow(no-new-open-spec): one line, a case of the one above
pub open spec fn only_room_changed<T>(a: GhostOutputQueue<T>, b: GhostOutputQueue<T>) -> bool {
    b == (GhostOutputQueue { room: b.room, ..a }) && (!a.last_pushed ==> b.room >= a.room)
}

/// If every place in use was in use before, for the same request, the places in use are still of
/// different requests.
proof fn lemma_apart_kept<T>(a: Seq<GhostOutputQueue<T>>, b: Seq<GhostOutputQueue<T>>)
    requires
        queues_of_distinct_requests(a) && a.len() == b.len(),
        forall|i: int|
            #![trigger b[i]]
            0 <= i < b.len() ==> b[i].owner == a[i].owner && (active(b[i]) ==> active(a[i])),
    ensures
        queues_of_distinct_requests(b),
{
    reveal(queues_of_distinct_requests);
    assert forall|i: int, j: int|
        #![trigger b[i], b[j]]
        0 <= i < b.len() && 0 <= j < b.len() && i != j && active(b[i]) && active(
            b[j],
        ) implies b[i].owner.req != b[j].owner.req by {
        assert(active(a[i]) && active(a[j]));
    }
}

/// Every side is in order.
closed spec fn sides_ok<T, U: QueuedItem<T>, W>(sides: Seq<Side<T, U, W>>, cap: usize) -> bool {
    forall|i: int| 0 <= i < sides.len() ==> side_ok(#[trigger] sides[i], cap)
}

/// One request's list, its two ends and its released items.
struct Opened<T, U: QueuedItem<T>, W> {
    side: Side<T, U, W>,
    /// The client's half: what it took.
    fetched: Tracked<GhostVarAuth<Seq<T>>>,
    known: Tracked<GhostPersistentSubmap<nat, T>>,
    /// The gate's half: what was let out.
    released_items: Tracked<ReleasedItemsOf<T>>,
}

/// Makes the list of request `q` over the book whose empty piece is `book`. The list is empty, with
/// room for `cap` tokens and the last one.
fn opened<T, U: QueuedItem<T>, W>(
    q: ReqId,
    cap: usize,
    book: Tracked<GhostPersistentSubmap<nat, T>>,
    of: Ghost<TokenOwner>,
) -> (o: Opened<T, U, W>)
    requires
        cap < usize::MAX && book@@ == Map::<nat, T>::empty() && of@.req == q,
    ensures
        side_ok(o.side, cap) && o.side.lock.pred().of == of@ && o.side.lock.pred().book_id
            == book@.id(),
        o.side.mine.shown@@ == Seq::<T>::empty() && o.side.mine.pending@ == Seq::<T>::empty()
            && !o.side.mine.last_pushed && o.side.mine.room == cap,
        o.fetched@.id() == o.side.lock.pred().fetched_items_id && o.fetched@@ == Seq::<T>::empty()
            && o.known@.id() == book@.id(),
        o.released_items@.id() == o.side.mine.released@.id() && o.released_items@@ == Seq::<
            T,
        >::empty(),
{
    let tracked (sa, sv) = GhostVarAuth::<Seq<T>>::new(Seq::empty());
    let tracked (ta, tv) = GhostVarAuth::<Seq<T>>::new(Seq::empty());
    let tracked (fa, fv) = GhostVarAuth::<nat>::new(0);
    let tracked (da, dv) = GhostVarAuth::<Seq<T>>::new(Seq::empty());
    let tracked marks = book.get();
    let tracked here = marks.duplicate();
    let tracked known = marks.duplicate();
    let ghost n = ShownInv {
        shown: sa.id(),
        fetched_items_id: ta.id(),
        freed_count_id: fa.id(),
        book_id: marks.id(),
        of: of@,
        cap,
    };
    let s = Shown {
        words: VecDeque::with_capacity(cap + 1),
        reader_state: ReaderState::StillReading,
        waiting: None,
        shown: Tracked(sv),
        fetched: Tracked(tv),
        freed: Tracked(fv),
        marks: Tracked(here),
    };
    proof {
        reveal(mine_ok);
        reveal(shown_ok);
        let e = Seq::<T>::empty();
        assert(e.take(0) =~= e && e.skip(0) =~= e && e + e =~= e);
        assert(as_map(e) == Map::<nat, T>::empty());
    }
    let side = Side {
        lock: Arc::new(TryLock::new(s, Ghost(n))),
        mine: Mine {
            q,
            last_pushed: false,
            reader_state: ReaderState::StillReading,
            room: cap,
            pending: VecDeque::with_capacity(cap + 1),
            shown: Tracked(sa),
            freed: Tracked(fa),
            released: Tracked(da),
            marks: Tracked(marks),
        },
    };
    proof {
        assert(side.mine.pending@ =~= Seq::<T>::empty());
    }
    Opened { side, fetched: Tracked(ta), known: Tracked(known), released_items: Tracked(dv) }
}

impl<T: EndsReading, U: QueuedItem<T>, W> Outgoing<T, U, W> {
    /// **Every place.** A place whose last item was let out goes to the next request that comes.
    pub closed spec fn view(&self) -> Seq<GhostOutputQueue<T>> {
        Seq::new(self.sides@.len(), |i: int| ghost_output_queue(self.sides@[i]))
    }

    /// Each place is in order, and those in use are of different requests.
    pub closed spec fn wf(&self) -> bool {
        self.cap < usize::MAX && sides_ok(self.sides@, self.cap) && queues_of_distinct_requests(
            self@,
        )
    }

    /// The places in use are of different requests.
    pub proof fn lemma_apart(&self)
        requires
            self.wf(),
        ensures
            queues_of_distinct_requests(self@),
    {
    }

    /// The bound of each list.
    pub closed spec fn cap(&self) -> usize {
        self.cap
    }

    /// Starts with no request and with room for `most` places. Each request's lists hold `cap`
    /// tokens and a last item.
    pub fn new(most: usize, cap: usize) -> (o: Self)
        requires
            cap < usize::MAX,
        ensures
            o.wf() && o@.len() == 0 && o.cap() == cap,
    {
        proof {
            reveal(queues_of_distinct_requests);
        }
        Outgoing { sides: Vec::with_capacity(most), cap, lock_misses: AtomicU64::new(0) }
    }

    /// How often a client was using its list when this end tried for it, so that its tokens, its
    /// room or how it left could not be reached then. It is a statistic; nothing is promised of it.
    pub fn lock_miss_count(&self) -> (n: u64) {
        self.lock_misses.load(Ordering::Relaxed)
    }

    /// Counts one more such try.
    fn was_busy(&self) {
        let _before = self.lock_misses.fetch_add(1, Ordering::Relaxed);
    }

    /// How many items may still be pushed for place `i` before the last.
    pub fn room(&self, i: usize) -> (n: usize)
        requires
            i < self@.len(),
        ensures
            n == self@[i as int].room,
    {
        self.sides[i].mine.room
    }

    /// The same for any `i`: 0 if there is no such place.
    pub fn room_of(&self, i: usize) -> (n: usize) {
        if i < self.sides.len() {
            self.sides[i].mine.room
        } else {
            0
        }
    }

    /// How the client of place `i` left, as of the last look. There is no look after its last item
    /// was let out, so a client that leaves later is not noticed.
    pub fn noted_reader_state(&self, i: usize) -> (l: ReaderState)
        requires
            i < self@.len(),
    {
        self.sides[i].mine.reader_state
    }

    /// Whether any item waits to be let out to a client.
    pub fn has_pending(&self) -> (b: bool) {
        let mut i: usize = 0;
        while i < self.sides.len()
            decreases self.sides@.len() - i,
        {
            if self.sides[i].mine.pending.len() > 0 {
                return true;
            }
            i += 1;
        }
        false
    }

    /// The place of request `q`, if anything can still be sent to it.
    pub fn queue_index_of(&self, q: &ReqId) -> (r: Option<usize>)
        requires
            self.wf(),
        ensures
            r matches Some(i) ==> i < self@.len() && self@[i as int].owner.req == *q,
    {
        let mut i: usize = 0;
        while i < self.sides.len()
            invariant
                self.wf() && i <= self.sides@.len(),
            decreases self.sides@.len() - i,
        {
            let d = &self.sides[i];
            if d.mine.q.0 == q.0 && !(d.mine.last_pushed && d.mine.pending.len() == 0) {
                proof {
                    assert(side_ok(self.sides@[i as int], self.cap));
                    reveal(mine_ok);
                    assert(self@[i as int] == ghost_output_queue(self.sides@[i as int]));
                }
                return Some(i);
            }
            i += 1;
        }
        None
    }

    /// **Pushes `x`** for place `i`, with `mark`, the book's entry for its position. No client sees
    /// it before [`Self::release_all_pending`].
    pub fn push(&mut self, i: usize, x: T, mark: Tracked<GhostPointsTo<nat, T>>)
        requires
            old(self).wf() && i < old(self)@.len(),
            !x.last() && !old(self)@[i as int].last_pushed && old(self)@[i as int].room >= 1,
            mark@.id() == old(self)@[i as int].book_id && mark@.value() == x,
            mark@.key() == old(self)@[i as int].shown.len() + old(self)@[i as int].pending.len(),
        ensures
            final(self).wf() && final(self).cap() == old(self).cap(),
            final(self)@ == old(self)@.update(
                i as int,
                GhostOutputQueue {
                    pending: old(self)@[i as int].pending.push(x),
                    room: (old(self)@[i as int].room - 1) as nat,
                    ..old(self)@[i as int]
                },
            ),
    {
        let ghost v0 = self@;
        let d = &mut self.sides[i];
        keep_one(Ghost(d.lock.pred()), &mut d.mine, x, mark, false, Ghost(self.cap));
        proof {
            assert(self@ =~= v0.update(i as int, ghost_output_queue(self.sides@[i as int])));
            lemma_apart_kept(v0, self@);
        }
    }

    /// **Pushes the last item** `x` for place `i`. It has a slot of its own, so it can be pushed
    /// even when the client's list is full. Nothing follows it.
    pub fn push_last(&mut self, i: usize, x: T, mark: Tracked<GhostPointsTo<nat, T>>)
        requires
            old(self).wf() && i < old(self)@.len(),
            x.last() && !old(self)@[i as int].last_pushed,
            mark@.id() == old(self)@[i as int].book_id && mark@.value() == x,
            mark@.key() == old(self)@[i as int].shown.len() + old(self)@[i as int].pending.len(),
        ensures
            final(self).wf() && final(self).cap() == old(self).cap(),
            final(self)@ == old(self)@.update(
                i as int,
                GhostOutputQueue {
                    pending: old(self)@[i as int].pending.push(x),
                    room: 0,
                    last_pushed: true,
                    ..old(self)@[i as int]
                },
            ),
    {
        let ghost v0 = self@;
        let d = &mut self.sides[i];
        keep_one(Ghost(d.lock.pred()), &mut d.mine, x, mark, true, Ghost(self.cap));
        proof {
            assert(self@ =~= v0.update(i as int, ghost_output_queue(self.sides@[i as int])));
            lemma_apart_kept(v0, self@);
        }
    }

    /// **Lets out what waits**, for all places or for place `only` alone, and looks at their
    /// clients: how each left, and what room it has. `by` makes each token, with what `show` has
    /// for its request. `said`: the requests' books. `released_by_request`: what was let out for
    /// each request, which this updates. It gives `wake` the wakers of the clients that got
    /// something; wake them after this.
    ///
    /// `false`: a client was using its list, so its items still wait. A thread that is about to
    /// sleep calls this again first.
    pub fn release_all_pending<C, G: LetsOutAll<T, U, C>, S: Shows<C>>(
        &mut self,
        by: &mut G,
        show: &S,
        said: Books<'_, T>,
        released_by_request: &mut Tracked<Map<ReqId, ReleasedItemsOf<T>>>,
        only: Option<usize>,
        wake: &mut impl WakerSink<W>,
    ) -> (all: bool)
        requires
            old(self).wf(),
            forall|i: int|
                #![trigger old(self)@[i]]
                0 <= i < old(self)@.len() && picked(only, i) && old(self)@[i].pending.len() > 0
                    ==> booked(*said.0@, said.1@, old(self)@[i]) && has_released_items(
                    old(released_by_request)@,
                    old(self)@[i],
                ) && release_allowed(
                    *old(by),
                    *show,
                    said.1@,
                    old(self)@[i],
                    old(released_by_request)@[old(self)@[i].owner.req]@,
                ),
        ensures
            final(self).wf() && final(self).cap() == old(self).cap() && final(self)@.len() == old(
                self,
            )@.len(),
            forall|i: int|
                0 <= i < old(self)@.len() ==> kept_or_shown(
                    old(self)@[i],
                    #[trigger] final(self)@[i],
                    picked(only, i),
                ),
            all ==> forall|i: int|
                0 <= i < old(self)@.len() && picked(only, i) ==> (
                #[trigger] final(self)@[i]).pending.len() == 0,
            final(by).only_those(old(by), requests_with_pending(old(self)@, only))
                && released_items_changed_only_for(
                old(released_by_request)@,
                final(released_by_request)@,
                requests_with_pending(old(self)@, only),
            ),
            forall|i: int|
                #![trigger old(self)@[i]]
                0 <= i < old(self)@.len() && picked(only, i) && old(self)@[i].pending.len() > 0
                    ==> {
                    let q = old(self)@[i].owner.req;
                    &&& released_or_unchanged(
                        old(self)@[i],
                        final(self)@[i],
                        old(released_by_request)@[q],
                        final(released_by_request)@[q],
                    )
                    &&& release_allowed(
                        *final(by),
                        *show,
                        said.1@,
                        old(self)@[i],
                        final(released_by_request)@[q]@,
                    )
                },
    {
        let ghost v0 = self@;
        let ghost who = requests_with_pending(v0, only);
        let ghost released0 = released_by_request@;
        let (books, sents) = said;
        let ghost bk = *books@;
        let tracked books = books.get();
        let ghost by0 = *by;
        let cap = self.cap;
        let mut all = true;
        let mut i: usize = 0;
        proof {
            by.lemma_those_same(who);
            reveal(released_items_changed_only_for);
        }
        while i < self.sides.len()
            invariant
                i <= self.sides@.len() && self.sides@.len() == v0.len() && self.cap == cap && cap
                    < usize::MAX && sides_ok(self.sides@, cap),
                queues_of_distinct_requests(v0) && who == requests_with_pending(v0, only) && *books
                    == bk,
                forall|j: int|
                    #![trigger self.sides@[j]]
                    0 <= j < i ==> kept_or_shown(
                        v0[j],
                        ghost_output_queue(self.sides@[j]),
                        picked(only, j),
                    ),
                forall|j: int|
                    #![trigger self.sides@[j]]
                    i <= j < v0.len() ==> ghost_output_queue(self.sides@[j]) == v0[j],
                all ==> forall|j: int|
                    #![trigger self.sides@[j]]
                    0 <= j < i && picked(only, j) ==> ghost_output_queue(
                        self.sides@[j],
                    ).pending.len() == 0,
                by.only_those(&by0, who) && released_items_changed_only_for(
                    released0,
                    released_by_request@,
                    who,
                ),
                forall|j: int|
                    #![trigger v0[j]]
                    0 <= j < v0.len() && picked(only, j) && v0[j].pending.len() > 0 ==> booked(
                        bk,
                        sents@,
                        v0[j],
                    ) && has_released_items(released_by_request@, v0[j]) && release_allowed(
                        *by,
                        *show,
                        sents@,
                        v0[j],
                        released_by_request@[v0[j].owner.req]@,
                    ),
                forall|j: int|
                    #![trigger v0[j]]
                    0 <= j < i && picked(only, j) && v0[j].pending.len() > 0
                        ==> released_or_unchanged(
                        v0[j],
                        ghost_output_queue(self.sides@[j]),
                        released0[v0[j].owner.req],
                        released_by_request@[v0[j].owner.req],
                    ),
                forall|j: int|
                    #![trigger v0[j]]
                    i <= j < v0.len() && picked(only, j) && v0[j].pending.len() > 0
                        ==> released_by_request@[v0[j].owner.req] == released0[v0[j].owner.req],
            decreases v0.len() - i,
        {
            let ghost p = v0[i as int];
            let ghost (by1, released1, sides0) = (*by, released_by_request@, self.sides@);
            proof {
                assert(ghost_output_queue(self.sides@[i as int]) == p);
            }
            let other = match only {
                Some(k) => k != i,
                None => false,
            };
            if !other {
                let d = &mut self.sides[i];
                if d.mine.pending.len() > 0 {
                    let ghost c = show.each(p.owner.req);
                    let out = serve_one(
                        d,
                        by,
                        show,
                        (Tracked(books), sents),
                        released_by_request,
                        wake,
                        cap,
                    );
                    all = all && out;
                    if !out {
                        let _before = self.lock_misses.fetch_add(1, Ordering::Relaxed);
                    }
                    proof {
                        assert(who(p.owner.req)) by {
                            reveal(requests_with_pending);
                        }
                        G::lemma_those_next(by, &by1, &by0, who, c);
                        lemma_others_stand::<T, U, C, G, S>(
                            (by, released_by_request@),
                            (&by1, released1),
                            show,
                            sents@,
                            v0,
                            i as int,
                            c,
                        );
                        lemma_released_items_changed_only_for(
                            released0,
                            released1,
                            released_by_request@,
                            who,
                            p.owner.req,
                        );
                    }
                } else if !d.mine.last_pushed {
                    if let Some((mut s, held)) = d.lock.take_within(MAX_LOCK_TRIES) {
                        look_one(Ghost(d.lock.pred()), &mut d.mine, &mut s, cap);
                        held.put(s);
                    } else {
                        let _before = self.lock_misses.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            i += 1;
        }
        proof {
            assert forall|j: int| 0 <= j < v0.len() implies kept_or_shown(
                v0[j],
                #[trigger] self@[j],
                picked(only, j),
            ) by {
                assert(kept_or_shown(v0[j], ghost_output_queue(self.sides@[j]), picked(only, j)));
            }
            lemma_apart_kept(v0, self@);
        }
        all
    }

    /// **Looks at every client** and lets nothing out: how it left, and what room it has. For a
    /// loop whose clients are all full, and after a long wait.
    pub fn look(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf() && final(self).cap() == old(self).cap() && final(self)@.len() == old(
                self,
            )@.len(),
            forall|i: int|
                0 <= i < old(self)@.len() ==> only_room_changed(
                    old(self)@[i],
                    #[trigger] final(self)@[i],
                ),
    {
        let ghost v0 = self@;
        let cap = self.cap;
        let mut i: usize = 0;
        while i < self.sides.len()
            invariant
                i <= self.sides@.len() && self.sides@.len() == v0.len() && self.cap == cap && cap
                    < usize::MAX && sides_ok(self.sides@, cap),
                forall|j: int|
                    #![trigger self.sides@[j]]
                    0 <= j < v0.len() ==> only_room_changed(
                        v0[j],
                        ghost_output_queue(self.sides@[j]),
                    ),
            decreases v0.len() - i,
        {
            proof {
                assert(only_room_changed(v0[i as int], ghost_output_queue(self.sides@[i as int])));
            }
            let d = &mut self.sides[i];
            if !d.mine.last_pushed {
                if let Some((mut s, held)) = d.lock.take_within(MAX_LOCK_TRIES) {
                    look_one(Ghost(d.lock.pred()), &mut d.mine, &mut s, cap);
                    held.put(s);
                } else {
                    let _before = self.lock_misses.fetch_add(1, Ordering::Relaxed);
                }
            }
            i += 1;
        }
        proof {
            assert forall|j: int| 0 <= j < v0.len() implies only_room_changed(
                v0[j],
                #[trigger] self@[j],
            ) by {
                assert(only_room_changed(v0[j], ghost_output_queue(self.sides@[j])));
            }
            lemma_apart_kept(v0, self@);
        }
    }

    /// How the client of place `i` left, by a fresh look. Nothing is noted, and nothing is
    /// promised, since a client may leave at any time.
    pub fn peek_reader_state(&self, i: usize) -> (l: ReaderState) {
        if i >= self.sides.len() {
            return ReaderState::Dropped;
        }
        let d = &self.sides[i];
        match d.lock.take_within(MAX_LOCK_TRIES) {
            Some((s, held)) => {
                let l = s.reader_state;
                held.put(s);
                l
            },
            None => {
                self.was_busy();
                d.mine.reader_state
            },
        }
    }

    /// How many items may still be pushed for place `i`, by a fresh look: 0 once its client left.
    /// Nothing is noted (`look` does that), so nothing is promised.
    pub fn room_now(&self, i: usize) -> (n: usize) {
        if i >= self.sides.len() || self.sides[i].mine.last_pushed {
            return 0;
        }
        let d = &self.sides[i];
        match d.lock.take_within(MAX_LOCK_TRIES) {
            Some((s, held)) => {
                let n = if matches!(s.reader_state, ReaderState::StillReading) {
                    self.cap.saturating_sub(s.words.len()).saturating_sub(d.mine.pending.len())
                } else {
                    0
                };
                held.put(s);
                n
            },
            None => {
                self.was_busy();
                d.mine.room
            },
        }
    }

    /// **A place for request `q`**, whose client reads from the [`Inbox`]: a place whose last item
    /// was let out, or a new one. The tokens are those that `of` names, over the book whose empty
    /// piece is `book`.
    pub fn open<N: OfBook>(
        &mut self,
        q: ReqId,
        book: Tracked<GhostPersistentSubmap<nat, T>>,
        owner: Tracked<N>,
        of: Ghost<TokenOwner>,
    ) -> (r: GivenPlace<T, U, W, N>)
        requires
            old(self).wf() && book@@ == Map::<nat, T>::empty() && owner@.noted_book_id()
                == book@.id() && owner@.gives(of@) && of@.req == q,
            forall|j: int|
                0 <= j < old(self)@.len() && active(#[trigger] old(self)@[j]) ==> old(
                    self,
                )@[j].owner.req != q,
        ensures
            final(self).wf() && final(self).cap() == old(self).cap() && r.0 < final(self)@.len(),
            final(self)@[r.0 as int] == (GhostOutputQueue {
                owner: of@,
                book_id: book@.id(),
                released_items_id: r.2@.id(),
                shown: Seq::empty(),
                pending: Seq::empty(),
                last_pushed: false,
                room: old(self).cap() as nat,
            }),
            if r.0 < old(self)@.len() {
                !active(old(self)@[r.0 as int]) && final(self)@.len() == old(self)@.len()
            } else {
                r.0 == old(self)@.len() && final(self)@.len() == old(self)@.len() + 1
            },
            forall|j: int|
                0 <= j < old(self)@.len() && j != r.0 ==> #[trigger] final(self)@[j] == old(
                    self,
                )@[j],
            r.1.reads_tokens_of() == of@ && r.1.queue_book_id() == book@.id()
                && r.1.spec_owner_note() == owner@ && r.1.items_read() == Seq::<T>::empty()
                && !r.1.done(),
            r.2@@ == Seq::<T>::empty(),
    {
        let ghost v0 = self@;
        let ghost chan = book@.id();
        let ghost w = of@;
        let o = opened::<T, U, W>(q, self.cap, book, of);
        let lock = o.side.lock.clone();
        let mut i: usize = 0;
        while i < self.sides.len() && !(self.sides[i].mine.last_pushed
            && self.sides[i].mine.pending.len() == 0)
            invariant
                i <= self.sides@.len(),
            decreases self.sides@.len() - i,
        {
            i += 1;
        }
        let ghost sides0 = self.sides@;
        if i < self.sides.len() {
            proof {
                assert(!active(v0[i as int]));
            }
            self.sides[i] = o.side;
        } else {
            self.sides.push(o.side);
        }
        proof {
            assert forall|j: int| 0 <= j < v0.len() && j != i implies #[trigger] self@[j] == v0[j]
                && side_ok(self.sides@[j], self.cap) by {
                assert(self.sides@[j] == sides0[j]);
            }
            assert(self@[i as int] == ghost_output_queue(o.side));
            assert forall|j: int| 0 <= j < self.sides@.len() implies side_ok(
                #[trigger] self.sides@[j],
                self.cap,
            ) by {
                if j != i {
                    assert(self@[j] == v0[j]);
                }
            }
            let e = Seq::<T>::empty();
            assert(e.take(0) =~= e && e.skip(0) =~= e);
            reveal(kept_of);
            reveal(seen_ok);
            reveal(queues_of_distinct_requests);
        }
        let inbox = Inbox {
            lock,
            token_owner: of,
            owner,
            words: Some(VecDeque::with_capacity(self.cap + 1)),
            fetched: o.fetched,
            read_items: Ghost(Seq::empty()),
            known: o.known,
            got: Tracked(Map::tracked_empty()),
            done: false,
        };
        (i, inbox, o.released_items)
    }
}

/// What a client took and read is in order, for the lock with invariant `n`: `t`, what it read, is
/// a prefix of `f`, what it took; `known` has the book entries of `f`; and `got` has what it keeps
/// of each token that it read.
#[verifier::opaque]
closed spec fn seen_ok<T: EndsReading, U: QueuedItem<T>>(
    f: Seq<T>,
    t: Seq<T>,
    known: Map<nat, T>,
    got: Map<nat, U::Entry>,
    done: bool,
    n: ShownInv,
) -> bool {
    &&& t.len() <= f.len() && t == f.take(t.len() as int)
    &&& covers(known, f) && covers(known, t)
    &&& kept_of::<T, U>(got, n.of, t)
    &&& done ==> t.len() > 0 && t.last().last()
}

/// The client reads the next token of those it took. `seen_ok` holds once the token's entry is
/// kept, both before and after the token is counted as read.
proof fn lemma_seen_next<T: EndsReading, U: QueuedItem<T>>(
    f: Seq<T>,
    t: Seq<T>,
    known: Map<nat, T>,
    got: Map<nat, U::Entry>,
    x: T,
    e: U::Entry,
    n: ShownInv,
)
    requires
        seen_ok::<T, U>(f, t, known, got, false, n) && t.len() < f.len() && x == f[t.len() as int]
            && U::entry_says(e, n.of, t.len(), x),
    ensures
        seen_ok::<T, U>(f, t, known, got.insert(t.len(), e), false, n) && seen_ok::<T, U>(
            f,
            t.push(x),
            known,
            got.insert(t.len(), e),
            false,
            n,
        ),
{
    reveal(seen_ok);
    lemma_kept_next::<T, U>(got, n.of, t, x, e);
    let t2 = t.push(x);
    assert(t2 =~= f.take(t.len() as int + 1));
    assert(covers(known, t2)) by {
        assert forall|i: int| 0 <= i < t2.len() implies #[trigger] known.contains_key(i as nat)
            && known[i as nat] == t2[i] by {
            assert(t2[i] == f[i]);
        }
    }
}

/// The client had read all that it took, `t`, and takes more, `f`. The book entries that it then
/// has, `known`, cover all of `f`.
proof fn lemma_seen_more<T: EndsReading, U: QueuedItem<T>>(
    f: Seq<T>,
    t: Seq<T>,
    known: Map<nat, T>,
    before: Map<nat, T>,
    got: Map<nat, U::Entry>,
    done: bool,
    n: ShownInv,
)
    requires
        seen_ok::<T, U>(t, t, before, got, done, n) && t.len() <= f.len() && t == f.take(
            t.len() as int,
        ) && known == as_map(f),
    ensures
        seen_ok::<T, U>(t, t, known, got, done, n) && seen_ok::<T, U>(f, t, known, got, done, n),
{
    reveal(seen_ok);
    assert(f =~= f.take(f.len() as int));
    lemma_reads_prefix(f, f);
    lemma_reads_prefix(f, t);
}

/// **One client's end.** No `Clone`.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost halves, erased by plain cargo"))]
pub struct Inbox<T: EndsReading, U: QueuedItem<T>, W, N: OfBook> {
    lock: Arc<TryLock<Shown<T, U, W>, ShownInv>>,
    /// Whose tokens it reads.
    token_owner: Ghost<TokenOwner>,
    owner: Tracked<N>,
    /// The tokens that it took and has not read, oldest first. `None` while a call works on them,
    /// and after the client left.
    words: Option<VecDeque<U>>,
    /// Every item that it took, in order.
    fetched: Tracked<GhostVarAuth<Seq<T>>>,
    /// Every item that it read, in order.
    read_items: Ghost<Seq<T>>,
    /// The book entries that it has seen, at least those of every item it took.
    known: Tracked<GhostPersistentSubmap<nat, T>>,
    /// What it keeps of each token that it read, by its place.
    got: Tracked<Map<nat, U::Entry>>,
    /// It read a last item.
    done: bool,
}

impl<T: EndsReading, U: QueuedItem<T>, W, N: OfBook> Inbox<T, U, W, N> {
    /// Whose tokens it gets.
    pub closed spec fn reads_tokens_of(&self) -> TokenOwner {
        self.token_owner@
    }

    /// Every item that it read, in order.
    pub closed spec fn items_read(&self) -> Seq<T> {
        self.read_items@
    }

    /// Its request's book.
    pub closed spec fn queue_book_id(&self) -> Loc {
        self.lock.pred().book_id
    }

    /// Whose place it is.
    pub closed spec fn spec_owner_note(&self) -> N {
        self.owner@
    }

    /// The book entries that it has seen.
    pub closed spec fn seen_book_entries(&self) -> Map<nat, T> {
        self.known@@
    }

    /// It read a last item, and reads nothing more.
    pub closed spec fn done(&self) -> bool {
        self.done
    }

    /// It and its lock belong together, its owner's note is of its book, and what it read is in
    /// order.
    #[verifier::type_invariant]
    spec fn wf(&self) -> bool {
        let n = self.lock.pred();
        &&& self.token_owner@ == n.of && self.owner@.noted_book_id() == n.book_id
            && self.owner@.gives(n.of)
        &&& self.fetched@.id() == n.fetched_items_id && self.known@.id() == n.book_id
        &&& seen_ok::<T, U>(self.fetched@@, self.read_items@, self.known@@, self.got@, self.done, n)
        &&& self.words matches Some(w) ==> carry(
            w@,
            n.of,
            self.read_items@.len(),
            self.fetched@@.skip(self.read_items@.len() as int),
        )
    }

    /// It read a last item, executable.
    pub fn check_read_last(&self) -> (b: bool)
        ensures
            b == self.done(),
    {
        self.done
    }

    /// **The lasting record** of what it read: a persistent piece of the book. Costs nothing when
    /// run.
    pub fn known(&self) -> (k: &Tracked<GhostPersistentSubmap<nat, T>>)
        ensures
            k@.id() == self.queue_book_id(),
            k@@ == self.seen_book_entries(),
            covers(self.seen_book_entries(), self.items_read()),
            self.done() ==> self.items_read().len() > 0 && self.items_read().last().last(),
    {
        proof {
            use_type_invariant(self);
            reveal(seen_ok);
        }
        &self.known
    }

    /// **What it keeps of each token that it read**, by its place.
    pub proof fn entries(tracked &self) -> (tracked m: &Map<nat, U::Entry>)
        ensures
            forall|i: nat|
                i < self.items_read().len() ==> #[trigger] m.contains_key(i) && U::entry_says(
                    m[i],
                    self.reads_tokens_of(),
                    i,
                    self.items_read()[i as int],
                ),
    {
        reveal(kept_of);
        reveal(seen_ok);
        use_type_invariant(self);
        self.got.borrow()
    }

    /// Whose place it is, for a proof.
    pub proof fn owned_ref(tracked &self) -> (tracked n: &N)
        ensures
            *n == self.spec_owner_note(),
    {
        self.owner.borrow()
    }

    /// Its owner's note is of a queue that gives these tokens.
    pub proof fn lemma_gives(tracked &self)
        ensures
            self.spec_owner_note().gives(self.reads_tokens_of()),
    {
        use_type_invariant(self);
    }

    /// Whose place it is, to copy. Costs nothing when run.
    pub fn owned(&self) -> (n: &Tracked<N>)
        ensures
            n@ == self.spec_owner_note(),
            n@.noted_book_id() == self.queue_book_id(),
    {
        proof {
            use_type_invariant(self);
        }
        &self.owner
    }

    /// Takes all that was let out, by a swap with its own empty list.
    fn fetch(&mut self)
        requires
            old(self).words matches Some(w) && w@.len() == 0,
        ensures
            final(self).token_owner == old(self).token_owner && final(self).owner == old(self).owner
                && final(self).lock == old(self).lock,
            final(self).read_items@ == old(self).read_items@ && final(self).done == old(self).done,
    {
        proof {
            use_type_invariant(&*self);
        }
        let mut list = None;
        core::mem::swap(&mut list, &mut self.words);
        let Some(mut words) = list else {
            return;
        };
        let ghost t = self.read_items@;
        proof {
            assert(t =~= self.fetched@@) by {
                reveal(seen_ok);
            }
        }
        let (mut s, held) = self.lock.take();
        // Nothing is left in the list of a client that left.
        if matches!(s.reader_state, ReaderState::StillReading) {
            core::mem::swap(&mut words, &mut s.words);
            proof {
                reveal(shown_ok);
                let ghost o = s.shown@@;
                self.fetched.borrow().agree(s.fetched.borrow());
                assert(o =~= o.take(o.len() as int));
                assert(o.skip(o.len() as int) =~= Seq::<T>::empty());
                let tracked k = s.marks.borrow().duplicate();
                lemma_seen_more::<T, U>(
                    o,
                    t,
                    k@,
                    self.known@@,
                    self.got@,
                    self.done,
                    self.lock.pred(),
                );
                self.known = Tracked(k);
                self.fetched.borrow_mut().update(s.fetched.borrow_mut(), o);
            }
        } else {
            proof {
                assert(self.fetched@@.skip(t.len() as int) =~= Seq::<T>::empty());
            }
        }
        held.put(s);
        self.words = Some(words);
    }

    /// **Reads the oldest token not read so far**. `None`: no further token was let out, or the
    /// last one was read. Never waits for more. It looks at the shared list only when it has read
    /// all that it took from there.
    pub fn pop(&mut self) -> (x: Option<U>)
        ensures
            final(self).queue_book_id() == old(self).queue_book_id()
                && final(self).reads_tokens_of() == old(self).reads_tokens_of(),
            final(self).spec_owner_note() == old(self).spec_owner_note(),
            old(self).done() ==> x is None,
            match x {
                Some(v) => final(self).items_read() == old(self).items_read().push(v.item())
                    && final(self).done() == v.item().last() && v.right(
                    old(self).reads_tokens_of(),
                    old(self).items_read().len(),
                ),
                None => final(self).items_read() == old(self).items_read() && final(self).done()
                    == old(self).done(),
            },
    {
        if self.done {
            return None;
        }
        if let Some(w) = &self.words {
            if w.len() == 0 {
                self.fetch();
            }
        }
        proof {
            use_type_invariant(&*self);
        }
        let mut list = None;
        core::mem::swap(&mut list, &mut self.words);
        let mut words = list?;
        let ghost (f, t, words0, n) = (self.fetched@@, self.read_items@, words@, self.lock.pred());
        let Some(v) = words.pop_front() else {
            self.words = Some(words);
            return None;
        };
        let ghost x = v.item();
        proof {
            assert(t.len() <= f.len()) by {
                reveal(seen_ok);
            }
            assert(words0[0].item() == f.skip(t.len() as int)[0]);
            assert(x == f[t.len() as int]);
            let ghost got0 = self.got@;
            let tracked e = v.entry(n.of, t.len());
            lemma_seen_next::<T, U>(f, t, self.known@@, got0, x, e, n);
            self.got.borrow_mut().tracked_insert(t.len(), e);
            self.read_items = Ghost(t.push(x));
            assert(f.skip(t.len() as int + 1) =~= f.skip(t.len() as int).skip(1));
            assert(words@ =~= words0.skip(1));
        }
        self.words = Some(words);
        let last = v.ends();
        proof {
            reveal(seen_ok);
        }
        self.done = last;
        Some(v)
    }

    /// **Parks waker `w`** for the next `release_all_pending` to take, replacing any earlier one.
    /// Returns whether a token is already there; the caller should then read instead of sleeping.
    pub fn park(&self, w: W) -> (ready: bool) {
        if let Some(list) = &self.words {
            if list.len() != 0 {
                return true;
            }
        }
        let mut last = Some(w);
        let (mut s, held) = self.lock.take();
        core::mem::swap(&mut last, &mut s.waiting);
        let ready = s.words.len() != 0;
        proof {
            reveal(shown_ok);
        }
        held.put(s);
        // The replaced waker is dropped here, after the lock: its destructor may use this list.
        ready
    }

    /// **The client leaves** with `why`, unless it already left, and reads nothing more. It takes
    /// the tokens in the shared list and the list's memory with it, since the lock drops neither.
    pub fn leave(&mut self, why: ReaderState)
        ensures
            final(self).queue_book_id() == old(self).queue_book_id()
                && final(self).reads_tokens_of() == old(self).reads_tokens_of()
                && final(self).spec_owner_note() == old(self).spec_owner_note(),
            final(self).items_read() == old(self).items_read() && final(self).done() == old(
                self,
            ).done(),
    {
        if matches!(why, ReaderState::StillReading) {
            return;
        }
        proof {
            use_type_invariant(&*self);
        }
        self.words = None;
        // As in `park`: both are dropped after the lock.
        let mut _parked: Option<W> = None;
        let mut _list: VecDeque<U> = VecDeque::new();
        let (mut s, held) = self.lock.take();
        if matches!(s.reader_state, ReaderState::StillReading) {
            s.reader_state = why;
            core::mem::swap(&mut _list, &mut s.words);
            proof {
                reveal(shown_ok);
                reveal(seen_ok);
                let ghost (o, t) = (s.shown@@, self.read_items@);
                self.fetched.borrow().agree(s.fetched.borrow());
                assert(o =~= o.take(o.len() as int));
                assert(t =~= t.take(t.len() as int));
                assert(t =~= o.take(t.len() as int));
                let tracked k = s.marks.borrow().duplicate();
                lemma_seen_more::<T, U>(
                    o,
                    t,
                    k@,
                    self.known@@,
                    self.got@,
                    self.done,
                    self.lock.pred(),
                );
                // What it had taken is a prefix of what is shown, so the new record covers that
                // too.
                let ghost f = self.fetched@@;
                assert(f == o.take(f.len() as int));
                lemma_reads_prefix(o, f);
                assert(seen_ok::<T, U>(f, t, k@, self.got@, self.done, self.lock.pred()));
                self.known = Tracked(k);
                self.fetched.borrow_mut().update(s.fetched.borrow_mut(), o);
            }
        }
        core::mem::swap(&mut _parked, &mut s.waiting);
        proof {
            reveal(shown_ok);
        }
        held.put(s);
    }
}

impl<T: EndsReading, U: QueuedItem<T>, W, N: OneEach> Inbox<T, U, W, N> {
    /// The notes of two clients in one list are of two entries. Costs nothing when run.
    pub fn prove_inboxes_distinct(&mut self, other: &Self)
        ensures
            final(self).spec_owner_note().says() == old(self).spec_owner_note().says(),
            N::one_list(old(self).spec_owner_note().says(), other.spec_owner_note().says())
                ==> N::two_of_one(
                final(self).spec_owner_note().says(),
                other.spec_owner_note().says(),
            ),
            final(self).queue_book_id() == old(self).queue_book_id()
                && final(self).reads_tokens_of() == old(self).reads_tokens_of(),
            final(self).items_read() == old(self).items_read() && final(self).done() == old(
                self,
            ).done(),
    {
        proof {
            use_type_invariant(&*self);
            if N::one_list(self.spec_owner_note().says(), other.spec_owner_note().says()) {
                self.owner.borrow_mut().apart(other.owner.borrow());
            }
        }
    }
}

} // verus!
#[cfg(test)]
mod tests;
