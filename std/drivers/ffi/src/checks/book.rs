//! **What a driver keeps in mind between its vendor calls**: which events may be waited for, which
//! graphs still have something to end, what a capture has recorded, what a launch must hand a
//! kernel, and whose turn it is in a load's pinned ring. Numbers alone: no vendor handle, no
//! address, no call. The driver makes the vendor's call and tells the book what happened; the book
//! answers what is allowed next.
//!
//! No function here asks its caller for a condition, since the drivers are plain code in which
//! nobody would check it. A number that the book does not know is refused.
//!
//! - [`EventBook`]: an event is waited for only when its last record call succeeded, and is ended
//!   once.
//! - [`GraphBook`]: a graph's template and its executable are each ended once.
//! - [`CaptureBook`]: the calls of a capture count 0, 1, 2, ..., and the capture makes a graph only
//!   when every call left a node and all work of the side stream is joined back (`all_joined`).
//! - [`Registry`]: a launch hands a kernel exactly its parameters, each of its size.
//! - [`RingBook`]: a load's bytes go through the pieces in turn, and nothing is sent after a
//!   failure.
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_fundamental_div_mod;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
    lemma_mul_is_distributive_sub_other_way,
};

verus! {

// ---------------------------------------------------------------------------------------- events
/// Where an event stands.
#[derive(Clone, Copy)]
pub enum EventState {
    /// Made, and not recorded since, or its last record call failed.
    Unrecorded,
    /// Its last record call succeeded.
    Recorded,
    /// Ended, for ever.
    Ended,
}

/// **The events of one runtime, by number.** A vendor reads an event that was never recorded as
/// complete, so a wait for one would wait for nothing.
pub struct EventBook {
    states: Vec<EventState>,
}

impl EventBook {
    /// Each event's state, by its number.
    pub closed spec fn view(&self) -> Seq<EventState> {
        self.states@
    }

    /// No event yet.
    #[allow(clippy::new_without_default, reason = "a book is begun by name, as the other books here")]
    pub fn new() -> (r: EventBook)
        ensures
            r.view() == Seq::<EventState>::empty(),
    {
        EventBook { states: Vec::new() }
    }

    /// **One more event was made.** Its number, which no other event ever has.
    pub fn made(&mut self) -> (at: usize)
        ensures
            at == old(self).view().len(),
            final(self).view() == old(self).view().push(EventState::Unrecorded),
    {
        let at = self.states.len();
        self.states.push(EventState::Unrecorded);
        at
    }

    /// Whether event `at` is there and not ended.
    pub fn is_live(&self, at: usize) -> (r: bool)
        ensures
            r == (at < self.view().len() && !(self.view()[at as int] is Ended)),
    {
        at < self.states.len() && !matches!(self.states[at], EventState::Ended)
    }

    /// **Whether event `at` may be waited for or asked**: it is live and its last record call
    /// succeeded.
    pub fn may_wait(&self, at: usize) -> (r: bool)
        ensures
            r == (at < self.view().len() && self.view()[at as int] is Recorded),
    {
        at < self.states.len() && matches!(self.states[at], EventState::Recorded)
    }

    /// **The last record call of event `at` was made, and `ok` says whether it succeeded.** Nothing
    /// for an ended one.
    pub fn recorded(&mut self, at: usize, ok: bool)
        ensures
            final(self).view() == if at < old(self).view().len() && !(old(
                self,
            ).view()[at as int] is Ended) {
                old(self).view().update(
                    at as int,
                    if ok {
                        EventState::Recorded
                    } else {
                        EventState::Unrecorded
                    },
                )
            } else {
                old(self).view()
            },
    {
        if self.is_live(at) {
            self.states.set(
                at,
                if ok {
                    EventState::Recorded
                } else {
                    EventState::Unrecorded
                },
            );
        }
    }

    /// **Event `at` ends now**: `true` once, and then the caller makes the vendor's one destroy
    /// call. `false` for one that is not there or ended before.
    pub fn end(&mut self, at: usize) -> (r: bool)
        ensures
            r == (at < old(self).view().len() && !(old(self).view()[at as int] is Ended)),
            final(self).view() == if r {
                old(self).view().update(at as int, EventState::Ended)
            } else {
                old(self).view()
            },
    {
        if !self.is_live(at) {
            return false;
        }
        self.states.set(at, EventState::Ended);
        true
    }
}

// ---------------------------------------------------------------------------------------- graphs
/// Where a captured graph stands. It only ever goes down this list.
#[derive(Clone, Copy)]
pub enum GraphState {
    /// Not launched yet: its template (for the read-back) and its executable are there.
    Captured,
    /// Launched: the executable alone is there.
    Launched,
    /// Both are gone.
    Ended,
}

/// What a launch of a graph has to do.
#[derive(Clone, Copy)]
pub enum GraphLaunch {
    /// There is no such graph, or it ended.
    Refused,
    /// It is the first launch: end the template, then launch.
    EndTemplate,
    /// Launch.
    Go,
}

/// What the end of a graph has to do.
#[derive(Clone, Copy)]
pub enum GraphEnd {
    /// There is no such graph, or it ended.
    Refused,
    /// End the executable and the template.
    Both,
    /// End the executable; the first launch ended the template.
    Executable,
}

/// **The graphs of one runtime, by number.** A number is never given to another graph.
pub struct GraphBook {
    states: Vec<GraphState>,
}

impl GraphBook {
    /// Each graph's state, by its number.
    pub closed spec fn view(&self) -> Seq<GraphState> {
        self.states@
    }

    /// No graph yet.
    #[allow(clippy::new_without_default, reason = "a book is begun by name, as the other books here")]
    pub fn new() -> (r: GraphBook)
        ensures
            r.view() == Seq::<GraphState>::empty(),
    {
        GraphBook { states: Vec::new() }
    }

    /// **One more graph was captured.** Its number.
    pub fn made(&mut self) -> (at: usize)
        ensures
            at == old(self).view().len(),
            final(self).view() == old(self).view().push(GraphState::Captured),
    {
        let at = self.states.len();
        self.states.push(GraphState::Captured);
        at
    }

    /// Whether graph `at` can still be read back: it was not launched, and did not end.
    pub fn has_template(&self, at: usize) -> (r: bool)
        ensures
            r == (at < self.view().len() && self.view()[at as int] is Captured),
    {
        at < self.states.len() && matches!(self.states[at], GraphState::Captured)
    }

    /// **Graph `at` is launched.** The template is to be ended exactly when this is the graph's
    /// first launch, and from then on the book says that it is gone.
    pub fn launch(&mut self, at: usize) -> (r: GraphLaunch)
        ensures
            r is Refused <==> !(at < old(self).view().len() && !(old(
                self,
            ).view()[at as int] is Ended)),
            r is EndTemplate <==> at < old(self).view().len() && old(
                self,
            ).view()[at as int] is Captured,
            final(self).view() == if r is EndTemplate {
                old(self).view().update(at as int, GraphState::Launched)
            } else {
                old(self).view()
            },
    {
        if at >= self.states.len() {
            return GraphLaunch::Refused;
        }
        match self.states[at] {
            GraphState::Captured => {
                self.states.set(at, GraphState::Launched);
                GraphLaunch::EndTemplate
            },
            GraphState::Launched => GraphLaunch::Go,
            GraphState::Ended => GraphLaunch::Refused,
        }
    }

    /// What the end of graph `at` has to do. It changes nothing: the vendor may refuse to end the
    /// executable, and then the graph is still there.
    pub fn to_end(&self, at: usize) -> (r: GraphEnd)
        ensures
            r is Refused <==> !(at < self.view().len() && !(self.view()[at as int] is Ended)),
            r is Both <==> at < self.view().len() && self.view()[at as int] is Captured,
    {
        if at >= self.states.len() {
            return GraphEnd::Refused;
        }
        match self.states[at] {
            GraphState::Captured => GraphEnd::Both,
            GraphState::Launched => GraphEnd::Executable,
            GraphState::Ended => GraphEnd::Refused,
        }
    }

    /// **Graph `at` ended**: the vendor ended its executable.
    pub fn ended(&mut self, at: usize)
        ensures
            final(self).view() == if at < old(self).view().len() {
                old(self).view().update(at as int, GraphState::Ended)
            } else {
                old(self).view()
            },
    {
        if at < self.states.len() {
            self.states.set(at, GraphState::Ended);
        }
    }
}

// --------------------------------------------------------------------------------------- capture
/// One thing that happened in an open capture. Stream 0 is the main stream and stream 1 the side
/// stream.
pub enum CaptureOp {
    /// An event was recorded.
    Recorded {
        /// The event.
        event: usize,
        /// On the side stream, and not the main one.
        side: bool,
    },
    /// A record call failed.
    Failed {
        /// The event.
        event: usize,
    },
    /// A launch or a wait was added to the side stream.
    SideOp,
    /// The main stream was made to wait for an event.
    MainWait {
        /// The event.
        event: usize,
    },
}

/// Operation `op` changes what event `event` stands for.
pub closed spec fn marks(op: CaptureOp, event: usize) -> bool {
    match op {
        CaptureOp::Recorded { event: e, .. } => e == event,
        CaptureOp::Failed { event: e } => e == event,
        _ => false,
    }
}

/// Operation `r` of `log` recorded `event` on the side stream, and nothing after it changed the
/// event.
#[verifier::opaque]
pub closed spec fn stands(log: Seq<CaptureOp>, r: int, event: usize) -> bool {
    &&& 0 <= r < log.len() && log[r] == (CaptureOp::Recorded { event, side: true })
    &&& forall|k: int| r < k < log.len() ==> !marks(#[trigger] log[k], event)
}

/// **Work of the side stream at place `i` is joined back**: an event was recorded on the side
/// stream behind it, and the main stream was then made to wait for that very record.
#[verifier::opaque]
pub closed spec fn joined_back(log: Seq<CaptureOp>, i: int) -> bool {
    exists|r: int, w: int, event: usize|
        i < r < w < log.len() && #[trigger] stands(log.take(w), r, event) && #[trigger] log[w] == (
        CaptureOp::MainWait { event })
}

/// **All work of the side stream is joined back**, so whatever the main stream does later runs
/// behind it.
pub closed spec fn all_joined(log: Seq<CaptureOp>) -> bool {
    forall|i: int| 0 <= i < log.len() && (#[trigger] log[i]) is SideOp ==> joined_back(log, i)
}

/// How many operations of the side stream `log` has.
spec fn side_ops(log: Seq<CaptureOp>) -> nat
    decreases log.len(),
{
    if log.len() == 0 {
        0
    } else {
        side_ops(log.drop_last()) + if log.last() is SideOp {
            1nat
        } else {
            0
        }
    }
}

/// What an event stands for in the open capture.
#[derive(Clone, Copy)]
enum Mark {
    /// It was not recorded in this capture.
    Unset,
    /// Recorded on the main stream.
    Main,
    /// Recorded on the side stream, behind so many of its operations.
    Side(u64),
}

/// What event `event` stands for after `log`.
spec fn mark_of(log: Seq<CaptureOp>, event: usize) -> Mark
    decreases log.len(),
{
    if log.len() == 0 {
        Mark::Unset
    } else if marks(log.last(), event) {
        match log.last() {
            CaptureOp::Recorded { side: true, .. } => Mark::Side(side_ops(log.drop_last()) as u64),
            CaptureOp::Recorded { .. } => Mark::Main,
            _ => Mark::Unset,
        }
    } else {
        mark_of(log.drop_last(), event)
    }
}

/// How many of the side stream's operations the main stream's waits cover.
spec fn covered(log: Seq<CaptureOp>) -> nat
    decreases log.len(),
{
    if log.len() == 0 {
        0
    } else {
        let before = covered(log.drop_last());
        match log.last() {
            CaptureOp::MainWait { event } => match mark_of(log.drop_last(), event) {
                Mark::Side(n) if n > before => n as nat,
                _ => before,
            },
            _ => before,
        }
    }
}

/// A later point of the log has as many side operations or more.
proof fn lemma_side_ops_grow(log: Seq<CaptureOp>, a: int, b: int)
    requires
        0 <= a <= b <= log.len(),
    ensures
        side_ops(log.take(a)) <= side_ops(log.take(b)),
    decreases b - a,
{
    if a < b {
        assert(log.take(b).drop_last() =~= log.take(b - 1));
        lemma_side_ops_grow(log, a, b - 1);
    }
}

/// Every operation of the side stream counts one.
proof fn lemma_side_op_counts(log: Seq<CaptureOp>, i: int)
    requires
        0 <= i < log.len(),
        log[i] is SideOp,
    ensures
        side_ops(log.take(i + 1)) == side_ops(log.take(i)) + 1,
{
    assert(log.take(i + 1).drop_last() =~= log.take(i));
    assert(log.take(i + 1).last() == log[i]);
}

/// An event's mark is that of its last record.
proof fn lemma_mark(log: Seq<CaptureOp>, event: usize)
    requires
        side_ops(log) <= u64::MAX,
    ensures
        forall|r: int| #[trigger]
            stands(log, r, event) ==> mark_of(log, event) == Mark::Side(
                side_ops(log.take(r)) as u64,
            ),
        mark_of(log, event) matches Mark::Side(n) ==> exists|r: int| #[trigger]
            stands(log, r, event) && n == side_ops(log.take(r)),
    decreases log.len(),
{
    reveal(stands);
    if log.len() > 0 {
        let p = log.drop_last();
        let last = log.len() - 1;
        lemma_mark(p, event);
        assert(log.take(last) =~= p);
        if marks(log.last(), event) {
            assert forall|r: int| #[trigger] stands(log, r, event) implies r == last by {
                if r < last {
                    assert(!marks(log[last], event));
                }
            }
            if mark_of(log, event) is Side {
                assert(stands(log, last, event));
            }
        } else {
            assert forall|r: int| #[trigger] stands(log, r, event) implies stands(p, r, event)
                && p.take(r) == log.take(r) by {
                assert(r != last);
                assert(p.take(r) =~= log.take(r));
                assert forall|k: int| r < k < p.len() implies !marks(#[trigger] p[k], event) by {
                    assert(p[k] == log[k]);
                }
            }
            if mark_of(log, event) is Side {
                let r = choose|r: int| #[trigger]
                    stands(p, r, event) && mark_of(p, event)->Side_0 == side_ops(p.take(r));
                assert(p.take(r) =~= log.take(r));
                assert forall|k: int| r < k < log.len() implies !marks(
                    #[trigger] log[k],
                    event,
                ) by {
                    if k < last {
                        assert(p[k] == log[k]);
                    }
                }
                assert(stands(log, r, event));
            }
        }
    }
}

/// What the log said before its last operation about being joined back, it still says.
proof fn lemma_joined_before(log: Seq<CaptureOp>, i: int)
    requires
        log.len() > 0,
    ensures
        joined_back(log.drop_last(), i) ==> joined_back(log, i),
        joined_back(log, i) ==> joined_back(log.drop_last(), i) || log.last() is MainWait,
{
    reveal(joined_back);
    let p = log.drop_last();
    if joined_back(p, i) {
        let (r, w, event) = choose|r: int, w: int, event: usize|
            i < r < w < p.len() && #[trigger] stands(p.take(w), r, event) && #[trigger] p[w] == (
            CaptureOp::MainWait { event });
        lemma_stands_in(p.take(w), r, event);
        assert(p.take(w) =~= log.take(w));
        assert(log[w] == p[w]);
    }
    if joined_back(log, i) && !(log.last() is MainWait) {
        let (r, w, event) = choose|r: int, w: int, event: usize|
            i < r < w < log.len() && #[trigger] stands(log.take(w), r, event) && #[trigger] log[w]
                == (CaptureOp::MainWait { event });
        lemma_stands_in(log.take(w), r, event);
        assert(w < p.len());
        assert(p.take(w) =~= log.take(w));
        assert(log[w] == p[w]);
    }
}

/// No wait covers more operations than there are.
proof fn lemma_covered_within(log: Seq<CaptureOp>)
    requires
        side_ops(log) <= u64::MAX,
    ensures
        covered(log) <= side_ops(log),
    decreases log.len(),
{
    if log.len() > 0 {
        let p = log.drop_last();
        lemma_covered_within(p);
        if let CaptureOp::MainWait { event } = log.last() {
            lemma_mark(p, event);
            if mark_of(p, event) is Side {
                let r = choose|r: int| #[trigger]
                    stands(p, r, event) && mark_of(p, event)->Side_0 == side_ops(p.take(r));
                lemma_stands_in(p, r, event);
                lemma_side_ops_grow(p, r, p.len() as int);
                assert(p.take(p.len() as int) =~= p);
            }
        }
    }
}

/// **The count says which work is joined back**: the side stream's first `covered` operations, and
/// no other.
proof fn lemma_covered(log: Seq<CaptureOp>, i: int)
    requires
        side_ops(log) <= u64::MAX,
        0 <= i < log.len(),
        log[i] is SideOp,
    ensures
        joined_back(log, i) <==> side_ops(log.take(i + 1)) <= covered(log),
    decreases log.len(),
{
    let p = log.drop_last();
    if i < log.len() - 1 {
        assert(p[i] == log[i]);
        lemma_covered(p, i);
    }
    lemma_covered_within(p);
    lemma_covered_at(log, i);
}

/// A record that stands is one of the log.
proof fn lemma_stands_in(log: Seq<CaptureOp>, r: int, event: usize)
    requires
        stands(log, r, event),
    ensures
        0 <= r < log.len(),
{
    reveal(stands);
}

/// The last operation is not joined back: nothing stands behind it.
proof fn lemma_last_is_open(log: Seq<CaptureOp>)
    ensures
        !joined_back(log, log.len() - 1),
{
    reveal(joined_back);
}

/// A wait for a record that stands joins back what is before the record.
proof fn lemma_wait_joins(log: Seq<CaptureOp>, i: int, r: int, event: usize)
    requires
        log.len() > 0,
        log.last() == (CaptureOp::MainWait { event }),
        stands(log.drop_last(), r, event),
        i < r,
    ensures
        joined_back(log, i),
{
    reveal(joined_back);
    lemma_stands_in(log.drop_last(), r, event);
    let last = log.len() - 1;
    assert(log.take(last) =~= log.drop_last());
    assert(stands(log.take(last), r, event) && log[last] == (CaptureOp::MainWait { event }));
}

/// What only the last operation joined back, it joined by a record that stands.
proof fn lemma_joined_by_last(log: Seq<CaptureOp>, i: int, event: usize) -> (r: int)
    requires
        log.len() > 0,
        log.last() == (CaptureOp::MainWait { event }),
        joined_back(log, i),
        !joined_back(log.drop_last(), i),
    ensures
        i < r,
        stands(log.drop_last(), r, event),
{
    reveal(joined_back);
    let p = log.drop_last();
    let last = log.len() - 1;
    let (r, w, e) = choose|r: int, w: int, e: usize|
        i < r < w < log.len() && #[trigger] stands(log.take(w), r, e) && #[trigger] log[w] == (
        CaptureOp::MainWait { event: e });
    assert(log.take(last) =~= p);
    lemma_stands_in(log.take(w), r, e);
    if w < last {
        assert(p.take(w) =~= log.take(w));
        assert(stands(p.take(w), r, e) && p[w] == (CaptureOp::MainWait { event: e }));
    }
    r
}

/// [`lemma_covered`] at one place, from what holds before the last operation.
proof fn lemma_covered_at(log: Seq<CaptureOp>, i: int)
    requires
        0 <= i < log.len(),
        side_ops(log) <= u64::MAX,
        log[i] is SideOp,
        covered(log.drop_last()) <= side_ops(log.drop_last()),
        i < log.len() - 1 ==> (joined_back(log.drop_last(), i) <==> side_ops(
            log.drop_last().take(i + 1),
        ) <= covered(log.drop_last())),
    ensures
        joined_back(log, i) <==> side_ops(log.take(i + 1)) <= covered(log),
{
    let p = log.drop_last();
    lemma_joined_before(log, i);
    if i == log.len() - 1 {
        lemma_last_is_open(log);
        assert(log.take(i + 1) =~= log);
    } else {
        assert(p.take(i + 1) =~= log.take(i + 1));
        if let CaptureOp::MainWait { event } = log.last() {
            lemma_covered_by_wait(log, i, event);
        }
    }
}

/// [`lemma_covered_at`], where the last operation is a wait of the main stream.
proof fn lemma_covered_by_wait(log: Seq<CaptureOp>, i: int, event: usize)
    requires
        0 <= i < log.len() - 1,
        side_ops(log) <= u64::MAX,
        log[i] is SideOp,
        log.last() == (CaptureOp::MainWait { event }),
        log.take(i + 1) == log.drop_last().take(i + 1),
        joined_back(log.drop_last(), i) ==> joined_back(log, i),
        joined_back(log.drop_last(), i) <==> side_ops(log.take(i + 1)) <= covered(log.drop_last()),
    ensures
        joined_back(log, i) <==> side_ops(log.take(i + 1)) <= covered(log),
{
    let p = log.drop_last();
    lemma_mark(p, event);
    if joined_back(log, i) && !joined_back(p, i) {
        let r = lemma_joined_by_last(log, i, event);
        lemma_stands_in(p, r, event);
        lemma_side_ops_grow(p, i + 1, r);
        // The record's count fits its 64 bits.
        lemma_side_ops_grow(p, r, p.len() as int);
        assert(p.take(p.len() as int) =~= p);
    }
    if side_ops(log.take(i + 1)) <= covered(log) && !joined_back(p, i) {
        let r = choose|r: int| #[trigger]
            stands(p, r, event) && mark_of(p, event)->Side_0 == side_ops(p.take(r));
        lemma_stands_in(p, r, event);
        if r <= i {
            lemma_side_ops_grow(p, r, i);
            lemma_side_op_counts(p, i);
        }
        lemma_wait_joins(log, i, r, event);
    }
}

/// The side stream's last operation is there, if it has any.
proof fn lemma_last_side_op(log: Seq<CaptureOp>) -> (i: int)
    requires
        side_ops(log) > 0,
    ensures
        0 <= i < log.len(),
        log[i] is SideOp,
        side_ops(log.take(i + 1)) == side_ops(log),
    decreases log.len(),
{
    let p = log.drop_last();
    if log.last() is SideOp {
        assert(log.take(log.len() as int) =~= log);
        log.len() - 1
    } else {
        let i = lemma_last_side_op(p);
        assert(p.take(i + 1) =~= log.take(i + 1));
        i
    }
}

/// **All is joined back exactly when the count reached the last operation.**
proof fn lemma_all_joined(log: Seq<CaptureOp>)
    requires
        side_ops(log) <= u64::MAX,
    ensures
        all_joined(log) <==> covered(log) == side_ops(log),
{
    lemma_covered_within(log);
    if all_joined(log) && side_ops(log) > 0 {
        let i = lemma_last_side_op(log);
        lemma_covered(log, i);
    }
    if covered(log) == side_ops(log) {
        assert forall|i: int|
            0 <= i < log.len() && (#[trigger] log[i]) is SideOp implies joined_back(log, i) by {
            lemma_covered(log, i);
            lemma_side_ops_grow(log, i + 1, log.len() as int);
            assert(log.take(log.len() as int) =~= log);
        }
    }
}

/// What one more operation does to the three numbers.
proof fn lemma_one_more(log: Seq<CaptureOp>, op: CaptureOp)
    ensures
        side_ops(log.push(op)) == side_ops(log) + if op is SideOp {
            1nat
        } else {
            0
        },
        !(op is MainWait) ==> covered(log.push(op)) == covered(log),
        op matches CaptureOp::MainWait { event } ==> covered(log.push(op)) == match mark_of(
            log,
            event,
        ) {
            Mark::Side(n) if n > covered(log) => n as nat,
            _ => covered(log),
        },
        forall|e: usize| #[trigger]
            mark_of(log.push(op), e) == if marks(op, e) {
                match op {
                    CaptureOp::Recorded { side: true, .. } => Mark::Side(side_ops(log) as u64),
                    CaptureOp::Recorded { .. } => Mark::Main,
                    _ => Mark::Unset,
                }
            } else {
                mark_of(log, e)
            },
{
    let more = log.push(op);
    assert(more.drop_last() =~= log);
    assert(more.last() == op);
    assert forall|e: usize| #[trigger]
        mark_of(more, e) == if marks(op, e) {
            match op {
                CaptureOp::Recorded { side: true, .. } => Mark::Side(side_ops(log) as u64),
                CaptureOp::Recorded { .. } => Mark::Main,
                _ => Mark::Unset,
            }
        } else {
            mark_of(log, e)
        } by {}
}

/// The numbers of an open capture.
struct Tally {
    /// What each event stands for, by its number; one past the end is unset.
    marks: Vec<Mark>,
    side_ops: u64,
    covered: u64,
    /// The recording calls so far.
    calls: u64,
    /// The capture can end in no graph any more.
    lost: bool,
    log: Ghost<Seq<CaptureOp>>,
}

impl Tally {
    /// What event `e` stands for.
    spec fn mark(self, e: usize) -> Mark {
        if e < self.marks@.len() {
            self.marks@[e as int]
        } else {
            Mark::Unset
        }
    }

    /// The numbers are those of the log.
    spec fn wf(self) -> bool {
        &&& self.side_ops == side_ops(self.log@)
        &&& self.covered == covered(self.log@)
        &&& forall|e: usize| #[trigger] mark_of(self.log@, e) == self.mark(e)
    }

    fn empty() -> (r: Tally)
        ensures
            r.wf(),
            r.log@ == Seq::<CaptureOp>::empty(),
            r.calls == 0 && !r.lost,
    {
        Tally {
            marks: Vec::new(),
            side_ops: 0,
            covered: 0,
            calls: 0,
            lost: false,
            log: Ghost(Seq::empty()),
        }
    }

    /// Event `event` stands for `m`.
    fn set_mark(&mut self, event: usize, m: Mark)
        ensures
            final(self).side_ops == old(self).side_ops && final(self).covered == old(self).covered,
            final(self).calls == old(self).calls && final(self).lost == old(self).lost,
            final(self).log == old(self).log,
            event < final(self).marks@.len() || m is Unset,
            forall|e: usize| #[trigger]
                final(self).mark(e) == if e == event {
                    m
                } else {
                    old(self).mark(e)
                },
    {
        if event >= self.marks.len() {
            if matches!(m, Mark::Unset) {
                return;
            }
            while self.marks.len() < event
                invariant
                    self.marks@.len() <= event,
                    old(self).marks@.len() <= self.marks@.len(),
                    self.side_ops == old(self).side_ops && self.covered == old(self).covered,
                    self.calls == old(self).calls && self.lost == old(self).lost,
                    self.log == old(self).log,
                    forall|e: int|
                        0 <= e < self.marks@.len() ==> #[trigger] self.marks@[e] == if e < old(
                            self,
                        ).marks@.len() {
                            old(self).marks@[e]
                        } else {
                            Mark::Unset
                        },
                decreases event - self.marks@.len(),
            {
                self.marks.push(Mark::Unset);
            }
            self.marks.push(m);
        } else {
            self.marks.set(event, m);
        }
    }
}

/// **One open capture.** The side stream is the runtime's second stream, which a capture may fork
/// onto and must join back before it ends.
pub struct CaptureBook {
    tally: Tally,
}

impl CaptureBook {
    #[verifier::type_invariant]
    spec fn wf(&self) -> bool {
        self.tally.wf()
    }

    /// What happened in the capture, in its order.
    pub closed spec fn log(&self) -> Seq<CaptureOp> {
        self.tally.log@
    }

    /// How many recording calls it has.
    pub closed spec fn calls(&self) -> nat {
        self.tally.calls as nat
    }

    /// It can end in no graph any more.
    pub closed spec fn lost(&self) -> bool {
        self.tally.lost
    }

    /// Event `event` was recorded in this capture, and its last record call succeeded.
    pub closed spec fn recorded_here(&self, event: usize) -> bool {
        !(mark_of(self.tally.log@, event) is Unset)
    }

    /// A capture in which nothing happened.
    #[allow(clippy::new_without_default, reason = "a type with an invariant has no Default: lint rule capability-hygiene")]
    pub fn new() -> (r: CaptureBook)
        ensures
            r.log() == Seq::<CaptureOp>::empty(),
            r.calls() == 0,
            !r.lost(),
    {
        CaptureBook { tally: Tally::empty() }
    }

    /// The numbers, taken out for a change.
    fn out(&mut self) -> (t: Tally)
        ensures
            t == old(self).tally,
            t.wf(),
    {
        proof {
            use_type_invariant(&*self);
        }
        let mut t = Tally::empty();
        core::mem::swap(&mut self.tally, &mut t);
        t
    }

    /// **A record call of event `event` was made**, on the side stream (`side`) or the main one;
    /// `ok`: it succeeded.
    pub fn recorded(&mut self, event: usize, side: bool, ok: bool)
        ensures
            final(self).log() == old(self).log().push(
                if ok {
                    CaptureOp::Recorded { event, side }
                } else {
                    CaptureOp::Failed { event }
                },
            ),
            final(self).calls() == old(self).calls() && final(self).lost() == old(self).lost(),
    {
        let mut t = self.out();
        let ghost was_t = t;
        let ghost was = t.log@;
        let m = if !ok {
            Mark::Unset
        } else if side {
            Mark::Side(t.side_ops)
        } else {
            Mark::Main
        };
        t.set_mark(event, m);
        let ghost set = t;
        t.log = Ghost(
            was.push(
                if ok {
                    CaptureOp::Recorded { event, side }
                } else {
                    CaptureOp::Failed { event }
                },
            ),
        );
        proof {
            lemma_one_more(was, t.log@.last());
            assert forall|e: usize| #[trigger] mark_of(t.log@, e) == t.mark(e) by {
                assert(mark_of(was, e) == was_t.mark(e));
                assert(set.mark(e) == if e == event {
                    m
                } else {
                    was_t.mark(e)
                });
            }
        }
        self.tally = t;
    }

    /// **Whether a wait for event `event` may be captured**: it was recorded in this capture. A
    /// wait for any other would tie the graph to work outside it.
    pub fn may_wait(&self, event: usize) -> (r: bool)
        ensures
            r == self.recorded_here(event),
    {
        proof {
            use_type_invariant(self);
        }
        event < self.tally.marks.len() && !matches!(self.tally.marks[event], Mark::Unset)
    }

    /// **The main stream was made to wait for event `event`.**
    pub fn main_waited(&mut self, event: usize)
        ensures
            final(self).log() == old(self).log().push(CaptureOp::MainWait { event }),
            final(self).calls() == old(self).calls() && final(self).lost() == old(self).lost(),
    {
        let mut t = self.out();
        let ghost was_t = t;
        let ghost was = t.log@;
        if event < t.marks.len() {
            if let Mark::Side(n) = t.marks[event] {
                if n > t.covered {
                    t.covered = n;
                }
            }
        }
        t.log = Ghost(was.push(CaptureOp::MainWait { event }));
        proof {
            lemma_one_more(was, CaptureOp::MainWait { event });
            assert(mark_of(was, event) == was_t.mark(event));
            assert forall|e: usize| #[trigger] mark_of(t.log@, e) == t.mark(e) by {
                assert(mark_of(was, e) == was_t.mark(e));
            }
        }
        self.tally = t;
    }

    /// **A launch or a wait was added to the side stream.** After 2^64 of them the capture is lost.
    pub fn side_op(&mut self)
        ensures
            final(self).calls() == old(self).calls(),
            !final(self).lost() ==> final(self).log() == old(self).log().push(CaptureOp::SideOp),
            old(self).lost() ==> final(self).lost(),
    {
        let mut t = self.out();
        let ghost was_t = t;
        let ghost was = t.log@;
        if t.side_ops == u64::MAX {
            t.lost = true;
        } else {
            t.side_ops += 1;
            t.log = Ghost(was.push(CaptureOp::SideOp));
            proof {
                lemma_one_more(was, CaptureOp::SideOp);
                assert forall|e: usize| #[trigger] mark_of(t.log@, e) == t.mark(e) by {
                    assert(mark_of(was, e) == was_t.mark(e));
                }
            }
        }
        self.tally = t;
    }

    /// **A recording call took effect and added `nodes` nodes to the graph.** Its number, counted
    /// from 0 in the order of the calls. `None` when it added none, for every replay of the graph
    /// would leave that call out: the capture is lost.
    pub fn took_effect(&mut self, nodes: usize) -> (r: Option<u64>)
        ensures
            final(self).log() == old(self).log(),
            r matches Some(n) ==> nodes > 0 && n == old(self).calls() && final(self).calls() == n
                + 1 && final(self).lost() == old(self).lost(),
            r is None ==> final(self).lost() && final(self).calls() == old(self).calls(),
            nodes > 0 && old(self).calls() < u64::MAX ==> r is Some,
    {
        let mut t = self.out();
        let r = if nodes == 0 || t.calls == u64::MAX {
            t.lost = true;
            None
        } else {
            let n = t.calls;
            t.calls = n + 1;
            Some(n)
        };
        self.tally = t;
        r
    }

    /// **Whether the capture may end in a graph**: every recording call left a node, and all work
    /// of the side stream is joined back.
    pub fn makes_a_graph(&self) -> (r: bool)
        ensures
            r == (!self.lost() && all_joined(self.log())),
    {
        proof {
            use_type_invariant(self);
            lemma_all_joined(self.tally.log@);
        }
        !self.tally.lost && self.tally.covered == self.tally.side_ops
    }
}

// --------------------------------------------------------------------------------------- kernels
/// The slots of a launch by kind, bit `i` for slot `i`.
#[derive(Clone, Copy)]
pub struct SlotMasks {
    /// The slots that hold a device pointer.
    pub pointers: u64,
    /// The slots that hold 8 bytes.
    pub wide: u64,
}

/// What a registry says of a kernel.
pub ghost struct KernelFacts {
    /// Each parameter's size in bytes.
    pub sizes: Seq<usize>,
    /// The kinds on which all its launches agreed; `None` before the first.
    pub agreed: Option<SlotMasks>,
}

struct KernelRow {
    sizes: Vec<usize>,
    agreed: Option<SlotMasks>,
}

/// **The kernels of one runtime, by number.**
pub struct Registry {
    rows: Vec<KernelRow>,
}

/// A launch that pushed slots of the sizes `pushed` hands over exactly the parameters `sizes`.
pub closed spec fn fits(sizes: Seq<usize>, pushed: Seq<u32>) -> bool {
    &&& pushed.len() == sizes.len()
    &&& forall|i: int| 0 <= i < sizes.len() ==> sizes[i] == #[trigger] pushed[i]
}

/// What two sets of kinds agree on.
pub closed spec fn both(a: Option<SlotMasks>, b: SlotMasks) -> SlotMasks {
    match a {
        Some(a) => SlotMasks { pointers: a.pointers & b.pointers, wide: a.wide & b.wide },
        None => b,
    }
}

impl Registry {
    /// Each kernel's facts, by its number.
    pub closed spec fn view(&self) -> Seq<KernelFacts> {
        self.rows@.map_values(|r: KernelRow| KernelFacts { sizes: r.sizes@, agreed: r.agreed })
    }

    /// No kernel yet.
    #[allow(clippy::new_without_default, reason = "a book is begun by name, as the other books here")]
    pub fn new() -> (r: Registry)
        ensures
            r.view() == Seq::<KernelFacts>::empty(),
    {
        let r = Registry { rows: Vec::new() };
        assert(r.view() =~= Seq::<KernelFacts>::empty());
        r
    }

    /// **One more kernel**, with its parameters' sizes. Its number.
    pub fn register(&mut self, sizes: Vec<usize>) -> (at: usize)
        ensures
            at == old(self).view().len(),
            final(self).view() == old(self).view().push(
                KernelFacts { sizes: sizes@, agreed: None },
            ),
    {
        let at = self.rows.len();
        self.rows.push(KernelRow { sizes, agreed: None });
        assert(self.view() =~= old(self).view().push(KernelFacts { sizes: sizes@, agreed: None }));
        at
    }

    /// **Whether a launch of kernel `at` whose slots have the sizes `pushed` may go to the
    /// vendor**: one slot for each parameter, each of exactly its size.
    pub fn may_launch(&self, at: usize, pushed: &[u32]) -> (r: bool)
        ensures
            r == (at < self.view().len() && fits(self.view()[at as int].sizes, pushed@)),
    {
        if at >= self.rows.len() {
            return false;
        }
        let sizes = &self.rows[at].sizes;
        if sizes.len() != pushed.len() {
            return false;
        }
        for i in 0..sizes.len()
            invariant
                sizes@.len() == pushed@.len(),
                at < self.view().len() && self.view()[at as int].sizes == sizes@,
                forall|j: int| 0 <= j < i ==> sizes@[j] == #[trigger] pushed@[j],
        {
            if sizes[i] != pushed[i] as usize {
                return false;
            }
        }
        true
    }

    /// **The vendor accepted a launch of kernel `at` with slots of these kinds.** The agreed kinds
    /// only ever shrink.
    pub fn launched(&mut self, at: usize, slots: SlotMasks)
        ensures
            final(self).view() == if at < old(self).view().len() {
                old(self).view().update(
                    at as int,
                    KernelFacts {
                        agreed: Some(both(old(self).view()[at as int].agreed, slots)),
                        ..old(self).view()[at as int]
                    },
                )
            } else {
                old(self).view()
            },
    {
        if at < self.rows.len() {
            let agreed = match self.rows[at].agreed {
                Some(a) => SlotMasks {
                    pointers: a.pointers & slots.pointers,
                    wide: a.wide & slots.wide,
                },
                None => slots,
            };
            self.rows[at].agreed = Some(agreed);
        }
        assert(self.view() =~= if at < old(self).view().len() {
            old(self).view().update(
                at as int,
                KernelFacts {
                    agreed: Some(both(old(self).view()[at as int].agreed, slots)),
                    ..old(self).view()[at as int]
                },
            )
        } else {
            old(self).view()
        });
    }

    /// The kinds on which the launches of kernel `at` agreed; `None` before the first, and for no
    /// kernel.
    pub fn agreed(&self, at: usize) -> (r: Option<SlotMasks>)
        ensures
            r == if at < self.view().len() {
                self.view()[at as int].agreed
            } else {
                None
            },
    {
        if at < self.rows.len() {
            self.rows[at].agreed
        } else {
            None
        }
    }

    /// The sizes of kernel `at`'s parameters; `None` for no kernel.
    pub fn sizes(&self, at: usize) -> (r: Option<&[usize]>)
        ensures
            r is Some <==> at < self.view().len(),
            r matches Some(s) ==> s@ == self.view()[at as int].sizes,
    {
        if at < self.rows.len() {
            Some(self.rows[at].sizes.as_slice())
        } else {
            None
        }
    }
}

// ------------------------------------------------------------------------------------------ ring
/// **Whose turn it is**: `count` pieces from piece `first` on take the next `bytes` bytes, each a
/// whole piece but for the last.
#[derive(Clone, Copy)]
pub struct Turn {
    /// The first piece.
    pub first: usize,
    /// How many pieces.
    pub count: usize,
    /// How many bytes they take together.
    pub bytes: usize,
}

/// **The pieces of a load's pinned ring**, which take a send's bytes in turn, a few at a time.
pub struct RingBook {
    pieces: usize,
    size: usize,
    hands: usize,
    next: usize,
    lost: bool,
}

impl RingBook {
    #[verifier::type_invariant]
    spec fn wf(&self) -> bool {
        self.next < self.pieces && self.size > 0 && self.hands > 0
    }

    /// How many pieces it has.
    pub closed spec fn pieces(&self) -> nat {
        self.pieces as nat
    }

    /// The bytes of a piece.
    pub closed spec fn size(&self) -> nat {
        self.size as nat
    }

    /// How many pieces are filled at once.
    pub closed spec fn hands(&self) -> nat {
        self.hands as nat
    }

    /// The piece that takes the next bytes: of all, the one sent the longest ago.
    pub closed spec fn next(&self) -> int {
        self.next as int
    }

    /// A send did not finish, so a copy that no event covers may still use a piece.
    pub closed spec fn lost(&self) -> bool {
        self.lost
    }

    /// A ring of `pieces` pieces of `size` bytes, `hands` of them filled at once; `None` when one
    /// of these is 0.
    pub fn new(pieces: usize, size: usize, hands: usize) -> (r: Option<RingBook>)
        ensures
            r is Some <==> pieces > 0 && size > 0 && hands > 0,
            r matches Some(x) ==> x.pieces() == pieces && x.size() == size && x.hands() == hands
                && x.next() == 0 && !x.lost(),
    {
        if pieces == 0 || size == 0 || hands == 0 {
            return None;
        }
        Some(RingBook { pieces, size, hands, next: 0, lost: false })
    }

    /// The bytes of a piece, for the caller.
    pub fn piece_bytes(&self) -> (r: usize)
        ensures
            r == self.size() && r > 0,
    {
        proof {
            use_type_invariant(self);
        }
        self.size
    }

    /// **A send begins.** `false` when an earlier one did not finish. Until [`RingBook::finish`]
    /// the ring counts as lost.
    pub fn begin(&mut self) -> (r: bool)
        ensures
            r == !old(self).lost(),
            final(self).lost(),
            final(self).pieces() == old(self).pieces() && final(self).size() == old(self).size(),
            final(self).hands() == old(self).hands() && final(self).next() == old(self).next(),
    {
        proof {
            use_type_invariant(&*self);
        }
        let r = !self.lost;
        self.lost = true;
        r
    }

    /// **Who takes the next bytes of the `left` that a send still has.** No piece twice in one
    /// turn, as many bytes as the pieces hold or all that are left, and no piece that would get
    /// none.
    pub fn turn(&self, left: usize) -> (t: Turn)
        ensures
            t.first == self.next(),
            t.first + t.count <= self.pieces() && t.count <= self.hands(),
            t.bytes <= left && t.bytes <= t.count * self.size(),
            t.bytes < left ==> t.bytes == t.count * self.size(),
            left > 0 ==> t.count > 0 && t.bytes > (t.count - 1) * self.size(),
            left == 0 ==> t.count == 0 && t.bytes == 0,
    {
        proof {
            use_type_invariant(self);
        }
        if left == 0 {
            return Turn { first: self.next, count: 0, bytes: 0 };
        }
        let free = self.pieces - self.next;
        let most = if self.hands < free {
            self.hands
        } else {
            free
        };
        // The pieces that `left` bytes would fill, the last perhaps in part.
        let full = (left - 1) / self.size;
        proof {
            let (rest, size) = (left - 1, self.size as int);
            lemma_fundamental_div_mod(rest, size);
            lemma_mul_is_commutative(size, full as int);
            lemma_mul_is_distributive_add_other_way(size, full as int, 1);
            lemma_mul_is_distributive_sub_other_way(size, most as int, 1);
            lemma_mul_inequality(1, size, full as int);
            if full >= most {
                lemma_mul_inequality(most as int, full as int, size);
            }
        }
        if full < most {
            Turn { first: self.next, count: full + 1, bytes: left }
        } else {
            Turn { first: self.next, count: most, bytes: most * self.size }
        }
    }

    /// **The copies of a turn of `count` pieces are queued**: the piece behind them is next.
    pub fn sent(&mut self, count: usize)
        ensures
            final(self).next() == if old(self).next() + count < old(self).pieces() {
                old(self).next() + count
            } else {
                0
            },
            final(self).pieces() == old(self).pieces() && final(self).size() == old(self).size(),
            final(self).hands() == old(self).hands() && final(self).lost() == old(self).lost(),
    {
        proof {
            use_type_invariant(&*self);
        }
        self.next = if count < self.pieces - self.next {
            self.next + count
        } else {
            0
        };
    }

    /// **The send finished**: each of its copies is queued with its event behind it.
    pub fn finish(&mut self)
        ensures
            !final(self).lost(),
            final(self).pieces() == old(self).pieces() && final(self).size() == old(self).size(),
            final(self).hands() == old(self).hands() && final(self).next() == old(self).next(),
    {
        proof {
            use_type_invariant(&*self);
        }
        self.lost = false;
    }
}

} // verus!
