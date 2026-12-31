//! **One GPU's life** ([`Life`]): the log of what happened, whether it may go on, and the books of
//! its graphs and communicators.
use super::comms::{AbortSeen, Comms};
use super::graphs::Graphs;
use super::health::*;
use super::*;

mod statement;

verus! {

/// **A wait came back and found that nothing of GPU `gpu` runs**, when its log had `at` acts. Only
/// the trusted leaf makes one, right after the driver said so.
pub tracked struct WaitedOk {
    ghost gpu: int,
    ghost at: nat,
}

impl WaitedOk {
    /// Whose wait it was.
    pub closed spec fn gpu(self) -> int {
        self.gpu
    }

    /// How many acts the log had when the driver said it.
    pub closed spec fn at(self) -> nat {
        self.at
    }
}

/// **GPU `gpu` was at rest after act `at`.** It allows a free only while nothing was handed to the
/// driver since ([`Life::is_quiet`]).
pub tracked struct Quiet {
    ghost gpu: int,
    ghost at: nat,
}

/// What a close does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plan {
    /// It waits a last time, and frees everything once that wait found the GPU at rest.
    Teardown,
    /// It waits for nothing and frees nothing: work, or a thread inside the library, may still use
    /// what would be freed.
    GiveUp,
}

/// All that happened, which only the proofs have, and the one thing that a call asks of it.
struct LifeLog {
    acts: Ghost<Seq<DeviceAct>>,
    /// Gathered copies wait to be handed over.
    waiting: bool,
}

impl View for LifeLog {
    type V = Seq<DeviceAct>;

    closed spec fn view(&self) -> Seq<DeviceAct> {
        self.acts@
    }
}

impl LifeLog {
    /// The log with one more act, which leaves what waits as it was.
    fn then(self, Ghost(a): Ghost<DeviceAct>) -> (r: LifeLog)
        ensures
            r@ == self@.push(a) && r.waiting == self.waiting,
    {
        LifeLog { acts: Ghost(self.acts@.push(a)), waiting: self.waiting }
    }
}

/// One GPU's life.
pub struct Life {
    health: DeviceHealth,
    graphs: Graphs,
    comms: Comms,
    /// Which GPU it is: the serial of its runtime, which no other of the process has.
    gpu: u64,
    log: LifeLog,
    /// The aborts of the session that it is in began, as far as was said here.
    began: Ghost<bool>,
}

/// The books of the graphs and communicators say what act `j` of the log did.
spec fn booked(log: Seq<DeviceAct>, graphs: Graphs, comms: Comms, j: int) -> bool {
    match log[j] {
        DeviceAct::Made { graph, comms: cs } => graph < graphs.next() && (unmade_since(
            log,
            j,
            log.len() as int,
            graph,
        ) || graphs.lives(graph, cs)),
        DeviceAct::Unmade { graph } => graph < graphs.next() && forall|cs: Seq<u64>|
            !#[trigger] graphs.lives(graph, cs),
        DeviceAct::Pinned { comms: cs } => forall|c: u64|
            cs.contains(c) ==> #[trigger] graphs.pins(c),
        DeviceAct::Ended { comm } => comm < comms.ended().len() && comms.ended()[comm as int],
        _ => true,
    }
}

/// `booked`, of every act.
#[verifier::opaque]
spec fn all_booked(log: Seq<DeviceAct>, graphs: Graphs, comms: Comms) -> bool {
    forall|j: int| 0 <= j < log.len() ==> #[trigger] booked(log, graphs, comms, j)
}

/// An act that says nothing of a graph or a communicator changes nothing in the books.
proof fn lemma_books_stay(log: Seq<DeviceAct>, a: DeviceAct, graphs: Graphs, comms: Comms)
    requires
        all_booked(log, graphs, comms),
        !(a is Made || a is Unmade || a is Pinned || a is Ended),
    ensures
        all_booked(log.push(a), graphs, comms),
{
    reveal(all_booked);
    let (l, n) = (log.push(a), log.len() as int);
    assert forall|j: int| 0 <= j < l.len() implies #[trigger] booked(l, graphs, comms, j) by {
        if j < n {
            assert(booked(log, graphs, comms, j) && l[j] == log[j]);
            if let DeviceAct::Made { graph, .. } = log[j] {
                lemma_unmade_grows(log, a, j, graph);
            }
        }
    }
}

/// What was destroyed stays destroyed.
proof fn lemma_unmade_grows(log: Seq<DeviceAct>, a: DeviceAct, j: int, graph: u64)
    requires
        0 <= j < log.len(),
    ensures
        unmade_since(log, j, log.len() as int, graph) ==> unmade_since(
            log.push(a),
            j,
            log.len() as int + 1,
            graph,
        ),
{
    reveal(unmade_since);
    if unmade_since(log, j, log.len() as int, graph) {
        let k = choose|k: int|
            j < k < log.len() && #[trigger] log[k] == (DeviceAct::Unmade { graph });
        assert(log.push(a)[k] == DeviceAct::Unmade { graph });
    }
}

/// **Books in which no graph may hold `comm` say that none does.**
proof fn lemma_unheld_by_books(log: Seq<DeviceAct>, graphs: Graphs, comms: Comms, comm: u64)
    requires
        all_booked(log, graphs, comms) && !graphs.holds(comm),
    ensures
        unheld(log, log.len() as int, comm),
{
    reveal(Graphs::holds);
    reveal(unheld);
    reveal(all_booked);
    let n = log.len() as int;
    assert forall|j: int| 0 <= j < n implies !#[trigger] holds_until(log, j, n, comm) by {
        assert(booked(log, graphs, comms, j));
        match log[j] {
            DeviceAct::Made { graph, comms: cs } => {
                if graphs.lives(graph, cs) {
                    assert(!cs.contains(comm));
                }
            },
            DeviceAct::Pinned { comms: cs } => {
                if cs.contains(comm) {
                    assert(graphs.pins(comm));
                }
            },
            _ => {},
        }
    }
}

/// What stops the longer log and did not stop the shorter one is its last act.
proof fn lemma_stops(log: Seq<DeviceAct>, a: DeviceAct)
    ensures
        stopped(log.push(a), log.len() as int + 1) ==> stopped(log, log.len() as int) && !(
        a is Entered && !lost_for_good(log)) || a is Lost || a is GaveUp || a is Began,
{
    let (l, n) = (log.push(a), log.len() as int);
    if stopped(l, n + 1) && !(a is Lost || a is GaveUp || a is Began) {
        let j = choose|j: int|
            0 <= j < n + 1 && ((#[trigger] l[j]) is Lost || l[j] is GaveUp || l[j] is Began
                && same_session(l, j, n + 1));
        assert(j < n && l[j] == log[j]);
        if l[j] is Began {
            assert(!(l[n] is Entered));
            assert forall|k: int| j < k < n implies !((#[trigger] log[k]) is Entered) by {
                assert(l[k] == log[k]);
            }
        } else {
            assert(lost_for_good(log));
        }
    }
}

/// Work was lost or the device was given up, which no new session mends.
spec fn lost_for_good(log: Seq<DeviceAct>) -> bool {
    exists|j: int| 0 <= j < log.len() && ((#[trigger] log[j]) is Lost || log[j] is GaveUp)
}

impl Life {
    /// Which GPU it is.
    pub closed spec fn gpu(&self) -> int {
        self.gpu as int
    }

    /// All that happened, in order.
    pub closed spec fn log(&self) -> Seq<DeviceAct> {
        self.log@
    }

    /// The aborts of its session began, as far as was said here.
    pub closed spec fn began(&self) -> bool {
        self.began@
    }

    /// Gathered copies wait to be handed over.
    pub closed spec fn waits(&self) -> bool {
        copies_wait(self.log@)
    }

    /// A capture is open.
    pub closed spec fn capturing(&self) -> bool {
        in_capture(self.log@)
    }

    /// What failed on it.
    pub closed spec fn health(&self) -> DeviceHealth {
        self.health
    }

    /// Its graphs.
    pub closed spec fn graphs(&self) -> Graphs {
        self.graphs
    }

    /// Its communicators.
    pub closed spec fn comms(&self) -> Comms {
        self.comms
    }

    /// Whether it may go on is as it was.
    pub closed spec fn same_health(&self, was: &Life) -> bool {
        self.health() == was.health() && self.gpu() == was.gpu() && self.began() == was.began()
    }

    /// Its graphs and communicators are as they were.
    pub closed spec fn same_books(&self, was: &Life) -> bool {
        self.graphs() == was.graphs() && self.comms() == was.comms()
    }

    /// Whether copies wait and whether a capture is open is as it was.
    pub closed spec fn same_open(&self, was: &Life) -> bool {
        self.waits() == was.waits() && self.capturing() == was.capturing()
    }

    /// It lost work, or it was given up.
    pub closed spec fn failed(&self) -> bool {
        self.health().lost() || self.health().given_up()
    }

    /// It was given up.
    pub closed spec fn given_up(&self) -> bool {
        self.health().given_up()
    }

    /// A graph may hold `comm`.
    pub closed spec fn holds(&self, comm: u64) -> bool {
        self.graphs().holds(comm)
    }

    /// Communicator `comm` was joined here and has not ended.
    pub closed spec fn is_open(&self, comm: u64) -> bool {
        comm < self.comms().ended().len() && !self.comms().ended()[comm as int]
    }

    /// The GPU has been at rest since `q` was made.
    pub closed spec fn is_quiet(&self, q: Quiet) -> bool {
        &&& q.gpu == self.gpu as int && 0 < q.at <= self.log@.len()
        &&& self.log@[q.at - 1] is Rested && none_handed(
            self.log@,
            q.at - 1,
            self.log@.len() as int,
        )
    }

    /// **The rules hold, and the books say what the log does.**
    #[verifier::type_invariant]
    pub closed spec fn inv(&self) -> bool {
        &&& keeps_rules(self.log@) && self.log.waiting == copies_wait(self.log@)
            && self.graphs.inv()
        &&& all_booked(self.log@, self.graphs, self.comms)
        &&& stopped(self.log@, self.log@.len() as int) ==> self.health.lost()
            || self.health.given_up() || self.began@
        &&& lost_for_good(self.log@) ==> self.health.lost() || self.health.given_up()
    }

    /// **The six rules hold of every GPU's life.**
    pub proof fn lemma_keeps_rules(tracked &self)
        ensures
            keeps_rules(self.log()),
    {
        use_type_invariant(self);
    }

    /// A GPU on which nothing happened yet. `gpu` is the serial of its runtime.
    pub fn new(gpu: u64) -> (r: Life)
        ensures
            r.gpu() == gpu && r.log().len() == 0 && !r.began() && !r.failed(),
            !r.waits() && !r.capturing(),
            r.graphs().next() == 0 && r.comms().ended().len() == 0,
            forall|graph: u64, cs: Seq<u64>| !#[trigger] r.graphs().lives(graph, cs),
            forall|comm: u64| !#[trigger] r.graphs().pins(comm),
    {
        proof {
            lemma_none();
            reveal(all_booked);
        }
        Life {
            health: DeviceHealth::new(),
            graphs: Graphs::new(),
            comms: Comms::new(),
            gpu,
            log: LifeLog { acts: Ghost(Seq::empty()), waiting: false },
            began: Ghost(false),
        }
    }

    /// Whether the GPU was given up.
    pub fn is_given_up(&self) -> (r: bool)
        ensures
            r == self.given_up(),
    {
        self.health.is_given_up()
    }

    /// Whether it answers nothing more: work that has tickets did not reach the driver.
    pub fn is_lost(&self) -> (r: bool)
        ensures
            r ==> self.failed(),
    {
        self.health.is_lost()
    }

    /// **Whether a call goes on**, with the flags as `seen`: one that hands nothing to the driver,
    /// such as a wait or a query.
    pub fn may_ask(&self, seen: &AbortFlags) -> (r: Result<(), NotLetThrough>)
        ensures
            r is Ok <==> !self.failed() && seen.down(),
    {
        self.health.may_go_on(seen)
    }

    /// **Whether a call that hands work to the driver is let through**, with the flags as `seen`.
    /// Flags never come down within a session, so the caller cannot have seen them down after the
    /// aborts began: that is what is asked of it.
    pub fn may_submit(&mut self, seen: &AbortFlags) -> (r: Result<(), NotLetThrough>)
        requires
            old(self).began() ==> !seen.down(),
        ensures
            r is Ok <==> !old(self).failed() && seen.down(),
            final(self).log() == if r is Ok {
                old(self).log().push(DeviceAct::Granted)
            } else {
                old(self).log()
            },
            final(self).same_but_log(old(self)),
    {
        proof {
            use_type_invariant(&*self);
        }
        let r = self.health.may_go_on(seen);
        proof {
            if r is Ok {
                let (l, a) = (self.log@, DeviceAct::Granted);
                lemma_next(l, a);
                lemma_books_stay(l, a, self.graphs, self.comms);
                lemma_stops(l, a);
                lemma_for_good(l, a);
                self.log.acts@ = l.push(a);
            }
        }
        r
    }

    /// **Whether what the driver said is done may be believed**, with the flags as `seen` after its
    /// answer.
    pub fn may_believe(&self, seen: &AbortFlagsAfter) -> (r: Result<(), NotLetThrough>)
        ensures
            r is Ok <==> !self.failed() && seen.down(),
    {
        self.health.may_believe(seen)
    }

    /// All but the log is as it was.
    pub closed spec fn same_but_log(&self, was: &Life) -> bool {
        self.same_health(was) && self.same_books(was) && self.same_open(was)
    }

    /// **Something is handed to the driver**, by a call let through now or before: from here on no
    /// earlier rest allows a free.
    pub fn handed(&mut self)
        ensures
            final(self).log() == old(self).log().push(DeviceAct::Handed)
                && final(self).same_but_log(old(self)),
    {
        proof {
            use_type_invariant(&*self);
            let (l, a) = (self.log@, DeviceAct::Handed);
            lemma_next(l, a);
            lemma_books_stay(l, a, self.graphs, self.comms);
            lemma_stops(l, a);
            lemma_for_good(l, a);
            self.log.acts@ = l.push(a);
        }
    }

    /// **A copy that was let through is gathered**: it waits, and from here on no earlier rest
    /// allows a free.
    pub fn gathered(&mut self)
        ensures
            final(self).log() == old(self).log().push(DeviceAct::Gathered),
            final(self).same_health(old(self)) && final(self).same_books(old(self)),
            final(self).waits() == waits_after(old(self).waits(), DeviceAct::Gathered),
            final(self).capturing() == captures_after(old(self).capturing(), DeviceAct::Gathered),
    {
        proof {
            use_type_invariant(&*self);
            let (l, a) = (self.log@, DeviceAct::Gathered);
            lemma_next(l, a);
            lemma_books_stay(l, a, self.graphs, self.comms);
            lemma_stops(l, a);
            lemma_for_good(l, a);
        }
        self.log = LifeLog { acts: Ghost(self.log@.push(DeviceAct::Gathered)), waiting: true };
    }

    /// **The copies that waited are handed to the driver.** They were let through when they were
    /// gathered, so nothing is asked again.
    pub fn sent(&mut self)
        ensures
            final(self).log() == old(self).log().push(DeviceAct::Sent),
            final(self).same_health(old(self)) && final(self).same_books(old(self)),
            final(self).waits() == waits_after(old(self).waits(), DeviceAct::Sent),
            final(self).capturing() == captures_after(old(self).capturing(), DeviceAct::Sent),
    {
        proof {
            use_type_invariant(&*self);
            let (l, a) = (self.log@, DeviceAct::Sent);
            lemma_next(l, a);
            lemma_books_stay(l, a, self.graphs, self.comms);
            lemma_stops(l, a);
            lemma_for_good(l, a);
        }
        self.log = LifeLog { acts: Ghost(self.log@.push(DeviceAct::Sent)), waiting: false };
    }

    /// The copies that waited are dropped: the driver did not take them. The caller also says that
    /// work was lost ([`Life::lose`]).
    pub fn dropped(&mut self)
        ensures
            final(self).log() == old(self).log().push(DeviceAct::Dropped),
            final(self).same_health(old(self)) && final(self).same_books(old(self)),
            final(self).waits() == waits_after(old(self).waits(), DeviceAct::Dropped),
            final(self).capturing() == captures_after(old(self).capturing(), DeviceAct::Dropped),
    {
        proof {
            use_type_invariant(&*self);
            let (l, a) = (self.log@, DeviceAct::Dropped);
            lemma_next(l, a);
            lemma_books_stay(l, a, self.graphs, self.comms);
            lemma_stops(l, a);
            lemma_for_good(l, a);
        }
        self.log = LifeLog { acts: Ghost(self.log@.push(DeviceAct::Dropped)), waiting: false };
    }

    /// **A capture opens**, let through as a whole ([`Life::may_submit`]).
    pub fn capture_opened(&mut self)
        ensures
            final(self).log() == old(self).log().push(DeviceAct::Opened),
            final(self).same_health(old(self)) && final(self).same_books(old(self)),
            final(self).waits() == waits_after(old(self).waits(), DeviceAct::Opened),
            final(self).capturing() == captures_after(old(self).capturing(), DeviceAct::Opened),
    {
        proof {
            use_type_invariant(&*self);
            let (l, a) = (self.log@, DeviceAct::Opened);
            lemma_next(l, a);
            lemma_books_stay(l, a, self.graphs, self.comms);
            lemma_stops(l, a);
            lemma_for_good(l, a);
            self.log.acts@ = l.push(a);
        }
    }

    /// **A collective is recorded into the open capture.** The capture was let through, so the
    /// collective is not asked for by itself.
    pub fn collected(&mut self)
        requires
            old(self).capturing(),
        ensures
            final(self).log() == old(self).log().push(DeviceAct::Collected),
            final(self).same_health(old(self)) && final(self).same_books(old(self)),
            final(self).waits() == waits_after(old(self).waits(), DeviceAct::Collected),
            final(self).capturing() == captures_after(old(self).capturing(), DeviceAct::Collected),
    {
        proof {
            use_type_invariant(&*self);
            let (l, a) = (self.log@, DeviceAct::Collected);
            lemma_next(l, a);
            lemma_books_stay(l, a, self.graphs, self.comms);
            lemma_stops(l, a);
            lemma_for_good(l, a);
            self.log.acts@ = l.push(a);
        }
    }

    /// The open capture ended without a graph, and nothing of it is left.
    pub fn capture_shut(&mut self)
        ensures
            final(self).log() == old(self).log().push(DeviceAct::Shut),
            final(self).same_health(old(self)) && final(self).same_books(old(self)),
            final(self).waits() == waits_after(old(self).waits(), DeviceAct::Shut),
            final(self).capturing() == captures_after(old(self).capturing(), DeviceAct::Shut),
    {
        proof {
            use_type_invariant(&*self);
            let (l, a) = (self.log@, DeviceAct::Shut);
            lemma_next(l, a);
            lemma_books_stay(l, a, self.graphs, self.comms);
            lemma_stops(l, a);
            lemma_for_good(l, a);
            self.log.acts@ = l.push(a);
        }
    }

    /// **A wait found the GPU at rest.** What it gives allows frees until something is handed to
    /// the driver. Copies that were gathered must have been handed over or dropped before it: a
    /// wait says nothing of what the driver does not know yet.
    pub fn rested(&mut self, Tracked(w): Tracked<WaitedOk>) -> (q: Tracked<Quiet>)
        requires
            w.gpu() == old(self).gpu() && w.at() == old(self).log().len(),
            !old(self).waits(),
        ensures
            final(self).is_quiet(q@),
            final(self).log() == old(self).log().push(DeviceAct::Rested)
                && final(self).same_but_log(old(self)),
    {
        proof {
            reveal(none_handed);
            use_type_invariant(&*self);
            let (l, a) = (self.log@, DeviceAct::Rested);
            lemma_next(l, a);
            lemma_books_stay(l, a, self.graphs, self.comms);
            lemma_stops(l, a);
            lemma_for_good(l, a);
            self.log.acts@ = l.push(a);
        }
        Tracked(Quiet { gpu: self.gpu as int, at: self.log@.len() })
    }

    /// Whether memory of this GPU may be freed at all: not once it was given up.
    pub fn may_free(&self) -> (r: bool)
        ensures
            r == !self.given_up(),
    {
        !self.health.is_given_up()
    }

    /// **Memory was freed**, since the GPU has been at rest since `q`.
    pub fn freed(&mut self, Tracked(q): Tracked<&Quiet>)
        requires
            old(self).is_quiet(*q),
        ensures
            final(self).is_quiet(*q),
            final(self).log() == old(self).log().push(DeviceAct::Freed) && final(self).same_but_log(
                old(self),
            ),
    {
        proof {
            reveal(none_handed);
            use_type_invariant(&*self);
            let (l, a) = (self.log@, DeviceAct::Freed);
            assert(l[q.at - 1] is Rested && at_rest(l, l.len() as int));
            lemma_next(l, a);
            lemma_books_stay(l, a, self.graphs, self.comms);
            lemma_stops(l, a);
            lemma_for_good(l, a);
            self.log.acts@ = l.push(a);
        }
    }

    /// Work that has tickets did not reach the driver: the GPU answers nothing more.
    pub fn lose(&mut self)
        ensures
            final(self).failed() && final(self).log() == old(self).log().push(DeviceAct::Lost),
            final(self).given_up() == old(self).given_up() && final(self).gpu() == old(self).gpu(),
            final(self).began() == old(self).began() && final(self).same_books(old(self))
                && final(self).same_open(old(self)),
    {
        proof {
            use_type_invariant(&*self);
        }
        self.health.lose();
        proof {
            let (l, a) = (self.log@, DeviceAct::Lost);
            lemma_next(l, a);
            lemma_books_stay(l, a, self.graphs, self.comms);
            self.log.acts@ = l.push(a);
        }
    }

    /// The GPU is given up: its work may still run, and nothing of it is freed any more.
    pub fn give_up(&mut self)
        ensures
            final(self).given_up() && final(self).failed() && final(self).log() == old(
                self,
            ).log().push(DeviceAct::GaveUp),
            final(self).gpu() == old(self).gpu() && final(self).began() == old(self).began(),
            final(self).same_books(old(self)) && final(self).same_open(old(self)),
    {
        proof {
            use_type_invariant(&*self);
        }
        self.health.give_up();
        proof {
            let (l, a) = (self.log@, DeviceAct::GaveUp);
            lemma_next(l, a);
            lemma_books_stay(l, a, self.graphs, self.comms);
            self.log.acts@ = l.push(a);
        }
    }

    /// **The aborts of its session began.** From here on the flags are up at every read, until the
    /// GPU enters another session.
    pub fn aborts_began(&mut self)
        ensures
            final(self).began() && final(self).log() == old(self).log().push(DeviceAct::Began),
            final(self).health() == old(self).health() && final(self).gpu() == old(self).gpu(),
            final(self).same_books(old(self)) && final(self).same_open(old(self)),
    {
        proof {
            use_type_invariant(&*self);
            self.began@ = true;
            let (l, a) = (self.log@, DeviceAct::Began);
            lemma_next(l, a);
            lemma_books_stay(l, a, self.graphs, self.comms);
            lemma_for_good(l, a);
            self.log.acts@ = l.push(a);
        }
    }

    /// **The GPU enters another session**, whose aborts did not begin. Refused once it joined a
    /// communicator, whose abort belongs to the session that it is in.
    pub fn enters(&mut self) -> (r: bool)
        ensures
            r ==> !final(self).began() && final(self).log() == old(self).log().push(
                DeviceAct::Entered,
            ),
            !r ==> *final(self) == *old(self),
            r <==> old(self).comms().ended().len() == 0,
            final(self).health() == old(self).health() && final(self).gpu() == old(self).gpu(),
            final(self).same_books(old(self)) && final(self).same_open(old(self)),
    {
        if self.comms.joined_any() {
            return false;
        }
        proof {
            use_type_invariant(&*self);
            let (l, a) = (self.log@, DeviceAct::Entered);
            lemma_next(l, a);
            lemma_books_stay(l, a, self.graphs, self.comms);
            lemma_stops(l, a);
            lemma_for_good(l, a);
            self.log.acts@ = l.push(a);
            self.began@ = false;
        }
        true
    }

    /// **A capture gave a graph that may hold `comms`.** Gives its number.
    pub fn graph_made(&mut self, comms: Vec<u64>) -> (g: u64)
        ensures
            final(self).log() == old(self).log().push(DeviceAct::Made { graph: g, comms: comms@ }),
            g == old(self).graphs().next() && final(self).graphs().next() == g + 1,
            forall|graph: u64, cs: Seq<u64>| #[trigger]
                final(self).graphs().lives(graph, cs) <==> old(self).graphs().lives(graph, cs)
                    || graph == g && cs == comms@,
            forall|c: u64| #[trigger] final(self).graphs().pins(c) == old(self).graphs().pins(c),
            final(self).same_health(old(self)) && final(self).waits() == old(self).waits()
                && !final(self).capturing(),
            final(self).comms() == old(self).comms(),
    {
        let mut t = Life::new(0);
        ::core::mem::swap(self, &mut t);
        proof {
            use_type_invariant(&t);
        }
        let ghost l = t.log@;
        let Life { health, graphs, comms: joined, gpu, log, began } = t;
        let mut graphs = graphs;
        let ghost (was, cs) = (graphs, comms@);
        let g = graphs.made(comms);
        let ghost a = DeviceAct::Made { graph: g, comms: cs };
        proof {
            lemma_next(l, a);
            lemma_stops(l, a);
            lemma_for_good(l, a);
            lemma_books_made(l, was, graphs, joined, g, cs);
        }
        *self = Life { health, graphs, comms: joined, gpu, log: log.then(Ghost(a)), began };
        g
    }

    /// **The end of a capture that may hold `comms` failed**: they are never ended.
    pub fn capture_unsettled(&mut self, comms: &[u64])
        ensures
            final(self).log() == old(self).log().push(DeviceAct::Pinned { comms: comms@ }),
            final(self).same_health(old(self)) && final(self).waits() == old(self).waits()
                && !final(self).capturing(),
            final(self).comms() == old(self).comms(),
            forall|graph: u64, cs: Seq<u64>| #[trigger]
                final(self).graphs().lives(graph, cs) == old(self).graphs().lives(graph, cs),
            forall|c: u64| #[trigger]
                final(self).graphs().pins(c) <==> old(self).graphs().pins(c) || comms@.contains(c),
    {
        let mut t = Life::new(0);
        ::core::mem::swap(self, &mut t);
        proof {
            use_type_invariant(&t);
        }
        let ghost before = t.log@;
        let Life { health, graphs, comms: joined, gpu, log, began } = t;
        let mut graphs = graphs;
        let ghost (was, l, a) = (graphs, before, DeviceAct::Pinned { comms: comms@ });
        graphs.pin(comms);
        proof {
            lemma_next(l, a);
            lemma_stops(l, a);
            lemma_for_good(l, a);
            lemma_books_pinned(l, was, graphs, joined, comms@);
        }
        *self = Life { health, graphs, comms: joined, gpu, log: log.then(Ghost(a)), began };
    }

    /// **The driver was waited for, nothing of the GPU ran, and then graph `g` was destroyed.**
    /// From here on `g` holds no communicator. Gives whether that was noted: not for a graph that
    /// is not live, and not while copies wait to be handed over, for then the GPU was not at rest.
    /// `g` stays counted in that case. The caller vouches for the wait and for its order before the
    /// destroy: plain code calls this, and nobody proves it of that code yet.
    pub fn graph_unmade(&mut self, g: u64) -> (r: bool)
        ensures
            r <==> !old(self).waits() && exists|cs: Seq<u64>| #[trigger]
                old(self).graphs().lives(g, cs),
            final(self).log() == if r {
                old(self).log().push(DeviceAct::Rested).push(DeviceAct::Unmade { graph: g })
            } else {
                old(self).log()
            },
            forall|graph: u64, cs: Seq<u64>| #[trigger]
                final(self).graphs().lives(graph, cs) <==> old(self).graphs().lives(graph, cs) && !(
                r && graph == g),
            forall|c: u64| #[trigger] final(self).graphs().pins(c) == old(self).graphs().pins(c),
            final(self).comms() == old(self).comms(),
            final(self).same_health(old(self)) && final(self).same_open(old(self)),
    {
        proof {
            use_type_invariant(&*self);
            assert(self.graphs == old(self).graphs());
        }
        if self.log.waiting || !self.graphs.is_live(g) {
            return false;
        }
        let mut t = Life::new(0);
        ::core::mem::swap(self, &mut t);
        let ghost before = t.log@;
        let Life { health, graphs, comms: joined, gpu, log, began } = t;
        let mut graphs = graphs;
        let ghost (was, l, a) = (
            graphs,
            before.push(DeviceAct::Rested),
            DeviceAct::Unmade { graph: g },
        );
        let _live = graphs.unmade(g);
        proof {
            reveal(none_handed);
            lemma_next(before, DeviceAct::Rested);
            lemma_stops(before, DeviceAct::Rested);
            lemma_for_good(before, DeviceAct::Rested);
            lemma_books_stay(before, DeviceAct::Rested, was, joined);
            assert(l[before.len() as int] is Rested && at_rest(l, l.len() as int));
            lemma_not_unmade(l, was, joined, g);
            lemma_next(l, a);
            lemma_stops(l, a);
            lemma_for_good(l, a);
            lemma_books_unmade(l, was, graphs, joined, g);
        }
        *self =
        Life {
            health,
            graphs,
            comms: joined,
            gpu,
            log: log.then(Ghost(DeviceAct::Rested)).then(Ghost(a)),
            began,
        };
        true
    }

    /// A communicator was joined. Gives its number.
    pub fn joined(&mut self) -> (c: u64)
        ensures
            c == old(self).comms().ended().len() && final(self).comms().ended() == old(
                self,
            ).comms().ended().push(false),
            final(self).graphs() == old(self).graphs() && final(self).log() == old(self).log(),
            final(self).same_health(old(self)) && final(self).same_open(old(self)),
    {
        let mut t = Life::new(0);
        ::core::mem::swap(self, &mut t);
        proof {
            use_type_invariant(&t);
        }
        let Life { health, graphs, comms, gpu, log, began } = t;
        let mut joined = comms;
        let ghost was = joined;
        let c = joined.joined();
        proof {
            lemma_books_joined(log@, graphs, was, joined);
        }
        *self = Life { health, graphs, comms: joined, gpu, log, began };
        c
    }

    /// **Whether communicator `c` may end**: no graph may hold it. Otherwise how many may.
    pub fn may_end(&self, c: u64) -> (r: Result<(), usize>)
        ensures
            r is Ok <==> !self.holds(c),
            r matches Err(n) ==> n > 0,
    {
        proof {
            use_type_invariant(self);
        }
        match self.graphs.count(c) {
            0 => Ok(()),
            n => Err(n),
        }
    }

    /// **Communicator `c` ends, if it may**: it is open, no graph may hold it, and its abort ended
    /// well. Otherwise nothing changes, and it may be asked again.
    pub fn ends(&mut self, c: u64, abort: AbortSeen) -> (r: bool)
        ensures
            r <==> old(self).is_open(c) && !old(self).holds(c) && abort is EndedOk,
            final(self).log() == if r {
                old(self).log().push(DeviceAct::Ended { comm: c })
            } else {
                old(self).log()
            },
            final(self).comms().ended() == if r {
                old(self).comms().ended().update(c as int, true)
            } else {
                old(self).comms().ended()
            },
            final(self).graphs() == old(self).graphs(),
            final(self).same_health(old(self)) && final(self).same_open(old(self)),
    {
        proof {
            use_type_invariant(&*self);
        }
        if !matches!(abort, AbortSeen::EndedOk) || !self.comms.is_open(c) {
            return false;
        }
        if self.graphs.count(c) != 0 {
            return false;
        }
        let mut t = Life::new(0);
        ::core::mem::swap(self, &mut t);
        proof {
            use_type_invariant(&t);
        }
        let ghost before = t.log@;
        let Life { health, graphs, comms, gpu, log, began } = t;
        let mut joined = comms;
        let ghost (was, l, a) = (joined, before, DeviceAct::Ended { comm: c });
        let _open = joined.end(c);
        proof {
            lemma_unheld_by_books(l, graphs, was, c);
            lemma_not_ended(l, graphs, was, c);
            lemma_next(l, a);
            lemma_stops(l, a);
            lemma_for_good(l, a);
            lemma_books_ended(l, graphs, was, joined, c);
        }
        *self = Life { health, graphs, comms: joined, gpu, log: log.then(Ghost(a)), began };
        true
    }

    /// **What a close does**: everything is freed after a last wait only if the GPU was not given
    /// up, no thread may be inside the library for it (`in_library`), and each communicator that it
    /// joined has ended.
    pub fn close_plan(&self, in_library: bool) -> (r: Plan)
        ensures
            r is Teardown <==> !self.given_up() && !in_library && forall|c: u64|
                !#[trigger] self.is_open(c),
    {
        let ended = self.comms.all_ended();
        proof {
            if !ended {
                let c = self.comms.lemma_some_open();
                assert(self.is_open(c));
            }
        }
        if self.health.is_given_up() || in_library || !ended {
            Plan::GiveUp
        } else {
            Plan::Teardown
        }
    }
}

/// Whether something was lost for good changes with those two acts alone.
proof fn lemma_for_good(log: Seq<DeviceAct>, a: DeviceAct)
    ensures
        lost_for_good(log.push(a)) ==> lost_for_good(log) || a is Lost || a is GaveUp,
{
    let l = log.push(a);
    if lost_for_good(l) && !(a is Lost || a is GaveUp) {
        let j = choose|j: int| 0 <= j < l.len() && ((#[trigger] l[j]) is Lost || l[j] is GaveUp);
        assert(log[j] == l[j]);
    }
}

/// The books after a graph was made.
proof fn lemma_books_made(
    log: Seq<DeviceAct>,
    was: Graphs,
    now: Graphs,
    comms: Comms,
    g: u64,
    cs: Seq<u64>,
)
    requires
        all_booked(log, was, comms) && g == was.next() && now.next() == g + 1,
        forall|graph: u64, c2: Seq<u64>| #[trigger]
            now.lives(graph, c2) <==> was.lives(graph, c2) || graph == g && c2 == cs,
        forall|c: u64| #[trigger] now.pins(c) == was.pins(c),
    ensures
        all_booked(log.push(DeviceAct::Made { graph: g, comms: cs }), now, comms),
{
    reveal(unmade_since);
    reveal(all_booked);
    let (a, n) = (DeviceAct::Made { graph: g, comms: cs }, log.len() as int);
    let l = log.push(a);
    assert forall|j: int| 0 <= j < l.len() implies #[trigger] booked(l, now, comms, j) by {
        if j < n {
            assert(booked(log, was, comms, j) && l[j] == log[j]);
            match log[j] {
                DeviceAct::Made { graph, .. } => lemma_unmade_grows(log, a, j, graph),
                _ => {},
            }
        } else {
            assert(now.lives(g, cs));
        }
    }
}

/// The books after a capture's end failed.
proof fn lemma_books_pinned(
    log: Seq<DeviceAct>,
    was: Graphs,
    now: Graphs,
    comms: Comms,
    cs: Seq<u64>,
)
    requires
        all_booked(log, was, comms) && now.next() == was.next(),
        forall|graph: u64, c2: Seq<u64>| #[trigger] now.lives(graph, c2) == was.lives(graph, c2),
        forall|c: u64| #[trigger] now.pins(c) <==> was.pins(c) || cs.contains(c),
    ensures
        all_booked(log.push(DeviceAct::Pinned { comms: cs }), now, comms),
{
    reveal(all_booked);
    let (a, n) = (DeviceAct::Pinned { comms: cs }, log.len() as int);
    let l = log.push(a);
    assert forall|j: int| 0 <= j < l.len() implies #[trigger] booked(l, now, comms, j) by {
        if j < n {
            assert(booked(log, was, comms, j) && l[j] == log[j]);
            match log[j] {
                DeviceAct::Made { graph, .. } => lemma_unmade_grows(log, a, j, graph),
                DeviceAct::Pinned { comms: c0 } => {
                    assert forall|c: u64| c0.contains(c) implies #[trigger] now.pins(c) by {
                        assert(was.pins(c));
                    }
                },
                _ => {},
            }
        }
    }
}

/// The books after live graph `g` was destroyed.
proof fn lemma_books_unmade(log: Seq<DeviceAct>, was: Graphs, now: Graphs, comms: Comms, g: u64)
    requires
        all_booked(log, was, comms) && now.next() == was.next(),
        exists|cs: Seq<u64>| #[trigger] was.lives(g, cs),
        forall|graph: u64, cs: Seq<u64>| #[trigger]
            now.lives(graph, cs) <==> was.lives(graph, cs) && graph != g,
        forall|c: u64| #[trigger] now.pins(c) == was.pins(c),
    ensures
        all_booked(log.push(DeviceAct::Unmade { graph: g }), now, comms),
{
    reveal(unmade_since);
    reveal(all_booked);
    let (a, n) = (DeviceAct::Unmade { graph: g }, log.len() as int);
    let l = log.push(a);
    let cs = choose|cs: Seq<u64>| #[trigger] was.lives(g, cs);
    was.lemma_lives(g, cs, cs);
    assert forall|j: int| 0 <= j < l.len() implies #[trigger] booked(l, now, comms, j) by {
        if j < n {
            assert(booked(log, was, comms, j) && l[j] == log[j]);
            match log[j] {
                DeviceAct::Made { graph, comms: c0 } => {
                    lemma_unmade_grows(log, a, j, graph);
                    if graph == g {
                        assert(l[n] == DeviceAct::Unmade { graph: g });
                        assert(unmade_since(l, j, n + 1, g));
                    } else if was.lives(graph, c0) {
                        assert(now.lives(graph, c0));
                    }
                },
                DeviceAct::Pinned { comms: c0 } => {
                    assert forall|c: u64| c0.contains(c) implies #[trigger] now.pins(c) by {
                        assert(was.pins(c));
                    }
                },
                _ => {},
            }
        }
    }
}

/// A graph that is live was not destroyed before.
proof fn lemma_not_unmade(log: Seq<DeviceAct>, graphs: Graphs, comms: Comms, g: u64)
    requires
        all_booked(log, graphs, comms) && exists|cs: Seq<u64>| #[trigger] graphs.lives(g, cs),
    ensures
        !log.contains(DeviceAct::Unmade { graph: g }),
{
    reveal(all_booked);
    if log.contains(DeviceAct::Unmade { graph: g }) {
        let j = choose|j: int| 0 <= j < log.len() && log[j] == (DeviceAct::Unmade { graph: g });
        assert(booked(log, graphs, comms, j));
    }
}

/// A communicator that is open did not end before.
proof fn lemma_not_ended(log: Seq<DeviceAct>, graphs: Graphs, comms: Comms, c: u64)
    requires
        all_booked(log, graphs, comms) && c < comms.ended().len() && !comms.ended()[c as int],
    ensures
        !log.contains(DeviceAct::Ended { comm: c }),
{
    reveal(all_booked);
    if log.contains(DeviceAct::Ended { comm: c }) {
        let j = choose|j: int| 0 <= j < log.len() && log[j] == (DeviceAct::Ended { comm: c });
        assert(booked(log, graphs, comms, j));
    }
}

/// The books after one more communicator was joined.
proof fn lemma_books_joined(log: Seq<DeviceAct>, graphs: Graphs, was: Comms, now: Comms)
    requires
        all_booked(log, graphs, was) && now.ended() == was.ended().push(false),
    ensures
        all_booked(log, graphs, now),
{
    reveal(all_booked);
    assert forall|j: int| 0 <= j < log.len() implies #[trigger] booked(log, graphs, now, j) by {
        assert(booked(log, graphs, was, j));
    }
}

/// The books after communicator `c` ended.
proof fn lemma_books_ended(log: Seq<DeviceAct>, graphs: Graphs, was: Comms, now: Comms, c: u64)
    requires
        all_booked(log, graphs, was) && c < was.ended().len() && now.ended() == was.ended().update(
            c as int,
            true,
        ),
    ensures
        all_booked(log.push(DeviceAct::Ended { comm: c }), graphs, now),
{
    reveal(all_booked);
    let (a, n) = (DeviceAct::Ended { comm: c }, log.len() as int);
    let l = log.push(a);
    assert forall|j: int| 0 <= j < l.len() implies #[trigger] booked(l, graphs, now, j) by {
        if j < n {
            assert(booked(log, graphs, was, j) && l[j] == log[j]);
            if let DeviceAct::Made { graph, .. } = log[j] {
                lemma_unmade_grows(log, a, j, graph);
            }
        }
    }
}

} // verus!
