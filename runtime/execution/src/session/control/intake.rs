//! **The intake**: how a client's request reaches the running session, and how its answer returns.
//!
//! A session has one queue of requests. Its two ends are made together (`pair`), for the requests
//! that the session serves: the clients hold the [`SubmissionSender`], the session holds the
//! [`SubmissionReceiver`]. The predicate of the queue's lock names what is served, so both ends
//! agree on it, and no end fits another session's.
//!
//! [`SubmissionSender::ask`] enqueues a request together with the writing half of a one-use slot
//! (`Reply`), and returns the reading half ([`AnswerReader`]). The predicate of the slot's lock
//! names what was asked: a stream in the slot was made by this session's emitter, for a request
//! with the same content that the session serves, and nothing was read from it (`answer_ok`). It
//! carries the tokens of the session's one gate, and that gate was asked what this client asked:
//! `SubmissionReceiver::admit_next` holds the client's own request, and passes it to admission with
//! the gate before it writes the answer. If two clients ask the same, no statement says which of
//! them gets which stream; `SubmissionReceiver::admit_next` writes each into the slot that came
//! with its request. A client that found no answer leaves its waker in the slot
//! ([`AnswerReader::park`]); the write of the answer returns the waker to the session's caller,
//! which wakes the client. Unverified code sleeps between `ask` and [`AnswerReader::take`], and may
//! lose an answer. Only `SubmissionReceiver::admit_next` writes a stream into a slot: a `Reply`
//! never leaves this module.
//!
//! vstd's lock spins, so each critical section is one move. It also never drops what it holds, so
//! nothing may be left in it: taking an answer or giving it up closes the slot, a writer that finds
//! the slot closed drops its answer outside the lock, and `SubmissionReceiver::stop` empties the
//! queue.
//!
//! Unverified code wraps an [`AnswerReader`] in a type whose `Drop` calls
//! [`AnswerReader::give_up`], since `AnswerReader` itself cannot have a `Drop`.
//!
//! Not claimed: that a request is ever answered. If nobody calls the session, its clients wait.
#[cfg(verus_keep_ghost)]
use super::admission::answer::{admits, terms_of, Terms};
#[cfg(verus_keep_ghost)]
use super::admission::{one_more_asked, registered_rows};
use super::deliver::Delivery;
#[cfg(verus_keep_ghost)]
use super::deliver::places::{each_placed, places_cover};
#[cfg(verus_keep_ghost)]
use vstd::multiset::Multiset;
use super::{EngineHandle, OpList, StepRule, StepHandle};
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::emit::{has_delivery, Emitter};
use coral_runtime_session_tables::lineage::StepSchema;
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::release::as_client_items;
use coral_runtime_output_streams::release::ReleasedItems;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::StreamItem;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::ItemV;
use coral_runtime_output_streams::stream::Stream;
use coral_spec::model::value::RuleIx;
use coral_spec::serving::request::{ReqId, ReqInput, Served};
use coral_runtime_plugin::plugin::serving::gate::Gate;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::stream::{
    handed_out, handed_out_at, lemma_handed_out, names_of, TokenReader,
};
use coral_runtime_plugin::plugin::{Request, SubmitError};
use coral_runtime_session_tables::aux_inputs::AuxiliaryInputLedger;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::aux_inputs::lists_aux_inputs;
use coral_runtime_session_tables::numbers::AuxiliaryInput;
#[cfg(verus_keep_ghost)]
use crate::session::steps_took::reqs_aux_inputs_keyed;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::schema_links;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::step_graph_links;
use coral_spec::serving::links::LinksV;
use std::collections::VecDeque;
use std::sync::Arc;
use vstd::prelude::*;
use vstd::resource::Loc;
use vstd::rwlock::RwLockPredicate;
use coral_collections::try_lock::TryLock;
use coral_runtime_output_streams::handoff::output_queues::MAX_LOCK_TRIES;

verus! {

/// Which requests a session serves.
pub type Serves = spec_fn(ReqInput) -> bool;

/// The requests that a session with the terms `t` serves, whose rule is row `rule` of the decode
/// table: those that name this row and that the terms admit.
// verus-lint: allow(no-new-open-spec): what the session's queue is made over
pub open spec fn serves<O: OpList, R: StepRule<O>>(t: Terms<R>, rule: RuleIx) -> Serves {
    |q: ReqInput| q.rule == rule && admits::<O, R>(t, q)
}

/// Stream `s` answers request `q` of the session `at`, which serves `t` and whose gate has the
/// names `gate`: the session serves `q`, its own emitter made `s`, `s` carries that gate's tokens,
/// `q` was asked there under its number, and nothing was read from `s` (`handed_out_at`).
/// `Emitter::lemma_made` derives from `at` that the emitter made it. Requests are compared by
/// content: two that ask the same are equal here.
// verus-lint: allow(no-new-open-spec): what a client's answer is proved to be
pub open spec fn answer_ok<W>(
    t: Serves,
    at: Loc,
    gate: (Loc, Loc),
    q: ReqInput,
    s: Stream<W>,
) -> bool {
    &&& t(q)
    &&& s.ident().session == at && s.request_of() == q
    &&& handed_out_at(&s, gate, q) && s.items().len() == 0 && !s.ended_of()
}

/// The predicate of a slot's lock: what the session serves, its emitter, the names of its gate, and
/// the request that was asked.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
ghost struct AnswerSlotNames {
    serves: Serves,
    session: Loc,
    gate: (Loc, Loc),
    q: ReqInput,
}

/// A slot for one answer.
struct AnswerSlot<W> {
    /// The answer, from when it is written until it is taken.
    answer: Option<Result<Stream<W>, SubmitError>>,
    /// The reader took the answer, or gave it up.
    closed: bool,
    /// The reader's waker, while the reader waits.
    waiting: Option<W>,
}

impl<W> RwLockPredicate<AnswerSlot<W>> for AnswerSlotNames {
    closed spec fn inv(self, s: AnswerSlot<W>) -> bool {
        s.answer matches Some(Ok(x)) ==> answer_ok(self.serves, self.session, self.gate, self.q, x)
    }
}

/// The writing half of a request's slot. No `Clone`.
#[verifier::reject_recursive_types(W)]
struct Reply<W> {
    lock: Arc<TryLock<AnswerSlot<W>, AnswerSlotNames>>,
}

impl<W> Reply<W> {
    /// What the session serves.
    closed spec fn serves(&self) -> Serves {
        self.lock.pred().serves
    }

    /// The emitter that makes its streams (`Emitter::emitter_id`).
    closed spec fn session(&self) -> Loc {
        self.lock.pred().session
    }

    /// The names of the session's gate.
    closed spec fn gate(&self) -> (Loc, Loc) {
        self.lock.pred().gate
    }

    /// The request that was asked.
    closed spec fn request(&self) -> ReqInput {
        self.lock.pred().q
    }

    /// Whether the client still waits for the answer. A client that holds the lock of its slot at
    /// this moment counts as waiting.
    fn wanted(&self) -> (b: bool) {
        match self.lock.take_within(MAX_LOCK_TRIES) {
            Some((slot, held)) => {
                let b = !slot.closed;
                held.put(slot);
                b
            },
            None => true,
        }
    }

    /// **Writes the answer**, once, and returns the reader's waker, if the reader waits, to be
    /// woken outside the lock. It does not wait for the reader: if the reader holds the lock, the
    /// answer is returned with this half ([`Late`]), to be written later. If the slot is closed,
    /// the answer is dropped outside the lock; dropping a stream tells the session that the
    /// request's client is gone.
    fn write(self, a: Result<Stream<W>, SubmitError>) -> (r: Result<Option<W>, Late<W>>)
        requires
            a matches Ok(s) ==> answer_ok(
                self.serves(),
                self.session(),
                self.gate(),
                self.request(),
                s,
            ),
        ensures
            r matches Err(l) ==> l.right(),
    {
        if let Some((slot, held)) = self.lock.take_within(MAX_LOCK_TRIES) {
            if slot.closed {
                held.put(slot);
                return Ok(None);
            }
            held.put(AnswerSlot { answer: Some(a), closed: false, waiting: None });
            return Ok(slot.waiting);
        }
        Err(Late { reply: self, answer: a })
    }

    /// The same for a thread that may wait: a client's own, or the session's as it ends.
    #[verifier::exec_allows_no_decreases_clause]
    fn write_waiting(self, a: Result<Stream<W>, SubmitError>) -> (wake: Option<W>)
        requires
            a matches Ok(s) ==> answer_ok(
                self.serves(),
                self.session(),
                self.gate(),
                self.request(),
                s,
            ),
    {
        let mut late = Late { reply: self, answer: a };
        loop
            invariant
                late.right(),
        {
            let Late { reply: to, answer: what } = late;
            match to.write(what) {
                Ok(wake) => return wake,
                Err(l) => late = l,
            }
        }
    }
}

/// An answer that could not be written yet, because its reader held the lock of the slot.
#[verifier::reject_recursive_types(W)]
struct Late<W> {
    reply: Reply<W>,
    answer: Result<Stream<W>, SubmitError>,
}

impl<W> Late<W> {
    /// The answer is for the request that was asked.
    spec fn right(&self) -> bool {
        self.answer matches Ok(s) ==> answer_ok(
            self.reply.serves(),
            self.reply.session(),
            self.reply.gate(),
            self.reply.request(),
            s,
        )
    }
}

/// The predicate of the lock of the late answers: each is for its own request.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
ghost struct LateRight;

impl<W> RwLockPredicate<VecDeque<Late<W>>> for LateRight {
    closed spec fn inv(self, v: VecDeque<Late<W>>) -> bool {
        forall|i: int| 0 <= i < v@.len() ==> (#[trigger] v@[i]).right()
    }
}

/// **The reading half of a request's slot**, where its answer appears. No `Clone`.
#[verifier::reject_recursive_types(W)]
pub struct AnswerReader<W> {
    lock: Arc<TryLock<AnswerSlot<W>, AnswerSlotNames>>,
    /// Whether the answer was taken.
    taken: bool,
}

impl<W> AnswerReader<W> {
    /// What the session that was asked serves.
    pub closed spec fn serves(&self) -> Serves {
        self.lock.pred().serves
    }

    /// The emitter that makes its streams (`Emitter::emitter_id`).
    pub closed spec fn session(&self) -> Loc {
        self.lock.pred().session
    }

    /// The names of the session's gate.
    pub closed spec fn gate(&self) -> (Loc, Loc) {
        self.lock.pred().gate
    }

    /// The request that was asked.
    pub closed spec fn request(&self) -> ReqInput {
        self.lock.pred().q
    }

    /// Whether the answer was taken.
    pub closed spec fn answer_taken(&self) -> bool {
        self.taken
    }

    /// **Takes the answer: the call that gives a client its stream.** It does not wait for the
    /// answer. `None`: there is no answer yet, so ask again later; it may never come (a session
    /// that is dropped without `SubmissionReceiver::stop` answers nobody). The answer is returned
    /// once. A caller that asks again after that gets `Faulted`, so it does not wait forever.
    pub fn take(&mut self) -> (a: Option<Result<Stream<W>, SubmitError>>)
        ensures
            final(self).serves() == old(self).serves() && final(self).session() == old(
                self,
            ).session() && final(self).request() == old(self).request(),
            final(self).gate() == old(self).gate(),
            final(self).answer_taken() == a is Some,
            old(self).answer_taken() ==> a matches Some(Err(SubmitError::Faulted)),
            a matches Some(Ok(s)) ==> answer_ok(
                old(self).serves(),
                old(self).session(),
                old(self).gate(),
                old(self).request(),
                s,
            ),
    {
        if self.taken {
            return Some(Err(SubmitError::Faulted));
        }
        let (slot, held) = self.lock.take();
        if slot.answer.is_none() {
            held.put(slot);
            return None;
        }
        held.put(AnswerSlot { answer: None, closed: true, waiting: None });
        self.taken = true;
        slot.answer
    }

    /// **Leaves the waker `w`** until the answer is written: the writer of the answer gets it.
    /// `true`: an answer is there already, or was taken, and nobody will wake `w`, so the reader
    /// must look before it sleeps. An earlier waker is dropped.
    pub fn park(&self, w: W) -> (ready: bool) {
        let (mut slot, held) = self.lock.take();
        // As in the hand-off queue: the replaced waker is dropped when this function returns, after
        // the lock is released.
        let _replaced = slot.waiting.take();
        let ready = slot.closed || slot.answer.is_some();
        slot.waiting = if ready {
            None
        } else {
            Some(w)
        };
        held.put(slot);
        ready
    }

    /// **Gives up the answer**: closes the slot. A stream that is already in it is dropped here,
    /// and one that is written later is dropped by its writer. The request then ends like any
    /// request whose client left. This is a call and not a `Drop`: Verus accepts only a `Drop` that
    /// cannot unwind, and a lock does not promise that. If the call is forgotten, the request is
    /// admitted, runs to its end without a reader and keeps its room until then; no other client's
    /// answer changes.
    pub fn give_up(self) {
        let (_left, held) = self.lock.take();
        held.put(AnswerSlot { answer: None, closed: true, waiting: None });
    }
}

/// A request in the queue, with the slot for its answer.
#[verifier::reject_recursive_types(W)]
struct Asked<W> {
    request: Request,
    /// Its auxiliary inputs, with their numbers.
    aux_inputs: Vec<AuxiliaryInput>,
    /// The asker's own number. It comes back with the root, and nothing here reads it.
    label: u64,
    reply: Reply<W>,
}

/// The queue's state.
#[verifier::reject_recursive_types(W)]
struct AskedQueue<W> {
    /// The waiting requests, oldest first.
    items: VecDeque<Asked<W>>,
    /// The session has stopped: no request is enqueued again.
    stopped: bool,
    /// The row that a request must name.
    rule: RuleIx,
}

/// The predicate of the queue's lock: what the session serves, its emitter, the names of its gate,
/// the row that a request must name, that row's links, and the ledger of the auxiliary inputs'
/// numbers.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
ghost struct Asks {
    serves: Serves,
    session: Loc,
    gate: (Loc, Loc),
    rule: RuleIx,
    links: LinksV,
    ledger: Loc,
}

impl<W> RwLockPredicate<AskedQueue<W>> for Asks {
    closed spec fn inv(self, s: AskedQueue<W>) -> bool {
        &&& s.rule == self.rule
        &&& s.stopped ==> s.items@.len() == 0
        &&& forall|i: int| 0 <= i < s.items@.len() ==> self.asked(#[trigger] s.items@[i])
    }
}

impl Asks {
    /// The slot of `a` asks for the same as its request, which names the session's row. Its
    /// auxiliary inputs fit its prompt.
    spec fn asked<W>(self, a: Asked<W>) -> bool {
        a.reply.serves() == self.serves && a.reply.session() == self.session && a.reply.gate()
            == self.gate && a.reply.request() == a.request.den() && a.request.rule == self.rule
            && lists_aux_inputs(self.links, self.ledger, a.request.den(), a.aux_inputs@)
    }
}

/// What the two ends share.
#[verifier::reject_recursive_types(W)]
struct Queue<W> {
    lock: TryLock<AskedQueue<W>, Asks>,
    /// How a client's thread numbers the auxiliary inputs of a request.
    aux_input_ledger: AuxiliaryInputLedger,
}

impl<W> Queue<W> {
    #[verifier::type_invariant]
    spec fn wf(&self) -> bool {
        same_aux_input_ledger(self.aux_input_ledger, self.lock.pred())
    }

    /// How a client's thread numbers the auxiliary inputs of a request.
    fn aux_input_ledger(&self) -> (b: &AuxiliaryInputLedger)
        ensures
            same_aux_input_ledger(*b, self.lock.pred()),
    {
        proof {
            use_type_invariant(self);
        }
        &self.aux_input_ledger
    }
}

/// **The clients' end of a session's queue.**
#[verifier::reject_recursive_types(W)]
pub struct SubmissionSender<W> {
    queue: Arc<Queue<W>>,
}

/// The clients' end takes numbers from the session's ledger, by the rule's links.
// verus-lint: allow(no-new-open-spec): two equations, for both ends
spec fn same_aux_input_ledger(b: AuxiliaryInputLedger, a: Asks) -> bool {
    b.links() == a.links && b.ledger() == a.ledger
}

/// An admitted request: its number, its root for the step loop, its released items for the owner of
/// the gate, and the label that it was asked with.
pub type LetInOne = (ReqId, StepHandle, Tracked<ReleasedItems>, u64);

/// **The session's end.** No `Clone`.
#[verifier::reject_recursive_types(W)]
pub struct SubmissionReceiver<W> {
    queue: Arc<Queue<W>>,
    /// The answers whose readers held the lock when they were to be written. Only this end uses it.
    late: TryLock<VecDeque<Late<W>>, LateRight>,
}

/// **The two ends of a new, empty queue** for a session that serves `t`, answers with streams of
/// the emitter `at`, and whose rule is row `rule` of the decode table. `gate`: the names of its
/// gate. `aux_input_ledger`: how the clients number the auxiliary inputs of a request.
pub fn pair<W>(
    rule: RuleIx,
    aux_input_ledger: AuxiliaryInputLedger,
    Ghost(t): Ghost<Serves>,
    Ghost(at): Ghost<Loc>,
    Ghost(gate): Ghost<(Loc, Loc)>,
) -> (r: (SubmissionSender<W>, SubmissionReceiver<W>))
    ensures
        r.0.serves() == t && r.0.session() == at && r.0.gate() == gate,
        r.1.serves() == t && r.1.session() == at && r.1.gate() == gate && r.1.rule_index() == rule,
        r.1.links() == aux_input_ledger.links() && r.1.ledger() == aux_input_ledger.ledger(),
{
    let ghost inv = Asks {
        serves: t,
        session: at,
        gate,
        rule,
        links: aux_input_ledger.links(),
        ledger: aux_input_ledger.ledger(),
    };
    let queue = Arc::new(
        Queue {
            lock: TryLock::new(
                AskedQueue { items: VecDeque::new(), stopped: false, rule },
                Ghost(inv),
            ),
            aux_input_ledger,
        },
    );
    let front = SubmissionSender { queue: queue.clone() };
    (front, SubmissionReceiver { queue, late: TryLock::new(VecDeque::new(), Ghost(LateRight)) })
}

impl<W> Clone for SubmissionSender<W> {
    fn clone(&self) -> (r: Self)
        ensures
            r.serves() == self.serves() && r.session() == self.session() && r.gate() == self.gate(),
    {
        SubmissionSender { queue: self.queue.clone() }
    }
}

impl<W> SubmissionSender<W> {
    /// What the session behind the queue serves.
    pub closed spec fn serves(&self) -> Serves {
        self.queue.lock.pred().serves
    }

    /// The emitter that makes its streams (`Emitter::emitter_id`).
    pub closed spec fn session(&self) -> Loc {
        self.queue.lock.pred().session
    }

    /// The names of the gate that releases the tokens of its answers.
    pub closed spec fn gate(&self) -> (Loc, Loc) {
        self.queue.lock.pred().gate
    }

    /// **Asks for request `r`**, and returns the place where its answer appears. It does not wait
    /// for the session. Some requests are answered at once: `Invalid` if the request names another
    /// row than the session's, `AuxiliaryInputRefused` if its auxiliary inputs do not fit its
    /// prompt, `Faulted` if the session has stopped. `label` comes back with the request's root
    /// when the request is admitted. Nothing is promised of it.
    pub fn ask(&self, r: Request, label: u64) -> (a: AnswerReader<W>)
        ensures
            a.serves() == self.serves() && a.session() == self.session() && a.gate() == self.gate()
                && a.request() == r.den() && !a.answer_taken(),
    {
        let ghost by = AnswerSlotNames {
            serves: self.serves(),
            session: self.session(),
            gate: self.gate(),
            q: r.den(),
        };
        let lock = Arc::new(
            TryLock::new(AnswerSlot { answer: None, closed: false, waiting: None }, Ghost(by)),
        );
        let answer = AnswerReader { lock: lock.clone(), taken: false };
        // Outside the queue's lock, since an auxiliary input may be megabytes long.
        let aux_inputs = match self.queue.aux_input_ledger().of(&r) {
            Ok(vs) => vs,
            Err(why) => {
                let _nobody = Reply { lock }.write_waiting(Err(why));
                return answer;
            },
        };
        let asked = Asked { request: r, aux_inputs, label, reply: Reply { lock } };
        let (mut q, held) = self.queue.lock.take();
        if q.stopped || asked.request.rule.0 != q.rule.0 {
            let why = if q.stopped {
                SubmitError::Faulted
            } else {
                SubmitError::Invalid
            };
            held.put(q);
            let _nobody = asked.reply.write_waiting(Err(why));
        } else {
            q.items.push_back(asked);
            held.put(q);
        }
        answer
    }
}

impl<W> SubmissionReceiver<W> {
    #[verifier::type_invariant]
    spec fn wf(&self) -> bool {
        self.late.pred() == LateRight
    }

    /// The links of the row that a request must name.
    pub closed spec fn links(&self) -> LinksV {
        self.queue.lock.pred().links
    }

    /// The ledger of the numbers of the auxiliary inputs of the requests.
    pub closed spec fn ledger(&self) -> Loc {
        self.queue.lock.pred().ledger
    }

    /// What the session serves.
    pub closed spec fn serves(&self) -> Serves {
        self.queue.lock.pred().serves
    }

    /// The emitter that makes its streams (`Emitter::emitter_id`).
    pub closed spec fn session(&self) -> Loc {
        self.queue.lock.pred().session
    }

    /// The names of its gate.
    pub closed spec fn gate(&self) -> (Loc, Loc) {
        self.queue.lock.pred().gate
    }

    /// The row that a request must name.
    pub closed spec fn rule_index(&self) -> RuleIx {
        self.queue.lock.pred().rule
    }

    /// Another clients' end of this queue.
    pub fn front(&self) -> (f: SubmissionSender<W>)
        ensures
            f.serves() == self.serves() && f.session() == self.session() && f.gate() == self.gate(),
    {
        SubmissionSender { queue: self.queue.clone() }
    }

    /// How many requests wait, including those that were given up. As many calls of `admit_next` go
    /// through all of them, since each call removes one, even if that one is refused or was given
    /// up. It does not wait for a client: it returns 0 while one enqueues its request, and that
    /// client then calls the session.
    pub fn waiting(&self) -> (n: usize) {
        match self.queue.lock.take_within(MAX_LOCK_TRIES) {
            Some((q, held)) => {
                let n = q.items.len();
                held.put(q);
                n
            },
            None => 0,
        }
    }

    /// **Writes the late answers**, and appends the wakers of the waiting readers to `wake`.
    /// `false`: a reader held its lock again, so call this once more before the thread sleeps.
    #[allow(clippy::len_zero, reason = "Verus has no specification for a queue's is_empty")]
    pub fn late_out(&self, wake: &mut Vec<W>) -> (all: bool) {
        proof {
            use_type_invariant(self);
        }
        // Only this end uses the list, so nobody else holds its lock.
        let (mut v, held) = self.late.take();
        let mut left = v.len();
        while left > 0
            invariant
                left <= v@.len() && self.late.pred() == LateRight && held.pred() == LateRight
                    && LateRight.inv(v),
            decreases left,
        {
            if let Some(l) = v.pop_front() {
                match l.reply.write(l.answer) {
                    Ok(Some(w)) => wake.push(w),
                    Ok(None) => {},
                    Err(l) => v.push_back(l),
                }
            }
            left -= 1;
        }
        let all = v.len() == 0;
        held.put(v);
        all
    }

    /// Writes the answer `a` to `reply`, or adds it to the late ones.
    fn tell(&self, reply: Reply<W>, a: Result<Stream<W>, SubmitError>) -> (wake: Option<W>)
        requires
            a matches Ok(s) ==> answer_ok(
                reply.serves(),
                reply.session(),
                reply.gate(),
                reply.request(),
                s,
            ),
    {
        proof {
            use_type_invariant(self);
        }
        match reply.write(a) {
            Ok(wake) => wake,
            Err(l) => {
                let (mut v, held) = self.late.take();
                v.push_back(l);
                held.put(v);
                None
            },
        }
    }

    /// Removes the oldest request, with the slot for its answer. `None`: there is none, or a client
    /// is enqueuing one at this moment, or the request's own client gave up, in which case it is
    /// dropped.
    fn next(&self) -> (a: Option<Asked<W>>)
        ensures
            a matches Some(a) ==> a.reply.serves() == self.serves() && a.reply.session()
                == self.session() && a.reply.gate() == self.gate() && a.reply.request()
                == a.request.den() && a.request.rule == self.rule_index() && lists_aux_inputs(
                self.links(),
                self.ledger(),
                a.request.den(),
                a.aux_inputs@,
            ),
    {
        let a = match self.queue.lock.take_within(MAX_LOCK_TRIES) {
            Some((mut q, held)) => {
                let a = q.items.pop_front();
                held.put(q);
                a
            },
            None => None,
        };
        let asked = a?;
        if asked.reply.wanted() {
            Some(asked)
        } else {
            None
        }
    }

    /// **Admits the oldest waiting request** (`Delivery::admit`) and answers it, with its stream or
    /// with the reason for a refusal. Returns what [`LetInOne`] says of an admitted request, for
    /// the step loop. `None`: none waits, or the request was refused, or its client had given up,
    /// so that nothing runs without a reader; then the session is unchanged. The second result is
    /// the waker of the client that was answered, if it waits, also after a refusal.
    ///
    /// **The gate is asked first**: the request is the client's own, as its thread put it into the
    /// queue, and the predicate of the queue's lock says that the slot beside it is for that
    /// request. Admission asks the gate under the number that it assigns (`Emitter::admit`), before
    /// the answer is written. A refused request is not asked of the gate.
    pub fn admit_next<O: OpList, R: StepRule<O>>(
        &self,
        out: &mut Delivery<R::ReqState, W>,
        h: &mut EngineHandle<O, R>,
        gate: &mut Gate,
        Ghost(g): Ghost<StepSchema>,
        Ghost(w): Ghost<Served>,
    ) -> (r: (Option<LetInOne>, Option<W>))
        requires
            old(out).inv(&old(h).outputs(), &old(h).rule(), g, w),
            old(h).inv(),
            old(out).emitter().next_id() >= old(h).steps().next_req(),
            self.serves() == serves::<O, R>(
                terms_of(old(out).emitter(), *old(h)),
                self.rule_index(),
            ),
            self.session() == old(out).emitter().emitter_id(),
            self.links() == R::links(old(h).rule().words()) && self.ledger() == old(
                h,
            ).steps().ledger(),
            schema_links(old(h).steps().schema()) == step_graph_links(self.links()),
            self.gate() == names_of(old(gate)) && old(out).emitter().gate() == Gate::id(old(gate)),
            Gate::asked(old(gate)) == old(out).emitter().submitted(),
        ensures
            Gate::same_server(final(gate), old(gate)) && Gate::asked(final(gate))
                == final(out).emitter().submitted(),
            forall|p: ReqId| #[trigger] Gate::given(final(gate), p) == Gate::given(old(gate), p),
            final(out).inv(&final(h).outputs(), &final(h).rule(), g, w),
            final(h).inv(),
            final(out).emitter().next_id() >= final(h).steps().next_req(),
            final(h).name() == old(h).name() && final(h).states_name() == old(h).states_name()
                && final(h).rule() == old(h).rule() && final(h).outputs() == old(h).outputs(),
            final(h).pages() == old(h).pages() && final(h).broken() == old(h).broken(),
            final(h).chain_stores() == old(h).chain_stores() && final(h).issuer() == old(
                h,
            ).issuer(),
            final(h).steps().same_steps(old(h).steps()) && final(h).steps().ledger() == old(
                h,
            ).steps().ledger(),
            final(h).steps().all_steps_unchanged(old(h).steps()),
            reqs_aux_inputs_keyed(self.links(), old(h).steps().requests())
                ==> reqs_aux_inputs_keyed(self.links(), final(h).steps().requests()),
            // Every request that was registered before is unchanged, and the new one is registered
            // as admitted.
            one_more_asked(
                old(out).emitter().admitted(),
                final(out).emitter().admitted(),
                old(out).emitter().next_id(),
                old(h).steps().requests(),
                final(h).steps().requests(),
            ),
            final(out).history() == old(out).history(),
            final(out).emitter().extends(&old(out).emitter()),
            final(out).emitter().emitter_id() == old(out).emitter().emitter_id(),
            forall|m: Multiset<ReqId>| #[trigger]
                each_placed(old(out).emitter(), m) ==> each_placed(final(out).emitter(), m),
            forall|m: Multiset<ReqId>| #[trigger]
                places_cover(old(out).emitter(), m) ==> places_cover(final(out).emitter(), m),
            forall|p: ReqId| #[trigger]
                old(out).emitter().request_is_served(p) ==> final(out).emitter().request_is_served(
                    p,
                ),
            forall|p: ReqId| #[trigger]
                final(out).emitter().request_is_served(p) ==> old(out).emitter().request_is_served(
                    p,
                ) || !old(out).emitter().admitted().contains_key(p),
            terms_of(final(out).emitter(), *final(h)) == terms_of(old(out).emitter(), *old(h)),
            match r.0 {
                Some((q, t, d, _)) => {
                    let r = final(out).emitter().admitted()[q].input;
                    &&& d@.id() == final(out).emitter().released_items_id(q) && d@@ == Seq::<
                        StreamItem,
                    >::empty()
                    &&& !old(out).emitter().admitted().contains_key(q)
                    &&& final(out).emitter().admitted().dom() == old(
                        out,
                    ).emitter().admitted().dom().insert(q)
                    &&& final(out).emitter().request_is_served(q) && !has_delivery(
                        final(out).history(),
                        q,
                    )
                    &&& (self.serves())(r) && registered_rows(
                        final(h).steps(),
                        t,
                        q,
                        old(h).steps().schema().input_form,
                        r.inputs[0].data,
                    )
                    &&& final(h).steps().next_req() == q.0 + 1
                },
                None => {
                    &&& *final(h) == *old(h)
                    &&& final(out).emitter().admitted() == old(out).emitter().admitted()
                    &&& final(out).emitter().next_id() == old(out).emitter().next_id()
                    &&& forall|p: ReqId| #[trigger]
                        final(out).emitter().request_is_served(p) == old(
                            out,
                        ).emitter().request_is_served(p)
                },
            },
    {
        proof {
            // If there is no request, nothing changed.
            reveal(one_more_asked);
            Emitter::lemma_extends_refl(&out.emitter());
            h.steps().lemma_keeps_self();
        }
        let Some(asked) = self.next() else {
            return (None, None);
        };
        let (request, aux_inputs, label, reply) = (
            asked.request,
            asked.aux_inputs,
            asked.label,
            asked.reply,
        );
        let ghost request_seen = request;
        match out.admit(h, request, aux_inputs, gate, Ghost(g), Ghost(w)) {
            Ok((q, root, stream, released_items)) => {
                proof {
                    assert(as_client_items(stream.items()) =~= Seq::<ItemV>::empty());
                    // Here the gate is available, so the names give all that `handed_out` says.
                    Emitter::lemma_extends_next(&old(out).emitter(), &out.emitter());
                    lemma_handed_out(&stream, &*gate, &request_seen);
                    assert(handed_out(&stream, &*gate, q, &request_seen));
                }
                let wake = self.tell(reply, Ok(stream));
                (Some((q, root, released_items, label)), wake)
            },
            Err(why) => {
                let wake = self.tell(reply, Err(why));
                (None, wake)
            },
        }
    }

    /// **Stops the queue**: answers every waiting request with `Faulted`, and every one that is
    /// asked from then on. It appends the wakers of the waiting clients to `wake`. If a reader
    /// holds the lock of its slot, its answer joins the late ones, for [`Self::late_out`]. `false`:
    /// a client was enqueuing its request, so nothing was done, and the caller must call again.
    /// Stopping a stopped queue is allowed.
    pub fn stop(&self, wake: &mut Vec<W>) -> (done: bool) {
        proof {
            use_type_invariant(self);
        }
        let Some((q, held)) = self.queue.lock.take_within(MAX_LOCK_TRIES) else {
            return false;
        };
        held.put(AskedQueue { items: VecDeque::new(), stopped: true, rule: q.rule });
        let mut items = q.items;
        while let Some(asked) = items.pop_front()
            decreases items@.len(),
        {
            if let Some(w) = self.tell(asked.reply, Err(SubmitError::Faulted)) {
                wake.push(w);
            }
        }
        true
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use coral_runtime_session_tables::numbers::ValueNumbers;
    use coral_graph_ir::ids::NodeIx;
    use coral_plan_ir::plugin::links::Links;

    /// The row that the sessions of these tests run.
    const TEST_RULE: RuleIx = RuleIx(3);

    fn request(rule: RuleIx) -> Request {
        Request {
            inputs: Vec::new(),
            params: Vec::new(),
            rule,
        }
    }

    fn ends() -> (SubmissionSender<u64>, SubmissionReceiver<u64>) {
        let links = Links {
            across: 0,
            within: 0,
            kept: vec![],
            input_edge: 0,
            input_node: NodeIx(0),
            input_first: true,
            input_stage: 0,
            first_stage: 1,
            stage: 1,
            fed: true,
            feed: None,
            output: NodeIx(1),
            leaves: vec![],
            load_edge: 1,
            load_stage: 2,
            aux_input_kinds: vec![],
        };
        pair(
            TEST_RULE,
            AuxiliaryInputLedger::new(links, Arc::new(ValueNumbers::new(0, 0))),
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
    }

    /// A refusal that carries a number, so that tests can tell answers apart.
    fn refusal(asked: u64) -> Result<Stream<u64>, SubmitError> {
        Err(SubmitError::TooLarge { asked, limit: 0 })
    }

    fn number(a: Option<Result<Stream<u64>, SubmitError>>) -> Option<u64> {
        match a {
            Some(Err(SubmitError::TooLarge { asked, .. })) => Some(asked),
            _ => None,
        }
    }

    fn faulted(a: Option<Result<Stream<u64>, SubmitError>>) -> bool {
        matches!(a, Some(Err(SubmitError::Faulted)))
    }

    /// `None` means "not yet": the answer still arrives after it, once, and a client that asks
    /// again after that does not wait.
    #[test]
    fn an_answer_is_awaited_and_comes_once() {
        let (front, back) = ends();
        let mut a = front.ask(request(TEST_RULE), 0);
        assert!(a.take().is_none() && a.take().is_none());
        assert!(matches!(
            back.next().expect("it waits").reply.write(refusal(7)),
            Ok(None)
        ));
        assert_eq!(number(a.take()), Some(7));
        assert!(faulted(a.take()));
    }

    /// A request that names another row is answered at once and never reaches the session.
    #[test]
    fn another_row_is_invalid() {
        let (front, back) = ends();
        assert!(matches!(
            front.ask(request(RuleIx(4)), 0).take(),
            Some(Err(SubmitError::Invalid))
        ));
        assert_eq!(back.waiting(), 0);
    }

    /// Two requests, asked through two handles and answered in reverse order: each client gets its
    /// own answer.
    #[test]
    fn answers_in_the_other_order_reach_their_own_clients() {
        let (front, back) = ends();
        let (mut a, mut b) = (
            front.ask(request(TEST_RULE), 0),
            front.clone().ask(request(TEST_RULE), 0),
        );
        assert_eq!(back.waiting(), 2);
        let (first, second) = (back.next().expect("a waits"), back.next().expect("b waits"));
        assert!(
            matches!(second.reply.write(refusal(2)), Ok(None))
                && matches!(first.reply.write(refusal(1)), Ok(None))
        );
        assert_eq!((number(a.take()), number(b.take())), (Some(1), Some(2)));
        assert!(back.next().is_none());
    }

    /// A request whose client gave up while it waited is dropped and never admitted; the next one
    /// is still served. Both count as waiting.
    #[test]
    fn a_given_up_request_is_not_admitted() {
        let (front, back) = ends();
        front.ask(request(TEST_RULE), 0).give_up();
        let mut b = front.ask(request(TEST_RULE), 0);
        assert_eq!(back.waiting(), 2);
        assert!(back.next().is_none());
        assert!(matches!(
            back.next().expect("b waits").reply.write(refusal(2)),
            Ok(None)
        ));
        assert_eq!(number(b.take()), Some(2));
        assert_eq!(back.waiting(), 0);
    }

    /// Each request comes out with the label that it was asked with. One that was refused at once
    /// and one that was given up leave the others theirs.
    #[test]
    fn a_request_comes_out_with_its_own_label() {
        let (front, back) = ends();
        let _asked = [(30, TEST_RULE), (10, RuleIx(4)), (20, TEST_RULE)]
            .map(|(label, rule)| front.ask(request(rule), label));
        front.ask(request(TEST_RULE), 40).give_up();
        let _last = front.ask(request(TEST_RULE), 5);
        let out = [(); 4].map(|()| back.next().map(|a| a.label));
        assert_eq!(out, [Some(30), Some(20), None, Some(5)]);
    }

    /// An answer that is written after its client gave up, between the look and the answer, is
    /// dropped. If it stayed in the slot, it would never be freed.
    #[test]
    fn an_answer_to_nobody_is_dropped() {
        let (front, back) = ends();
        let a = front.ask(request(TEST_RULE), 0);
        let late = back.next().expect("it still waits");
        a.give_up();
        assert!(matches!(late.reply.write(refusal(7)), Ok(None)));
    }

    /// The system suspended a client while it looked for its answer: the session's thread
    /// continues, the answer is written later to the same client, and its waker is returned.
    #[test]
    fn a_client_that_sleeps_with_its_slot_waits_alone() {
        let (front, back) = ends();
        let (mut a, mut b) = (
            front.ask(request(TEST_RULE), 0),
            front.ask(request(TEST_RULE), 0),
        );
        assert!(!a.park(5));
        let (slot, held) = a.lock.take();
        let asked = back.next().expect("one that has its slot is there");
        assert_eq!(back.tell(asked.reply, refusal(7)), None);
        assert_eq!(
            back.tell(back.next().expect("b waits").reply, refusal(8)),
            None
        );
        assert_eq!(number(b.take()), Some(8));
        let mut wake = vec![];
        assert!(!back.late_out(&mut wake) && wake.is_empty());
        held.put(slot);
        assert!(back.late_out(&mut wake) && back.late_out(&mut wake));
        assert_eq!((wake, number(a.take())), (vec![5], Some(7)));
    }

    /// A client that is suspended while it enqueues its request does not block an iteration: no
    /// request is seen until it is done, and then both are.
    #[test]
    fn a_client_that_sleeps_as_it_asks_holds_up_no_turn() {
        let (front, back) = ends();
        let _a = front.ask(request(TEST_RULE), 0);
        let (q, held) = front.queue.lock.take();
        assert!(back.waiting() == 0 && back.next().is_none());
        held.put(q);
        let _b = front.ask(request(TEST_RULE), 0);
        assert_eq!(back.waiting(), 2);
    }

    /// Stopping does not wait for a client that holds the lock of its slot: the answer that was
    /// late and the one that says that the session is over both wait for `late_out`.
    #[test]
    fn a_stopped_session_leaves_no_late_answer() {
        let (front, back) = ends();
        let (mut a, mut b) = (
            front.ask(request(TEST_RULE), 0),
            front.ask(request(TEST_RULE), 0),
        );
        assert!(!a.park(5) && !b.park(6));
        let (slot, held) = a.lock.take();
        assert_eq!(
            back.tell(back.next().expect("a waits").reply, refusal(7)),
            None
        );
        let (other, holds) = b.lock.take();
        let mut wake = vec![];
        assert!(
            back.stop(&mut wake) && wake.is_empty() && !back.late_out(&mut wake) && wake.is_empty()
        );
        held.put(slot);
        holds.put(other);
        assert!(back.late_out(&mut wake));
        wake.sort_unstable();
        assert_eq!(
            (wake, number(a.take()), faulted(b.take())),
            (vec![5, 6], Some(7), true)
        );
    }

    /// Stopping answers the waiting requests and those asked after it: no client is left waiting.
    #[test]
    fn a_stopped_session_answers_all_with_faulted() {
        let (front, back) = ends();
        let (mut a, mut b) = (
            front.ask(request(TEST_RULE), 0),
            front.ask(request(TEST_RULE), 0),
        );
        assert!(back.stop(&mut vec![]));
        assert!(faulted(a.take()) && faulted(b.take()));
        assert!(
            faulted(front.ask(request(TEST_RULE), 0).take())
                && faulted(front.clone().ask(request(TEST_RULE), 0).take())
        );
        assert_eq!(back.waiting(), 0);
        assert!(back.stop(&mut vec![]));
    }

    /// A client that is suspended while it enqueues its request does not block the stop: the stop
    /// returns `false` and is called again, and then that request has its answer too.
    #[test]
    fn a_client_that_sleeps_as_it_asks_holds_up_no_stop() {
        let (front, back) = ends();
        let mut a = front.ask(request(TEST_RULE), 0);
        assert!(!a.park(5));
        let (q, held) = front.queue.lock.take();
        let mut wake = vec![];
        assert!(!back.stop(&mut wake) && !back.stop(&mut wake) && wake.is_empty());
        held.put(q);
        let mut b = front.ask(request(TEST_RULE), 0);
        assert!(back.stop(&mut wake));
        assert!(
            wake == [5]
                && faulted(a.take())
                && faulted(b.take())
                && faulted(front.ask(request(TEST_RULE), 0).take())
        );
    }

    /// Writing an answer returns the waker of the client that waits for it, the last one that it
    /// left, once.
    #[test]
    fn an_answer_gives_its_own_clients_waker() {
        let (front, back) = ends();
        let (mut a, b) = (
            front.ask(request(TEST_RULE), 0),
            front.ask(request(TEST_RULE), 0),
        );
        assert!(!a.park(1) && !b.park(2) && !a.park(3));
        assert!(matches!(
            back.next().expect("a waits").reply.write(refusal(7)),
            Ok(Some(3))
        ));
        assert!(a.park(4), "the answer lies there");
        assert_eq!(number(a.take()), Some(7));
        assert!(a.park(5), "the answer was taken");
        assert!(matches!(
            back.next().expect("b waits").reply.write(refusal(8)),
            Ok(Some(2))
        ));
    }

    /// Stopping returns the wakers of all clients that wait, and none of a client that gave up.
    #[test]
    fn stopping_gives_the_wakers_of_who_waits() {
        let (front, back) = ends();
        let (a, b, _c) = (
            front.ask(request(TEST_RULE), 0),
            front.ask(request(TEST_RULE), 0),
            front.ask(request(TEST_RULE), 0),
        );
        assert!(!a.park(1) && !b.park(2));
        b.give_up();
        let mut wake = vec![];
        assert!(back.stop(&mut wake) && wake == [1]);
        assert!(back.stop(&mut wake) && wake == [1]);
    }
}
