//! The output queue and emit together, with the skeleton's `OneByOne` rule (one word a step): two
//! requests with equal prompts, each read only from its own stream; a queue of one place that is
//! full, so its request waits while the other goes on; two records in flight with one free place,
//! refused; a reader that left, whose request ends with nothing logged; an output the rule may not
//! keep, which ends its request as a fault; and, with `Burst`, a cut of several words, which
//! reaches the stream whole. Also a leaf by the request that cannot be kept, refused when a session
//! opens, and a setting that is no word, refused at its own admission.
use coral_runtime_output_streams::emit::{gate_steps, Emitter, DeliveryOutcome};
use coral_runtime_output_streams::stream::Stream;
use coral_plan_ir::data::DeploymentData;
use coral_spec::model::value::{RuleIx, TensorCodec, WordKindData};
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_plan_ir::plugin::links::{LinkedLeaf, Links};
use coral_graph_ir::plugin::list::Named;
use coral_skeleton::chain::OneByOne;
use coral_runtime_plugin::plugin::kept_leaves::{take_leaf, LeafUnkept};
use coral_runtime_plugin::plugin::serving::gate::Gate;
use coral_runtime_plugin::plugin::step_rule::{
    Advance, Branch, Candidates, Commit, CommitOutput, Depths, Few, StepRule,
};
use coral_spec::serving::links::LeafDependence;
use coral_spec::serving::request::{Depth, ReqId};
use coral_runtime_plugin::plugin::{
    Chunk, End, NamedTensor, StepOutput, Request, StreamItem, SubmitError, TensorData, TensorRef,
};
use vstd::prelude::*;

/// `OneByOne`, except that its cut sends three words for each step: the step's word and the two
/// after it. A test rule, unverified: it shows that a chunk of several words passes the queue
/// whole.
struct Burst;

impl Named for Burst {
    fn id_exec() -> &'static str {
        "test.rules/burst"
    }
}

impl DecodeSpec<()> for Burst {
    fn of_words(w: &[u64]) -> Option<Self> {
        <OneByOne as DecodeSpec<()>>::of_words(w).map(|_| Burst)
    }

    fn links_exec(w: &[u64]) -> Links {
        <OneByOne as DecodeSpec<()>>::links_exec(w)
    }

    fn check_matches_deployment(w: &[u64], d: &DeploymentData) -> Result<(), &'static str> {
        <OneByOne as DecodeSpec<()>>::check_matches_deployment(w, d)
    }
}

impl StepRule<()> for Burst {
    type ReqState = ();

    fn width_exec(&self) -> u32 {
        <OneByOne as StepRule<()>>::width_exec(&OneByOne)
    }

    fn valid(&self, out: &TensorRef<'_>) -> bool {
        <OneByOne as StepRule<()>>::valid(&OneByOne, out)
    }

    fn admits(&self, q: &Request) -> bool {
        <OneByOne as StepRule<()>>::admits(&OneByOne, q)
    }

    fn max_steps_exec(&self, q: &Request) -> Option<u64> {
        <OneByOne as StepRule<()>>::max_steps_exec(&OneByOne, q)
    }

    fn client_seed_exec(&self, q: &Request) -> Option<u64> {
        <OneByOne as StepRule<()>>::client_seed_exec(&OneByOne, q)
    }

    fn leaf_shape_exec(&self, n: NodeIx, by_place: bool) -> Vec<u64> {
        <OneByOne as StepRule<()>>::leaf_shape_exec(&OneByOne, n, by_place)
    }

    fn place_leaf_exec(&self, on: &Depths, at: Ghost<Depth>, n: NodeIx) -> TensorData {
        <OneByOne as StepRule<()>>::place_leaf_exec(&OneByOne, on, at, n)
    }

    fn request_leaf_exec(
        &self,
        q: &Request,
        seed: u64,
        on: &Depths,
        at: Ghost<Depth>,
        n: NodeIx,
    ) -> TensorData {
        // A setting that the client sent stands as it is, a word of 64 bits.
        match q.param("setting").and_then(|t| t.words()?.word(0)) {
            Some(v) => wide(v as u64),
            None => <OneByOne as StepRule<()>>::request_leaf_exec(&OneByOne, q, seed, on, at, n),
        }
    }

    fn leaf_stays_exec(&self, n: NodeIx) -> bool {
        n == STAYS
    }

    fn start(&self, q: &Request) {
        <OneByOne as StepRule<()>>::start(&OneByOne, q)
    }

    fn feed_check(
        &self,
        last: &[Option<TensorRef<'_>>],
        up: &[Option<u32>],
        fed: &[TensorRef<'_>],
    ) -> bool {
        <OneByOne as StepRule<()>>::feed_check(&OneByOne, last, up, fed)
    }

    fn commit<'a>(&self, c: &Candidates<'a>, state: &mut ()) -> Advance<'a> {
        // Like `OneByOne` for one candidate; of several, which `OneByOne` never has, it keeps them
        // all.
        let x = <OneByOne as StepRule<()>>::commit(&OneByOne, c, state);
        let kept: Vec<u32> = (0..c.outs.len() as u32).collect();
        let next = Few::one(Branch {
            candidate: c.outs.len() as u32 - 1,
            row: c.rows[c.outs.len() - 1],
        });
        if c.outs.len() == 1 {
            x
        } else {
            Advance {
                commit: c.keep(&kept),
                kept: Few::of(kept),
                next,
            }
        }
    }

    fn cut(&self, c: &Commit<'_>, q: &Request, before: u64) -> CommitOutput {
        let x = <OneByOne as StepRule<()>>::cut(&OneByOne, c, q, before);
        let chunk = x.chunk.and_then(|ch| {
            let w = ch.data.as_ref().words()?.word(0)? as u32;
            Some(Chunk {
                at: 3 * ch.at,
                data: StepOutput::of_u32s(&[w, w + 1, w + 2]),
                settled: ch.settled,
            })
        });
        CommitOutput {
            chunk,
            ending: x.ending,
        }
    }
}

/// An emitter with the gate of its session, as the session's owner keeps it.
struct E {
    emit: Emitter<(), ()>,
    gate: Gate,
}

impl std::ops::Deref for E {
    type Target = Emitter<(), ()>;

    fn deref(&self) -> &Self::Target {
        &self.emit
    }
}

impl std::ops::DerefMut for E {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.emit
    }
}

impl E {
    fn new<R: StepRule<(), ReqState = ()>>(rule: &R, cap: usize, qcap: usize) -> Self {
        Self::keeping(rule, cap, qcap, vec![])
    }

    /// One that keeps `leaves` of each request.
    fn keeping<R: StepRule<(), ReqState = ()>>(
        rule: &R,
        cap: usize,
        qcap: usize,
        leaves: Vec<NodeIx>,
    ) -> Self {
        let emit = Emitter::new::<(), R>(rule, cap, qcap, (64, 0xA5), leaves, Ghost::assume_new());
        E {
            emit,
            gate: Gate::new(Tracked::assume_new()),
        }
    }

    fn admit<R: StepRule<(), ReqState = ()>>(
        &mut self,
        rule: &R,
        r: Request,
    ) -> Result<(ReqId, Stream<()>), SubmitError> {
        let (q, s, _) = self.emit.admit::<(), R>(rule, r, &mut self.gate)?;
        Ok((q, s))
    }

    /// Lets out what the last call sent.
    fn let_out<R: StepRule<(), ReqState = ()>>(&mut self, rule: &R) {
        let (released_by_request, mut wake) = (&mut Tracked::assume_new(), Vec::new());
        while !self.emit.release_pending_items::<(), R>(
            rule,
            None,
            &mut self.gate,
            released_by_request,
            (Ghost::assume_new(), Tracked::assume_new()),
            &mut wake,
        ) {}
    }
}

fn word(w: i32) -> TensorData {
    TensorData {
        codec: TensorCodec::Int(WordKindData::I32),
        shape: vec![1],
        bytes: w.to_le_bytes().to_vec(),
    }
}

/// A request with the prompt 1, 2, 3 and a budget of `budget` words.
fn request(budget: u32) -> Request {
    let prompt = NamedTensor {
        name: "prompt".into(),
        data: TensorData::of_u32s(&[1, 2, 3]),
    };
    let budget = NamedTensor {
        name: "budget".into(),
        data: TensorData::of_u32s(&[budget]),
    };
    Request {
        inputs: vec![prompt],
        params: vec![budget],
        rule: RuleIx(0),
    }
}

/// An emitter of four requests, each with a queue of one place.
fn emit() -> E {
    E::new(&OneByOne, 4, 1)
}

fn admit(e: &mut E, budget: u32) -> Option<(ReqId, Stream<()>)> {
    e.admit(&OneByOne, request(budget)).ok()
}

/// A request that the rule does not admit is refused as `Invalid`, and takes no request number: the
/// next one admitted gets it.
#[test]
fn what_the_rule_does_not_admit_is_refused_as_invalid() {
    let mut e = emit();
    let refused = e.admit(&OneByOne, request(0));
    assert!(matches!(refused, Err(SubmitError::Invalid)));
    let (q, _s) = admit(&mut e, 1).expect("admitted");
    assert_eq!(q.0, 0);
}

/// The leaves of `Burst` by the request: one with one value at all steps, and one that the rule
/// says nothing of.
const STAYS: NodeIx = NodeIx(1);
const MOVES: NodeIx = NodeIx(2);

/// The links of `Burst` with its two leaves by the request, and a leaf by place.
fn leaf_links() -> Links {
    let one = |node, mark| LinkedLeaf { node, mark };
    let leaves = vec![
        one(STAYS, LeafDependence::ByRequestLocal),
        one(MOVES, LeafDependence::ByRequestLocal),
        one(NodeIx(3), LeafDependence::ByPlace),
    ];
    Links {
        leaves,
        ..<OneByOne as DecodeSpec<()>>::links_exec(&[])
    }
}

/// One word of 64 bits.
fn wide(v: u64) -> TensorData {
    TensorData {
        codec: TensorCodec::Int(WordKindData::U64),
        shape: vec![1],
        bytes: v.to_le_bytes().to_vec(),
    }
}

/// A request for two words with the setting `v`.
fn settled(v: u64) -> Request {
    let mut r = request(2);
    r.params.push(NamedTensor {
        name: "setting".into(),
        data: wide(v),
    });
    r
}

/// What a session asks of each leaf that a plan of token rows reads, when it opens: one that moves
/// is refused, and so is a column that does not hold every setting. A leaf by place is none of
/// them.
#[test]
fn a_leaf_that_moves_is_refused_when_a_session_opens() {
    let (links, mut kept) = (leaf_links(), vec![]);
    let mut take = |n, word| take_leaf::<(), Burst>(&Burst, &links, (n, word), &mut kept);
    assert_eq!(take(MOVES, WordKindData::U32), Err(LeafUnkept::Moves));
    assert_eq!(take(STAYS, WordKindData::I32), Err(LeafUnkept::Narrow));
    assert_eq!(take(NodeIx(3), WordKindData::I32), Ok(()));
    assert_eq!(take(STAYS, WordKindData::U32), Ok(()));
    assert_eq!(take(STAYS, WordKindData::U32), Ok(()));
    assert_eq!(kept, [STAYS], "each once");
}

/// A setting that is no word of 32 bits is said to the client that sent it. It takes no request
/// number, and the request beside it goes on with its own.
#[test]
fn a_setting_that_is_no_word_is_refused_at_its_own_admission() {
    let mut e = E::keeping(&Burst, 4, 1, vec![STAYS]);
    let largest = u64::from(u32::MAX);
    let (q, _s) = e
        .admit(&Burst, settled(largest))
        .ok()
        .expect("the largest word");
    assert!(matches!(
        e.admit(&Burst, settled(largest + 1)),
        Err(SubmitError::Invalid)
    ));
    let (_, _, kept) = e
        .served_request::<(), Burst>(&Burst, &q)
        .expect("it is served");
    assert_eq!(kept.find(STAYS).map(|x| x.1), Some([u32::MAX].as_slice()));
    assert!(reserve(&mut e, &q));
    assert_eq!(first(&mut e, &q, 7), "sent");
    let (p, _t) = e.admit(&Burst, settled(5)).ok().expect("the next one");
    assert_eq!(p.0, 1);
}

fn reserve(e: &mut E, q: &ReqId) -> bool {
    e.reserve::<(), OneByOne>(&OneByOne, q)
}

fn outcome(s: DeliveryOutcome<'_, ()>) -> &'static str {
    match s {
        DeliveryOutcome::OutputDelivered {
            end: Some(End::Done),
            ..
        } => "ended as done",
        DeliveryOutcome::OutputDelivered {
            end: Some(End::Fault),
            ..
        } => "ended as a fault",
        DeliveryOutcome::OutputDelivered { end: Some(_), .. } => {
            "ended for a reason that no delivery has"
        }
        DeliveryOutcome::OutputDelivered { end: None, .. } => "sent",
        DeliveryOutcome::Wait(_) => "wait",
        DeliveryOutcome::RequestNotServed => "gone",
        DeliveryOutcome::Left => "left",
        DeliveryOutcome::RequestFaulted => "fault",
    }
}

/// Delivers request `q`'s first output, the word `w`.
fn first(e: &mut E, q: &ReqId, w: i32) -> &'static str {
    let out = word(w);
    let sent = e.deliver_input::<(), OneByOne>(
        &OneByOne,
        ReqId(q.0),
        out.as_ref(),
        Ghost::assume_new(),
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    let how = outcome(sent);
    e.let_out(&OneByOne);
    how
}

/// Delivers one more step of request `q`, which put out `w` after the word `last`.
fn next(e: &mut E, q: &ReqId, last: i32, w: i32) -> &'static str {
    let (last, out) = (word(last), word(w));
    let lasts = [Some(last.as_ref())];
    let outs = [out.as_ref()];
    let c = Candidates {
        req: ReqId(q.0),
        last: &lasts,
        up: &[None],
        fed: None,
        outs: &outs,
        rows: &[0],
        steps: Ghost::assume_new(),
    };
    let how =
        outcome(e.deliver::<(), OneByOne>(&OneByOne, c, Ghost::assume_new(), Ghost::assume_new()));
    e.let_out(&OneByOne);
    how
}

/// What the stream reads next: a chunk as its place and words, an end, or nothing yet.
fn read(s: &mut Stream<()>) -> String {
    match s.try_read_token().map(|w| w.open().1) {
        Some(StreamItem::Chunk(c)) => {
            let t = c.data.as_ref();
            let Some(w) = t.words() else {
                return "no integer words".into();
            };
            let words: Vec<String> = (0..w.len())
                .filter_map(|i| w.word(i))
                .map(|w| w.to_string())
                .collect();
            format!("word {} at {}", words.join(" "), c.at)
        }
        Some(StreamItem::End(End::Done)) => "done".into(),
        Some(StreamItem::End(End::Cancelled)) => "cancelled".into(),
        Some(StreamItem::End(End::Shutdown)) => "shutdown".into(),
        Some(StreamItem::End(End::Unserved)) => "unserved".into(),
        Some(StreamItem::End(End::Fault)) => "fault".into(),
        None => "nothing".into(),
    }
}

/// Request a's queue of one place is full: a cannot reserve and its delivery waits, changing
/// nothing, while b, with an equal prompt, goes on. Each stream reads only its own words, in order,
/// then its one end.
#[test]
fn a_full_queue_waits_and_the_other_request_goes_on() {
    let mut e = emit();
    let (a, mut sa) = admit(&mut e, 3).expect("admitted");
    let (b, mut sb) = admit(&mut e, 3).expect("admitted");
    assert!(reserve(&mut e, &a));
    assert!(
        !reserve(&mut e, &a),
        "two records in flight and one free place: refused"
    );
    assert_eq!(first(&mut e, &a, 7), "sent");
    assert!(!reserve(&mut e, &a), "the queue is full: a waits");
    assert_eq!(
        next(&mut e, &a, 7, 8),
        "wait",
        "no place held: nothing changes"
    );
    assert!(reserve(&mut e, &b));
    assert_eq!(first(&mut e, &b, 70), "sent", "b goes on");
    assert_eq!(read(&mut sb), "word 70 at 0");
    assert_eq!(read(&mut sa), "word 7 at 0");
    assert!(reserve(&mut e, &a), "a's reader read: a may go on");
    assert_eq!(next(&mut e, &a, 7, 8), "sent");
    assert_eq!(read(&mut sa), "word 8 at 1");
    assert!(reserve(&mut e, &a));
    assert_eq!(
        next(&mut e, &a, 8, 9),
        "ended as done",
        "the third word spends the budget"
    );
    assert_eq!(
        (read(&mut sa), read(&mut sa), read(&mut sa)),
        ("word 9 at 2".into(), "done".into(), "nothing".into())
    );
    assert!(!e.is_live(&a));
    assert_eq!(read(&mut sb), "nothing", "a's words never reach b's stream");
    assert!(e.is_live(&b));
}

/// The reader leaves while its request holds a place: the next push is refused, nothing is logged,
/// and the request ends as cancelled.
#[test]
fn a_reader_that_left_ends_its_request_with_nothing_logged() {
    let mut e = emit();
    let (a, mut sa) = admit(&mut e, 5).expect("admitted");
    assert!(reserve(&mut e, &a));
    assert_eq!(first(&mut e, &a, 7), "sent");
    assert_eq!(read(&mut sa), "word 7 at 0");
    assert!(reserve(&mut e, &a));
    drop(sa);
    // The step's thread looks at its clients as it lets words out, and finds it gone.
    e.let_out(&OneByOne);
    assert_eq!(next(&mut e, &a, 7, 8), "left");
    assert!(!e.is_live(&a));
    assert!(!reserve(&mut e, &a), "an ended request holds no place");
    assert_eq!(next(&mut e, &a, 8, 9), "gone");
}

/// A look says no for a request that nobody has, for a place that is held or full, and once the
/// client left.
#[test]
fn a_look_at_the_room_says_what_the_next_reserve_does() {
    let mut e = emit();
    let nobody = ReqId(77);
    assert_eq!((e.peek_next_id(), e.max_request_steps_allowed()), (0, 64));
    assert_eq!(
        (e.has_client(&nobody), e.can_reserve(&nobody)),
        (false, false)
    );
    let (q, mut s) = admit(&mut e, 5).expect("admitted");
    assert_eq!(e.peek_next_id(), q.0 + 1);
    assert!(e.has_client(&q) && e.can_reserve(&q) && reserve(&mut e, &q));
    assert!(
        !e.can_reserve(&q) && !reserve(&mut e, &q),
        "the one place is held"
    );
    assert_eq!(first(&mut e, &q, 4), "sent");
    assert!(
        !e.can_reserve(&q) && !reserve(&mut e, &q),
        "the one place is full"
    );
    let _ = read(&mut s);
    assert!(e.can_reserve(&q), "the client read, so its place is free");
    drop(s);
    assert!(
        e.is_live(&q) && !e.has_client(&q) && !e.can_reserve(&q),
        "it is served until a delivery finds the client gone"
    );
}

/// The server cannot serve request a and ends it: its client reads the word it was sent, then that
/// end and nothing more, while b goes on.
#[test]
fn a_request_that_cannot_be_served_ends_alone() {
    let mut e = emit();
    let (a, mut sa) = admit(&mut e, 5).expect("admitted");
    let (b, mut sb) = admit(&mut e, 5).expect("admitted");
    assert!(reserve(&mut e, &a));
    assert_eq!(first(&mut e, &a, 7), "sent");
    e.end::<(), OneByOne>(&OneByOne, &a, End::Unserved);
    e.let_out(&OneByOne);
    assert_eq!(
        (read(&mut sa), read(&mut sa), read(&mut sa)),
        ("word 7 at 0".into(), "unserved".into(), "nothing".into())
    );
    assert!(!e.is_live(&a));
    assert!(reserve(&mut e, &b));
    assert_eq!(first(&mut e, &b, 70), "sent");
    assert_eq!(read(&mut sb), "word 70 at 0");
}

/// A first output the rule may not keep (a negative word) ends its request as a fault, with nothing
/// sent before the end.
#[test]
fn an_output_the_rule_may_not_keep_ends_the_request_as_a_fault() {
    let mut e = emit();
    let (a, mut sa) = admit(&mut e, 5).expect("admitted");
    assert!(reserve(&mut e, &a));
    assert_eq!(first(&mut e, &a, -1), "fault");
    assert_eq!(
        (read(&mut sa), read(&mut sa)),
        ("fault".into(), "nothing".into())
    );
    assert!(!e.is_live(&a));
}

/// A later output that the rule may not keep stops its request: the delivery is logged, and says
/// that it ended it as a fault.
#[test]
fn a_later_output_the_rule_may_not_keep_ends_the_request_as_a_fault() {
    let mut e = emit();
    let (a, mut sa) = admit(&mut e, 5).expect("admitted");
    assert!(reserve(&mut e, &a));
    assert_eq!(first(&mut e, &a, 7), "sent");
    assert_eq!(read(&mut sa), "word 7 at 0");
    assert!(reserve(&mut e, &a));
    assert_eq!(next(&mut e, &a, 7, -1), "ended as a fault");
    assert_eq!(
        (read(&mut sa), read(&mut sa)),
        ("fault".into(), "nothing".into())
    );
    assert!(!e.is_live(&a));
}

/// A cut of several words, `Burst`'s three a step, reaches the stream as one chunk, whole and in
/// order.
#[test]
fn a_delivery_of_several_words_reaches_the_stream_whole() {
    let mut e = E::new(&Burst, 4, 1);
    let (a, mut sa) = e.admit(&Burst, request(3)).ok().expect("admitted");
    assert!(e.reserve::<(), Burst>(&Burst, &a));
    let out = word(7);
    let sent = e.deliver_input::<(), Burst>(
        &Burst,
        ReqId(a.0),
        out.as_ref(),
        Ghost::assume_new(),
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    assert_eq!(outcome(sent), "sent");
    e.let_out(&Burst);
    assert_eq!(read(&mut sa), "word 7 8 9 at 0");
    assert!(e.reserve::<(), Burst>(&Burst, &a));
    let (last, out) = (word(7), word(20));
    let lasts = [Some(last.as_ref())];
    let outs = [out.as_ref()];
    let c = Candidates {
        req: ReqId(a.0),
        last: &lasts,
        up: &[None],
        fed: None,
        outs: &outs,
        rows: &[0],
        steps: Ghost::assume_new(),
    };
    let sent = e.deliver::<(), Burst>(&Burst, c, Ghost::assume_new(), Ghost::assume_new());
    assert_eq!(outcome(sent), "sent");
    e.let_out(&Burst);
    assert_eq!(
        (read(&mut sa), read(&mut sa)),
        ("word 20 21 22 at 3".into(), "nothing".into())
    );
}

/// What a delivery sent is not seen before it is let out, and the word and the end that came with
/// it are let out at once.
#[test]
fn an_item_waits_for_its_release() {
    let mut e = emit();
    let (a, mut sa) = admit(&mut e, 1).expect("admitted");
    assert!(reserve(&mut e, &a));
    let out = word(7);
    let sent = e.deliver_input::<(), OneByOne>(
        &OneByOne,
        ReqId(a.0),
        out.as_ref(),
        Ghost::assume_new(),
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    assert_eq!(outcome(sent), "ended as done");
    assert_eq!(read(&mut sa), "nothing", "the claim is not shown yet");
    e.let_out(&OneByOne);
    assert_eq!(
        (read(&mut sa), read(&mut sa), read(&mut sa)),
        ("word 7 at 0".into(), "done".into(), "nothing".into())
    );
}

/// A client that does not read keeps nobody else waiting: the other's words come.
#[test]
fn a_client_that_does_not_read_holds_up_nobody() {
    let mut e = emit();
    let (a, _sa) = admit(&mut e, 3).expect("admitted");
    let (b, mut sb) = admit(&mut e, 3).expect("admitted");
    assert!(reserve(&mut e, &a) && reserve(&mut e, &b));
    assert_eq!(
        (first(&mut e, &a, 7), first(&mut e, &b, 70)),
        ("sent", "sent")
    );
    assert_eq!(read(&mut sb), "word 70 at 0");
    assert!(reserve(&mut e, &b), "b's queue has room though a's is full");
    assert_eq!(next(&mut e, &b, 70, 71), "sent");
    assert_eq!(read(&mut sb), "word 71 at 1");
}

/// The gate hands the rule's own list on where the rule may keep every output, and makes a new one
/// where it may not. For one candidate and for two, one after the other, both say what the general
/// gate says of the same candidates: a step whose output may not be kept leaves, and every step
/// after it.
#[test]
fn a_delivery_keeps_what_the_general_gate_leaves() {
    let left = |words: &[i32]| {
        let mut e = E::new(&Burst, 4, 2);
        let (a, _sa) = e.admit(&Burst, request(5)).ok().expect("admitted");
        assert!(e.reserve::<(), Burst>(&Burst, &a) && e.reserve::<(), Burst>(&Burst, &a));
        let (last, outs) = (word(7), words.iter().map(|w| word(*w)).collect::<Vec<_>>());
        let _first = e.deliver_input::<(), Burst>(
            &Burst,
            ReqId(a.0),
            last.as_ref(),
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        );
        let refs: Vec<TensorRef<'_>> = outs.iter().map(TensorData::as_ref).collect();
        let (lasts, up): (Vec<_>, Vec<_>) = (0..words.len() as u32)
            .map(|j| {
                if j == 0 {
                    (Some(last.as_ref()), None)
                } else {
                    (None, Some(j - 1))
                }
            })
            .unzip();
        let rows: Vec<u32> = (0..words.len() as u32).collect();
        let steps = Ghost::assume_new();
        let c = Candidates {
            req: ReqId(a.0),
            last: &lasts,
            up: &up,
            fed: None,
            outs: &refs,
            rows: &rows,
            steps,
        };
        let general = gate_steps::<(), Burst>(&Burst, &c, &rows);
        let sent = e.deliver::<(), Burst>(&Burst, c, Ghost::assume_new(), Ghost::assume_new());
        let DeliveryOutcome::OutputDelivered {
            gated_candidates: kept,
            end: ended,
            ..
        } = sent
        else {
            panic!("{words:?} was not delivered")
        };
        let kept = kept.as_slice().to_vec();
        assert_eq!(kept, general, "{words:?}");
        assert_eq!(
            matches!(ended, Some(End::Fault)),
            general != rows,
            "{words:?}"
        );
        kept
    };
    assert_eq!((left(&[20]), left(&[-1])), (vec![0], vec![]));
    assert_eq!(
        (left(&[20, 30]), left(&[20, -1]), left(&[-1, 30])),
        (vec![0, 1], vec![0], vec![])
    );
}
