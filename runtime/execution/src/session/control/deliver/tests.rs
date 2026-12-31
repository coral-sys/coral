//! Tests of the places in a client's queue, for a rule that takes two candidates per record: each
//! record holds two places, and a delivery of both frees both.
use coral_runtime_session_tables::ids::InvocationId;
use super::*;
use coral_collections::short::ShortBytes;
use coral_runtime_plugin::plugin::StepOutput;
use coral_runtime_session_tables::lineage::{StepInputForm, RuleStages, StepEdge};
use coral_plan_ir::data::DeploymentData;
use coral_spec::model::value::{RuleIx, TensorCodec, WordKindData};
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_plan_ir::plugin::links::FeedLink;
use coral_graph_ir::plugin::list::Named;
use coral_runtime_plugin::plugin::step_rule::{Advance, Commit, CommitOutput, Depths, Ending};
use coral_spec::serving::request::Depth;
use coral_runtime_plugin::plugin::tensor::{TensorData, TensorRef};
use coral_runtime_plugin::plugin::serving::gate::Gate;
use coral_runtime_plugin::plugin::{Chunk, StreamItem};

/// Keeps the first of up to two candidates that follow a token. A test rule, not verified.
pub(in super::super) struct FirstOfTwo;

impl Named for FirstOfTwo {
    fn id_exec() -> &'static str {
        "test.rules/first-of-two"
    }
}

impl DecodeSpec<()> for FirstOfTwo {
    fn of_words(_: &[u64]) -> Option<Self> {
        Some(FirstOfTwo)
    }

    fn links_exec(_: &[u64]) -> Links {
        Links {
            across: 0,
            within: 0,
            kept: Vec::new(),
            input_edge: 0,
            input_node: NodeIx(0),
            input_first: true,
            input_stage: 0,
            first_stage: 0,
            stage: 0,
            fed: false,
            feed: None,
            output: NodeIx(2),
            leaves: Vec::new(),
            load_edge: 1,
            load_stage: 1,
            aux_input_kinds: Vec::new(),
        }
    }

    fn check_matches_deployment(_: &[u64], _: &DeploymentData) -> Result<(), &'static str> {
        Ok(())
    }
}

impl StepRule<()> for FirstOfTwo {
    type ReqState = ();

    fn width_exec(&self) -> u32 {
        2
    }

    fn valid(&self, out: &TensorRef<'_>) -> bool {
        first_token_id(*out) != NO_TOKEN
    }

    fn admits(&self, _: &Request) -> bool {
        true
    }

    fn max_steps_exec(&self, _: &Request) -> Option<u64> {
        Some(1000)
    }

    fn client_seed_exec(&self, _: &Request) -> Option<u64> {
        None
    }

    fn place_leaf_exec(&self, _: &Depths, _: Ghost<Depth>, _: NodeIx) -> TensorData {
        token_id(0)
    }

    fn request_leaf_exec(
        &self,
        _: &Request,
        _: u64,
        _: &Depths,
        _: Ghost<Depth>,
        _: NodeIx,
    ) -> TensorData {
        token_id(0)
    }

    fn leaf_shape_exec(&self, _: NodeIx, _: bool) -> Vec<u64> {
        Vec::new()
    }

    fn start(&self, _: &Request) {}

    /// As in the token rules: every token ID that was fed is a token ID.
    fn feed_check(
        &self,
        _: &[Option<TensorRef<'_>>],
        _: &[Option<u32>],
        fed: &[TensorRef<'_>],
    ) -> bool {
        fed.iter().all(|t| first_token_id(*t) != NO_TOKEN)
    }

    fn commit<'a>(&self, c: &Candidates<'a>, _: &mut ()) -> Advance<'a> {
        Advance {
            kept: Few::one(0),
            next: Few::one(Branch {
                candidate: 0,
                row: c.rows[0],
            }),
            commit: c.keep(&[0]),
        }
    }

    fn cut(&self, c: &Commit<'_>, _: &Request, before: u64) -> CommitOutput {
        let data = StepOutput::of_u32s(&[first_token_id(c.outputs()[0])]);
        CommitOutput {
            chunk: Some(Chunk {
                at: before,
                data,
                settled: true,
            }),
            ending: Ending::GoesOn,
        }
    }
}

const QUEUE: usize = 4;

/// The output of a step that chose no token, like a sampler's -1.
const NO_TOKEN: u32 = u32::MAX;

fn token_id(w: u32) -> TensorData {
    TensorData::of_u32s(&[w])
}

/// The token `w`, as the note of the step that it is fed to records it.
fn noted(w: u32) -> NotedToken {
    let t = token_id(w);
    NotedToken {
        codec: t.codec,
        bytes: ShortBytes::of(&t.bytes),
        shape: t.shape,
    }
}

fn first_token_id(t: TensorRef<'_>) -> u32 {
    u32::from_le_bytes(t.bytes[..4].try_into().expect("four bytes"))
}

/// The step schema of `FirstOfTwo`: one edge that chains, no window, and one token per row.
pub(in super::super) fn chain_schema() -> StepSchema {
    StepSchema {
        rule: RuleStages {
            stage: 0,
            input_stage: 0,
            first_stage: 0,
            input_first: true,
            fed: false,
            feed: None,
            across: 0,
            within: 0,
        },
        edges: vec![StepEdge {
            id: 0,
            chains: true,
            kept: false,
        }],
        input: 0,
        chain: 0,
        windows: Vec::new(),
        load_edge: 1,
        load_stage: 1,
        input_form: StepInputForm {
            codec: TensorCodec::Int(WordKindData::U32),
            shape: Vec::new(),
            width: 4,
        },
        values: Vec::new(),
        numbers: coral_runtime_session_tables::lineage::keys::ledger_for_kinds(&[], 0),
    }
}

/// A delivery with an open request, and its stream.
struct Client {
    d: Delivery<(), ()>,
    open: Outputs,
    gate: Gate,
}

impl Client {
    fn new() -> Self {
        let g = chain_schema();
        let emit = Emitter::new::<(), FirstOfTwo>(
            &FirstOfTwo,
            4,
            QUEUE,
            (2000, 0xA5),
            vec![],
            Ghost::assume_new(),
        );
        let d = Delivery::new(emit, FirstOfTwo::links_exec(&[]), &g)
            .expect("the graph has the links' edge");
        Client::over(d)
    }

    /// As `new`, but each step reads its token on the GPU.
    fn feeding() -> Self {
        let mut links = FirstOfTwo::links_exec(&[]);
        links.fed = true;
        links.feed = Some(FeedLink {
            edge: 2,
            join: NodeIx(1),
            from: links.output,
        });
        let mut g = chain_schema();
        g.edges.push(StepEdge {
            id: 2,
            chains: false,
            kept: false,
        });
        let emit = Emitter::new::<(), FirstOfTwo>(
            &FirstOfTwo,
            4,
            QUEUE,
            (2000, 0xA5),
            vec![],
            Ghost::assume_new(),
        );
        Client::over(Delivery::new(emit, links, &g).expect("the graph has the feed edge"))
    }

    fn over(d: Delivery<(), ()>) -> Self {
        let gate = Gate::new(Tracked::assume_new());
        Client {
            d,
            open: Outputs::new(),
            gate,
        }
    }

    /// Releases what was sent, as the session's owner does after each call.
    fn let_out(&mut self) {
        let released_by_request = &mut Tracked::assume_new();
        let mut wake = Vec::new();
        while !self.d.emit.release_pending_items::<(), FirstOfTwo>(
            &FirstOfTwo,
            None,
            &mut self.gate,
            released_by_request,
            (Ghost::assume_new(), Tracked::assume_new()),
            &mut wake,
        ) {}
    }

    fn serve(&mut self) -> (ReqId, Stream<()>) {
        let r = Request {
            inputs: Vec::new(),
            params: Vec::new(),
            rule: RuleIx(0),
        };
        let (q, s, _) = self
            .d
            .emit
            .admit::<(), FirstOfTwo>(&FirstOfTwo, r, &mut self.gate)
            .ok()
            .expect("admitted");
        (q, s)
    }

    /// Reserves `n` places for request `q`. `false`: there were too few.
    fn reserve(&mut self, q: &ReqId, n: usize) -> bool {
        (0..n).all(|_| {
            self.d.reserve::<(), FirstOfTwo>(
                &self.open,
                &FirstOfTwo,
                q,
                Ghost::assume_new(),
                Ghost::assume_new(),
            )
        })
    }

    fn end(&mut self, q: &ReqId, why: End) {
        self.d.end::<(), FirstOfTwo>(
            &mut self.open,
            &FirstOfTwo,
            q,
            why,
            Ghost::assume_new(),
            Ghost::assume_new(),
        );
        self.let_out();
    }

    /// Delivers the outputs of `steps`, which all follow step `after`, from invocation
    /// `invocation`.
    fn deliver(
        &mut self,
        q: &ReqId,
        record: u64,
        after: Option<usize>,
        steps: &[usize],
    ) -> DeliveryReport {
        self.try_deliver(q, record, after, steps)
            .unwrap_or_else(|e| panic!("refused: {:?}", e.why))
    }

    #[allow(
        clippy::result_large_err,
        reason = "as `Delivery::deliver`, which it calls"
    )]
    fn try_deliver(
        &mut self,
        q: &ReqId,
        record: u64,
        after: Option<usize>,
        steps: &[usize],
    ) -> Result<DeliveryReport, Refused<FewOwned<Readout>>> {
        let outs = steps.iter().enumerate().map(|(i, s)| Readout {
            note: StepNote {
                step: *s,
                req: ReqId(q.0),
                stage: 0,
                parents: few(&[after]),
                fed: None,
                is_first_output: after.is_none(),
            },
            invocation: InvocationId(record),
            batch_index: i as u32,
            out: StepOutput::of(token_id(*s as u32)),
        });
        let (g, w) = (Ghost::assume_new(), Ghost::assume_new());
        let r = self.d.deliver::<(), FirstOfTwo>(
            &mut self.open,
            &FirstOfTwo,
            &chain_schema().input_form,
            those(outs),
            g,
            w,
        );
        self.let_out();
        r
    }
}

/// The next item of the stream.
fn next(s: &mut Stream<()>) -> Option<StreamItem> {
    s.try_read_token().map(|w| w.open().1)
}

/// The token of the next chunk.
fn read(s: &mut Stream<()>) -> Option<u32> {
    match next(s)? {
        StreamItem::Chunk(c) => Some(first_token_id(c.data.as_ref())),
        StreamItem::End(_) => None,
    }
}

/// Two candidates per record, over many more records than the queue has places, for a client that
/// reads each token: a record always gets its two places, and at the end the whole queue is free.
#[test]
fn a_rule_of_two_candidates_gives_every_place_back() {
    let mut c = Client::new();
    let (q, mut s) = c.serve();
    assert!(c.reserve(&q, 1));
    assert!(!c.deliver(&q, 1, None, &[1]).ended);
    assert_eq!(read(&mut s), Some(1));
    let mut last = 1;
    for record in 2..200u64 {
        assert!(c.reserve(&q, 2), "record {record} lacks its places");
        let steps = [last + 1, last + 2];
        assert!(!c.deliver(&q, record, Some(last), &steps).ended);
        assert_eq!(read(&mut s), Some(steps[0] as u32), "record {record}");
        // The rule continues from the first candidate.
        last = steps[0];
    }
    assert!(c.reserve(&q, QUEUE), "a place is still held");
    assert!(!c.reserve(&q, 1), "more places than the queue has");
}

/// A request ends while a record still has outputs for it: they are dropped, and another request
/// keeps the places that it holds.
#[test]
fn a_late_output_is_dropped_and_takes_no_place_of_another() {
    let mut c = Client::new();
    let (a, _sa) = c.serve();
    let (b, mut sb) = c.serve();
    assert!(c.reserve(&a, 1) && c.reserve(&b, 1));
    c.end(&a, End::Cancelled);
    assert!(c.deliver(&a, 1, None, &[1]).ended);
    assert!(!c.deliver(&b, 1, None, &[2]).ended);
    assert_eq!(read(&mut sb), Some(2));
    assert!(c.reserve(&b, QUEUE), "b lost a place");
}

/// The client is gone, and releasing the items has noticed it: the next delivery ends the request
/// and says how.
#[test]
fn a_delivery_that_ends_a_request_says_how() {
    let mut c = Client::new();
    let (q, s) = c.serve();
    assert!(c.reserve(&q, 2));
    drop(s);
    c.let_out();
    let d = c.deliver(&q, 1, None, &[1]);
    assert!(d.ended && matches!(d.end, Some(End::Cancelled)));
    let late = c.deliver(&q, 2, Some(1), &[2]);
    assert!(late.ended && late.end.is_none(), "it was over before");
}

/// A request stops after its first output, with the next record in flight: the late outputs of that
/// record, one or several, are accepted and dropped, and its stream has the one token and then its
/// end. They are not first outputs, although the table has no entry for the request.
#[test]
fn late_outputs_of_a_later_step_are_dropped() {
    for late in [&[2usize][..], &[2, 3]] {
        let mut c = Client::new();
        let (q, mut s) = c.serve();
        assert!(c.reserve(&q, 1) && c.reserve(&q, late.len()));
        assert!(!c.deliver(&q, 1, None, &[1]).ended);
        c.end(&q, End::Shutdown);
        let d = c.deliver(&q, 2, Some(1), late);
        assert!(
            d.ended && d.end.is_none() && !d.kept && d.next.as_slice().is_empty(),
            "it was over before"
        );
        assert_eq!(read(&mut s), Some(1));
        assert!(matches!(next(&mut s), Some(StreamItem::End(End::Shutdown))));
        assert!(next(&mut s).is_none());
    }
}

/// A live request without an output accepts only its first one: the output of a later step is
/// refused until the one before it was delivered.
#[test]
fn a_later_step_before_the_first_output_is_refused() {
    let mut c = Client::new();
    let (q, _s) = c.serve();
    assert!(c.reserve(&q, 1));
    let e = c.try_deliver(&q, 1, Some(1), &[2]).err().expect("refused");
    assert!(matches!(e.why, CallRefusal::NotCompleted) && e.back.len() == 1);
    // Delivered in order, both are accepted.
    assert!(!c.deliver(&q, 1, None, &[1]).ended);
    assert!(c.reserve(&q, 1));
    assert!(!c.deliver(&q, 2, Some(1), &[2]).ended);
}

/// What the host writes into the leaf of a step whose token only the GPU has.
const FILLER: u32 = 0x7fff_ffff;

/// The indices of the links' edges in a graph whose steps continue over edge 0 and, if `with_edge`,
/// read their token on the GPU over edge 2.
fn feeding(with_edge: bool) -> Option<LinkIx> {
    let mut links = FirstOfTwo::links_exec(&[]);
    links.fed = true;
    links.feed = Some(FeedLink {
        edge: 2,
        join: NodeIx(1),
        from: links.output,
    });
    let mut g = chain_schema();
    if with_edge {
        g.edges.push(StepEdge {
            id: 2,
            chains: false,
            kept: false,
        });
    }
    LinkIx::find(&g, &links)
}

/// The output of step `step`, which follows step `after`. Its leaf holds `leaf`, and `gpu` is the
/// step from which the GPU fed it, if any.
fn fed_step(step: usize, after: usize, leaf: u32, gpu: Option<usize>) -> Readout {
    let note = StepNote {
        step,
        req: ReqId(0),
        stage: 0,
        parents: few(&[Some(after), gpu]),
        fed: Some(noted(leaf)),
        is_first_output: false,
    };
    Readout {
        note,
        invocation: InvocationId(7),
        batch_index: 0,
        out: StepOutput::of(token_id(100 + step as u32)),
    }
}

/// The tokens on which the candidates `outs` were computed, after step 4 put out 104.
fn token_ids_after_four(outs: &[Readout]) -> Result<Vec<u32>, CallRefusal> {
    let ix = feeding(true).expect("the graph has the feed edge");
    let open = [OpenBranch {
        step: 4,
        parents: few(&[Some(3), None]),
        out: StepOutput::of(token_id(104)),
    }];
    gather(&ix, &open, outs).map(|x| {
        x.fed
            .as_slice()
            .iter()
            .map(|t| first_token_id(*t))
            .collect()
    })
}

/// If the host fed the step, its token is the one in the leaf. If the GPU did, it is the output of
/// the step before, and the filler in the leaf is no token.
#[test]
fn a_step_fed_on_the_gpu_computed_on_the_output_before_it() {
    assert_eq!(
        token_ids_after_four(&[fed_step(5, 4, 104, None)]).ok(),
        Some(vec![104])
    );
    assert_eq!(
        token_ids_after_four(&[fed_step(5, 4, FILLER, Some(4))]).ok(),
        Some(vec![104])
    );
    // Within one record, the second step's token is the output of the first.
    let two = [
        fed_step(5, 4, FILLER, Some(4)),
        fed_step(6, 5, FILLER, Some(5)),
    ];
    assert_eq!(token_ids_after_four(&two).ok(), Some(vec![104, 105]));
}

/// The GPU fed the step from another step than the one it follows: refused, across records and
/// within one.
#[test]
fn a_step_fed_on_the_gpu_from_another_step_is_refused() {
    assert!(matches!(
        token_ids_after_four(&[fed_step(5, 4, FILLER, Some(3))]),
        Err(CallRefusal::BadBinding)
    ));
    let two = [
        fed_step(5, 4, FILLER, Some(4)),
        fed_step(6, 5, FILLER, Some(4)),
    ];
    assert!(matches!(
        token_ids_after_four(&two),
        Err(CallRefusal::BadBinding)
    ));
}

/// A graph without the feed edge of the links has no delivery.
#[test]
fn a_graph_without_the_feed_edge_is_refused() {
    assert!(feeding(false).is_none() && feeding(true).is_some());
}

/// **A step that puts out no token ends its own request, and no other.** Three requests share each
/// record, and each step reads its token on the GPU before the host has seen it. So the second
/// request's next step has run on something that is no token, which the rule would refuse. The rule
/// is never asked: the request has ended, and the late output is dropped. The two others get every
/// token.
#[test]
fn a_step_fed_with_no_token_ends_its_request_alone() {
    for bad in 1..4 {
        let mut c = Client::feeding();
        let mut all: Vec<_> = (0..3).map(|_| c.serve()).collect();
        for record in 1..6 {
            for (i, (id, stream)) in all.iter_mut().enumerate() {
                let q = ReqId(id.0);
                let step = 3 * record + i;
                let before = (record > 1).then(|| step - 3);
                let out = if i == 1 && record == bad {
                    NO_TOKEN
                } else {
                    step as u32
                };
                let note = StepNote {
                    step,
                    req: ReqId(q.0),
                    stage: 0,
                    parents: few(&[before, before]),
                    fed: before.map(|_| noted(FILLER)),
                    is_first_output: before.is_none(),
                };
                let live = i != 1 || record <= bad;
                assert_eq!(
                    c.reserve(&q, 1),
                    live,
                    "a request that ended takes no place"
                );
                let (g, w) = (Ghost::assume_new(), Ghost::assume_new());
                let outs = those([Readout {
                    note,
                    invocation: InvocationId(record as u64),
                    batch_index: i as u32,
                    out: StepOutput::of(token_id(out)),
                }]);
                let d = c.d.deliver::<(), FirstOfTwo>(
                    &mut c.open,
                    &FirstOfTwo,
                    &chain_schema().input_form,
                    outs,
                    g,
                    w,
                );
                c.let_out();
                let d = d.unwrap_or_else(|e| {
                    panic!("request {i}, record {record}: refused, {:?}", e.why)
                });
                assert_eq!(
                    d.ended,
                    i == 1 && record >= bad,
                    "request {i}, record {record}"
                );
                assert_eq!(d.end.is_some(), i == 1 && record == bad, "it ends once");
                let sent = (i != 1 || record < bad).then_some(step as u32);
                assert_eq!(read(stream), sent, "request {i}, record {record}");
            }
        }
    }
}

/// The list `of`.
fn few(of: &[Option<usize>]) -> Few<Option<usize>> {
    of.iter().fold(Few::new(), |f, x| f.and(*x))
}

/// These outputs in the form that a delivery takes.
fn those(outs: impl IntoIterator<Item = Readout>) -> FewOwned<Readout> {
    let mut all = FewOwned::new();
    outs.into_iter().for_each(|o| all.put(o));
    all
}

/// What a request may continue from, in a form that can be compared: each branch's step, parents
/// and token.
fn resume_points(b: &[OpenBranch]) -> Vec<(usize, Vec<Option<usize>>, u32)> {
    b.iter()
        .map(|b| {
            (
                b.step,
                b.parents.as_slice().to_vec(),
                first_token_id(b.out.as_ref()),
            )
        })
        .collect()
}

/// The outputs of steps 5 to `4 + n`, each after the one before.
fn outputs(n: usize) -> FewOwned<Readout> {
    those((5..5 + n).map(|s| fed_step(s, s - 1, 0, None)))
}

/// One branch is moved, several are copied, and both give the same result: for a record with one
/// output, and for each output of a record with three.
#[test]
fn a_branch_that_is_moved_is_the_one_that_would_be_copied() {
    for n in [1, 3] {
        for step in 0..n {
            let old = vec![OpenBranch {
                step: 4,
                parents: few(&[Some(3), None]),
                out: StepOutput::of(token_id(104)),
            }];
            let copied = branches(
                &outputs(n),
                &[Branch {
                    candidate: step as u32,
                    row: 0,
                }],
            );
            assert_eq!(
                resume_points(&moved(outputs(n), old, step)),
                resume_points(&copied),
                "output {step} of {n}"
            );
            assert_eq!(copied[0].step, 5 + step);
        }
    }
}

/// A plain delivery copies nothing: the request continues from the output's own bytes, in the list
/// that held its last branch, and the lists of its candidates allocate no memory.
#[test]
fn a_plain_delivery_copies_nothing() {
    let old = vec![OpenBranch {
        step: 4,
        parents: few(&[Some(3), None]),
        out: StepOutput::of(token_id(104)),
    }];
    let outs = outputs(1);
    let ix = feeding(true).expect("the graph has the feed edge");
    let x = gather(&ix, &old, &outs).unwrap_or_else(|_| panic!("step 5 follows step 4"));
    assert!(matches!(
        (&x.last, &x.predecessors, &x.fed, &x.outs, &x.batch_indices),
        (
            Few::One(_),
            Few::One(_),
            Few::One(_),
            Few::One(_),
            Few::One(_)
        )
    ));
    let (list, bytes) = (old.as_ptr(), outs[0].out.as_ref().bytes.as_ptr());
    let b = moved(outs, old, 0);
    assert_eq!(
        (b.as_ptr(), b[0].out.as_ref().bytes.as_ptr()),
        (list, bytes)
    );
}
