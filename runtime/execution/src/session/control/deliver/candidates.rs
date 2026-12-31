//! The candidates of one request in one record (`gather`), built from what the handle noted of
//! their steps at submission and from the outputs that the request may continue from, and why they
//! are linked as the step rule's links say.
use coral_runtime_session_tables::ids::InvocationId;
use coral_runtime_session_tables::lineage::StepSchema;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    edge, lemma_parent_known, lemma_parent_prefix, lemma_parents_known_prefix, num_is,
    parents_known,
};
use coral_runtime_session_tables::refused::CallRefusal;
use coral_collections::{few::Few, short::ShortBytes};
use coral_runtime_plugin::plugin::StepOutput;
use crate::session::control::outputs::OpenBranch;
use coral_plan_ir::plugin::links::Links;
use coral_spec::serving::links::LinksV;
use coral_spec::serving::request::{ReqId, Served};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::*;
use coral_runtime_plugin::plugin::tensor::TensorRef;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::tensor::tensors;
use coral_spec::model::value::{TensorCodec, TensorDataV};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::aux_input_edge;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{EdgeId, StageId, StepGraph, StepId, ValueId, parent};
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::graph::step_graph_extends;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::in_invocation;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{follows, keeps_parents};

verus! {

/// **The value that the engine put into a step's input leaf**, as a tensor of its own, usually a
/// token. A few bytes are stored in the note itself, since every running request has one in flight.
pub struct NotedToken {
    /// The number format.
    pub codec: TensorCodec,
    /// The dimensions; none for a single element.
    pub shape: Vec<u64>,
    /// The bytes.
    pub bytes: ShortBytes,
}

impl View for NotedToken {
    type V = TensorDataV;

    // verus-lint: allow(no-new-open-spec): a view
    open spec fn view(&self) -> TensorDataV {
        TensorDataV { codec: self.codec, shape: nats(self.shape@), bytes: self.bytes@ }
    }
}

impl NotedToken {
    /// The tensor, borrowed.
    pub fn as_ref(&self) -> (t: TensorRef<'_>)
        ensures
            t@ == self@,
    {
        TensorRef { codec: self.codec, shape: self.shape.as_slice(), bytes: self.bytes.as_slice() }
    }
}

/// What the handle noted of a step that emits when it submitted the step's record. A policy may
/// drop the step before its output arrives, so nothing here is looked up again.
pub struct StepNote {
    /// The step's number in the run.
    pub step: usize,
    /// Its request.
    pub req: ReqId,
    /// Its stage.
    pub stage: u64,
    /// Its parent's number on each edge of the step schema.
    pub parents: Few<Option<usize>>,
    /// The value the engine put into the input leaf. `None`: it put nothing there.
    pub fed: Option<NotedToken>,
    /// Whether it is the request's first output step.
    pub is_first_output: bool,
}

/// One step's output, back on the host.
pub struct Readout {
    /// The step.
    pub note: StepNote,
    /// The plan invocation that ran it.
    pub invocation: InvocationId,
    /// Its index in the record's batch: a hint for the code that continues from the output. No
    /// claim reads it.
    pub batch_index: u32,
    /// Its output.
    pub out: StepOutput,
}

/// The rule's links as places in the step schema's list of edges.
pub(crate) struct LinkIx {
    across: usize,
    within: usize,
    /// For each edge that later steps keep, its place. `None`: it is the edge of a kind of
    /// auxiliary input, which is no edge of the step schema. A row's key says what the row reads
    /// there, and a step that gives an output reads nothing there.
    kept: Vec<Option<usize>>,
    stage: u64,
    fed: bool,
    /// The edge over which a step reads its token on the GPU, if there is one.
    feed: Option<usize>,
}

/// `at` is the place of the kept edge `e` in `g`, or `None` if `e` is the edge of a kind of
/// auxiliary input.
spec fn kept_at(g: StepSchema, l: LinksV, at: Option<usize>, e: EdgeId) -> bool {
    match at {
        Some(i) => i < g.edges@.len() && edge(g, i as int) == e,
        None => aux_input_edge(l, e),
    }
}

/// Whether `id` is the edge of a kind of auxiliary input.
fn on_value(l: &Links, id: u64) -> (r: bool)
    ensures
        r ==> aux_input_edge(l@, EdgeId(id as nat)),
{
    let mut k: usize = 0;
    while k < l.aux_input_kinds.len()
        invariant
            k <= l.aux_input_kinds@.len(),
        decreases l.aux_input_kinds@.len() - k,
    {
        if l.aux_input_kinds[k].edge == id {
            assert(l@.aux_input_kinds[k as int] == l.aux_input_kinds@[k as int]@);
            return true;
        }
        k += 1;
    }
    false
}

impl LinkIx {
    /// These places are where the edges of the links are in `g`.
    pub(crate) closed spec fn of_links(&self, g: StepSchema, l: LinksV) -> bool {
        &&& self.across < g.edges@.len() && edge(g, self.across as int) == l.across
        &&& self.within < g.edges@.len() && edge(g, self.within as int) == l.within
        &&& self.kept@.len() == l.kept.len()
        &&& forall|k: int|
            0 <= k < self.kept@.len() ==> kept_at(g, l, #[trigger] self.kept@[k], l.kept[k])
        &&& StageId(self.stage as nat) == l.stage
        &&& self.fed == l.fed
        &&& self.feed is Some == l.feed is Some
        &&& self.feed matches Some(k) ==> k < g.edges@.len() && edge(g, k as int) == l.feed->0.edge
    }

    /// Finds the links' edges in the schema. `None`: one is missing.
    pub(crate) fn find(g: &StepSchema, l: &Links) -> (x: Option<Self>)
        ensures
            x matches Some(x) ==> x.of_links(*g, l@),
    {
        let across = place_of(g, l.across)?;
        let within = place_of(g, l.within)?;
        let mut kept: Vec<Option<usize>> = Vec::new();
        let mut k: usize = 0;
        while k < l.kept.len()
            invariant
                k <= l.kept@.len(),
                kept@.len() == k,
                forall|i: int| 0 <= i < k ==> kept_at(*g, l@, #[trigger] kept@[i], l@.kept[i]),
            decreases l.kept@.len() - k,
        {
            let e = l.kept[k];
            let at = if on_value(l, e) {
                None
            } else {
                Some(place_of(g, e)?)
            };
            kept.push(at);
            k += 1;
        }
        let feed = match &l.feed {
            Some(f) => Some(place_of(g, f.edge)?),
            None => None,
        };
        Some(LinkIx { across, within, kept, stage: l.stage, fed: l.fed, feed })
    }
}

/// The place of edge `id` in the schema's list.
fn place_of(g: &StepSchema, id: u64) -> (k: Option<usize>)
    ensures
        k matches Some(k) ==> k < g.edges@.len() && g.edges@[k as int].id == id,
{
    let mut k: usize = 0;
    while k < g.edges.len()
        invariant
            k <= g.edges@.len(),
        decreases g.edges@.len() - k,
    {
        if g.edges[k].id == id {
            return Some(k);
        }
        k += 1;
    }
    None
}

// ---------------------------------------------------------------- What a readout says
/// The step of a readout.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn step_of(x: Readout) -> StepId {
    StepId(x.note.step as nat)
}

/// What the requests were served with, the step rule's links and the step schema: every fact about
/// an output speaks of these.
pub ghost struct SeenOutputs {
    /// The run, and the requests with their steps.
    pub served: Served,
    /// The links.
    pub links: LinksV,
    /// The graph.
    pub schema: StepSchema,
}

/// Step `s` reads no auxiliary input of a request: it has no parent on the edge of any kind. This
/// holds of every step that gives an output, since the last row of a prompt is a text token.
#[verifier::opaque]
pub open spec fn reads_no_value(d: StepGraph, l: LinksV, s: StepId) -> bool {
    forall|k: int|
        0 <= k < l.aux_input_kinds.len() ==> parent(
            d,
            s,
            (#[trigger] l.aux_input_kinds[k]).edge,
        ) is None
}

/// The step reads none in a graph with more steps either.
pub proof fn lemma_no_value_later(d0: StepGraph, d1: StepGraph, l: LinksV, s: StepId)
    requires
        reads_no_value(d0, l, s),
        d0.steps.len() <= d1.steps.len(),
        forall|i: int| 0 <= i < d0.steps.len() ==> d1.steps[i] == d0.steps[i],
        s.0 < d0.steps.len(),
    ensures
        reads_no_value(d1, l, s),
{
    reveal(reads_no_value);
    assert forall|k: int| 0 <= k < l.aux_input_kinds.len() implies parent(
        d1,
        s,
        (#[trigger] l.aux_input_kinds[k]).edge,
    ) is None by {
        lemma_parent_prefix(d0, d1, s, l.aux_input_kinds[k].edge);
    }
}

/// **What is proved of an output when its `Readout` is made** (by the handle for the note, and by
/// the runner for the record): the step is one of its request's own, with the noted stage and
/// parents; the engine fed it as noted; and it ran in the record, which emitted the output at the
/// links' output node.
#[verifier::opaque]
pub open spec fn readout_proved(v: SeenOutputs, x: Readout) -> bool {
    let (r, s) = (v.served.r, step_of(x));
    let id = ValueId { step: s, node: v.links.input_node };
    &&& s.0 < r.step_graph.steps.len() && r.step_graph.steps[s.0 as int].stage == StageId(
        x.note.stage as nat,
    )
    &&& parents_known(r.step_graph, v.schema, s, x.note.parents@) && reads_no_value(
        r.step_graph,
        v.links,
        s,
    )
    &&& v.served.m.contains_key(x.note.req) && v.served.m[x.note.req].own.contains(s)
    &&& x.note.is_first_output ==> s == StepId(v.served.m[x.note.req].first_out)
        && r.step_graph.steps[s.0 as int].stage == v.links.first_stage
    &&& match x.note.fed {
        // If only the GPU had the step's token, `t` is the filler, on which no step computes
        // (`computed_on`).
        Some(t) => r.engine_fed.contains(id) && r.ingress.contains_key(id) && t@.meaning(
            v.served.sem.codecs,
        ) == Some(r.ingress[id]),
        None => !r.engine_fed.contains(id),
    }
    &&& in_invocation(r, x.invocation.0 as int, s)
    &&& emitted_at(v.served.sem, r, x.invocation.0 as nat, s, v.links.output, x.out@)
    &&& x.out@.wf()
}

/// The outputs are of one plan invocation and one request.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn same_request_and_record(
    outs: Seq<Readout>,
    q: ReqId,
    invocation: InvocationId,
) -> bool {
    forall|j: int|
        0 <= j < outs.len() ==> (#[trigger] outs[j]).note.req == q && outs[j].invocation
            == invocation
}

/// The request may continue from `b`: it is a branch of entry `i`, and no later entry continued
/// from it. Its step is one of the request's own, and a record of the run emitted the output for
/// it. So a row that feeds `b` feeds what the request's own step gave.
pub(crate) open spec fn open_at<S>(
    h: Deliveries<S>,
    v: SeenOutputs,
    q: ReqId,
    i: int,
    b: OpenBranch,
) -> bool {
    &&& 0 <= i < h.len() && h[i].req == q
    &&& !h[i].stopped()
    &&& h[i].branches().contains((StepId(b.step as nat), b.out@))
    &&& parents_known(v.served.r.step_graph, v.schema, StepId(b.step as nat), b.parents@)
        && reads_no_value(v.served.r.step_graph, v.links, StepId(b.step as nat))
    &&& b.step < v.served.r.step_graph.steps.len()
    &&& v.served.m.contains_key(q) && v.served.m[q].own.contains(StepId(b.step as nat))
    &&& exists|k: nat| #[trigger]
        emitted_at(v.served.sem, v.served.r, k, StepId(b.step as nat), v.links.output, b.out@)
    &&& forall|i2: int|
        i < i2 < h.len() && (#[trigger] h[i2]).req == q ==> steps_in(v.served.r.step_graph, h[i2])
            && !h[i2].goes_on_from(v.served.r.step_graph, StepId(b.step as nat), v.links.across)
}

/// The steps that an entry judged are steps of the run.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn steps_in<S>(d: StepGraph, s: Delivered<S>) -> bool {
    s.judged matches Some(x) ==> x.c.steps.len() == x.c.outs.len() && forall|j: int|
        0 <= j < x.c.steps.len() ==> (#[trigger] x.c.steps[j]).0 < d.steps.len()
}

/// `open` are outputs that the request may continue from.
#[verifier::opaque]
pub(crate) open spec fn all_open<S>(
    h: Deliveries<S>,
    v: SeenOutputs,
    q: ReqId,
    open: Seq<OpenBranch>,
) -> bool {
    exists|i: int| #[trigger] open_since(h, v, q, i, open)
}

/// They are open branches of entry `i`.
pub(crate) open spec fn open_since<S>(
    h: Deliveries<S>,
    v: SeenOutputs,
    q: ReqId,
    i: int,
    open: Seq<OpenBranch>,
) -> bool {
    forall|b: int| 0 <= b < open.len() ==> open_at(h, v, q, i, #[trigger] open[b])
}

// ---------------------------------------------------------------- Where each candidate goes on
// from
/// `a` names step number `b`.
spec fn is_step_number(a: Option<usize>, b: usize) -> bool {
    a == Some(b)
}

/// Two steps have the same parent on every edge the links keep.
spec fn same_kept(ix: LinkIx, a: Seq<Option<usize>>, b: Seq<Option<usize>>) -> bool {
    forall|k: int|
        0 <= k < ix.kept@.len() ==> (#[trigger] ix.kept@[k] matches Some(e) ==> a[e as int]
            == b[e as int])
}

/// Candidate `j` follows the earlier candidate `up`, or, if that is `None`, an open branch whose
/// output is `last`.
spec fn candidate_follows(
    ix: LinkIx,
    open: Seq<OpenBranch>,
    outs: Seq<Readout>,
    j: int,
    up: Option<u32>,
    last: Option<TensorDataV>,
) -> bool {
    let p = outs[j].note.parents@;
    match up {
        Some(u) => u < j && is_step_number(p[ix.within as int], outs[u as int].note.step)
            && same_kept(ix, p, outs[u as int].note.parents@),
        None => exists|b: int|
            0 <= b < open.len() && is_step_number(p[ix.across as int], (#[trigger] open[b]).step)
                && same_kept(ix, p, open[b].parents@) && last == Some(open[b].out@),
    }
}

/// The step that candidate `j` follows: the earlier candidate `up`, or its parent on the edge
/// between records.
spec fn before(ix: LinkIx, outs: Seq<Readout>, j: int, up: Option<u32>) -> Option<usize> {
    match up {
        Some(u) => Some(outs[u as int].note.step),
        None => outs[j].note.parents@[ix.across as int],
    }
}

/// The parent that a note names on the feed edge.
spec fn fed_by(ix: LinkIx, p: Seq<Option<usize>>) -> Option<usize> {
    match ix.feed {
        Some(k) => p[k as int],
        None => None,
    }
}

/// `token_id` is the token that candidate `j` computed on: the input leaf's if the host fed it, or
/// the output of the very step that it follows if the GPU did.
spec fn fed_token_of(
    ix: LinkIx,
    outs: Seq<Readout>,
    j: int,
    up: Option<u32>,
    last: Option<TensorDataV>,
    token_id: TensorDataV,
) -> bool {
    match fed_by(ix, outs[j].note.parents@) {
        None => outs[j].note.fed matches Some(t) && token_id == t@,
        Some(p) => before(ix, outs, j, up) == Some(p) && Some(token_id) == match up {
            Some(u) => Some(outs[u as int].out@),
            None => last,
        },
    }
}

fn same(a: Option<usize>, b: Option<usize>) -> (ok: bool)
    ensures
        ok == (a == b),
{
    match (a, b) {
        (Some(x), Some(y)) => x == y,
        (None, None) => true,
        _ => false,
    }
}

fn kept_same(ix: &LinkIx, a: &[Option<usize>], b: &[Option<usize>]) -> (ok: bool)
    ensures
        ok ==> same_kept(*ix, a@, b@),
{
    let mut k: usize = 0;
    while k < ix.kept.len()
        invariant
            k <= ix.kept@.len(),
            forall|i: int|
                0 <= i < k ==> (#[trigger] ix.kept@[i] matches Some(e) ==> a@[e as int]
                    == b@[e as int]),
        decreases ix.kept@.len() - k,
    {
        if let Some(e) = ix.kept[k] {
            if e >= a.len() || e >= b.len() || !same(a[e], b[e]) {
                return false;
            }
        }
        k += 1;
    }
    true
}

/// The earlier candidate that candidate `j` follows in the record.
fn earlier(ix: &LinkIx, outs: &[Readout], j: usize) -> (u: Option<usize>)
    requires
        j < outs@.len(),
    ensures
        u matches Some(u) ==> u < j && ix.within < outs@[j as int].note.parents@.len()
            && is_step_number(
            outs@[j as int].note.parents@[ix.within as int],
            outs@[u as int].note.step,
        ),
{
    let p = outs[j].note.parents.as_slice();
    if ix.within >= p.len() {
        return None;
    }
    let s = p[ix.within]?;
    let mut u: usize = 0;
    while u < j
        invariant
            u <= j < outs@.len(),
            ix.within < p@.len(),
            p@ == outs@[j as int].note.parents@,
            is_step_number(p@[ix.within as int], s),
        decreases j - u,
    {
        if outs[u].note.step == s {
            return Some(u);
        }
        u += 1;
    }
    None
}

/// The open branch from an earlier record that a step with parents `p` follows.
fn branch_of(ix: &LinkIx, open: &[OpenBranch], p: &[Option<usize>]) -> (b: Option<usize>)
    ensures
        b matches Some(b) ==> b < open@.len() && ix.across < p@.len() && is_step_number(
            p@[ix.across as int],
            open@[b as int].step,
        ) && same_kept(*ix, p@, open@[b as int].parents@),
{
    if ix.across >= p.len() {
        return None;
    }
    let s = p[ix.across]?;
    let mut b: usize = 0;
    while b < open.len()
        invariant
            b <= open@.len(),
            ix.across < p@.len(),
            is_step_number(p@[ix.across as int], s),
        decreases open@.len() - b,
    {
        let follows = open[b].step == s;
        if follows && kept_same(ix, p, open[b].parents.as_slice()) {
            return Some(b);
        }
        b += 1;
    }
    None
}

/// The lists that a `Candidates` borrows. For one output they allocate nothing.
pub(crate) struct Lists<'a> {
    pub(crate) last: Few<Option<TensorRef<'a>>>,
    pub(crate) predecessors: Few<Option<u32>>,
    pub(crate) fed: Few<TensorRef<'a>>,
    pub(crate) outs: Few<TensorRef<'a>>,
    pub(crate) batch_indices: Few<u32>,
}

/// The first `n` entries of the lists are those of the first `n` outputs.
pub(crate) closed spec fn gathered(
    ix: LinkIx,
    open: Seq<OpenBranch>,
    outs: Seq<Readout>,
    x: Lists<'_>,
    n: int,
) -> bool {
    &&& x.last@.len() == n && x.predecessors@.len() == n && x.outs@.len() == n
        && x.batch_indices@.len() == n
    &&& x.fed@.len() == if ix.fed {
        n
    } else {
        0
    }
    &&& forall|j: int|
        0 <= j < n ==> candidate_follows(
            ix,
            open,
            outs,
            j,
            #[trigger] x.predecessors@[j],
            match x.last@[j] {
                Some(t) => Some(t@),
                None => None,
            },
        )
    &&& forall|j: int| 0 <= j < n ==> (#[trigger] x.outs@[j])@ == outs[j].out@
    &&& forall|j: int|
        0 <= j < n ==> (#[trigger] outs[j]).note.stage == ix.stage && (outs[j].note.fed is Some)
            == ix.fed
    &&& ix.fed ==> forall|j: int|
        0 <= j < n ==> fed_token_of(
            ix,
            outs,
            j,
            x.predecessors@[j],
            match x.last@[j] {
                Some(t) => Some(t@),
                None => None,
            },
            (#[trigger] x.fed@[j])@,
        )
}

/// The step whose output the step of `o` read on the GPU, if it read one there.
fn gpu_parent(ix: &LinkIx, o: &Readout) -> (r: Result<Option<usize>, CallRefusal>)
    ensures
        r matches Ok(p) ==> p == fed_by(*ix, o.note.parents@),
        r matches Err(why) ==> why is BadBinding,
{
    match ix.feed {
        None => Ok(None),
        Some(k) => if k < o.note.parents.as_slice().len() {
            Ok(o.note.parents.as_slice()[k])
        } else {
            Err(CallRefusal::BadBinding)
        },
    }
}

/// The token on which a fed step computed that follows step `s` with the output `out`: that output
/// if the GPU fed it (`gpu`), otherwise the input leaf's. Refused: the GPU fed it from another
/// step.
fn fed_token_for<'a>(o: &'a Readout, gpu: Option<usize>, s: usize, out: &'a StepOutput) -> (r:
    Result<TensorRef<'a>, CallRefusal>)
    ensures
        r matches Ok(t) ==> match gpu {
            None => o.note.fed matches Some(f) && t@ == f@,
            Some(p) => p == s && t@ == out@,
        },
        r matches Err(why) ==> why is BadBinding,
{
    let Some(p) = gpu else {
        return match &o.note.fed {
            Some(t) => Ok(t.as_ref()),
            None => Err(CallRefusal::BadBinding),
        };
    };
    let follows = p == s;
    if follows {
        Ok(out.as_ref())
    } else {
        Err(CallRefusal::BadBinding)
    }
}

/// The reasons for which outputs are not delivered: too many for the rule or to count, tokens that
/// the rule does not allow, outputs that do not belong together or to the request's last delivery,
/// and a step that follows an output which was not delivered yet.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn not_delivered(why: CallRefusal) -> bool {
    why is OutOfRange || why is TokensDiffer || why is BadBinding || why is NotCompleted
}

/// Builds the lists. Refused: a step that the links do not let follow an output delivered to the
/// request or an earlier step of the record, and a step fed otherwise than the links say. The token
/// of a fed step is looked up after the step that it follows.
pub(crate) fn gather<'a>(ix: &LinkIx, open: &'a [OpenBranch], outs: &'a [Readout]) -> (r: Result<
    Lists<'a>,
    CallRefusal,
>)
    ensures
        r matches Ok(x) ==> gathered(*ix, open@, outs@, x, outs@.len() as int),
        r matches Err(why) ==> not_delivered(why),
{
    let n = outs.len();
    if n > u32::MAX as usize {
        return Err(CallRefusal::OutOfRange);
    }
    let mut x = Lists {
        last: Few::new(),
        predecessors: Few::new(),
        fed: Few::new(),
        outs: Few::new(),
        batch_indices: Few::new(),
    };
    let mut j: usize = 0;
    while j < n
        invariant
            j <= n == outs@.len() <= u32::MAX,
            gathered(*ix, open@, outs@, x, j as int),
        decreases n - j,
    {
        let o = &outs[j];
        if o.note.stage != ix.stage {
            return Err(CallRefusal::BadBinding);
        }
        if o.note.fed.is_some() != ix.fed {
            return Err(CallRefusal::BadBinding);
        }
        let gpu = gpu_parent(ix, o)?;
        match earlier(ix, outs, j) {
            Some(u) => {
                if !kept_same(ix, o.note.parents.as_slice(), outs[u].note.parents.as_slice()) {
                    return Err(CallRefusal::BadBinding);
                }
                x.predecessors = x.predecessors.and(Some(u as u32));
                x.last = x.last.and(None);
                if ix.fed {
                    x.fed = x.fed.and(fed_token_for(o, gpu, outs[u].note.step, &outs[u].out)?);
                }
            },
            None => match branch_of(ix, open, o.note.parents.as_slice()) {
                Some(b) => {
                    x.predecessors = x.predecessors.and(None);
                    x.last = x.last.and(Some(open[b].out.as_ref()));
                    if ix.fed {
                        x.fed = x.fed.and(fed_token_for(o, gpu, open[b].step, &open[b].out)?);
                    }
                },
                None => return Err(CallRefusal::NotCompleted),
            },
        }
        x.outs = x.outs.and(o.out.as_ref());
        x.batch_indices = x.batch_indices.and(o.batch_index);
        j += 1;
    }
    Ok(x)
}

// ---------------------------------------------------------------- Why they are linked
/// Steps with the same noted parents on the kept edges have the same parents there. On the edge of
/// a kind of auxiliary input neither has one.
proof fn lemma_kept(
    ix: LinkIx,
    v: SeenOutputs,
    s: StepId,
    p: StepId,
    a: Seq<Option<usize>>,
    b: Seq<Option<usize>>,
)
    requires
        ix.of_links(v.schema, v.links),
        parents_known(v.served.r.step_graph, v.schema, s, a),
        parents_known(v.served.r.step_graph, v.schema, p, b),
        reads_no_value(v.served.r.step_graph, v.links, s) && reads_no_value(
            v.served.r.step_graph,
            v.links,
            p,
        ),
        same_kept(ix, a, b),
    ensures
        keeps_parents(v.served.r.step_graph, s, p, v.links.kept),
{
    reveal(keeps_parents);
    reveal(reads_no_value);
    assert forall|k: int| 0 <= k < v.links.kept.len() implies parent(
        v.served.r.step_graph,
        s,
        #[trigger] v.links.kept[k],
    ) == parent(v.served.r.step_graph, p, v.links.kept[k]) by {
        assert(kept_at(v.schema, v.links, ix.kept@[k], v.links.kept[k]));
        match ix.kept@[k] {
            Some(e) => {
                lemma_parent_known(v.served.r.step_graph, v.schema, s, a, e as int);
                lemma_parent_known(v.served.r.step_graph, v.schema, p, b, e as int);
            },
            None => {
                let i = choose|i: int|
                    0 <= i < v.links.aux_input_kinds.len() && (
                    #[trigger] v.links.aux_input_kinds[i]).edge == v.links.kept[k];
                assert(parent(v.served.r.step_graph, s, v.links.aux_input_kinds[i].edge) is None
                    && parent(v.served.r.step_graph, p, v.links.aux_input_kinds[i].edge) is None);
            },
        }
    }
}

/// The candidates that the lists make.
pub(crate) open spec fn cands(outs: Seq<Readout>, x: Lists<'_>, fed: bool) -> GhostCandidates {
    GhostCandidates {
        req: outs[0].note.req,
        last: last_views(x.last@),
        up: x.predecessors@,
        fed: if fed {
            Some(tensors(x.fed@))
        } else {
            None
        },
        outs: tensors(x.outs@),
        rows: x.batch_indices@,
        steps: Seq::new(outs.len(), |j: int| step_of(outs[j])),
    }
}

/// Candidate `j` is linked as the links say.
proof fn lemma_linked_at<S>(
    v: SeenOutputs,
    h: Deliveries<S>,
    ix: LinkIx,
    open: Seq<OpenBranch>,
    outs: Seq<Readout>,
    x: Lists<'_>,
    j: int,
)
    requires
        ix.of_links(v.schema, v.links),
        gathered(ix, open, outs, x, outs.len() as int),
        all_open(h, v, outs[0].note.req, open),
        forall|j: int| 0 <= j < outs.len() ==> readout_proved(v, #[trigger] outs[j]),
        0 <= j < outs.len(),
    ensures
        linked_at(v.served.r.step_graph, v.links, h, cands(outs, x, v.links.fed), j),
        cands(outs, x, v.links.fed).up[j] is None ==> cands(outs, x, v.links.fed).last[j] is Some,
        cands(outs, x, v.links.fed).up[j] matches Some(u) ==> u < j,
{
    reveal(readout_proved);
    reveal(all_open);
    reveal(linked_at::<()>);
    reveal(from_branch::<()>);
    let c = cands(outs, x, v.links.fed);
    let d = v.served.r.step_graph;
    let p = outs[j].note.parents@;
    let last = match x.last@[j] {
        Some(t) => Some(t@),
        None => None,
    };
    assert(readout_proved(v, outs[j]));
    assert(candidate_follows(ix, open, outs, j, x.predecessors@[j], last));
    assert(c.steps[j] == step_of(outs[j]));
    assert(c.last[j] == last);
    match x.predecessors@[j] {
        Some(u) => {
            assert(readout_proved(v, outs[u as int]));
            lemma_parent_known(d, v.schema, step_of(outs[j]), p, ix.within as int);
            lemma_kept(
                ix,
                v,
                step_of(outs[j]),
                step_of(outs[u as int]),
                p,
                outs[u as int].note.parents@,
            );
        },
        None => {
            let b = choose|b: int|
                0 <= b < open.len() && is_step_number(
                    p[ix.across as int],
                    (#[trigger] open[b]).step,
                ) && same_kept(ix, p, open[b].parents@) && last == Some(open[b].out@);
            let i = choose|i: int| #[trigger] open_since(h, v, outs[0].note.req, i, open);
            assert(open_at(h, v, outs[0].note.req, i, open[b]));
            let s = StepId(open[b].step as nat);
            lemma_parent_known(d, v.schema, step_of(outs[j]), p, ix.across as int);
            lemma_kept(ix, v, step_of(outs[j]), s, p, open[b].parents@);
            let k = h[i].branches().index_of((s, open[b].out@));
            assert(h[i].branches()[k] == (s, open[b].out@));
            assert(from_branch(d, v.links, h, c, j, i));
        },
    }
}

/// A fed candidate computed on the token that `fed` has for it.
proof fn lemma_computed(
    v: SeenOutputs,
    ix: LinkIx,
    open: Seq<OpenBranch>,
    outs: Seq<Readout>,
    x: Lists<'_>,
    j: int,
)
    requires
        ix.of_links(v.schema, v.links),
        gathered(ix, open, outs, x, outs.len() as int),
        forall|j: int| 0 <= j < outs.len() ==> readout_proved(v, #[trigger] outs[j]),
        0 <= j < outs.len(),
        v.links.fed,
    ensures
        computed_on(v.served.sem, v.served.r, v.links, cands(outs, x, true), j, x.fed@[j]@),
{
    reveal(readout_proved);
    let c = cands(outs, x, true);
    let (d, s) = (v.served.r.step_graph, step_of(outs[j]));
    let p = outs[j].note.parents@;
    let last = match x.last@[j] {
        Some(t) => Some(t@),
        None => None,
    };
    assert(readout_proved(v, outs[j]));
    assert(candidate_follows(ix, open, outs, j, x.predecessors@[j], last));
    assert(fed_token_of(ix, outs, j, x.predecessors@[j], last, x.fed@[j]@));
    assert(c.steps[j] == s && c.last[j] == last && c.up[j] == x.predecessors@[j]);
    if let Some(k) = ix.feed {
        lemma_parent_known(d, v.schema, s, p, k as int);
        lemma_parent_known(d, v.schema, s, p, ix.across as int);
        lemma_parent_known(d, v.schema, s, p, ix.within as int);
    }
    if let Some(u) = x.predecessors@[j] {
        assert(c.outs[u as int] == x.outs@[u as int]@);
    }
}

/// **The candidates are what the step rule and emit require**, except for the rule's own check of
/// what was fed.
pub(crate) proof fn lemma_gathered<S>(
    v: SeenOutputs,
    h: Deliveries<S>,
    ix: LinkIx,
    open: Seq<OpenBranch>,
    outs: Seq<Readout>,
    x: Lists<'_>,
)
    requires
        ix.of_links(v.schema, v.links),
        gathered(ix, open, outs, x, outs.len() as int),
        all_open(h, v, outs[0].note.req, open),
        forall|j: int| 0 <= j < outs.len() ==> readout_proved(v, #[trigger] outs[j]),
    ensures
        cands(outs, x, v.links.fed).wf(),
        cands(outs, x, v.links.fed).len() == outs.len(),
        linked(v.served.r.step_graph, v.links, h, cands(outs, x, v.links.fed)),
        fed_ok(v.served.sem, v.served.r, v.links, cands(outs, x, v.links.fed)),
        forall|j: int|
            0 <= j < outs.len() ==> #[trigger] cands(outs, x, v.links.fed).outs[j] == outs[j].out@,
{
    reveal(readout_proved);
    reveal(GhostCandidates::wf);
    reveal(linked::<()>);
    reveal(fed_ok);
    let c = cands(outs, x, v.links.fed);
    assert forall|j: int| 0 <= j < c.len() implies #[trigger] linked_at(
        v.served.r.step_graph,
        v.links,
        h,
        c,
        j,
    ) by {
        lemma_linked_at(v, h, ix, open, outs, x, j);
    }
    assert forall|j: int| 0 <= j < c.len() implies match #[trigger] c.up[j] {
        Some(u) => u < j,
        None => c.last[j] is Some,
    } by {
        lemma_linked_at(v, h, ix, open, outs, x, j);
    }
    assert forall|j: int| 0 <= j < c.len() implies (#[trigger] c.outs[j]).wf() by {
        assert(x.outs@[j]@ == outs[j].out@);
        assert(readout_proved(v, outs[j]));
    }
    assert forall|j: int| 0 <= j < c.len() implies #[trigger] fed_at(
        v.served.sem,
        v.served.r,
        v.links,
        c,
        j,
    ) by {
        assert(readout_proved(v, outs[j]));
        assert(outs[j].note.stage == ix.stage);
        assert(c.steps[j] == step_of(outs[j]));
        if v.links.fed {
            assert(c.fed->0[j] == x.fed@[j]@);
            lemma_computed(v, ix, open, outs, x, j);
        }
    }
}

// ---------------------------------------------------------------- What a request may go on from,
// as deliveries come
/// An entry of another request changes nothing for `q`.
pub(crate) proof fn lemma_open_other<S>(
    h: Deliveries<S>,
    s: Delivered<S>,
    v: SeenOutputs,
    q: ReqId,
    open: Seq<OpenBranch>,
)
    requires
        all_open(h, v, q, open),
        s.req != q,
    ensures
        all_open(h.push(s), v, q, open),
{
    lemma_open_pushed(h, s, v, q, open);
}

/// An entry of `q` that kept no step changes nothing either.
pub(crate) proof fn lemma_open_kept<S>(
    h: Deliveries<S>,
    s: Delivered<S>,
    v: SeenOutputs,
    q: ReqId,
    open: Seq<OpenBranch>,
)
    requires
        all_open(h, v, q, open),
        s.judged matches Some(x) && x.advance.kept.len() == 0,
        steps_in(v.served.r.step_graph, s),
    ensures
        all_open(h.push(s), v, q, open),
{
    lemma_open_pushed(h, s, v, q, open);
}

proof fn lemma_open_pushed<S>(
    h: Deliveries<S>,
    s: Delivered<S>,
    v: SeenOutputs,
    q: ReqId,
    open: Seq<OpenBranch>,
)
    requires
        all_open(h, v, q, open),
        s.req != q || (s.judged matches Some(x) && x.advance.kept.len() == 0) && steps_in(
            v.served.r.step_graph,
            s,
        ),
    ensures
        all_open(h.push(s), v, q, open),
{
    reveal(all_open);
    reveal(Delivered::goes_on_from);
    let h2 = h.push(s);
    let i = choose|i: int| #[trigger] open_since(h, v, q, i, open);
    assert forall|b: int| 0 <= b < open.len() implies open_at(h2, v, q, i, #[trigger] open[b]) by {
        assert(open_at(h, v, q, i, open[b]));
        assert(h2[i] == h[i]);
        assert forall|i2: int| i < i2 < h2.len() && (#[trigger] h2[i2]).req == q implies steps_in(
            v.served.r.step_graph,
            h2[i2],
        ) && !h2[i2].goes_on_from(
            v.served.r.step_graph,
            StepId(open[b].step as nat),
            v.links.across,
        ) by {
            if i2 < h.len() {
                assert(h2[i2] == h[i2]);
            }
        }
    }
    assert(open_since(h2, v, q, i, open));
}

/// What a request may continue from stays right as the run grows.
pub(crate) proof fn lemma_open_later<S>(
    h: Deliveries<S>,
    v: SeenOutputs,
    w2: Served,
    q: ReqId,
    open: Seq<OpenBranch>,
)
    requires
        all_open(h, v, q, open),
        w2.sem == v.served.sem && run_extends(v.served.r, w2.r) && requests_kept(v.served.m, w2.m),
    ensures
        all_open(h, SeenOutputs { served: w2, ..v }, q, open),
{
    reveal(all_open);
    reveal(Delivered::goes_on_from);
    let (d, d2) = (v.served.r.step_graph, w2.r.step_graph);
    assert(step_graph_extends(d, d2)) by {
        reveal(run_extends);
    }
    let i = choose|i: int| #[trigger] open_since(h, v, q, i, open);
    assert forall|b: int| 0 <= b < open.len() implies open_at(
        h,
        SeenOutputs { served: w2, ..v },
        q,
        i,
        #[trigger] open[b],
    ) by {
        assert(open_at(h, v, q, i, open[b]));
        let p = StepId(open[b].step as nat);
        lemma_parents_known_prefix(d, d2, v.schema, p, open[b].parents@);
        lemma_no_value_later(d, d2, v.links, p);
        assert(w2.m.contains_key(q) && w2.m[q].own.contains(p)) by {
            reveal(requests_kept);
        }
        let k = choose|k: nat| #[trigger]
            emitted_at(v.served.sem, v.served.r, k, p, v.links.output, open[b].out@);
        lemma_emitted_extends(v.served.sem, v.served.r, w2.r, k, p, v.links.output, open[b].out@);
        assert forall|i2: int| i < i2 < h.len() && (#[trigger] h[i2]).req == q implies steps_in(
            d2,
            h[i2],
        ) && !h[i2].goes_on_from(d2, p, v.links.across) by {
            if h[i2].goes_on_from(d2, p, v.links.across) {
                let x = h[i2].judged->0;
                let j = choose|j: int|
                    0 <= j < x.c.len() && x.c.up[j] is None && follows(
                        d2,
                        #[trigger] x.c.steps[j],
                        p,
                        v.links.across,
                    );
                lemma_follows_extends(d, d2, x.c.steps[j], p, v.links.across);
                assert(h[i2].goes_on_from(d, p, v.links.across));
            }
        }
    }
    assert(open_since(h, SeenOutputs { served: w2, ..v }, q, i, open));
}

/// After its first output a request continues from that step.
pub(crate) proof fn lemma_open_first<S>(
    h: Deliveries<S>,
    s: Delivered<S>,
    v: SeenOutputs,
    x: Readout,
    open: Seq<OpenBranch>,
)
    requires
        readout_proved(v, x),
        s.req == x.note.req,
        s.judged is None,
        s.commit == (GhostCommit { req: s.req, outs: seq![x.out@], steps: seq![step_of(x)] }),
        open.len() == 1,
        open[0].step == x.note.step && open[0].parents@ == x.note.parents@ && open[0].out@
            == x.out@,
    ensures
        all_open(h.push(s), v, s.req, open),
{
    reveal(all_open);
    reveal(readout_proved);
    let h2 = h.push(s);
    let i = h.len() as int;
    assert(h2[i] == s);
    assert(s.branches()[0] == (step_of(x), x.out@));
    assert(emitted_at(
        v.served.sem,
        v.served.r,
        x.invocation.0 as nat,
        step_of(x),
        v.links.output,
        x.out@,
    ));
    assert(open_at(h2, v, s.req, i, open[0]));
    assert(open_since(h2, v, s.req, i, open));
}

/// After a delivery that kept steps, a request continues from the branches that the rule named.
pub(crate) proof fn lemma_open_next<S>(
    h: Deliveries<S>,
    s: Delivered<S>,
    v: SeenOutputs,
    outs: Seq<Readout>,
    next: Seq<Branch>,
    open: Seq<OpenBranch>,
)
    requires
        forall|j: int|
            0 <= j < outs.len() ==> readout_proved(v, #[trigger] outs[j]) && outs[j].note.req
                == s.req,
        !s.stopped(),
        s.judged matches Some(x) && x.advance.next == next && x.c.steps == Seq::new(
            outs.len(),
            |j: int| step_of(outs[j]),
        ) && x.c.outs.len() == outs.len() && forall|j: int|
            0 <= j < outs.len() ==> #[trigger] x.c.outs[j] == outs[j].out@,
        open.len() == next.len(),
        forall|b: int| 0 <= b < next.len() ==> (#[trigger] next[b]).candidate < outs.len(),
        forall|b: int|
            0 <= b < open.len() ==> (#[trigger] open[b]).step
                == outs[next[b].candidate as int].note.step && open[b].parents@
                == outs[next[b].candidate as int].note.parents@ && open[b].out@
                == outs[next[b].candidate as int].out@,
    ensures
        all_open(h.push(s), v, s.req, open),
{
    reveal(all_open);
    reveal(readout_proved);
    let h2 = h.push(s);
    let i = h.len() as int;
    assert(h2[i] == s);
    assert forall|b: int| 0 <= b < open.len() implies open_at(
        h2,
        v,
        s.req,
        i,
        #[trigger] open[b],
    ) by {
        let j = next[b].candidate as int;
        assert(readout_proved(v, outs[j]));
        assert(s.judged->0.c.outs[j] == outs[j].out@);
        assert(s.branches()[b] == (step_of(outs[j]), outs[j].out@));
        assert(emitted_at(
            v.served.sem,
            v.served.r,
            outs[j].invocation.0 as nat,
            step_of(outs[j]),
            v.links.output,
            outs[j].out@,
        ));
    }
    assert(open_since(h2, v, s.req, i, open));
}

/// The output that a request may continue from was emitted for one of the request's own steps.
pub(crate) proof fn lemma_open_came<S>(
    h: Deliveries<S>,
    v: SeenOutputs,
    q: ReqId,
    open: Seq<OpenBranch>,
    b: int,
)
    requires
        all_open(h, v, q, open),
        0 <= b < open.len(),
    ensures
        v.served.m.contains_key(q) && v.served.m[q].own.contains(StepId(open[b].step as nat)),
        exists|k: nat| #[trigger]
            emitted_at(
                v.served.sem,
                v.served.r,
                k,
                StepId(open[b].step as nat),
                v.links.output,
                open[b].out@,
            ),
{
    reveal(all_open);
    let i = choose|i: int| #[trigger] open_since(h, v, q, i, open);
    assert(open_at(h, v, q, i, open[b]));
}

/// Control: an open output is refused if no record emitted it for its step, for example token 9
/// where every record emitted 6, whatever the history says was delivered.
proof fn lemma_unwritten_refused<S>(
    h: Deliveries<S>,
    v: SeenOutputs,
    q: ReqId,
    open: Seq<OpenBranch>,
    b: int,
)
    requires
        0 <= b < open.len(),
        forall|e: int|
            0 <= e < v.served.r.emitted.len() && (#[trigger] v.served.r.emitted[e]).value == (
            ValueId { step: StepId(open[b].step as nat), node: v.links.output })
                ==> open[b].out@.meaning(v.served.sem.codecs) != Some(v.served.r.emitted[e].out),
    ensures
        !all_open(h, v, q, open),
{
    reveal(all_open);
    reveal(emitted_at);
    if all_open(h, v, q, open) {
        let i = choose|i: int| #[trigger] open_since(h, v, q, i, open);
        assert(open_at(h, v, q, i, open[b]));
    }
}

/// Control: an open output of a step that is not the request's own is refused.
proof fn lemma_other_step_refused<S>(
    h: Deliveries<S>,
    v: SeenOutputs,
    q: ReqId,
    open: Seq<OpenBranch>,
    b: int,
)
    requires
        0 <= b < open.len(),
        v.served.m.contains_key(q) ==> !v.served.m[q].own.contains(StepId(open[b].step as nat)),
    ensures
        !all_open(h, v, q, open),
{
    reveal(all_open);
    if all_open(h, v, q, open) {
        let i = choose|i: int| #[trigger] open_since(h, v, q, i, open);
        assert(open_at(h, v, q, i, open[b]));
    }
}

} // verus!
