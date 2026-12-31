//! Which stages hold what a window reads at earlier steps. A step holds the nodes of its stage, so
//! a node that reads another over a window finds a value there only if the earlier step's stage has
//! that node. `stage_closed` (the core) says it of the step itself, and `links_ok` of the load
//! step; this file says it of the steps of a request.
//!
//! The rule's place in the graph (`LinksV`) says which stage a step's parent can have on each edge
//! (`may_follow`):
//!
//! - a step that takes in a batch token follows steps that take in tokens, on whatever edge;
//! - a step that takes in none (it goes on from an output, or is the first output step after the
//!   whole input) follows an output step on the edges between and inside records. On the input edge
//!   it follows the last input step, when that is no output step itself; on any other edge, that
//!   step or an output step;
//! - what a step follows on the feed edge emitted an output;
//! - what a step follows on the edge of a kind of auxiliary input of requests holds such a value:
//!   it is of that kind's stage, and of no other (`follows`).
//!
//! The rule cannot be the shorter "every stage has the source": block diffusion's rounds read the
//! prompt, which no round holds, and the round before, which no prompt step holds.
//!
//! `check_windows_held` decides it once, when a deployment is opened, on the model graph; the
//! derived graph's windows are images of the model graph's. That the steps of a run follow one
//! another so is lineage's to show.
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::plugin::links::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::expand_lemmas::dag::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::expand_lemmas::lemmas::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::aux_input_edge;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;

verus! {

// ---------------------------------------------------------------- Statements
/// Stage `s` is one of the rule's: that of an input step, of the first output step, or of a step
/// that goes on.
// verus-lint: allow(no-new-open-spec): the names proof reads a step's stage with it
pub open spec fn rule_stage(l: LinksV, s: StageId) -> bool {
    s == l.input_stage || s == l.first_stage || s == l.stage
}

/// A step of stage `s` takes in a token.
// verus-lint: allow(no-new-open-spec): the names proof reads a step's stage with it
pub open spec fn token_stage(l: LinksV, s: StageId) -> bool {
    s == l.input_stage || (l.input_first && s == l.first_stage) || (l.fed && s == l.stage)
}

/// A step of stage `s` emits an output.
// verus-lint: allow(no-new-open-spec): the names proof reads a step's stage with it
pub open spec fn output_stage(l: LinksV, s: StageId) -> bool {
    s == l.first_stage || s == l.stage
}

/// **A step of stage `s` may have a step of stage `p` as its parent on edge `e`** (the module's
/// list). The load edge is not asked here: `links_ok` says what is read over it.
// verus-lint: allow(no-new-open-spec): the names proof shows it of lineage's steps
#[verifier::opaque]
pub open spec fn may_follow(l: LinksV, s: StageId, e: EdgeId, p: StageId) -> bool {
    if e == l.load_edge {
        false
    } else if on_feed(l, e) {
        output_stage(l, p)
    } else {
        ||| token_stage(l, s) && token_stage(l, p)
        ||| (s == l.stage || !l.input_first && s == l.first_stage) && if e == l.across || e
            == l.within {
            output_stage(l, p)
        } else if e == l.input_edge && !l.input_first {
            p == l.input_stage
        } else {
            output_stage(l, p) || !l.input_first && p == l.input_stage
        }
    }
}

/// `e` is the edge of a kind of value, and `st` that kind's stage.
// verus-lint: allow(no-new-open-spec): the names proof shows it of lineage's steps
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn follows_value(l: LinksV, e: EdgeId, st: StageId) -> bool {
    exists|k: int|
        0 <= k < l.aux_input_kinds.len() && (#[trigger] l.aux_input_kinds[k]).edge == e
            && l.aux_input_kinds[k].stage == st
}

/// **A step of stage `s` may have a step of stage `p` as its parent on edge `e`, also where `e` is
/// the edge of a kind of value**: there it is one that holds such a value, and else what the rule
/// says (`may_follow`).
// verus-lint: allow(no-new-open-spec): the names proof shows it of lineage's steps
pub open spec fn follows(l: LinksV, s: StageId, e: EdgeId, p: StageId) -> bool {
    if aux_input_edge(l, e) {
        follows_value(l, e, p)
    } else {
        may_follow(l, s, e, p)
    }
}

/// The stages that the `k`-th step back along edge `e` from a step of stage `s` may have; it
/// unfolds as the core's `ancestor` does.
// verus-lint: allow(no-new-open-spec): the names proof follows a chain with it
#[verifier::opaque]
pub open spec fn stages_back(l: LinksV, s: StageId, e: EdgeId, k: nat) -> ISet<StageId>
    decreases k,
{
    if k == 0 {
        ISet::new(|p: StageId| p == s)
    } else {
        ISet::new(
            |p: StageId|
                exists|q: StageId| #[trigger]
                    stages_back(l, s, e, (k - 1) as nat).contains(q) && follows(l, q, e, p),
        )
    }
}

/// The graph has stage `p`, and its steps hold node `n`.
// verus-lint: allow(no-new-open-spec): what `window_held` gives, read as stated
pub open spec fn holds(g: OperatorGraph, p: StageId, n: GraphNodeId) -> bool {
    g.stages.contains_key(p) && g.stages[p].contains(n)
}

/// The window can reach the step `k` steps back. One that holds the reader's group reaches back
/// from the group's last step, so its range does not bound `k`.
// verus-lint: allow(no-new-open-spec): what `window_held` asks about, read as stated
pub open spec fn reaches_back(w: DepWindow, k: nat) -> bool {
    1 <= k && (w.pick is Group || w.lo <= k && (w.hi matches Some(h) ==> k < h))
}

/// The input, read by a node of stage `s`, has its source in every stage that a step its window
/// reaches before the reading one can have. The steps of a group are of one stage.
#[verifier::opaque]
pub open spec fn window_held(g: OperatorGraph, l: LinksV, s: StageId, i: Input) -> bool {
    forall|k: nat, p: StageId|
        #![trigger stages_back(l, s, i.window.edge, k).contains(p)]
        reaches_back(i.window, k) && stages_back(l, s, i.window.edge, k).contains(p) ==> holds(
            g,
            p,
            i.source,
        )
}

/// **Every window of the rule's stages reads nodes that the earlier steps hold.**
#[verifier::opaque]
pub open spec fn windows_held(g: OperatorGraph, l: LinksV) -> bool {
    forall|s: StageId, n: GraphNodeId, i: int|
        #![trigger g.stages[s].contains(n), g.nodes[n].inputs[i]]
        rule_stage(l, s) && g.stages.contains_key(s) && g.stages[s].contains(n)
            && g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len() ==> window_held(
            g,
            l,
            s,
            g.nodes[n].inputs[i],
        )
}

// ---------------------------------------------------------------- From the model graph to the
// derived graph
/// The derived graph's windows are images of the model graph's, and its stages hold the images of
/// the model graph's nodes.
proof fn lemma_held_on_optimized_graph(g1: OperatorGraph, cert: RewriteCert, l: LinksV)
    requires
        admissible_data(g1, cert),
        windows_held(g1, l),
    ensures
        windows_held(derive(g1, cert), l),
{
    let g2 = derive(g1, cert);
    lemma_admissible_rewrites_ok(g1, cert);
    reveal(windows_held);
    assert forall|s: StageId, n: GraphNodeId, i: int|
        #![trigger g2.stages[s].contains(n), g2.nodes[n].inputs[i]]
        rule_stage(l, s) && g2.stages.contains_key(s) && g2.stages[s].contains(n)
            && g2.nodes.contains_key(n) && 0 <= i < g2.nodes[n].inputs.len() implies window_held(
        g2,
        l,
        s,
        g2.nodes[n].inputs[i],
    ) by {
        let b = base_id(n);
        let x = g2.nodes[n].inputs[i];
        lemma_node_inputs(g1, cert, n);
        assert(input_ok(g1, cert, n, g2.nodes[n], i));
        reveal(window_held);
        if !is_cur(x.window) {
            let pos = choose|pos: int| #[trigger] image_input(g1, b, x, pos);
            assert(g1.stages[s].contains(b));
            assert(window_held(g1, l, s, g1.nodes[b].inputs[pos]));
            assert forall|k: nat, p: StageId|
                #![trigger stages_back(l, s, x.window.edge, k).contains(p)]
                reaches_back(x.window, k) && stages_back(l, s, x.window.edge, k).contains(
                    p,
                ) implies holds(g2, p, x.source) by {
                assert(holds(g1, p, g1.nodes[b].inputs[pos].source));
            }
        }
    }
}

// ---------------------------------------------------------------- The stages a window reaches
/// Some of the rule's three stages.
#[derive(Clone, Copy)]
struct Stages {
    input: bool,
    first: bool,
    stage: bool,
}

impl Stages {
    spec fn has(self, l: LinksV, p: StageId) -> bool {
        (self.input && p == l.input_stage) || (self.first && p == l.first_stage) || (self.stage && p
            == l.stage)
    }

    /// How many are left out.
    spec fn left(self) -> int {
        (if self.input {
            0int
        } else {
            1
        }) + (if self.first {
            0int
        } else {
            1
        }) + (if self.stage {
            0int
        } else {
            1
        })
    }

    fn or(self, o: Stages) -> (r: Stages)
        ensures
            forall|l: LinksV, p: StageId| #[trigger] r.has(l, p) == (self.has(l, p) || o.has(l, p)),
            r.left() <= self.left(),
            r.left() == self.left() ==> r == self,
    {
        Stages {
            input: self.input || o.input,
            first: self.first || o.first,
            stage: self.stage || o.stage,
        }
    }
}

/// `may_follow`, decided.
fn check_may_follow(l: &Links, s: u64, e: u64, p: u64) -> (r: bool)
    ensures
        r == may_follow(l@, StageId(s as nat), EdgeId(e as nat), StageId(p as nat)),
{
    proof {
        reveal(may_follow);
    }
    let feed = match l.feed {
        Some(f) => f.edge == e,
        None => false,
    };
    let out = p == l.first_stage || p == l.stage;
    if e == l.load_edge {
        return false;
    }
    if feed {
        return out;
    }
    let takes_token = |x: u64| -> (r: bool)
        ensures
            r == token_stage(l@, StageId(x as nat)),
        { x == l.input_stage || (l.input_first && x == l.first_stage) || (l.fed && x == l.stage) };
    let last = !l.input_first && p == l.input_stage;
    let goes = if e == l.across || e == l.within {
        out
    } else if e == l.input_edge && !l.input_first {
        last
    } else {
        out || last
    };
    (takes_token(s) && takes_token(p)) || ((s == l.stage || (!l.input_first && s == l.first_stage))
        && goes)
}

/// The stages a parent of a step of stage `s` may have on edge `e`.
fn find_parent_stages(l: &Links, s: u64, e: u64) -> (r: Stages)
    ensures
        forall|p: StageId| #[trigger]
            r.has(l@, p) == may_follow(l@, StageId(s as nat), EdgeId(e as nat), p),
{
    proof {
        reveal(may_follow);
    }
    Stages {
        input: check_may_follow(l, s, e, l.input_stage),
        first: check_may_follow(l, s, e, l.first_stage),
        stage: check_may_follow(l, s, e, l.stage),
    }
}

/// `r` has every stage that a parent, on edge `e`, of a step of one of its stages may have.
spec fn full(l: LinksV, e: EdgeId, r: Stages) -> bool {
    forall|q: StageId, p: StageId| #[trigger]
        r.has(l, q) && #[trigger] may_follow(l, q, e, p) ==> r.has(l, p)
}

/// The stages of the steps any number of steps back from one of stage `s` along edge `e`.
fn find_stages_before(l: &Links, s: u64, e: u64) -> (r: Stages)
    ensures
        forall|p: StageId| #[trigger]
            may_follow(l@, StageId(s as nat), EdgeId(e as nat), p) ==> r.has(l@, p),
        full(l@, EdgeId(e as nat), r),
{
    let ghost ed = EdgeId(e as nat);
    let (a, b, c) = (
        find_parent_stages(l, l.input_stage, e),
        find_parent_stages(l, l.first_stage, e),
        find_parent_stages(l, l.stage, e),
    );
    let none = Stages { input: false, first: false, stage: false };
    let mut r = find_parent_stages(l, s, e);
    loop
        invariant
            ed == EdgeId(e as nat),
            forall|p: StageId| #[trigger] may_follow(l@, StageId(s as nat), ed, p) ==> r.has(l@, p),
            forall|p: StageId| #[trigger] a.has(l@, p) == may_follow(l@, l@.input_stage, ed, p),
            forall|p: StageId| #[trigger] b.has(l@, p) == may_follow(l@, l@.first_stage, ed, p),
            forall|p: StageId| #[trigger] c.has(l@, p) == may_follow(l@, l@.stage, ed, p),
            forall|p: StageId| !#[trigger] none.has(l@, p),
        ensures
            forall|p: StageId| #[trigger] may_follow(l@, StageId(s as nat), ed, p) ==> r.has(l@, p),
            full(l@, ed, r),
        decreases r.left(),
    {
        let more = r.or(
            if r.input {
                a
            } else {
                none
            },
        ).or(
            if r.first {
                b
            } else {
                none
            },
        ).or(
            if r.stage {
                c
            } else {
                none
            },
        );
        if more.input == r.input && more.first == r.first && more.stage == r.stage {
            assert forall|q: StageId, p: StageId| #[trigger]
                r.has(l@, q) && #[trigger] may_follow(l@, q, ed, p) implies r.has(l@, p) by {
                assert(more.has(l@, p));
            }
            break;
        }
        r = more;
    }
    r
}

/// A full set with the parents' stages has the stage of every earlier step.
proof fn lemma_stages_before(l: LinksV, s: StageId, e: EdgeId, r: Stages, k: nat, p: StageId)
    requires
        !aux_input_edge(l, e),
        forall|p: StageId| #[trigger] may_follow(l, s, e, p) ==> r.has(l, p),
        full(l, e, r),
        k >= 1,
        stages_back(l, s, e, k).contains(p),
    ensures
        r.has(l, p),
    decreases k,
{
    reveal_with_fuel(stages_back, 2);
    let q = choose|q: StageId| #[trigger]
        stages_back(l, s, e, (k - 1) as nat).contains(q) && follows(l, q, e, p);
    if k > 1 {
        lemma_stages_before(l, s, e, r, (k - 1) as nat, q);
    }
}

// ---------------------------------------------------------------- The check
/// Why a deployment is refused here: node `node`, which a step of stage `stage` computes, reads
/// through its input number `input` a node at an earlier step that may be of a stage without it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SourceNotHeld {
    /// The stage of the reading step.
    pub stage: u64,
    /// The node that reads.
    pub node: u64,
    /// Which of its inputs.
    pub input: usize,
}

/// The marked bases are nodes of stage `s`.
spec fn marks_of(g: GraphData, s: u64, mark: Seq<bool>) -> bool {
    forall|b: u64|
        b < mark.len() && #[trigger] mark[b as int] ==> holds(
            g.den(),
            StageId(s as nat),
            reference_node_id(b),
        )
}

/// `marks_of`, from the marks as `KeyForms` makes them.
proof fn lemma_marks(g: GraphData, s: u64, mark: Seq<bool>)
    requires
        s < g.stages@.len(),
        crate::key_forms::marked(g, s as int, mark),
    ensures
        marks_of(g, s, mark),
{
    assert forall|b: u64| b < mark.len() && #[trigger] mark[b as int] implies holds(
        g.den(),
        StageId(s as nat),
        reference_node_id(b),
    ) by {
        reveal(GraphData::den);
        crate::key_forms::lemma_marked(g, s as int, mark, b as int);
    }
}

/// The members of stage `s`, one mark a base; none for a stage that the graph does not have.
fn mark_stage(g: &GraphData, s: u64, steps: &mut u64) -> (mark: Vec<bool>)
    ensures
        marks_of(*g, s, mark@),
{
    if s >= g.stages.len() as u64 {
        return Vec::new();
    }
    let mark = crate::key_forms::mark_stage_members(g, s as usize, steps);
    proof {
        lemma_marks(*g, s, mark@);
    }
    mark
}

/// The members of the rule's three stages.
struct Marks {
    input: Vec<bool>,
    first: Vec<bool>,
    stage: Vec<bool>,
}

impl Marks {
    spec fn of(self, g: GraphData, l: Links) -> bool {
        marks_of(g, l.input_stage, self.input@) && marks_of(g, l.first_stage, self.first@)
            && marks_of(g, l.stage, self.stage@)
    }
}

fn check_marked(mark: &[bool], b: u64) -> (r: bool)
    ensures
        r ==> b < mark@.len() && mark@[b as int],
{
    b < mark.len() as u64 && mark[b as usize]
}

/// `window_held`, when every stage of `r` holds the source: `r` has the parents' stages if the
/// window ends one step back (`near`), else those of every earlier step.
proof fn lemma_window_held(
    g: OperatorGraph,
    l: LinksV,
    s: StageId,
    i: Input,
    r: Stages,
    step_before: bool,
)
    requires
        !aux_input_edge(l, i.window.edge),
        forall|p: StageId| #[trigger] may_follow(l, s, i.window.edge, p) ==> r.has(l, p),
        step_before ==> i.window.hi == Some(2nat) && !(i.window.pick is Group),
        !step_before ==> full(l, i.window.edge, r),
        forall|p: StageId| #[trigger] r.has(l, p) ==> holds(g, p, i.source),
    ensures
        window_held(g, l, s, i),
{
    reveal(window_held);
    let e = i.window.edge;
    assert forall|k: nat, p: StageId|
        #![trigger stages_back(l, s, e, k).contains(p)]
        reaches_back(i.window, k) && stages_back(l, s, e, k).contains(p) implies holds(
        g,
        p,
        i.source,
    ) by {
        if step_before {
            assert(k == 1);
            reveal_with_fuel(stages_back, 2);
            let q = choose|q: StageId| #[trigger]
                stages_back(l, s, e, 0).contains(q) && follows(l, q, e, p);
            assert(q == s);
        } else {
            lemma_stages_before(l, s, e, r, k, p);
        }
        assert(r.has(l, p));
    }
}

/// `window_held` over the edge of a kind of value, when that kind's stage holds the source.
proof fn lemma_value_held(g: OperatorGraph, l: LinksV, s: StageId, i: Input)
    requires
        aux_input_edge(l, i.window.edge),
        forall|p: StageId| #[trigger] follows_value(l, i.window.edge, p) ==> holds(g, p, i.source),
    ensures
        window_held(g, l, s, i),
{
    reveal(window_held);
    let e = i.window.edge;
    assert forall|k: nat, p: StageId|
        #![trigger stages_back(l, s, e, k).contains(p)]
        reaches_back(i.window, k) && stages_back(l, s, e, k).contains(p) implies holds(
        g,
        p,
        i.source,
    ) by {
        reveal_with_fuel(stages_back, 2);
        let q = choose|q: StageId| #[trigger]
            stages_back(l, s, e, (k - 1) as nat).contains(q) && follows(l, q, e, p);
        assert(follows_value(l, e, p));
    }
}

/// Input `i` reads over the edge of a kind of value, and the stage of that kind holds its source;
/// `None` where the edge is of no kind.
fn value_held(g: &GraphData, l: &Links, i: &InputData) -> (r: Option<bool>)
    ensures
        r is None ==> !aux_input_edge(l@, EdgeId(i.edge as nat)),
        r is Some ==> aux_input_edge(l@, EdgeId(i.edge as nat)),
        r == Some(true) ==> forall|p: StageId| #[trigger]
            follows_value(l@, EdgeId(i.edge as nat), p) ==> holds(g.den(), p, i.den().source),
{
    let ghost e = EdgeId(i.edge as nat);
    let mut found = false;
    let mut k: usize = 0;
    while k < l.aux_input_kinds.len()
        invariant
            k <= l.aux_input_kinds@.len() == l@.aux_input_kinds.len(),
            e == EdgeId(i.edge as nat),
            found ==> aux_input_edge(l@, e),
            !found ==> forall|x: int| 0 <= x < k ==> (#[trigger] l@.aux_input_kinds[x]).edge != e,
            forall|x: int|
                0 <= x < k && (#[trigger] l@.aux_input_kinds[x]).edge == e ==> holds(
                    g.den(),
                    l@.aux_input_kinds[x].stage,
                    i.den().source,
                ),
        decreases l.aux_input_kinds@.len() - k,
    {
        let b = &l.aux_input_kinds[k];
        assert(l@.aux_input_kinds[k as int].edge == EdgeId(b.edge as nat)
            && l@.aux_input_kinds[k as int].stage == StageId(b.stage as nat));
        if b.edge == i.edge {
            found = true;
            let mark = mark_stage(g, b.stage, &mut 0);
            if i.source.sub != 0 || !check_marked(mark.as_slice(), i.source.base.0) {
                return Some(false);
            }
            assert(i.den().source == reference_node_id(i.source.base.0));
        }
        k += 1;
    }
    if found {
        Some(true)
    } else {
        None
    }
}

/// `window_held` of input `i`, read by a node of stage `s`. A window that stays in the reading step
/// needs nothing. One over the edge of a kind of value is asked of that kind's stage. Of the
/// others, a window that ends one step back is asked of the parents, and any other of every earlier
/// step.
fn input_held(g: &GraphData, l: &Links, m: &Marks, s: u64, i: &InputData) -> (r: bool)
    requires
        m.of(*g, *l),
    ensures
        r ==> window_held(g.den(), l@, StageId(s as nat), i.den()),
{
    proof {
        reveal(window_held);
    }
    let (own, step_before) = match (i.hi, i.pick) {
        (_, PickData::Group) | (None, _) => (false, false),
        (Some(h), _) => (h <= 1, h == 2),
    };
    if own {
        return true;
    }
    if let Some(held) = value_held(g, l, i) {
        proof {
            if held {
                lemma_value_held(g.den(), l@, StageId(s as nat), i.den());
            }
        }
        return held;
    }
    let r = if step_before {
        find_parent_stages(l, s, i.edge)
    } else {
        find_stages_before(l, s, i.edge)
    };
    let b = i.source.base.0;
    let held = i.source.sub == 0 && (!r.input || check_marked(m.input.as_slice(), b)) && (!r.first
        || check_marked(m.first.as_slice(), b)) && (!r.stage || check_marked(
        m.stage.as_slice(),
        b,
    ));
    if !held {
        return false;
    }
    proof {
        assert(i.den().source == reference_node_id(b));
        lemma_window_held(g.den(), l@, StageId(s as nat), i.den(), r, step_before);
    }
    true
}

/// Every window of stage `s`: linear in the inputs of its nodes.
fn stage_held(g: &GraphData, l: &Links, m: &Marks, s: u64) -> (r: Result<(), SourceNotHeld>)
    requires
        m.of(*g, *l),
    ensures
        r is Ok ==> forall|n: GraphNodeId, i: int|
            #![trigger g.den().stages[StageId(s as nat)].contains(n), g.den().nodes[n].inputs[i]]
            g.den().stages.contains_key(StageId(s as nat)) && g.den().stages[StageId(
                s as nat,
            )].contains(n) && g.den().nodes.contains_key(n) && 0 <= i
                < g.den().nodes[n].inputs.len() ==> window_held(
                g.den(),
                l@,
                StageId(s as nat),
                g.den().nodes[n].inputs[i],
            ),
{
    proof {
        reveal(GraphData::den);
    }
    if s >= g.stages.len() as u64 {
        return Ok(());
    }
    let v = &g.stages[s as usize].nodes;
    let ghost (sd, gd) = (StageId(s as nat), g.den());
    let mut j: usize = 0;
    while j < v.len()
        invariant
            j <= v@.len(),
            m.of(*g, *l),
            v@ == g.stages@[s as int].nodes@,
            sd == StageId(s as nat),
            gd == g.den(),
            forall|x: int, i: int|
                #![trigger g.nodes@[v@[x] as int].inputs@[i]]
                0 <= x < j && v@[x] < g.nodes@.len() && 0 <= i
                    < g.nodes@[v@[x] as int].inputs@.len() ==> window_held(
                    gd,
                    l@,
                    sd,
                    g.nodes@[v@[x] as int].inputs@[i].den(),
                ),
        decreases v@.len() - j,
    {
        let b = v[j];
        if b < g.nodes.len() as u64 {
            let ins = &g.nodes[b as usize].inputs;
            let mut i: usize = 0;
            while i < ins.len()
                invariant
                    i <= ins@.len(),
                    m.of(*g, *l),
                    b < g.nodes@.len(),
                    ins@ == g.nodes@[b as int].inputs@,
                    sd == StageId(s as nat),
                    gd == g.den(),
                    forall|y: int|
                        0 <= y < i ==> window_held(gd, l@, sd, (#[trigger] ins@[y]).den()),
                decreases ins@.len() - i,
            {
                if !input_held(g, l, m, s, &ins[i]) {
                    return Err(SourceNotHeld { stage: s, node: b, input: i });
                }
                i += 1;
            }
        }
        j += 1;
    }
    Ok(())
}

/// **Decides `windows_held` of the derived graph** for a rule at `l`, on the model graph: one pass
/// over each of the rule's stages.
pub fn check_windows_held(d: &DeploymentData, l: &Links, steps: &mut u64) -> (r: Result<
    (),
    SourceNotHeld,
>)
    requires
        admissible_data(d.reference_graph.den(), cert_den(d.cert@)),
    ensures
        r is Ok ==> windows_held(derive(d.den().reference_graph, d.den().cert), l@),
{
    let g = &d.reference_graph;
    let m = Marks {
        input: mark_stage(g, l.input_stage, steps),
        first: mark_stage(g, l.first_stage, steps),
        stage: mark_stage(g, l.stage, steps),
    };
    stage_held(g, l, &m, l.input_stage)?;
    stage_held(g, l, &m, l.first_stage)?;
    stage_held(g, l, &m, l.stage)?;
    proof {
        reveal(windows_held);
        lemma_held_on_optimized_graph(g.den(), cert_den(d.cert@), l@);
    }
    Ok(())
}

} // verus!
