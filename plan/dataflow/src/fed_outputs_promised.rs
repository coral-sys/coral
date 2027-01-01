//! **A plan's samplers promise their words** (`check_fed_outputs_promised`): what
//! `theorem_joins_took` needs of the plans, so that the word which a join takes over the edge on
//! the GPU is the word that the host reads back, right or wrong (`left::sources_promised`,
//! `took::sources_apart`).
//!
//! `fed` are the nodes whose outputs a later step may take over an edge. Of each unit that computes
//! something and stores such a node:
//! - the output is what the unit's own body computes, and no copy of an input;
//! - it is one integer word an item, and a fact that the unit's last event gives reads that very
//!   word, for all items that there can be. So the word is there whatever the inputs were;
//! - no other output of the unit is of the same node. Two GPUs that sample each for itself would
//!   leave two words for one value.
//!
//! Some unit computes each such node, so none is a client's input or a weight
//! (`bodies_not_leaves`).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
use crate::values_src::contract_at;
#[cfg(verus_keep_ghost)]
use crate::values_src::{contracts_named, lemma_unit_den, unit_contract};
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::{ParamIx, UnitIx};
use coral_plan_ir::plugin::codec::{CodecList, NumberFormat};
use coral_plan_ir::plugin::library::*;
use coral_graph_ir::plugin::op::OpList;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::*;
use coral_plan_units::bindings::node_eq;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::joins::{is_source};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::read_back::left::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::read_back::run::TokenSources;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::joins::{sources_apart};
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::model::value::{CodecIx, WordKindData};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::promised::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Refused: a unit that computes something stores a fed node, and the output is not what the unit's
/// own body computes.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_FED_COPIED: &'static str =
    "a unit that computes something copies an output that a later step takes over an edge";

/// Refused: a unit computes a fed node, and no fact that its last event gives reads the output's
/// word for every item, or the output is not one integer word an item.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_FED_UNPROMISED: &'static str =
    "a unit computes an output that a later step takes over an edge, and promises nothing of its word";

/// Refused: two outputs of one unit are of the same fed node.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_FED_TWICE: &'static str =
    "a unit stores an output that a later step takes over an edge in two places";

/// Refused: no unit computes a fed node.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_FED_NOBODY: &'static str =
    "no unit computes an output that a later step takes over an edge";

/// The value of node `n` comes from outside.
// verus-lint: allow(no-new-open-spec): the two kinds that `sources_apart` names
pub open spec fn leaf_node(g: OperatorGraph, n: GraphNodeId) -> bool {
    g.kinds[g.nodes[n].op] is ClientInput || g.kinds[g.nodes[n].op] is Weight
}

/// Node `n` is one of `fed`.
#[verifier::opaque]
pub open spec fn is_fed(fed: Seq<NodeIdData>, n: GraphNodeId) -> bool {
    exists|i: int| 0 <= i < fed.len() && (#[trigger] fed[i]).den() == n
}

fn check_is_fed(fed: &[NodeIdData], n: &NodeIdData) -> (r: bool)
    ensures
        r == is_fed(fed@, n.den()),
{
    proof {
        reveal(is_fed);
    }
    let mut i: usize = 0;
    while i < fed.len()
        invariant
            i <= fed@.len() && forall|j: int| 0 <= j < i ==> (#[trigger] fed@[j]).den() != n.den(),
        decreases fed@.len() - i,
    {
        if node_eq(&fed[i], n) {
            proof {
                reveal(is_fed);
                assert(fed@[i as int].den() == n.den());
            }
            return true;
        }
        i += 1;
    }
    false
}

/// What a unit owes of its output `o`, if that is of a fed node.
#[verifier::opaque]
pub open spec fn output_ok(
    cx: CodecEnv,
    k: KernelContract,
    b: Binding,
    fed: Seq<NodeIdData>,
    o: int,
) -> bool {
    is_fed(fed, b.outputs[o].node) ==> k.outputs[o].source is Body && output_promised(cx, k, o)
        && node_once(k, b, o)
}

/// Unit `u` of plan `q` owes that of each of its outputs, if it computes something.
#[verifier::opaque]
spec fn unit_outputs_promised(
    cx: CodecEnv,
    d: Deployment,
    fed: Seq<NodeIdData>,
    q: nat,
    u: int,
) -> bool {
    contract_of(d, q, u).body.len() > 0 ==> forall|o: int|
        0 <= o < contract_of(d, q, u).outputs.len() ==> #[trigger] output_ok(
            cx,
            contract_of(d, q, u),
            plan_unit(d, q, u).binding,
            fed,
            o,
        )
}

/// **Every unit that computes something owes that of each output**, and no fed node is a leaf.
#[verifier::opaque]
pub open spec fn fed_outputs_promised(cx: CodecEnv, d: Deployment, fed: Seq<NodeIdData>) -> bool {
    &&& forall|q: nat, u: int, o: int|
        q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && 0 <= o < contract_of(
            d,
            q,
            u,
        ).outputs.len() && contract_of(d, q, u).body.len() > 0 ==> #[trigger] output_ok(
            cx,
            contract_of(d, q, u),
            plan_unit(d, q, u).binding,
            fed,
            o,
        )
    &&& forall|i: int|
        0 <= i < fed.len() ==> !leaf_node(optimized_graph(d), (#[trigger] fed[i]).den())
}

/// **What the proof of a join over the edge asks of the plans**, where `fed` has each source of the
/// rule.
pub proof fn lemma_fed_outputs_promised(
    cx: CodecEnv,
    d: Deployment,
    fed: Seq<NodeIdData>,
    a: TokenSources,
)
    requires
        fed_outputs_promised(cx, d, fed),
        forall|n: GraphNodeId| #[trigger] is_source(a, n) ==> is_fed(fed, n),
    ensures
        sources_promised(cx, d, a) && sources_apart(d, a),
{
    reveal(fed_outputs_promised);
    let owed = |q: nat, u: int, o: int|
        q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && 0 <= o < contract_of(
            d,
            q,
            u,
        ).outputs.len() && contract_of(d, q, u).body.len() > 0 && is_source(
            a,
            plan_unit(d, q, u).binding.outputs[o].node,
        );
    assert forall|q: nat, u: int, o: int| #[trigger] owed(q, u, o) implies contract_of(
        d,
        q,
        u,
    ).outputs[o].source is Body && output_promised(cx, contract_of(d, q, u), o) && node_once(
        contract_of(d, q, u),
        plan_unit(d, q, u).binding,
        o,
    ) by {
        assert(output_ok(cx, contract_of(d, q, u), plan_unit(d, q, u).binding, fed, o));
        assert(is_fed(fed, plan_unit(d, q, u).binding.outputs[o].node));
        reveal(output_ok);
    }
    assert(sources_promised(cx, d, a)) by {
        reveal(sources_promised);
        assert forall|q: nat, u: int, o: int|
            q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && 0 <= o < contract_of(
                d,
                q,
                u,
            ).outputs.len() && contract_of(d, q, u).body.len() > 0 && is_source(
                a,
                plan_unit(d, q, u).binding.outputs[o].node,
            ) implies #[trigger] output_promised(cx, contract_of(d, q, u), o) && node_once(
            contract_of(d, q, u),
            plan_unit(d, q, u).binding,
            o,
        ) by {
            assert(owed(q, u, o));
        }
    }
    reveal(sources_apart);
    assert forall|q: nat, u: int, o: int|
        #![trigger contract_of(d, q, u).outputs[o]]
        q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && 0 <= o < contract_of(
            d,
            q,
            u,
        ).outputs.len() && !(contract_of(d, q, u).outputs[o].source is Body) && is_source(
            a,
            plan_unit(d, q, u).binding.outputs[o].node,
        ) implies contract_of(d, q, u).body.len() == 0 by {
        if contract_of(d, q, u).body.len() > 0 {
            assert(owed(q, u, o));
        }
    }
    assert forall|n: GraphNodeId| #[trigger] is_source(a, n) implies !(optimized_graph(
        d,
    ).kinds[optimized_graph(d).nodes[n].op] is ClientInput) && !(optimized_graph(
        d,
    ).kinds[optimized_graph(d).nodes[n].op] is Weight) by {
        reveal(is_fed);
        let i = choose|i: int| 0 <= i < fed.len() && (#[trigger] fed[i]).den() == n;
        assert(!leaf_node(optimized_graph(d), fed[i].den()));
    }
}

/// `fed_outputs_promised`, from what was shown of each unit.
proof fn lemma_all_outputs_promised(cx: CodecEnv, d: DeploymentData, fed: Seq<NodeIdData>)
    requires
        forall|q: nat, u: int|
            q < d.plans@.len() && 0 <= u < d.plans@[q as int].units@.len()
                ==> #[trigger] unit_outputs_promised(cx, d.den(), fed, q, u),
        forall|i: int|
            0 <= i < fed.len() ==> !leaf_node(optimized_graph(d.den()), (#[trigger] fed[i]).den()),
    ensures
        fed_outputs_promised(cx, d.den(), fed),
{
    let e = d.den();
    assert forall|q: nat, u: int, o: int|
        q < e.plans.len() && 0 <= u < e.plans[q as int].units.len() && 0 <= o < contract_of(
            e,
            q,
            u,
        ).outputs.len() && contract_of(e, q, u).body.len() > 0 implies #[trigger] output_ok(
        cx,
        contract_of(e, q, u),
        plan_unit(e, q, u).binding,
        fed,
        o,
    ) by {
        assert(e.plans.len() == d.plans@.len() && e.plans[q as int] == d.plans@[q as int].den());
        reveal(PlanData::den);
        assert(e.plans[q as int].units.len() == d.plans@[q as int].units@.len());
        assert(unit_outputs_promised(cx, e, fed, q, u));
        reveal(unit_outputs_promised);
    }
    reveal(fed_outputs_promised);
}

// ---------------------------------------------------------------- One word and its promise
/// The bound is a number.
fn check_number_bound(l: &LinearData) -> (r: bool)
    ensures
        r ==> l.den() == just(l.constant as int),
{
    let r = l.terms.is_empty() && l.stride_terms.is_empty();
    proof {
        reveal(just);
        if r {
            assert(l.den().terms =~= Seq::empty() && l.den().stride_terms =~= Seq::empty());
        }
    }
    r
}

/// It counts by item, `by` a step.
fn check_counts_by_item(l: &LinearData, by: u64) -> (r: bool)
    requires
        by <= 8,
    ensures
        r ==> l.den() == by_item(by as int),
{
    let r = l.constant == 0 && l.terms.len() == 1 && l.stride_terms.is_empty() && l.terms[0].0
        == by as i64 && matches!(l.terms[0].1, VarData::Dim(0));
    proof {
        reveal(by_item);
        if r {
            assert(l.den().terms =~= by_item(by as int).terms && l.den().stride_terms
                =~= Seq::empty());
        }
    }
    r
}

/// The parameter whose value `l` is.
fn find_count_param(l: &LinearData) -> (r: Option<ParamIx>)
    ensures
        r matches Some(p) ==> l.den() == count_of(ParamId(p.0 as nat)),
{
    if l.constant != 0 || l.terms.len() != 1 || !l.stride_terms.is_empty() || l.terms[0].0 != 1 {
        return None;
    }
    match l.terms[0].1 {
        VarData::Param(p) => {
            proof {
                reveal(count_of);
                assert(l.den().terms =~= count_of(ParamId(p.0 as nat)).terms && l.den().stride_terms
                    =~= Seq::empty());
            }
            Some(p)
        },
        _ => None,
    }
}

/// The number that fact `a` keeps parameter `p` to.
fn find_kept_count(a: &AssertData, p: ParamIx) -> (r: Option<i64>)
    ensures
        r matches Some(n) ==> a.den() == count_kept(ParamId(p.0 as nat), n as int),
{
    let (rank, bounds, guards, sum) = match a {
        AssertData::AllHold { rank, bounds, guards, conclusion } => (
            *rank,
            bounds,
            guards,
            conclusion,
        ),
        _ => return None,
    };
    let l = &sum.linear;
    if rank != 0 || !bounds.is_empty() || !guards.is_empty() || !sum.words.is_empty()
        || l.terms.len() != 1 || !l.stride_terms.is_empty() || l.terms[0].0 != -1 {
        return None;
    }
    match l.terms[0].1 {
        VarData::Param(x) if x.0 == p.0 => {
            proof {
                reveal(AssertData::den);
                reveal(count_kept);
                let kept = count_kept(ParamId(p.0 as nat), l.constant as int);
                assert(linears_den(bounds@) =~= Seq::empty() && affines_den(guards@)
                    =~= Seq::empty());
                assert(sum.den().words =~= Seq::empty());
                assert(l.den().terms =~= kept->AllHold_conclusion.linear.terms
                    && l.den().stride_terms =~= Seq::empty());
            }
            Some(l.constant)
        },
        _ => None,
    }
}

/// Where an output's count is live: its parameter, and the fact that keeps it (`PromiseAt::live`).
type LiveAt = Ghost<Option<(ParamId, int)>>;

/// How many items the promise has to be for, where the output has `bound`: that number, or what the
/// launch keeps the count to.
fn find_promised_item_count(asked: &Vec<AssertData>, bound: &LinearData, steps: &mut u64) -> (r:
    Option<(i64, LiveAt)>)
    ensures
        r matches Some((n, live)) ==> forall|at: PromiseAt|
            at.items == n && at.live == live@ ==> #[trigger] items_kept(
                asserts_den(asked@),
                bound.den(),
                at,
            ),
{
    if check_number_bound(bound) {
        proof {
            reveal(items_kept);
        }
        return Some((bound.constant, Ghost(None)));
    }
    let p = find_count_param(bound)?;
    count(steps, asked.len() as u64);
    let mut f: usize = 0;
    while f < asked.len()
        invariant
            f <= asked@.len() && bound.den() == count_of(ParamId(p.0 as nat)),
        decreases asked@.len() - f,
    {
        if let Some(n) = find_kept_count(&asked[f], p) {
            proof {
                reveal(items_kept);
                assert(asserts_den(asked@)[f as int] == asked@[f as int].den());
            }
            return Some((n, Ghost(Some((ParamId(p.0 as nat), f as int)))));
        }
        f += 1;
    }
    None
}

/// Output `v` is one word of kind `kind` an item, on the lane that such a word has.
fn check_output_one_word(v: &ViewData, kind: &WordKindData) -> (r: bool)
    ensures
        r ==> v.bounds@.len() == 3 && v.cells@.len() == 1 && {
            let (w, by) = (v.den(), word_width(kind.den()) as int);
            &&& w.rank == 3 && w.bounds.len() == 3 && w.bounds[0] == v.bounds@[0].den() && w.lane
                == just(0)
            &&& w.cells.len() == 1 && w.cells[0].dtype.width == word_width(kind.den())
                && w.cells[0].offset == (Affine { linear: by_item(by), words: Seq::empty() })
        },
{
    let by = kind_width(kind);
    if v.rank != 3 || v.bounds.len() != 3 || v.cells.len() != 1 {
        return false;
    }
    let c = &v.cells[0];
    let r = check_number_bound(&v.lane) && v.lane.constant == 0 && c.width == by
        && c.offset.words.is_empty() && check_counts_by_item(&c.offset.linear, by);
    proof {
        reveal(ViewData::den);
        if r {
            let w = v.den();
            assert(w.bounds[0] == v.bounds@[0].den() && w.cells[0] == c.den());
            assert(c.offset.den().words =~= Seq::empty());
        }
    }
    r
}

/// The place of the output's own word in the sum of a fact, where the fact is over `items` items.
fn find_promised_word(a: &AssertData, v: &ViewData, kind: &WordKindData, items: i64) -> (r: Option<
    usize,
>)
    requires
        v.cells@.len() == 1,
    ensures
        r matches Some(z) ==> (a.den() matches MemAssert::AllHold {
            rank,
            bounds,
            guards,
            conclusion,
        } && rank == 1 && bounds == seq![just(items as int)] && guards.len() == 0 && z
            < conclusion.words.len() && conclusion.words[z as int].1 == (Word {
            buffer: BufferId(v.cells@[0].buffer.0 as nat),
            index: by_item(1),
            kind: kind.den(),
        })),
{
    let (rank, bounds, guards, conclusion) = match a {
        AssertData::AllHold { rank, bounds, guards, conclusion } => (
            *rank,
            bounds,
            guards,
            conclusion,
        ),
        _ => return None,
    };
    if rank != 1 || bounds.len() != 1 || !guards.is_empty() || !check_number_bound(&bounds[0])
        || bounds[0].constant != items {
        return None;
    }
    proof {
        reveal(AssertData::den);
        assert(linears_den(bounds@) =~= seq![just(items as int)]);
    }
    let mut z: usize = 0;
    while z < conclusion.words.len()
        invariant
            z <= conclusion.words@.len() && v.cells@.len() == 1,
            *a == (AssertData::AllHold {
                rank,
                bounds: *bounds,
                guards: *guards,
                conclusion: *conclusion,
            }),
            rank == 1 && guards@.len() == 0 && linears_den(bounds@) == seq![just(items as int)],
        decreases conclusion.words@.len() - z,
    {
        let w = &conclusion.words[z].1;
        if w.buffer.0 == v.cells[0].buffer.0 && same_kind(&w.kind, kind) && check_counts_by_item(
            &w.index,
            1,
        ) {
            proof {
                reveal(AssertData::den);
                assert(conclusion.den().words[z as int].1 == w.den());
            }
            return Some(z);
        }
        z += 1;
    }
    None
}

fn same_kind(a: &WordKindData, b: &WordKindData) -> (r: bool)
    ensures
        r == (a.den() == b.den()),
{
    matches!(
        (a, b),
        (WordKindData::U8, WordKindData::U8) | (WordKindData::U32, WordKindData::U32) | (WordKindData::I32, WordKindData::I32) | (WordKindData::U64, WordKindData::U64)
            | (WordKindData::I64, WordKindData::I64)
    )
}

/// The codec of an integer word reads every bit pattern as a number, on lane 0.
proof fn lemma_word_view<O: OpList, C: CodecList>(
    d: DeploymentData,
    v: ViewData,
    kind: WordKindData,
    args: Args,
)
    requires
        format_of::<C>(d, CodecIx(v.codec)) == Some(NumberFormat::Word(kind)),
        v.den().lane == just(0) && v.den().cells.len() == 1 && v.den().cells[0].dtype.width
            == word_width(kind.den()),
    ensures
        word_view(env_of::<O, C>(d).codecs, args, v.den(), kind.den()),
{
    lemma_format_of::<O, C>(d, CodecIx(v.codec));
    reveal(word_view);
    reveal(ViewData::den);
    assert forall|pt: Point|
        (#[trigger] eval_linear(args, pt, v.den().lane)) matches Some(l) ==> l == 0 by {
        lemma_just(args, pt, 0);
    }
}

/// `output_promised` of output `o`, decided.
#[allow(clippy::extra_unused_type_parameters, reason = "the statement names the library's operators")]
fn check_output_promised<O: OpList, C: CodecList>(
    d: &DeploymentData,
    k: &ContractData,
    o: usize,
    steps: &mut u64,
) -> (r: bool)
    requires
        o < k.outputs@.len(),
    ensures
        r ==> output_promised(env_of::<O, C>(*d).codecs, k.den(), o as int),
{
    let v = &k.outputs[o].view;
    let kind = match format_of_exec::<C>(d, CodecIx(v.codec)) {
        Some(NumberFormat::Word(kind)) => kind,
        _ => return false,
    };
    if k.events.is_empty() || !check_output_one_word(v, &kind) {
        return false;
    }
    let last = k.events.len() - 1;
    let (posts, asked) = (&k.events[last].int_post, &k.events[last].int_pre);
    let (items, Ghost(live)) = match find_promised_item_count(asked, &v.bounds[0], steps) {
        Some(x) => x,
        None => return false,
    };
    count(steps, posts.len() as u64);
    proof {
        reveal(ViewData::den);
        assert(v.den().bounds[0] == v.bounds@[0].den());
    }
    let mut g: usize = 0;
    while g < posts.len()
        invariant
            g <= posts@.len() && last == k.events@.len() - 1 && *posts
                == k.events@[last as int].int_post && *asked == k.events@[last as int].int_pre && o
                < k.outputs@.len() && *v == k.outputs@[o as int].view,
            format_of::<C>(*d, CodecIx(v.codec)) == Some(NumberFormat::Word(kind)),
            v.bounds@.len() == 3 && v.cells@.len() == 1,
            forall|at: PromiseAt|
                at.items == items && at.live == live ==> #[trigger] items_kept(
                    asserts_den(asked@),
                    v.bounds@[0].den(),
                    at,
                ),
            ({
                let (w, by) = (v.den(), word_width(kind.den()) as int);
                &&& w.rank == 3 && w.bounds.len() == 3 && w.bounds[0] == v.bounds@[0].den()
                    && w.lane == just(0)
                &&& w.cells.len() == 1 && w.cells[0].dtype.width == word_width(kind.den())
                    && w.cells[0].offset == (Affine { linear: by_item(by), words: Seq::empty() })
            }),
        decreases posts@.len() - g,
    {
        if let Some(z) = find_promised_word(&posts[g], v, &kind, items) {
            proof {
                let at = PromiseAt {
                    kind: kind.den(),
                    fact: g as int,
                    word: z as int,
                    items: items as int,
                    live,
                };
                reveal(ContractData::den);
                reveal(EventData::den);
                reveal(ViewData::den);
                let c = k.den();
                assert(c.outputs[o as int].view == v.den());
                assert(c.events.last() == k.events@[last as int].den());
                assert(c.events.last().int_post[g as int] == posts@[g as int].den());
                assert(c.events.last().int_pre == asserts_den(asked@));
                assert(items_kept(c.events.last().int_pre, v.den().bounds[0], at));
                assert(v.den().cells[0].buffer == BufferId(v.cells@[0].buffer.0 as nat));
                assert(word_promised(c, o as int, at)) by {
                    reveal(word_promised);
                }
                assert forall|args: Args| #[trigger]
                    word_view(
                        env_of::<O, C>(*d).codecs,
                        args,
                        c.outputs[o as int].view,
                        at.kind,
                    ) by {
                    lemma_word_view::<O, C>(*d, *v, kind, args);
                }
                reveal(output_promised);
            }
            return true;
        }
        g += 1;
    }
    false
}

// ---------------------------------------------------------------- Every unit
/// Some unit computes node `n`, so it is no leaf.
fn check_computed(d: &DeploymentData, n: &NodeIdData, steps: &mut u64) -> (r: bool)
    requires
        bodies_not_leaves(d.den()),
        forall|q: int| 0 <= q < d.plans@.len() ==> #[trigger] contracts_named(*d, q),
    ensures
        r ==> !leaf_node(optimized_graph(d.den()), n.den()),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            bodies_not_leaves(d.den()) && forall|x: int|
                0 <= x < d.plans@.len() ==> #[trigger] contracts_named(*d, x),
        decreases d.plans@.len() - q,
    {
        let us = &d.plans[q].units;
        count(steps, us.len() as u64);
        let mut u: usize = 0;
        assert(contracts_named(*d, q as int));
        while u < us.len()
            invariant
                q < d.plans@.len() && *us == d.plans@[q as int].units && contracts_named(
                    *d,
                    q as int,
                ) && bodies_not_leaves(d.den()),
            decreases us@.len() - u,
        {
            let (k, ns) = (contract_at(d, q, u), &us[u].binding.body_nodes);
            let mut b: usize = 0;
            while b < ns.len() && b < k.body.len()
                invariant
                    q < d.plans@.len() && u < us@.len() && *us == d.plans@[q as int].units && *ns
                        == us@[u as int].binding.body_nodes,
                    contracts_named(*d, q as int) && *k == unit_contract(*d, q as int, u as int)
                        && bodies_not_leaves(d.den()),
                decreases ns@.len() - b,
            {
                if node_eq(&ns[b], n) {
                    proof {
                        lemma_unit_den(*d, q as nat, u as int);
                        reveal(ContractData::den);
                        let x =
                            d.den().plans[q as int].units[u as int].binding.body_nodes[b as int];
                        assert(x == ns@[b as int].den());
                    }
                    return true;
                }
                b += 1;
            }
            u += 1;
        }
        q += 1;
    }
    false
}

fn refuse_fed(at: (usize, usize), cause: &'static str, o: usize) -> (r: Refusal) {
    Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site: Site {
            plan: Some(at.0 as u64),
            unit: Some(UnitIx(at.1 as u64)),
            contract: None,
            buffer: None,
            port: Some(o as u64),
            node: None,
        },
        values: Vec::new(),
    }
}

/// `node_once`, decided.
fn check_node_once(k: &ContractData, b: &BindingData, o: usize) -> (r: bool)
    requires
        o < k.outputs@.len() == b.outputs@.len(),
    ensures
        r ==> node_once(k.den(), b.den(), o as int),
{
    let mut x: usize = 0;
    while x < b.outputs.len()
        invariant
            x <= b.outputs@.len() && o < b.outputs@.len(),
            forall|y: int|
                0 <= y < x && y != o ==> (#[trigger] b.outputs@[y]).node.den()
                    != b.outputs@[o as int].node.den(),
        decreases b.outputs@.len() - x,
    {
        if x != o && node_eq(&b.outputs[x].node, &b.outputs[o].node) {
            return false;
        }
        x += 1;
    }
    proof {
        reveal(node_once);
        reveal(ContractData::den);
        assert forall|y: int| 0 <= y < k.den().outputs.len() && y != o implies (
        #[trigger] b.den().outputs[y]).node != b.den().outputs[o as int].node by {
            assert(b.den().outputs[y] == b.outputs@[y].den());
        }
    }
    true
}

/// What unit `at` owes of each of its outputs, if it computes something.
fn check_unit<O: OpList, C: CodecList>(
    d: &DeploymentData,
    at: (usize, usize),
    fed: &[NodeIdData],
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        at.0 < d.plans@.len() && at.1 < d.plans@[at.0 as int].units@.len() && contracts_named(
            *d,
            at.0 as int,
        ),
    ensures
        r is Ok ==> unit_outputs_promised(
            env_of::<O, C>(*d).codecs,
            d.den(),
            fed@,
            at.0 as nat,
            at.1 as int,
        ),
{
    let (k, b) = (contract_at(d, at.0, at.1), &d.plans[at.0].units[at.1].binding);
    proof {
        lemma_unit_den(*d, at.0 as nat, at.1 as int);
        reveal(ContractData::den);
        reveal(unit_outputs_promised);
    }
    if k.body.is_empty() {
        return Ok(());
    }
    if b.outputs.len() != k.outputs.len() {
        return Err(refuse_fed(at, CAUSE_FED_UNPROMISED, 0));
    }
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            o <= k.outputs@.len() == b.outputs@.len(),
            forall|x: int|
                0 <= x < o ==> output_ok(env_of::<O, C>(*d).codecs, k.den(), b.den(), fed@, x),
        decreases k.outputs@.len() - o,
    {
        if check_is_fed(fed, &b.outputs[o].node) {
            if !matches!(k.outputs[o].source, OperandData::Body(_)) {
                return Err(refuse_fed(at, CAUSE_FED_COPIED, o));
            }
            if !check_output_promised::<O, C>(d, k, o, steps) {
                return Err(refuse_fed(at, CAUSE_FED_UNPROMISED, o));
            }
            if !check_node_once(k, b, o) {
                return Err(refuse_fed(at, CAUSE_FED_TWICE, o));
            }
        }
        proof {
            reveal(output_ok);
            reveal(ContractData::den);
            assert(b.den().outputs[o as int] == b.outputs@[o as int].den());
            assert(k.den().outputs[o as int] == k.outputs@[o as int].den());
        }
        o += 1;
    }
    Ok(())
}

/// **`fed_outputs_promised`, or the refusal that names the unit and the output.** For a deployment
/// whose plans were verified, once at verified startup.
pub fn check_fed_outputs_promised<O: OpList, C: CodecList>(
    d: &DeploymentData,
    fed: &[NodeIdData],
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        forall|q: int| 0 <= q < d.plans@.len() ==> #[trigger] contracts_named(*d, q),
        bodies_not_leaves(d.den()),
    ensures
        r is Ok ==> fed_outputs_promised(env_of::<O, C>(*d).codecs, d.den(), fed@),
{
    let ghost cx = env_of::<O, C>(*d).codecs;
    let mut i: usize = 0;
    while i < fed.len()
        invariant
            bodies_not_leaves(d.den()) && forall|q: int|
                0 <= q < d.plans@.len() ==> #[trigger] contracts_named(*d, q),
            i <= fed@.len() && forall|j: int|
                0 <= j < i ==> !leaf_node(optimized_graph(d.den()), (#[trigger] fed@[j]).den()),
        decreases fed@.len() - i,
    {
        if !check_computed(d, &fed[i], steps) {
            return Err(refuse_fed((0, 0), CAUSE_FED_NOBODY, i));
        }
        i += 1;
    }
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len() && cx == env_of::<O, C>(*d).codecs,
            forall|x: int| 0 <= x < d.plans@.len() ==> #[trigger] contracts_named(*d, x),
            forall|j: int|
                0 <= j < fed@.len() ==> !leaf_node(
                    optimized_graph(d.den()),
                    (#[trigger] fed@[j]).den(),
                ),
            forall|p: nat, u: int|
                p < q && 0 <= u < d.plans@[p as int].units@.len()
                    ==> #[trigger] unit_outputs_promised(cx, d.den(), fed@, p, u),
        decreases d.plans@.len() - q,
    {
        let n = d.plans[q].units.len();
        count(steps, n as u64);
        let mut u: usize = 0;
        assert(contracts_named(*d, q as int));
        while u < n
            invariant
                q < d.plans@.len() && n == d.plans@[q as int].units@.len() && u <= n
                    && contracts_named(*d, q as int) && cx == env_of::<O, C>(*d).codecs,
                forall|v: int|
                    0 <= v < u ==> #[trigger] unit_outputs_promised(cx, d.den(), fed@, q as nat, v),
            decreases n - u,
        {
            check_unit::<O, C>(d, (q, u), fed, steps)?;
            u += 1;
        }
        q += 1;
    }
    proof {
        lemma_all_outputs_promised(cx, *d, fed@);
    }
    Ok(())
}

} // verus!
