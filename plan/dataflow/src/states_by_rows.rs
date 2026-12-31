//! **Every value of a state is named by a row of its record** (`states_named_by_rows`): the entry
//! facts that a kind of the library is about, and each exit fact that leaves a value of the same
//! node, have a key whose group is one number below 0. Such a key is `(-2, t)`, the record's own
//! step `t`, or `(-3, t)`, the step before that one. It is never a position of a request.
//!
//! This is asked where the answers are blocks that rounds write. There a round goes on from the
//! round before it, and the request's positions are those of its pages, where no round stays. A
//! store is told of a request's rounds as of one chain, so a key by position would name one step to
//! it and another in the record.
use crate::stores::StoreList;
use coral_graph_ir::data::NodeIdData;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::data::*;
use coral_plan_units::bindings::node_eq;
use vstd::prelude::*;

verus! {

/// The key's group is one number below 0.
// verus-lint: allow(no-new-open-spec): one field of the fact
pub open spec fn key_of_a_row(t: TargetData) -> bool {
    let g = t.group;
    g.linear.constant < 0 && g.linear.terms@.len() == 0 && g.linear.stride_terms@.len() == 0
        && g.words@.len() == 0
}

/// Whatever plan leaves a value of node `n` names it so.
#[verifier::opaque]
pub open spec fn left_by_rows(d: DeploymentData, n: NodeIdData) -> bool {
    forall|p: int, y: int|
        0 <= p < d.plans@.len() && 0 <= y < d.plans@[p].exit@.len() ==> (
        #[trigger] d.plans@[p].exit@[y] matches AssertData::Stores { target, .. }
            ==> target.node.den() == n.den() ==> key_of_a_row(target))
}

/// If a kind of the library is about fact `a`, the fact names its value by a row.
// verus-lint: allow(no-new-open-spec): what one fact owes
pub open spec fn state_by_row<S: StoreList>(d: DeploymentData, a: AssertData) -> bool {
    S::knows(a) ==> (a matches AssertData::Stores { target, .. } && key_of_a_row(target)
        && left_by_rows(d, target.node))
}

/// **Every value of a state is named by a row of its record**, where it is read and where it is
/// left. So no plan copies one: a copy names its request by a parameter.
#[verifier::opaque]
pub open spec fn states_named_by_rows<S: StoreList>(d: DeploymentData) -> bool {
    forall|q: int, x: int|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() ==> state_by_row::<S>(
            d,
            #[trigger] d.plans@[q].entry@[x],
        )
}

/// `key_of_a_row`, computed.
fn check_key_of_a_row(t: &TargetData) -> (r: bool)
    ensures
        r == key_of_a_row(*t),
{
    let g = &t.group;
    g.linear.constant < 0 && g.linear.terms.is_empty() && g.linear.stride_terms.is_empty()
        && g.words.is_empty()
}

/// `left_by_rows`, or the first fact that names its value otherwise: its plan and its number.
fn find_left_otherwise(d: &DeploymentData, n: &NodeIdData, steps: &mut u64) -> (r: Option<
    (usize, usize),
>)
    ensures
        r is None ==> left_by_rows(*d, *n),
{
    reveal(left_by_rows);
    let mut p: usize = 0;
    while p < d.plans.len()
        invariant
            p <= d.plans@.len(),
            forall|p2: int, y: int|
                0 <= p2 < p && 0 <= y < d.plans@[p2].exit@.len() ==> (
                #[trigger] d.plans@[p2].exit@[y] matches AssertData::Stores { target, .. }
                    ==> target.node.den() == n.den() ==> key_of_a_row(target)),
        decreases d.plans@.len() - p,
    {
        let es = &d.plans[p].exit;
        let mut y: usize = 0;
        while y < es.len()
            invariant
                p < d.plans@.len() && *es == d.plans@[p as int].exit && y <= es@.len(),
                forall|y2: int|
                    0 <= y2 < y ==> (#[trigger] es@[y2] matches AssertData::Stores { target, .. }
                        ==> target.node.den() == n.den() ==> key_of_a_row(target)),
            decreases es@.len() - y,
        {
            *steps = steps.saturating_add(1);
            if let AssertData::Stores { target, .. } = &es[y] {
                if node_eq(&target.node, n) && !check_key_of_a_row(target) {
                    return Some((p, y));
                }
            }
            y += 1;
        }
        p += 1;
    }
    None
}

/// What was found of the nodes of the list holds of node `n`, which is one of them.
proof fn lemma_node_seen(d: DeploymentData, ns: Seq<NodeIdData>, n: NodeIdData)
    requires
        forall|i: int| 0 <= i < ns.len() ==> left_by_rows(d, #[trigger] ns[i]),
        exists|i: int| 0 <= i < ns.len() && (#[trigger] ns[i]).den() == n.den(),
    ensures
        left_by_rows(d, n),
{
    let i = choose|i: int| 0 <= i < ns.len() && (#[trigger] ns[i]).den() == n.den();
    reveal(left_by_rows);
    assert(left_by_rows(d, ns[i]));
}

/// Whether node `n` is in the list.
fn listed(ns: &[NodeIdData], n: &NodeIdData) -> (r: bool)
    ensures
        r ==> exists|i: int| 0 <= i < ns@.len() && (#[trigger] ns@[i]).den() == n.den(),
{
    let mut i: usize = 0;
    while i < ns.len()
        invariant
            i <= ns@.len(),
        decreases ns@.len() - i,
    {
        if node_eq(&ns[i], n) {
            assert(ns@[i as int].den() == n.den());
            return true;
        }
        i += 1;
    }
    false
}

/// A fact about a state that is not named by a row of its record.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StateByPosition {
    /// Its plan.
    pub plan: usize,
    /// Its number among the entry facts of the plan, or among its exit facts.
    pub fact: usize,
    /// It is an exit fact.
    pub left: bool,
}

/// **`states_named_by_rows`, or the first fact that breaks it.** Each node is looked at once.
pub fn find_state_by_position<S: StoreList>(d: &DeploymentData, steps: &mut u64) -> (r: Option<
    StateByPosition,
>)
    ensures
        r is None ==> states_named_by_rows::<S>(*d),
{
    let mut seen: Vec<NodeIdData> = Vec::new();
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|i: int| 0 <= i < seen@.len() ==> left_by_rows(*d, #[trigger] seen@[i]),
            forall|q2: int, x: int|
                0 <= q2 < q && 0 <= x < d.plans@[q2].entry@.len() ==> state_by_row::<S>(
                    *d,
                    #[trigger] d.plans@[q2].entry@[x],
                ),
        decreases d.plans@.len() - q,
    {
        let es = &d.plans[q].entry;
        let mut x: usize = 0;
        while x < es.len()
            invariant
                q < d.plans@.len() && *es == d.plans@[q as int].entry && x <= es@.len(),
                forall|i: int| 0 <= i < seen@.len() ==> left_by_rows(*d, #[trigger] seen@[i]),
                forall|x2: int| 0 <= x2 < x ==> state_by_row::<S>(*d, #[trigger] es@[x2]),
            decreases es@.len() - x,
        {
            let a = &es[x];
            if S::knows_x(a, steps) {
                let read = StateByPosition { plan: q, fact: x, left: false };
                let target = match a {
                    AssertData::Stores { target, .. } => target,
                    _ => return Some(read),
                };
                if !check_key_of_a_row(target) {
                    return Some(read);
                }
                if listed(seen.as_slice(), &target.node) {
                    proof {
                        lemma_node_seen(*d, seen@, target.node);
                    }
                } else {
                    if let Some((plan, fact)) = find_left_otherwise(d, &target.node, steps) {
                        return Some(StateByPosition { plan, fact, left: true });
                    }
                    let node = NodeIdData {
                        base: NodeIx(target.node.base.0),
                        sub: target.node.sub,
                    };
                    assert(node == target.node);
                    seen.push(node);
                }
            }
            x += 1;
        }
        q += 1;
    }
    proof {
        reveal(states_named_by_rows);
    }
    None
}

} // verus!
