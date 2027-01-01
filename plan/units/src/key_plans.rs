//! Rule `KeyForms` over a deployment: every unit of every plan passes `key_forms::check_unit_keys`
//! with the same count parameters and edges, no plan computes one node in two units, and for each
//! plan and stage the result says which uses of a key the stage serves. `find_parts` reads the
//! parameters and edges off the plans; nothing rests on what it finds, since every unit is then
//! checked against it. An engine compares them with its own before it opens.
//!
//! `verify_plan` calls this rule and keeps what it finds in its result. It refuses a plan whose
//! keys give a token by its position in the batch and not by its step: an engine has no names for
//! such keys.
use crate::bind_graph::*;
use coral_collections::nested_lists::NestedLists;
use coral_graph_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::listed::lemma_listed_more;
use coral_plan_ir::data::*;
use coral_graph_rewrites::derived::*;
use coral_plan_ir::ids::*;
use crate::key_forms::*;
use crate::key_ranges::*;
use crate::port_readers::PortReaders;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// One plan's stages: for each, which uses of a key it serves.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PlanStages {
    /// One entry per stage of the graph.
    pub stages: Vec<StageUses>,
}

/// What the check finds.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct KeyForms {
    /// The count parameters and edges of every key.
    pub parts: KeyParts,
    /// One entry per plan.
    pub plans: Vec<PlanStages>,
}

// ---------------------------------------------------------------- Statements
/// Every unit of plan `q` keeps, under a key of use `w`, only nodes of stage `s`.
#[verifier::opaque]
pub open spec fn plan_in_stage(d: Deployment, q: nat, s: nat, w: Use) -> bool {
    forall|u: int|
        0 <= u < d.plans[q as int].units.len() ==> unit_in_stage(
            optimized_graph(d).stages[StageId(s)],
            contract_of(d, q, u),
            (#[trigger] plan_unit(d, q, u)).binding,
            w,
        )
}

/// Every unit of plan `q` has keys of the known forms, and each row that it names from a number on
/// is a row of every record of the plan.
#[verifier::opaque]
pub open spec fn plan_keys_ok(d: Deployment, n: KeyParts, q: nat) -> bool {
    forall|u: int|
        0 <= u < d.plans[q as int].units.len() ==> unit_keys_ok(
            optimized_graph(d).nodes,
            n,
            contract_of(d, q, u),
            (#[trigger] plan_unit(d, q, u)).binding,
        ) && ranges_live(
            d.plans[q as int].frame,
            n,
            contract_of(d, q, u),
            plan_unit(d, q, u).binding,
        )
}

/// The node that body node `i` of unit `u` computes.
// verus-lint: allow(no-new-open-spec): a name for one field, which `nodes_once` is triggered on
pub open spec fn computed(d: Deployment, q: nat, u: int, i: int) -> GraphNodeId {
    plan_unit(d, q, u).binding.body_nodes[i]
}

/// The rows of units `u1` and `u2` of plan `q` lie apart.
// verus-lint: allow(no-new-open-spec): `shard_ranges_apart` at two units of a plan
pub open spec fn units_apart(d: Deployment, q: nat, u1: int, u2: int) -> bool {
    shard_ranges_apart(
        d.plans[q as int].frame,
        contract_of(d, q, u1),
        plan_unit(d, q, u1).binding,
        contract_of(d, q, u2),
        plan_unit(d, q, u2).binding,
    )
}

/// No two units of plan `q` compute one node, or only for rows that lie apart. So no two compute
/// one value, which is a node at a step.
#[verifier::opaque]
pub open spec fn nodes_once(d: Deployment, q: nat) -> bool {
    forall|u1: int, u2: int, i1: int, i2: int|
        #![trigger computed(d, q, u1, i1), computed(d, q, u2, i2)]
        0 <= u1 < u2 < d.plans[q as int].units.len() && 0 <= i1 < plan_unit(
            d,
            q,
            u1,
        ).binding.body_nodes.len() && 0 <= i2 < plan_unit(d, q, u2).binding.body_nodes.len()
            ==> computed(d, q, u1, i1) != computed(d, q, u2, i2) || units_apart(d, q, u1, u2)
}

/// **What the rule shows** of a deployment. The forms mean nothing before the user of `f` has
/// compared the count parameters and the edges in `f.parts` with its own: the rule reports what the
/// plans use. An edge that no key uses is 0 there, a parameter [`UNUSED`].
#[verifier::opaque]
pub open spec fn key_forms_ok(d: Deployment, f: KeyForms) -> bool {
    &&& f.plans@.len() == d.plans.len()
    &&& forall|q: nat| q < d.plans.len() ==> #[trigger] plan_keys_ok(d, f.parts, q)
    &&& forall|q: nat| q < d.plans.len() ==> #[trigger] nodes_once(d, q)
    &&& forall|q: int, s: int, w: Use|
        0 <= q < f.plans@.len() && 0 <= s < f.plans@[q].stages@.len()
            && #[trigger] f.plans@[q].stages@[s].at(w) ==> plan_in_stage(d, q as nat, s as nat, w)
}

/// Unit `u` of plan `q` has keys of the known forms, with the parameters and edges in `f.parts`.
pub proof fn lemma_unit_keys(d: Deployment, f: KeyForms, q: nat, u: int)
    requires
        key_forms_ok(d, f),
        q < d.plans.len(),
        0 <= u < d.plans[q as int].units.len(),
    ensures
        unit_keys_ok(
            optimized_graph(d).nodes,
            f.parts,
            contract_of(d, q, u),
            plan_unit(d, q, u).binding,
        ),
        ranges_live(
            d.plans[q as int].frame,
            f.parts,
            contract_of(d, q, u),
            plan_unit(d, q, u).binding,
        ),
{
    reveal(key_forms_ok);
    assert(plan_keys_ok(d, f.parts, q));
    reveal(plan_keys_ok);
    assert(unit_keys_ok(
        optimized_graph(d).nodes,
        f.parts,
        contract_of(d, q, u),
        plan_unit(d, q, u).binding,
    ));
}

// ---------------------------------------------------------------- What the keys count with
/// The parameter a term is.
fn find_param(a: &AffineData) -> (r: Option<u64>) {
    match a.linear.terms.first() {
        Some((_, VarData::Param(p))) => Some(p.0),
        _ => None,
    }
}

/// How the graph reads a port, at the first of its `readers`: one that reads the port alone, or
/// starts from it and goes on with values of the unit's own items.
fn find_window_input<'a>(ns: &'a NodesData, b: &BindingData, readers: &[(usize, usize)]) -> (r:
    Option<&'a InputData>) {
    let mut i: usize = 0;
    while i < readers.len()
        decreases readers@.len() - i,
    {
        let (bi, a) = readers[i];
        if bi < b.body_nodes.len() {
            if let Some(n) = node_at(ns, &b.body_nodes[bi]) {
                if a < n.inputs.len() {
                    return Some(&n.inputs[a]);
                }
            }
        }
        i += 1;
    }
    None
}

/// `n`, with parameter `p` among the GPUs' own counts: these stand one behind the other.
fn with_per_gpu_counts(was: KeyParts, p: u64) -> (n: KeyParts) {
    let mut n = was;
    let (first, many) = n.per_gpu_counts;
    if many == 0 {
        n.per_gpu_counts = (p, 1);
    } else if p < first {
        n.per_gpu_counts = (p, many.saturating_add(first - p));
    } else if p - first >= many {
        n.per_gpu_counts = (first, (p - first).saturating_add(1));
    }
    n
}

/// `n`, with parameter `p` that counts rows by their numbers. Where GPUs have rows of their own,
/// the first GPU's unit has the key of a unit over all rows, so two parameters are found: the
/// record's rows are the first of them, and a GPU's own count stands behind it.
fn with_rows_counted_by(was: KeyParts, p: u64) -> (n: KeyParts) {
    let mut n = was;
    if p < n.token_count_param {
        let old = n.token_count_param;
        n.token_count_param = p;
        if old != UNUSED {
            n = with_per_gpu_counts(n, old);
        }
    } else if p > n.token_count_param {
        n = with_per_gpu_counts(n, p);
    }
    n
}

/// Adds what one unit says of the parameters and edges.
fn unit_parts(
    ns: &NodesData,
    k: &ContractData,
    b: &BindingData,
    was: KeyParts,
    steps: &mut u64,
) -> (n: KeyParts) {
    let mut n = was;
    if b.item_group.linear.constant == -2 {
        if let Some(p) = find_param(&k.items) {
            if b.item_index.words.is_empty() {
                n = with_rows_counted_by(n, p);
            } else {
                n.picks = p;
            }
        }
    }
    let readers = PortReaders::of(k, steps);
    proof {
        reveal(ContractData::den);
    }
    let mut p: usize = 0;
    while p < k.inputs.len()
        invariant
            p <= k.inputs@.len() == k.den().inputs.len(),
            readers.lists(k.den()),
        decreases k.inputs@.len() - p,
    {
        // A copy's port with the rows of one GPU: nothing reads it, so it says nothing of the
        // edges.
        if p < b.inputs.len() && k.body.is_empty() && check_range_key(
            &b.inputs[p].group,
            &b.inputs[p].index,
            1,
        ) {
            if let Some(c) = find_param(&k.inputs[p].members) {
                n = with_per_gpu_counts(n, c);
            }
            p += 1;
            continue;
        }
        if let Some(w) = find_window_input(ns, b, readers.of_port(p, Ghost(k.den()))) {
            let count = find_param(&k.inputs[p].members);
            // The key's group says which edge the port reads over. By the window and the count
            // alone, the feed port (one step back, as many members as a word says) looks like a
            // weight's, whose count is no parameter either.
            if p < b.inputs.len() && check_is_constant(&b.inputs[p].group, -4) {
                n.feed = w.edge;
                p += 1;
                continue;
            }
            // So does a port that reads an auxiliary input of the token's request. The group says
            // which kind, and kind `k` is read over the edge `value + k`.

            if p < b.inputs.len() {
                if let Some(kind) = value_kind(&b.inputs[p].group) {
                    if kind <= w.edge {
                        n.value = w.edge - kind;
                    }
                    p += 1;
                    continue;
                }
            }
            // The same holds of a port that reads the token's step one back where a flag of the
            // token says so: it names no parameter, and the edge is that of the group.

            if p < b.inputs.len() && check_is_constant(&b.inputs[p].group, -3) && count.is_none() {
                n.back.edge = w.edge;
                p += 1;
                continue;
            }
            // A pinned port reads the chain, whole, through a window or but for the token's own
            // step; the steps of it that end a block; or the token's group with it. A range that
            // picks some of its steps says nothing of the other edges.

            let (pinned, each) = (k.inputs[p].pin.is_some(), w.pick.is_each());
            match (w.lo, w.hi, count) {
                (0, _, _) if pinned => n.chain = w.edge,
                (1, None, None) if pinned => n.chain = w.edge,
                (0, None, _) if each => n.chain = w.edge,
                _ if !each => {},
                (1, None, Some(c)) => n.past = EdgeCount { edge: w.edge, count: c },
                (1, Some(2), Some(c)) => n.back = EdgeCount { edge: w.edge, count: c },
                (1, Some(2), None) => n.load = w.edge,
                _ => {},
            }
        }
        p += 1;
    }
    n
}

/// The number of a count parameter that no key uses: no plan has so many parameters, so it is none
/// of them.
pub const UNUSED: u64 = u64::MAX;

/// The parameter that counts the entries of the first entry fact about outputs kept in place (group
/// -4).
#[allow(clippy::len_zero, reason = "Verus specifies Vec::len, not is_empty")]
fn kept_count(d: &DeploymentData, steps: &mut u64) -> (r: u64) {
    let mut q: usize = 0;
    while q < d.plans.len()
        decreases d.plans@.len() - q,
    {
        let es = &d.plans[q].entry;
        count(steps, es.len() as u64);
        let mut x: usize = 0;
        while x < es.len()
            invariant
                x <= es@.len(),
            decreases es@.len() - x,
        {
            if let AssertData::Stores { view, target } = &es[x] {
                if check_is_constant(&target.group, -4) && view.bounds.len() > 0
                    && view.bounds[0].terms.len() > 0 {
                    if let VarData::Param(p) = &view.bounds[0].terms[0].1 {
                        return p.0;
                    }
                }
            }
            x += 1;
        }
        q += 1;
    }
    UNUSED
}

/// The parameters and edges the plans use.
fn find_parts(d: &DeploymentData, ns: &NodesData, steps: &mut u64) -> (n: KeyParts) {
    let mut n = KeyParts {
        token_count_param: UNUSED,
        picks: UNUSED,
        load: 0,
        chain: 0,
        back: EdgeCount { edge: 0, count: UNUSED },
        past: EdgeCount { edge: 0, count: UNUSED },
        feed: 0,
        prev: kept_count(d, steps),
        value: 0,
        per_gpu_counts: (UNUSED, 0),
    };
    let mut q: usize = 0;
    while q < d.plans.len()
        decreases d.plans@.len() - q,
    {
        let units = &d.plans[q].units;
        let mut u: usize = 0;
        while u < units.len()
            invariant
                u <= units@.len(),
            decreases units@.len() - u,
        {
            count(steps, 1);
            let c = units[u].contract.0;
            if c < d.contracts.len() as u64 {
                n = unit_parts(ns, &d.contracts[c as usize], &units[u].binding, n, steps);
            }
            u += 1;
        }
        q += 1;
    }
    n
}

// ---------------------------------------------------------------- One plan
/// Why the rule refuses a plan, beside `key_forms`' phrases.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const NO_CONTRACT: &'static str = "a unit names a contract that is not listed";

/// See `NO_CONTRACT`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const TWICE: &'static str = "two units of a plan compute one node";

/// See `NO_CONTRACT`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const UNKNOWN_NODE: &'static str = "a unit computes a node the derived graph does not have";

/// See `NO_CONTRACT`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const ROWS_LIVE: &'static str =
    "a unit names rows from a number on that a record of the plan need not have";

fn refuse(cause: &'static str, q: usize, u: usize, port: Option<usize>) -> (r: Refusal) {
    let mut site = Site {
        plan: Some(q as u64),
        unit: Some(UnitIx(u as u64)),
        contract: None,
        buffer: None,
        port: None,
        node: None,
    };
    if let Some(p) = port {
        site.port = Some(p as u64);
    }
    Refusal::Failed { rule: Rule::KeyForms, cause, site, values: Vec::new() }
}

/// The unit's contract and binding are the data's.
proof fn lemma_unit(d: DeploymentData, q: int, u: int)
    requires
        0 <= q < d.plans@.len(),
        0 <= u < d.plans@[q].units@.len(),
        d.plans@[q].units@[u].contract.0 < d.contracts@.len(),
    ensures
        d.den().plans.len() == d.plans@.len(),
        d.den().plans[q].units.len() == d.plans@[q].units@.len(),
        contract_of(d.den(), q as nat, u)
            == d.contracts@[d.plans@[q].units@[u].contract.0 as int].den(),
        plan_unit(d.den(), q as nat, u).binding == d.plans@[q].units@[u].binding.den(),
{
    reveal(PlanData::den);
    let x = d.plans@[q].units@[u];
    assert(d.den().plans[q] == d.plans@[q].den());
    assert(d.den().plans[q].units[u] == x.den());
    assert(x.den().contract == ContractId(x.contract.0 as nat));
}

/// The number of plans, and of units in each.
proof fn lemma_plan(d: DeploymentData, q: int)
    requires
        0 <= q < d.plans@.len(),
    ensures
        d.den().plans.len() == d.plans@.len(),
        d.den().plans[q].units.len() == d.plans@[q].units@.len(),
{
    reveal(PlanData::den);
    assert(d.den().plans[q] == d.plans@[q].den());
}

/// The keys of every unit of plan `q`.
fn check_plan_keys(
    d: &DeploymentData,
    ns: &NodesData,
    n: &KeyParts,
    q: usize,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        q < d.plans@.len(),
        ns.den() == optimized_graph(d.den()).nodes,
    ensures
        r is Ok ==> plan_keys_ok(d.den(), *n, q as nat) && forall|u: int|
            0 <= u < d.plans@[q as int].units@.len() ==> (
            #[trigger] d.plans@[q as int].units@[u]).contract.0 < d.contracts@.len(),
{
    let units = &d.plans[q].units;
    let ghost dd = d.den();
    proof {
        lemma_plan(*d, q as int);
    }
    assert(dd.plans[q as int].frame == d.plans@[q as int].frame.den()) by {
        reveal(PlanData::den);
        assert(dd.plans[q as int] == d.plans@[q as int].den());
    }
    let mut u: usize = 0;
    while u < units.len()
        invariant
            u <= units@.len(),
            q < d.plans@.len(),
            *units == d.plans@[q as int].units,
            dd == d.den(),
            ns.den() == optimized_graph(dd).nodes,
            forall|x: int|
                0 <= x < u ==> (#[trigger] d.plans@[q as int].units@[x]).contract.0
                    < d.contracts@.len(),
            dd.plans[q as int].frame == d.plans@[q as int].frame.den(),
            forall|x: int|
                0 <= x < u ==> unit_keys_ok(
                    optimized_graph(dd).nodes,
                    *n,
                    contract_of(dd, q as nat, x),
                    (#[trigger] plan_unit(dd, q as nat, x)).binding,
                ) && ranges_live(
                    dd.plans[q as int].frame,
                    *n,
                    contract_of(dd, q as nat, x),
                    plan_unit(dd, q as nat, x).binding,
                ),
        decreases units@.len() - u,
    {
        let c = units[u].contract.0;
        if c >= d.contracts.len() as u64 {
            return Err(refuse(NO_CONTRACT, q, u, None));
        }
        match check_unit_keys(ns, n, &d.contracts[c as usize], &units[u].binding, steps) {
            Ok(()) => {},
            Err((cause, port)) => {
                return Err(refuse(cause, q, u, port));
            },
        }
        if check_ranges_live(
            &d.plans[q].frame,
            n,
            &d.contracts[c as usize],
            &units[u].binding,
        ).is_none() {
            return Err(refuse(ROWS_LIVE, q, u, None));
        }
        proof {
            lemma_unit(*d, q as int, u as int);
        }
        u += 1;
    }
    proof {
        reveal(plan_keys_ok);
    }
    Ok(())
}

/// The derived graph's nodes as one list: where each base's begin, and how many there are.
struct NodeList<'a> {
    ns: &'a NodesData,
    starts: Vec<usize>,
    len: usize,
}

fn list_nodes(ns: &NodesData) -> (r: Option<NodeList<'_>>)
    ensures
        r matches Some(x) ==> x.ns == ns && x.starts@.len() == ns.expansions@.len(),
{
    let mut starts: Vec<usize> = Vec::new();
    let mut at: usize = 0;
    let mut b: usize = 0;
    while b < ns.expansions.len()
        invariant
            b <= ns.expansions@.len(),
            starts@.len() == b,
        decreases ns.expansions@.len() - b,
    {
        starts.push(at);
        let more = ns.expansions[b].subs.kept_len();
        if more > (usize::MAX - at) as u64 {
            return None;
        }
        at += more as usize;
        b += 1;
    }
    Some(NodeList { ns, starts, len: at })
}

/// A node's place in that list: behind those of its base that stand before it.
spec fn place(all: NodeList<'_>, n: GraphNodeId) -> int {
    all.starts@[n.base as int] + all.ns.expansions@[n.base as int].subs.before(n.sub as int)
}

/// `who` lists at each place the units before `u` of plan `q` that compute the node there.
spec fn listed_to(
    d: Deployment,
    q: nat,
    u: int,
    all: NodeList<'_>,
    who: NestedLists<usize>,
) -> bool {
    forall|x: int, i: int|
        0 <= x < u && 0 <= i < plan_unit(d, q, x).binding.body_nodes.len() ==> listed_at(
            all,
            who,
            #[trigger] computed(d, q, x, i),
            x,
        )
}

/// Unit `x` is in the list at the place of node `n`.
spec fn listed_at(all: NodeList<'_>, who: NestedLists<usize>, n: GraphNodeId, x: int) -> bool {
    n.base < all.starts@.len() && 0 <= place(all, n) < who@.len() && who@[place(all, n)].contains(
        x as usize,
    )
}

/// Every unit of plan `q` before `u` that computes node `n` has other rows of it than unit `u`.
#[verifier::opaque]
spec fn node_apart(d: Deployment, q: nat, u: int, n: GraphNodeId) -> bool {
    forall|x: int, y: int|
        0 <= x < u && 0 <= y < plan_unit(d, q, x).binding.body_nodes.len() && #[trigger] computed(
            d,
            q,
            x,
            y,
        ) == n ==> units_apart(d, q, x, u)
}

/// A list that has every unit before `u` that computes node `n`, and whose units have other rows
/// than unit `u`, shows `node_apart`.
proof fn lemma_listed_apart(d: Deployment, at: (nat, usize), n: GraphNodeId, who: Seq<usize>)
    requires
        forall|x: int, y: int|
            0 <= x < at.1 && 0 <= y < plan_unit(d, at.0, x).binding.body_nodes.len()
                && #[trigger] computed(d, at.0, x, y) == n ==> who.contains(x as usize),
        forall|j: int|
            0 <= j < who.len() ==> units_apart(d, at.0, (#[trigger] who[j]) as int, at.1 as int),
    ensures
        node_apart(d, at.0, at.1 as int, n),
{
    reveal(node_apart);
    assert forall|x: int, y: int|
        0 <= x < at.1 && 0 <= y < plan_unit(d, at.0, x).binding.body_nodes.len()
            && #[trigger] computed(d, at.0, x, y) == n implies units_apart(
        d,
        at.0,
        x,
        at.1 as int,
    ) by {
        let j = choose|j: int| 0 <= j < who.len() && who[j] == x as usize;
        assert(who[j] as int == x);
    }
}

/// **Every unit before `at.1` that computes node `n` has other rows of it than unit `at.1`.** `who`
/// has all of them; a unit in it that is not before `at.1` is refused, so a unit that computes `n`
/// twice is too.
fn others_apart(
    d: &DeploymentData,
    at: (usize, usize),
    n: Ghost<GraphNodeId>,
    who: &[usize],
    steps: &mut u64,
) -> (r: bool)
    requires
        at.0 < d.plans@.len(),
        at.1 < d.plans@[at.0 as int].units@.len(),
        forall|u: int|
            0 <= u < d.plans@[at.0 as int].units@.len() ==> (
            #[trigger] d.plans@[at.0 as int].units@[u]).contract.0 < d.contracts@.len(),
        forall|x: int, y: int|
            0 <= x < at.1 && 0 <= y < plan_unit(d.den(), at.0 as nat, x).binding.body_nodes.len()
                && #[trigger] computed(d.den(), at.0 as nat, x, y) == n@ ==> who@.contains(
                x as usize,
            ),
    ensures
        r ==> node_apart(d.den(), at.0 as nat, at.1 as int, n@),
{
    let (q, u) = at;
    let p = &d.plans[q];
    let ghost dd = d.den();
    let mine = &p.units[u];
    // Every unit names a contract, as the caller has it, and the number of contracts is one that a
    // `usize` holds.
    let contracts = d.contracts.len();
    let mut i: usize = 0;
    while i < who.len()
        invariant
            i <= who@.len() && contracts == d.contracts@.len(),
            u < p.units@.len() && q < d.plans@.len(),
            *p == d.plans@[q as int] && *mine == p.units@[u as int] && dd == d.den(),
            forall|y: int|
                0 <= y < p.units@.len() ==> (#[trigger] d.plans@[q as int].units@[y]).contract.0
                    < d.contracts@.len(),
            forall|j: int|
                0 <= j < i ==> units_apart(dd, q as nat, (#[trigger] who@[j]) as int, u as int),
        decreases who@.len() - i,
    {
        count(steps, 1);
        let x = who[i];
        if x >= u {
            return false;
        }
        let other = &p.units[x];
        assert(d.plans@[q as int].units@[x as int].contract.0 < contracts
            && d.plans@[q as int].units@[u as int].contract.0 < contracts);
        let (k1, k2) = (
            &d.contracts[other.contract.0 as usize],
            &d.contracts[mine.contract.0 as usize],
        );
        if !check_shard_ranges_apart(&p.frame, (k1, &other.binding), (k2, &mine.binding)) {
            return false;
        }
        proof {
            lemma_unit(*d, q as int, x as int);
            lemma_unit(*d, q as int, u as int);
            assert(dd.plans[q as int].frame == p.frame.den()) by {
                reveal(PlanData::den);
                assert(dd.plans[q as int] == d.plans@[q as int].den());
            }
            assert(units_apart(dd, q as nat, x as int, u as int));
        }
        i += 1;
    }
    proof {
        lemma_listed_apart(dd, (q as nat, u), n@, who@);
    }
    true
}

/// Puts unit `u` in the list of each node that it computes; refused where a unit in the list has
/// rows of the node that do not lie apart.
fn list_unit(
    d: &DeploymentData,
    at: (usize, usize),
    all: &NodeList<'_>,
    who: &mut NestedLists<usize>,
    steps: &mut u64,
) -> (r: Result<(), &'static str>)
    requires
        at.0 < d.plans@.len(),
        at.1 < d.plans@[at.0 as int].units@.len(),
        forall|u: int|
            0 <= u < d.plans@[at.0 as int].units@.len() ==> (
            #[trigger] d.plans@[at.0 as int].units@[u]).contract.0 < d.contracts@.len(),
        listed_to(d.den(), at.0 as nat, at.1 as int, *all, *old(who)),
        all.starts@.len() == all.ns.expansions@.len(),
    ensures
        final(who)@.len() == old(who)@.len(),
        r is Ok ==> listed_to(d.den(), at.0 as nat, at.1 + 1, *all, *final(who)) && forall|
            x: int,
            i1: int,
            i2: int,
        |
            #![trigger computed(d.den(), at.0 as nat, x, i1), computed(d.den(), at.0 as nat, at.1 as int, i2)]
            0 <= x < at.1 && 0 <= i1 < plan_unit(d.den(), at.0 as nat, x).binding.body_nodes.len()
                && 0 <= i2 < plan_unit(d.den(), at.0 as nat, at.1 as int).binding.body_nodes.len()
                ==> computed(d.den(), at.0 as nat, x, i1) != computed(
                d.den(),
                at.0 as nat,
                at.1 as int,
                i2,
            ) || units_apart(d.den(), at.0 as nat, x, at.1 as int),
{
    let (q, u) = at;
    let ghost (dd, qn) = (d.den(), q as nat);
    let nodes = &d.plans[q].units[u].binding.body_nodes;
    proof {
        lemma_unit(*d, q as int, u as int);
    }
    let mut i: usize = 0;
    while i < nodes.len()
        invariant
            i <= nodes@.len(),
            dd == d.den(),
            qn == q,
            q < d.plans@.len() && u < d.plans@[q as int].units@.len(),
            *nodes == d.plans@[q as int].units@[u as int].binding.body_nodes,
            forall|x: int|
                0 <= x < d.plans@[q as int].units@.len() ==> (
                #[trigger] d.plans@[q as int].units@[x]).contract.0 < d.contracts@.len(),
            who@.len() == old(who)@.len(),
            plan_unit(dd, qn, u as int).binding.body_nodes == nodes@.map_values(
                |n: NodeIdData| n.den(),
            ),
            listed_to(dd, qn, u as int, *all, *who),
            all.starts@.len() == all.ns.expansions@.len(),
            forall|y: int|
                0 <= y < i ==> listed_at(
                    *all,
                    *who,
                    #[trigger] computed(dd, qn, u as int, y),
                    u as int,
                ),
            forall|y: int|
                0 <= y < i ==> node_apart(
                    dd,
                    qn,
                    u as int,
                    #[trigger] computed(dd, qn, u as int, y),
                ),
        decreases nodes@.len() - i,
    {
        count(steps, 1);
        let n = &nodes[i];
        assert(computed(dd, qn, u as int, i as int) == n.den());
        if n.base.0 >= all.starts.len() as u64 {
            return Err(UNKNOWN_NODE);
        }
        let start = all.starts[n.base.0 as usize];
        let behind = all.ns.expansions[n.base.0 as usize].subs.rank(n.sub);
        if start >= who.lists() || behind >= (who.lists() - start) as u64 {
            return Err(UNKNOWN_NODE);
        }
        let k = start + behind as usize;
        let ghost was = *who;
        if let Some(others) = who.list(k) {
            assert forall|x: int, y: int|
                0 <= x < u && 0 <= y < plan_unit(dd, qn, x).binding.body_nodes.len()
                    && #[trigger] computed(dd, qn, x, y) == n.den() implies others@.contains(
                x as usize,
            ) by {
                assert(listed_at(*all, was, computed(dd, qn, x, y), x));
            }
            if !others_apart(d, (q, u), Ghost(n.den()), others, steps) {
                return Err(TWICE);
            }
        }
        if who.push(k, u).is_err() {
            return Err(UNKNOWN_NODE);
        }
        proof {
            lemma_listed_more(was, *who, k as int, u);
        }
        i += 1;
    }
    proof {
        reveal(node_apart);
    }
    Ok(())
}

/// No two units of plan `q` compute one node for one row.
fn check_once(d: &DeploymentData, q: usize, all: &NodeList<'_>, steps: &mut u64) -> (r: Result<
    (),
    Refusal,
>)
    requires
        all.starts@.len() == all.ns.expansions@.len(),
        q < d.plans@.len(),
        forall|u: int|
            0 <= u < d.plans@[q as int].units@.len() ==> (
            #[trigger] d.plans@[q as int].units@[u]).contract.0 < d.contracts@.len(),
    ensures
        r is Ok ==> nodes_once(d.den(), q as nat),
{
    let ghost (dd, qn) = (d.den(), q as nat);
    proof {
        lemma_plan(*d, q as int);
    }
    let mut who: NestedLists<usize> = NestedLists::with_lists(all.len);
    let nu = d.plans[q].units.len();
    let mut u: usize = 0;
    while u < nu
        invariant
            u <= nu == d.plans@[q as int].units@.len(),
            q < d.plans@.len(),
            dd == d.den(),
            qn == q,
            forall|u: int|
                0 <= u < d.plans@[q as int].units@.len() ==> (
                #[trigger] d.plans@[q as int].units@[u]).contract.0 < d.contracts@.len(),
            listed_to(dd, qn, u as int, *all, who),
            all.starts@.len() == all.ns.expansions@.len(),
            forall|u1: int, u2: int, i1: int, i2: int|
                #![trigger computed(dd, qn, u1, i1), computed(dd, qn, u2, i2)]
                0 <= u1 < u2 < u && 0 <= i1 < plan_unit(dd, qn, u1).binding.body_nodes.len() && 0
                    <= i2 < plan_unit(dd, qn, u2).binding.body_nodes.len() ==> computed(
                    dd,
                    qn,
                    u1,
                    i1,
                ) != computed(dd, qn, u2, i2) || units_apart(dd, qn, u1, u2),
        decreases nu - u,
    {
        if let Err(cause) = list_unit(d, (q, u), all, &mut who, steps) {
            return Err(refuse(cause, q, u, None));
        }
        u += 1;
    }
    proof {
        reveal(nodes_once);
    }
    Ok(())
}

fn both(a: StageUses, b: StageUses) -> (r: StageUses)
    ensures
        forall|w: Use| #[trigger] r.at(w) == (a.at(w) && b.at(w)),
{
    StageUses {
        batch_token: a.batch_token && b.batch_token,
        pick: a.pick && b.pick,
        load: a.load && b.load,
        kept: a.kept && b.kept,
        older: a.older && b.older,
        back: a.back && b.back,
        past: a.past && b.past,
        feed: a.feed && b.feed,
        value: a.value && b.value,
    }
}

/// The uses that stage `s` serves in plan `q`.
fn stage_uses(
    d: &DeploymentData,
    tables: (&NodesData, &[bool]),
    at: (usize, usize),
    t: Ghost<LensData>,
    steps: &mut u64,
) -> (r: StageUses)
    requires
        derive_ok(d.reference_graph.den(), cert_den(d.cert@), *tables.0, t@),
        at.0 < d.plans@.len(),
        at.1 < d.reference_graph.stages@.len(),
        marked(d.reference_graph, at.1 as int, tables.1@),
        forall|u: int|
            0 <= u < d.plans@[at.0 as int].units@.len() ==> (
            #[trigger] d.plans@[at.0 as int].units@[u]).contract.0 < d.contracts@.len(),
    ensures
        forall|w: Use| #[trigger] r.at(w) ==> plan_in_stage(d.den(), at.0 as nat, at.1 as nat, w),
{
    let (ns, mark) = tables;
    let (q, s) = at;
    let ghost dd = d.den();
    let ghost st = optimized_graph(dd).stages[StageId(s as nat)];
    let units = &d.plans[q].units;
    proof {
        lemma_plan(*d, q as int);
    }
    let mut r = StageUses {
        batch_token: true,
        pick: true,
        load: true,
        kept: true,
        older: true,
        back: true,
        past: true,
        feed: true,
        value: true,
    };
    let mut u: usize = 0;
    while u < units.len()
        invariant
            u <= units@.len(),
            q < d.plans@.len(),
            s < d.reference_graph.stages@.len(),
            *units == d.plans@[q as int].units,
            dd == d.den(),
            st == optimized_graph(dd).stages[StageId(s as nat)],
            derive_ok(d.reference_graph.den(), cert_den(d.cert@), *ns, t@),
            marked(d.reference_graph, s as int, mark@),
            forall|u: int|
                0 <= u < d.plans@[q as int].units@.len() ==> (
                #[trigger] d.plans@[q as int].units@[u]).contract.0 < d.contracts@.len(),
            forall|w: Use, x: int| #[trigger]
                r.at(w) && 0 <= x < u ==> unit_in_stage(
                    st,
                    contract_of(dd, q as nat, x),
                    (#[trigger] plan_unit(dd, q as nat, x)).binding,
                    w,
                ),
        decreases units@.len() - u,
    {
        proof {
            lemma_unit(*d, q as int, u as int);
            assert(d.contracts@.len() == d.contracts.len());
        }
        let one = find_unit_uses_in_stage(
            ns,
            mark,
            (&d.contracts[units[u].contract.0 as usize], &units[u].binding),
            Ghost((*d, t@, s as int)),
            steps,
        );
        r = both(r, one);
        u += 1;
    }
    proof {
        reveal(plan_in_stage);
    }
    r
}

/// The members of one stage, one mark a base (`key_forms::mark_stage_members`).
struct Members {
    mark: Vec<bool>,
}

/// The members of every stage.
fn all_members(d: &DeploymentData, steps: &mut u64) -> (r: Vec<Members>)
    ensures
        r@.len() == d.reference_graph.stages@.len(),
        forall|s: int| 0 <= s < r@.len() ==> marked(d.reference_graph, s, (#[trigger] r@[s]).mark@),
{
    let mut all: Vec<Members> = Vec::new();
    let mut s: usize = 0;
    while s < d.reference_graph.stages.len()
        invariant
            s <= d.reference_graph.stages@.len(),
            all@.len() == s,
            forall|x: int| 0 <= x < s ==> marked(d.reference_graph, x, (#[trigger] all@[x]).mark@),
        decreases d.reference_graph.stages@.len() - s,
    {
        all.push(Members { mark: mark_stage_members(&d.reference_graph, s, steps) });
        s += 1;
    }
    all
}

/// Every stage of plan `q`.
fn plan_stages(
    d: &DeploymentData,
    tables: (&NodesData, &[Members]),
    q: usize,
    t: Ghost<LensData>,
    steps: &mut u64,
) -> (r: PlanStages)
    requires
        derive_ok(d.reference_graph.den(), cert_den(d.cert@), *tables.0, t@),
        q < d.plans@.len(),
        tables.1@.len() == d.reference_graph.stages@.len(),
        forall|s: int|
            0 <= s < tables.1@.len() ==> marked(
                d.reference_graph,
                s,
                (#[trigger] tables.1@[s]).mark@,
            ),
        forall|u: int|
            0 <= u < d.plans@[q as int].units@.len() ==> (
            #[trigger] d.plans@[q as int].units@[u]).contract.0 < d.contracts@.len(),
    ensures
        forall|s: int, w: Use|
            0 <= s < r.stages@.len() && #[trigger] r.stages@[s].at(w) ==> plan_in_stage(
                d.den(),
                q as nat,
                s as nat,
                w,
            ),
{
    let (ns, all) = tables;
    let mut stages: Vec<StageUses> = Vec::new();
    let mut s: usize = 0;
    while s < all.len()
        invariant
            s <= all@.len() == d.reference_graph.stages@.len(),
            stages@.len() == s,
            q < d.plans@.len(),
            derive_ok(d.reference_graph.den(), cert_den(d.cert@), *ns, t@),
            forall|s: int|
                0 <= s < all@.len() ==> marked(d.reference_graph, s, (#[trigger] all@[s]).mark@),
            forall|u: int|
                0 <= u < d.plans@[q as int].units@.len() ==> (
                #[trigger] d.plans@[q as int].units@[u]).contract.0 < d.contracts@.len(),
            forall|x: int, w: Use|
                0 <= x < s && #[trigger] stages@[x].at(w) ==> plan_in_stage(
                    d.den(),
                    q as nat,
                    x as nat,
                    w,
                ),
        decreases all@.len() - s,
    {
        let one = stage_uses(d, (ns, all[s].mark.as_slice()), (q, s), t, steps);
        stages.push(one);
        s += 1;
    }
    PlanStages { stages }
}

/// **Rule `KeyForms`.** `ns` and `t` are the derived graph's tables (`derive_expansions`). Refuses
/// the first unit whose keys are of no known form, with the port at fault if one is, and the second
/// unit that computes a node. One pass over the units for the keys, one for the nodes, and one a
/// stage.
pub fn check_key_forms(d: &DeploymentData, ns: &NodesData, t: &LensData, steps: &mut u64) -> (r:
    Result<KeyForms, Refusal>)
    requires
        derive_ok(d.reference_graph.den(), cert_den(d.cert@), *ns, *t),
    ensures
        r matches Ok(f) ==> key_forms_ok(d.den(), f),
{
    let ghost dd = d.den();
    proof {
        reveal(derive_ok);
    }
    assert(ns.den() == optimized_graph(dd).nodes);
    let parts = find_parts(d, ns, steps);
    let all = all_members(d, steps);
    let Some(listed) = list_nodes(ns) else {
        return Err(refuse(UNKNOWN_NODE, 0, 0, None));
    };
    let mut plans: Vec<PlanStages> = Vec::new();
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            listed.starts@.len() == listed.ns.expansions@.len(),
            q <= d.plans@.len(),
            dd == d.den(),
            ns.den() == optimized_graph(dd).nodes,
            derive_ok(d.reference_graph.den(), cert_den(d.cert@), *ns, *t),
            all@.len() == d.reference_graph.stages@.len(),
            forall|s: int|
                0 <= s < all@.len() ==> marked(d.reference_graph, s, (#[trigger] all@[s]).mark@),
            plans@.len() == q,
            forall|x: nat| x < q ==> #[trigger] plan_keys_ok(dd, parts, x),
            forall|x: nat| x < q ==> #[trigger] nodes_once(dd, x),
            forall|x: int, s: int, w: Use|
                0 <= x < q && 0 <= s < plans@[x].stages@.len()
                    && #[trigger] plans@[x].stages@[s].at(w) ==> plan_in_stage(
                    dd,
                    x as nat,
                    s as nat,
                    w,
                ),
        decreases d.plans@.len() - q,
    {
        check_plan_keys(d, ns, &parts, q, steps)?;
        check_once(d, q, &listed, steps)?;
        let one = plan_stages(d, (ns, all.as_slice()), q, Ghost(*t), steps);
        let ghost (was, last) = (plans@, one);
        plans.push(one);
        assert forall|x: int, s: int, w: Use|
            0 <= x <= q && 0 <= s < plans@[x].stages@.len() && #[trigger] plans@[x].stages@[s].at(
                w,
            ) implies plan_in_stage(dd, x as nat, s as nat, w) by {
            if x < q {
                assert(was[x].stages@[s].at(w));
            } else {
                assert(last.stages@[s].at(w));
            }
        }
        assert(plan_keys_ok(dd, parts, q as nat) && nodes_once(dd, q as nat));
        q += 1;
    }
    let f = KeyForms { parts, plans };
    proof {
        reveal(key_forms_ok);
        assert(dd.plans.len() == d.plans@.len());
        assert(f.plans@.len() == dd.plans.len());
    }
    Ok(f)
}

} // verus!
