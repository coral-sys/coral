//! **The window from which a plan's tables start the read of a group is the graph's**
//! (`window_matches_graph`), checked once for each plan when the session opens.
//!
//! A batch token that reads its whole group starts at a position given by one of its words. The
//! record's block says what that word is (`record_aux_inputs::starts_said`): the first position of
//! a window of a fixed length, or 0. The length comes with the plan's tables (`window_of`), found
//! by the facts of the kernel's contract. The names of the batch token's members follow the graph
//! instead: the window of each input that reads the port. So the two lengths have to be equal.
//! Otherwise a kernel that reads 512 positions back would pass for a graph that reads 1,024.
//!
//! The graph is the rewritten one that runs (`derive_expansions`). It is built only for a plan that
//! has tables of groups.
use coral_runtime_table_checks::staged_facts::record_aux_inputs::GroupTables;
use coral_runtime_table_checks::staged_facts::record_check::InvocationPlaces;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_open_groups::{reads_group, window_of};
use coral_runtime_table_checks::staged_facts::record_open_aux_inputs::compute_window;
use coral_graph_ir::data::PickData;
use coral_plan_ir::data::{BindingData, ContractData, DeploymentData, OperandData};
use coral_plan_units::bind_graph::node_at;
use coral_graph_rewrites::derived::{derive_expansions, NodesData};
use coral_plan_units::key_forms::from_token_word_x;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
#[cfg(verus_keep_ghost)]
use coral_plan_units::static_bindings::lemma_optimized_graph_tables;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::Operand;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::admissible_data;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{GraphNode, GraphNodeId};
use super::words::{WordsFault, WordsRefused};
use vstd::prelude::*;

verus! {

/// The length of a window as the graph's type.
// verus-lint: allow(no-new-open-spec): one cast
pub open spec fn window_nat(w: Option<u32>) -> Option<nat> {
    match w {
        Some(w) => Some(w as nat),
        None => None,
    }
}

/// Each input of a body node that reads port `p` over the reader's whole group has a window that
/// reaches `hi` steps back, in the graph's nodes `ns`.
// verus-lint: allow(no-new-open-spec): the names proof reads one input from it
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn port_window_matches(
    ns: IMap<GraphNodeId, GraphNode>,
    k: ContractData,
    b: BindingData,
    p: int,
    hi: Option<nat>,
) -> bool {
    forall|bi: int, a: int|
        #![trigger k.den().body[bi].args[a]]
        0 <= bi < k.den().body.len() && 0 <= a < k.den().body[bi].args.len()
            && k.den().body[bi].args[a] == Operand::Input(p as nat)
            && ns[b.den().body_nodes[bi]].inputs[a].window.pick is Group
            ==> ns[b.den().body_nodes[bi]].inputs[a].window.hi == hi
}

/// **If port `p` of unit `u` reads a group, its read starts by the graph's window**: every operand
/// that reads the port over the group has the length that the plan's tables give, or no limit if
/// they give none.
#[verifier::opaque]
pub open spec fn window_matches_graph(
    d: DeploymentData,
    q: int,
    po: InvocationPlaces,
    u: int,
    p: int,
) -> bool {
    let (k, b) = (
        d.contracts@[d.plans@[q].units@[u].contract.0 as int],
        d.plans@[q].units@[u].binding,
    );
    reads_group(k, b, p) ==> (po.aux_inputs matches Some(f) ==> (f.groups matches Some(g)
        ==> port_window_matches(
        optimized_graph(d.den()).nodes,
        k,
        b,
        p,
        window_nat(window_of(k, b, p, g)),
    )))
}

/// If it returns `true`, `port_window_matches` holds.
fn check_reads_back(
    ns: &NodesData,
    k: &ContractData,
    b: &BindingData,
    p: usize,
    hi: Option<u32>,
) -> (r: bool)
    ensures
        r ==> port_window_matches(ns.den(), *k, *b, p as int, window_nat(hi)),
{
    proof {
        reveal(ContractData::den);
    }
    if b.body_nodes.len() != k.body.len() {
        return false;
    }
    let mut bi: usize = 0;
    while bi < k.body.len()
        invariant
            bi <= k.body@.len() == b.body_nodes@.len(),
            forall|c: int, a: int|
                #![trigger k.body@[c].args@[a]]
                0 <= c < bi && 0 <= a < k.body@[c].args@.len() && k.body@[c].args@[a].den()
                    == Operand::Input(p as nat)
                    && ns.den()[b.body_nodes@[c].den()].inputs[a].window.pick is Group
                    ==> ns.den()[b.body_nodes@[c].den()].inputs[a].window.hi == window_nat(hi),
        decreases k.body@.len() - bi,
    {
        let args = &k.body[bi].args;
        let Some(node) = node_at(ns, &b.body_nodes[bi]) else {
            return false;
        };
        if node.inputs.len() < args.len() {
            return false;
        }
        let mut a: usize = 0;
        while a < args.len()
            invariant
                bi < k.body@.len() == b.body_nodes@.len() && *args == k.body@[bi as int].args,
                node.den() == ns.den()[b.body_nodes@[bi as int].den()] && a <= args@.len()
                    <= node.inputs@.len(),
                forall|c: int|
                    0 <= c < a && (#[trigger] args@[c]).den() == Operand::Input(p as nat)
                        && ns.den()[b.body_nodes@[bi as int].den()].inputs[c].window.pick is Group
                        ==> ns.den()[b.body_nodes@[bi as int].den()].inputs[c].window.hi
                        == window_nat(hi),
            decreases args@.len() - a,
        {
            let input = &node.inputs[a];
            let same = match (input.hi, hi) {
                (Some(x), Some(y)) => x == y as u64,
                (None, None) => true,
                _ => false,
            };
            let of_port = match &args[a] {
                OperandData::Input(x) => *x == p as u64,
                _ => false,
            };
            if of_port && matches!(input.pick, PickData::Group) && !same {
                return false;
            }
            assert(node.den().inputs[a as int] == node.inputs@[a as int].den());
            a += 1;
        }
        bi += 1;
    }
    proof {
        assert(k.den().body.len() == k.body@.len());
        assert forall|c: int, a: int|
            #![trigger k.den().body[c].args[a]]
            0 <= c < k.den().body.len() && 0 <= a < k.den().body[c].args.len()
                && k.den().body[c].args[a] == Operand::Input(p as nat)
                && ns.den()[b.den().body_nodes[c]].inputs[a].window.pick is Group implies ns.den()[b.den().body_nodes[c]].inputs[a].window.hi
            == window_nat(hi) by {
            assert(k.den().body[c] == k.body@[c].den());
            assert(k.den().body[c].args[a] == k.body@[c].args@[a].den());
            assert(b.den().body_nodes[c] == b.body_nodes@[c].den());
        }
    }
    true
}

/// `window_matches_graph` of every port of unit `u`.
fn check_unit_windows(
    d: &DeploymentData,
    q: usize,
    u: usize,
    po: &InvocationPlaces,
    g: &GroupTables,
    ns: &NodesData,
) -> (r: Result<(), WordsFault>)
    requires
        input_bounds_ok(*d) && q < d.plans@.len() && u < d.plans@[q as int].units@.len(),
        ns.den() == optimized_graph(d.den()).nodes && (po.aux_inputs matches Some(f) && f.groups
            == Some(*g)),
    ensures
        r is Ok ==> forall|p: int|
            0 <= p < d.plans@[q as int].units@[u as int].binding.inputs@.len()
                ==> #[trigger] window_matches_graph(*d, q as int, *po, u as int, p),
{
    proof {
        lemma_bounds_unit(*d, q as int, u as int);
    }
    let unit = &d.plans[q].units[u];
    // The number of contracts is a machine word and bounds the contract's index, so the cast does
    // not change it.
    let n = d.contracts.len();
    assert(unit.contract.0 < n);
    let k = &d.contracts[unit.contract.0 as usize];
    let b = &unit.binding;
    if b.inputs.len() != k.inputs.len() {
        return Err(WordsFault::Ports);
    }
    let mut p: usize = 0;
    while p < b.inputs.len()
        invariant
            q < d.plans@.len() && u < d.plans@[q as int].units@.len() && *unit
                == d.plans@[q as int].units@[u as int],
            unit.contract.0 < d.contracts@.len() && *k == d.contracts@[unit.contract.0 as int] && *b
                == unit.binding && b.inputs@.len() == k.inputs@.len() && p <= b.inputs@.len(),
            ns.den() == optimized_graph(d.den()).nodes && (po.aux_inputs matches Some(f) && f.groups
                == Some(*g)),
            forall|x: int|
                0 <= x < p ==> #[trigger] window_matches_graph(*d, q as int, *po, u as int, x),
        decreases b.inputs@.len() - p,
    {
        let index = &b.inputs[p].index;
        if k.inputs[p].pin.is_some() && k.inputs[p].members.words.len() == 2 && from_token_word_x(
            index,
        ) {
            assert(index.den().words.len() == index.words@.len());
            let hi = compute_window(k, b, p, g);
            if !check_reads_back(ns, k, b, p, hi) {
                return Err(WordsFault::Window);
            }
        }
        assert(window_matches_graph(*d, q as int, *po, u as int, p as int)) by {
            reveal(window_matches_graph);
        }
        p += 1;
    }
    Ok(())
}

/// **`window_matches_graph` of every port of plan `q`**, whose tables are at `po`. `Err`: the first
/// unit with a port whose window differs from the graph's.
pub(super) fn check_windows(d: &DeploymentData, q: usize, po: &InvocationPlaces) -> (r: Result<
    (),
    WordsRefused,
>)
    requires
        input_bounds_ok(*d) && q < d.plans@.len(),
        admissible_data(d.den().reference_graph, d.den().cert),
    ensures
        r is Ok ==> forall|u: int, p: int|
            0 <= u < d.plans@[q as int].units@.len() && 0 <= p
                < d.plans@[q as int].units@[u].binding.inputs@.len()
                ==> #[trigger] window_matches_graph(*d, q as int, *po, u, p),
{
    let groups = match &po.aux_inputs {
        Some(f) => f.groups,
        None => None,
    };
    let Some(g) = groups else {
        proof {
            reveal(window_matches_graph);
        }
        return Ok(());
    };
    let (ns, _lens) = match derive_expansions(&d.reference_graph, &d.cert, &mut 0) {
        Ok(x) => x,
        Err(_) => return Err(WordsRefused { unit: 0, why: WordsFault::Window }),
    };
    proof {
        lemma_optimized_graph_tables(*d, ns, _lens);
    }
    let mut u: usize = 0;
    while u < d.plans[q].units.len()
        invariant
            input_bounds_ok(*d) && q < d.plans@.len() && u <= d.plans@[q as int].units@.len(),
            ns.den() == optimized_graph(d.den()).nodes && (po.aux_inputs matches Some(f) && f.groups
                == Some(g)),
            forall|v: int, p: int|
                0 <= v < u && 0 <= p < d.plans@[q as int].units@[v].binding.inputs@.len()
                    ==> #[trigger] window_matches_graph(*d, q as int, *po, v, p),
        decreases d.plans@[q as int].units@.len() - u,
    {
        if let Err(why) = check_unit_windows(d, q, u, po, &g, &ns) {
            return Err(WordsRefused { unit: u, why });
        }
        proof {
            assert(forall|p: int|
                0 <= p < d.plans@[q as int].units@[u as int].binding.inputs@.len()
                    ==> #[trigger] window_matches_graph(*d, q as int, *po, u as int, p));
            assert forall|v: int, p: int|
                0 <= v <= u && 0 <= p
                    < d.plans@[q as int].units@[v].binding.inputs@.len() implies #[trigger] window_matches_graph(
            *d, q as int, *po, v, p) by {
                if v == u {
                    assert(window_matches_graph(*d, q as int, *po, u as int, p));
                }
            }
        }
        u += 1;
    }
    Ok(())
}

} // verus!
