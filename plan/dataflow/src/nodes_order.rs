//! Rule::ReachingDefs, producers first: the executable check of `ports_ordered`
//! (`reach_values_entry`). For every input port, either no unit at or after the reader has the
//! port's node among its body nodes (`port_nodes_before`), or the port reads an entry fact verbatim
//! through guards and a key that load no word (`port_entry`: a carried state, read from the step
//! before while a later unit computes the same node anew), or the port picks an entry of an entry
//! fact by a word that its own guards keep inside the fact's box (`port_picked`: the output of the
//! step before, read from the kept table that a later unit writes anew), or the port is derived
//! from an entry fact (`port_from_entry`: a state in a slot, whose words, those of its name too,
//! the entry fact reads in the inbox and the port on the device; the row of the plan's hints says
//! how, and the source check's own piece check decides it), or the port never has a member
//! (`port_empty`: its member count, a term over the parameters alone, is at most 0 at every
//! argument in the plan's ranges, such as the block of the round before in a request's first
//! round). `lemma_prod_ok_entry` turns the result into `prod_ok`, which the value check (`values`)
//! needs.
#![allow(clippy::len_zero, reason = "Verus specifies Vec::len, not is_empty")]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_collections::nested_lists::NestedLists;
use coral_graph_ir::data::*;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_graph_rewrites::derived::NodesData;
#[cfg(verus_keep_ghost)]
use crate::fact_spans::spans_ok;
#[cfg(verus_keep_ghost)]
use crate::own_name::links_ready;
#[cfg(verus_keep_ghost)]
use crate::reach_values::*;
use crate::reach_values_entry::*;
use crate::reach_values_order::*;
#[cfg(verus_keep_ghost)]
use crate::values_src::{contracts_named, lemma_entry_src, lemma_unit_den as lemma_unit_data};
#[cfg(verus_keep_ghost)]
use crate::values_index::index_ok;
use crate::values_index::{build_plan_index, PlanIndex};
#[cfg(verus_keep_ghost)]
use crate::values_pieces::entry_piece_found;
use crate::values_pieces::{check_entry_piece, ReadAt};
use coral_plan_ir::facts::{check_is_constant_linear, one_word_is, word_eq};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::{lin_c, one_word, q_lin};
use coral_plan_ir::terms::{affine_below, affine_eq, linear_below, target_eq, var_eq, view_eq};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::each_part::all_answered;
use coral_plan_analysis::shared_answers::SharedAnswers;
use coral_plan_ir::each_part::{CheckExecutor, PerPartCheck};
use coral_plan_ir::refusal::*;
use std::sync::Arc;
use coral_plan_analysis::room::check_scaled_not_negative;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::room::signed;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::lemma_frame_params;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{linear_dims_below, member_count};
use coral_graph_ir::steps::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::ContractId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    eval_affine, eval_linear, lemma_no_pin, no_pin, Affine, Args, Mem, MemAssert,
};
use vstd::prelude::*;

verus! {

/// Refused: a unit's contract index is past the deployment's contracts (values: index, list
/// length).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_NO_CONTRACT: &'static str =
    "a unit names a contract past the deployment's contracts";

/// Refused: a unit's binding names fewer body nodes than its contract has body nodes (values:
/// binding's, contract's).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_SHORT_BODY: &'static str =
    "a unit's binding names fewer body nodes than its contract computes";

/// Refused: a unit's binding names fewer input targets than its contract has input ports (values:
/// binding's, contract's).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_SHORT_INPUTS: &'static str =
    "a unit's binding names fewer input targets than its contract has input ports";

/// Refused: a unit at or after the reader computes the node an input port reads, and the port has
/// none of the other forms of `port_ordered` (values: that unit, its body index). So a kernel that
/// computes a node and reads its value in the same unit is refused, for example a fused KV write
/// and attention.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_NODE_LATER: &'static str =
    "a unit at or after the reader computes the node the input port reads (a kernel that writes and reads the same node in one unit is refused)";

/// Unit `u` of plan `q` names a listed contract, and its binding has a body node per contract body
/// node and a target per contract input port.
spec fn unit_shaped(d: DeploymentData, q: int, u: int) -> bool {
    let x = d.plans@[q].units@[u];
    &&& x.contract.0 < d.contracts@.len()
    &&& d.contracts@[x.contract.0 as int].body@.len() <= x.binding.body_nodes@.len()
    &&& d.contracts@[x.contract.0 as int].inputs@.len() <= x.binding.inputs@.len()
}

/// No unit of plan `q` at or after `u` has node `n` among its contract's body nodes, in the data.
spec fn none_later(d: DeploymentData, q: int, u: int, n: NodeIdData) -> bool {
    forall|u2: int, bi: int|
        u <= u2 < d.plans@[q].units@.len() && 0 <= bi
            < d.contracts@[d.plans@[q].units@[u2].contract.0 as int].body@.len()
            ==> #[trigger] d.plans@[q].units@[u2].binding.body_nodes@[bi].den() != n.den()
}

#[allow(clippy::vec_init_then_push, reason = "Verus has no vec! literal; the refusal values are built by push")]
fn refuse(cause: &'static str, site: Site, a: i64, b: i64) -> (r: Refusal) {
    let mut values: Vec<i64> = Vec::new();
    values.push(a);
    values.push(b);
    Refusal::Failed { rule: Rule::ReachingDefs, cause, site, values }
}

fn unit_site(q: usize, u: usize, c: ContractIx, port: Option<u64>) -> (s: Site) {
    Site {
        plan: Some(q as u64),
        unit: Some(UnitIx(u as u64)),
        contract: Some(c),
        buffer: None,
        port,
        node: None,
    }
}

/// Every unit of plan `q` is shaped (`unit_shaped`).
fn check_shapes(d: &DeploymentData, q: usize, steps: &mut u64) -> (r: Result<(), Refusal>)
    requires
        q < d.plans@.len(),
    ensures
        r is Ok ==> forall|u: int|
            0 <= u < d.plans@[q as int].units@.len() ==> #[trigger] unit_shaped(*d, q as int, u),
{
    let p = &d.plans[q];
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            q < d.plans@.len(),
            *p == d.plans@[q as int],
            u <= p.units@.len(),
            forall|u2: int| 0 <= u2 < u ==> #[trigger] unit_shaped(*d, q as int, u2),
        decreases p.units@.len() - u,
    {
        count(steps, 1);
        let x = &p.units[u];
        let site = unit_site(q, u, x.contract, None);
        if x.contract.0 >= d.contracts.len() as u64 {
            return Err(
                refuse(CAUSE_NO_CONTRACT, site, x.contract.0 as i64, d.contracts.len() as i64),
            );
        }
        let k = &d.contracts[x.contract.0 as usize];
        if x.binding.body_nodes.len() < k.body.len() {
            return Err(
                refuse(
                    CAUSE_SHORT_BODY,
                    site,
                    x.binding.body_nodes.len() as i64,
                    k.body.len() as i64,
                ),
            );
        }
        if x.binding.inputs.len() < k.inputs.len() {
            return Err(
                refuse(
                    CAUSE_SHORT_INPUTS,
                    site,
                    x.binding.inputs.len() as i64,
                    k.inputs.len() as i64,
                ),
            );
        }
        u += 1;
    }
    Ok(())
}

/// The body nodes of one plan's units: each with its unit and its place there, in unit order, in
/// the row of its base number (over the count of rows).
struct MadeNodes {
    rows: NestedLists<(NodeIdData, usize, usize)>,
}

impl MadeNodes {
    /// The row of node `n`.
    spec fn row_of(self, n: NodeIdData) -> int {
        n.base.0 as int % self.rows@.len() as int
    }

    /// Place `k` of that row.
    spec fn at(self, n: NodeIdData, k: int) -> (NodeIdData, usize, usize) {
        self.rows@[self.row_of(n)][k]
    }

    /// Node `n` stands on its row as one of unit `v`.
    spec fn has(self, n: NodeIdData, v: int) -> bool {
        exists|k: int|
            0 <= k < self.rows@[self.row_of(n)].len() && (#[trigger] self.at(n, k)).0 == n
                && self.at(n, k).1 == v
    }
}

/// `m` has the first `b` body nodes of unit `u` of plan `q`, and all of the units before.
#[verifier::opaque]
spec fn made_upto(d: DeploymentData, q: int, m: MadeNodes, u: int, b: int) -> bool {
    m.rows@.len() > 0 && forall|v: int, bi: int|
        0 <= v <= u && 0 <= bi < body_len(d, q, v) && (v == u ==> bi < b) ==> m.has(
            #[trigger] body_node(d, q, v, bi),
            v,
        )
}

/// Body node `bi` of unit `v` of plan `q`.
spec fn body_node(d: DeploymentData, q: int, v: int, bi: int) -> NodeIdData {
    d.plans@[q].units@[v].binding.body_nodes@[bi]
}

/// How many body nodes unit `v` of plan `q` has: its contract's. None behind the last unit.
spec fn body_len(d: DeploymentData, q: int, v: int) -> int {
    if v < d.plans@[q].units@.len() {
        d.contracts@[d.plans@[q].units@[v].contract.0 as int].body@.len() as int
    } else {
        0
    }
}

/// The row is there.
proof fn lemma_row_there(m: MadeNodes, n: NodeIdData)
    requires
        m.rows@.len() > 0,
    ensures
        0 <= m.row_of(n) < m.rows@.len(),
{
    vstd::arithmetic::div_mod::lemma_mod_bound(n.base.0 as int, m.rows@.len() as int);
}

/// The next body node put on its row.
proof fn lemma_one_more_made(
    d: DeploymentData,
    q: int,
    (before, after): (MadeNodes, MadeNodes),
    (u, b): (usize, usize),
)
    requires
        made_upto(d, q, before, u as int, b as int),
        after.rows@ == before.rows@.update(
            before.row_of(body_node(d, q, u as int, b as int)),
            before.rows@[before.row_of(body_node(d, q, u as int, b as int))].push(
                (body_node(d, q, u as int, b as int), u, b),
            ),
        ),
    ensures
        made_upto(d, q, after, u as int, b as int + 1),
{
    reveal(made_upto);
    let y = body_node(d, q, u as int, b as int);
    lemma_row_there(before, y);
    assert forall|v: int, bi: int|
        0 <= v <= u && 0 <= bi < body_len(d, q, v) && (v == u ==> bi < b + 1) implies after.has(
        #[trigger] body_node(d, q, v, bi),
        v,
    ) by {
        let n = body_node(d, q, v, bi);
        lemma_row_there(before, n);
        assert(after.row_of(n) == before.row_of(n));
        if v == u && bi == b {
            let k = before.rows@[before.row_of(y)].len() as int;
            assert(after.at(n, k).0 == n && after.at(n, k).1 == v);
        } else {
            assert(before.has(n, v));
            let k = choose|k: int|
                0 <= k < before.rows@[before.row_of(n)].len() && (#[trigger] before.at(n, k)).0 == n
                    && before.at(n, k).1 == v;
            assert(after.at(n, k) == before.at(n, k));
        }
    }
}

/// A unit whose body nodes are all listed: the next begins.
proof fn lemma_unit_made(d: DeploymentData, q: int, m: MadeNodes, u: int)
    requires
        made_upto(d, q, m, u, body_len(d, q, u)),
    ensures
        made_upto(d, q, m, u + 1, 0),
{
    reveal(made_upto);
}

/// Lists the body nodes of plan `q`'s units.
fn list_made(d: &DeploymentData, q: usize, steps: &mut u64) -> (m: MadeNodes)
    requires
        q < d.plans@.len(),
        forall|v: int|
            0 <= v < d.plans@[q as int].units@.len() ==> #[trigger] unit_shaped(*d, q as int, v),
    ensures
        made_upto(*d, q as int, m, d.plans@[q as int].units@.len() as int, 0),
{
    let p = &d.plans[q];
    let nc = d.contracts.len();
    let len = if p.units.is_empty() {
        1
    } else {
        p.units.len()
    };
    let mut m = MadeNodes { rows: NestedLists::with_lists(len) };
    let mut v: usize = 0;
    proof {
        reveal(made_upto);
    }
    while v < p.units.len()
        invariant
            q < d.plans@.len() && *p == d.plans@[q as int] && v <= p.units@.len(),
            nc == d.contracts@.len() && len > 0 && m.rows@.len() == len,
            forall|v: int| 0 <= v < p.units@.len() ==> #[trigger] unit_shaped(*d, q as int, v),
            made_upto(*d, q as int, m, v as int, 0),
        decreases p.units@.len() - v,
    {
        let x = &p.units[v];
        assert(unit_shaped(*d, q as int, v as int));
        assert((x.contract.0 as int) < nc);
        let nb = d.contracts[x.contract.0 as usize].body.len();
        count(steps, nb as u64);
        let mut bi: usize = 0;
        while bi < nb
            invariant
                q < d.plans@.len() && *p == d.plans@[q as int] && v < p.units@.len(),
                *x == p.units@[v as int] && nb == body_len(*d, q as int, v as int),
                nb <= x.binding.body_nodes@.len() && bi <= nb,
                len > 0 && m.rows@.len() == len,
                made_upto(*d, q as int, m, v as int, bi as int),
            decreases nb - bi,
        {
            let n = &x.binding.body_nodes[bi];
            let ghost before = m;
            proof {
                lemma_row_there(before, *n);
            }
            let r = (n.base.0 % len as u64) as usize;
            let pushed = m.rows.push(r, (NodeIdData { base: NodeIx(n.base.0), sub: n.sub }, v, bi));
            proof {
                assert(pushed is Ok);
                lemma_one_more_made(*d, q as int, (before, m), (v, bi));
            }
            bi += 1;
        }
        proof {
            lemma_unit_made(*d, q as int, m, v as int);
        }
        v += 1;
    }
    m
}

/// Where no node of `n`'s row from unit `u` on is `n`, no unit from `u` on computes it.
proof fn lemma_none_on_row(d: DeploymentData, q: int, u: int, n: NodeIdData, m: MadeNodes)
    requires
        0 <= q < d.plans@.len() && 0 <= u,
        made_upto(d, q, m, d.plans@[q].units@.len() as int, 0),
        forall|k: int|
            0 <= k < m.rows@[m.row_of(n)].len() && (#[trigger] m.at(n, k)).1 >= u ==> m.at(
                n,
                k,
            ).0.den() != n.den(),
    ensures
        none_later(d, q, u, n),
{
    reveal(made_upto);
    assert forall|u2: int, bi: int|
        u <= u2 < d.plans@[q].units@.len() && 0 <= bi
            < d.contracts@[d.plans@[q].units@[u2].contract.0 as int].body@.len() implies #[trigger] d.plans@[q].units@[u2].binding.body_nodes@[bi].den()
        != n.den() by {
        let x = body_node(d, q, u2, bi);
        assert(m.has(x, u2));
        if x.den() == n.den() {
            assert(m.row_of(x) == m.row_of(n));
            let k = choose|k: int|
                0 <= k < m.rows@[m.row_of(x)].len() && (#[trigger] m.at(x, k)).0 == x && m.at(
                    x,
                    k,
                ).1 == u2;
            assert(m.at(n, k) == m.at(x, k));
        }
    }
}

/// No unit at or after `u` computes node `n`, or the refusal naming the first that does: port
/// `port` of unit `u` reads it.
fn check_none_later(
    d: &DeploymentData,
    (q, u, port): (usize, usize, u64),
    n: &NodeIdData,
    made: &MadeNodes,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        q < d.plans@.len(),
        u < d.plans@[q as int].units@.len(),
        made_upto(*d, q as int, *made, d.plans@[q as int].units@.len() as int, 0),
    ensures
        r is Ok ==> none_later(*d, q as int, u as int, *n),
{
    proof {
        reveal(made_upto);
        lemma_row_there(*made, *n);
    }
    let len = made.rows.lists();
    let row = match made.rows.list((n.base.0 % len as u64) as usize) {
        Some(row) => row,
        None => &[],
    };
    count(steps, row.len() as u64);
    let mut k: usize = 0;
    while k < row.len()
        invariant
            q < d.plans@.len() && u < d.plans@[q as int].units@.len(),
            k <= row@.len() && row@ == made.rows@[made.row_of(*n)],
            forall|j: int|
                0 <= j < k && (#[trigger] made.at(*n, j)).1 >= u ==> made.at(*n, j).0.den()
                    != n.den(),
        decreases row@.len() - k,
    {
        let (m, v, bi) = &row[k];
        assert(made.at(*n, k as int) == row@[k as int]);
        if *v >= u && m.base.0 == n.base.0 && m.sub == n.sub {
            let rc = d.plans[q].units[u].contract;
            return Err(
                refuse(CAUSE_NODE_LATER, unit_site(q, u, rc, Some(port)), *v as i64, *bi as i64),
            );
        }
        k += 1;
    }
    proof {
        lemma_none_on_row(*d, q as int, u as int, *n, *made);
    }
    Ok(())
}

/// Unit `u` of plan `q` in the deployment is the unit the data lists.
proof fn lemma_unit_den(d: DeploymentData, q: int, u: int)
    requires
        0 <= q < d.plans@.len(),
        0 <= u < d.plans@[q].units@.len(),
    ensures
        d.den().plans[q].units.len() == d.plans@[q].units@.len(),
        plan_unit(d.den(), q as nat, u) == d.plans@[q].units@[u].den(),
{
    reveal(PlanData::den);
}

/// The plan count is the data's.
proof fn lemma_plans_len(d: DeploymentData)
    ensures
        d.den().plans.len() == d.plans@.len(),
{
}

/// Plan `q`'s unit count is the data's.
proof fn lemma_units_len(d: DeploymentData, q: int)
    requires
        0 <= q < d.plans@.len(),
    ensures
        d.den().plans[q].units.len() == d.plans@[q].units@.len(),
{
    reveal(PlanData::den);
}

/// A listed contract's input and body counts are the data's.
proof fn lemma_contract_lens(d: DeploymentData, c: int)
    requires
        0 <= c < d.contracts@.len(),
    ensures
        d.den().contracts[ContractId(c as nat)].inputs.len() == d.contracts@[c].inputs@.len(),
        d.den().contracts[ContractId(c as nat)].body.len() == d.contracts@[c].body@.len(),
{
    reveal(ContractData::den);
}

/// The data fact `none_later` for port `p`'s target is `port_nodes_before` of the deployment.
proof fn lemma_port_nodes_before(d: DeploymentData, q: int, u: int, p: int)
    requires
        0 <= q < d.plans@.len(),
        0 <= u < d.plans@[q].units@.len(),
        forall|v: int| 0 <= v < d.plans@[q].units@.len() ==> #[trigger] unit_shaped(d, q, v),
        0 <= p < d.contracts@[d.plans@[q].units@[u].contract.0 as int].inputs@.len(),
        none_later(d, q, u, d.plans@[q].units@[u].binding.inputs@[p].node),
    ensures
        port_nodes_before(d.den(), q as nat, u, p),
{
    reveal(port_nodes_before);
    let dd = d.den();
    let pl = d.plans@[q];
    lemma_unit_den(d, q, u);
    assert(unit_shaped(d, q, u));
    assert forall|u2: int, bi: int|
        u <= u2 < dd.plans[q].units.len() && 0 <= bi < contract_of(
            dd,
            q as nat,
            u2,
        ).body.len() implies #[trigger] plan_unit(dd, q as nat, u2).binding.body_nodes[bi]
        != plan_unit(dd, q as nat, u).binding.inputs[p].node by {
        let x = pl.units@[u2];
        assert(unit_shaped(d, q, u2));
        lemma_unit_den(d, q, u2);
        lemma_contract_lens(d, x.contract.0 as int);
        assert(x.binding.body_nodes@[bi].den() != pl.units@[u].binding.inputs@[p].node.den());
    }
}

/// The port's guards and its target's key load no word, and its target pins nothing.
fn check_key_without_words(v: &ViewData, t: &TargetData) -> (r: bool)
    ensures
        r ==> (forall|k: int|
            0 <= k < v.guards@.len() ==> (#[trigger] v.guards@[k]).words@.len() == 0)
            && t.pin is None && t.group.words@.len() == 0 && t.index.words@.len() == 0,
{
    if t.pin.is_some() || t.group.words.len() != 0 || t.index.words.len() != 0 {
        return false;
    }
    let mut k: usize = 0;
    while k < v.guards.len()
        invariant
            k <= v.guards@.len(),
            forall|k2: int| 0 <= k2 < k ==> (#[trigger] v.guards@[k2]).words@.len() == 0,
        decreases v.guards@.len() - k,
    {
        if v.guards[k].words.len() != 0 {
            return false;
        }
        k += 1;
    }
    true
}

/// The port's guards and its target's key load no word, and its target pins nothing (data form).
#[verifier::opaque]
spec fn key_plain(d: DeploymentData, q: int, u: int, p: int) -> bool {
    let v = d.contracts@[d.plans@[q].units@[u].contract.0 as int].inputs@[p].view;
    let t = d.plans@[q].units@[u].binding.inputs@[p];
    &&& forall|k: int| 0 <= k < v.guards@.len() ==> (#[trigger] v.guards@[k]).words@.len() == 0
    &&& t.pin is None
    &&& t.group.words@.len() == 0
    &&& t.index.words@.len() == 0
}

/// Entry fact `e` of plan `q` stores input `p` of unit `u`'s read verbatim (data form, up to
/// `den`).
#[verifier::opaque]
spec fn entry_read(d: DeploymentData, q: int, u: int, p: int, e: int) -> bool {
    &&& 0 <= e < d.plans@[q].entry@.len()
    &&& (d.plans@[q].entry@[e] matches AssertData::Stores { view, target } && view.den()
        == d.contracts@[d.plans@[q].units@[u].contract.0 as int].inputs@[p].view.den()
        && target.den() == d.plans@[q].units@[u].binding.inputs@[p].den())
}

/// Input `p` of unit `u` of plan `q` reads an entry fact verbatim, through guards and a key that
/// load no word (`port_entry`): a carried state, read from the step before while a later unit
/// computes the same node anew.
fn check_port_entry(d: &DeploymentData, q: usize, u: usize, p: usize, steps: &mut u64) -> (r: bool)
    requires
        q < d.plans@.len(),
        u < d.plans@[q as int].units@.len(),
        forall|v: int|
            0 <= v < d.plans@[q as int].units@.len() ==> #[trigger] unit_shaped(*d, q as int, v),
        p < d.contracts@[d.plans@[q as int].units@[u as int].contract.0 as int].inputs@.len(),
    ensures
        r ==> port_entry(d.den(), q as nat, u as int, p as int),
{
    proof {
        assert(unit_shaped(*d, q as int, u as int));
    }
    let c0 = d.plans[q].units[u].contract.0;
    let nc = d.contracts.len();
    proof {
        assert((c0 as int) < (nc as int));
    }
    let ci = c0 as usize;
    let (v, t) = (&d.contracts[ci].inputs[p].view, &d.plans[q].units[u].binding.inputs[p]);
    if !check_key_without_words(v, t) {
        return false;
    }
    proof {
        reveal(key_plain);
        assert(key_plain(*d, q as int, u as int, p as int));
    }
    let ne = d.plans[q].entry.len();
    count(steps, ne as u64);
    let mut e: usize = 0;
    while e < ne
        invariant
            e <= ne,
            ne == d.plans@[q as int].entry@.len(),
            q < d.plans@.len(),
            u < d.plans@[q as int].units@.len(),
            ci as int == d.plans@[q as int].units@[u as int].contract.0 as int,
            (ci as int) < d.contracts@.len(),
            p < d.contracts@[ci as int].inputs@.len(),
            p < d.plans@[q as int].units@[u as int].binding.inputs@.len(),
            *v == d.contracts@[ci as int].inputs@[p as int].view,
            *t == d.plans@[q as int].units@[u as int].binding.inputs@[p as int],
            key_plain(*d, q as int, u as int, p as int),
            forall|w: int|
                0 <= w < d.plans@[q as int].units@.len() ==> #[trigger] unit_shaped(
                    *d,
                    q as int,
                    w,
                ),
        decreases ne - e,
    {
        if let AssertData::Stores { view, target } = &d.plans[q].entry[e] {
            if view_eq(view, v) && target_eq(target, t) {
                proof {
                    reveal(entry_read);
                    assert(entry_read(*d, q as int, u as int, p as int, e as int));
                    lemma_port_entry(*d, q as nat, u as int, p as int, e as nat);
                }
                return true;
            }
        }
        e += 1;
    }
    false
}

// ---------------------------------------------------------------- A port that picks an entry of an
// entry fact
/// `a` is `b - 1 - w`.
fn is_below(a: &AffineData, b: &LinearData, w: &WordData) -> (r: bool)
    ensures
        r ==> a.den() == below(b.den(), w.den()),
{
    if a.words.len() != 1 || a.words[0].0 != -1 || !word_eq(&a.words[0].1, w)
        || a.linear.constant as i128 != b.constant as i128 - 1 || a.linear.terms.len()
        != b.terms.len() || !a.linear.stride_terms.is_empty() || !b.stride_terms.is_empty() {
        return false;
    }
    let ghost (da, db) = (a.den(), b.den());
    let mut i: usize = 0;
    while i < b.terms.len()
        invariant
            i <= b.terms@.len(),
            a.linear.terms@.len() == b.terms@.len(),
            da == a.den(),
            db == b.den(),
            forall|x: int| 0 <= x < i ==> #[trigger] da.linear.terms[x] == db.terms[x],
        decreases b.terms@.len() - i,
    {
        let (x, y) = (&a.linear.terms[i], &b.terms[i]);
        assert(da.linear.terms[i as int] == (x.0 as int, x.1.den()) && db.terms[i as int] == (
            y.0 as int,
            y.1.den(),
        ));
        if x.0 != y.0 || !var_eq(&x.1, &y.1) {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(below);
        assert(da.linear.terms =~= db.terms && da.linear.stride_terms =~= db.stride_terms);
        assert(da.words =~= seq![(-1int, w.den())]);
    }
    true
}

/// The term is the coordinate `pt[0]` and no more.
fn is_first_dim(a: &AffineData) -> (r: bool)
    ensures
        r ==> a.den() == (Affine { linear: q_lin(0), words: Seq::empty() }),
{
    if a.linear.constant != 0 || a.linear.terms.len() != 1 || !a.linear.stride_terms.is_empty()
        || !a.words.is_empty() {
        return false;
    }
    let t = &a.linear.terms[0];
    if t.0 != 1 || !var_eq(&t.1, &VarData::Dim(0)) {
        return false;
    }
    proof {
        let d = a.den();
        assert(d.linear.terms[0] == (t.0 as int, t.1.den()));
        assert(d.linear.terms =~= q_lin(0).terms && d.linear.stride_terms =~= q_lin(0).stride_terms
            && d.words =~= Seq::empty());
    }
    true
}

/// The parts of `names_entries` in the data.
proof fn lemma_names_entries(v: ViewData, t: TargetData)
    requires
        v.guards@.len() == 0,
        1 <= v.rank == v.bounds@.len(),
        linear_dims_below(v.bounds@[0].den(), 0),
        forall|x: int|
            1 <= x < v.rank ==> 1 <= (#[trigger] v.bounds@[x]).den().constant && v.bounds@[x].den()
                == lin_c(v.bounds@[x].den().constant),
        t.pin is None,
        t.group.words@.len() == 0,
        linear_dims_below(t.group.linear.den(), 0),
        t.index.den() == (Affine { linear: q_lin(0), words: Seq::empty() }),
    ensures
        names_entries(MemAssert::Stores { view: v.den(), target: t.den() }),
{
    reveal(names_entries);
    reveal(ViewData::den);
    lemma_no_pin();
    let dv = v.den();
    assert forall|x: int| 0 <= x < dv.rank implies #[trigger] dv.bounds[x]
        == v.bounds@[x].den() by {}
}

/// `names_entries`, decided from the data.
fn check_names_entries(v: &ViewData, t: &TargetData) -> (r: bool)
    ensures
        r ==> names_entries(MemAssert::Stores { view: v.den(), target: t.den() }),
{
    if !v.guards.is_empty() || v.rank < 1 || v.bounds.len() as u64 != v.rank || !linear_below(
        &v.bounds[0],
        0,
    ) || t.pin.is_some() || !t.group.words.is_empty() || !linear_below(&t.group.linear, 0)
        || !is_first_dim(&t.index) {
        return false;
    }
    let mut k: usize = 1;
    while k < v.bounds.len()
        invariant
            1 <= k <= v.bounds@.len(),
            forall|x: int|
                1 <= x < k ==> 1 <= (#[trigger] v.bounds@[x]).den().constant && v.bounds@[x].den()
                    == lin_c(v.bounds@[x].den().constant),
        decreases v.bounds@.len() - k,
    {
        let c = v.bounds[k].constant;
        if c < 1 || !check_is_constant_linear(&v.bounds[k], c as i128) {
            return false;
        }
        k += 1;
    }
    proof {
        lemma_names_entries(*v, *t);
    }
    true
}

/// A guard of `gs` is `w >= 0`, and one is `b - 1 - w >= 0`.
fn check_word_kept_inside(gs: &Vec<AffineData>, b: &LinearData, w: &WordData) -> (r: bool)
    ensures
        r ==> affines_den(gs@).contains(one_word(0, 1, w.den())) && affines_den(gs@).contains(
            below(b.den(), w.den()),
        ),
{
    let ghost ds = affines_den(gs@);
    let (mut low, mut high) = (false, false);
    let mut k: usize = 0;
    while k < gs.len()
        invariant
            k <= gs@.len(),
            ds == affines_den(gs@),
            low ==> ds.contains(one_word(0, 1, w.den())),
            high ==> ds.contains(below(b.den(), w.den())),
        decreases gs@.len() - k,
    {
        assert(ds[k as int] == gs@[k as int].den());
        if one_word_is(&gs[k], 0, 1, w) {
            low = true;
        }
        if is_below(&gs[k], b, w) {
            high = true;
        }
        k += 1;
    }
    low && high
}

/// `picks_entry` by the read's own index word, decided from the data.
fn check_picks_entry(fact: (&ViewData, &TargetData), v: &ViewData, t: &TargetData) -> (r: bool)
    requires
        fact.0.bounds@.len() >= 1,
        t.index.words@.len() == 1,
    ensures
        r ==> picks_entry(
            MemAssert::Stores { view: fact.0.den(), target: fact.1.den() },
            v.den(),
            t.den(),
            t.index.words@[0].1.den(),
        ),
{
    let (fv, ft) = fact;
    let w = &t.index.words[0].1;
    if t.node.base.0 != ft.node.base.0 || t.node.sub != ft.node.sub || t.pin.is_some()
        || !one_word_is(&t.index, 0, 1, w) || !affine_below(&t.index, 2) || !check_word_kept_inside(
        &v.guards,
        &fv.bounds[0],
        w,
    ) {
        return false;
    }
    if !affine_eq(&t.group, &ft.group) {
        return false;
    }
    proof {
        reveal(picks_entry);
        reveal(ViewData::den);
        lemma_no_pin();
        assert(fv.den().bounds[0] == fv.bounds@[0].den());
    }
    true
}

/// Input `p` of unit `u` of plan `q` picks an entry of an entry fact (`port_picked`): what the step
/// before left in a kept table, which a later unit writes anew.
fn check_port_picked(d: &DeploymentData, q: usize, u: usize, p: usize, steps: &mut u64) -> (r: bool)
    requires
        q < d.plans@.len(),
        u < d.plans@[q as int].units@.len(),
        forall|v: int|
            0 <= v < d.plans@[q as int].units@.len() ==> #[trigger] unit_shaped(*d, q as int, v),
        p < d.contracts@[d.plans@[q as int].units@[u as int].contract.0 as int].inputs@.len(),
    ensures
        r ==> port_picked(d.den(), q as nat, u as int, p as int),
{
    let x = &d.plans[q].units[u];
    assert(unit_shaped(*d, q as int, u as int));
    let nc = d.contracts.len();
    assert((x.contract.0 as int) < nc);
    let (v, t) = (&d.contracts[x.contract.0 as usize].inputs[p].view, &x.binding.inputs[p]);
    if t.index.words.len() != 1 {
        return false;
    }
    let es = &d.plans[q].entry;
    count(steps, es.len() as u64);
    let mut e: usize = 0;
    while e < es.len()
        invariant
            e <= es@.len(),
            q < d.plans@.len(),
            u < d.plans@[q as int].units@.len(),
            *es == d.plans@[q as int].entry,
            forall|w: int|
                0 <= w < d.plans@[q as int].units@.len() ==> #[trigger] unit_shaped(
                    *d,
                    q as int,
                    w,
                ),
            p < d.contracts@[d.plans@[q as int].units@[u as int].contract.0 as int].inputs@.len(),
            *v
                == d.contracts@[d.plans@[q as int].units@[u as int].contract.0 as int].inputs@[p as int].view,
            *t == d.plans@[q as int].units@[u as int].binding.inputs@[p as int],
            t.index.words@.len() == 1,
        decreases es@.len() - e,
    {
        if let AssertData::Stores { view, target } = &es[e] {
            if !view.bounds.is_empty() && check_names_entries(view, target) && check_picks_entry(
                (view, target),
                v,
                t,
            ) {
                proof {
                    lemma_port_picked(*d, q as nat, u as int, p as int, e as int, (*view, *target));
                }
                return true;
            }
        }
        e += 1;
    }
    false
}

/// An entry fact `rd` of the data that names its entries, picked by the port's index word, gives
/// `port_picked`.
proof fn lemma_port_picked(
    d: DeploymentData,
    q: nat,
    u: int,
    p: int,
    e: int,
    rd: (ViewData, TargetData),
)
    requires
        q < d.plans@.len(),
        0 <= u < d.plans@[q as int].units@.len(),
        forall|v: int|
            0 <= v < d.plans@[q as int].units@.len() ==> #[trigger] unit_shaped(d, q as int, v),
        0 <= p < d.contracts@[d.plans@[q as int].units@[u].contract.0 as int].inputs@.len(),
        0 <= e < d.plans@[q as int].entry@.len(),
        d.plans@[q as int].entry@[e] == (AssertData::Stores { view: rd.0, target: rd.1 }),
        names_entries(MemAssert::Stores { view: rd.0.den(), target: rd.1.den() }),
        picks_entry(
            MemAssert::Stores { view: rd.0.den(), target: rd.1.den() },
            d.contracts@[d.plans@[q as int].units@[u].contract.0 as int].inputs@[p].view.den(),
            d.plans@[q as int].units@[u].binding.inputs@[p].den(),
            d.plans@[q as int].units@[u].binding.inputs@[p].index.words@[0].1.den(),
        ),
    ensures
        port_picked(d.den(), q, u, p),
{
    let dd = d.den();
    let k = d.contracts@[d.plans@[q as int].units@[u].contract.0 as int];
    let b = d.plans@[q as int].units@[u].binding;
    lemma_named(d, q);
    assert(unit_shaped(d, q as int, u));
    lemma_unit_data(d, q, u);
    assert(contract_of(dd, q, u).inputs[p].view == k.inputs@[p].view.den()) by {
        reveal(ContractData::den);
        assert(contract_of(dd, q, u).inputs[p] == k.inputs@[p].den());
    }
    assert(plan_unit(dd, q, u).binding.inputs[p] == b.inputs@[p].den());
    assert(dd.plans[q as int].entry[e] == MemAssert::Stores {
        view: rd.0.den(),
        target: rd.1.den(),
    }) by {
        reveal(AssertData::den);
    }
    reveal(port_picked);
}

/// Shaped units name listed contracts.
proof fn lemma_named(d: DeploymentData, q: nat)
    requires
        q < d.plans@.len(),
        forall|v: int|
            0 <= v < d.plans@[q as int].units@.len() ==> #[trigger] unit_shaped(d, q as int, v),
    ensures
        contracts_named(d, q as int),
{
    reveal(contracts_named);
    assert forall|w: int| 0 <= w < d.plans@[q as int].units@.len() implies (
    #[trigger] d.plans@[q as int].units@[w]).contract.0 < d.contracts@.len() by {
        assert(unit_shaped(d, q as int, w));
    }
}

/// An entry fact equal to the port's read, with guards and a key that load no word, gives
/// `port_entry`.
proof fn lemma_port_entry(d: DeploymentData, q: nat, u: int, p: int, e: nat)
    requires
        q < d.plans@.len(),
        0 <= u < d.plans@[q as int].units@.len(),
        forall|v: int|
            0 <= v < d.plans@[q as int].units@.len() ==> #[trigger] unit_shaped(d, q as int, v),
        0 <= p < d.contracts@[d.plans@[q as int].units@[u].contract.0 as int].inputs@.len(),
        entry_read(d, q as int, u, p, e as int),
        key_plain(d, q as int, u, p),
    ensures
        port_entry(d.den(), q, u, p),
{
    let dd = d.den();
    let k = d.contracts@[d.plans@[q as int].units@[u].contract.0 as int];
    let t = d.plans@[q as int].units@[u].binding.inputs@[p];
    let v = k.inputs@[p].view;
    lemma_named(d, q);
    assert(unit_shaped(d, q as int, u));
    lemma_unit_data(d, q, u);
    assert(e < d.plans@[q as int].entry@.len() && d.plans@[q as int].entry@[e as int].den()
        == MemAssert::Stores { view: v.den(), target: t.den() }) by {
        reveal(entry_read);
        reveal(AssertData::den);
    }
    lemma_entry_src(d, q, e, u, (v, t));
    lemma_entry_key(d, q, u, p);
    reveal(port_entry);
    assert(in_stores(dd, q, u, p) == MemAssert::Stores { view: v.den(), target: t.den() }) by {
        reveal(ContractData::den);
        reveal(in_stores);
        assert(contract_of(dd, q, u).inputs[p] == k.inputs@[p].den());
    }
}

/// `key_plain` in the core's terms.
proof fn lemma_entry_key(d: DeploymentData, q: nat, u: int, p: int)
    requires
        q < d.plans@.len(),
        contracts_named(d, q as int),
        0 <= u < d.plans@[q as int].units@.len(),
        0 <= p < d.contracts@[d.plans@[q as int].units@[u].contract.0 as int].inputs@.len(),
        p < d.plans@[q as int].units@[u].binding.inputs@.len(),
        key_plain(d, q as int, u, p),
    ensures
        forall|g: int|
            0 <= g < contract_of(d.den(), q, u).inputs[p].view.guards.len() ==> (
            #[trigger] contract_of(d.den(), q, u).inputs[p].view.guards[g]).words.len() == 0,
        plan_unit(d.den(), q, u).binding.inputs[p].pin.get() is None,
        plan_unit(d.den(), q, u).binding.inputs[p].group.words.len() == 0,
        plan_unit(d.den(), q, u).binding.inputs[p].index.words.len() == 0,
{
    let dd = d.den();
    let k = d.contracts@[d.plans@[q as int].units@[u].contract.0 as int];
    let v = k.inputs@[p].view;
    lemma_unit_data(d, q, u);
    reveal(key_plain);
    reveal(ContractData::den);
    reveal(ViewData::den);
    lemma_no_pin();
    assert(contract_of(dd, q, u).inputs[p] == k.inputs@[p].den());
    let t = d.plans@[q as int].units@[u].binding.inputs@[p];
    assert(plan_unit(dd, q, u).binding.inputs[p] == t.den());
    assert(t.den().pin == no_pin());
    assert forall|g: int| 0 <= g < contract_of(dd, q, u).inputs[p].view.guards.len() implies (
    #[trigger] contract_of(dd, q, u).inputs[p].view.guards[g]).words.len() == 0 by {
        assert(contract_of(dd, q, u).inputs[p].view.guards[g] == v.guards@[g].den());
    }
}

/// A port with no member in the data: no pin, and a member count that loads no word and is at most
/// 0 at every argument in the frame's ranges (`signed` with `k = -1`).
proof fn lemma_port_empty(d: DeploymentData, q: nat, u: int, p: int)
    requires
        q < d.plans@.len(),
        0 <= u < d.plans@[q as int].units@.len(),
        forall|v: int|
            0 <= v < d.plans@[q as int].units@.len() ==> #[trigger] unit_shaped(d, q as int, v),
        0 <= p < d.contracts@[d.plans@[q as int].units@[u].contract.0 as int].inputs@.len(),
        d.contracts@[d.plans@[q as int].units@[u].contract.0 as int].inputs@[p].pin is None,
        d.contracts@[d.plans@[q as int].units@[u].contract.0 as int].inputs@[p].members.words@.len()
            == 0,
        signed(
            d.plans@[q as int].frame.params@,
            d.contracts@[d.plans@[q as int].units@[u].contract.0 as int].inputs@[p].members.linear.den(),
            -1,
        ),
    ensures
        port_empty(d.den(), q, u, p),
{
    let dd = d.den();
    let k = d.contracts@[d.plans@[q as int].units@[u].contract.0 as int];
    let port = k.inputs@[p];
    let f = d.plans@[q as int].frame;
    let l = port.members.linear.den();
    lemma_named(d, q);
    assert(unit_shaped(d, q as int, u));
    lemma_unit_data(d, q, u);
    assert(contract_of(dd, q, u).inputs[p] == port.den()) by {
        reveal(ContractData::den);
    }
    assert(dd.plans[q as int].frame == f.den()) by {
        reveal(PlanData::den);
    }
    lemma_no_pin();
    reveal(port_empty);
    reveal(signed);
    assert forall|m: Mem, args: Args, i: int|
        #![trigger member_count(m, args, contract_of(dd, q, u).inputs[p], i)]
        args_ok(dd, q, args) implies member_count(m, args, contract_of(dd, q, u).inputs[p], i)
        <= 0 by {
        lemma_frame_params(dd, q, args, f);
        let pt = seq![i];
        assert(eval_linear(args, pt, l) is Some && -1 * eval_linear(args, pt, l)->Some_0 >= 0);
        assert(port.den().pin == no_pin());
        assert(port.den().members.words.len() == 0);
        assert(port.den().members.linear == l);
        assert(eval_affine(m, args, pt, port.den().members) == Some(
            eval_linear(args, pt, l)->Some_0,
        ));
    }
}

/// `port_empty`, decided from the data: no pin, a member count that loads no word and names
/// parameters only, at most 0 over the frame's ranges.
fn check_port_empty(d: &DeploymentData, q: usize, u: usize, p: usize) -> (r: bool)
    requires
        q < d.plans@.len(),
        u < d.plans@[q as int].units@.len(),
        forall|v: int|
            0 <= v < d.plans@[q as int].units@.len() ==> #[trigger] unit_shaped(*d, q as int, v),
        p < d.contracts@[d.plans@[q as int].units@[u as int].contract.0 as int].inputs@.len(),
    ensures
        r ==> port_empty(d.den(), q as nat, u as int, p as int),
{
    let x = &d.plans[q].units[u];
    assert(unit_shaped(*d, q as int, u as int));
    let nc = d.contracts.len();
    assert((x.contract.0 as int) < nc);
    let c = x.contract.0 as usize;
    let port = &d.contracts[c].inputs[p];
    assert(*port
        == d.contracts@[d.plans@[q as int].units@[u as int].contract.0 as int].inputs@[p as int]);
    if port.pin.is_some() || !port.members.words.is_empty() || !check_scaled_not_negative(
        &d.plans[q].frame.params,
        &port.members.linear,
        -1,
    ) {
        return false;
    }
    proof {
        lemma_port_empty(*d, q as nat, u as int, p as int);
    }
    true
}

/// The indexes of plan `q`, once some port of it needed them.
spec fn indexed(d: DeploymentData, ns: NodesData, q: int, ix: Option<PlanIndex>) -> bool {
    ix matches Some(x) ==> *x.nodes == ns && spans_ok(d, q, x.spans) && (x.writers matches Some(w)
        ==> index_ok(d, q, w))
}

/// Input `p` of unit `u` of plan `q` is derived from an entry fact (`port_from_entry`). `None`: the
/// plan's hints do not say how.
fn check_port_from_entry<'a>(
    d: &DeploymentData,
    ns: &'a NodesData,
    q: usize,
    u: usize,
    p: usize,
    ix: &mut Option<PlanIndex<'a>>,
    steps: &mut u64,
) -> (r: Option<Result<(), Refusal>>)
    requires
        q < d.plans@.len(),
        u < d.plans@[q as int].units@.len(),
        forall|v: int|
            0 <= v < d.plans@[q as int].units@.len() ==> #[trigger] unit_shaped(*d, q as int, v),
        p < d.contracts@[d.plans@[q as int].units@[u as int].contract.0 as int].inputs@.len(),
        links_ready(*d, *ns),
        indexed(*d, *ns, q as int, *old(ix)),
    ensures
        indexed(*d, *ns, q as int, *final(ix)),
        r == Some(Ok::<(), Refusal>(())) ==> port_from_entry(d.den(), q as nat, u as int, p as int),
{
    let x = &d.plans[q].units[u];
    assert(unit_shaped(*d, q as int, u as int));
    let nc = d.contracts.len();
    assert((x.contract.0 as int) < nc);
    let (v, t) = (&d.contracts[x.contract.0 as usize].inputs[p].view, &x.binding.inputs[p]);
    proof {
        lemma_named(*d, q as nat);
    }
    if ix.is_none() {
        *ix = Some(build_plan_index(d, ns, q, &Arc::new(SharedAnswers::new()), steps));
    }
    let Some(at) = &*ix else {
        return None;
    };
    let r = check_entry_piece(
        d,
        &ReadAt { q, c: u, at: (Some(u), p), ns, spans: &at.spans },
        v,
        t,
        &at.writers,
        steps,
    );
    proof {
        if r == Some(Ok::<(), Refusal>(())) {
            lemma_port_from_entry(*d, q as nat, u as int, p as int);
        }
    }
    r
}

/// A read whose piece the data checks gives `port_from_entry`.
proof fn lemma_port_from_entry(d: DeploymentData, q: nat, u: int, p: int)
    requires
        q < d.plans@.len(),
        0 <= u < d.plans@[q as int].units@.len(),
        forall|v: int|
            0 <= v < d.plans@[q as int].units@.len() ==> #[trigger] unit_shaped(d, q as int, v),
        0 <= p < d.contracts@[d.plans@[q as int].units@[u].contract.0 as int].inputs@.len(),
        entry_piece_found(
            d.den(),
            q,
            u,
            MemAssert::Stores {
                view:
                    d.contracts@[d.plans@[q as int].units@[u].contract.0 as int].inputs@[p].view.den(),
                target: d.plans@[q as int].units@[u].binding.inputs@[p].den(),
            },
        ),
    ensures
        port_from_entry(d.den(), q, u, p),
{
    let dd = d.den();
    let k = d.contracts@[d.plans@[q as int].units@[u].contract.0 as int];
    let t = d.plans@[q as int].units@[u].binding.inputs@[p];
    lemma_named(d, q);
    assert(unit_shaped(d, q as int, u));
    lemma_unit_data(d, q, u);
    assert(plan_unit(dd, q, u).binding.inputs[p] == t.den());
    assert(in_stores(dd, q, u, p) == MemAssert::Stores {
        view: k.inputs@[p].view.den(),
        target: t.den(),
    }) by {
        reveal(ContractData::den);
        reveal(in_stores);
        assert(contract_of(dd, q, u).inputs[p] == k.inputs@[p].den());
    }
    reveal(entry_piece_found);
    reveal(port_from_entry);
}

/// Every input port of unit `u` of plan `q` is in order (`port_ordered`): no later unit computes
/// its node, it reads an entry fact, it picks an entry of one, it is derived from one, or it never
/// has a member.
fn check_unit_ports<'a>(
    d: &DeploymentData,
    ns: &'a NodesData,
    q: usize,
    made: &MadeNodes,
    u: usize,
    ix: &mut Option<PlanIndex<'a>>,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        q < d.plans@.len(),
        u < d.plans@[q as int].units@.len(),
        forall|v: int|
            0 <= v < d.plans@[q as int].units@.len() ==> #[trigger] unit_shaped(*d, q as int, v),
        links_ready(*d, *ns),
        made_upto(*d, q as int, *made, d.plans@[q as int].units@.len() as int, 0),
        indexed(*d, *ns, q as int, *old(ix)),
    ensures
        indexed(*d, *ns, q as int, *final(ix)),
        r is Ok ==> forall|p: int|
            0 <= p
                < d.contracts@[d.plans@[q as int].units@[u as int].contract.0 as int].inputs@.len()
                ==> #[trigger] port_ordered(d.den(), q as nat, u as int, p),
{
    let x = &d.plans[q].units[u];
    assert(unit_shaped(*d, q as int, u as int));
    let nc = d.contracts.len();
    assert((x.contract.0 as int) < nc);
    let np = d.contracts[x.contract.0 as usize].inputs.len();
    let mut p: usize = 0;
    while p < np
        invariant
            q < d.plans@.len(),
            u < d.plans@[q as int].units@.len(),
            *x == d.plans@[q as int].units@[u as int],
            forall|v: int|
                0 <= v < d.plans@[q as int].units@.len() ==> #[trigger] unit_shaped(
                    *d,
                    q as int,
                    v,
                ),
            np == d.contracts@[x.contract.0 as int].inputs@.len(),
            np <= x.binding.inputs@.len(),
            p <= np,
            links_ready(*d, *ns),
            made_upto(*d, q as int, *made, d.plans@[q as int].units@.len() as int, 0),
            indexed(*d, *ns, q as int, *ix),
            forall|p2: int|
                0 <= p2 < p ==> #[trigger] port_ordered(d.den(), q as nat, u as int, p2),
        decreases np - p,
    {
        match check_none_later(d, (q, u, p as u64), &x.binding.inputs[p].node, made, steps) {
            Ok(()) => {
                proof {
                    lemma_port_nodes_before(*d, q as int, u as int, p as int);
                    reveal(port_ordered);
                }
            },
            Err(e) => {
                if !check_port_entry(d, q, u, p, steps) && !check_port_picked(d, q, u, p, steps)
                    && !check_port_empty(d, q, u, p) {
                    match check_port_from_entry(d, ns, q, u, p, ix, steps) {
                        Some(r) => r?,
                        None => return Err(e),
                    }
                }
                proof {
                    reveal(port_ordered);
                }
            },
        }
        p += 1;
    }
    Ok(())
}

/// Every unit of plan `q` is shaped, and every input port of it is in order.
spec fn plan_ports_ordered(d: DeploymentData, q: int) -> bool {
    &&& forall|u: int| 0 <= u < d.plans@[q].units@.len() ==> #[trigger] unit_shaped(d, q, u)
    &&& forall|u: int, p: int|
        0 <= u < d.plans@[q].units@.len() && 0 <= p
            < d.contracts@[d.plans@[q].units@[u].contract.0 as int].inputs@.len()
            ==> #[trigger] port_ordered(d.den(), q as nat, u, p)
}

/// `plan_ports_ordered`, decided. Refuses a unit past the contracts, a binding shorter than its
/// contract, or a port whose node a unit at or after the reader computes and that has none of the
/// other forms of `port_ordered`.
fn check_plan_ports(d: &DeploymentData, ns: &NodesData, q: usize, steps: &mut u64) -> (r: Result<
    (),
    Refusal,
>)
    requires
        q < d.plans@.len(),
        links_ready(*d, *ns),
    ensures
        r is Ok ==> plan_ports_ordered(*d, q as int),
{
    check_shapes(d, q, steps)?;
    let made = list_made(d, q, steps);
    let mut ix: Option<PlanIndex> = None;
    let mut u: usize = 0;
    while u < d.plans[q].units.len()
        invariant
            q < d.plans@.len(),
            u <= d.plans@[q as int].units@.len(),
            links_ready(*d, *ns),
            made_upto(*d, q as int, made, d.plans@[q as int].units@.len() as int, 0),
            indexed(*d, *ns, q as int, ix),
            forall|v: int|
                0 <= v < d.plans@[q as int].units@.len() ==> #[trigger] unit_shaped(
                    *d,
                    q as int,
                    v,
                ),
            forall|u3: int, p: int|
                0 <= u3 < u && 0 <= p
                    < d.contracts@[d.plans@[q as int].units@[u3].contract.0 as int].inputs@.len()
                    ==> #[trigger] port_ordered(d.den(), q as nat, u3, p),
        decreases d.plans@[q as int].units@.len() - u,
    {
        check_unit_ports(d, ns, q, &made, u, &mut ix, steps)?;
        u += 1;
    }
    Ok(())
}

/// `check_plan_ports`, asked of each plan. It shares the graph's rows with the check that asks.
struct PlanPorts<'a> {
    d: &'a DeploymentData,
    ns: Arc<NodesData>,
}

impl PerPartCheck for PlanPorts<'_> {
    type Output = ();

    type Error = Refusal;

    closed spec fn askable(&self) -> bool {
        links_ready(*self.d, *self.ns)
    }

    closed spec fn parts(&self) -> int {
        self.d.plans@.len() as int
    }

    closed spec fn answered(&self, p: int, yes: ()) -> bool {
        plan_ports_ordered(*self.d, p)
    }

    fn ask(&self, p: usize, steps: &mut u64) -> (r: Result<(), Refusal>) {
        check_plan_ports(self.d, &self.ns, p, steps)
    }
}

/// **Producers first**: every input port of every plan is in order (`ports_ordered`), or the
/// refusal of the first plan that `check_plan_ports` refuses. `hands` ask it of the plans.
pub fn check_nodes_ordered<'a, H: CheckExecutor<'a>>(
    d: &'a DeploymentData,
    ns: &Arc<NodesData>,
    hands: &H,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        links_ready(*d, **ns),
    ensures
        r is Ok ==> ports_ordered(d.den()),
{
    let question = PlanPorts { d, ns: Arc::clone(ns) };
    let ghost asked = question;
    let _yeses = hands.every(question, d.plans.len(), steps)?;
    proof {
        lemma_ports_ordered(asked, _yeses@);
    }
    Ok(())
}

/// Every port of the data is in order, and every unit is shaped: the deployment is `ports_ordered`.
proof fn lemma_ports_ordered(all: PlanPorts<'_>, yeses: Seq<()>)
    requires
        all_answered(all, yeses),
    ensures
        ports_ordered(all.d.den()),
{
    reveal(all_answered);
    reveal(ports_ordered);
    let d = *all.d;
    let dd = d.den();
    lemma_plans_len(d);
    assert forall|q: nat, u: int, p: int|
        q < dd.plans.len() && 0 <= u < dd.plans[q as int].units.len() && 0 <= p < contract_of(
            dd,
            q,
            u,
        ).inputs.len() implies #[trigger] port_ordered(dd, q, u, p) by {
        assert(all.answered(q as int, yeses[q as int]));
        lemma_units_len(d, q as int);
        lemma_unit_den(d, q as int, u);
        assert(unit_shaped(d, q as int, u));
        lemma_contract_lens(d, d.plans@[q as int].units@[u].contract.0 as int);
    }
}

} // verus!
