//! Rule::Contract, the cells of values: in every view through which a kernel reads or writes a
//! value, and in every fact of a plan that a value stands somewhere, two different cells share no
//! byte, whatever elements they are of; and no cell of one output shares a byte with a cell of
//! another output of the same kernel (`coral_plan_analysis::cells_apart`).
//!
//! It matters although no conclusion of the plan verifier rests on it. A contract that puts codes
//! and their scales on the same bytes can be met by no kernel, and the claim assumes that each
//! kernel meets its contract: with such a contract the claim would say nothing. The views of units
//! do not show it (`view_injective`, `views_separate`): the scale of a block belongs to no one
//! element, so it is no write unit.
//!
//! Views of one cell pass at once, so the rule costs one comparison a view in every plan without
//! such values. Two outputs of one cell each are not asked here: their write units are
//! (`views_separate`).
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at start-up, and ends the check"
)]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::count;
use coral_plan_analysis::overlap::answered::Answers;
use coral_plan_analysis::cells_apart::*;
use vstd::prelude::*;

verus! {

/// The refusal cause for one view (`site`: the plan, and the unit and its contract, or none for a
/// fact of the plan; `values`: 0 an input, 1 an output, 2 a fact on entry, 3 a fact on exit; its
/// number; the numbers of the two cells).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_CELLS_MEET: &'static str =
    "a value has two cells that may share a byte, such as a scale on the bytes of the codes";

/// The refusal cause for two outputs (`values`: the numbers of the outputs, and of the cell of
/// each).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_OUTPUTS_MEET: &'static str =
    "two outputs of a kernel have cells that may share a byte, and one of them has several cells an element";

/// Outputs `x` and `y` of a kernel are asked for: one has several cells an element.
// verus-lint: allow(no-new-open-spec): the case of two outputs that the rule speaks of
pub open spec fn outputs_asked(x: OutputData, y: OutputData) -> bool {
    x.view.cells@.len() > 1 || y.view.cells@.len() > 1
}

/// The values of contract `k` have their cells apart, in a plan with frame `f`.
#[verifier::opaque]
pub open spec fn contract_cells_apart(f: FrameData, k: ContractData) -> bool {
    &&& forall|i: int| 0 <= i < k.inputs@.len() ==> cells_apart(f, (#[trigger] k.inputs@[i]).view)
    &&& forall|o: int| 0 <= o < k.outputs@.len() ==> cells_apart(f, (#[trigger] k.outputs@[o]).view)
    &&& forall|o: int, p: int|
        0 <= o < p < k.outputs@.len() && outputs_asked(k.outputs@[o], k.outputs@[p])
            ==> views_apart(f, (#[trigger] k.outputs@[o]).view, (#[trigger] k.outputs@[p]).view)
}

/// So have the values that the facts `xs` speak of.
#[verifier::opaque]
pub open spec fn facts_cells_apart(f: FrameData, xs: Seq<AssertData>) -> bool {
    forall|i: int|
        0 <= i < xs.len() ==> ((#[trigger] xs[i]) matches AssertData::Stores { view, .. }
            ==> cells_apart(f, view))
}

/// Plan `p` keeps the rule, with the contracts `ks`.
#[verifier::opaque]
pub open spec fn plan_cells_apart(p: PlanData, ks: Seq<ContractData>) -> bool {
    &&& forall|u: int|
        0 <= u < p.units@.len() ==> (#[trigger] p.units@[u]).contract.0 < ks.len()
            && contract_cells_apart(p.frame, ks[p.units@[u].contract.0 as int])
    &&& facts_cells_apart(p.frame, p.entry@) && facts_cells_apart(p.frame, p.exit@)
}

/// **No byte is of two cells of a value**, in any view that a unit of any plan reads or writes a
/// value through and in any fact that a value stands somewhere, nor of cells of two outputs of one
/// kernel where one has several.
#[verifier::opaque]
pub open spec fn value_cells_apart(d: DeploymentData) -> bool {
    forall|q: int|
        0 <= q < d.plans@.len() ==> plan_cells_apart(#[trigger] d.plans@[q], d.contracts@)
}

/// Where a rule failed: its cause, and the numbers of the refusal.
type CellOverlap = (&'static str, (u64, u64, u64, u64));

/// `contract_cells_apart`, or why not.
fn check_contract_cells_apart(
    f: &FrameData,
    k: &ContractData,
    asked: &mut Answers,
    steps: &mut u64,
) -> (r: Result<(), CellOverlap>)
    ensures
        r is Ok ==> contract_cells_apart(*f, *k),
{
    let mut i: usize = 0;
    while i < k.inputs.len()
        invariant
            i <= k.inputs@.len(),
            forall|j: int| 0 <= j < i ==> cells_apart(*f, (#[trigger] k.inputs@[j]).view),
        decreases k.inputs@.len() - i,
    {
        if let Err((a, b)) = check_cells_apart(f, &k.inputs[i].view, asked, steps) {
            return Err((CAUSE_CELLS_MEET, (0, i as u64, a as u64, b as u64)));
        }
        i += 1;
    }
    let mut p: usize = 0;
    while p < k.outputs.len()
        invariant
            p <= k.outputs@.len(),
            forall|j: int| 0 <= j < p ==> cells_apart(*f, (#[trigger] k.outputs@[j]).view),
            forall|a: int, b: int|
                0 <= a < b < p && outputs_asked(k.outputs@[a], k.outputs@[b]) ==> views_apart(
                    *f,
                    (#[trigger] k.outputs@[a]).view,
                    (#[trigger] k.outputs@[b]).view,
                ),
        decreases k.outputs@.len() - p,
    {
        if let Err((a, b)) = check_cells_apart(f, &k.outputs[p].view, asked, steps) {
            return Err((CAUSE_CELLS_MEET, (1, p as u64, a as u64, b as u64)));
        }
        if let Err((o, a, b)) = with_earlier(f, k, p, asked, steps) {
            return Err((CAUSE_OUTPUTS_MEET, (o as u64, p as u64, a as u64, b as u64)));
        }
        p += 1;
    }
    proof {
        reveal(contract_cells_apart);
    }
    Ok(())
}

/// Output `p` against the outputs before it: the first that meets it, and the cell of each.
fn with_earlier(
    f: &FrameData,
    k: &ContractData,
    p: usize,
    asked: &mut Answers,
    steps: &mut u64,
) -> (r: Result<(), (usize, usize, usize)>)
    requires
        p < k.outputs@.len(),
    ensures
        r is Ok ==> forall|a: int|
            0 <= a < p && outputs_asked(k.outputs@[a], k.outputs@[p as int]) ==> views_apart(
                *f,
                (#[trigger] k.outputs@[a]).view,
                k.outputs@[p as int].view,
            ),
{
    let y = &k.outputs[p].view;
    let mut o: usize = 0;
    while o < p
        invariant
            o <= p < k.outputs@.len() && *y == k.outputs@[p as int].view,
            forall|a: int|
                0 <= a < o && outputs_asked(k.outputs@[a], k.outputs@[p as int]) ==> views_apart(
                    *f,
                    (#[trigger] k.outputs@[a]).view,
                    k.outputs@[p as int].view,
                ),
        decreases p - o,
    {
        count(steps, 1);
        let x = &k.outputs[o].view;
        if x.cells.len() > 1 || y.cells.len() > 1 {
            if let Err((a, b)) = check_views_apart(f, x, y, asked, steps) {
                return Err((o, a, b));
            }
        }
        o += 1;
    }
    Ok(())
}

/// `facts_cells_apart`, or the first fact that fails and its two cells.
fn check_facts_cells_apart(
    f: &FrameData,
    xs: &Vec<AssertData>,
    asked: &mut Answers,
    steps: &mut u64,
) -> (r: Result<(), (usize, usize, usize)>)
    ensures
        r is Ok ==> facts_cells_apart(*f, xs@),
{
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            i <= xs@.len(),
            forall|j: int|
                0 <= j < i ==> ((#[trigger] xs@[j]) matches AssertData::Stores { view, .. }
                    ==> cells_apart(*f, view)),
        decreases xs@.len() - i,
    {
        if let AssertData::Stores { view, .. } = &xs[i] {
            if let Err((a, b)) = check_cells_apart(f, view, asked, steps) {
                return Err((i, a, b));
            }
        }
        i += 1;
    }
    proof {
        reveal(facts_cells_apart);
    }
    Ok(())
}

/// The refusal in plan `q`, at unit `at` and its contract, if it is a unit's.
fn refusal(q: usize, at: Option<(usize, u64)>, met: CellOverlap) -> Refusal {
    let (unit, contract) = match at {
        Some((u, k)) => (Some(UnitIx(u as u64)), Some(ContractIx(k))),
        None => (None, None),
    };
    let site = Site { plan: Some(q as u64), unit, contract, ..Site::none() };
    let (a, b, c, d) = met.1;
    Refusal::Failed {
        rule: Rule::Contract,
        cause: met.0,
        site,
        values: vec![a as i64, b as i64, c as i64, d as i64],
    }
}

/// `plan_cells_apart` at plan `q`.
fn check_plan_cells_apart(d: &DeploymentData, q: usize, asked: &mut Answers, steps: &mut u64) -> (r:
    Result<(), Refusal>)
    requires
        q < d.plans@.len(),
    ensures
        r is Ok ==> plan_cells_apart(d.plans@[q as int], d.contracts@),
{
    let p = &d.plans[q];
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            u <= p.units@.len(),
            forall|v: int|
                0 <= v < u ==> (#[trigger] p.units@[v]).contract.0 < d.contracts@.len()
                    && contract_cells_apart(p.frame, d.contracts@[p.units@[v].contract.0 as int]),
        decreases p.units@.len() - u,
    {
        let k = p.units[u].contract.0;
        if k >= d.contracts.len() as u64 {
            return Err(refusal(q, Some((u, k)), (CAUSE_CELLS_MEET, (0, 0, 0, 0))));
        }
        if let Err(met) = check_contract_cells_apart(
            &p.frame,
            &d.contracts[k as usize],
            asked,
            steps,
        ) {
            return Err(refusal(q, Some((u, k)), met));
        }
        u += 1;
    }
    if let Err((i, a, b)) = check_facts_cells_apart(&p.frame, &p.entry, asked, steps) {
        return Err(refusal(q, None, (CAUSE_CELLS_MEET, (2, i as u64, a as u64, b as u64))));
    }
    if let Err((i, a, b)) = check_facts_cells_apart(&p.frame, &p.exit, asked, steps) {
        return Err(refusal(q, None, (CAUSE_CELLS_MEET, (3, i as u64, a as u64, b as u64))));
    }
    proof {
        reveal(plan_cells_apart);
    }
    Ok(())
}

/// **The check of the cells of every value**, linear in the views of the plans' units and facts.
pub fn check_value_cells(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> value_cells_apart(*d),
{
    let mut asked = Answers::new();
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|x: int| 0 <= x < q ==> plan_cells_apart(#[trigger] d.plans@[x], d.contracts@),
        decreases d.plans@.len() - q,
    {
        check_plan_cells_apart(d, q, &mut asked, steps)?;
        q += 1;
    }
    proof {
        reveal(value_cells_apart);
    }
    Ok(())
}

} // verus!
