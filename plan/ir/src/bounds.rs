//! Rule::InputBounds: the indices and counts of builder input that an engine reads straight from
//! the data, refused before any other check runs. The rule refuses a value where the engine would
//! read the raw data differently from `den`, or where a bad value would make a premise over the
//! frame vacuous:
//! - The reference graph's length table has one entry per node (`den` reads a missing length as 0;
//!   an engine indexes the table);
//! - every plan has a unit (a plan with none has no valid record) and at most `stream_cap()`
//!   streams, and every unit names a listed contract and one of its plan's streams;
//! - every frame parameter's range is non-empty;
//! - every buffer names a listed allocation, and its tiles `first..first + count` fit 64 bits and
//!   lie inside the allocation's tiles;
//! - a captured plan fixes only frame parameters, each once.
//!
//! Indices that `den` itself ignores (a use that names no edge, a repeated key of a pair list whose
//! last entry wins) are not refused here, and indices another rule checks with its own cause (event
//! predecessors, devices, reference-graph nodes, view indices, integer sources) are not checked
//! twice. The cost is one visit per unit, parameter, buffer and captured entry: `steps` counts
//! them.
use coral_graph_ir::data::*;
use crate::data::*;
use crate::ids::*;
use crate::refusal::*;
use coral_theorems::execution::plan_verifier::STREAM_CAP_EXEC;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::stream_cap;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::lemma_stream_cap_exec;
use vstd::prelude::*;

verus! {

/// Why `check_input_bounds` refuses (fixed phrases; each negative control asserts its own).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_LENS: &'static str = "the graph's length table does not have one entry per node";

/// A plan has no unit.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_NO_UNITS: &'static str = "a plan has no unit";

/// A unit's contract index is past the deployment's contracts.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_NO_CONTRACT: &'static str =
    "a unit names a contract past the deployment's contracts";

/// A unit's stream is past its plan's streams.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_NO_STREAM: &'static str = "a unit names a stream past its plan's streams";

/// A plan uses more streams than `stream_cap()` (values: the plan's streams, the cap).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_TOO_MANY_STREAMS: &'static str = "a plan uses more streams than the cap";

/// A parameter's range has `lo > hi`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_EMPTY_PARAM: &'static str = "a parameter's range is empty";

/// A buffer's allocation index is past the frame's allocations.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_NO_ALLOC: &'static str =
    "a buffer names an allocation past the frame's allocations";

/// `first + count` of a buffer does not fit 64 bits.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_TILES_OVERFLOW: &'static str = "a buffer's last tile does not fit 64 bits";

/// A buffer's tiles run past its allocation's.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_PAST_TILES: &'static str = "a buffer's tiles run past its allocation's tiles";

/// A captured plan fixes a parameter the frame does not have.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_CAPTURE_NO_PARAM: &'static str =
    "a captured plan fixes a parameter past the frame's parameters";

/// A captured plan lists one parameter twice.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_CAPTURE_TWICE: &'static str = "a captured plan fixes a parameter twice";

// ---------------------------------------------------------------- What the rule establishes
/// The reference graph's length table has one entry per node.
// verus-lint: allow(no-new-open-spec): a fact later checks read as stated (one entry per node)
pub open spec fn lens_cover(g: GraphData) -> bool {
    g.lens@.len() == g.nodes@.len()
}

/// Unit `u` of plan `p` names a listed contract and one of the plan's streams.
// verus-lint: allow(no-new-open-spec): a fact later checks read as stated (the unit's indices are in range)
pub open spec fn unit_in_range(d: DeploymentData, p: PlanData, u: int) -> bool {
    &&& p.units@[u].contract.0 < d.contracts@.len()
    &&& p.units@[u].stream.0 < p.streams
}

/// `p` has a unit, uses at most `stream_cap()` streams, and every unit names a listed contract and
/// one of its streams.
// verus-lint: allow(no-new-open-spec): opaque; read through lemma_bounds_unit
#[verifier::opaque]
pub open spec fn units_in_range(d: DeploymentData, p: PlanData) -> bool {
    &&& p.units@.len() > 0
    &&& p.streams as nat <= stream_cap()
    &&& forall|u: int| 0 <= u < p.units@.len() ==> #[trigger] unit_in_range(d, p, u)
}

/// Every parameter range of `f` is non-empty.
// verus-lint: allow(no-new-open-spec): opaque; read through lemma_bounds_param
#[verifier::opaque]
pub open spec fn params_nonempty(f: FrameData) -> bool {
    forall|i: int| 0 <= i < f.params@.len() ==> (#[trigger] f.params@[i]).0 <= f.params@[i].1
}

/// Buffer `b` of `f` names a listed allocation and lies inside its tiles.
// verus-lint: allow(no-new-open-spec): a fact later checks read as stated (the buffer's tiles are the allocation's)
pub open spec fn buffer_in_alloc(f: FrameData, b: int) -> bool {
    let x = f.buffers@[b];
    &&& x.alloc < f.allocs@.len()
    &&& x.first + x.count <= f.allocs@[x.alloc as int].tiles@.len()
}

/// Every buffer of `f` names a listed allocation and lies inside its tiles.
// verus-lint: allow(no-new-open-spec): opaque; read through lemma_bounds_buffer
#[verifier::opaque]
pub open spec fn buffers_in_allocs(f: FrameData) -> bool {
    forall|b: int| 0 <= b < f.buffers@.len() ==> #[trigger] buffer_in_alloc(f, b)
}

/// A captured plan fixes only frame parameters, each once.
// verus-lint: allow(no-new-open-spec): opaque; read through lemma_bounds_captured
#[verifier::opaque]
pub open spec fn captured_ok(p: PlanData) -> bool {
    match p.captured {
        None => true,
        Some(fixed) => {
            &&& forall|i: int|
                0 <= i < fixed@.len() ==> (#[trigger] fixed@[i]).0 < p.frame.params@.len()
            &&& forall|i: int, j: int|
                0 <= i < j < fixed@.len() ==> #[trigger] fixed@[i] != #[trigger] fixed@[j]
        },
    }
}

/// Plan `p` passed the rule.
// verus-lint: allow(no-new-open-spec): opaque; read through the lemma_bounds_* lemmas
#[verifier::opaque]
pub open spec fn plan_bounds_ok(d: DeploymentData, p: PlanData) -> bool {
    &&& units_in_range(d, p)
    &&& params_nonempty(p.frame)
    &&& buffers_in_allocs(p.frame)
    &&& captured_ok(p)
}

/// **What Rule::InputBounds establishes.** Opaque: a later check reads one fact through its
/// `lemma_bounds_*` lemma.
// verus-lint: allow(no-new-open-spec): the rule's result; opaque, read through the lemma_bounds_* lemmas
#[verifier::opaque]
pub open spec fn input_bounds_ok(d: DeploymentData) -> bool {
    &&& lens_cover(d.reference_graph)
    &&& forall|q: int| 0 <= q < d.plans@.len() ==> #[trigger] plan_bounds_ok(d, d.plans@[q])
}

/// The length table fact of a deployment that passed the rule.
pub proof fn lemma_bounds_lens(d: DeploymentData)
    requires
        input_bounds_ok(d),
    ensures
        lens_cover(d.reference_graph),
{
    reveal(input_bounds_ok);
}

/// Plan `q`'s part of the rule, for a deployment that passed it.
proof fn lemma_bounds_plan(d: DeploymentData, q: int)
    requires
        input_bounds_ok(d),
        0 <= q < d.plans@.len(),
    ensures
        units_in_range(d, d.plans@[q]),
        params_nonempty(d.plans@[q].frame),
        buffers_in_allocs(d.plans@[q].frame),
        captured_ok(d.plans@[q]),
{
    reveal(input_bounds_ok);
    assert(plan_bounds_ok(d, d.plans@[q]));
    reveal(plan_bounds_ok);
}

/// Unit `u` of plan `q` names a listed contract and one of its plan's streams.
pub proof fn lemma_bounds_unit(d: DeploymentData, q: int, u: int)
    requires
        input_bounds_ok(d),
        0 <= q < d.plans@.len(),
        0 <= u < d.plans@[q].units@.len(),
    ensures
        unit_in_range(d, d.plans@[q], u),
{
    lemma_bounds_plan(d, q);
    reveal(units_in_range);
}

/// Plan `q` uses at most `stream_cap()` streams.
pub proof fn lemma_bounds_streams(d: DeploymentData, q: int)
    requires
        input_bounds_ok(d),
        0 <= q < d.plans@.len(),
    ensures
        d.plans@[q].streams as nat <= stream_cap(),
{
    lemma_bounds_plan(d, q);
    reveal(units_in_range);
}

/// Plan `q` has a unit.
pub proof fn lemma_bounds_has_unit(d: DeploymentData, q: int)
    requires
        input_bounds_ok(d),
        0 <= q < d.plans@.len(),
    ensures
        d.plans@[q].units@.len() > 0,
{
    lemma_bounds_plan(d, q);
    reveal(units_in_range);
}

/// Parameter `i` of plan `q`'s frame has a non-empty range.
pub proof fn lemma_bounds_param(d: DeploymentData, q: int, i: int)
    requires
        input_bounds_ok(d),
        0 <= q < d.plans@.len(),
        0 <= i < d.plans@[q].frame.params@.len(),
    ensures
        d.plans@[q].frame.params@[i].0 <= d.plans@[q].frame.params@[i].1,
{
    lemma_bounds_plan(d, q);
    reveal(params_nonempty);
}

/// Buffer `b` of plan `q`'s frame names a listed allocation and lies inside its tiles.
pub proof fn lemma_bounds_buffer(d: DeploymentData, q: int, b: int)
    requires
        input_bounds_ok(d),
        0 <= q < d.plans@.len(),
        0 <= b < d.plans@[q].frame.buffers@.len(),
    ensures
        buffer_in_alloc(d.plans@[q].frame, b),
{
    lemma_bounds_plan(d, q);
    reveal(buffers_in_allocs);
}

/// A captured plan `q` fixes only frame parameters, each once.
pub proof fn lemma_bounds_captured(d: DeploymentData, q: int)
    requires
        input_bounds_ok(d),
        0 <= q < d.plans@.len(),
        d.plans@[q].captured is Some,
    ensures
        forall|i: int|
            0 <= i < d.plans@[q].captured->Some_0@.len() ==> (
            #[trigger] d.plans@[q].captured->Some_0@[i]).0 < d.plans@[q].frame.params@.len(),
        forall|i: int, j: int|
            0 <= i < j < d.plans@[q].captured->Some_0@.len()
                ==> #[trigger] d.plans@[q].captured->Some_0@[i]
                != #[trigger] d.plans@[q].captured->Some_0@[j],
{
    lemma_bounds_plan(d, q);
    reveal(captured_ok);
}

// ---------------------------------------------------------------- The check
fn count(steps: &mut u64) {
    *steps = steps.saturating_add(1);
}

fn plan_site(q: usize) -> (s: Site) {
    Site { plan: Some(q as u64), unit: None, contract: None, buffer: None, port: None, node: None }
}

#[allow(clippy::vec_init_then_push, reason = "Verus has no vec! literal; the refusal values are built by push")]
fn refuse(cause: &'static str, site: Site, a: i64, b: i64) -> (r: Refusal) {
    let mut values: Vec<i64> = Vec::new();
    values.push(a);
    values.push(b);
    Refusal::Failed { rule: Rule::InputBounds, cause, site, values }
}

/// Plan `q` has a unit and at most `stream_cap()` streams, and every unit names a listed contract
/// and one of its streams. Refuses with values (index, list length), (streams, cap) for too many
/// streams, or (0, 0) for a plan with no unit.
fn check_units(d: &DeploymentData, q: usize, steps: &mut u64) -> (r: Result<(), Refusal>)
    requires
        q < d.plans@.len(),
    ensures
        r is Ok ==> units_in_range(*d, d.plans@[q as int]),
{
    let p = &d.plans[q];
    if p.units.is_empty() {
        return Err(refuse(CAUSE_NO_UNITS, plan_site(q), 0, 0));
    }
    if p.streams > STREAM_CAP_EXEC {
        return Err(
            refuse(CAUSE_TOO_MANY_STREAMS, plan_site(q), p.streams as i64, STREAM_CAP_EXEC as i64),
        );
    }
    let nc = d.contracts.len() as u64;
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            q < d.plans@.len(),
            *p == d.plans@[q as int],
            nc == d.contracts@.len(),
            u <= p.units@.len(),
            forall|u2: int| 0 <= u2 < u ==> #[trigger] unit_in_range(*d, *p, u2),
        decreases p.units@.len() - u,
    {
        count(steps);
        let x = &p.units[u];
        let site = Site {
            plan: Some(q as u64),
            unit: Some(UnitIx(u as u64)),
            contract: Some(x.contract),
            buffer: None,
            port: None,
            node: None,
        };
        if x.contract.0 >= nc {
            return Err(refuse(CAUSE_NO_CONTRACT, site, x.contract.0 as i64, nc as i64));
        }
        if x.stream.0 >= p.streams {
            return Err(refuse(CAUSE_NO_STREAM, site, x.stream.0 as i64, p.streams as i64));
        }
        u += 1;
    }
    proof {
        lemma_stream_cap_exec();
        reveal(units_in_range);
    }
    Ok(())
}

/// Every parameter range of plan `q`'s frame is non-empty. Refuses with values (lo, hi).
fn check_params(f: &FrameData, q: usize, steps: &mut u64) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> params_nonempty(*f),
{
    let mut i: usize = 0;
    while i < f.params.len()
        invariant
            i <= f.params@.len(),
            forall|i2: int| 0 <= i2 < i ==> (#[trigger] f.params@[i2]).0 <= f.params@[i2].1,
        decreases f.params@.len() - i,
    {
        count(steps);
        let (lo, hi) = f.params[i];
        if lo > hi {
            return Err(refuse(CAUSE_EMPTY_PARAM, plan_site(q), lo, hi));
        }
        i += 1;
    }
    proof {
        reveal(params_nonempty);
    }
    Ok(())
}

/// Every buffer of plan `q`'s frame names a listed allocation and lies inside its tiles. Refuses
/// with values (the allocation index and the allocation count; `first` and `count` on overflow; the
/// buffer's end and the allocation's tile count past the tiles).
fn check_buffers(f: &FrameData, q: usize, steps: &mut u64) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> buffers_in_allocs(*f),
{
    let na = f.allocs.len() as u64;
    let mut b: usize = 0;
    while b < f.buffers.len()
        invariant
            na == f.allocs@.len(),
            f.allocs@.len() <= usize::MAX,
            b <= f.buffers@.len(),
            forall|b2: int| 0 <= b2 < b ==> #[trigger] buffer_in_alloc(*f, b2),
        decreases f.buffers@.len() - b,
    {
        count(steps);
        let x = &f.buffers[b];
        let site = Site {
            plan: Some(q as u64),
            unit: None,
            contract: None,
            buffer: Some(BufferIx(b as u64)),
            port: None,
            node: None,
        };
        if x.alloc >= na {
            return Err(refuse(CAUSE_NO_ALLOC, site, x.alloc as i64, na as i64));
        }
        if x.count > u64::MAX - x.first {
            return Err(refuse(CAUSE_TILES_OVERFLOW, site, x.first as i64, x.count as i64));
        }
        let end = x.first + x.count;
        assert(x.alloc < f.allocs@.len());
        let ai = x.alloc as usize;
        assert(ai as int == x.alloc as int);
        let nt = f.allocs[ai].tiles.len() as u64;
        assert(nt as int == f.allocs@[ai as int].tiles@.len());
        if end > nt {
            return Err(refuse(CAUSE_PAST_TILES, site, end as i64, nt as i64));
        }
        assert(buffer_in_alloc(*f, b as int));
        b += 1;
    }
    proof {
        reveal(buffers_in_allocs);
    }
    Ok(())
}

/// A captured plan `q` fixes only frame parameters, each once. One mark per parameter, so the cost
/// is linear in the parameters and the captured list. Refuses with values (the parameter, the
/// parameter count) or (the parameter, its first position).
fn check_captured(p: &PlanData, q: usize, steps: &mut u64) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> captured_ok(*p),
{
    let fixed = match &p.captured {
        None => {
            proof {
                reveal(captured_ok);
            }
            return Ok(());
        },
        Some(f) => f,
    };
    let np = p.frame.params.len();
    // first[k] is 1 + the position of parameter k in `fixed`, or 0 while it has not been seen.
    let mut first: Vec<u64> = Vec::new();
    let mut k: usize = 0;
    while k < np
        invariant
            np == p.frame.params@.len(),
            k <= np,
            first@.len() == k,
            forall|k2: int| 0 <= k2 < k ==> first@[k2] == 0,
        decreases np - k,
    {
        count(steps);
        first.push(0);
        k += 1;
    }
    let mut i: usize = 0;
    while i < fixed.len()
        invariant
            p.captured == Some(*fixed),
            np == p.frame.params@.len(),
            first@.len() == np,
            i <= fixed@.len(),
            forall|i2: int| 0 <= i2 < i ==> (#[trigger] fixed@[i2]).0 < np,
            forall|i2: int, j2: int|
                0 <= i2 < j2 < i ==> #[trigger] fixed@[i2] != #[trigger] fixed@[j2],
            forall|i2: int| 0 <= i2 < i ==> #[trigger] first@[fixed@[i2].0 as int] == i2 + 1,
        decreases fixed@.len() - i,
    {
        count(steps);
        let x = fixed[i].0;
        if x >= np as u64 {
            return Err(refuse(CAUSE_CAPTURE_NO_PARAM, plan_site(q), x as i64, np as i64));
        }
        if first[x as usize] != 0 {
            let at = first[x as usize] - 1;
            return Err(refuse(CAUSE_CAPTURE_TWICE, plan_site(q), x as i64, at as i64));
        }
        proof {
            // x is unseen: every earlier entry left a non-zero mark on its own parameter.
            assert forall|i2: int| 0 <= i2 < i implies #[trigger] fixed@[i2].0 != x by {
                assert(first@[fixed@[i2].0 as int] == i2 + 1);
            }
            assert forall|i2: int, j2: int| 0 <= i2 < j2 < i + 1 implies #[trigger] fixed@[i2]
                != #[trigger] fixed@[j2] by {
                if j2 == i {
                    assert(fixed@[i2].0 != x);
                }
            }
        }
        first.set(x as usize, (i + 1) as u64);
        proof {
            assert forall|i2: int| 0 <= i2 < i + 1 implies #[trigger] first@[fixed@[i2].0 as int]
                == i2 + 1 by {
                if i2 < i {
                    assert(fixed@[i2].0 != x);
                }
            }
        }
        i += 1;
    }
    proof {
        reveal(captured_ok);
    }
    Ok(())
}

/// **Rule::InputBounds.** Refuses the first value out of range, in this order: the length table,
/// then plan by plan its units, parameters, buffers and captured list. `steps` grows by one per
/// unit, parameter, buffer, captured entry and (for a captured plan) frame parameter, and by one
/// per plan.
pub fn check_input_bounds(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> input_bounds_ok(*d),
{
    if d.reference_graph.lens.len() != d.reference_graph.nodes.len() {
        return Err(
            refuse(
                CAUSE_LENS,
                Site::none(),
                d.reference_graph.lens.len() as i64,
                d.reference_graph.nodes.len() as i64,
            ),
        );
    }
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            lens_cover(d.reference_graph),
            forall|q2: int| 0 <= q2 < q ==> #[trigger] plan_bounds_ok(*d, d.plans@[q2]),
        decreases d.plans@.len() - q,
    {
        count(steps);
        let p = &d.plans[q];
        check_units(d, q, steps)?;
        check_params(&p.frame, q, steps)?;
        check_buffers(&p.frame, q, steps)?;
        check_captured(p, q, steps)?;
        proof {
            reveal(plan_bounds_ok);
        }
        q += 1;
    }
    proof {
        reveal(input_bounds_ok);
    }
    Ok(())
}

} // verus!
