//! **The one parameter that numbers a request's buffer part, as the plans' facts name it**
//! (`buffer_part_named`).
//!
//! A plan of one-request records keeps something of the request in a part of a buffer, and its
//! entry fact names the part by a parameter (`in_a_part`, `buffer_part_param`). The record's
//! arguments set the buffer part at the parameter that verified startup chose for it
//! (`ParamNames::buffer_part`). The two must be the same: the proof that a request reads its own
//! part compares the arguments of the reader and of each record before it at the parameter of the
//! reader's fact. So the parameter is read from the facts of all plans and applies to every plan of
//! one-request records (`buffer_part_opened`). That includes a plan without such a fact, like the
//! one that takes the input in, and a deployment with only one buffer part. If two facts name two
//! parameters, the plans are refused (`OpenRefusal::BufferPart`).
//!
//! **Where such a value may lie, and which plan runs first** (`buffer_parts_opened`). An earlier
//! record of the request left the value in the buffer part, so its buffer must have the same
//! address in every record. A home on a GPU does; a home in host memory may be a staging slot or an
//! inbox, which differs from record to record (`OpenRefusal::BufferPartOnHost`). And the load
//! record uses no buffer part, so the load plan may not be a plan of one-request records: it could
//! state a request's data that no request gave (`OpenRefusal::BufferPartInLoad`).
//!
//! `buffer_parts_opened` also states that a `usize` of this build holds every `u64`
//! (`OpenRefusal::UsizeWidth`): the table of buffer parts numbers steps by `usize`, and its proofs
//! convert each number back without loss. Verus leaves the width open. Stating it here, where a
//! proof needs it, keeps it out of all other queries, which a width set for the whole crate would
//! not.
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_params::InvocationParams;
use super::OpenRefusal;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::kind::by_request;
use coral_runtime_table_checks::frame_names::kind::runs_last_step;
use coral_plan_ir::data::{AssertData, DeploymentData};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::page_copies::by_param;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_buffer_parts::{cell_parted, in_a_part, buffer_part_param};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_whole::off_host;
use coral_plan_dataflow::kept_whole::off_host_x;
use coral_plan_dataflow::param_parts::part_of_x;
use coral_plan_dataflow::page_copies::by_param_x;
use vstd::prelude::*;

verus! {

/// Every entry fact of `d` about a value in a request's buffer part names the part by parameter
/// `s`.
#[verifier::opaque]
pub open spec fn buffer_part_named(d: DeploymentData, s: Option<u64>) -> bool {
    forall|q: int, i: int|
        #![trigger d.plans@[q].entry@[i]]
        0 <= q < d.plans@.len() && 0 <= i < d.plans@[q].entry@.len() && in_a_part(
            d.plans@[q].entry@[i],
        ) ==> s == Some(buffer_part_param(d.plans@[q].entry@[i]))
}

/// **A plan of one-request records with the parameters `x` sets the buffer part at the parameter by
/// which the facts of `d` name it**, that is, the facts of every plan. `None`: no record of the
/// plan runs a step.
// verus-lint: allow(no-new-open-spec): one field against an opaque fact of the plans
pub open spec fn buffer_part_opened(d: DeploymentData, x: Option<InvocationParams>) -> bool {
    x matches Some(x) ==> (x.kind is TakesInput || x.kind is RunsStep) ==> buffer_part_named(
        d,
        Some(x.names.buffer_part),
    )
}

/// **What verified startup checks for the buffer parts**: a `usize` holds every `u64`; and if a
/// plan keeps something in a request's buffer part, that buffer is on a GPU, and the load plan
/// `load` is not a plan of one-request records. If the deployment keeps nothing in a buffer part,
/// only the first applies.
#[verifier::opaque]
pub open spec fn buffer_parts_opened(d: DeploymentData, load: int) -> bool {
    &&& u64::MAX <= usize::MAX
    &&& forall|q: int, x: int|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && in_a_part(
            #[trigger] d.plans@[q].entry@[x],
        ) ==> off_host(d, q, d.plans@[q].entry@[x]) && !by_request(d.plans@[load])
}

/// If no fact is about a request's buffer part, any parameter counts as the one that the facts
/// name.
pub(super) proof fn lemma_buffer_part_unnamed(d: DeploymentData, s: u64)
    requires
        buffer_part_named(d, None),
    ensures
        buffer_part_named(d, Some(s)),
{
    reveal(buffer_part_named);
}

/// `buffer_part_named` for the facts seen so far: the first `n.1` entry facts of plan `n.0`, and
/// all facts of the plans before it.
#[verifier::opaque]
spec fn buffer_part_named_below(d: DeploymentData, n: (int, int), s: Option<u64>) -> bool {
    forall|q: int, i: int|
        #![trigger d.plans@[q].entry@[i]]
        0 <= q < d.plans@.len() && 0 <= i < d.plans@[q].entry@.len() && (q < n.0 || q == n.0 && i
            < n.1) && in_a_part(d.plans@[q].entry@[i]) ==> s == Some(
            buffer_part_param(d.plans@[q].entry@[i]),
        )
}

/// The scan starts with no fact seen.
proof fn lemma_named_start(d: DeploymentData)
    ensures
        buffer_part_named_below(d, (0, 0), None),
{
    reveal(buffer_part_named_below);
}

/// One more fact seen: `now` is what it names, and equals what was named before it, if anything
/// was.
proof fn lemma_named_next(d: DeploymentData, n: (int, int), before: Option<u64>, now: Option<u64>)
    requires
        0 <= n.0 < d.plans@.len() && 0 <= n.1 < d.plans@[n.0].entry@.len(),
        buffer_part_named_below(d, n, before),
        before is Some ==> now == before,
        in_a_part(d.plans@[n.0].entry@[n.1]) ==> now == Some(
            buffer_part_param(d.plans@[n.0].entry@[n.1]),
        ),
    ensures
        buffer_part_named_below(d, (n.0, n.1 + 1), now),
{
    reveal(buffer_part_named_below);
}

/// After all facts of plan `q`, the scan goes on at the next plan.
proof fn lemma_named_plan(d: DeploymentData, q: int, s: Option<u64>)
    requires
        0 <= q < d.plans@.len(),
        buffer_part_named_below(d, (q, d.plans@[q].entry@.len() as int), s),
    ensures
        buffer_part_named_below(d, (q + 1, 0), s),
{
    reveal(buffer_part_named_below);
}

/// After all plans, the scan has shown `buffer_part_named`.
proof fn lemma_named_all(d: DeploymentData, s: Option<u64>)
    requires
        buffer_part_named_below(d, (d.plans@.len() as int, 0), s),
    ensures
        buffer_part_named(d, s),
{
    reveal(buffer_part_named_below);
    reveal(buffer_part_named);
}

/// The parameter by which `a` names a request's buffer part. `Ok(None)`: `a` is not about such a
/// value. `Err`: some cell of it is in a buffer part but its first cell is not, so it names no
/// single part.
fn buffer_part_param_in(a: &AssertData) -> (r: Result<Option<u64>, ()>)
    ensures
        r matches Ok(s) ==> s == if in_a_part(*a) {
            Some(buffer_part_param(*a))
        } else {
            None
        },
{
    proof {
        reveal(in_a_part);
    }
    if by_param_x(a) {
        return Ok(None);
    }
    let view = match a {
        AssertData::Stores { view, .. } => view,
        _ => return Ok(None),
    };
    let mut c: usize = 0;
    while c < view.cells.len()
        invariant
            a is Stores && *view == a->Stores_view && !by_param(*a),
            c <= view.cells@.len(),
            forall|i: int| 0 <= i < c ==> !cell_parted(#[trigger] view.cells@[i]),
        decreases view.cells@.len() - c,
    {
        let k = &view.cells[c];
        if k.offset.words.is_empty() {
            if let Some(part) = part_of_x(&k.offset.linear.terms) {
                proof {
                    reveal(in_a_part);
                    assert(cell_parted(view.cells@[c as int]));
                }
                return if c == 0 {
                    Ok(Some(part.param))
                } else {
                    Err(())
                };
            }
        }
        c += 1;
    }
    Ok(None)
}

/// **The parameter by which the entry facts of all plans name a request's buffer part**; `None` if
/// no fact is about one. `Err((q, i))`: fact `i` of plan `q` names a different parameter than a
/// fact before it, or no single part.
pub fn buffer_part_param_of(d: &DeploymentData) -> (r: Result<Option<u64>, (usize, usize)>)
    ensures
        r matches Ok(s) ==> buffer_part_named(*d, s),
{
    let mut buffer_part: Option<u64> = None;
    let mut q: usize = 0;
    proof {
        lemma_named_start(*d);
    }
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            buffer_part_named_below(*d, (q as int, 0), buffer_part),
        decreases d.plans@.len() - q,
    {
        let es = &d.plans[q].entry;
        let mut i: usize = 0;
        while i < es.len()
            invariant
                q < d.plans@.len(),
                *es == d.plans@[q as int].entry,
                i <= es@.len(),
                buffer_part_named_below(*d, (q as int, i as int), buffer_part),
            decreases es@.len() - i,
        {
            let ghost before = buffer_part;
            match (buffer_part_param_in(&es[i]), buffer_part) {
                (Err(()), _) => return Err((q, i)),
                (Ok(Some(s)), Some(t)) if s != t => return Err((q, i)),
                (Ok(Some(s)), _) => buffer_part = Some(s),
                (Ok(None), _) => {},
            }
            proof {
                lemma_named_next(*d, (q as int, i as int), before, buffer_part);
            }
            i += 1;
        }
        proof {
            lemma_named_plan(*d, q as int, buffer_part);
        }
        q += 1;
    }
    proof {
        lemma_named_all(*d, buffer_part);
    }
    Ok(buffer_part)
}

/// **Decides `buffer_parts_opened`**; `buffer_part` is the answer of `buffer_part_param_of`.
/// Refused: a fact about a value in a buffer part with a cell in host memory (the first such fact
/// is named), a load plan of one-request records if some fact is about a buffer part, and a build
/// whose `usize` is narrower than 64 bits.
pub fn check_buffer_parts(d: &DeploymentData, load: usize, buffer_part: Option<u64>) -> (r: Result<
    (),
    OpenRefusal,
>)
    requires
        load < d.plans@.len(),
        buffer_part_named(*d, buffer_part),
    ensures
        r is Ok ==> buffer_parts_opened(*d, load as int),
{
    proof {
        reveal(buffer_parts_opened);
        reveal(buffer_part_named);
    }
    let wide = usize::MAX as u64 == u64::MAX;
    if !wide {
        return Err(OpenRefusal::UsizeWidth);
    }
    if buffer_part.is_none() {
        return Ok(());
    }
    let load_apart = matches!(runs_last_step(&d.plans[load]), Some(false));
    if !load_apart {
        return Err(OpenRefusal::BufferPartInLoad { plan: load });
    }
    let mut steps: u64 = 0;
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|p: int, x: int|
                0 <= p < q && 0 <= x < d.plans@[p].entry@.len() && in_a_part(
                    #[trigger] d.plans@[p].entry@[x],
                ) ==> off_host(*d, p, d.plans@[p].entry@[x]),
        decreases d.plans@.len() - q,
    {
        let es = &d.plans[q].entry;
        let mut i: usize = 0;
        while i < es.len()
            invariant
                q < d.plans@.len(),
                *es == d.plans@[q as int].entry,
                i <= es@.len(),
                forall|x: int|
                    0 <= x < i && in_a_part(#[trigger] es@[x]) ==> off_host(*d, q as int, es@[x]),
            decreases es@.len() - i,
        {
            let there = matches!(buffer_part_param_in(&es[i]), Ok(None)) || off_host_x(
                d,
                q,
                &es[i],
                &mut steps,
            );
            if !there {
                return Err(OpenRefusal::BufferPartOnHost { plan: q, fact: i });
            }
            i += 1;
        }
        q += 1;
    }
    Ok(())
}

} // verus!
