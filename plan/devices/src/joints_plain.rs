//! Rule::Contract, what the contract of a collective states (`joints_plain`, a clause of the core's
//! seal). An event of several launches starts on one device before the call is in the trace, so no
//! memory may decide where its launches load and store:
//! - each entry fact follows from the plan's parameter ranges (`check_args_fact`), or is for names
//!   only (`key_only_fact`): it reads a memory word, the event uses no buffer of that word's
//!   allocation, and no launch and no view reads a parameter that the fact reads;
//! - no view reads a memory word;
//! - it states no fact at its end.
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at start-up, and ends the check"
)]
#[cfg(verus_keep_ghost)]
use crate::devices::{lemma_contract_den, lemma_unit_contract, lemma_view_den};
use crate::launch_args::check_wordless;
#[cfg(verus_keep_ghost)]
use crate::launch_args::{lemma_event_parts, lemma_launch_parts};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::count;
use coral_plan_analysis::int_args::check_args_fact;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::int_args::{args_fact_data, lemma_args_fact};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    affine_uses_param, assert_uses_param, family_uses_param, linear_uses_param,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The refusal of an entry fact (`site`: the plan, the unit and the contract; `values`: the event
/// and the fact).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_JOINT_FACT: &'static str =
    "a collective's entry fact neither follows from the parameter ranges nor is for names only";

/// The refusal of a read view (`site`: the plan, the unit and the contract; `values`: the event and
/// the view).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_JOINT_READ: &'static str = "a memory word decides where a collective reads";

/// The refusal of a write view (`site`: the plan, the unit and the contract; `values`: the event
/// and the view).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_JOINT_WRITE: &'static str = "a memory word decides where a collective writes";

/// The refusal of a fact at the event's end (`site`: the plan, the unit and the contract; `values`:
/// the event and the fact).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_JOINT_POST: &'static str = "a collective states an integer fact at its end";

// ---------------------------------------------------------------- What the check says of the data
/// What the event must not use: every buffer of an allocation, or a parameter.
#[derive(Clone, Copy)]
enum Avoid {
    /// The allocation.
    Alloc(u64),
    /// The parameter.
    Param(u64),
}

/// Buffer `b` is not of the allocation to avoid: the frame has it, in another one.
spec fn buffer_ok(fr: FrameData, av: Avoid, b: BufferId) -> bool {
    av matches Avoid::Alloc(a) ==> fr.den().buffers.contains_key(b) && fr.den().buffers[b].alloc
        != AllocId(a as nat)
}

/// Parameter `p` is not the one to avoid.
spec fn param_ok(av: Avoid, p: ParamId) -> bool {
    av matches Avoid::Param(n) ==> p != ParamId(n as nat)
}

/// The affine term reads nothing to avoid.
spec fn affine_ok(fr: FrameData, av: Avoid, a: Affine) -> bool {
    &&& forall|p: ParamId| #[trigger] affine_uses_param(a, p) ==> param_ok(av, p)
    &&& forall|b: BufferId| #[trigger] affine_uses_buffer(a, b) ==> buffer_ok(fr, av, b)
}

/// The view touches and reads nothing to avoid.
spec fn view_ok(fr: FrameData, av: Avoid, v: View) -> bool {
    &&& forall|p: ParamId| #[trigger] view_uses_param(v, p) ==> param_ok(av, p)
    &&& forall|b: BufferId| #[trigger] view_touches(v, b) ==> buffer_ok(fr, av, b)
}

/// The launch gets and reads nothing to avoid.
spec fn launch_ok(fr: FrameData, av: Avoid, l: Launch) -> bool {
    &&& forall|p: ParamId| #[trigger] launch_uses_param(l, p) ==> param_ok(av, p)
    &&& forall|b: BufferId| #[trigger] launch_gets(l, b) ==> buffer_ok(fr, av, b)
}

/// Event `e` uses nothing to avoid.
spec fn event_ok(fr: FrameData, av: Avoid, e: AtomicEvent) -> bool {
    &&& forall|p: ParamId| #[trigger] event_uses_param(e, p) ==> param_ok(av, p)
    &&& forall|b: BufferId| #[trigger] event_uses_buffer(e, b) ==> buffer_ok(fr, av, b)
}

/// Every buffer event `e` uses is in another allocation than `b`.
spec fn buffer_apart(f: ArgFrame, e: AtomicEvent, b: BufferId) -> bool {
    forall|b2: BufferId| #[trigger] event_uses_buffer(e, b2) ==> other_alloc(f, b, b2)
}

/// The guarded term loads a word of `b`: its own or a guard's.
spec fn family_loads(gs: Seq<Affine>, v: Affine, b: BufferId) -> bool {
    affine_uses_buffer(v, b) || exists|k: int|
        0 <= k < gs.len() && affine_uses_buffer(#[trigger] gs[k], b)
}

/// The guarded term over a box reads parameter `p`: in a bound, a guard or itself.
spec fn family_names(bs: Seq<Linear>, gs: Seq<Affine>, v: Affine, p: ParamId) -> bool {
    (exists|k: int| 0 <= k < bs.len() && linear_uses_param(#[trigger] bs[k], p)) || (exists|k: int|
        0 <= k < gs.len() && affine_uses_param(#[trigger] gs[k], p)) || affine_uses_param(v, p)
}

/// Event `e` uses no buffer of an allocation that the family loads a word of, and no parameter that
/// the family reads.
spec fn family_unused(
    f: ArgFrame,
    e: AtomicEvent,
    bs: Seq<Linear>,
    gs: Seq<Affine>,
    v: Affine,
) -> bool {
    &&& forall|b: BufferId| #[trigger] family_loads(gs, v, b) ==> buffer_apart(f, e, b)
    &&& forall|p: ParamId| #[trigger] family_names(bs, gs, v, p) ==> !event_uses_param(e, p)
}

/// No view of the list loads a memory word.
spec fn no_words(vs: Seq<View>) -> bool {
    forall|k: int, b: BufferId| 0 <= k < vs.len() ==> !#[trigger] view_loads(vs[k], b)
}

/// Event `e` passes in a plan with frame `fr`.
#[verifier::opaque]
spec fn event_plain(fr: FrameData, e: EventData) -> bool {
    &&& forall|x: int|
        0 <= x < e.int_pre@.len() ==> args_fact_data(fr, #[trigger] e.int_pre@[x]) || (!(
        e.int_pre@[x].den() is Stores) && key_only_fact(fr.den(), e.den(), e.int_pre@[x].den()))
    &&& no_words(views_den(e.reads@)) && no_words(views_den(e.writes@))
    &&& e.int_post@.len() == 0
}

/// Every collective of contract `k` passes.
#[verifier::opaque]
spec fn contract_plain(fr: FrameData, k: ContractData) -> bool {
    forall|j: int|
        0 <= j < k.events@.len() && (#[trigger] k.events@[j]).launches@.len() > 1 ==> event_plain(
            fr,
            k.events@[j],
        )
}

/// Every unit of plan `q` passes.
#[verifier::opaque]
spec fn plan_plain(d: DeploymentData, q: int) -> bool {
    forall|u: int|
        0 <= u < d.plans@[q].units@.len() ==> contract_plain(
            d.plans@[q].frame,
            d.contracts@[(#[trigger] d.plans@[q].units@[u]).contract.0 as int],
        )
}

// ---------------------------------------------------------------- One walk of the event
/// Buffer `b` is not of the allocation to avoid.
fn check_buffer_avoids(fr: &FrameData, av: Avoid, b: u64) -> (ok: bool)
    ensures
        ok ==> buffer_ok(*fr, av, BufferId(b as nat)),
{
    proof {
        reveal(FrameData::den);
    }
    match av {
        Avoid::Param(_) => true,
        Avoid::Alloc(a) => {
            if b >= fr.buffers.len() as u64 {
                return false;
            }
            assert(fr.den().buffers[BufferId(b as nat)] == fr.buffers@[b as int].den());
            if fr.buffers[b as usize].alloc == a {
                return false;
            }
            true
        },
    }
}

/// Parameter `p` is not the one to avoid.
fn check_param_avoids(av: Avoid, p: u64) -> (ok: bool)
    ensures
        ok ==> param_ok(av, ParamId(p as nat)),
{
    if let Avoid::Param(n) = av {
        if p == n {
            return false;
        }
    }
    true
}

/// The linear term does not read the parameter to avoid.
fn check_linear_avoids(av: Avoid, l: &LinearData, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> forall|p: ParamId| #[trigger] linear_uses_param(l.den(), p) ==> param_ok(av, p),
{
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len(),
            forall|k: int, p: ParamId|
                0 <= k < i && (#[trigger] l.den().terms[k]).1 == Var::Param(p)
                    ==> #[trigger] param_ok(av, p),
        decreases l.terms@.len() - i,
    {
        count(steps, 1);
        assert(l.den().terms[i as int] == (
            l.terms@[i as int].0 as int,
            l.terms@[i as int].1.den(),
        ));
        if let VarData::Param(p) = &l.terms[i].1 {
            if !check_param_avoids(av, p.0) {
                return false;
            }
        }
        i += 1;
    }
    let mut s: usize = 0;
    while s < l.stride_terms.len()
        invariant
            s <= l.stride_terms@.len(),
            forall|k: int| 0 <= k < s ==> param_ok(av, (#[trigger] l.den().stride_terms[k]).1),
        decreases l.stride_terms@.len() - s,
    {
        count(steps, 1);
        assert(l.den().stride_terms[s as int] == (
            DimId(l.stride_terms@[s as int].0 as nat),
            ParamId(l.stride_terms@[s as int].1 as nat),
        ));
        if !check_param_avoids(av, l.stride_terms[s].1) {
            return false;
        }
        s += 1;
    }
    true
}

/// The affine term reads nothing to avoid.
fn check_affine_avoids(fr: &FrameData, av: Avoid, a: &AffineData, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> affine_ok(*fr, av, a.den()),
{
    if !check_linear_avoids(av, &a.linear, steps) {
        return false;
    }
    let mut k: usize = 0;
    while k < a.words.len()
        invariant
            k <= a.words@.len(),
            forall|i: int|
                0 <= i < k ==> buffer_ok(*fr, av, (#[trigger] a.den().words[i]).1.buffer),
            forall|i: int, p: ParamId|
                0 <= i < k && #[trigger] linear_uses_param(a.den().words[i].1.index, p)
                    ==> param_ok(av, p),
        decreases a.words@.len() - k,
    {
        assert(a.den().words[k as int] == (
            a.words@[k as int].0 as int,
            a.words@[k as int].1.den(),
        ));
        let w = &a.words[k].1;
        if !check_buffer_avoids(fr, av, w.buffer.0) || !check_linear_avoids(av, &w.index, steps) {
            return false;
        }
        k += 1;
    }
    true
}

/// No term of `ts` reads anything to avoid.
fn check_affines_avoid(fr: &FrameData, av: Avoid, ts: &[AffineData], steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> forall|k: int|
            0 <= k < affines_den(ts@).len() ==> affine_ok(*fr, av, #[trigger] affines_den(ts@)[k]),
{
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            i <= ts@.len(),
            forall|k: int| 0 <= k < i ==> affine_ok(*fr, av, #[trigger] affines_den(ts@)[k]),
        decreases ts@.len() - i,
    {
        assert(affines_den(ts@)[i as int] == ts@[i as int].den());
        if !check_affine_avoids(fr, av, &ts[i], steps) {
            return false;
        }
        i += 1;
    }
    true
}

/// No cell of `cs` lies in a buffer to avoid, and no offset reads anything to avoid.
fn check_cells_avoid(fr: &FrameData, av: Avoid, cs: &[CellData], steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> forall|k: int|
            0 <= k < cells_den(cs@).len() ==> buffer_ok(
                *fr,
                av,
                (#[trigger] cells_den(cs@)[k]).buffer,
            ) && affine_ok(*fr, av, cells_den(cs@)[k].offset),
{
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len(),
            forall|k: int|
                0 <= k < i ==> buffer_ok(*fr, av, (#[trigger] cells_den(cs@)[k]).buffer)
                    && affine_ok(*fr, av, cells_den(cs@)[k].offset),
        decreases cs@.len() - i,
    {
        assert(cells_den(cs@)[i as int] == cs@[i as int].den());
        if !check_buffer_avoids(fr, av, cs[i].buffer.0) || !check_affine_avoids(
            fr,
            av,
            &cs[i].offset,
            steps,
        ) {
            return false;
        }
        i += 1;
    }
    true
}

/// The view touches and reads nothing to avoid.
fn check_view_avoids(fr: &FrameData, av: Avoid, v: &ViewData, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> view_ok(*fr, av, v.den()),
{
    let mut i: usize = 0;
    while i < v.bounds.len()
        invariant
            i <= v.bounds@.len(),
            forall|k: int, p: ParamId|
                0 <= k < i && #[trigger] linear_uses_param(linears_den(v.bounds@)[k], p)
                    ==> param_ok(av, p),
        decreases v.bounds@.len() - i,
    {
        assert(linears_den(v.bounds@)[i as int] == v.bounds@[i as int].den());
        if !check_linear_avoids(av, &v.bounds[i], steps) {
            return false;
        }
        i += 1;
    }
    let ok = check_linear_avoids(av, &v.lane, steps) && check_affines_avoid(
        fr,
        av,
        &v.guards,
        steps,
    ) && check_cells_avoid(fr, av, &v.cells, steps) && check_cells_avoid(
        fr,
        av,
        &v.write_units,
        steps,
    );
    proof {
        reveal(ViewData::den);
        reveal(view_uses_param);
    }
    ok
}

/// No view of `vs` touches or reads anything to avoid.
fn check_views_avoid(fr: &FrameData, av: Avoid, vs: &[ViewData], steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> forall|k: int|
            0 <= k < views_den(vs@).len() ==> view_ok(*fr, av, #[trigger] views_den(vs@)[k]),
{
    let mut i: usize = 0;
    while i < vs.len()
        invariant
            i <= vs@.len(),
            forall|k: int| 0 <= k < i ==> view_ok(*fr, av, #[trigger] views_den(vs@)[k]),
        decreases vs@.len() - i,
    {
        assert(views_den(vs@)[i as int] == vs@[i as int].den());
        if !check_view_avoids(fr, av, &vs[i], steps) {
            return false;
        }
        i += 1;
    }
    true
}

/// The argument gets and reads nothing to avoid.
spec fn slot_ok(fr: FrameData, av: Avoid, s: ArgSlot) -> bool {
    match s {
        ArgSlot::Ptr { buffer, offset } => buffer_ok(fr, av, buffer) && affine_ok(fr, av, offset),
        ArgSlot::Scalar { value, .. } => affine_ok(fr, av, value),
        ArgSlot::Null => true,
    }
}

/// The argument gets and reads nothing to avoid.
fn check_argument_avoids(fr: &FrameData, av: Avoid, a: &ArgData, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> slot_ok(*fr, av, a.den()),
{
    match a {
        ArgData::Ptr { buffer, offset } => check_buffer_avoids(fr, av, buffer.0)
            && check_affine_avoids(fr, av, offset, steps),
        ArgData::Scalar { value, width: _ } => check_affine_avoids(fr, av, value, steps),
        ArgData::Null => true,
    }
}

/// The launch gets and reads nothing to avoid.
fn check_launch_avoids(fr: &FrameData, av: Avoid, l: &LaunchData, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> launch_ok(*fr, av, l.den()),
{
    if !check_affines_avoid(fr, av, &l.grid, steps) || !check_affines_avoid(
        fr,
        av,
        &l.block,
        steps,
    ) {
        return false;
    }
    proof {
        lemma_launch_parts(*l);
    }
    let mut s: usize = 0;
    while s < l.args.len()
        invariant
            s <= l.args@.len(),
            l.den().slots.len() == l.args@.len(),
            forall|x: int|
                0 <= x < l.args@.len() ==> #[trigger] l.den().slots[x] == l.args@[x].den(),
            forall|x: int| 0 <= x < s ==> slot_ok(*fr, av, #[trigger] l.den().slots[x]),
        decreases l.args@.len() - s,
    {
        assert(l.den().slots[s as int] == l.args@[s as int].den());
        if !check_argument_avoids(fr, av, &l.args[s], steps) {
            return false;
        }
        s += 1;
    }
    proof {
        reveal(launch_gets);
        reveal(launch_uses_param);
    }
    true
}

/// Event `e` uses nothing to avoid.
fn check_event_avoids(fr: &FrameData, av: Avoid, e: &EventData, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> event_ok(*fr, av, e.den()),
{
    if !check_views_avoid(fr, av, &e.reads, steps) || !check_views_avoid(fr, av, &e.writes, steps) {
        return false;
    }
    proof {
        lemma_event_parts(*e);
    }
    let mut l: usize = 0;
    while l < e.launches.len()
        invariant
            l <= e.launches@.len(),
            e.den().launches.len() == e.launches@.len(),
            forall|x: int|
                0 <= x < e.launches@.len() ==> #[trigger] e.den().launches[x]
                    == e.launches@[x].den(),
            forall|x: int| 0 <= x < l ==> launch_ok(*fr, av, #[trigger] e.den().launches[x]),
        decreases e.launches@.len() - l,
    {
        assert(e.den().launches[l as int] == e.launches@[l as int].den());
        if !check_launch_avoids(fr, av, &e.launches[l], steps) {
            return false;
        }
        l += 1;
    }
    proof {
        reveal(event_uses_buffer);
        reveal(event_uses_param);
    }
    true
}

// ---------------------------------------------------------------- A fact for names only
/// Event `e` reads no parameter that the linear term reads.
fn check_linear_unused(fr: &FrameData, e: &EventData, l: &LinearData, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> forall|p: ParamId| #[trigger]
            linear_uses_param(l.den(), p) ==> !event_uses_param(e.den(), p),
{
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len(),
            forall|k: int, p: ParamId|
                0 <= k < i && (#[trigger] l.den().terms[k]).1 == Var::Param(p)
                    ==> !#[trigger] event_uses_param(e.den(), p),
        decreases l.terms@.len() - i,
    {
        assert(l.den().terms[i as int] == (
            l.terms@[i as int].0 as int,
            l.terms@[i as int].1.den(),
        ));
        if let VarData::Param(p) = &l.terms[i].1 {
            if !check_event_avoids(fr, Avoid::Param(p.0), e, steps) {
                return false;
            }
            assert(!param_ok(Avoid::Param(p.0), ParamId(p.0 as nat)));
        }
        i += 1;
    }
    let mut s: usize = 0;
    while s < l.stride_terms.len()
        invariant
            s <= l.stride_terms@.len(),
            forall|k: int|
                0 <= k < s ==> !event_uses_param(e.den(), (#[trigger] l.den().stride_terms[k]).1),
        decreases l.stride_terms@.len() - s,
    {
        assert(l.den().stride_terms[s as int] == (
            DimId(l.stride_terms@[s as int].0 as nat),
            ParamId(l.stride_terms@[s as int].1 as nat),
        ));
        let p = l.stride_terms[s].1;
        if !check_event_avoids(fr, Avoid::Param(p), e, steps) {
            return false;
        }
        assert(!param_ok(Avoid::Param(p), ParamId(p as nat)));
        s += 1;
    }
    true
}

/// Event `e` uses no buffer of `b`'s allocation.
fn check_buffer_apart(fr: &FrameData, e: &EventData, b: u64, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> buffer_apart(fr.den(), e.den(), BufferId(b as nat)),
{
    if b >= fr.buffers.len() as u64 {
        return false;
    }
    let a = fr.buffers[b as usize].alloc;
    let ok = check_event_avoids(fr, Avoid::Alloc(a), e, steps);
    proof {
        reveal(FrameData::den);
        assert(fr.den().buffers[BufferId(b as nat)] == fr.buffers@[b as int].den());
        assert forall|b2: BufferId|
            ok && #[trigger] event_uses_buffer(e.den(), b2) implies other_alloc(
            fr.den(),
            BufferId(b as nat),
            b2,
        ) by {
            assert(buffer_ok(*fr, Avoid::Alloc(a), b2));
        }
    }
    ok
}

/// Event `e` uses no buffer of an allocation that the affine term loads a word of, and no parameter
/// that it reads.
fn check_affine_unused(fr: &FrameData, e: &EventData, a: &AffineData, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> (forall|b: BufferId| #[trigger]
            affine_uses_buffer(a.den(), b) ==> buffer_apart(fr.den(), e.den(), b)) && forall|
            p: ParamId,
        | #[trigger]
            affine_uses_param(a.den(), p) ==> !event_uses_param(e.den(), p),
{
    if !check_linear_unused(fr, e, &a.linear, steps) {
        return false;
    }
    let mut k: usize = 0;
    while k < a.words.len()
        invariant
            k <= a.words@.len(),
            forall|i: int|
                0 <= i < k ==> buffer_apart(
                    fr.den(),
                    e.den(),
                    (#[trigger] a.den().words[i]).1.buffer,
                ),
            forall|i: int, p: ParamId|
                0 <= i < k && #[trigger] linear_uses_param(a.den().words[i].1.index, p)
                    ==> !event_uses_param(e.den(), p),
        decreases a.words@.len() - k,
    {
        assert(a.den().words[k as int] == (
            a.words@[k as int].0 as int,
            a.words@[k as int].1.den(),
        ));
        let w = &a.words[k].1;
        if !check_buffer_apart(fr, e, w.buffer.0, steps) || !check_linear_unused(
            fr,
            e,
            &w.index,
            steps,
        ) {
            return false;
        }
        k += 1;
    }
    true
}

/// Event `e` uses nothing that the family reads (`family_unused`).
fn check_family_unused(
    fr: &FrameData,
    e: &EventData,
    bs: &[LinearData],
    gs: &[AffineData],
    v: &AffineData,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> family_unused(fr.den(), e.den(), linears_den(bs@), affines_den(gs@), v.den()),
{
    if !check_affine_unused(fr, e, v, steps) {
        return false;
    }
    let mut i: usize = 0;
    while i < bs.len()
        invariant
            i <= bs@.len(),
            forall|k: int, p: ParamId|
                0 <= k < i && #[trigger] linear_uses_param(linears_den(bs@)[k], p)
                    ==> !event_uses_param(e.den(), p),
        decreases bs@.len() - i,
    {
        assert(linears_den(bs@)[i as int] == bs@[i as int].den());
        if !check_linear_unused(fr, e, &bs[i], steps) {
            return false;
        }
        i += 1;
    }
    let mut g: usize = 0;
    while g < gs.len()
        invariant
            g <= gs@.len(),
            forall|k: int, b: BufferId|
                0 <= k < g && #[trigger] affine_uses_buffer(affines_den(gs@)[k], b)
                    ==> buffer_apart(fr.den(), e.den(), b),
            forall|k: int, p: ParamId|
                0 <= k < g && #[trigger] affine_uses_param(affines_den(gs@)[k], p)
                    ==> !event_uses_param(e.den(), p),
        decreases gs@.len() - g,
    {
        assert(affines_den(gs@)[g as int] == gs@[g as int].den());
        if !check_affine_unused(fr, e, &gs[g], steps) {
            return false;
        }
        g += 1;
    }
    true
}

/// A buffer that the family loads a word of, if it loads one.
fn find_loaded_buffer(gs: &[AffineData], v: &AffineData, steps: &mut u64) -> (r: Option<u64>)
    ensures
        r matches Some(b) ==> family_loads(affines_den(gs@), v.den(), BufferId(b as nat)),
{
    if !v.words.is_empty() {
        let b = v.words[0].1.buffer.0;
        assert(v.den().words[0] == (v.words@[0].0 as int, v.words@[0].1.den()));
        assert(affine_uses_buffer(v.den(), BufferId(b as nat)));
        return Some(b);
    }
    let mut i: usize = 0;
    while i < gs.len()
        invariant
            i <= gs@.len(),
        decreases gs@.len() - i,
    {
        count(steps, 1);
        if !gs[i].words.is_empty() {
            let b = gs[i].words[0].1.buffer.0;
            proof {
                let a = affines_den(gs@)[i as int];
                assert(a == gs@[i as int].den());
                assert(a.words[0] == (
                    gs@[i as int].words@[0].0 as int,
                    gs@[i as int].words@[0].1.den(),
                ));
                assert(affine_uses_buffer(a, BufferId(b as nat)));
            }
            return Some(b);
        }
        i += 1;
    }
    None
}

/// Fact `f` is about one family: it loads what the family loads, and reads no parameter that the
/// family does not.
spec fn fact_is(f: MemAssert, bs: Seq<Linear>, gs: Seq<Affine>, v: Affine) -> bool {
    &&& forall|b: BufferId| #[trigger] fact_loads(f, b) == family_loads(gs, v, b)
    &&& forall|p: ParamId| #[trigger] assert_uses_param(f, p) ==> family_names(bs, gs, v, p)
}

/// What an `AllHold` fact loads and reads is what its family does.
proof fn lemma_all_hold_is(rank: nat, bounds: Seq<Linear>, guards: Seq<Affine>, conclusion: Affine)
    ensures
        fact_is(
            MemAssert::AllHold { rank, bounds, guards, conclusion },
            bounds,
            guards,
            conclusion,
        ),
{
    let f = MemAssert::AllHold { rank, bounds, guards, conclusion };
    assert(f is AllHold && f->AllHold_guards == guards && f->AllHold_conclusion == conclusion);
    assert forall|b: BufferId| #[trigger] family_loads(guards, conclusion, b) implies fact_loads(
        f,
        b,
    ) by {
        if affine_uses_buffer(conclusion, b) {
            assert(affine_uses_buffer(f->AllHold_conclusion, b));
        } else {
            let k = choose|k: int|
                0 <= k < guards.len() && affine_uses_buffer(#[trigger] guards[k], b);
            assert(affine_uses_buffer(f->AllHold_guards[k], b));
        }
    }
    assert forall|b: BufferId| #[trigger] fact_loads(f, b) implies family_loads(
        guards,
        conclusion,
        b,
    ) by {
        if !affine_uses_buffer(conclusion, b) {
            let k = choose|k: int|
                0 <= k < guards.len() && affine_uses_buffer(#[trigger] guards[k], b);
            assert(affine_uses_buffer(guards[k], b));
        }
    }
    assert forall|p: ParamId| #[trigger] assert_uses_param(f, p) implies family_names(
        bounds,
        guards,
        conclusion,
        p,
    ) by {
        if !affine_uses_param(conclusion, p) {
            if exists|k: int| 0 <= k < bounds.len() && linear_uses_param(#[trigger] bounds[k], p) {
                let k = choose|k: int|
                    0 <= k < bounds.len() && linear_uses_param(#[trigger] bounds[k], p);
                assert(linear_uses_param(bounds[k], p));
            } else {
                let k = choose|k: int|
                    0 <= k < guards.len() && affine_uses_param(#[trigger] guards[k], p);
                assert(affine_uses_param(guards[k], p));
            }
        }
    }
}

/// What a `Distinct` fact loads and reads is what its family does.
proof fn lemma_distinct_is(rank: nat, bounds: Seq<Linear>, guards: Seq<Affine>, value: Affine)
    ensures
        fact_is(MemAssert::Distinct { rank, bounds, guards, value }, bounds, guards, value),
{
    let f = MemAssert::Distinct { rank, bounds, guards, value };
    assert(f is Distinct && f->Distinct_guards == guards && f->Distinct_value == value);
    assert forall|b: BufferId| #[trigger] family_loads(guards, value, b) implies fact_loads(
        f,
        b,
    ) by {
        if affine_uses_buffer(value, b) {
            assert(affine_uses_buffer(f->Distinct_value, b));
        } else {
            let k = choose|k: int|
                0 <= k < guards.len() && affine_uses_buffer(#[trigger] guards[k], b);
            assert(affine_uses_buffer(f->Distinct_guards[k], b));
        }
    }
    assert forall|b: BufferId| #[trigger] fact_loads(f, b) implies family_loads(
        guards,
        value,
        b,
    ) by {
        if !affine_uses_buffer(value, b) {
            let k = choose|k: int|
                0 <= k < guards.len() && affine_uses_buffer(#[trigger] guards[k], b);
            assert(affine_uses_buffer(guards[k], b));
        }
    }
    assert forall|p: ParamId| #[trigger] assert_uses_param(f, p) implies family_names(
        bounds,
        guards,
        value,
        p,
    ) by {
        if !affine_uses_param(value, p) {
            if exists|k: int| 0 <= k < bounds.len() && linear_uses_param(#[trigger] bounds[k], p) {
                let k = choose|k: int|
                    0 <= k < bounds.len() && linear_uses_param(#[trigger] bounds[k], p);
                assert(linear_uses_param(bounds[k], p));
            } else {
                let k = choose|k: int|
                    0 <= k < guards.len() && affine_uses_param(#[trigger] guards[k], p);
                assert(affine_uses_param(guards[k], p));
            }
        }
    }
}

/// A family that loads a word (of `w`), of which the event uses nothing: a fact about it alone is
/// for names only.
proof fn lemma_name_fact(
    fr: ArgFrame,
    e: AtomicEvent,
    f: MemAssert,
    bs: Seq<Linear>,
    gs: Seq<Affine>,
    v: Affine,
    w: BufferId,
)
    requires
        fact_is(f, bs, gs, v),
        family_loads(gs, v, w),
        family_unused(fr, e, bs, gs, v),
    ensures
        key_only_fact(fr, e, f),
{
    reveal(key_only_fact);
    assert(fact_loads(f, w));
    assert forall|b: BufferId, b2: BufferId| #[trigger]
        fact_loads(f, b) && #[trigger] event_uses_buffer(e, b2) implies other_alloc(fr, b, b2) by {
        assert(buffer_apart(fr, e, b));
    }
}

/// The same of an `Apart` fact, about two families, one of which loads a word (of `w`).
proof fn lemma_name_apart(fr: ArgFrame, e: AtomicEvent, l: Family, r: Family, w: BufferId)
    requires
        family_loads(l.guards, l.value, w) || family_loads(r.guards, r.value, w),
        family_unused(fr, e, l.bounds, l.guards, l.value),
        family_unused(fr, e, r.bounds, r.guards, r.value),
    ensures
        key_only_fact(fr, e, MemAssert::Apart { left: l, right: r }),
{
    reveal(key_only_fact);
    reveal(family_uses_param);
    let f = MemAssert::Apart { left: l, right: r };
    assert forall|b: BufferId| #[trigger]
        fact_loads(f, b) == (family_loads(l.guards, l.value, b) || family_loads(
            r.guards,
            r.value,
            b,
        )) by {}
    assert forall|p: ParamId| #[trigger]
        assert_uses_param(f, p) == (family_names(l.bounds, l.guards, l.value, p) || family_names(
            r.bounds,
            r.guards,
            r.value,
            p,
        )) by {}
    assert(fact_loads(f, w));
    assert forall|b: BufferId, b2: BufferId| #[trigger]
        fact_loads(f, b) && #[trigger] event_uses_buffer(e, b2) implies other_alloc(fr, b, b2) by {
        assert(buffer_apart(fr, e, b));
    }
}

/// Fact `f` of event `e` is for names only (`key_only_fact`).
fn check_fact_unused(fr: &FrameData, e: &EventData, f: &AssertData, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> !(f.den() is Stores) && key_only_fact(fr.den(), e.den(), f.den()),
{
    proof {
        reveal(AssertData::den);
    }
    match f {
        AssertData::AllHold { rank, bounds, guards, conclusion } => match find_loaded_buffer(
            guards,
            conclusion,
            steps,
        ) {
            Some(w) => {
                let ok = check_family_unused(fr, e, bounds, guards, conclusion, steps);
                proof {
                    if ok {
                        lemma_all_hold_is(
                            *rank as nat,
                            linears_den(bounds@),
                            affines_den(guards@),
                            conclusion.den(),
                        );
                        lemma_name_fact(
                            fr.den(),
                            e.den(),
                            f.den(),
                            linears_den(bounds@),
                            affines_den(guards@),
                            conclusion.den(),
                            BufferId(w as nat),
                        );
                    }
                }
                ok
            },
            None => false,
        },
        AssertData::Distinct { rank, bounds, guards, value } => match find_loaded_buffer(
            guards,
            value,
            steps,
        ) {
            Some(w) => {
                let ok = check_family_unused(fr, e, bounds, guards, value, steps);
                proof {
                    if ok {
                        lemma_distinct_is(
                            *rank as nat,
                            linears_den(bounds@),
                            affines_den(guards@),
                            value.den(),
                        );
                        lemma_name_fact(
                            fr.den(),
                            e.den(),
                            f.den(),
                            linears_den(bounds@),
                            affines_den(guards@),
                            value.den(),
                            BufferId(w as nat),
                        );
                    }
                }
                ok
            },
            None => false,
        },
        AssertData::Apart { left, right } => {
            let word = match find_loaded_buffer(&left.guards, &left.value, steps) {
                Some(w) => Some(w),
                None => find_loaded_buffer(&right.guards, &right.value, steps),
            };
            match word {
                Some(w) => {
                    let ok = check_family_unused(
                        fr,
                        e,
                        &left.bounds,
                        &left.guards,
                        &left.value,
                        steps,
                    ) && check_family_unused(
                        fr,
                        e,
                        &right.bounds,
                        &right.guards,
                        &right.value,
                        steps,
                    );
                    proof {
                        if ok {
                            lemma_name_apart(
                                fr.den(),
                                e.den(),
                                left.den(),
                                right.den(),
                                BufferId(w as nat),
                            );
                        }
                    }
                    ok
                },
                None => false,
            }
        },
        AssertData::Stores { .. } => false,
    }
}

/// The first entry fact of `e` that neither follows from the parameter ranges nor is for names
/// only.
fn first_bad_fact(fr: &FrameData, e: &EventData, steps: &mut u64) -> (r: Option<usize>)
    ensures
        r is None ==> forall|x: int|
            0 <= x < e.int_pre@.len() ==> args_fact_data(*fr, #[trigger] e.int_pre@[x]) || (!(
            e.int_pre@[x].den() is Stores) && key_only_fact(
                fr.den(),
                e.den(),
                e.int_pre@[x].den(),
            )),
{
    let mut x: usize = 0;
    while x < e.int_pre.len()
        invariant
            x <= e.int_pre@.len(),
            forall|i: int|
                0 <= i < x ==> args_fact_data(*fr, #[trigger] e.int_pre@[i]) || (!(
                e.int_pre@[i].den() is Stores) && key_only_fact(
                    fr.den(),
                    e.den(),
                    e.int_pre@[i].den(),
                )),
        decreases e.int_pre@.len() - x,
    {
        if !check_args_fact(fr, &e.int_pre[x], steps) && !check_fact_unused(
            fr,
            e,
            &e.int_pre[x],
            steps,
        ) {
            return Some(x);
        }
        x += 1;
    }
    None
}

// ---------------------------------------------------------------- Views that read no word
/// No offset of the cells loads a word.
fn check_offsets_wordless(cs: &[CellData], steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> forall|k: int|
            0 <= k < cells_den(cs@).len() ==> (#[trigger] cells_den(cs@)[k]).offset.words.len()
                == 0,
{
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] cells_den(cs@)[k]).offset.words.len() == 0,
        decreases cs@.len() - i,
    {
        count(steps, 1);
        assert(cells_den(cs@)[i as int] == cs@[i as int].den());
        if !cs[i].offset.words.is_empty() {
            return false;
        }
        i += 1;
    }
    true
}

/// The first view of `vs` that loads a word.
fn first_word_view(vs: &[ViewData], steps: &mut u64) -> (r: Option<usize>)
    ensures
        r is None ==> no_words(views_den(vs@)),
{
    let mut i: usize = 0;
    while i < vs.len()
        invariant
            i <= vs@.len(),
            forall|k: int, b: BufferId| 0 <= k < i ==> !#[trigger] view_loads(views_den(vs@)[k], b),
        decreases vs@.len() - i,
    {
        let v = &vs[i];
        proof {
            lemma_view_den(*v);
            assert(views_den(vs@)[i as int] == v.den());
        }
        if !check_wordless(&v.guards, steps) || !check_offsets_wordless(&v.cells, steps)
            || !check_offsets_wordless(&v.write_units, steps) {
            return Some(i);
        }
        i += 1;
    }
    None
}

// ---------------------------------------------------------------- The check
/// Collective `e` passes; else why, and the fact or the view.
fn check_event_joint_plain(fr: &FrameData, e: &EventData, steps: &mut u64) -> (r: Result<
    (),
    (&'static str, usize),
>)
    ensures
        r is Ok ==> event_plain(*fr, *e),
{
    proof {
        reveal(event_plain);
    }
    if let Some(x) = first_bad_fact(fr, e, steps) {
        return Err((CAUSE_JOINT_FACT, x));
    }
    if let Some(v) = first_word_view(&e.reads, steps) {
        return Err((CAUSE_JOINT_READ, v));
    }
    if let Some(v) = first_word_view(&e.writes, steps) {
        return Err((CAUSE_JOINT_WRITE, v));
    }
    if !e.int_post.is_empty() {
        return Err((CAUSE_JOINT_POST, 0));
    }
    Ok(())
}

/// Every collective of contract `k` passes; else a refusal at `site`.
fn check_contract_joints_plain(fr: &FrameData, k: &ContractData, site: Site, steps: &mut u64) -> (r:
    Result<(), Refusal>)
    ensures
        r is Ok ==> contract_plain(*fr, *k),
{
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
            forall|x: int|
                0 <= x < j && (#[trigger] k.events@[x]).launches@.len() > 1 ==> event_plain(
                    *fr,
                    k.events@[x],
                ),
        decreases k.events@.len() - j,
    {
        count(steps, 1);
        if k.events[j].launches.len() > 1 {
            if let Err((cause, x)) = check_event_joint_plain(fr, &k.events[j], steps) {
                return Err(
                    Refusal::Failed {
                        rule: Rule::Contract,
                        cause,
                        site,
                        values: vec![j as i64, x as i64],
                    },
                );
            }
        }
        j += 1;
    }
    proof {
        reveal(contract_plain);
    }
    Ok(())
}

/// Every unit of plan `q` passes.
fn check_plan_joints_plain(d: &DeploymentData, q: usize, steps: &mut u64) -> (r: Result<
    (),
    Refusal,
>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
    ensures
        r is Ok ==> plan_plain(*d, q as int),
{
    let p = &d.plans[q];
    let listed = d.contracts.len();
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            input_bounds_ok(*d),
            listed == d.contracts@.len(),
            q < d.plans@.len(),
            *p == d.plans@[q as int],
            u <= p.units@.len(),
            forall|x: int|
                0 <= x < u ==> contract_plain(
                    p.frame,
                    d.contracts@[(#[trigger] p.units@[x]).contract.0 as int],
                ),
        decreases p.units@.len() - u,
    {
        let c = p.units[u].contract;
        proof {
            lemma_bounds_unit(*d, q as int, u as int);
        }
        let site = Site {
            plan: Some(q as u64),
            unit: Some(UnitIx(u as u64)),
            contract: Some(c),
            ..Site::none()
        };
        check_contract_joints_plain(&p.frame, &d.contracts[c.0 as usize], site, steps)?;
        u += 1;
    }
    proof {
        reveal(plan_plain);
    }
    Ok(())
}

/// **Every collective of every plan is plain** (`joints_plain`). Linear in the plans' units and
/// their events, but for a fact that is for names only: the whole event is walked once for each
/// word and each parameter that it reads.
pub fn check_joints_plain(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    requires
        input_bounds_ok(*d),
    ensures
        r is Ok ==> joints_plain(d.den()),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            input_bounds_ok(*d),
            q <= d.plans@.len(),
            forall|x: int| 0 <= x < q ==> #[trigger] plan_plain(*d, x),
        decreases d.plans@.len() - q,
    {
        check_plan_joints_plain(d, q, steps)?;
        q += 1;
    }
    proof {
        lemma_joints(*d);
    }
    Ok(())
}

/// Every plan passes, so the deployment keeps the rule.
proof fn lemma_joints(d: DeploymentData)
    requires
        input_bounds_ok(d),
        forall|q: int| 0 <= q < d.plans@.len() ==> #[trigger] plan_plain(d, q),
    ensures
        joints_plain(d.den()),
{
    reveal(joints_plain);
    let dd = d.den();
    assert forall|q: nat, u: int, j: int| #[trigger]
        plan_event(dd, q, u, j) && q < dd.plans.len() && contract_of(
            dd,
            q,
            u,
        ).events[j].launches.len() > 1 implies joint_plain(
        dd,
        q,
        contract_of(dd, q, u).events[j],
    ) by {
        lemma_joint_at(d, q, u, j);
    }
}

/// One collective of the core's deployment, from the data's.
proof fn lemma_joint_at(d: DeploymentData, q: nat, u: int, j: int)
    requires
        input_bounds_ok(d),
        q < d.den().plans.len(),
        plan_plain(d, q as int),
        plan_event(d.den(), q, u, j),
        contract_of(d.den(), q, u).events[j].launches.len() > 1,
    ensures
        joint_plain(d.den(), q, contract_of(d.den(), q, u).events[j]),
{
    let dd = d.den();
    crate::devices::lemma_plan_den(d.plans@[q as int]);
    assert(dd.plans[q as int] == d.plans@[q as int].den());
    lemma_bounds_unit(d, q as int, u);
    lemma_unit_contract(d, q as int, u);
    let c = d.plans@[q as int].units@[u].contract.0;
    let (fr, k) = (d.plans@[q as int].frame, d.contracts@[c as int]);
    lemma_contract_den(k);
    let e = k.events@[j];
    lemma_event_parts(e);
    assert(contract_of(dd, q, u).events[j] == e.den());
    assert(event_plain(fr, e)) by {
        reveal(plan_plain);
        reveal(contract_plain);
        assert(contract_plain(fr, d.contracts@[d.plans@[q as int].units@[u].contract.0 as int]));
    }
    reveal(event_plain);
    assert forall|x: int| 0 <= x < e.den().int_pre.len() implies !((
    #[trigger] e.den().int_pre[x]) is Stores) && (args_fact(dd, q, e.den().int_pre[x])
        || key_only_fact(dd.plans[q as int].frame, e.den(), e.den().int_pre[x])) by {
        assert(e.den().int_pre[x] == e.int_pre@[x].den());
        if args_fact_data(fr, e.int_pre@[x]) {
            lemma_args_fact(dd, q, fr, e.int_pre@[x]);
        }
    }
    lemma_no_index_words(e.den().reads);
    lemma_no_index_words(e.den().writes);
    reveal(joint_plain);
}

} // verus!
