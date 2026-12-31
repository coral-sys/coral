//! **Where a value in a request's part of a buffer comes from**: the entry facts about what a
//! request keeps in its buffer part have their sources (`lemma_buffer_part_sourced`).
//!
//! A plan may keep something of a request in a part of a buffer that a parameter names. The engine
//! gives each request a buffer part and sets that parameter to it (`control/request_buffers.rs`).
//! An entry fact of a later record about such a value says that the part holds the rows of the
//! request's input, or the row of its last step. Each point of it was left by the last record of
//! the buffer part whose plan states the value.
//!
//! Records of other requests wrote in their own parts (`parts_kept`), and records without a buffer
//! part leave the allocation alone. The buffer part was this request's from the record that took
//! its input in. Each of its records since then passes the value on or leaves it alone, and may not
//! leave it alone if the value is its own to give (`buffer_parts_followed`). So the record that is
//! found covers the reader's point, names the same step, and has the value at the same place.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        reason = "ghost structs, which plain cargo keeps and no code builds"
    )
)]
use super::control::BufferUse;
use coral_runtime_table_checks::frame_names::last_step::OneRequestInvocation;
use coral_spec::model::graph::StepId;
use coral_spec::execution::memory::Point;
#[cfg(verus_keep_ghost)]
use {
    super::control::{BufferAssignment, left_by, lemma_left_by_records, uses_listed},
    super::values_in_memory::{
        FactPoint, alike, came_from, cell_alike, lemma_alike, record_misses,
    },
    super::sources::{each_came, lemma_each_came},
    coral_runtime_table_checks::frame_names::last_step::{
        InvocationBatch, last_step_names, lemma_last_step_names, lemma_target_of_key,
    },
    coral_runtime_table_checks::staged_facts::record_params::{ParamNames, param_is, rows_counted},
    coral_plan_ir::bounds::lemma_bounds_unit,
    coral_plan_verifier::accesses_in_frame::contracts_safe,
    coral_plan_analysis::contract_check::{contract_safe, event_safe, views_safe},
    coral_plan_ir::data::*,
    coral_plan_ir::facts::lemma_event_den,
    coral_plan_analysis::inside::{lemma_frame_params, lemma_view_fits_pre, view_fits},
    coral_plan_dataflow::kept_buffer_parts::*,
    coral_plan_dataflow::kept_stated::{is_write, leaves, same_cells, writes_in, written_buffer},
    coral_plan_units::key_forms::{KeyParts, is_const, is_var},
    coral_plan_dataflow::param_parts::*,
    coral_plan_analysis::ranges::params_in,
    coral_plan_analysis::room::at_box,
    coral_plan_analysis::reach_sound::{den_ok, lemma_den_terms},
    coral_plan_dataflow::request_plans::{by_request, computes},
    coral_plan_verifier::verify::readout_facts,
    coral_plan_analysis::view_own::{lemma_view_own, view_own},
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::unfinished_run::*,
    coral_spec::execution::run::*,
};
#[cfg(verus_keep_ghost)]
use {coral_theorems::execution::run::unfinished_run::*, coral_theorems::execution::run::*};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- What the session knows
/// The use that each record of the session's list made of a buffer part, if any, and the rows of
/// the request that it ran.
pub ghost struct BufferUseHistory {
    /// Each record's use of a buffer part (`uses_listed`).
    pub uses: Seq<Option<BufferUse>>,
    /// For a record with a use, the rows of its request.
    pub last_steps: Seq<OneRequestInvocation>,
    /// The step that loaded the weights.
    pub load_step: StepId,
}

/// The step that the record of a use ran.
// verus-lint: allow(no-new-open-spec): a number as a step
pub open spec fn step_of(u: BufferUse) -> Option<StepId> {
    match u.step {
        Some(z) => Some(StepId(z as nat)),
        None => None,
    }
}

/// **Named, from how the record is built** (`single`, `frame_names`; `lemma_buffer_part_record`).
/// Record `st`, which made use `u` of a buffer part, names the steps of the request's rows
/// `last_step`, and its parameters count them: `n.past.count` counts the input's rows,
/// `n.back.count` the steps before, and `s` is the buffer part. The plans' facts name these
/// parameters by number, the same in every plan.
#[verifier::opaque]
pub open spec fn buffer_part_record(
    st: PlanInvocation,
    u: BufferUse,
    last_step: OneRequestInvocation,
    load: StepId,
    n: KeyParts,
    s: u64,
) -> bool {
    &&& st.names == last_step_names(last_step, load) && last_step.last == step_of(u)
    &&& param_is(st.args.ints, n.past.count, last_step.input.len() as int)
    &&& param_is(
        st.args.ints,
        n.back.count,
        if last_step.back is Some {
            1
        } else {
            0
        },
    )
    &&& param_is(st.args.ints, s, u.buffer_part as int)
}

/// `buffer_part_record`, from the counts in the record's parameters (`counts_ok`), if verified
/// startup took the plan's own parameter as the one for the buffer part.
pub proof fn lemma_buffer_part_record(
    st: PlanInvocation,
    u: BufferUse,
    last_step: OneRequestInvocation,
    load: StepId,
    n: KeyParts,
    p: (ParamNames, int),
)
    requires
        st.names == last_step_names(last_step, load),
        last_step.last == step_of(u),
        rows_counted(p.0, st.args.ints, InvocationBatch::Last(last_step), p.1, u.buffer_part),
        p.0.counts_keys(n),
    ensures
        buffer_part_record(st, u, last_step, load, n, p.0.buffer_part),
{
    reveal(rows_counted);
    reveal(buffer_part_record);
}

/// **Named, from the buffer part table** (`lemma_buffer_part_held`). Record `k` runs a step of a
/// request in its buffer part. Before it, record `by.0` took the request's input in there, and
/// every later record that used the buffer part ran a step of the request, `by.1` the last. The
/// step that `k` continues from, if there is one, is the one that `by.1` ran.
#[verifier::opaque]
pub open spec fn buffer_part_held(w: BufferUseHistory, k: int, by: (int, int)) -> bool {
    let u = w.uses[k]->0;
    &&& 0 <= by.0 <= by.1 < k && w.uses[k] is Some && u.step is Some
    &&& w.uses[by.0] matches Some(a) && a.buffer_part == u.buffer_part && a.req == u.req
        && a.step is None
    &&& w.uses[by.1] matches Some(z) && z.buffer_part == u.buffer_part && z.req == u.req && (
    w.last_steps[k].back is Some ==> w.last_steps[k].back == step_of(z))
    &&& forall|m: int|
        by.0 < m < k && (#[trigger] w.uses[m]) is Some && w.uses[m]->0.buffer_part == u.buffer_part
            ==> w.uses[m]->0.req == u.req && w.uses[m]->0.step is Some && m <= by.1
}

/// `buffer_part_held`, from the buffer part table at the time when record `k` asked for its buffer
/// part (`place_of`). `t` is the table's entry for the buffer part.
pub proof fn lemma_buffer_part_held(
    w: BufferUseHistory,
    k: int,
    uses: Seq<BufferUse>,
    t: BufferAssignment,
    by: (int, int),
) -> (a: int)
    requires
        0 <= k < w.uses.len(),
        w.uses[k] matches Some(u) && u.step is Some && u.req == t.req && left_by(
            uses,
            u.buffer_part,
            t,
            by.0,
            by.1,
        ),
        uses_listed(uses, w.uses.take(k)),
        w.last_steps[k].back is Some ==> (t.step matches Some(b) && w.last_steps[k].back == Some(
            StepId(b as nat),
        )),
    ensures
        buffer_part_held(w, k, (a, t.last as int)),
{
    let (l, u) = (w.uses.take(k), w.uses[k]->0);
    let a = lemma_left_by_records(uses, l, u.buffer_part, t, by.0, by.1);
    assert(w.uses[a] == l[a] && w.uses[t.last as int] == l[t.last as int]);
    assert forall|m: int|
        a < m < k && (#[trigger] w.uses[m]) is Some && w.uses[m]->0.buffer_part
            == u.buffer_part implies w.uses[m]->0.req == u.req && w.uses[m]->0.step is Some && m
        <= t.last by {
        assert(l[m] == w.uses[m]);
    }
    reveal(buffer_part_held);
    a
}

/// **Named, from the homes** (`lemma_kept_base`, `lemma_kept_bytes`): the buffers of view `v` have
/// the same address and the same extent in both records. Every plan has these buffers, the one that
/// loads the weights too: the plan verifier's `kept_stated` (`same_buffers`).
#[verifier::opaque]
pub open spec fn kept_alike(
    d: Deployment,
    v: ViewData,
    st1: PlanInvocation,
    st0: PlanInvocation,
) -> bool {
    forall|c: int|
        0 <= c < v.cells@.len() ==> {
            let b = BufferId((#[trigger] v.cells@[c]).buffer.0 as nat);
            &&& st1.args.base.contains_key(b) == st0.args.base.contains_key(b) && st1.args.base[b]
                == st0.args.base[b]
            &&& buffer_bytes(st1.args, d.plans[st1.plan as int].frame, b) == buffer_bytes(
                st0.args,
                d.plans[st0.plan as int].frame,
                b,
            )
        }
}

/// Entry fact `x` of record `k`, as plan data.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn entry_data(dx: DeploymentData, r: Run, k: int, x: int) -> AssertData {
    dx.plans@[r.invocations[k].plan as int].entry@[x]
}

/// **Named: what the source of a fact about a request's part is made of**, for entry fact `at.1` of
/// record `at.0`.
///
/// It holds in an ordinary run, and in one whose later record failed half way, since it speaks only
/// of records up to `at.0`.
#[verifier::opaque]
pub open spec fn buffer_part_source_known(
    dx: DeploymentData,
    n: KeyParts,
    r: Run,
    w: BufferUseHistory,
    at: (int, int),
    by: (int, int),
) -> bool {
    let (k, x) = at;
    let a = entry_data(dx, r, k, x);
    &&& 0 <= k < r.invocations.len() && k < w.uses.len() && k < w.last_steps.len()
    &&& forall|m: int| 0 <= m <= k ==> (#[trigger] r.invocations[m]).plan < dx.plans@.len()
    &&& 0 <= x
        < dx.plans@[r.invocations[k].plan as int].entry@.len()
    // A record without a buffer part ran no plan of one-request records. One with a buffer part ran
    // such a plan, which computes exactly if the record ran a step.
    &&& forall|m: int|
        0 <= m <= k && (#[trigger] w.uses[m]) is None ==> !by_request(
            dx.plans@[r.invocations[m].plan as int],
        )
    &&& forall|m: int|
        0 <= m <= k ==> ((#[trigger] w.uses[m]) matches Some(u) ==> by_request(
            dx.plans@[r.invocations[m].plan as int],
        ) && (u.step is Some <==> computes(dx.plans@[r.invocations[m].plan as int]))
            && buffer_part_record(
            r.invocations[m],
            u,
            w.last_steps[m],
            w.load_step,
            n,
            buffer_part_param(a),
        ))
        // The buffer part was the request's since its input was taken in, and all its records since
        // then have that input.
    &&& buffer_part_held(w, k, by)
    &&& forall|m: int|
        by.0 <= m <= k && (#[trigger] w.uses[m]) is Some && w.uses[m]->0.req == w.uses[k]->0.req
            ==> w.last_steps[m].input
            == w.last_steps[k].input
    // Every record has the value's buffers at the same addresses.
    &&& a matches AssertData::Stores { view, .. } && forall|m: int|
        0 <= m <= k ==> kept_alike(dx.den(), view, r.invocations[k], #[trigger] r.invocations[m])
}

// ---------------------------------------------------------------- A byte that an event stores
/// Where a stored byte was written: the written cell `at` (unit, event, view, cell) and its point.
ghost struct Stored {
    at: (int, int, int, int),
    pt: Point,
}

/// Event `s.at.1` of unit `s.at.0` of the record writes byte `y` at point `s.pt` of cell `s.at.3`
/// of its view `s.at.2`, and the byte lies in that cell's buffer.
#[verifier::opaque]
spec fn stored_at(dx: DeploymentData, st: PlanInvocation, y: Addr, s: Stored) -> bool {
    let p = st.plan as int;
    let (v, c) = write_at(dx, p, s.at);
    let m = st.units[s.at.0].events[s.at.1].m0;
    &&& is_write(dx, p, s.at) && written_buffer(dx, p, s.at) == c.buffer.0
    &&& point_ok(m, st.args, v.den(), s.pt) && cell_bytes(m, st.args, s.pt, c.den()).contains(y)
    &&& c.buffer.0 < dx.plans@[p].frame.buffers@.len() && buffer_bytes(
        st.args,
        dx.den().plans[p].frame,
        BufferId(c.buffer.0 as nat),
    ).contains(y)
}

/// The plan in the data and the plan in the deployment agree, term by term.
proof fn lemma_dens(dx: DeploymentData, p: int, u: int, j: int)
    requires
        readout_facts(dx),
        0 <= p < dx.plans@.len(),
        0 <= u < dx.plans@[p].units@.len(),
    ensures
        ({
            let d = dx.den();
            let k = dx.contracts@[dx.plans@[p].units@[u].contract.0 as int];
            &&& dx.plans@[p].units@[u].contract.0 < dx.contracts@.len()
            &&& d.plans.len() == dx.plans@.len() && d.plans[p].units.len()
                == dx.plans@[p].units@.len()
            &&& d.plans[p].frame == dx.plans@[p].frame.den()
            &&& contract_of(d, p as nat, u).events.len() == k.events@.len()
            &&& (0 <= j < k.events@.len() ==> contract_of(d, p as nat, u).events[j]
                == k.events@[j].den())
        }),
{
    assert(den_ok(dx, p)) by {
        reveal(den_ok);
        assert forall|i: int| 0 <= i < dx.plans@[p].units@.len() implies (
        #[trigger] dx.plans@[p].units@[i]).contract.0 < dx.contracts@.len() by {
            lemma_bounds_unit(dx, p, i);
        }
    }
    lemma_bounds_unit(dx, p, u);
    lemma_den_terms(dx, p, u, j);
}

/// If an event's integer facts held, each of its write views stays in the buffers it names
/// (`contracts_safe`).
proof fn lemma_writes_own(d: Deployment, st: PlanInvocation, e: (int, int), i: int)
    requires
        contracts_safe(d),
        st.plan < d.plans.len() && 0 <= e.0 < d.plans[st.plan as int].units.len(),
        0 <= e.1 < contract_of(d, st.plan, e.0).events.len() && 0 <= i < contract_of(
            d,
            st.plan,
            e.0,
        ).events[e.1].writes.len(),
        args_ok(d, st.plan, st.args),
        ints_hold(
            contract_of(d, st.plan, e.0).events[e.1].int_pre,
            st.units[e.0].events[e.1].m0,
            st.args,
        ),
    ensures
        view_own(
            st.units[e.0].events[e.1].m0,
            st.args,
            d.plans[st.plan as int].frame,
            contract_of(d, st.plan, e.0).events[e.1].writes[i],
        ),
{
    let (m, f) = (st.units[e.0].events[e.1].m0, d.plans[st.plan as int].frame);
    reveal(contracts_safe);
    assert(contract_safe(d, st.plan, e.0 as nat));
    reveal(contract_safe);
    assert(event_safe(m, st.args, f, contract_of(d, st.plan, e.0 as nat as int).events[e.1]));
    reveal(views_safe);
}

/// A byte that a write view may store lies in one of its cells at some point, and in that cell's
/// buffer if the view stays in its buffers.
proof fn lemma_written_cell(m: Mem, args: Args, f: FrameData, v: ViewData, y: Addr) -> (pc: (
    Point,
    int,
))
    requires
        view_write_bytes(m, args, v.den()).contains(y),
        view_own(m, args, f.den(), v.den()),
    ensures
        point_ok(m, args, v.den(), pc.0) && 0 <= pc.1 < v.write_units@.len(),
        cell_bytes(m, args, pc.0, v.write_units@[pc.1].den()).contains(y),
        v.write_units@[pc.1].buffer.0 < f.buffers@.len(),
        buffer_bytes(args, f.den(), BufferId(v.write_units@[pc.1].buffer.0 as nat)).contains(y),
{
    let w = v.den();
    let pt = choose|pt: Point| #[trigger]
        point_ok(m, args, w, pt) && cells_bytes(m, args, pt, w.write_units).contains(y);
    let c = choose|c: int|
        0 <= c < w.write_units.len() && #[trigger] cell_bytes(
            m,
            args,
            pt,
            w.write_units[c],
        ).contains(y);
    assert(w.write_units.len() == v.write_units@.len() && w.write_units[c]
        == v.write_units@[c].den()) by {
        reveal(ViewData::den);
    }
    assert(w.write_units[c].buffer == BufferId(v.write_units@[c].buffer.0 as nat));
    reveal(view_own);
    reveal(FrameData::den);
    (pt, c)
}

/// **A byte that an event of a finished record stored was written through one of its plan's write
/// views**, inside that view's buffer.
proof fn lemma_stored(dx: DeploymentData, st: PlanInvocation, e: (int, int), y: Addr) -> (s: Stored)
    requires
        readout_facts(dx),
        invocation_physical(dx.den(), st),
        0 <= e.0 < st.units.len() && 0 <= e.1 < st.units[e.0].events.len(),
        st.units[e.0].events[e.1].stores.contains(y),
    ensures
        stored_at(dx, st, y, s),
{
    let (d, p, (u, j)) = (dx.den(), st.plan as int, e);
    let ev = st.units[u].events[j];
    assert(p < d.plans.len() && st.units.len() == d.plans[p].units.len() && st.units[u].events.len()
        == contract_of(d, st.plan, u).events.len()) by {
        reveal(invocation_physical);
    }
    assert(d.plans.len() == dx.plans@.len() && d.plans[p].units.len() == dx.plans@[p].units@.len())
        by {
        reveal(PlanData::den);
    }
    lemma_dens(dx, p, u, j);
    let ce = contract_of(d, st.plan, u).events[j];
    let ed = dx.contracts@[dx.plans@[p].units@[u].contract.0 as int].events@[j];
    assert(ints_hold(ce.int_pre, ev.m0, st.args) && ev.stores.subset_of(
        views_write_bytes(ev.m0, st.args, ce.writes),
    ) && args_ok(d, st.plan, st.args)) by {
        reveal(invocation_physical);
    }
    lemma_event_den(ed);
    let i = choose|i: int|
        0 <= i < ce.writes.len() && #[trigger] view_write_bytes(
            ev.m0,
            st.args,
            ce.writes[i],
        ).contains(y);
    let v = ed.writes@[i];
    assert(ce.writes[i] == v.den());
    assert(view_own(ev.m0, st.args, d.plans[p].frame, v.den())) by {
        lemma_writes_own(d, st, (u, j), i);
    }
    let (pt, c) = lemma_written_cell(ev.m0, st.args, dx.plans@[p].frame, v, y);
    let s = Stored { at: (u, j, i, c), pt };
    reveal(stored_at);
    s
}

/// A stored byte of buffer `b` was written through a buffer of the same allocation.
proof fn lemma_same_alloc(dx: DeploymentData, st: PlanInvocation, b: u64, y: Addr, s: Stored)
    requires
        0 <= st.plan < dx.plans@.len(),
        args_ok(dx.den(), st.plan, st.args),
        stored_at(dx, st, y, s),
        b < dx.plans@[st.plan as int].frame.buffers@.len(),
        buffer_bytes(st.args, dx.den().plans[st.plan as int].frame, BufferId(b as nat)).contains(y),
    ensures
        dx.plans@[st.plan as int].frame.buffers@[written_buffer(
            dx,
            st.plan as int,
            s.at,
        ) as int].alloc == dx.plans@[st.plan as int].frame.buffers@[b as int].alloc,
{
    reveal(stored_at);
    let (d, p) = (dx.den(), st.plan as int);
    let f = dx.plans@[p].frame;
    assert(d.plans[p].frame == f.den()) by {
        reveal(PlanData::den);
    }
    let (b1, b2) = (BufferId(b as nat), BufferId(written_buffer(dx, p, s.at) as nat));
    assert(f.den().buffers.contains_key(b1) && f.den().buffers.contains_key(b2)
        && f.den().buffers[b1].alloc == AllocId(f.buffers@[b as int].alloc as nat)
        && f.den().buffers[b2].alloc == AllocId(
        f.buffers@[written_buffer(dx, p, s.at) as int].alloc as nat,
    )) by {
        reveal(FrameData::den);
    }
    if f.den().buffers[b1].alloc != f.den().buffers[b2].alloc {
        assert(buffer_bytes(st.args, f.den(), b1).disjoint(buffer_bytes(st.args, f.den(), b2)));
    }
}

// ---------------------------------------------------------------- The reader's point
/// The reader: entry fact `a` of the record, at a point of its box.
#[verifier::opaque]
spec fn reads_buffer_part(
    dx: DeploymentData,
    n: KeyParts,
    st: PlanInvocation,
    a: AssertData,
    pt: Point,
) -> bool {
    &&& st.plan < dx.plans@.len() && args_ok(dx.den(), st.plan, st.args)
    &&& buffer_part_form(dx, n, st.plan as int, a)
    &&& a matches AssertData::Stores { view, .. } && in_box(
        st.args,
        pt,
        view.den().rank,
        view.den().bounds,
    ) && forall|c: int|
        0 <= c < view.cells@.len() ==> cell_in_part(
            dx.plans@[st.plan as int].frame.params@,
            view,
            #[trigger] view.cells@[c],
            part_of(view.cells@[c].offset.linear.terms@)->0,
            view.cells@[c].buffer.0,
        )
}

/// The offset of cell `c` of view `v` in its buffer at a point, in bytes, for a cell whose offset
/// loads no word.
// verus-lint: allow(no-new-open-spec): the address of one cell
spec fn cell_place(st: PlanInvocation, v: ViewData, c: int, pt: Point) -> int {
    eval_linear(st.args, pt, v.cells@[c].offset.linear.den())->Some_0
}

/// A cell whose offset loads no word lies at the plain value of that offset.
proof fn lemma_plain_cell(m: Mem, args: Args, pt: Point, c: CellData)
    requires
        c.offset.words@.len() == 0,
    ensures
        cell_addr(m, args, pt, c.den()) == match eval_linear(args, pt, c.offset.linear.den()) {
            Some(o) => if args.base.contains_key(BufferId(c.buffer.0 as nat)) {
                Some(addr_plus(args.base[BufferId(c.buffer.0 as nat)], o))
            } else {
                None
            },
            None => None,
        },
{
    reveal_with_fuel(sum_words, 1);
    assert(c.den().offset.words.len() == 0);
}

/// **A cell of the reader's point lies in its buffer, in the request's buffer part.**
proof fn lemma_cell_in_buffer_part(
    dx: DeploymentData,
    n: KeyParts,
    st: PlanInvocation,
    a: AssertData,
    pt: Point,
    m: Mem,
    c: int,
)
    requires
        reads_buffer_part(dx, n, st, a, pt),
        a matches AssertData::Stores { view, .. } && 0 <= c < view.cells@.len(),
    ensures
        a matches AssertData::Stores { view, .. } && {
            let k = view.cells@[c];
            let part = part_of(k.offset.linear.terms@)->0;
            let (o, lo) = (
                cell_place(st, view, c, pt),
                part.size * st.args.ints[ParamId(part.param as nat)],
            );
            &&& k.offset.words@.len() == 0 && part.param == buffer_part_param(a) && part.size > 0
            &&& eval_linear(st.args, pt, k.offset.linear.den()) is Some && lo <= o && o + k.width
                <= lo + part.size
            &&& cell_bytes(m, st.args, pt, k.den()).subset_of(
                buffer_bytes(
                    st.args,
                    dx.den().plans[st.plan as int].frame,
                    BufferId(k.buffer.0 as nat),
                ),
            )
        },
{
    reveal(reads_buffer_part);
    reveal(buffer_part_form);
    let (d, q) = (dx.den(), st.plan as int);
    let f = dx.plans@[q].frame;
    if let AssertData::Stores { view, .. } = a {
        let k = view.cells@[c];
        assert(d.plans[q].frame == f.den()) by {
            reveal(PlanData::den);
        }
        lemma_frame_params(d, st.plan, st.args, f);
        assert(cell_parted(k) && part_of(k.offset.linear.terms@)->0.param == buffer_part_param(a))
            by {
            reveal(cells_in_buffer_part);
        }
        lemma_part_size(k.offset.linear.terms@);
        let part = part_of(k.offset.linear.terms@)->0;
        assert(view.den().bounds == linears_den(view.bounds@) && view.den().guards.len() == 0
            && view.den().cells.len() == view.cells@.len() && view.den().cells[c] == k.den()
            && view.den().rank == view.bounds@.len()) by {
            reveal(ViewData::den);
        }
        assert(at_box(st.args, pt, linears_den(view.bounds@)));
        assert(bytes_in_part(
            f.params@,
            k.offset.linear.den(),
            linears_den(view.bounds@),
            part,
            k.width as int,
        ));
        assert(eval_linear(st.args, pt, k.offset.linear.den()) is Some && part.size
            * st.args.ints[ParamId(part.param as nat)] <= cell_place(st, view, c, pt) && cell_place(
            st,
            view,
            c,
            pt,
        ) + k.width <= part.size * st.args.ints[ParamId(part.param as nat)] + part.size) by {
            reveal(bytes_in_part);
        }
        let none = Seq::<AssertData>::empty();
        lemma_view_fits_pre(f, view, none);
        assert(ints_hold(asserts_den(none), m, st.args));
        lemma_view_own(d, st.plan, st.args, m, f, view, none);
        assert(view.den().cells[c].buffer == BufferId(k.buffer.0 as nat));
        reveal(view_own);
        assert(guards_hold(m, st.args, pt, view.den().guards));
    }
}

/// The bytes of the cells at the reader's point.
// verus-lint: allow(no-new-open-spec): the core's cell bytes at one point
spec fn point_bytes(st: PlanInvocation, a: AssertData, pt: Point) -> ISet<Addr> {
    match a {
        AssertData::Stores { view, .. } => cells_bytes(
            invocation_entry(st),
            st.args,
            pt,
            view.den().cells,
        ),
        _ => ISet::empty(),
    }
}

/// A byte of the reader's point lies in one of its cells.
proof fn lemma_byte_cell(st: PlanInvocation, a: AssertData, pt: Point, y: Addr) -> (c: int)
    requires
        point_bytes(st, a, pt).contains(y),
    ensures
        a matches AssertData::Stores { view, .. } && 0 <= c < view.cells@.len() && cell_bytes(
            invocation_entry(st),
            st.args,
            pt,
            view.cells@[c].den(),
        ).contains(y),
{
    if let AssertData::Stores { view, .. } = a {
        let cs = view.den().cells;
        let c = choose|c: int|
            0 <= c < cs.len() && #[trigger] cell_bytes(
                invocation_entry(st),
                st.args,
                pt,
                cs[c],
            ).contains(y);
        assert(cs.len() == view.cells@.len() && cs[c] == view.cells@[c].den()) by {
            reveal(ViewData::den);
        }
        c
    } else {
        0
    }
}

// ---------------------------------------------------------------- Records that leave the point
// alone
/// The reader and a finished record `st` that may have written: what both cases below assume.
#[verifier::opaque]
spec fn two_records(
    dx: DeploymentData,
    n: KeyParts,
    st1: PlanInvocation,
    a: AssertData,
    pt: Point,
    st: PlanInvocation,
) -> bool {
    &&& readout_facts(dx) && reads_buffer_part(dx, n, st1, a, pt)
    &&& invocation_physical(dx.den(), st) && st.plan < dx.plans@.len()
    &&& a matches AssertData::Stores { view, .. } && kept_alike(dx.den(), view, st1, st)
}

/// If a record's plan leaves the value's allocation alone, the record stores nothing into the
/// point.
proof fn lemma_left_alone(
    dx: DeploymentData,
    n: KeyParts,
    st1: PlanInvocation,
    a: AssertData,
    pt: Point,
    st: PlanInvocation,
    e: (int, int),
)
    requires
        two_records(dx, n, st1, a, pt, st),
        leaves(dx, st.plan as int, a),
        0 <= e.0 < st.units.len() && 0 <= e.1 < st.units[e.0].events.len(),
    ensures
        st.units[e.0].events[e.1].stores.disjoint(point_bytes(st1, a, pt)),
{
    reveal(two_records);
    let p = st.plan as int;
    assert forall|y: Addr|
        !(st.units[e.0].events[e.1].stores.contains(y) && point_bytes(st1, a, pt).contains(y)) by {
        if st.units[e.0].events[e.1].stores.contains(y) && point_bytes(st1, a, pt).contains(y) {
            let s = lemma_stored(dx, st, e, y);
            let c = lemma_byte_cell(st1, a, pt, y);
            lemma_cell_in_buffer_part(dx, n, st1, a, pt, invocation_entry(st1), c);
            if let AssertData::Stores { view, .. } = a {
                let b = view.cells@[c].buffer.0;
                assert(buffer_bytes(st.args, dx.den().plans[p].frame, BufferId(b as nat)).contains(
                    y,
                )) by {
                    reveal(kept_alike);
                }
                reveal(leaves);
                assert(args_ok(dx.den(), st.plan, st.args)) by {
                    reveal(invocation_physical);
                }
                lemma_same_alloc(dx, st, b, y, s);
                assert(writes_in(dx, p, dx.plans@[p].frame.buffers@[b as int].alloc)) by {
                    reveal(writes_in);
                    reveal(stored_at);
                }
            }
        }
    }
}

/// A record with another buffer part, whose plan writes only in its own part, stores nothing into
/// the point.
proof fn lemma_other_buffer_part(
    dx: DeploymentData,
    n: KeyParts,
    st1: PlanInvocation,
    a: AssertData,
    pt: Point,
    st: PlanInvocation,
    e: (int, int),
)
    requires
        two_records(dx, n, st1, a, pt, st),
        a matches AssertData::Stores { view, .. } && forall|c: int|
            0 <= c < view.cells@.len() ==> writes_in_part(
                dx,
                st.plan as int,
                part_of((#[trigger] view.cells@[c]).offset.linear.terms@)->0,
                view.cells@[c].buffer.0,
            ),
        st.args.ints[ParamId(buffer_part_param(a) as nat)] != st1.args.ints[ParamId(
            buffer_part_param(a) as nat,
        )],
        0 <= e.0 < st.units.len() && 0 <= e.1 < st.units[e.0].events.len(),
    ensures
        st.units[e.0].events[e.1].stores.disjoint(point_bytes(st1, a, pt)),
{
    reveal(two_records);
    let p = st.plan as int;
    let f = dx.plans@[p].frame;
    assert forall|y: Addr|
        !(st.units[e.0].events[e.1].stores.contains(y) && point_bytes(st1, a, pt).contains(y)) by {
        if st.units[e.0].events[e.1].stores.contains(y) && point_bytes(st1, a, pt).contains(y) {
            let s = lemma_stored(dx, st, e, y);
            let c = lemma_byte_cell(st1, a, pt, y);
            lemma_cell_in_buffer_part(dx, n, st1, a, pt, invocation_entry(st1), c);
            if let AssertData::Stores { view, .. } = a {
                let k = view.cells@[c];
                let part = part_of(k.offset.linear.terms@)->0;
                let b = k.buffer.0;
                assert(st1.args.base[BufferId(b as nat)] == st.args.base[BufferId(b as nat)]
                    && buffer_bytes(st.args, dx.den().plans[p].frame, BufferId(b as nat)).contains(
                    y,
                )) by {
                    reveal(kept_alike);
                }
                assert(args_ok(dx.den(), st.plan, st.args)) by {
                    reveal(invocation_physical);
                }
                assert(writes_in_part(dx, p, part, b));
                lemma_written_part(dx, st, (part, b), y, s);
                lemma_plain_cell(invocation_entry(st1), st1.args, pt, k);
                lemma_reader_part(dx, n, st1, a, pt, c);
                let (v, wc) = write_at(dx, p, s.at);
                lemma_parts_apart(
                    (
                        dx.plans@[st1.plan as int].frame.params@,
                        k.offset.linear.den(),
                        linears_den(view.bounds@),
                        k.width as int,
                    ),
                    (f.params@, wc.offset.linear.den(), linears_den(v.bounds@), wc.width as int),
                    part,
                    (st1.args, pt),
                    (st.args, s.pt),
                );
            }
        }
    }
}

/// What `lemma_parts_apart` requires of the reader's cell.
proof fn lemma_reader_part(
    dx: DeploymentData,
    n: KeyParts,
    st: PlanInvocation,
    a: AssertData,
    pt: Point,
    c: int,
)
    requires
        reads_buffer_part(dx, n, st, a, pt),
        a matches AssertData::Stores { view, .. } && 0 <= c < view.cells@.len(),
    ensures
        a matches AssertData::Stores { view, .. } && {
            let k = view.cells@[c];
            let ps = dx.plans@[st.plan as int].frame.params@;
            &&& bytes_in_part(
                ps,
                k.offset.linear.den(),
                linears_den(view.bounds@),
                part_of(k.offset.linear.terms@)->0,
                k.width as int,
            )
            &&& params_in(st.args, ps) && at_box(st.args, pt, linears_den(view.bounds@))
        },
{
    reveal(reads_buffer_part);
    reveal(buffer_part_form);
    let q = st.plan as int;
    if let AssertData::Stores { view, .. } = a {
        assert(dx.den().plans[q].frame == dx.plans@[q].frame.den()) by {
            reveal(PlanData::den);
        }
        lemma_frame_params(dx.den(), st.plan, st.args, dx.plans@[q].frame);
        assert(view.den().bounds == linears_den(view.bounds@) && view.den().rank
            == view.bounds@.len()) by {
            reveal(ViewData::den);
        }
        let k = view.cells@[c];
        assert(cell_in_part(
            dx.plans@[q].frame.params@,
            view,
            k,
            part_of(k.offset.linear.terms@)->0,
            k.buffer.0,
        ));
    }
}

/// For a byte of a buffer that the plan writes in one part only: the written cell lies in that
/// part, and holds the byte.
proof fn lemma_written_part(
    dx: DeploymentData,
    st: PlanInvocation,
    pb: (BufferPart, u64),
    y: Addr,
    s: Stored,
)
    requires
        0 <= st.plan < dx.plans@.len(),
        args_ok(dx.den(), st.plan, st.args),
        writes_in_part(dx, st.plan as int, pb.0, pb.1),
        stored_at(dx, st, y, s),
        buffer_bytes(st.args, dx.den().plans[st.plan as int].frame, BufferId(pb.1 as nat)).contains(
            y,
        ),
    ensures
        ({
            let (v, c) = write_at(dx, st.plan as int, s.at);
            let (ps, o) = (
                dx.plans@[st.plan as int].frame.params@,
                eval_linear(st.args, s.pt, c.offset.linear.den()),
            );
            &&& bytes_in_part(
                ps,
                c.offset.linear.den(),
                linears_den(v.bounds@),
                pb.0,
                c.width as int,
            )
            &&& params_in(st.args, ps) && at_box(st.args, s.pt, linears_den(v.bounds@))
            &&& o is Some && o->Some_0 <= y.offset - st.args.base[BufferId(pb.1 as nat)].offset
                < o->Some_0 + c.width
        }),
{
    let p = st.plan as int;
    let f = dx.plans@[p].frame;
    let (v, c) = write_at(dx, p, s.at);
    assert(pb.1 < f.buffers@.len()) by {
        reveal(writes_in_part);
    }
    lemma_same_alloc(dx, st, pb.1, y, s);
    reveal(stored_at);
    assert(cell_in_part(f.params@, v, c, pb.0, pb.1)) by {
        reveal(writes_in_part);
    }
    assert(dx.den().plans[p].frame == f.den()) by {
        reveal(PlanData::den);
    }
    lemma_frame_params(dx.den(), st.plan, st.args, f);
    assert(v.den().bounds == linears_den(v.bounds@) && v.den().rank == v.bounds@.len()) by {
        assert(v.den().bounds.len() == v.den().rank);
        reveal(ViewData::den);
    }
    lemma_plain_cell(st.units[s.at.0].events[s.at.1].m0, st.args, s.pt, c);
}

// ---------------------------------------------------------------- The writer
/// A term that reads only coordinates and the buffer part's parameter has the same value in two
/// records with the same buffer part.
proof fn lemma_reads_alike(l: Linear, p: u64, a1: Args, a0: Args, pt: Point)
    requires
        reads_only_param(l, p),
        a1.ints.contains_key(ParamId(p as nat)) && a0.ints.contains_key(ParamId(p as nat)),
        a1.ints[ParamId(p as nat)] == a0.ints[ParamId(p as nat)],
    ensures
        alike(l, (a1, pt), (a0, pt)),
{
    reveal(reads_only_param);
    reveal(alike);
}

/// In a key, a group that is a constant and an index that is a coordinate have the expected values
/// at every point.
proof fn lemma_key_read(m: Mem, args: Args, pt: Point, g: (Affine, int), x: (Affine, nat))
    requires
        is_const(g.0, g.1),
        is_var(x.0, Var::Dim(DimId(x.1))),
        x.1 < pt.len(),
    ensures
        eval_affine(m, args, pt, g.0) == Some(g.1),
        eval_affine(m, args, pt, x.0) == Some(pt[x.1 as int]),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
    assert(x.0.linear.terms[0] == (1int, Var::Dim(DimId(x.1))));
}

/// Records `k` and `j` are of one request with the same input. If fact `a` is about the step
/// before, the reader `k` continues from the step that the writer `j` ran.
#[verifier::opaque]
spec fn one_request(w: BufferUseHistory, a: AssertData, k: int, j: int) -> bool {
    &&& w.last_steps[j].input == w.last_steps[k].input
    &&& names_step(a) ==> (w.last_steps[k].back is Some ==> w.last_steps[k].back
        == w.last_steps[j].last)
}

/// A reader's record and fact, the point it reads, and the writer's record.
ghost struct Reading {
    /// The reader's record on the session's list.
    k: int,
    /// The entry fact's index.
    x: int,
    /// The point.
    pt: Point,
    /// The writer's record.
    j: int,
}

/// **The two facts name one value at the reader's point**: a row of the request's input, or the row
/// of the step before, which is the writer's own.
proof fn lemma_one_name(
    dx: DeploymentData,
    n: KeyParts,
    w: BufferUseHistory,
    st: (PlanInvocation, PlanInvocation),
    a: AssertData,
    a0: MemAssert,
    q: Reading,
)
    requires
        reads_buffer_part(dx, n, st.0, a, q.pt),
        a.den() matches MemAssert::Stores { target: t1, .. } && a0 matches MemAssert::Stores {
            target: t0,
            ..
        } && t0.node == t1.node && t0.element == t1.element,
        names_follow(a.den(), a0),
        w.uses[q.k] is Some && w.uses[q.j] is Some,
        buffer_part_record(
            st.0,
            w.uses[q.k]->0,
            w.last_steps[q.k],
            w.load_step,
            n,
            buffer_part_param(a),
        ),
        buffer_part_record(
            st.1,
            w.uses[q.j]->0,
            w.last_steps[q.j],
            w.load_step,
            n,
            buffer_part_param(a),
        ),
        one_request(w, a, q.k, q.j),
    ensures
        a.den() matches MemAssert::Stores { target: t1, .. } && a0 matches MemAssert::Stores {
            target: t0,
            ..
        } && {
            let id = target_id(invocation_entry(st.0), st.0.args, st.0.names, t1, q.pt);
            id is Some && target_id(invocation_exit(st.1), st.1.args, st.1.names, t0, q.pt) == id
        },
{
    reveal(reads_buffer_part);
    reveal(buffer_part_form);
    reveal(buffer_part_record);
    reveal(one_request);
    let ((sk, sj), pt) = (st, q.pt);
    let (rk, rj) = (w.last_steps[q.k], w.last_steps[q.j]);
    lemma_last_step_names(rk, w.load_step);
    lemma_last_step_names(rj, w.load_step);
    let ps = dx.plans@[sk.plan as int].frame.params@;
    let (m1, m0) = (invocation_entry(sk), invocation_exit(sj));
    if let (MemAssert::Stores { view: v1, target: t1 }, MemAssert::Stores { target: t0, .. }) = (
        a.den(),
        a0,
    ) {
        assert(a matches AssertData::Stores { view, target } && v1 == view.den() && t1
            == target.den()) by {
            reveal(AssertData::den);
        }
        assert(pt.len() > 2 && v1.bounds.len() == pt.len()) by {
            reveal(ViewData::den);
        }
        assert(t1.element == elem_affine()) by {
            assert(t1.element.linear.terms =~= elem_affine().linear.terms
                && t1.element.linear.stride_terms =~= elem_affine().linear.stride_terms
                && t1.element.words =~= elem_affine().words);
        }
        assert(eval_linear(sk.args, pt, v1.bounds[0]) is Some && 0 <= pt[0] < eval_linear(
            sk.args,
            pt,
            v1.bounds[0],
        )->Some_0);
        assert(eval_linear(sk.args, pt, v1.bounds[1]) is Some && 0 <= pt[1] < eval_linear(
            sk.args,
            pt,
            v1.bounds[1],
        )->Some_0);
        if names_input(n, a.den()) {
            lemma_count_read(v1.bounds[1], n.past.count, sk.args, pt);
            lemma_key_read(m1, sk.args, pt, (t1.group, 0), (t1.index, 1));
            lemma_key_read(m0, sj.args, pt, (t0.group, 0), (t0.index, 1));
            let key = ItemKey { group: 0, index: pt[1] };
            assert(rk.input[pt[1]] == rj.input[pt[1]]);
            lemma_target_of_key(m1, sk.args, sk.names, t1, pt, key);
            lemma_target_of_key(m0, sj.args, sj.names, t0, pt, key);
        } else {
            assert(names_before(n, ps, a.den()));
            lemma_count_read(v1.bounds[1], n.back.count, sk.args, pt);
            assert(params_in(sk.args, ps)) by {
                assert(dx.den().plans[sk.plan as int].frame
                    == dx.plans@[sk.plan as int].frame.den()) by {
                    reveal(PlanData::den);
                }
                lemma_frame_params(dx.den(), sk.plan, sk.args, dx.plans@[sk.plan as int].frame);
            }
            assert(pt[0] == 0) by {
                reveal(at_most);
            }
            lemma_key_read(m1, sk.args, pt, (t1.group, -3), (t1.index, 0));
            lemma_key_read(m0, sj.args, pt, (t0.group, -2), (t0.index, 0));
            lemma_target_of_key(m1, sk.args, sk.names, t1, pt, ItemKey { group: -3, index: 0 });
            lemma_target_of_key(m0, sj.args, sj.names, t0, pt, ItemKey { group: -2, index: 0 });
        }
    }
}

/// The writer's record has the value where the reader's does: its lane and each cell have the same
/// place.
proof fn lemma_same_buffer_part(
    dx: DeploymentData,
    n: KeyParts,
    sk: PlanInvocation,
    sj: PlanInvocation,
    a: AssertData,
    pt: Point,
)
    requires
        reads_buffer_part(dx, n, sk, a, pt),
        a matches AssertData::Stores { view, .. } && kept_alike(dx.den(), view, sk, sj),
        sk.args.ints.contains_key(ParamId(buffer_part_param(a) as nat))
            && sj.args.ints.contains_key(ParamId(buffer_part_param(a) as nat)),
        sk.args.ints[ParamId(buffer_part_param(a) as nat)] == sj.args.ints[ParamId(
            buffer_part_param(a) as nat,
        )],
    ensures
        a.den() matches MemAssert::Stores { view, .. } && {
            &&& alike(view.lane, (sk.args, pt), (sj.args, pt))
            &&& forall|c: int|
                0 <= c < view.cells.len() ==> cell_alike(
                    #[trigger] view.cells[c],
                    invocation_entry(sk),
                    (sk.args, pt),
                    invocation_exit(sj),
                    (sj.args, pt),
                )
            &&& cells_bytes(invocation_exit(sj), sj.args, pt, view.cells) == point_bytes(sk, a, pt)
        },
{
    reveal(reads_buffer_part);
    reveal(buffer_part_form);
    let s = buffer_part_param(a);
    if let AssertData::Stores { view, .. } = a {
        let v = view.den();
        assert(a.den() matches MemAssert::Stores { view: v1, .. } && v1 == v) by {
            reveal(AssertData::den);
        }
        assert(v.lane == view.lane.den() && v.cells.len() == view.cells@.len() && forall|c: int|
            0 <= c < v.cells.len() ==> #[trigger] v.cells[c] == view.cells@[c].den()) by {
            reveal(ViewData::den);
        }
        lemma_reads_alike(v.lane, s, sk.args, sj.args, pt);
        assert forall|c: int| 0 <= c < v.cells.len() implies cell_alike(
            #[trigger] v.cells[c],
            invocation_entry(sk),
            (sk.args, pt),
            invocation_exit(sj),
            (sj.args, pt),
        ) && cell_bytes(invocation_exit(sj), sj.args, pt, v.cells[c]) == cell_bytes(
            invocation_entry(sk),
            sk.args,
            pt,
            v.cells[c],
        ) by {
            let k = view.cells@[c];
            assert(cell_parted(k) && reads_only_param(k.offset.linear.den(), s)) by {
                reveal(cells_in_buffer_part);
            }
            lemma_reads_alike(k.offset.linear.den(), s, sk.args, sj.args, pt);
            assert(sk.args.base.contains_key(BufferId(k.buffer.0 as nat))
                == sj.args.base.contains_key(BufferId(k.buffer.0 as nat)) && sk.args.base[BufferId(
                k.buffer.0 as nat,
            )] == sj.args.base[BufferId(k.buffer.0 as nat)]) by {
                reveal(kept_alike);
            }
            assert(cell_alike(
                k.den(),
                invocation_entry(sk),
                (sk.args, pt),
                invocation_exit(sj),
                (sj.args, pt),
            )) by {
                reveal(cell_alike);
            }
            lemma_alike(k.offset.linear.den(), (sk.args, pt), (sj.args, pt));
            lemma_plain_cell(invocation_entry(sk), sk.args, pt, k);
            lemma_plain_cell(invocation_exit(sj), sj.args, pt, k);
        }
        assert(cells_bytes(invocation_exit(sj), sj.args, pt, v.cells) =~= cells_bytes(
            invocation_entry(sk),
            sk.args,
            pt,
            v.cells,
        ));
    }
}

/// The writer `j` found for the reader `k`: its record used the reader's buffer part, its plan
/// passes the value on, and no record since then stored into the point.
#[verifier::opaque]
spec fn last_giver(
    dx: DeploymentData,
    n: KeyParts,
    r: Run,
    w: BufferUseHistory,
    q: Reading,
) -> bool {
    let (k, x, pt, j) = (q.k, q.x, q.pt, q.j);
    let a = entry_data(dx, r, k, x);
    &&& 0 <= j < k && w.uses[j] is Some && w.uses[j]->0.buffer_part == w.uses[k]->0.buffer_part
        && one_request(w, a, k, j)
    &&& passed_on(dx, n, r.invocations[k].plan as int, a, r.invocations[j].plan as int)
    &&& protected(r, j, k, point_bytes(r.invocations[k], a, pt))
}

/// **The reader's point came from that writer.**
proof fn lemma_giver_came(
    dx: DeploymentData,
    n: KeyParts,
    r: Run,
    w: BufferUseHistory,
    q: Reading,
    by: (int, int),
)
    requires
        buffer_part_source_known(dx, n, r, w, (q.k, q.x), by),
        reads_buffer_part(dx, n, r.invocations[q.k], entry_data(dx, r, q.k, q.x), q.pt),
        last_giver(dx, n, r, w, q),
        args_ok(dx.den(), r.invocations[q.j].plan, r.invocations[q.j].args),
    ensures
        exists|f: FactPoint| #[trigger]
            came_from(dx.den(), r, FactPoint { record: q.k, fact: q.x, at: q.pt }, f),
{
    let (k, x, pt, j) = (q.k, q.x, q.pt, q.j);
    let d = dx.den();
    let (sk, sj) = (r.invocations[k], r.invocations[j]);
    let a = entry_data(dx, r, k, x);
    let (pk, p) = (sk.plan as int, sj.plan as int);
    let (f1, f0) = (dx.plans@[pk].frame, dx.plans@[p].frame);
    let s = buffer_part_param(a);
    assert(pk < dx.plans@.len() && p < dx.plans@.len() && 0 <= j < k && w.uses[j] is Some
        && w.uses[k] is Some && 0 <= x < dx.plans@[pk].entry@.len()) by {
        reveal(buffer_part_source_known);
        reveal(last_giver);
        reveal(buffer_part_held);
    }
    assert(buffer_part_record(sk, w.uses[k]->0, w.last_steps[k], w.load_step, n, s)
        && buffer_part_record(sj, w.uses[j]->0, w.last_steps[j], w.load_step, n, s) && (
    a matches AssertData::Stores { view, .. } && kept_alike(d, view, sk, sj))) by {
        reveal(buffer_part_source_known);
    }
    reveal(last_giver);
    assert(s < f0.params@.len()) by {
        reveal(passed_on);
    }
    let y = choose|y: int|
        0 <= y < dx.plans@[p].exit@.len() && follows(
            n,
            f1.params@,
            f0.params@,
            a.den(),
            #[trigger] dx.plans@[p].exit@[y].den(),
        );
    assert(0 <= y < dx.plans@[p].exit@.len() && follows(
        n,
        f1.params@,
        f0.params@,
        a.den(),
        dx.plans@[p].exit@[y].den(),
    )) by {
        reveal(passed_on);
    }
    let a0 = dx.plans@[p].exit@[y].den();
    assert(entry_of(d, r, k)[x] == a.den() && exit_of(d, r, j)[y] == a0 && y < exit_of(
        d,
        r,
        j,
    ).len() && d.plans[pk].frame == f1.den() && d.plans[p].frame == f0.den()) by {
        reveal(PlanData::den);
    }
    assert(args_ok(d, sk.plan, sk.args) && s < f1.params@.len() && in_box(
        sk.args,
        pt,
        a.den()->Stores_view.rank,
        a.den()->Stores_view.bounds,
    ) && a.den() is Stores) by {
        reveal(reads_buffer_part);
        reveal(buffer_part_form);
        reveal(AssertData::den);
    }
    lemma_frame_params(d, sk.plan, sk.args, f1);
    lemma_frame_params(d, sj.plan, sj.args, f0);
    coral_plan_analysis::ranges::lemma_params_ints(sk.args, f1.params@);
    coral_plan_analysis::ranges::lemma_params_ints(sj.args, f0.params@);
    assert(same_cells(a.den(), a0) && names_follow(a.den(), a0)) by {
        reveal(follows);
    }
    let i = ParamId(n.past.count as nat);
    assert(sk.args.ints.contains_key(i) && sj.args.ints.contains_key(i) ==> sk.args.ints[i]
        == sj.args.ints[i]) by {
        reveal(buffer_part_record);
        reveal(one_request);
    }
    lemma_follows_point(
        n,
        (f1.params@, f0.params@),
        a.den(),
        a0,
        sk.args,
        (invocation_exit(sj), sj.args),
        pt,
    );
    lemma_one_name(dx, n, w, (sk, sj), a, a0, q);
    assert(sk.args.ints[ParamId(s as nat)] == sj.args.ints[ParamId(s as nat)]) by {
        reveal(buffer_part_record);
        assert(sk.args.ints.contains_key(ParamId(s as nat)) && sj.args.ints.contains_key(
            ParamId(s as nat),
        ));
    }
    lemma_same_buffer_part(dx, n, sk, sj, a, pt);
    let wr = FactPoint { record: j, fact: y, at: pt };
    assert(came_from(d, r, FactPoint { record: k, fact: x, at: pt }, wr)) by {
        reveal(came_from);
    }
}

// ---------------------------------------------------------------- The join
/// **What the plan verifier says of the fact and of plan `p`**: the plan passes the value on, or
/// leaves its allocation alone if the value is not its own to give. Its writes into the value's
/// buffers stay in its own part.
proof fn lemma_plan_side(dx: DeploymentData, n: KeyParts, q: int, x: int, p: int)
    requires
        buffer_parts_followed(dx, n) && parts_kept(dx),
        0 <= q < dx.plans@.len() && 0 <= x < dx.plans@[q].entry@.len() && 0 <= p < dx.plans@.len(),
        in_a_part(dx.plans@[q].entry@[x]),
    ensures
        ({
            let a = dx.plans@[q].entry@[x];
            &&& buffer_part_form(dx, n, q, a) && buffer_part_kept_by(dx, n, q, a, p)
            &&& a matches AssertData::Stores { view, .. } && forall|c: int|
                0 <= c < view.cells@.len() ==> {
                    let part = part_of((#[trigger] view.cells@[c]).offset.linear.terms@)->0;
                    &&& cell_in_part(
                        dx.plans@[q].frame.params@,
                        view,
                        view.cells@[c],
                        part,
                        view.cells@[c].buffer.0,
                    )
                    &&& writes_in_part(dx, p, part, view.cells@[c].buffer.0)
                }
        }),
{
    let a = dx.plans@[q].entry@[x];
    assert(buffer_part_form(dx, n, q, a) && buffer_part_kept_by(dx, n, q, a, p)) by {
        reveal(buffer_parts_followed);
        assert(buffer_part_followed(dx, n, q, x));
        reveal(buffer_part_followed);
    }
    // The fact of a copy has a parameter for its row, and is about no buffer part.
    assert(!coral_plan_dataflow::page_copies::by_param(a)) by {
        reveal(in_a_part);
    }
    if let AssertData::Stores { view, .. } = a {
        assert forall|c: int| 0 <= c < view.cells@.len() implies {
            let part = part_of((#[trigger] view.cells@[c]).offset.linear.terms@)->0;
            &&& cell_in_part(
                dx.plans@[q].frame.params@,
                view,
                view.cells@[c],
                part,
                view.cells@[c].buffer.0,
            )
            &&& writes_in_part(dx, p, part, view.cells@[c].buffer.0)
        } by {
            assert(cell_parted(view.cells@[c])) by {
                reveal(buffer_part_form);
                reveal(cells_in_buffer_part);
            }
            reveal(parts_kept);
            assert(cell_part_kept(dx, (q, x, c), p));
        }
    } else {
        reveal(buffer_part_form);
    }
}

/// What the proof starts from, at one point of the fact's box.
#[verifier::opaque]
spec fn at_point(
    dx: DeploymentData,
    n: KeyParts,
    r: Run,
    w: BufferUseHistory,
    q: Reading,
    by: (int, int),
) -> bool {
    &&& readout_facts(dx) && buffer_parts_followed(dx, n) && parts_kept(dx)
    &&& buffer_part_source_known(dx, n, r, w, (q.k, q.x), by)
    &&& in_a_part(entry_data(dx, r, q.k, q.x))
    &&& forall|m: int| 0 <= m <= q.k ==> invocation_physical(dx.den(), #[trigger] r.invocations[m])
    &&& reads_buffer_part(dx, n, r.invocations[q.k], entry_data(dx, r, q.k, q.x), q.pt)
}

/// Record `m` used the reader's buffer part, and its plan passes the value on.
// verus-lint: allow(no-new-open-spec): two conditions on one record
spec fn passes(
    dx: DeploymentData,
    n: KeyParts,
    r: Run,
    w: BufferUseHistory,
    q: Reading,
    m: int,
) -> bool {
    &&& w.uses[m] is Some && w.uses[m]->0.buffer_part == w.uses[q.k]->0.buffer_part
    &&& passed_on(
        dx,
        n,
        r.invocations[q.k].plan as int,
        entry_data(dx, r, q.k, q.x),
        r.invocations[m].plan as int,
    )
}

/// **A record that does not pass the value on stores nothing into the point.**
proof fn lemma_passes_by(
    dx: DeploymentData,
    n: KeyParts,
    r: Run,
    w: BufferUseHistory,
    q: Reading,
    by: (int, int),
    m: int,
)
    requires
        at_point(dx, n, r, w, q, by),
        0 <= m < q.k,
        !passes(dx, n, r, w, q, m),
    ensures
        record_misses(r, m, point_bytes(r.invocations[q.k], entry_data(dx, r, q.k, q.x), q.pt)),
{
    reveal(at_point);
    let (sk, sm, a) = (r.invocations[q.k], r.invocations[m], entry_data(dx, r, q.k, q.x));
    let (pk, p, s) = (sk.plan as int, sm.plan as int, buffer_part_param(a));
    assert(pk < dx.plans@.len() && p < dx.plans@.len() && 0 <= q.x < dx.plans@[pk].entry@.len()
        && w.uses[q.k] is Some && (w.uses[m] is None ==> !by_request(dx.plans@[p]))
        && buffer_part_record(sk, w.uses[q.k]->0, w.last_steps[q.k], w.load_step, n, s) && (
    w.uses[m] is Some ==> buffer_part_record(sm, w.uses[m]->0, w.last_steps[m], w.load_step, n, s))
        && (a matches AssertData::Stores { view, .. } && kept_alike(dx.den(), view, sk, sm))) by {
        reveal(buffer_part_source_known);
        reveal(buffer_part_held);
    }
    lemma_plan_side(dx, n, pk, q.x, p);
    assert(two_records(dx, n, sk, a, q.pt, sm)) by {
        reveal(two_records);
    }
    reveal(record_misses);
    if leaves(dx, p, a) {
        assert forall|u: int, e: int|
            #![trigger r.invocations[m].units[u].events[e]]
            0 <= u < r.invocations[m].units.len() && 0 <= e
                < r.invocations[m].units[u].events.len() implies r.invocations[m].units[u].events[e].stores.disjoint(
        point_bytes(sk, a, q.pt)) by {
            lemma_left_alone(dx, n, sk, a, q.pt, sm, (u, e));
        }
    } else {
        lemma_buffer_part_values(dx, n, r, w, q, by, m);
        assert forall|u: int, e: int|
            #![trigger r.invocations[m].units[u].events[e]]
            0 <= u < r.invocations[m].units.len() && 0 <= e
                < r.invocations[m].units[u].events.len() implies r.invocations[m].units[u].events[e].stores.disjoint(
        point_bytes(sk, a, q.pt)) by {
            lemma_other_buffer_part(dx, n, sk, a, q.pt, sm, (u, e));
        }
    }
}

/// If a record's plan passes the value on, the plan's parameter holds the record's buffer part, as
/// it does for the reader.
proof fn lemma_buffer_part_values(
    dx: DeploymentData,
    n: KeyParts,
    r: Run,
    w: BufferUseHistory,
    q: Reading,
    by: (int, int),
    m: int,
)
    requires
        at_point(dx, n, r, w, q, by),
        0 <= m < q.k,
        w.uses[m] is Some,
        passed_on(
            dx,
            n,
            r.invocations[q.k].plan as int,
            entry_data(dx, r, q.k, q.x),
            r.invocations[m].plan as int,
        ),
    ensures
        r.invocations[m].args.ints[ParamId(buffer_part_param(entry_data(dx, r, q.k, q.x)) as nat)]
            == w.uses[m]->0.buffer_part,
        r.invocations[q.k].args.ints[ParamId(buffer_part_param(entry_data(dx, r, q.k, q.x)) as nat)]
            == w.uses[q.k]->0.buffer_part,
{
    reveal(at_point);
    let (d, sk, sm, a) = (
        dx.den(),
        r.invocations[q.k],
        r.invocations[m],
        entry_data(dx, r, q.k, q.x),
    );
    let (pk, p, s) = (sk.plan as int, sm.plan as int, buffer_part_param(a));
    assert(pk < dx.plans@.len() && p < dx.plans@.len() && w.uses[q.k] is Some && buffer_part_record(
        sk,
        w.uses[q.k]->0,
        w.last_steps[q.k],
        w.load_step,
        n,
        s,
    ) && buffer_part_record(sm, w.uses[m]->0, w.last_steps[m], w.load_step, n, s)) by {
        reveal(buffer_part_source_known);
        reveal(buffer_part_held);
    }
    assert(s < dx.plans@[p].frame.params@.len()) by {
        reveal(passed_on);
    }
    assert(s < dx.plans@[pk].frame.params@.len()) by {
        reveal(reads_buffer_part);
        reveal(buffer_part_form);
    }
    assert(invocation_physical(d, sk) && invocation_physical(d, sm));
    assert(args_ok(d, sk.plan, sk.args) && args_ok(d, sm.plan, sm.args)) by {
        reveal(invocation_physical);
    }
    assert(d.plans[pk].frame == dx.plans@[pk].frame.den() && d.plans[p].frame
        == dx.plans@[p].frame.den()) by {
        reveal(PlanData::den);
    }
    lemma_frame_params(d, sk.plan, sk.args, dx.plans@[pk].frame);
    lemma_frame_params(d, sm.plan, sm.args, dx.plans@[p].frame);
    coral_plan_analysis::ranges::lemma_params_ints(sk.args, dx.plans@[pk].frame.params@);
    coral_plan_analysis::ranges::lemma_params_ints(sm.args, dx.plans@[p].frame.params@);
    reveal(buffer_part_record);
}

/// **Finds the last record that passes the value on**, at or after `at.0`, which passes it on. None
/// since then stored into the point. The search goes down from record `at.1`.
proof fn lemma_last_passes(
    dx: DeploymentData,
    n: KeyParts,
    r: Run,
    w: BufferUseHistory,
    q: Reading,
    by: (int, int),
    at: (int, int),
) -> (j: int)
    requires
        at_point(dx, n, r, w, q, by),
        0 <= at.0 <= at.1 < q.k,
        passes(dx, n, r, w, q, at.0),
        protected(r, at.1, q.k, point_bytes(r.invocations[q.k], entry_data(dx, r, q.k, q.x), q.pt)),
    ensures
        at.0 <= j < q.k,
        passes(dx, n, r, w, q, j),
        protected(r, j, q.k, point_bytes(r.invocations[q.k], entry_data(dx, r, q.k, q.x), q.pt)),
    decreases at.1,
{
    if passes(dx, n, r, w, q, at.1) {
        at.1
    } else {
        lemma_passes_by(dx, n, r, w, q, by, at.1);
        reveal(record_misses);
        lemma_last_passes(dx, n, r, w, q, by, (at.0, at.1 - 1))
    }
}

/// **The record that gave the value in the reader's buffer part passes it on**: for the input's
/// rows, the record that took the input in; for the row of the step before, the record that ran
/// that step. If there is no step before, the fact has no point.
proof fn lemma_first_giver(
    dx: DeploymentData,
    n: KeyParts,
    r: Run,
    w: BufferUseHistory,
    q: Reading,
    by: (int, int),
) -> (j0: int)
    requires
        at_point(dx, n, r, w, q, by),
    ensures
        j0 == if names_step(entry_data(dx, r, q.k, q.x)) {
            by.1
        } else {
            by.0
        },
        0 <= j0 < q.k,
        passes(dx, n, r, w, q, j0),
{
    reveal(at_point);
    let (sk, a) = (r.invocations[q.k], entry_data(dx, r, q.k, q.x));
    let pk = sk.plan as int;
    let j0 = if names_step(a) {
        by.1
    } else {
        by.0
    };
    assert(0 <= j0 < q.k && w.uses[j0] is Some && w.uses[j0]->0.buffer_part
        == w.uses[q.k]->0.buffer_part && w.uses[q.k] is Some && (names_step(a)
        && w.last_steps[q.k].back is Some ==> w.uses[j0]->0.step is Some) && (!names_step(a)
        ==> w.uses[j0]->0.step is None)) by {
        reveal(buffer_part_source_known);
        reveal(buffer_part_held);
    }
    let p = r.invocations[j0].plan as int;
    assert(pk < dx.plans@.len() && p < dx.plans@.len() && 0 <= q.x < dx.plans@[pk].entry@.len()
        && by_request(dx.plans@[p]) && (w.uses[j0]->0.step is Some <==> computes(dx.plans@[p]))
        && buffer_part_record(
        sk,
        w.uses[q.k]->0,
        w.last_steps[q.k],
        w.load_step,
        n,
        buffer_part_param(a),
    )) by {
        reveal(buffer_part_source_known);
    }
    if names_step(a) {
        lemma_step_before(dx, n, sk, a, q.pt, (w.uses[q.k]->0, w.last_steps[q.k], w.load_step));
    }
    lemma_plan_side(dx, n, pk, q.x, p);
    assert(gives(dx, a, p));
    j0
}

/// If a fact about the step before has a point, there is a step before.
proof fn lemma_step_before(
    dx: DeploymentData,
    n: KeyParts,
    st: PlanInvocation,
    a: AssertData,
    pt: Point,
    by: (BufferUse, OneRequestInvocation, StepId),
)
    requires
        reads_buffer_part(dx, n, st, a, pt),
        names_step(a),
        buffer_part_record(st, by.0, by.1, by.2, n, buffer_part_param(a)),
    ensures
        by.1.back is Some,
{
    reveal(reads_buffer_part);
    reveal(buffer_part_form);
    reveal(buffer_part_record);
    if let MemAssert::Stores { view, target } = a.den() {
        assert(!names_input(n, a.den())) by {
            assert(target.group.linear.constant == -3);
        }
        assert(a matches AssertData::Stores { view: v, .. } && view == v.den() && view.rank
            == view.bounds.len()) by {
            reveal(AssertData::den);
            reveal(ViewData::den);
        }
        assert(eval_linear(st.args, pt, view.bounds[1]) is Some && 0 <= pt[1] < eval_linear(
            st.args,
            pt,
            view.bounds[1],
        )->Some_0);
        lemma_count_read(view.bounds[1], n.back.count, st.args, pt);
    }
}

/// One point of `lemma_buffer_part_sourced`.
proof fn lemma_buffer_part_point(
    dx: DeploymentData,
    n: KeyParts,
    r: Run,
    w: BufferUseHistory,
    q: Reading,
    by: (int, int),
)
    requires
        at_point(dx, n, r, w, q, by),
    ensures
        exists|f: FactPoint| #[trigger]
            came_from(dx.den(), r, FactPoint { record: q.k, fact: q.x, at: q.pt }, f),
{
    let a = entry_data(dx, r, q.k, q.x);
    let j0 = lemma_first_giver(dx, n, r, w, q, by);
    let j = lemma_last_passes(dx, n, r, w, q, by, (j0, q.k - 1));
    reveal(at_point);
    assert(one_request(w, a, q.k, j)) by {
        reveal(buffer_part_source_known);
        reveal(buffer_part_held);
        reveal(buffer_part_record);
        reveal(one_request);
        assert(w.uses[j] is Some);
    }
    let q2 = Reading { j, ..q };
    assert(last_giver(dx, n, r, w, q2)) by {
        reveal(last_giver);
    }
    assert(args_ok(dx.den(), r.invocations[j].plan, r.invocations[j].args)) by {
        assert(invocation_physical(dx.den(), r.invocations[j]));
        reveal(invocation_physical);
    }
    lemma_giver_came(dx, n, r, w, q2, by);
}

/// **A fact about a value in a request's part of a buffer has its source**: each of its points came
/// from the last record of the request's buffer part whose plan states the value.
pub(crate) proof fn lemma_buffer_part_sourced(
    dx: DeploymentData,
    n: KeyParts,
    r: Run,
    w: BufferUseHistory,
    at: (int, int),
    by: (int, int),
    done: nat,
)
    requires
        readout_facts(dx) && buffer_parts_followed(dx, n) && parts_kept(dx),
        unfinished_physical(dx.den(), r, done),
        at.0 <= done,
        buffer_part_source_known(dx, n, r, w, at, by),
        in_a_part(entry_data(dx, r, at.0, at.1)),
    ensures
        entry_sourced(dx.den(), r, at.0, at.1),
{
    let ((k, x), d) = (at, dx.den());
    let (sk, a) = (r.invocations[k], entry_data(dx, r, k, x));
    let pk = sk.plan as int;
    lemma_finished_invocations(d, r, done);
    assert(0 <= k && pk < dx.plans@.len() && 0 <= x < dx.plans@[pk].entry@.len()) by {
        reveal(buffer_part_source_known);
    }
    lemma_plan_side(dx, n, pk, x, pk);
    assert(args_ok(d, sk.plan, sk.args)) by {
        assert(invocation_physical(d, sk));
        reveal(invocation_physical);
    }
    assert(entry_of(d, r, k)[x] == a.den()) by {
        reveal(PlanData::den);
    }
    assert(each_came(d, r, k, x)) by {
        assert(a matches AssertData::Stores { view, .. } && a.den() is Stores
            && a.den()->Stores_view == view.den() && view.den().guards.len() == 0) by {
            reveal(buffer_part_form);
            reveal(AssertData::den);
            reveal(ViewData::den);
        }
        reveal(each_came);
        assert forall|pt: Point| #[trigger]
            in_box(
                sk.args,
                pt,
                a.den()->Stores_view.rank,
                a.den()->Stores_view.bounds,
            ) implies exists|f: FactPoint| #[trigger]
            came_from(d, r, FactPoint { record: k, fact: x, at: pt }, f) by {
            assert(reads_buffer_part(dx, n, sk, a, pt)) by {
                reveal(reads_buffer_part);
            }
            let q = Reading { k, x, pt, j: k };
            assert(at_point(dx, n, r, w, q, by)) by {
                reveal(at_point);
            }
            lemma_buffer_part_point(dx, n, r, w, q, by);
        }
    }
    lemma_each_came(d, r, k, x);
}

} // verus!
