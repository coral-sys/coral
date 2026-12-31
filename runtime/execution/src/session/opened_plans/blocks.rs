//! **Whatever a plan that copies names on a GPU is one whole unit about which one of its own facts
//! speaks** (`blocks_said`). Each view of its events is on a host, or is the block of a unit
//! whose index is a parameter of the record. For a view that the event reads, an entry fact states
//! that same unit; for a view that it writes, an exit fact does.
//!
//! Another check gives the form of the writes to the caches and the states
//! (`restored_unit::stores_by_number`). Nothing else limits the reads: the entry facts state what
//! such a plan needs, not that it loads nothing more. A copy runs on the copy stream, so nothing
//! would order a byte that it names beyond its facts.
//!
//! A piece of a page about which no fact speaks, such as a proposer's rows, is no such unit. If a
//! plan copies one, the copies stay on the steps' queue.
#![allow(clippy::len_zero, reason = "Verus specifies Vec::len, not is_empty")]
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    staged_facts::table_open::contract_at,
    store_served::{plan_restores_value, unit_term},
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{cells_den, linears_den, views_den, DeviceData, FrameData, LinearData};
use coral_plan_ir::data::{
    AssertData, CellData, ContractData, DeploymentData, DeviceKindData, VarData, ViewData,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lemma_event_den;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::devices::{lemma_contract_den, lemma_unit_contract};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    page_copies::{by_param, page_by_params, placed_by_param},
    kept_covers::paged,
    recurrent_state_copies::state_by_params,
    kept_states::about_state,
};
use coral_plan_units::bindings::node_eq;
use coral_plan_dataflow::page_copies::{by_param_x, page_by_params_x, placed_by_param_x};
use coral_plan_dataflow::{
    kept_covers::paged_x, recurrent_state_copies::state_by_params_x, kept_states::about_state_x,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{args_ok, buffer_device, contract_of, is_host};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{
    view_index_words, views_footprint, views_index_words, views_write_bytes,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- The statement
/// Buffer `b` of plan `q` lies on a host.
// verus-lint: allow(no-new-open-spec): three lookups in the plan's own tables
pub open spec fn on_host(d: DeploymentData, q: int, b: u64) -> bool {
    let f = d.plans@[q].frame;
    let a = f.buffers@[b as int].alloc;
    b < f.buffers@.len() && a < f.allocs@.len() && f.allocs@[a as int].device < d.devices@.len()
        && d.devices@[f.allocs@[a as int].device as int].kind is Host
}

/// The fact states a unit of buffer `b` by an integer parameter of the record.
// verus-lint: allow(no-new-open-spec): the fact's own form
pub open spec fn says_unit_of(a: AssertData, b: u64) -> bool {
    by_param(a) && placed_by_param(a) && a->Stores_view.bounds@.len() > 0
        && a->Stores_view.cells@[0].buffer.0 == b
}

/// The bound is the constant `n`.
// verus-lint: allow(no-new-open-spec): one number
pub open spec fn is_number(l: LinearData, n: i64) -> bool {
    l.constant == n && l.terms@.len() == 0 && l.stride_terms@.len() == 0
}

/// **Cell `c` of the view is the block of the unit that fact `a` states**: every byte from the
/// first to the last of the unit, at a place that depends on no word in memory.
// verus-lint: allow(no-new-open-spec): the block's form, which verified startup compares
pub open spec fn block_of(v: ViewData, c: CellData, a: AssertData) -> bool {
    &&& says_unit_of(a, c.buffer.0) && v.rank == 1 && v.bounds@.len() == 1 && is_number(
        v.bounds@[0],
        unit_term(a).0,
    )
    &&& c.width == 1 && c.offset.words@.len() == 0 && c.offset.linear.constant == 0
        && c.offset.linear.stride_terms@.len() == 0
    &&& c.offset.linear.terms@ == seq![(1i64, VarData::Dim(0)), unit_term(a)]
}

/// The cell is on a host, or is the block of a unit that one of the facts states.
#[verifier::opaque]
pub open spec fn cell_said(
    d: DeploymentData,
    q: int,
    v: ViewData,
    c: CellData,
    facts: Seq<AssertData>,
) -> bool {
    on_host(d, q, c.buffer.0) || exists|y: int|
        0 <= y < facts.len() && block_of(v, c, #[trigger] facts[y])
}

/// Exit fact `y` of plan `q` is about a value that entry fact `x.1` of plan `x.0` reads by its
/// record's words, in the same buffer. If the exit fact is about a page, so is the entry fact; if
/// it is about a state, so is the entry fact.
// verus-lint: allow(no-new-open-spec): two facts side by side
pub open spec fn read_later(d: DeploymentData, q: int, y: int, x: (int, int)) -> bool {
    let (a, e) = (d.plans@[x.0].entry@[x.1], d.plans@[q].exit@[y]);
    plan_restores_value(d, q, x, y) && (page_by_params(e) ==> paged(a)) && (state_by_params(e)
        ==> about_state(a, false))
}

/// The cell is on a host, or is the block of a unit that an exit fact of the plan states,
/// about a value that some plan reads there.
#[verifier::opaque]
pub open spec fn cell_left(d: DeploymentData, q: int, v: ViewData, c: CellData) -> bool {
    on_host(d, q, c.buffer.0) || exists|y: int, x: (int, int)|
        0 <= y < d.plans@[q].exit@.len() && block_of(v, c, d.plans@[q].exit@[y])
            && #[trigger] read_later(d, q, y, x)
}

/// The view loads no word: it has no guard, and none of its cells is placed by a word.
#[verifier::opaque]
pub open spec fn wordless(v: ViewData) -> bool {
    &&& v.guards@.len() == 0
    &&& forall|i: int| 0 <= i < v.cells@.len() ==> (#[trigger] v.cells@[i]).offset.words@.len() == 0
    &&& forall|i: int|
        0 <= i < v.write_units@.len() ==> (#[trigger] v.write_units@[i]).offset.words@.len() == 0
}

/// The plan's facts cover what the contract's events read and write.
#[verifier::opaque]
pub open spec fn contract_said(d: DeploymentData, q: int, k: ContractData) -> bool {
    &&& forall|j: int, n: int|
        0 <= j < k.events@.len() && 0 <= n < k.events@[j].reads@.len() ==> wordless(
            #[trigger] k.events@[j].reads@[n],
        )
    &&& forall|j: int, n: int|
        0 <= j < k.events@.len() && 0 <= n < k.events@[j].writes@.len() ==> wordless(
            #[trigger] k.events@[j].writes@[n],
        )
    &&& forall|j: int, n: int, i: int|
        0 <= j < k.events@.len() && 0 <= n < k.events@[j].reads@.len() && 0 <= i
            < k.events@[j].reads@[n].cells@.len() ==> cell_said(
            d,
            q,
            k.events@[j].reads@[n],
            #[trigger] k.events@[j].reads@[n].cells@[i],
            d.plans@[q].entry@,
        )
    &&& forall|j: int, n: int, i: int|
        0 <= j < k.events@.len() && 0 <= n < k.events@[j].writes@.len() && 0 <= i
            < k.events@[j].writes@[n].write_units@.len() ==> cell_left(
            d,
            q,
            k.events@[j].writes@[n],
            #[trigger] k.events@[j].writes@[n].write_units@[i],
        )
}

/// **Each view of the events of plan `q` is on a host, or is one unit that a fact of the
/// plan states.**
#[verifier::opaque]
pub open spec fn blocks_said(d: DeploymentData, q: int) -> bool {
    forall|u: int|
        0 <= u < d.plans@[q].units@.len() ==> d.plans@[q].units@[u].contract.0 < d.contracts@.len()
            && contract_said(d, q, #[trigger] contract_at(d, q, u))
}

// ---------------------------------------------------------------- What it gives
/// Byte `x` lies in the unit that the fact states, at the record's parameters.
// verus-lint: allow(no-new-open-spec): one interval
pub open spec fn in_unit(args: Args, a: AssertData, x: Addr) -> bool {
    let (b, len) = (BufferId(a->Stores_view.cells@[0].buffer.0 as nat), unit_term(a).0 as int);
    unit_term(a).1 matches VarData::Param(p) && {
        &&& args.base.contains_key(b) && args.ints.contains_key(ParamId(p.0 as nat)) && x.device
            == args.base[b].device
        &&& len * args.ints[ParamId(p.0 as nat)] <= x.offset - args.base[b].offset < len
            * args.ints[ParamId(p.0 as nat)] + len
    }
}

/// The sum of two terms, the first of which has the factor 1.
proof fn lemma_two_terms(args: Args, pt: Point, ts: Seq<(int, Var)>, x: int, y: int)
    requires
        ts.len() == 2 && ts[0].0 == 1 && var_val(args, pt, ts[0].1) == Some(x) && var_val(
            args,
            pt,
            ts[1].1,
        ) == Some(y),
    ensures
        sum_terms(args, pt, ts, 2) == Some(x + ts[1].0 * y),
{
    assert(sum_terms(args, pt, ts, 0) == Some(0int));
    vstd::arithmetic::mul::lemma_mul_basics(x);
    assert(ts[0].0 * x == x);
    assert(sum_terms(args, pt, ts, 1) == Some(x));
    assert(sum_terms(args, pt, ts, 2) == Some(x + ts[1].0 * y));
}

/// A byte of such a block, at a point of its box, lies in the unit.
proof fn lemma_block_byte(
    v: ViewData,
    c: CellData,
    a: AssertData,
    at: (Mem, Args),
    pt: Point,
    x: Addr,
)
    requires
        block_of(v, c, a),
        in_box(at.1, pt, v.den().rank, v.den().bounds) && cell_bytes(
            at.0,
            at.1,
            pt,
            c.den(),
        ).contains(x),
    ensures
        in_unit(at.1, a, x),
{
    let (m, args) = at;
    let (len, z) = unit_term(a);
    let (l, o) = (c.offset.linear.den(), c.den().offset);
    assert(z is Param);
    assert(v.den().rank == 1 && v.den().bounds == linears_den(v.bounds@)) by {
        reveal(ViewData::den);
    }
    let bound = v.den().bounds[0];
    assert(bound == v.bounds@[0].den() && bound.terms.len() == 0 && bound.stride_terms.len() == 0);
    assert(sum_terms(args, pt, bound.terms, 0) == Some(0int) && sum_strides(
        args,
        pt,
        bound.stride_terms,
        0,
    ) == Some(0int));
    assert(eval_linear(args, pt, bound) == Some(len as int));
    assert(pt.len() == 1 && 0 <= pt[0] < len);
    assert(o.linear == l && o.words.len() == 0);
    assert(l.terms.len() == 2 && l.terms[0] == (1int, Var::Dim(DimId(0))) && l.terms[1] == (
        len as int,
        z.den(),
    ));
    assert(sum_words(m, args, pt, o.words, 0) == Some(0int));
    assert(eval_affine(m, args, pt, o) is Some);
    assert(sum_strides(args, pt, l.stride_terms, 0) == Some(0int));
    assert(var_val(args, pt, l.terms[0].1) == Some(pt[0]));
    assert(sum_terms(args, pt, l.terms, 2) is Some);
    assert(var_val(args, pt, l.terms[1].1) is Some);
    let g = args.ints[ParamId(z->Param_0.0 as nat)];
    assert(var_val(args, pt, l.terms[1].1) == Some(g));
    lemma_two_terms(args, pt, l.terms, pt[0], g);
    assert(sum_terms(args, pt, l.terms, 2) == Some(pt[0] + len * g));
}

/// A cell on a host names no byte of a GPU.
proof fn lemma_host_cell(
    d: DeploymentData,
    q: int,
    c: CellData,
    at: (Mem, Args),
    pt: Point,
    x: Addr,
)
    requires
        0 <= q < d.plans@.len() && args_ok(d.den(), q as nat, at.1),
        on_host(d, q, c.buffer.0) && cell_bytes(at.0, at.1, pt, c.den()).contains(x),
    ensures
        is_host(d.den().devices, x.device),
{
    reveal(DeploymentData::den);
    reveal(FrameData::den);
    coral_plan_devices::devices::lemma_plan_den(d.plans@[q]);
    let (f, b) = (d.den().plans[q].frame, BufferId(c.buffer.0 as nat));
    assert(f == d.plans@[q].frame.den());
    assert(f.buffers.contains_key(b));
    assert(at.1.base[b].device == buffer_device(f, b));
    let n = d.plans@[q].frame.allocs@[d.plans@[q].frame.buffers@[b.0 as int].alloc as int].device;
    assert(x.device == DeviceId(n as nat));
    assert(d.den().devices[n as int] == d.devices@[n as int].den());
}

/// A view without words loads none.
proof fn lemma_wordless(v: ViewData, args: Args, x: Addr)
    requires
        wordless(v),
    ensures
        !view_index_words(args, v.den()).contains(x),
        forall|pt: Point|
            !(#[trigger] guards_reads(args, pt, v.den().guards)).contains(x) && !cells_reads(
                args,
                pt,
                v.den().cells,
            ).contains(x) && !cells_reads(args, pt, v.den().write_units).contains(x),
{
    reveal(wordless);
    assert(v.den().guards.len() == 0 && v.den().cells == cells_den(v.cells@) && v.den().write_units
        == cells_den(v.write_units@)) by {
        reveal(ViewData::den);
    }
    assert forall|pt: Point|
        !(#[trigger] guards_reads(args, pt, v.den().guards)).contains(x) && !cells_reads(
            args,
            pt,
            v.den().cells,
        ).contains(x) && !cells_reads(args, pt, v.den().write_units).contains(x) by {
        assert forall|i: int| 0 <= i < v.den().cells.len() implies !(#[trigger] affine_reads(
            args,
            pt,
            v.den().cells[i].offset,
        )).contains(x) by {
            assert(v.den().cells[i] == v.cells@[i].den());
        }
        assert forall|i: int| 0 <= i < v.den().write_units.len() implies !(#[trigger] affine_reads(
            args,
            pt,
            v.den().write_units[i].offset,
        )).contains(x) by {
            assert(v.den().write_units[i] == v.write_units@[i].den());
        }
    }
}

/// Event `uj.1` of unit `uj.0`, in terms of the plan's data.
proof fn lemma_event_at(d: DeploymentData, q: int, uj: (int, int))
    requires
        blocks_said(d, q) && 0 <= q < d.plans@.len() && 0 <= uj.0 < d.plans@[q].units@.len(),
        0 <= uj.1 < contract_of(d.den(), q as nat, uj.0).events.len(),
    ensures
        ({
            let (k, e) = (
                contract_at(d, q, uj.0),
                contract_of(d.den(), q as nat, uj.0).events[uj.1],
            );
            contract_said(d, q, k) && uj.1 < k.events@.len() && e.reads == views_den(
                k.events@[uj.1].reads@,
            ) && e.writes == views_den(k.events@[uj.1].writes@)
        }),
{
    let k = contract_at(d, q, uj.0);
    assert(contract_said(d, q, k) && d.plans@[q].units@[uj.0].contract.0 < d.contracts@.len()) by {
        reveal(blocks_said);
    }
    lemma_unit_contract(d, q, uj.0);
    lemma_contract_den(k);
    lemma_event_den(k.events@[uj.1]);
}

/// `contract_said` for view `n` that event `j` reads.
proof fn lemma_read_said(d: DeploymentData, q: int, k: ContractData, j: int, n: int)
    requires
        contract_said(d, q, k) && 0 <= j < k.events@.len() && 0 <= n < k.events@[j].reads@.len(),
    ensures
        wordless(k.events@[j].reads@[n]),
        forall|i: int|
            0 <= i < k.events@[j].reads@[n].cells@.len() ==> cell_said(
                d,
                q,
                k.events@[j].reads@[n],
                #[trigger] k.events@[j].reads@[n].cells@[i],
                d.plans@[q].entry@,
            ),
{
    reveal(contract_said);
}

/// `contract_said` for view `n` that event `j` writes.
proof fn lemma_write_said(d: DeploymentData, q: int, k: ContractData, j: int, n: int)
    requires
        contract_said(d, q, k) && 0 <= j < k.events@.len() && 0 <= n < k.events@[j].writes@.len(),
    ensures
        wordless(k.events@[j].writes@[n]),
        forall|i: int|
            0 <= i < k.events@[j].writes@[n].write_units@.len() ==> cell_left(
                d,
                q,
                k.events@[j].writes@[n],
                #[trigger] k.events@[j].writes@[n].write_units@[i],
            ),
{
    reveal(contract_said);
}

/// **No event of the plan loads an index word.**
pub proof fn lemma_no_words(d: DeploymentData, q: int, uj: (int, int), args: Args)
    requires
        blocks_said(d, q) && 0 <= q < d.plans@.len() && 0 <= uj.0 < d.plans@[q].units@.len(),
        0 <= uj.1 < contract_of(d.den(), q as nat, uj.0).events.len(),
    ensures
        views_index_words(args, contract_of(d.den(), q as nat, uj.0).events[uj.1].reads) == ISet::<
            Addr,
        >::empty(),
        views_index_words(args, contract_of(d.den(), q as nat, uj.0).events[uj.1].writes) == ISet::<
            Addr,
        >::empty(),
{
    let (k, e) = (contract_at(d, q, uj.0), contract_of(d.den(), q as nat, uj.0).events[uj.1]);
    lemma_event_at(d, q, uj);
    assert forall|x: Addr| !(#[trigger] views_index_words(args, e.reads).contains(x)) by {
        assert forall|n: int| 0 <= n < e.reads.len() implies !(#[trigger] view_index_words(
            args,
            e.reads[n],
        )).contains(x) by {
            lemma_read_said(d, q, k, uj.1, n);
            lemma_wordless(k.events@[uj.1].reads@[n], args, x);
        }
    }
    assert forall|x: Addr| !(#[trigger] views_index_words(args, e.writes).contains(x)) by {
        assert forall|n: int| 0 <= n < e.writes.len() implies !(#[trigger] view_index_words(
            args,
            e.writes[n],
        )).contains(x) by {
            lemma_write_said(d, q, k, uj.1, n);
            lemma_wordless(k.events@[uj.1].writes@[n], args, x);
        }
    }
    assert(views_index_words(args, e.reads) =~= ISet::<Addr>::empty() && views_index_words(
        args,
        e.writes,
    ) =~= ISet::<Addr>::empty());
}

/// A byte that a view without words names is a byte of one of its cells, at a point of its box.
proof fn lemma_read_cell(v: ViewData, at: (Mem, Args), x: Addr) -> (r: (Point, int))
    requires
        wordless(v) && view_footprint(at.0, at.1, v.den()).contains(x),
    ensures
        in_box(at.1, r.0, v.den().rank, v.den().bounds) && 0 <= r.1 < v.cells@.len() && cell_bytes(
            at.0,
            at.1,
            r.0,
            v.cells@[r.1].den(),
        ).contains(x),
{
    let (m, args) = at;
    lemma_wordless(v, args, x);
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, v.den().rank, v.den().bounds) && (guards_reads(
            args,
            pt,
            v.den().guards,
        ).contains(x) || cells_reads(args, pt, v.den().cells).contains(x) || cells_reads(
            args,
            pt,
            v.den().write_units,
        ).contains(x) || (guards_hold(m, args, pt, v.den().guards) && cells_bytes(
            m,
            args,
            pt,
            v.den().cells,
        ).contains(x)));
    assert(cells_bytes(m, args, pt, v.den().cells).contains(x));
    assert(v.den().cells == cells_den(v.cells@)) by {
        reveal(ViewData::den);
    }
    let i = choose|i: int|
        0 <= i < v.den().cells.len() && #[trigger] cell_bytes(
            m,
            args,
            pt,
            v.den().cells[i],
        ).contains(x);
    assert(v.den().cells[i] == v.cells@[i].den());
    (pt, i)
}

/// A byte that a view may write is a byte of one of its write units, at a point of its box.
proof fn lemma_write_cell(v: ViewData, at: (Mem, Args), x: Addr) -> (r: (Point, int))
    requires
        view_write_bytes(at.0, at.1, v.den()).contains(x),
    ensures
        in_box(at.1, r.0, v.den().rank, v.den().bounds) && 0 <= r.1 < v.write_units@.len()
            && cell_bytes(at.0, at.1, r.0, v.write_units@[r.1].den()).contains(x),
{
    let (m, args) = at;
    let pt = choose|pt: Point| #[trigger]
        point_ok(m, args, v.den(), pt) && cells_bytes(m, args, pt, v.den().write_units).contains(x);
    assert(v.den().write_units == cells_den(v.write_units@)) by {
        reveal(ViewData::den);
    }
    let i = choose|i: int|
        0 <= i < v.den().write_units.len() && #[trigger] cell_bytes(
            m,
            args,
            pt,
            v.den().write_units[i],
        ).contains(x);
    assert(v.den().write_units[i] == v.write_units@[i].den());
    (pt, i)
}

/// **A byte of a GPU that an event of the plan reads lies in a unit that an entry fact states.**
pub proof fn lemma_read_named(
    d: DeploymentData,
    q: int,
    uj: (int, int),
    at: (Mem, Args),
    x: Addr,
) -> (y: int)
    requires
        blocks_said(d, q) && 0 <= q < d.plans@.len() && 0 <= uj.0 < d.plans@[q].units@.len()
            && args_ok(d.den(), q as nat, at.1),
        0 <= uj.1 < contract_of(d.den(), q as nat, uj.0).events.len(),
        views_footprint(
            at.0,
            at.1,
            contract_of(d.den(), q as nat, uj.0).events[uj.1].reads,
        ).contains(x) && !is_host(d.den().devices, x.device),
    ensures
        0 <= y < d.plans@[q].entry@.len() && says_unit_of(
            d.plans@[q].entry@[y],
            d.plans@[q].entry@[y]->Stores_view.cells@[0].buffer.0,
        ) && in_unit(at.1, d.plans@[q].entry@[y], x),
{
    let (k, e) = (contract_at(d, q, uj.0), contract_of(d.den(), q as nat, uj.0).events[uj.1]);
    lemma_event_at(d, q, uj);
    let n = choose|n: int|
        0 <= n < e.reads.len() && #[trigger] view_footprint(at.0, at.1, e.reads[n]).contains(x);
    let v = k.events@[uj.1].reads@[n];
    assert(e.reads[n] == v.den());
    lemma_read_said(d, q, k, uj.1, n);
    let (pt, i) = lemma_read_cell(v, at, x);
    let c = v.cells@[i];
    assert(cell_said(d, q, v, k.events@[uj.1].reads@[n].cells@[i], d.plans@[q].entry@));
    reveal(cell_said);
    if on_host(d, q, c.buffer.0) {
        lemma_host_cell(d, q, c, at, pt, x);
    }
    let y = choose|y: int|
        0 <= y < d.plans@[q].entry@.len() && block_of(v, c, #[trigger] d.plans@[q].entry@[y]);
    lemma_block_byte(v, c, d.plans@[q].entry@[y], at, pt, x);
    y
}

/// **A byte of a GPU that an event of the plan may write lies in a unit that an exit fact states.**
pub proof fn lemma_write_named(
    d: DeploymentData,
    q: int,
    uj: (int, int),
    at: (Mem, Args),
    x: Addr,
) -> (r: (int, (int, int)))
    requires
        blocks_said(d, q) && 0 <= q < d.plans@.len() && 0 <= uj.0 < d.plans@[q].units@.len()
            && args_ok(d.den(), q as nat, at.1),
        0 <= uj.1 < contract_of(d.den(), q as nat, uj.0).events.len(),
        views_write_bytes(
            at.0,
            at.1,
            contract_of(d.den(), q as nat, uj.0).events[uj.1].writes,
        ).contains(x) && !is_host(d.den().devices, x.device),
    ensures
        0 <= r.0 < d.plans@[q].exit@.len() && says_unit_of(
            d.plans@[q].exit@[r.0],
            d.plans@[q].exit@[r.0]->Stores_view.cells@[0].buffer.0,
        ) && in_unit(at.1, d.plans@[q].exit@[r.0], x),
        read_later(d, q, r.0, r.1),
{
    let (k, e) = (contract_at(d, q, uj.0), contract_of(d.den(), q as nat, uj.0).events[uj.1]);
    lemma_event_at(d, q, uj);
    let n = choose|n: int|
        0 <= n < e.writes.len() && #[trigger] view_write_bytes(at.0, at.1, e.writes[n]).contains(x);
    let v = k.events@[uj.1].writes@[n];
    assert(e.writes[n] == v.den());
    lemma_write_said(d, q, k, uj.1, n);
    let (pt, i) = lemma_write_cell(v, at, x);
    let c = v.write_units@[i];
    assert(cell_left(d, q, v, k.events@[uj.1].writes@[n].write_units@[i]));
    reveal(cell_left);
    if on_host(d, q, c.buffer.0) {
        lemma_host_cell(d, q, c, at, pt, x);
    }
    let (y, z) = choose|y: int, z: (int, int)|
        0 <= y < d.plans@[q].exit@.len() && block_of(v, c, d.plans@[q].exit@[y])
            && #[trigger] read_later(d, q, y, z);
    lemma_block_byte(v, c, d.plans@[q].exit@[y], at, pt, x);
    (y, z)
}

// ---------------------------------------------------------------- The check
/// Decides `on_host`.
fn check_on_host(d: &DeploymentData, q: usize, b: u64) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r ==> on_host(*d, q as int, b),
{
    let f = &d.plans[q].frame;
    if b >= f.buffers.len() as u64 {
        return false;
    }
    let a = f.buffers[b as usize].alloc;
    if a >= f.allocs.len() as u64 {
        return false;
    }
    let g = f.allocs[a as usize].device;
    g < d.devices.len() as u64 && matches!(d.devices[g as usize].kind, DeviceKindData::Host)
}

/// Decides `block_of`.
fn check_block_of(v: &ViewData, c: &CellData, a: &AssertData) -> (r: bool)
    ensures
        r ==> block_of(*v, *c, *a),
{
    if !by_param_x(a) || !placed_by_param_x(a) {
        return false;
    }
    let AssertData::Stores { view, .. } = a else {
        return false;
    };
    let ts = &view.cells[0].offset.linear.terms;
    let (len, VarData::Param(p)) = &ts[ts.len() - 1] else {
        return false;
    };
    if view.bounds.is_empty() || view.cells[0].buffer.0 != c.buffer.0 || v.rank != 1
        || v.bounds.len() != 1 || c.width != 1 {
        return false;
    }
    let (n, o) = (&v.bounds[0], &c.offset);
    if n.constant != *len || !n.terms.is_empty() || !n.stride_terms.is_empty()
        || !o.words.is_empty() || o.linear.constant != 0 || !o.linear.stride_terms.is_empty()
        || o.linear.terms.len() != 2 {
        return false;
    }
    let (one, VarData::Dim(0)) = &o.linear.terms[0] else {
        return false;
    };
    let (by, VarData::Param(g)) = &o.linear.terms[1] else {
        return false;
    };
    if *one != 1 || *by != *len || g.0 != p.0 {
        return false;
    }
    assert(o.linear.terms@ =~= seq![(1i64, VarData::Dim(0)), unit_term(*a)]);
    true
}

/// Decides `cell_said`.
fn check_cell_said(
    d: &DeploymentData,
    q: usize,
    v: &ViewData,
    c: &CellData,
    facts: &[AssertData],
) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r ==> cell_said(*d, q as int, *v, *c, facts@),
{
    if check_on_host(d, q, c.buffer.0) {
        proof {
            reveal(cell_said);
        }
        return true;
    }
    let mut y: usize = 0;
    while y < facts.len()
        invariant
            y <= facts@.len(),
        decreases facts@.len() - y,
    {
        if check_block_of(v, c, &facts[y]) {
            assert(block_of(*v, *c, facts@[y as int]));
            proof {
                reveal(cell_said);
            }
            return true;
        }
        y += 1;
    }
    false
}

/// Decides `cell_said` for every cell of the list.
fn check_cells_said(
    d: &DeploymentData,
    q: usize,
    v: &ViewData,
    cs: &[CellData],
    facts: &[AssertData],
) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r ==> forall|i: int|
            0 <= i < cs@.len() ==> cell_said(*d, q as int, *v, #[trigger] cs@[i], facts@),
{
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len() && q < d.plans@.len(),
            forall|x: int| 0 <= x < i ==> cell_said(*d, q as int, *v, #[trigger] cs@[x], facts@),
        decreases cs@.len() - i,
    {
        if !check_cell_said(d, q, v, &cs[i], facts) {
            return false;
        }
        i += 1;
    }
    true
}

/// Whether an entry fact of some plan reads, by its record's words, the value that exit fact `y` of
/// plan `q` is about.
fn check_read_later(d: &DeploymentData, q: usize, y: usize) -> (r: bool)
    requires
        q < d.plans@.len() && y < d.plans@[q as int].exit@.len(),
        placed_by_param(d.plans@[q as int].exit@[y as int]) && by_param(
            d.plans@[q as int].exit@[y as int],
        ),
    ensures
        r ==> exists|x: (int, int)| #[trigger] read_later(*d, q as int, y as int, x),
{
    let e = &d.plans[q].exit[y];
    let AssertData::Stores { view: w, target: t } = e else {
        return false;
    };
    let (page, state) = (page_by_params_x(e), state_by_params_x(e));
    let mut p: usize = 0;
    while p < d.plans.len()
        invariant
            q < d.plans@.len() && y < d.plans@[q as int].exit@.len() && *e
                == d.plans@[q as int].exit@[y as int],
            *e == (AssertData::Stores { view: *w, target: *t }) && w.cells@.len() > 0
                && placed_by_param(*e) && by_param(*e),
            page == page_by_params(*e) && state == state_by_params(*e),
        decreases d.plans@.len() - p,
    {
        let es = &d.plans[p].entry;
        let mut x: usize = 0;
        while x < es.len()
            invariant
                p < d.plans@.len() && es@ == d.plans@[p as int].entry@,
                q < d.plans@.len() && y < d.plans@[q as int].exit@.len() && *e
                    == d.plans@[q as int].exit@[y as int],
                *e == (AssertData::Stores { view: *w, target: *t }) && w.cells@.len() > 0
                    && placed_by_param(*e) && by_param(*e),
                page == page_by_params(*e) && state == state_by_params(*e),
            decreases es@.len() - x,
        {
            if let AssertData::Stores { view: v, target: s } = &es[x] {
                if v.cells.len() > 0 && v.cells[0].buffer.0 == w.cells[0].buffer.0 && node_eq(
                    &s.node,
                    &t.node,
                ) && !by_param_x(&es[x]) && (!page || paged_x(&es[x])) && (!state || about_state_x(
                    &es[x],
                    false,
                )) {
                    assert(read_later(*d, q as int, y as int, (p as int, x as int)));
                    return true;
                }
            }
            x += 1;
        }
        p += 1;
    }
    false
}

/// Decides `cell_left` for every cell of the list.
fn check_cells_left(d: &DeploymentData, q: usize, v: &ViewData, cs: &[CellData]) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r ==> forall|i: int| 0 <= i < cs@.len() ==> cell_left(*d, q as int, *v, #[trigger] cs@[i]),
{
    let facts = &d.plans[q].exit;
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len() && q < d.plans@.len() && facts@ == d.plans@[q as int].exit@,
            forall|x: int| 0 <= x < i ==> cell_left(*d, q as int, *v, #[trigger] cs@[x]),
        decreases cs@.len() - i,
    {
        let c = &cs[i];
        let mut ok = check_on_host(d, q, c.buffer.0);
        proof {
            reveal(cell_left);
        }
        let mut y: usize = 0;
        while !ok && y < facts.len()
            invariant
                y <= facts@.len() && q < d.plans@.len() && facts@ == d.plans@[q as int].exit@,
                ok ==> cell_left(*d, q as int, *v, *c),
            decreases facts@.len() - y,
        {
            if check_block_of(v, c, &facts[y]) && check_read_later(d, q, y) {
                proof {
                    reveal(cell_left);
                }
                ok = true;
            }
            y += 1;
        }
        if !ok {
            return false;
        }
        i += 1;
    }
    true
}

/// Whether no cell of the list is placed by a word.
fn check_cells_wordless(cs: &[CellData]) -> (r: bool)
    ensures
        r ==> forall|i: int| 0 <= i < cs@.len() ==> (#[trigger] cs@[i]).offset.words@.len() == 0,
{
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len(),
            forall|x: int| 0 <= x < i ==> (#[trigger] cs@[x]).offset.words@.len() == 0,
        decreases cs@.len() - i,
    {
        if cs[i].offset.words.len() != 0 {
            return false;
        }
        i += 1;
    }
    true
}

/// Checks the views of a list: the cells of those that an event reads, or the write units of those
/// that it writes (`writes`).
fn check_views_said(d: &DeploymentData, q: usize, vs: &[ViewData], writes: bool) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r ==> forall|n: int| 0 <= n < vs@.len() ==> wordless(#[trigger] vs@[n]),
        r && !writes ==> forall|n: int, i: int|
            0 <= n < vs@.len() && 0 <= i < vs@[n].cells@.len() ==> cell_said(
                *d,
                q as int,
                vs@[n],
                #[trigger] vs@[n].cells@[i],
                d.plans@[q as int].entry@,
            ),
        r && writes ==> forall|n: int, i: int|
            0 <= n < vs@.len() && 0 <= i < vs@[n].write_units@.len() ==> cell_left(
                *d,
                q as int,
                vs@[n],
                #[trigger] vs@[n].write_units@[i],
            ),
{
    let mut n: usize = 0;
    while n < vs.len()
        invariant
            n <= vs@.len() && q < d.plans@.len(),
            forall|x: int| 0 <= x < n ==> wordless(#[trigger] vs@[x]),
            !writes ==> forall|x: int, i: int|
                0 <= x < n && 0 <= i < vs@[x].cells@.len() ==> cell_said(
                    *d,
                    q as int,
                    vs@[x],
                    #[trigger] vs@[x].cells@[i],
                    d.plans@[q as int].entry@,
                ),
            writes ==> forall|x: int, i: int|
                0 <= x < n && 0 <= i < vs@[x].write_units@.len() ==> cell_left(
                    *d,
                    q as int,
                    vs@[x],
                    #[trigger] vs@[x].write_units@[i],
                ),
        decreases vs@.len() - n,
    {
        let v = &vs[n];
        let ok = if writes {
            check_cells_left(d, q, v, v.write_units.as_slice())
        } else {
            check_cells_said(d, q, v, v.cells.as_slice(), d.plans[q].entry.as_slice())
        };
        if !ok || v.guards.len() != 0 || !check_cells_wordless(v.cells.as_slice())
            || !check_cells_wordless(v.write_units.as_slice()) {
            return false;
        }
        assert(wordless(vs@[n as int])) by {
            reveal(wordless);
        }
        n += 1;
    }
    true
}

/// Decides `contract_said`.
fn check_contract_said(d: &DeploymentData, q: usize, k: &ContractData) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r ==> contract_said(*d, q as int, *k),
{
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len() && q < d.plans@.len(),
            forall|x: int, n: int|
                0 <= x < j && 0 <= n < k.events@[x].reads@.len() ==> wordless(
                    #[trigger] k.events@[x].reads@[n],
                ),
            forall|x: int, n: int|
                0 <= x < j && 0 <= n < k.events@[x].writes@.len() ==> wordless(
                    #[trigger] k.events@[x].writes@[n],
                ),
            forall|x: int, n: int, i: int|
                0 <= x < j && 0 <= n < k.events@[x].reads@.len() && 0 <= i
                    < k.events@[x].reads@[n].cells@.len() ==> cell_said(
                    *d,
                    q as int,
                    k.events@[x].reads@[n],
                    #[trigger] k.events@[x].reads@[n].cells@[i],
                    d.plans@[q as int].entry@,
                ),
            forall|x: int, n: int, i: int|
                0 <= x < j && 0 <= n < k.events@[x].writes@.len() && 0 <= i
                    < k.events@[x].writes@[n].write_units@.len() ==> cell_left(
                    *d,
                    q as int,
                    k.events@[x].writes@[n],
                    #[trigger] k.events@[x].writes@[n].write_units@[i],
                ),
        decreases k.events@.len() - j,
    {
        let e = &k.events[j];
        if !check_views_said(d, q, e.reads.as_slice(), false) || !check_views_said(
            d,
            q,
            e.writes.as_slice(),
            true,
        ) {
            return false;
        }
        j += 1;
    }
    proof {
        reveal(contract_said);
    }
    true
}

/// Checks `blocks_said`. `Err` names the unit of plan `q` that names something on a GPU that no
/// fact of the plan states, or that has no contract.
pub fn check_blocks(d: &DeploymentData, q: usize) -> (r: Result<(), usize>)
    requires
        q < d.plans@.len(),
    ensures
        r is Ok ==> blocks_said(*d, q as int),
{
    let units = &d.plans[q].units;
    let mut u: usize = 0;
    while u < units.len()
        invariant
            u <= units@.len() && q < d.plans@.len() && units@ == d.plans@[q as int].units@,
            forall|x: int|
                0 <= x < u ==> (#[trigger] d.plans@[q as int].units@[x]).contract.0
                    < d.contracts@.len(),
            forall|x: int|
                0 <= x < u ==> contract_said(*d, q as int, #[trigger] contract_at(*d, q as int, x)),
        decreases units@.len() - u,
    {
        let c = units[u].contract.0;
        if c >= d.contracts.len() as u64 || !check_contract_said(d, q, &d.contracts[c as usize]) {
            return Err(u);
        }
        assert(contract_said(*d, q as int, contract_at(*d, q as int, u as int))) by {
            assert(d.contracts@[c as int] == contract_at(*d, q as int, u as int));
        }
        u += 1;
    }
    proof {
        reveal(blocks_said);
    }
    Ok(())
}

} // verus!
#[cfg(test)]
#[path = "blocks_tests.rs"]
mod tests;
