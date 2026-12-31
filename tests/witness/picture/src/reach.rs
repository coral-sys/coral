//! **Every value that a unit reads was there, or was written before by a unit of its plan**
//! (`reaching_defs_ok`), for every record that the plans admit and not for this run alone. No fact
//! is one of integers, so that half says nothing here.
use crate::{data::*, events::*, views::*};
#[cfg(verus_keep_ghost)]
use crate::seal::lemma_plan_event;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{reach_values::*, reach_values_order::*};
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// The item of place `s` that holds what `p` reads as member `j` of item `i`.
pub open spec fn item_from(s: TensorPlace, p: TensorPlace, i: int, j: int) -> int {
    if s.row.item == 1 {
        key_at(p, i, j)
    } else {
        0
    }
}

/// **Whoever knows the fact about `s` knows the one about `p`**: each number of `p` is a number of
/// `s`, at the same byte and of the same value.
pub open spec fn gives(s: TensorPlace, p: TensorPlace) -> bool {
    &&& s.buf == p.buf && s.node == p.node && s.group == p.group && s.buf < n_buffers()
    &&& forall|i: int, j: int, e: int| #[trigger]
        has(p, i, j, e) ==> {
            let i0 = item_from(s, p, i, j);
            has(s, i0, 0, e) && count_at(s.cell, i0, 0, e) == count_at(p.cell, i, j, e) && key_at(
                s,
                i0,
                0,
            ) == key_at(p, i, j)
        }
}

/// A fact about a place, at one of its numbers.
proof fn lemma_held(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
    p: TensorPlace,
    pt: Point,
)
    requires
        holds(cx, m, args, names, stores(p), env) && pt.len() == 3 && has(p, pt[0], pt[1], pt[2]),
    ensures
        stores_at(cx, m, args, names, view_of(p), target_of(p), env, pt),
{
    lemma_point(m, args, p, pt);
    lemma_box(args, p, pt);
    let a = stores(p);
    assert(a->Stores_view == view_of(p) && a->Stores_target == target_of(p));
    assert(in_box(args, pt, a->Stores_view.rank, a->Stores_view.bounds));
}

/// Two points whose cells are one byte have one number.
proof fn lemma_one_number(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    s: TensorPlace,
    p: TensorPlace,
    pt0: Point,
    pt: Point,
)
    requires
        cell_addr(m, args, pt0, cell_of(s)) == cell_addr(m, args, pt, cell_of(p)),
    ensures
        view_scalar(cx, m, args, view_of(p), pt) == view_scalar(cx, m, args, view_of(s), pt0),
{
    let (v, w) = (view_of(p), view_of(s));
    lemma_constant_linear_value(args, pt, 0);
    lemma_constant_linear_value(args, pt0, 0);
    assert(cell_value(m, args, pt, v.cells[0]) == cell_value(m, args, pt0, w.cells[0]));
    assert(Seq::new(1, |k: int| cell_value(m, args, pt, v.cells[k]).unwrap()) =~= Seq::new(
        1,
        |k: int| cell_value(m, args, pt0, w.cells[k]).unwrap(),
    ));
}

/// One number of `p`, read as one of `s`.
proof fn lemma_gives_point(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
    s: TensorPlace,
    p: TensorPlace,
    pt: Point,
)
    requires
        placed(args) && gives(s, p) && holds(cx, m, args, names, stores(s), env),
        in_box(args, pt, view_of(p).rank, view_of(p).bounds),
    ensures
        stores_at(cx, m, args, names, view_of(p), target_of(p), env, pt),
{
    lemma_box(args, p, pt);
    let (i, j, e) = (pt[0], pt[1], pt[2]);
    assert(has(p, i, j, e));
    assert(pt =~= seq![i, j, e]);
    let i0 = item_from(s, p, i, j);
    let pt0 = seq![i0, 0, e];
    lemma_held(cx, m, args, names, env, s, pt0);
    lemma_cell(m, args, s, pt0);
    lemma_cell(m, args, p, pt);
    lemma_key(m, args, s, pt0);
    lemma_key(m, args, p, pt);
    lemma_element(m, args, s, i0, 0, e);
    lemma_element(m, args, p, i, j, e);
    assert(target_id(m, args, names, target_of(p), pt) == target_id(
        m,
        args,
        names,
        target_of(s),
        pt0,
    ));
    lemma_one_number(cx, m, args, s, p, pt0, pt);
}

/// The same of the whole fact.
pub proof fn lemma_gives(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
    s: TensorPlace,
    p: TensorPlace,
)
    requires
        placed(args) && gives(s, p) && holds(cx, m, args, names, stores(s), env),
    ensures
        holds(cx, m, args, names, stores(p), env),
{
    assert forall|pt: Point| #[trigger]
        in_box(args, pt, view_of(p).rank, view_of(p).bounds) implies guards_defined(
        m,
        args,
        pt,
        view_of(p).guards,
    ) && stores_at(cx, m, args, names, view_of(p), target_of(p), env, pt) by {
        lemma_gives_point(cx, m, args, names, env, s, p, pt);
    }
}

// ---------------------------------------------------------------- Where each value comes from
/// The source of what is read at `p` in plan `q`: a fact before the plan, or the output of an
/// earlier unit.
pub open spec fn source_of(q: nat, buf: nat) -> ValSrc {
    if q == 0 {
        if buf == 0 {
            ValSrc::Entry(0)
        } else {
            ValSrc::Out(0, 0)
        }
    } else if q == 1 {
        if buf == 3 {
            ValSrc::Out(0, 0)
        } else {
            ValSrc::Entry((buf - 1) as nat)
        }
    } else if buf == 1 {
        ValSrc::Entry(0)
    } else if buf == 3 {
        ValSrc::Entry(1)
    } else if buf == 4 {
        ValSrc::Entry(2)
    } else {
        ValSrc::Out((buf - 5) as nat, 0)
    }
}

/// The place that the source is.
pub open spec fn source_place(q: nat, buf: nat) -> TensorPlace {
    match source_of(q, buf) {
        ValSrc::Entry(x) => entry_at(q, x),
        ValSrc::Out(u, o) => output_at(call_no(q, u)),
    }
}

/// `p` is read by unit `u` of plan `q`, or, at the plan's end, is one of the facts after it.
pub open spec fn read_there(q: nat, u: int, p: TensorPlace) -> bool {
    ||| 0 <= u < n_units(q) && exists|k: nat|
        k < n_in(call_no(q, u as nat)) && p == #[trigger] input_at(call_no(q, u as nat), k)
    ||| u == n_units(q) && exists|x: nat| x < n_exit(q) && p == #[trigger] exit_at(q, x)
}

/// The source gives what is read, and stands before the reader; whoever writes its buffer after it
/// stands behind the reader.
proof fn lemma_source_gives(q: nat, u: int, p: TensorPlace)
    requires
        q < n_plans() && read_there(q, u, p),
    ensures
        ({
            let s = source_place(q, p.buf);
            &&& p.buf < n_buffers() && s.buf == p.buf && gives(s, p)
            &&& (source_of(q, p.buf) matches ValSrc::Entry(x) ==> x < n_entry(q))
            &&& (source_of(q, p.buf) matches ValSrc::Out(u2, o) ==> u2 < u && o == 0 && call_no(
                q,
                u2,
            ) < 6 && u2 < n_units(q))
            &&& forall|u3: nat|
                u3 < u && (source_of(q, p.buf) matches ValSrc::Out(u2, _) ==> u2 < u3)
                    && #[trigger] call_no(q, u3) < 6 ==> output_at(call_no(q, u3)).buf != p.buf
        }),
{
    if 0 <= u < n_units(q) && exists|k: nat|
        k < n_in(call_no(q, u as nat)) && p == #[trigger] input_at(call_no(q, u as nat), k) {
        let k = choose|k: nat|
            k < n_in(call_no(q, u as nat)) && p == #[trigger] input_at(call_no(q, u as nat), k);
    } else {
        let x = choose|x: nat| x < n_exit(q) && p == #[trigger] exit_at(q, x);
    }
    lemma_read_place(q, u, p);
    let s = source_place(q, p.buf);
    assert forall|i: int, j: int, e: int| #[trigger] has(p, i, j, e) implies {
        let i0 = item_from(s, p, i, j);
        has(s, i0, 0, e) && count_at(s.cell, i0, 0, e) == count_at(p.cell, i, j, e) && key_at(
            s,
            i0,
            0,
        ) == key_at(p, i, j)
    } by {
        lemma_gives_at(q, p, i, j, e);
    }
}

/// The places that plan `q` reads, by its units or at its end, one by one.
pub open spec fn read_place(q: nat, p: TensorPlace) -> bool {
    ||| q == 0 && (p == input_at(0, 0) || p == output_at(0))
    ||| q == 1 && (p == input_at(1, 0) || p == input_at(1, 1) || p == output_at(0) || p
        == output_at(1))
    ||| q == 2 && (p == input_at(2, 0) || p == input_at(2, 1) || p == input_at(2, 2) || p
        == input_at(3, 0) || p == input_at(4, 0) || p == input_at(5, 0) || p == output_at(5))
}

/// What is read there is one of the places that `read_place` lists.
proof fn lemma_read_place(q: nat, u: int, p: TensorPlace)
    requires
        q < n_plans() && read_there(q, u, p),
    ensures
        read_place(q, p),
{
    if 0 <= u < n_units(q) && exists|k: nat|
        k < n_in(call_no(q, u as nat)) && p == #[trigger] input_at(call_no(q, u as nat), k) {
        let k = choose|k: nat|
            k < n_in(call_no(q, u as nat)) && p == #[trigger] input_at(call_no(q, u as nat), k);
        assert(call_no(q, u as nat) == q + u);
        if q == 0 {
            assert(u == 0 && k == 0);
        } else if q == 1 {
            assert(u == 0 && (k == 0 || k == 1));
        } else {
            assert(0 <= u < 5);
            if u == 0 {
                assert(k == 0 || k == 1 || k == 2);
            } else {
                assert(k == 0 && u < 4);
            }
        }
    } else {
        let x = choose|x: nat| x < n_exit(q) && p == #[trigger] exit_at(q, x);
        if q == 1 {
            assert(x == 0 || x == 1);
        } else {
            assert(x == 0);
        }
    }
}

/// One number that plan `q` reads at `p` is a number of its source, at the same byte and key. The
/// item is 0, 1 or 2, so its half is known, and the place is named before the counts are compared.
proof fn lemma_gives_at(q: nat, p: TensorPlace, i: int, j: int, e: int)
    requires
        read_place(q, p),
        has(p, i, j, e),
    ensures
        ({
            let s = source_place(q, p.buf);
            let i0 = item_from(s, p, i, j);
            has(s, i0, 0, e) && count_at(s.cell, i0, 0, e) == count_at(p.cell, i, j, e) && key_at(
                s,
                i0,
                0,
            ) == key_at(p, i, j)
        }),
{
    assert(1 <= p.items <= 3);
    if i == 2 {
        assert(i / 2 == 1);
    } else {
        assert(i == 0 || i == 1);
        assert(i / 2 == 0);
    }
    if q == 0 {
        if p == input_at(0, 0) {
        } else {
            assert(p == output_at(0));
        }
    } else if q == 1 {
        if p == input_at(1, 0) {
        } else if p == input_at(1, 1) {
        } else if p == output_at(0) {
        } else {
            assert(p == output_at(1));
        }
    } else {
        if p == input_at(2, 0) {
        } else if p == input_at(2, 1) {
        } else if p == input_at(2, 2) {
        } else if p == input_at(3, 0) {
        } else if p == input_at(4, 0) {
        } else if p == input_at(5, 0) {
        } else {
            assert(p == output_at(5));
        }
    }
}

/// A place that a plan starts with or that a unit writes is inside its buffer.
proof fn lemma_source_inside(q: nat, buf: nat)
    requires
        q < n_plans() && (source_of(q, buf) matches ValSrc::Entry(x) ==> x < n_entry(q)) && (
        source_of(q, buf) matches ValSrc::Out(u2, _) ==> call_no(q, u2) < 6),
    ensures
        inside(source_place(q, buf)),
{
    match source_of(q, buf) {
        ValSrc::Entry(x) => {
            lemma_places(q, 0);
            lemma_places(
                if x < q {
                    x
                } else {
                    q
                },
                0,
            );
        },
        ValSrc::Out(u2, _) => lemma_places(call_no(q, u2), 0),
    }
}

/// No unit between the source and the reader writes its buffer.
proof fn lemma_source_quiet(q: nat, args: Args, u: int, p: TensorPlace)
    requires
        args_ok(deployment(), q, args) && 0 <= u <= n_units(q) && read_there(q, u, p),
    ensures
        vals_quiet(
            deployment(),
            q,
            args,
            src_lo(source_of(q, p.buf)),
            u,
            stores(source_place(q, p.buf)),
        ),
{
    lemma_plans();
    let (d, src, s) = (deployment(), source_of(q, p.buf), source_place(q, p.buf));
    lemma_frame_bytes(q, args);
    lemma_source_gives(q, u, p);
    lemma_source_inside(q, p.buf);
    reveal(vals_quiet);
    reveal(src_lo);
    assert forall|u3: int, j3: int|
        src_lo(src) <= u3 < u && 0 <= j3 < contract_of(
            d,
            q,
            u3,
        ).events.len() implies #[trigger] writes_miss_at(
        contract_of(d, q, u3).events[j3],
        args,
        stores(s),
    ) by {
        assert(plan_event(d, q, u3, j3));
        lemma_plan_event(q, u3, j3);
        let c3 = call_no(q, u3 as nat);
        reveal(writes_miss_at);
        assert forall|m: Mem|
            views_write_bytes(m, args, call(c3).writes).disjoint(
                #[trigger] footprint(m, args, stores(s)),
            ) by {
            lemma_event_bytes(c3, m, args);
            lemma_fact_bytes(m, args, s);
            if c3 < 6 {
                lemma_places(c3, 0);
                assert(bytes_of(args, BufferId(output_at(c3).buf).0).disjoint(
                    bytes_of(args, BufferId(s.buf).0),
                ));
            }
        }
    }
}

/// **What is read has its source**: it is there before the reader, gives what is read, and no unit
/// between writes its buffer.
proof fn lemma_source(q: nat, args: Args, u: int, p: TensorPlace)
    requires
        args_ok(deployment(), q, args) && 0 <= u <= n_units(q) && read_there(q, u, p),
    ensures
        exists|gs: Seq<Affine>, ps: Seq<ValPiece>| #[trigger]
            parts_found(deployment(), q, args, u, stores(p), gs, ps),
{
    let d = deployment();
    lemma_frame_bytes(q, args);
    let (src, s) = (source_of(q, p.buf), source_place(q, p.buf));
    lemma_source_gives(q, u, p);
    assert(val_src_ok(d, q, u, stores(s), src)) by {
        reveal(val_src_ok);
        reveal(out_stores);
        reveal(stores);
        if let ValSrc::Out(u2, o) = src {
            lemma_unit(q, u2 as int);
        }
    }
    lemma_source_quiet(q, args, u, p);
    lemma_plain_carry(d, q, args, u, stores(s), src);
    let pc: ValPiece = (src, Seq::empty(), stores(s));
    assert(trans_ok(args, stores(s), stores(p), Seq::empty(), u)) by {
        reveal(trans_ok);
        assert forall|cx: CodecEnv, m: Mem, names: Names, env: Env|
            holds(cx, m, args, names, stores(s), env) implies #[trigger] holds(
            cx,
            m,
            args,
            names,
            stores(p),
            env,
        ) by {
            lemma_gives(cx, m, args, names, env, s, p);
        }
    }
    reveal(piece_ok);
    assert(piece_ok(d, q, args, u, stores(p), pc));
    assert(stores(p) is Stores) by {
        reveal(stores);
    }
    lemma_whole_part(d, q, args, u, stores(p), pc);
}

/// Every fact after a plan has its source.
proof fn lemma_exit_source(q: nat, args: Args, x: int)
    requires
        args_ok(deployment(), q, args) && 0 <= x < n_exit(q),
    ensures
        exit_found_any(deployment(), q, args, x),
{
    lemma_plans();
    lemma_frame_bytes(q, args);
    let (d, p) = (deployment(), exit_at(q, x as nat));
    reveal(exit_found_any);
    assert(d.plans[q as int].exit[x] == stores(p));
    lemma_source(q, args, n_units(q) as int, p);
    let (gs, ps) = choose|gs: Seq<Affine>, ps: Seq<ValPiece>| #[trigger]
        parts_found(d, q, args, n_units(q) as int, stores(p), gs, ps);
    assert(parts_found(
        d,
        q,
        args,
        d.plans[q as int].units.len() as int,
        d.plans[q as int].exit[x],
        gs,
        ps,
    ));
}

/// A port that its pieces give is found, in any plan.
proof fn lemma_found_by_pieces(d: Deployment, q: nat, args: Args, u: int, p: int, a: MemAssert)
    requires
        in_stores(d, q, u, p) == a,
        exists|gs: Seq<Affine>, ps: Seq<ValPiece>| #[trigger] parts_found(d, q, args, u, a, gs, ps),
    ensures
        port_found_any(d, q, args, u, p),
{
    reveal(port_found_any);
}

/// What port `p` of unit `u` asks to be stored.
proof fn lemma_port_stores(q: nat, u: int, p: int)
    requires
        q < deployment().plans.len() && 0 <= u < deployment().plans[q as int].units.len() && 0 <= p
            < contract_of(deployment(), q, u).inputs.len(),
    ensures
        in_stores(deployment(), q, u, p) == stores(input_at(call_no(q, u as nat), p as nat)),
        u <= n_units(q) && read_there(q, u, input_at(call_no(q, u as nat), p as nat)),
{
    lemma_plans();
    lemma_unit(q, u);
    reveal(in_stores);
}

/// Each port that a unit reads has its source.
proof fn lemma_port_source(q: nat, args: Args, u: int, p: int)
    requires
        q < deployment().plans.len() && args_ok(deployment(), q, args) && 0 <= u
            < deployment().plans[q as int].units.len() && 0 <= p < contract_of(
            deployment(),
            q,
            u,
        ).inputs.len(),
    ensures
        port_found_any(deployment(), q, args, u, p),
{
    let place = input_at(call_no(q, u as nat), p as nat);
    lemma_port_stores(q, u, p);
    lemma_source(q, args, u, place);
    lemma_found_by_pieces(deployment(), q, args, u, p, stores(place));
}

/// No port of a unit has points that read as zero.
proof fn lemma_port_zero(q: nat, u: int, p: int)
    requires
        q < deployment().plans.len() && 0 <= u < deployment().plans[q as int].units.len() && 0 <= p
            < contract_of(deployment(), q, u).inputs.len(),
    ensures
        contract_of(deployment(), q, u).inputs[p].zero.len() == 0,
{
    lemma_plans();
    lemma_unit(q, u);
}

/// **Every value read has its source.**
proof fn lemma_sources()
    ensures
        values_src_ok(deployment()),
{
    lemma_plans();
    let d = deployment();
    reveal(values_src_ok);
    assert forall|q: nat, args: Args, u: int, p: int|
        q < d.plans.len() && args_ok(d, q, args) && 0 <= u < d.plans[q as int].units.len() && 0 <= p
            < contract_of(d, q, u).inputs.len() implies #[trigger] port_found_any(
        d,
        q,
        args,
        u,
        p,
    ) by {
        lemma_port_source(q, args, u, p);
    }
    assert forall|q: nat, u: int, p: int|
        q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && 0 <= p < contract_of(
            d,
            q,
            u,
        ).inputs.len() implies (#[trigger] contract_of(d, q, u).inputs[p]).zero.len() == 0 by {
        lemma_port_zero(q, u, p);
    }
    assert forall|q: nat, args: Args, x: int|
        q < d.plans.len() && args_ok(d, q, args) && 0 <= x < d.plans[q as int].exit.len() && (
        d.plans[q as int].exit[x] is Stores) implies #[trigger] exit_found_any(d, q, args, x) by {
        lemma_exit_source(q, args, x);
    }
}

/// What unit `c` reads, no later unit computes, nor itself.
proof fn lemma_read_before(c: nat, c2: nat, p: nat)
    requires
        c <= c2 && computes(c2) && p < n_in(c),
    ensures
        input_at(c, p).node != c2 + 2,
{
}

/// No unit reads a node that it or a later one computes.
proof fn lemma_nodes_ordered()
    ensures
        nodes_ordered(deployment()),
{
    lemma_plans();
    let d = deployment();
    reveal(nodes_ordered);
    assert forall|q: nat, u: int, p: int|
        q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && 0 <= p < contract_of(
            d,
            q,
            u,
        ).inputs.len() implies #[trigger] port_nodes_before(d, q, u, p) by {
        reveal(port_nodes_before);
        lemma_unit(q, u);
        assert forall|u2: int, bi: int|
            u <= u2 < d.plans[q as int].units.len() && 0 <= bi < contract_of(
                d,
                q,
                u2,
            ).body.len() implies #[trigger] plan_unit(d, q, u2).binding.body_nodes[bi] != plan_unit(
            d,
            q,
            u,
        ).binding.inputs[p].node by {
            lemma_unit(q, u2);
            lemma_read_before(call_no(q, u as nat), call_no(q, u2 as nat), p as nat);
        }
    }
}

/// **What a unit reads reaches it.**
pub proof fn lemma_reaching()
    ensures
        reaching_defs_ok(deployment()),
{
    let d = deployment();
    assert forall|q: nat, u: int, j: int|
        q < d.plans.len() && #[trigger] plan_event(d, q, u, j) implies contract_of(
        d,
        q,
        u,
    ).events[j].int_pre.len() == 0 by {
        lemma_plan_event(q, u, j);
    }
    assert forall|q: nat, x: int|
        q < d.plans.len() && 0 <= x < d.plans[q as int].exit.len() implies (
    #[trigger] d.plans[q as int].exit[x]) is Stores by {
        lemma_unit(q, 0);
    }
    assert forall|st: PlanInvocation| #[trigger]
        invocation_shape_ok(d, st) && invocation_args_ok(d, st) implies events_int_pre(d, st)
        && int_exit_holds(d, st) by {
        assert forall|u: int, j: int|
            0 <= u < st.units.len() && 0 <= j < st.units[u].events.len() implies ints_hold(
            contract_of(d, st.plan, u).events[j].int_pre,
            (#[trigger] st.units[u].events[j]).m0,
            st.args,
        ) by {}
    }
    lemma_sources();
    lemma_nodes_ordered();
    lemma_prod_ok(d);
    lemma_values_sound(d);
}

} // verus!
