//! **Whether the last event of a contract may write all of its outputs** (`check_last_writes`),
//! asked of the plan's data. Then a written-down result can let the earlier events do nothing.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#[cfg(verus_keep_ghost)]
use super::bytes::{all_bytes, byte_of, plain};
use super::met::*;
#[cfg(verus_keep_ghost)]
use super::rows::{all_rows, lemma_rows_written};
use coral_plan_analysis::ranges::*;
use coral_plan_ir::data::*;
use coral_plan_ir::terms::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::prefixes::{lemma_linear_prefix, prefix_of};
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// **The last event may write every byte of the outputs**, at all arguments in the ranges `ps`.
#[verifier::opaque]
pub open spec fn last_writes(k: KernelContract, ps: Seq<Ivl>) -> bool {
    forall|args: Args, m: Mem| params_in(args, ps) ==> #[trigger] outputs_written(k, args, m)
}

/// Where the bound `a` has a value, `b` has one that is no less.
pub open spec fn bound_reaches(a: Linear, b: Linear, ps: Seq<Ivl>) -> bool {
    forall|args: Args, pt: Point| #[trigger]
        params_in(args, ps) && #[trigger] eval_linear(args, pt, a) is Some ==> (eval_linear(
            args,
            pt,
            b,
        ) matches Some(y) && eval_linear(args, pt, a)->0 <= y)
}

/// Write view `w` has each element of the plain view `v`: at the same places, and at least as many.
pub open spec fn has_elements(v: View, w: View, ps: Seq<Ivl>) -> bool {
    &&& v.rank == w.rank && w.bounds.len() == w.rank && w.guards.len() == 0 && w.write_units
        == v.cells
    &&& forall|d: int| 0 <= d < v.rank ==> bound_reaches(#[trigger] v.bounds[d], w.bounds[d], ps)
}

/// Each point of `v` is in the box of `w`.
pub proof fn lemma_in_box_reaches(v: View, w: View, ps: Seq<Ivl>, args: Args, pt: Point)
    requires
        has_elements(v, w, ps) && params_in(args, ps) && in_box(args, pt, v.rank, v.bounds),
    ensures
        in_box(args, pt, w.rank, w.bounds),
{
    assert forall|d: int|
        #![trigger eval_linear(args, pt, w.bounds[d])]
        0 <= d < w.rank implies match eval_linear(args, pt, w.bounds[d]) {
        Some(b) => 0 <= pt[d] < b,
        None => false,
    } by {
        assert(eval_linear(args, pt, v.bounds[d]) is Some);
        assert(bound_reaches(v.bounds[d], w.bounds[d], ps));
    }
}

/// Then it writes all of its bytes.
proof fn lemma_has_elements(v: View, w: View, ps: Seq<Ivl>, args: Args, m: Mem, pt: Point, x: Addr)
    requires
        has_elements(v, w, ps) && params_in(args, ps) && plain(v),
        point_ok(m, args, v, pt) && cell_bytes(m, args, pt, v.cells[0]).contains(x),
    ensures
        view_write_bytes(m, args, w).contains(x),
{
    lemma_in_box_reaches(v, w, ps, args, pt);
    assert(point_ok(m, args, w, pt));
    assert(cell_bytes(m, args, pt, w.write_units[0]).contains(x));
    assert(cells_bytes(m, args, pt, w.write_units).contains(x));
}

/// `bound_reaches`.
pub fn check_bound(a: &LinearData, b: &LinearData, params: &Vec<Ivl>) -> (r: bool)
    ensures
        r ==> bound_reaches(a.den(), b.den(), params@),
{
    if linear_eq(a, b) {
        return true;
    }
    let none: Vec<Ivl> = Vec::new();
    let (Some(x), Some(y)) = (linear_range(a, params, &none), linear_range(b, params, &none)) else {
        return false;
    };
    proof {
        assert forall|args: Args, pt: Point| #[trigger]
            params_in(args, params@) && #[trigger] eval_linear(args, pt, a.den()) is Some && x.1
                <= y.0 implies (eval_linear(args, pt, b.den()) matches Some(z) && eval_linear(
            args,
            pt,
            a.den(),
        )->0 <= z) by {
            let e: Point = Seq::empty();
            assert(in_ranges(args, e, params@, none@)) by {
                reveal(in_ranges);
            }
            assert(prefix_of(e, pt));
            assert(val_in(eval_linear(args, e, a.den()), x));
            assert(val_in(eval_linear(args, e, b.den()), y));
            lemma_linear_prefix(args, e, pt, a.den());
            lemma_linear_prefix(args, e, pt, b.den());
        }
    }
    x.1 <= y.0
}

/// `has_elements`.
pub fn check_elements(v: &ViewData, w: &ViewData, params: &Vec<Ivl>) -> (r: bool)
    ensures
        r ==> has_elements(v.den(), w.den(), params@),
{
    proof {
        reveal(ViewData::den);
    }
    let n = v.bounds.len();
    if v.rank != w.rank || w.bounds.len() != n || w.rank != n as u64 || !w.guards.is_empty()
        || !cells_eq(&w.write_units, &v.cells) {
        return false;
    }
    let mut d: usize = 0;
    while d < n
        invariant
            d <= n && n == v.bounds@.len() && n == w.bounds@.len(),
            forall|x: int|
                0 <= x < d ==> bound_reaches(
                    (#[trigger] v.bounds@[x]).den(),
                    w.bounds@[x].den(),
                    params@,
                ),
        decreases n - d,
    {
        if !check_bound(&v.bounds[d], &w.bounds[d], params) {
            return false;
        }
        d += 1;
    }
    proof {
        assert forall|x: int| 0 <= x < v.den().rank implies bound_reaches(
            #[trigger] v.den().bounds[x],
            w.den().bounds[x],
            params@,
        ) by {
            assert(v.den().bounds[x] == v.bounds@[x].den());
        }
    }
    true
}

/// Some view of `ws` has the elements of `v`.
fn check_some(v: &ViewData, ws: &Vec<ViewData>, params: &Vec<Ivl>) -> (r: bool)
    ensures
        r ==> exists|x: int|
            0 <= x < ws@.len() && has_elements(v.den(), (#[trigger] ws@[x]).den(), params@),
{
    let mut x: usize = 0;
    while x < ws.len()
        invariant
            x <= ws@.len(),
        decreases ws@.len() - x,
    {
        if check_elements(v, &ws[x], params) {
            assert(has_elements(v.den(), ws@[x as int].den(), params@));
            return true;
        }
        x += 1;
    }
    false
}

/// Some view of the last event has the elements of output `y`.
spec fn output_written(k: ContractData, ps: Seq<Ivl>, y: int) -> bool {
    exists|x: int|
        0 <= x < k.events@.last().writes@.len() && has_elements(
            k.outputs@[y].view.den(),
            (#[trigger] k.events@.last().writes@[x]).den(),
            ps,
        )
}

/// `last_writes`, from its outputs.
proof fn lemma_last_writes(k: ContractData, ps: Seq<Ivl>)
    requires
        formed(k.den()) && k.events@.len() > 0,
        forall|y: int| 0 <= y < k.outputs@.len() ==> #[trigger] output_written(k, ps, y),
    ensures
        last_writes(k.den(), ps),
{
    let (kd, e) = (k.den(), k.events@.last());
    assert(kd.events.last() == e.den() && kd.outputs.len() == k.outputs@.len()) by {
        reveal(ContractData::den);
    }
    assert forall|args: Args, m: Mem| params_in(args, ps) implies #[trigger] outputs_written(
        kd,
        args,
        m,
    ) by {
        let vs = out_views(kd);
        let ws = kd.events.last().writes;
        if let Some(w) = all_rows(kd) {
            lemma_out_view(kd, 0);
            lemma_rows_written(m, args, w);
            assert(ws =~= seq![w]);
        }
        assert forall|a: Addr| #[trigger]
            all_bytes(m, args, vs).contains(a) implies views_write_bytes(m, args, ws).contains(
            a,
        ) by {
            if all_rows(kd) is None {
                let at = choose|at: (int, Point)| #[trigger] byte_of(m, args, vs, at, a);
                let y = at.0;
                lemma_out_view(kd, 0);
                lemma_out_view(kd, y);
                assert(vs[y] == k.outputs@[y].view.den()) by {
                    reveal(ContractData::den);
                    assert(kd.outputs[y] == k.outputs@[y].den());
                }
                assert(output_written(k, ps, y));
                let x = choose|x: int|
                    0 <= x < e.writes@.len() && has_elements(
                        k.outputs@[y].view.den(),
                        (#[trigger] e.writes@[x]).den(),
                        ps,
                    );
                lemma_has_elements(vs[y], e.writes@[x].den(), ps, args, m, at.1, a);
                assert(x < ws.len() && ws[x] == e.writes@[x].den()) by {
                    reveal(EventData::den);
                }
                assert(view_write_bytes(m, args, ws[x]).contains(a));
            }
        }
    }
    reveal(last_writes);
}

/// **`last_writes`**, of a contract whose form is known. A no says only that no one view of the
/// last event has the whole output.
pub fn check_last_writes(k: &ContractData, params: &Vec<Ivl>) -> (r: bool)
    requires
        formed(k.den()) && k.events@.len() > 0,
    ensures
        r ==> last_writes(k.den(), params@),
{
    let e = &k.events[k.events.len() - 1];
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            o <= k.outputs@.len(),
            *e == k.events@.last(),
            forall|y: int| 0 <= y < o ==> #[trigger] output_written(*k, params@, y),
        decreases k.outputs@.len() - o,
    {
        if !check_some(&k.outputs[o].view, &e.writes, params) {
            return false;
        }
        assert(output_written(*k, params@, o as int));
        o += 1;
    }
    proof {
        lemma_last_writes(*k, params@);
    }
    true
}

} // verus!
