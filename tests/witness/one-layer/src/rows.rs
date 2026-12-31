//! **A contract with one output, a word a row, that promises something of rows without an item
//! too**: a sampler's launch writes a word for each row of its step, and the output has the rows of
//! the requests alone. What is written down fills all of them (`all_rows`), a row without an item
//! with 0.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use super::bytes::*;
use super::last::*;
use coral_plan_analysis::ranges::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::check_is_constant_linear;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
use coral_plan_ir::terms::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// `at` is 8 times the row, and it may count the element too, of which there is one.
pub open spec fn row_offset(at: Affine) -> bool {
    let l = at.linear;
    &&& at.words.len() == 0 && l.constant == 0 && l.stride_terms.len() == 0
    &&& 1 <= l.terms.len() <= 2 && l.terms[0] == (8int, Var::Dim(DimId(0)))
    &&& l.terms.len() == 2 ==> l.terms[1].1 == Var::Dim(DimId(2))
}

/// One 8-byte word a row, the first at the start of a buffer.
pub open spec fn word_rows(w: View) -> bool {
    &&& w.rank == 3 && w.guards.len() == 0 && w.bounds.len() == 3 && w.bounds[1] == lin_c(1)
        && w.bounds[2] == lin_c(1)
    &&& plain(w) && w.cells[0].dtype.width == 8 && row_offset(w.cells[0].offset)
}

/// The one view that the last event writes, where the contract has one output and promises integer
/// facts.
pub open spec fn all_rows(k: KernelContract) -> Option<View> {
    let e = k.events.last();
    if k.outputs.len() == 1 && e.int_post.len() > 0 && e.writes.len() == 1 {
        Some(e.writes[0])
    } else {
        None
    }
}

/// It has a word a row, at the output's places.
pub open spec fn rows_formed(k: KernelContract) -> bool {
    all_rows(k) matches Some(w) ==> {
        let v = k.outputs[0].view;
        word_rows(w) && word_rows(v) && w.cells == v.cells
    }
}

/// It has at least the output's rows, at all arguments in the ranges `ps`.
#[verifier::opaque]
pub open spec fn rows_reach(k: KernelContract, ps: Seq<Ivl>) -> bool {
    all_rows(k) matches Some(w) ==> has_elements(k.outputs[0].view, w, ps)
}

/// Its buffer has an address, as every buffer of a plan's frame has.
pub open spec fn rows_placed(k: KernelContract, args: Args) -> bool {
    all_rows(k) matches Some(w) ==> args.base.contains_key(w.cells[0].buffer)
}

/// So at these arguments: each point of the output is one of the wide view, whose buffer has an
/// address.
pub open spec fn rows_there(k: KernelContract, args: Args) -> bool {
    all_rows(k) matches Some(w) ==> args.base.contains_key(w.cells[0].buffer) && forall|
        m: Mem,
        pt: Point,
    | #[trigger]
        point_ok(m, args, k.outputs[0].view, pt) ==> point_ok(m, args, w, pt)
}

/// A row's place.
pub proof fn lemma_row_offset(m: Mem, args: Args, pt: Point, at: Affine)
    requires
        row_offset(at) && pt.len() == 3 && pt[2] == 0,
    ensures
        eval_affine(m, args, pt, at) == Some(8 * pt[0]),
{
    reveal_with_fuel(sum_terms, 3);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
    let l = at.linear;
    if l.terms.len() == 2 {
        vstd::arithmetic::mul::lemma_mul_basics(l.terms[1].0);
        assert(l.terms[1].0 * pt[2] == 0);
    }
}

/// A point of such a view is a row.
pub proof fn lemma_row_point(args: Args, w: View, pt: Point)
    requires
        word_rows(w) && in_box(args, pt, w.rank, w.bounds),
    ensures
        pt.len() == 3 && pt[0] >= 0 && pt[1] == 0 && pt[2] == 0,
{
    assert(eval_linear(args, pt, w.bounds[0]) is Some);
    lemma_const_at(args, pt, 1);
    assert(eval_linear(args, pt, w.bounds[1]) == Some(1int));
    assert(eval_linear(args, pt, w.bounds[2]) == Some(1int));
}

/// Two rows share no byte.
proof fn lemma_two_rows(m: Mem, args: Args, w: View, p1: Point, p2: Point)
    requires
        word_rows(w) && p1 != p2,
        in_box(args, p1, w.rank, w.bounds) && in_box(args, p2, w.rank, w.bounds),
    ensures
        cell_bytes(m, args, p1, w.cells[0]).disjoint(cell_bytes(m, args, p2, w.cells[0])),
{
    let c = w.cells[0];
    lemma_row_point(args, w, p1);
    lemma_row_point(args, w, p2);
    lemma_row_offset(m, args, p1, c.offset);
    lemma_row_offset(m, args, p2, c.offset);
    if p1[0] == p2[0] {
        assert(p1 =~= p2);
    }
}

/// Every row has a place.
proof fn lemma_rows_defined(m: Mem, args: Args, w: View)
    requires
        word_rows(w) && args.base.contains_key(w.cells[0].buffer),
    ensures
        view_defined(m, args, w),
{
    assert forall|pt: Point| #[trigger] in_box(args, pt, w.rank, w.bounds) implies {
        &&& guards_defined(m, args, pt, w.guards) && eval_linear(args, pt, w.lane) is Some
        &&& forall|k: int|
            0 <= k < w.cells.len() ==> (#[trigger] cell_addr(m, args, pt, w.cells[k])) is Some
        &&& forall|k: int|
            0 <= k < w.write_units.len() ==> (#[trigger] cell_addr(
                m,
                args,
                pt,
                w.write_units[k],
            )) is Some
    } by {
        lemma_row_point(args, w, pt);
        lemma_plain_lane(args, pt, w);
        lemma_row_offset(m, args, pt, w.cells[0].offset);
    }
}

/// No word says where a row is.
proof fn lemma_no_index_words(args: Args, w: View)
    requires
        word_rows(w),
    ensures
        view_index_words(args, w) == ISet::<Addr>::empty(),
{
    assert forall|pt: Point, x: Addr|
        !(#[trigger] guards_reads(args, pt, w.guards).contains(x)) by {}
    assert forall|pt: Point, x: Addr| !(#[trigger] cells_reads(args, pt, w.cells).contains(x)) by {
        assert(w.cells[0].offset.words.len() == 0);
    }
    assert(view_index_words(args, w) =~= ISet::<Addr>::empty());
}

/// **The rows lie apart.**
pub proof fn lemma_rows_apart(m: Mem, args: Args, w: View)
    requires
        word_rows(w) && args.base.contains_key(w.cells[0].buffer),
    ensures
        apart(m, args, seq![w]),
{
    let vs = seq![w];
    assert(vs[0] == w);
    lemma_rows_defined(m, args, w);
    lemma_no_index_words(args, w);
    assert(view_injective(m, args, w)) by {
        assert forall|p1: Point, p2: Point, k1: int, k2: int|
            #![trigger cell_bytes(m, args, p1, w.write_units[k1]), cell_bytes(m, args, p2, w.write_units[k2])]
            point_ok(m, args, w, p1) && point_ok(m, args, w, p2) && (p1 != p2 || k1 != k2) && 0
                <= k1 < w.write_units.len() && 0 <= k2 < w.write_units.len() implies units_separate(
            m,
            args,
            w,
            p1,
            k1,
            w,
            p2,
            k2,
        ) by {
            lemma_two_rows(m, args, w, p1, p2);
        }
    }
    reveal(apart);
}

/// The wide view writes its own bytes.
pub proof fn lemma_rows_written(m: Mem, args: Args, w: View)
    requires
        word_rows(w),
    ensures
        all_bytes(m, args, seq![w]).subset_of(views_write_bytes(m, args, seq![w])),
{
    let vs = seq![w];
    assert forall|x: Addr| #[trigger] all_bytes(m, args, vs).contains(x) implies views_write_bytes(
        m,
        args,
        vs,
    ).contains(x) by {
        let at = choose|at: (int, Point)| #[trigger] byte_of(m, args, vs, at, x);
        assert(cell_bytes(m, args, at.1, w.write_units[0]).contains(x));
        assert(cells_bytes(m, args, at.1, w.write_units).contains(x));
        assert(view_write_bytes(m, args, vs[0]).contains(x));
    }
}

/// `rows_there`, where the buffer has an address.
pub proof fn lemma_rows_there(k: KernelContract, ps: Seq<Ivl>, args: Args)
    requires
        rows_formed(k) && rows_reach(k, ps) && params_in(args, ps) && rows_placed(k, args),
    ensures
        rows_there(k, args),
{
    if let Some(w) = all_rows(k) {
        reveal(rows_reach);
        let v = k.outputs[0].view;
        assert forall|m: Mem, pt: Point| #[trigger] point_ok(m, args, v, pt) implies point_ok(
            m,
            args,
            w,
            pt,
        ) by {
            lemma_in_box_reaches(v, w, ps, args, pt);
        }
    }
}

// ---------------------------------------------------------------- Asked of the data
/// `row_offset`.
fn check_row_offset(a: &AffineData) -> (r: bool)
    ensures
        r ==> row_offset(a.den()),
{
    let l = &a.linear;
    let n = l.terms.len();
    let r = a.words.is_empty() && l.constant == 0 && l.stride_terms.is_empty() && (n == 1 || n == 2)
        && l.terms[0].0 == 8 && matches!(l.terms[0].1, VarData::Dim(0)) && (n == 1
        || matches!(
        l.terms[1].1,
        VarData::Dim(2)
    ));
    proof {
        if r {
            assert(a.den().linear.terms[0] == (8int, Var::Dim(DimId(0))));
        }
    }
    r
}

/// `word_rows`.
pub fn check_word_rows(v: &ViewData) -> (r: bool)
    ensures
        r ==> word_rows(v.den()) && v.cells@.len() == 1 && v.bounds@.len() == 3,
{
    proof {
        reveal(ViewData::den);
    }
    if v.rank != 3 || !v.guards.is_empty() || v.bounds.len() != 3 || v.cells.len() != 1 {
        return false;
    }
    let r = check_is_constant_linear(&v.bounds[1], 1) && check_is_constant_linear(&v.bounds[2], 1)
        && check_is_constant_linear(&v.lane, 0) && cells_eq(&v.write_units, &v.cells)
        && v.cells[0].width == 8 && check_row_offset(&v.cells[0].offset);
    assert(r ==> v.den().cells[0] == v.cells@[0].den());
    r
}

/// **`rows_formed` and `rows_reach`.**
pub fn check_all_rows(k: &ContractData, params: &Vec<Ivl>) -> (r: bool)
    requires
        k.events@.len() > 0,
    ensures
        r ==> rows_formed(k.den()) && rows_reach(k.den(), params@),
{
    let e = &k.events[k.events.len() - 1];
    proof {
        reveal(ContractData::den);
        reveal(EventData::den);
        reveal(rows_reach);
        assert(k.den().events.last() == e.den());
    }
    if k.outputs.len() != 1 || e.int_post.is_empty() || e.writes.len() != 1 {
        return true;
    }
    let (v, w) = (&k.outputs[0].view, &e.writes[0]);
    assert(k.den().outputs[0] == k.outputs@[0].den() && e.den().writes[0] == w.den());
    check_word_rows(v) && check_word_rows(w) && cells_eq(&w.cells, &v.cells) && check_elements(
        v,
        w,
        params,
    )
}

} // verus!
