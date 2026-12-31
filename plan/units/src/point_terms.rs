//! Small terms of a point, and the places they are read at, for `find_points`: a coordinate times a
//! number, a word, a linear term; every coordinate as itself, one coordinate and a number, a number
//! of the plan.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::collapsible_if,
    clippy::manual_map,
    clippy::vec_init_then_push,
    reason = "verified exec code keeps the forms Verus has specifications for"
)]
use coral_plan_analysis::defined::*;
use coral_plan_analysis::premises::*;
use coral_plan_analysis::ranges::*;
use coral_plan_analysis::table_words::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::ids::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Copies
/// `l` again.
pub fn copy_linear_term(l: &LinearData) -> (r: LinearData)
    ensures
        r.den() == l.den(),
{
    let terms = copy_terms(&l.terms);
    let mut stride_terms: Vec<(u64, u64)> = Vec::new();
    while stride_terms.len() < l.stride_terms.len()
        invariant
            stride_terms@.len() <= l.stride_terms@.len(),
            forall|i: int|
                0 <= i < stride_terms@.len() ==> #[trigger] stride_terms@[i] == l.stride_terms@[i],
        decreases l.stride_terms@.len() - stride_terms@.len(),
    {
        let s = l.stride_terms[stride_terms.len()];
        stride_terms.push(s);
    }
    let r = LinearData { constant: l.constant, terms, stride_terms };
    proof {
        assert(r.den().terms =~= l.den().terms);
        assert(r.den().stride_terms =~= l.den().stride_terms);
    }
    r
}

/// The kind again.
fn copy_word_kind(k: &WordKindData) -> (r: WordKindData)
    ensures
        r == *k,
{
    match k {
        WordKindData::U8 => WordKindData::U8,
        WordKindData::U32 => WordKindData::U32,
        WordKindData::I32 => WordKindData::I32,
        WordKindData::U64 => WordKindData::U64,
        WordKindData::I64 => WordKindData::I64,
    }
}

/// `w` again.
pub fn copy_word_term(w: &WordData) -> (r: WordData)
    ensures
        r.den() == w.den(),
{
    WordData { buffer: w.buffer, index: copy_linear_term(&w.index), kind: copy_word_kind(&w.kind) }
}

/// `a` again.
pub fn copy_term(a: &AffineData) -> (r: AffineData)
    ensures
        r.den() == a.den(),
{
    let mut words: Vec<(i64, WordData)> = Vec::new();
    while words.len() < a.words.len()
        invariant
            words@.len() <= a.words@.len(),
            forall|i: int|
                0 <= i < words@.len() ==> (#[trigger] words@[i]).0 == a.words@[i].0
                    && words@[i].1.den() == a.words@[i].1.den(),
        decreases a.words@.len() - words@.len(),
    {
        let i = words.len();
        words.push((a.words[i].0, copy_word_term(&a.words[i].1)));
    }
    let r = AffineData { linear: copy_linear_term(&a.linear), words };
    proof {
        assert(r.den().words =~= a.den().words);
    }
    r
}

// ---------------------------------------------------------------- Terms
/// `k` times coordinate `d`.
pub fn coordinate(k: i64, d: u64) -> (r: AffineData)
    ensures
        forall|m: Mem, args: Args, pt: Point|
            d < pt.len() ==> #[trigger] eval_affine(m, args, pt, r.den()) == Some(k * pt[d as int]),
{
    let mut terms: Vec<(i64, VarData)> = Vec::new();
    terms.push((k, VarData::Dim(d)));
    let r = AffineData {
        linear: LinearData { constant: 0, terms, stride_terms: Vec::new() },
        words: Vec::new(),
    };
    proof {
        assert forall|m: Mem, args: Args, pt: Point| d < pt.len() implies #[trigger] eval_affine(
            m,
            args,
            pt,
            r.den(),
        ) == Some(k * pt[d as int]) by {
            let l = r.den().linear;
            assert(l.terms.len() == 1 && l.terms[0] == (k as int, Var::Dim(DimId(d as nat))));
            assert(l.stride_terms.len() == 0 && r.den().words.len() == 0);
            reveal(var_val);
            reveal_with_fuel(sum_terms, 2);
            reveal_with_fuel(sum_strides, 1);
            reveal_with_fuel(sum_words, 1);
        }
    }
    r
}

/// The term `w`.
pub fn word_term(w: &WordData) -> (r: AffineData)
    ensures
        forall|m: Mem, args: Args, pt: Point| #[trigger]
            eval_affine(m, args, pt, r.den()) == word_value(m, args, pt, w.den()),
        r.den() == one_word(0, 1, w.den()),
{
    let mut words: Vec<(i64, WordData)> = Vec::new();
    words.push((1, copy_word_term(w)));
    let r = AffineData {
        linear: LinearData { constant: 0, terms: Vec::new(), stride_terms: Vec::new() },
        words,
    };
    proof {
        assert(r.den().linear.terms =~= lin_c(0).terms);
        assert(r.den().linear.stride_terms =~= lin_c(0).stride_terms);
        assert(r.den().words =~= seq![(1int, w.den())]);
        assert(r.den() == one_word(0, 1, w.den()));
        assert forall|m: Mem, args: Args, pt: Point| #[trigger]
            eval_affine(m, args, pt, r.den()) == word_value(m, args, pt, w.den()) by {
            lemma_word_term(m, args, pt, 0, 1, w.den());
        }
    }
    r
}

/// The term `l`.
pub fn linear_term(l: &LinearData) -> (r: AffineData)
    ensures
        forall|m: Mem, args: Args, pt: Point| #[trigger]
            eval_affine(m, args, pt, r.den()) == eval_linear(args, pt, l.den()),
{
    let r = AffineData { linear: copy_linear_term(l), words: Vec::new() };
    proof {
        assert forall|m: Mem, args: Args, pt: Point| #[trigger]
            eval_affine(m, args, pt, r.den()) == eval_linear(args, pt, l.den()) by {
            assert(r.den().words.len() == 0);
            reveal_with_fuel(sum_words, 1);
        }
    }
    r
}

/// The number `c`.
pub fn number(c: i64) -> (r: LinearData)
    ensures
        r.den() == lin_c(c as int),
{
    let r = LinearData { constant: c, terms: Vec::new(), stride_terms: Vec::new() };
    proof {
        assert(r.den().terms =~= lin_c(c as int).terms);
        assert(r.den().stride_terms =~= lin_c(c as int).stride_terms);
    }
    r
}

// ---------------------------------------------------------------- Places
/// `x[d] + more`.
fn coordinate_and(d: u64, more: i64) -> (r: LinearData)
    ensures
        forall|args: Args, pt: Point|
            d < pt.len() ==> #[trigger] eval_linear(args, pt, r.den()) == Some(pt[d as int] + more),
        forall|rank: nat, params: nat| d < rank ==> #[trigger] linear_known(r.den(), rank, params),
        r.den().stride_terms.len() == 0,
{
    let mut terms: Vec<(i64, VarData)> = Vec::new();
    terms.push((1, VarData::Dim(d)));
    let r = LinearData { constant: more, terms, stride_terms: Vec::new() };
    proof {
        let l = r.den();
        assert(l.terms.len() == 1 && l.terms[0] == (1int, Var::Dim(DimId(d as nat))));
        assert(l.stride_terms.len() == 0);
        assert forall|args: Args, pt: Point| d < pt.len() implies #[trigger] eval_linear(
            args,
            pt,
            l,
        ) == Some(pt[d as int] + more) by {
            reveal(var_val);
            reveal_with_fuel(sum_terms, 2);
            reveal_with_fuel(sum_strides, 1);
        }
        assert forall|rank: nat, params: nat| d < rank implies #[trigger] linear_known(
            l,
            rank,
            params,
        ) by {
            reveal(linear_known);
        }
    }
    r
}

/// Every coordinate as itself.
pub fn own_places(dims: usize) -> (r: Vec<LinearData>)
    ensures
        r@.len() == dims,
        forall|params: int| 0 <= params ==> #[trigger] places_known(r@, dims as int, params),
        forall|x: At| x.pt.len() == dims ==> (#[trigger] place_at(r@, x)).pt == x.pt,
{
    let mut r: Vec<LinearData> = Vec::new();
    while r.len() < dims
        invariant
            r@.len() <= dims,
            forall|d: int|
                0 <= d < r@.len() ==> (forall|args: Args, pt: Point|
                    d < pt.len() ==> #[trigger] eval_linear(args, pt, (#[trigger] r@[d]).den())
                        == Some(pt[d] + 0)) && r@[d].den().stride_terms.len() == 0 && (forall|
                    n: nat,
                    params: nat,
                |
                    d < n ==> #[trigger] linear_known(r@[d].den(), n, params)),
        decreases dims - r@.len(),
    {
        let d = r.len() as u64;
        r.push(coordinate_and(d, 0));
    }
    proof {
        assert forall|params: int| 0 <= params implies #[trigger] places_known(
            r@,
            dims as int,
            params,
        ) by {
            reveal(places_known);
        }
        assert forall|x: At| x.pt.len() == dims implies (#[trigger] place_at(r@, x)).pt == x.pt by {
            reveal(places);
            assert(place_at(r@, x).pt =~= x.pt) by {
                assert forall|d: int| 0 <= d < dims implies place_at(r@, x).pt[d] == x.pt[d] by {
                    assert(eval_linear(x.args, x.pt, r@[d].den()) == Some(x.pt[d] + 0));
                }
            }
        }
    }
    r
}

/// The one coordinate `x[d] + more`.
pub fn place_and(d: u64, more: i64) -> (r: Vec<LinearData>)
    ensures
        r@.len() == 1,
        forall|rank: int, params: int|
            d < rank && 0 <= params ==> #[trigger] places_known(r@, rank, params),
        forall|x: At|
            d < x.pt.len() ==> (#[trigger] place_at(r@, x)).pt == seq![x.pt[d as int] + more],
{
    let l = coordinate_and(d, more);
    let mut r: Vec<LinearData> = Vec::new();
    r.push(l);
    proof {
        assert forall|rank: int, params: int|
            d < rank && 0 <= params implies #[trigger] places_known(r@, rank, params) by {
            reveal(places_known);
            assert(linear_known(r@[0].den(), rank as nat, params as nat));
        }
        assert forall|x: At| d < x.pt.len() implies (#[trigger] place_at(r@, x)).pt == seq![
            x.pt[d as int] + more,
        ] by {
            reveal(places);
            assert(place_at(r@, x).pt =~= seq![x.pt[d as int] + more]);
        }
    }
    r
}

/// `s` is one coordinate, the value of `l`, a term of the parameters, at every point.
#[verifier::opaque]
pub open spec fn number_place(s: Seq<LinearData>, l: LinearData, params: int) -> bool {
    &&& s.len() == 1
    &&& forall|rank: int| 0 <= rank ==> #[trigger] places_known(s, rank, params)
    &&& forall|x: At| #[trigger]
        ints_in(x.args, params as nat) ==> eval_linear(x.args, Seq::empty(), l.den()) is Some
            && place_at(s, x).pt == seq![eval_linear(x.args, Seq::empty(), l.den())->Some_0]
}

/// The place that a term of the parameters gives at a point.
proof fn lemma_number_at(s: Seq<LinearData>, l: LinearData, params: int, x: At)
    requires
        s.len() == 1 && s[0].den() == l.den(),
        linear_known(l.den(), 0, params as nat),
        ints_in(x.args, params as nat),
    ensures
        eval_linear(x.args, Seq::empty(), l.den()) is Some,
        place_at(s, x).pt == seq![eval_linear(x.args, Seq::empty(), l.den())->Some_0],
{
    reveal(places);
    assert(linear_dims_below(l.den(), 0)) by {
        reveal(linear_known);
    }
    lemma_linear_known(x.args, Seq::empty(), l.den(), params as nat);
    coral_plan_analysis::coverage::lemma_linear_prefix(x.args, x.pt, Seq::empty(), l.den(), 0);
    assert(place_at(s, x).pt =~= seq![eval_linear(x.args, Seq::empty(), l.den())->Some_0]);
}

/// The one coordinate that a term of the parameters gives.
pub fn of_parameters(l: &LinearData, params: usize) -> (r: Option<Vec<LinearData>>)
    ensures
        r matches Some(s) ==> number_place(s@, *l, params as int),
{
    proof {
        reveal(number_place);
    }
    if !check_linear_known(l, 0, params as u64) || !l.stride_terms.is_empty() {
        return None;
    }
    let c = copy_linear_term(l);
    let mut s: Vec<LinearData> = Vec::new();
    s.push(c);
    proof {
        assert(l.den().stride_terms.len() == 0);
        assert forall|rank: int| 0 <= rank implies #[trigger] places_known(
            s@,
            rank,
            params as int,
        ) by {
            reveal(places_known);
            assert(linear_known(s@[0].den(), rank as nat, params as nat)) by {
                reveal(linear_known);
            }
        }
        assert forall|x: At| #[trigger] ints_in(x.args, params as nat) implies eval_linear(
            x.args,
            Seq::empty(),
            l.den(),
        ) is Some && place_at(s@, x).pt == seq![
            eval_linear(x.args, Seq::empty(), l.den())->Some_0,
        ] by {
            lemma_number_at(s@, *l, params as int, x);
        }
    }
    Some(s)
}

} // verus!
