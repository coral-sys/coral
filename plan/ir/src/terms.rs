//! Index terms compared as data: two executable terms are equal exactly when they denote the same
//! core term. The checks that a target repeats an item key, or names the element coordinate, are
//! decided by these.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::match_like_matches_macro,
    reason = "the explicit match is what the proof reads"
)]
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use crate::data::*;
use crate::ids::*;
use vstd::prelude::*;
use vstd::view::View as _;
use coral_spec::model::value::WordKindData;
// the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The two variables denote the same core variable.
pub fn var_eq(a: &VarData, b: &VarData) -> (r: bool)
    ensures
        r == (a.den() == b.den()),
{
    match (a, b) {
        (VarData::Dim(x), VarData::Dim(y)) => *x == *y,
        (VarData::Param(x), VarData::Param(y)) => x.0 == y.0,
        (VarData::ItemDiv(x), VarData::ItemDiv(y)) => *x == *y,
        (VarData::ItemMod(x), VarData::ItemMod(y)) => *x == *y,
        _ => false,
    }
}

/// The two linear terms denote the same core term.
pub fn linear_eq(a: &LinearData, b: &LinearData) -> (r: bool)
    ensures
        r == (a.den() == b.den()),
{
    let ghost (da, db) = (a.den(), b.den());
    if a.constant != b.constant {
        return false;
    }
    if a.terms.len() != b.terms.len() || a.stride_terms.len() != b.stride_terms.len() {
        assert(da.terms.len() == a.terms@.len() && db.terms.len() == b.terms@.len());
        assert(da.stride_terms.len() == a.stride_terms@.len() && db.stride_terms.len()
            == b.stride_terms@.len());
        return false;
    }
    let mut i: usize = 0;
    while i < a.terms.len()
        invariant
            i <= a.terms@.len(),
            a.terms@.len() == b.terms@.len(),
            da == a.den(),
            db == b.den(),
            forall|x: int| 0 <= x < i ==> #[trigger] da.terms[x] == db.terms[x],
        decreases a.terms@.len() - i,
    {
        let (x, y) = (&a.terms[i], &b.terms[i]);
        assert(da.terms[i as int] == (x.0 as int, x.1.den()) && db.terms[i as int] == (
            y.0 as int,
            y.1.den(),
        ));
        if x.0 != y.0 || !var_eq(&x.1, &y.1) {
            return false;
        }
        i += 1;
    }
    let mut j: usize = 0;
    while j < a.stride_terms.len()
        invariant
            j <= a.stride_terms@.len(),
            a.stride_terms@.len() == b.stride_terms@.len(),
            da == a.den(),
            db == b.den(),
            forall|x: int| 0 <= x < j ==> #[trigger] da.stride_terms[x] == db.stride_terms[x],
        decreases a.stride_terms@.len() - j,
    {
        let (x, y) = (a.stride_terms[j], b.stride_terms[j]);
        assert(da.stride_terms[j as int] == (DimId(x.0 as nat), ParamId(x.1 as nat)));
        assert(db.stride_terms[j as int] == (DimId(y.0 as nat), ParamId(y.1 as nat)));
        if x.0 != y.0 || x.1 != y.1 {
            return false;
        }
        j += 1;
    }
    assert(da.terms =~= db.terms && da.stride_terms =~= db.stride_terms);
    true
}

/// The word kinds are the same.
pub fn kind_eq(a: &WordKindData, b: &WordKindData) -> (r: bool)
    ensures
        r == (a.den() == b.den()),
{
    match (a, b) {
        (WordKindData::U8, WordKindData::U8)
        | (WordKindData::U32, WordKindData::U32)
        | (WordKindData::I32, WordKindData::I32)
        | (WordKindData::U64, WordKindData::U64)
        | (WordKindData::I64, WordKindData::I64) => true,
        _ => false,
    }
}

/// The two affine terms denote the same core term.
pub fn affine_eq(a: &AffineData, b: &AffineData) -> (r: bool)
    ensures
        r == (a.den() == b.den()),
{
    let ghost (da, db) = (a.den(), b.den());
    if !linear_eq(&a.linear, &b.linear) {
        return false;
    }
    if a.words.len() != b.words.len() {
        assert(da.words.len() == a.words@.len() && db.words.len() == b.words@.len());
        return false;
    }
    let mut i: usize = 0;
    while i < a.words.len()
        invariant
            i <= a.words@.len(),
            a.words@.len() == b.words@.len(),
            da == a.den(),
            db == b.den(),
            forall|x: int| 0 <= x < i ==> #[trigger] da.words[x] == db.words[x],
        decreases a.words@.len() - i,
    {
        let (x, y) = (&a.words[i], &b.words[i]);
        assert(da.words[i as int] == (x.0 as int, x.1.den()) && db.words[i as int] == (
            y.0 as int,
            y.1.den(),
        ));
        if x.0 != y.0 || x.1.buffer.0 != y.1.buffer.0 || !kind_eq(&x.1.kind, &y.1.kind)
            || !linear_eq(&x.1.index, &y.1.index) {
            return false;
        }
        i += 1;
    }
    assert(da.words =~= db.words);
    true
}

/// The term is the element coordinate `pt[2]` (`execution::kernel_contract::elem_affine`).
pub fn is_elem(a: &AffineData) -> (r: bool)
    ensures
        r == (a.den() == elem_affine()),
{
    let ghost (d, e) = (a.den(), elem_affine());
    assert(d.linear.terms.len() == a.linear.terms@.len() && d.linear.stride_terms.len()
        == a.linear.stride_terms@.len());
    assert(d.words.len() == a.words@.len());
    assert(e.linear.terms.len() == 1 && e.linear.terms[0] == (1int, Var::Dim(DimId(2))));
    if a.linear.constant != 0 || a.linear.terms.len() != 1 || !a.linear.stride_terms.is_empty()
        || !a.words.is_empty() {
        return false;
    }
    let t = &a.linear.terms[0];
    assert(d.linear.terms[0] == (t.0 as int, t.1.den()));
    let dim2 = match t.1 {
        VarData::Dim(x) => x == 2,
        _ => false,
    };
    if t.0 != 1 || !dim2 {
        return false;
    }
    assert(d.linear.terms =~= e.linear.terms && d.linear.stride_terms =~= e.linear.stride_terms
        && d.words =~= e.words);
    true
}

/// `l` reads only coordinates below `n`.
pub fn linear_below(l: &LinearData, n: u64) -> (r: bool)
    ensures
        r == linear_dims_below(l.den(), n as nat),
{
    proof {
        reveal(linear_dims_below);
    }
    let ghost d = l.den();
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len(),
            d == l.den(),
            forall|t: int|
                0 <= t < i ==> match (#[trigger] d.terms[t]).1 {
                    Var::Dim(x) => x.0 < n,
                    Var::Param(_) => true,
                    Var::ItemDiv(_) | Var::ItemMod(_) => 0 < n,
                },
        decreases l.terms@.len() - i,
    {
        proof {
            reveal(linear_dims_below);
        }
        assert(d.terms[i as int] == (l.terms@[i as int].0 as int, l.terms@[i as int].1.den()));
        let ok = match l.terms[i].1 {
            VarData::Dim(x) => x < n,
            VarData::Param(_) => true,
            VarData::ItemDiv(_) | VarData::ItemMod(_) => 0 < n,
        };
        if !ok {
            return false;
        }
        i += 1;
    }
    let mut j: usize = 0;
    while j < l.stride_terms.len()
        invariant
            j <= l.stride_terms@.len(),
            d == l.den(),
            forall|t: int|
                0 <= t < d.terms.len() ==> match (#[trigger] d.terms[t]).1 {
                    Var::Dim(x) => x.0 < n,
                    Var::Param(_) => true,
                    Var::ItemDiv(_) | Var::ItemMod(_) => 0 < n,
                },
            forall|t: int| 0 <= t < j ==> (#[trigger] d.stride_terms[t]).0.0 < n,
        decreases l.stride_terms@.len() - j,
    {
        proof {
            reveal(linear_dims_below);
        }
        let x = l.stride_terms[j];
        assert(d.stride_terms[j as int] == (DimId(x.0 as nat), ParamId(x.1 as nat)));
        if x.0 >= n {
            return false;
        }
        j += 1;
    }
    true
}

/// `a`, with its words, reads only coordinates below `n`.
pub fn affine_below(a: &AffineData, n: u64) -> (r: bool)
    ensures
        r == affine_dims_below(a.den(), n as nat),
{
    proof {
        reveal(affine_dims_below);
        reveal(linear_dims_below);
    }
    let ghost d = a.den();
    if !linear_below(&a.linear, n) {
        return false;
    }
    let mut i: usize = 0;
    while i < a.words.len()
        invariant
            i <= a.words@.len(),
            d == a.den(),
            linear_dims_below(d.linear, n as nat),
            forall|t: int|
                0 <= t < i ==> linear_dims_below((#[trigger] d.words[t]).1.index, n as nat),
        decreases a.words@.len() - i,
    {
        proof {
            reveal(affine_dims_below);
            reveal(linear_dims_below);
        }
        assert(d.words[i as int] == (a.words@[i as int].0 as int, a.words@[i as int].1.den()));
        if !linear_below(&a.words[i].1.index, n) {
            return false;
        }
        i += 1;
    }
    true
}

/// Term lists denote one list exactly when they are equal term by term.
pub fn linears_eq(a: &Vec<LinearData>, b: &Vec<LinearData>) -> (r: bool)
    ensures
        r == (linears_den(a@) == linears_den(b@)),
{
    if a.len() != b.len() {
        assert(linears_den(a@).len() != linears_den(b@).len());
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len(),
            a@.len() == b@.len(),
            forall|x: int| 0 <= x < i ==> #[trigger] a@[x].den() == b@[x].den(),
        decreases a@.len() - i,
    {
        if !linear_eq(&a[i], &b[i]) {
            assert(linears_den(a@)[i as int] != linears_den(b@)[i as int]);
            return false;
        }
        i += 1;
    }
    assert(linears_den(a@) =~= linears_den(b@));
    true
}

/// Equal affine lists denote one list.
pub fn affines_eq(a: &Vec<AffineData>, b: &Vec<AffineData>) -> (r: bool)
    ensures
        r ==> affines_den(a@) == affines_den(b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len(),
            a@.len() == b@.len(),
            forall|x: int| 0 <= x < i ==> #[trigger] a@[x].den() == b@[x].den(),
        decreases a@.len() - i,
    {
        if !affine_eq(&a[i], &b[i]) {
            return false;
        }
        i += 1;
    }
    assert(affines_den(a@) =~= affines_den(b@));
    true
}

/// The two cells denote the same core cell.
pub fn cell_eq(a: &CellData, b: &CellData) -> (r: bool)
    ensures
        r == (a.den() == b.den()),
{
    a.buffer.0 == b.buffer.0 && a.width == b.width && affine_eq(&a.offset, &b.offset)
}

/// Equal cell lists denote one list.
pub fn cells_eq(a: &Vec<CellData>, b: &Vec<CellData>) -> (r: bool)
    ensures
        r == (cells_den(a@) == cells_den(b@)),
{
    if a.len() != b.len() {
        assert(cells_den(a@).len() == a@.len() && cells_den(b@).len() == b@.len());
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len(),
            a@.len() == b@.len(),
            forall|x: int| 0 <= x < i ==> #[trigger] a@[x].den() == b@[x].den(),
        decreases a@.len() - i,
    {
        let (x, y) = (&a[i], &b[i]);
        assert(cells_den(a@)[i as int] == x.den() && cells_den(b@)[i as int] == y.den());
        if !cell_eq(x, y) {
            return false;
        }
        i += 1;
    }
    assert(cells_den(a@) =~= cells_den(b@));
    true
}

/// Equal views denote one view.
pub fn view_eq(a: &ViewData, b: &ViewData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    proof {
        reveal(ViewData::den);
    }
    a.rank == b.rank && a.codec == b.codec && linear_eq(&a.lane, &b.lane) && linears_eq(
        &a.bounds,
        &b.bounds,
    ) && affines_eq(&a.guards, &b.guards) && cells_eq(&a.cells, &b.cells) && cells_eq(
        &a.write_units,
        &b.write_units,
    )
}

/// Equal targets denote one target.
pub fn target_eq(a: &TargetData, b: &TargetData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    if a.node.base.0 != b.node.base.0 || a.node.sub != b.node.sub || !affine_eq(&a.group, &b.group)
        || !affine_eq(&a.index, &b.index) || !affine_eq(&a.element, &b.element) {
        return false;
    }
    match (&a.pin, &b.pin) {
        (None, None) => true,
        (Some(x), Some(y)) => affines_eq(&x.guards, &y.guards) && linear_eq(&x.count, &y.count),
        _ => false,
    }
}

// ---------------------------------------------------------------- Marks
/// The mark `h` with one number more. A mark finds a term that was seen before; two terms with one
/// mark are still compared.
pub fn mix(h: u64, x: u64) -> (r: u64) {
    (h ^ x).wrapping_mul(0x100000001b3)
}

/// The mark `h` with a linear term more.
pub fn mark_linear(h: u64, l: &LinearData) -> (r: u64) {
    let mut h = mix(h, l.constant as u64);
    let mut i: usize = 0;
    while i < l.terms.len()
        decreases l.terms@.len() - i,
    {
        h = mix(h, l.terms[i].0 as u64);
        h =
        match &l.terms[i].1 {
            VarData::Dim(d) => mix(h, *d),
            VarData::Param(p) => mix(mix(h, 101), p.0),
            VarData::ItemDiv(m) => mix(mix(h, 102), *m),
            VarData::ItemMod(m) => mix(mix(h, 103), *m),
        };
        i += 1;
    }
    h
}

/// The mark `h` with a term more.
pub fn mark_affine(h: u64, a: &AffineData) -> (r: u64) {
    let mut h = mark_linear(h, &a.linear);
    let mut i: usize = 0;
    while i < a.words.len()
        decreases a.words@.len() - i,
    {
        h = mark_linear(mix(h, a.words[i].1.buffer.0), &a.words[i].1.index);
        i += 1;
    }
    h
}

} // verus!
