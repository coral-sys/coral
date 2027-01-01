//! **A table of the launch of which the program takes the first rows alone** (`find_first_rows`).
//! The program is laid out for so many requests and rows, and an array of the launch may have room
//! for more. The rows that are cut off stand behind the others, so what is left begins at the same
//! byte, and each of its words has the place that it has in the whole array.
use super::asked::No;
use super::attended::find_array;
#[cfg(verus_keep_ghost)]
use super::attended::is_array;
#[cfg(verus_keep_ghost)]
use super::blocks::{has_types, lemma_has_types};
use super::bytes::named::Lies;
use super::held::NodesAsked;
#[cfg(verus_keep_ghost)]
use super::held::*;
use super::origin::Steps;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
use crate::ir::{is_float, Operation, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, result, unit::*, HloMeaning};
#[cfg(verus_keep_ghost)]
use crate::proofs::{array_places::*, compose::*};
use vstd::prelude::*;

verus! {

/// `cut` is `whole` without its last rows.
spec fn has_first_rows(cut: Ty, whole: Ty) -> bool {
    &&& cut.element == whole.element && !float_format(cut.element)
    &&& cut.shape.len() == whole.shape.len() && 1 <= cut.shape.len() <= 2
    &&& cut.shape[0] <= whole.shape[0] && (cut.shape.len() == 2 ==> cut.shape[1] == whole.shape[1])
}

/// The value of which `v` is the first rows, if one line of the text takes them.
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
fn taken_from(steps: &Steps<'_>, v: Val) -> (r: Option<Val>)
    requires
        steps.right(),
    ensures
        r matches Some(x) ==> {
            let f = steps.values();
            &&& f.has(v) && f.has(x) && has_first_rows(f.ty(v), f.ty(x))
            &&& exists|from: Seq<u64>|
                from.len() == f.ty(v).shape.len() && (forall|d: int|
                    0 <= d < from.len() ==> from[d] == 0) && (f.m)(v) == #[trigger] means::slice(
                    from,
                    (f.m)(x),
                    f.ty(v),
                )
        },
{
    let Some((Operation::Slice { from, .. }, of)) = steps.maker(v) else {
        return None;
    };
    if of.len() != 1 {
        return None;
    }
    let x = of[0];
    let (Some(own), Some(all)) = (steps.ty(v), steps.ty(x)) else {
        return None;
    };
    let many = own.shape.len();
    if many != all.shape.len() || many == 0 || many > 2 || from.len() != many || is_float(
        own.element,
    ) || !crate::builder::same_element(own.element, all.element) {
        return None;
    }
    if from[0] != 0 || own.shape[0] > all.shape[0] {
        return None;
    }
    if many == 2 && (from[1] != 0 || own.shape[1] != all.shape[1]) {
        return None;
    }
    proof {
        let f = steps.values();
        reveal(result);
        assert((f.m)(v) =~= means::slice(from@, (f.m)(x), f.ty(v)));
    }
    Some(x)
}

/// A word of the first rows stands where it stands in the whole.
proof fn lemma_same_place(cut: Seq<u64>, whole: Seq<u64>, i: HloIndex)
    requires
        cut.len() == whole.len() && 1 <= cut.len() <= 2 && cut[0] <= whole[0],
        cut.len() == 2 ==> cut[1] == whole[1],
        inside(cut, i),
    ensures
        inside(whole, i) && flat(whole, i) == flat(cut, i),
{
    reveal_with_fuel(flat, 3);
    reveal(inside);
    assert forall|d: int| 0 <= d < i.len() implies 0 <= #[trigger] i[d] < whole[d] by {
        assert(i[d] < cut[d]);
    }
    if cut.len() == 1 {
        assert(cut.drop_last() =~= Seq::<u64>::empty() && whole.drop_last() =~= Seq::<
            u64,
        >::empty());
        vstd::arithmetic::mul::lemma_mul_basics(cut[0] as int);
        vstd::arithmetic::mul::lemma_mul_basics(whole[0] as int);
    } else {
        let (a, b) = (cut.drop_last(), whole.drop_last());
        assert(a.drop_last() =~= Seq::<u64>::empty() && b.drop_last() =~= Seq::<u64>::empty());
        vstd::arithmetic::mul::lemma_mul_basics(a[0] as int);
        vstd::arithmetic::mul::lemma_mul_basics(b[0] as int);
        assert(flat(a, i.drop_last()) == i[0] && flat(b, i.drop_last()) == i[0]);
    }
}

/// **The first rows of an array of the launch are an array of the launch**, at the same byte.
proof fn lemma_first_rows(
    u: Lowered,
    (cut, whole): (HloMeaning, HloMeaning),
    (small, all): (Ty, Ty),
    from: Seq<u64>,
    (at, c): (Lies, int),
)
    requires
        has_first_rows(small, all) && cut == means::slice(from, whole, small),
        from.len() == small.shape.len() && forall|d: int| 0 <= d < from.len() ==> from[d] == 0,
        is_array(u, whole, at, c, all.shape) && at.element == small.element,
    ensures
        is_array(u, cut, at, c, small.shape),
{
    reveal(is_array);
    reveal(numbers_of);
    let a = at.array();
    assert forall|r: ProgramLaunch| #![trigger u.start(r)] u.happened(r) implies cut(u.start(r)).ty
        == (Ty { element: a.element, shape: small.shape }) && forall|i: HloIndex| #[trigger]
        inside(small.shape, i) ==> (cut(u.start(r)).at)(c, i) == number_in(
            a,
            u,
            r,
            flat(small.shape, i),
        ) by {
        let w = u.start(r);
        assert(cut(w) == slice(w, from, whole(w), small));
        assert forall|i: HloIndex| #[trigger] inside(small.shape, i) implies (cut(w).at)(c, i)
            == number_in(a, u, r, flat(small.shape, i)) by {
            lemma_same_place(small.shape, all.shape, i);
            assert(Seq::new(i.len(), |d: int| i[d] + from[d]) =~= i) by {
                reveal(inside);
            }
            assert((whole(w).at)(c, i) == number_in(a, u, r, flat(all.shape, i)));
        }
    }
}

/// The same of a value that is some cut from the front. (Its names are plain ones, for a name that
/// comes out of a pair makes a trigger that never fires.)
proof fn lemma_cut_lies(
    u: Lowered,
    cut: HloMeaning,
    whole: HloMeaning,
    small: Ty,
    all: Ty,
    (at, c): (Lies, int),
)
    requires
        has_first_rows(small, all) && exists|from: Seq<u64>|
            from.len() == small.shape.len() && (forall|d: int| 0 <= d < from.len() ==> from[d] == 0)
                && cut == #[trigger] means::slice(from, whole, small),
        is_array(u, whole, at, c, all.shape) && at.element == small.element,
    ensures
        is_array(u, cut, at, c, small.shape),
{
    let from = choose|from: Seq<u64>|
        from.len() == small.shape.len() && (forall|d: int| 0 <= d < from.len() ==> from[d] == 0)
            && cut == #[trigger] means::slice(from, whole, small);
    lemma_first_rows(u, (cut, whole), (small, all), from, (at, c));
}

/// The array of whole numbers that value `v` is on chip `chip`, or whose first rows it is: an
/// argument, and where the launch's pointer goes.
///
/// # Errors
/// What of the text is another.
pub(crate) fn find_first_rows(x: NodesAsked<'_>, v: Val, chip: u64) -> (r: Result<Lies, No>)
    requires
        x.right(),
    ensures
        r matches Ok(at) ==> {
            let f = x.f.values();
            &&& f.has(v) && at.element == f.ty(v).element
            &&& forall|u: Lowered| #[trigger]
                x.held().is_unit(u) ==> is_array(u, (f.m)(v), at, chip as int, f.ty(v).shape)
        },
{
    let Some(whole) = taken_from(x.steps, v) else {
        let (_, at) = find_array(x, v, chip)?;
        return Ok(at);
    };
    let (_, at) = find_array(x, whole, chip)?;
    proof {
        let f = x.f.values();
        assert forall|u: Lowered| #[trigger] x.held().is_unit(u) implies is_array(
            u,
            (f.m)(v),
            at,
            chip as int,
            f.ty(v).shape,
        ) by {
            lemma_cut_lies(u, (f.m)(v), (f.m)(whole), f.ty(v), f.ty(whole), (at, chip as int));
        }
    }
    Ok(at)
}

} // verus!
