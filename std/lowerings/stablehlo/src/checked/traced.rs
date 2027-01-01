//! **The walk back from a value to the program's arguments** (`Steps::origin`): an argument that
//! lies whole on the chip, another shape of it, a part, its bits read as numbers, or rows of it
//! that whole numbers of another argument name. What it finds is so (`is_origin`), in each run, and
//! of integers that are read as they are to the bit.
//!
//! It follows the module's own steps, each by what the operation means. A value that is made in any
//! other way is refused, also one that these steps would give by another road.
use super::origin::{Origin, ArgumentNumbers, Steps};
#[cfg(verus_keep_ghost)]
use super::origin::*;
use super::places::{row_major, NoPlace};
#[cfg(verus_keep_ghost)]
use super::unit::{SeenAs, ValueSeen};
#[cfg(verus_keep_ghost)]
use super::places::*;
use crate::builder::{same_element, same_shape};
use crate::compose::formats::bytes;
use crate::ir::{is_float, Element, Operation, Type, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::float_format;
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, means, num::*, ops::*, RunStart};
use crate::meaning::{border::Program, HloMeaning};
#[cfg(verus_keep_ghost)]
use crate::proofs::{array_places::*, compose::*, module::*, stored::is_argument};
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

// ---------------------------------------------------------------- What goes along
/// Each index has its place inside the argument's array.
#[verifier::opaque]
pub(crate) open spec fn stays_in(program: Program, p: ArgumentNumbers) -> bool {
    forall|i: HloIndex| #[trigger]
        inside(p.shape@, i) ==> 0 <= p.place(i) < volume(
            program.takes[p.take as int].array.ty.shape,
        )
}

/// The finding has the value's own type, and every place in it is one of its array.
pub(crate) open spec fn has_type(program: Program, origin: Origin, to: Ty) -> bool {
    match origin {
        Origin::Placed(p) => {
            &&& p.whole() && stays_in(program, p)
            &&& p.element == to.element && p.shape@ == to.shape
        },
        Origin::Picked { of, by } => {
            &&& of.whole() && by.whole() && stays_in(program, of) && stays_in(program, by)
            &&& of.element == to.element && of.shape@.len() > 0 && by.shape@.len() == 1
            &&& to.shape == by.shape@ + of.shape@.drop_first()
        },
    }
}

/// Value `y`, of type `to`, has at index `i` what `x` has at index `by(i)`.
#[verifier::opaque]
pub(crate) open spec fn has_those_of(
    y: HloMeaning,
    x: HloMeaning,
    to: Ty,
    chip: int,
    by: spec_fn(HloIndex) -> HloIndex,
) -> bool {
    &&& forall|w: RunStart| #[trigger] y(w).ty == to
    &&& forall|w: RunStart, i: HloIndex|
        #![trigger (y(w).at)(chip, i)]
        inside(to.shape, i) ==> (y(w).at)(chip, i) == said(
            w.exact,
            to.element,
            (x(w).at)(chip, by(i)),
        )
}

/// **What `at` has is what the numbers `by` are, as far as they name a row**: `at` is such a value,
/// or one of another integer type.
#[verifier::opaque]
pub(crate) open spec fn names_by(
    program: Program,
    at: HloMeaning,
    chip: int,
    by: ArgumentNumbers,
) -> bool {
    exists|z: HloMeaning| #[trigger]
        is_placed(program, z, chip, by) && is_kept(program, z, chip, by) && has_its_numbers(
            at,
            z,
            chip,
            by.shape@,
        )
}

/// Where `z` has a number that an i32 has, `at` has it.
#[verifier::opaque]
pub(crate) open spec fn has_its_numbers(
    at: HloMeaning,
    z: HloMeaning,
    chip: int,
    shape: Seq<u64>,
) -> bool {
    forall|w: RunStart, i: HloIndex|
        #![trigger (at(w).at)(chip, i)]
        inside(shape, i) ==> ((z(w).at)(chip, i) matches HloNum::Int(n) ==> i32::MIN <= n
            <= i32::MAX ==> (at(w).at)(chip, i) == HloNum::Int(n))
}

// ---------------------------------------------------------------- Each step
/// Such numbers at other names of the same places.
pub(crate) proof fn lemma_same_places(
    x: HloMeaning,
    u: Lowered,
    a: ArrayIn,
    c: int,
    shape: Seq<u64>,
    f: spec_fn(HloIndex) -> int,
    g: spec_fn(HloIndex) -> int,
)
    requires
        numbers_of(x, u, a, c, shape, f),
        forall|i: HloIndex| #[trigger] inside(shape, i) ==> f(i) == g(i),
    ensures
        numbers_of(x, u, a, c, shape, g),
{
    reveal(numbers_of);
}

/// **An argument that lies whole on the chip.**
proof fn lemma_argument_placed(program: Program, chip: int, x: (int, int), p: ArgumentNumbers)
    requires
        0 <= chip < program.chips && p.take == x.0,
        is_argument(program, x, program.takes[x.0].array.ty, chip),
        p.element == p.kept && p.kept == program.takes[x.0].array.ty.element,
        p.shape@ == program.takes[x.0].array.ty.shape && p.origin == 0,
        in_order_of(p.shape@, p.strides@),
    ensures
        is_origin(program, input(x.1, program.takes[x.0].array.ty), chip, Origin::Placed(p)),
        stays_in(program, p),
{
    let ty = program.takes[x.0].array.ty;
    let m = input(x.1, ty);
    assert forall|i: HloIndex| #[trigger] inside(p.shape@, i) implies p.place(i) == flat(
        ty.shape,
        i,
    ) && 0 <= p.place(i) < volume(ty.shape) && unflat(ty.shape, p.place(i)) == i by {
        lemma_in_order(0, p.shape@, p.strides@, i);
        lemma_place_of(ty.shape, i);
    }
    assert(stays_in(program, p)) by {
        reveal(stays_in);
    }
    reveal(is_argument);
    assert(is_placed(program, m, chip, p)) by {
        reveal(is_placed);
        assert forall|u: Lowered, a: ArrayIn|
            u.p == program && #[trigger] p.is_in(u, a) implies numbers_of(
            m,
            u,
            p.read(a),
            chip,
            p.shape@,
            |i: HloIndex| p.place(i),
        ) by {
            assert(p.read(a) == a);
            lemma_whole_input(u, a, chip, x.1, x.0);
            lemma_same_places(
                m,
                u,
                a,
                chip,
                ty.shape,
                |i: HloIndex| 0 + flat(ty.shape, i),
                |i: HloIndex| p.place(i),
            );
        }
    }
    reveal(is_kept);
    if !float_format(p.kept) {
        assert(keeps_integers(program, chip, p, x.1)) by {
            reveal(keeps_integers);
        }
        assert forall|w: RunStart, i: HloIndex|
            #![trigger (m(w).at)(chip, i)]
            inside(p.shape@, i) && 0 <= p.place(i) < volume(ty.shape) implies (m(w).at)(chip, i)
            == kept_at(program, w, chip, p, x.1, i) by {}
    }
}

/// **Another shape, or a part**: the numbers stand where the old ones do.
proof fn lemma_goes_on(
    program: Program,
    (y, x): (HloMeaning, HloMeaning),
    to: Ty,
    chip: int,
    by: spec_fn(HloIndex) -> HloIndex,
    (was, next): (ArgumentNumbers, ArgumentNumbers),
)
    requires
        is_origin(program, x, chip, Origin::Placed(was)) && stays_in(program, was),
        goes_on_as(was, next, by) && has_those_of(y, x, to, chip, by),
        next.element == to.element && next.shape@ == to.shape,
    ensures
        is_origin(program, y, chip, Origin::Placed(next)) && stays_in(program, next),
{
    reveal(goes_on_as);
    reveal(has_those_of);
    assert(stays_in(program, next)) by {
        reveal(stays_in);
        assert forall|i: HloIndex| #[trigger] inside(next.shape@, i) implies 0 <= next.place(i)
            < volume(program.takes[next.take as int].array.ty.shape) by {
            assert(inside(was.shape@, by(i)));
        }
    }
    assert(is_placed(program, y, chip, next)) by {
        reveal(is_placed);
        assert forall|u: Lowered, a: ArrayIn|
            u.p == program && #[trigger] next.is_in(u, a) implies numbers_of(
            y,
            u,
            next.read(a),
            chip,
            next.shape@,
            |i: HloIndex| next.place(i),
        ) by {
            assert(was.is_in(u, a) && was.read(a) == next.read(a));
            let f = |i: HloIndex| was.place(i);
            assert(numbers_of(x, u, was.read(a), chip, was.shape@, f));
            reveal(numbers_of);
            assert forall|r: ProgramLaunch| #![trigger u.start(r)] u.happened(r) implies y(
                u.start(r),
            ).ty == to && forall|i: HloIndex| #[trigger]
                inside(next.shape@, i) ==> (y(u.start(r)).at)(chip, i) == number_in(
                    next.read(a),
                    u,
                    r,
                    next.place(i),
                ) by {
                let w = u.start(r);
                assert(w.exact) by {
                    reveal(world);
                }
                assert forall|i: HloIndex| #[trigger] inside(next.shape@, i) implies (y(w).at)(
                    chip,
                    i,
                ) == number_in(next.read(a), u, r, next.place(i)) by {
                    assert(inside(was.shape@, by(i)));
                    assert((x(w).at)(chip, by(i)) == number_in(was.read(a), u, r, f(by(i))));
                }
            }
        }
    }
    reveal(is_kept);
    if next.element == next.kept && !float_format(next.kept) {
        let whole = volume(program.takes[was.take as int].array.ty.shape);
        let v = choose|v: int| #[trigger]
            keeps_integers(program, chip, was, v) && forall|w: RunStart, i: HloIndex|
                #![trigger (x(w).at)(chip, i)]
                inside(was.shape@, i) && 0 <= was.place(i) < whole ==> (x(w).at)(chip, i)
                    == kept_at(program, w, chip, was, v, i);
        assert(keeps_integers(program, chip, next, v)) by {
            reveal(keeps_integers);
        }
        assert forall|w: RunStart, i: HloIndex|
            #![trigger (y(w).at)(chip, i)]
            inside(next.shape@, i) && 0 <= next.place(i) < whole implies (y(w).at)(chip, i)
            == kept_at(program, w, chip, next, v, i) by {
            assert(inside(was.shape@, by(i)));
            assert((x(w).at)(chip, by(i)) == kept_at(program, w, chip, was, v, by(i)));
        }
    }
}

/// An array of integers that a float's bits fit in.
pub(crate) open spec fn has_bits_of(kept: Element, to: Element) -> bool {
    &&& kept is U8 || kept is U16 || kept is U32
    &&& float_format(to) && width(to) == width(kept)
}

/// `next` is the same places, read as numbers of `to`.
pub(crate) open spec fn reads_as(was: ArgumentNumbers, next: ArgumentNumbers, to: Element) -> bool {
    &&& next.take == was.take && next.kept == was.kept && next.element == to
    &&& next.shape@ == was.shape@ && next.strides@ == was.strides@ && next.origin == was.origin
}

/// [`has_bits_of`], for running code.
fn takes_bits(kept: Element, to: Element) -> (r: bool)
    ensures
        r == has_bits_of(kept, to),
{
    matches!(kept, Element::U8 | Element::U16 | Element::U32) && is_float(to) && bytes(to) == bytes(
        kept,
    )
}

/// **The bits read as numbers.**
proof fn lemma_cast(
    program: Program,
    x: HloMeaning,
    to: Ty,
    chip: int,
    (was, next): (ArgumentNumbers, ArgumentNumbers),
)
    requires
        is_origin(program, x, chip, Origin::Placed(was)) && stays_in(program, was),
        was.element == was.kept && has_bits_of(was.kept, to.element) && to.shape == was.shape@,
        reads_as(was, next, to.element),
    ensures
        is_origin(program, means::bits_as(x, to), chip, Origin::Placed(next)),
        stays_in(program, next),
{
    assert forall|i: HloIndex| next.place(i) == #[trigger] was.place(i) by {}
    assert(stays_in(program, next)) by {
        reveal(stays_in);
        assert forall|i: HloIndex| #[trigger] inside(next.shape@, i) implies 0 <= next.place(i)
            < volume(program.takes[next.take as int].array.ty.shape) by {
            assert(next.place(i) == was.place(i));
        }
    }
    reveal(is_kept);
    reveal(is_placed);
    assert forall|u: Lowered, a: ArrayIn|
        u.p == program && #[trigger] next.is_in(u, a) implies numbers_of(
        means::bits_as(x, to),
        u,
        next.read(a),
        chip,
        next.shape@,
        |i: HloIndex| next.place(i),
    ) by {
        assert(was.is_in(u, a));
        let f = |i: HloIndex| was.place(i);
        lemma_as_floats(x, u, was.read(a), chip, was.shape@, f, to.element);
        lemma_same_places(
            means::bits_as(x, to),
            u,
            next.read(a),
            chip,
            to.shape,
            f,
            |i: HloIndex| next.place(i),
        );
    }
}

/// The same of rows that numbers name.
proof fn lemma_cast_picked(
    program: Program,
    x: HloMeaning,
    to: Ty,
    chip: int,
    (was, next): (ArgumentNumbers, ArgumentNumbers),
    by: ArgumentNumbers,
)
    requires
        is_origin(program, x, chip, Origin::Picked { of: was, by }) && stays_in(program, was),
        was.element == was.kept && has_bits_of(was.kept, to.element),
        to.shape == by.shape@ + was.shape@.drop_first(),
        reads_as(was, next, to.element),
    ensures
        is_origin(program, means::bits_as(x, to), chip, Origin::Picked { of: next, by }),
        stays_in(program, next),
{
    let y = means::bits_as(x, to);
    assert forall|i: HloIndex| next.place(i) == #[trigger] was.place(i) by {}
    assert(stays_in(program, next)) by {
        reveal(stays_in);
        assert forall|i: HloIndex| #[trigger] inside(next.shape@, i) implies 0 <= next.place(i)
            < volume(program.takes[next.take as int].array.ty.shape) by {
            assert(next.place(i) == was.place(i));
        }
    }
    lemma_cast_nearest(program, x, to, chip, (was, next), by);
    reveal(is_picked_kept);
    reveal(is_picked);
    assert forall|u: Lowered, a: ArrayIn, t: ArrayIn, r: ProgramLaunch|
        u.p == program && #[trigger] next.is_in(u, a) && #[trigger] by.is_in(u, t)
            && #[trigger] u.happened(r) implies {
        &&& y(u.start(r)).ty == to
        &&& forall|i: HloIndex| #[trigger]
            inside(to.shape, i) ==> (number_in(
                by.read(t),
                u,
                r,
                by.place(seq![i[0]]),
            ) matches HloNum::Int(n) ==> 0 <= n < next.shape@[0] && n <= i32::MAX ==> (y(
                u.start(r),
            ).at)(chip, i) == number_in(next.read(a), u, r, next.place(i.update(0, n))))
    } by {
        assert(was.is_in(u, a));
        let w = u.start(r);
        assert(w.exact) by {
            reveal(world);
        }
        assert forall|i: HloIndex| #[trigger] inside(to.shape, i) implies (number_in(
            by.read(t),
            u,
            r,
            by.place(seq![i[0]]),
        ) matches HloNum::Int(n) ==> 0 <= n < next.shape@[0] && n <= i32::MAX ==> (y(w).at)(chip, i)
            == number_in(next.read(a), u, r, next.place(i.update(0, n)))) by {
            if let HloNum::Int(n) = number_in(by.read(t), u, r, by.place(seq![i[0]])) {
                if 0 <= n < next.shape@[0] && n <= i32::MAX {
                    let k = was.place(i.update(0, n));
                    assert((x(w).at)(chip, i) == number_in(was.read(a), u, r, k));
                    lemma_as_float(u, r, was.read(a), to.element, k);
                    assert(next.place(i.update(0, n)) == k);
                }
            }
        }
    }
}

/// The nearest rows, their bits read as another type.
proof fn lemma_cast_nearest(
    program: Program,
    x: HloMeaning,
    to: Ty,
    chip: int,
    (was, next): (ArgumentNumbers, ArgumentNumbers),
    by: ArgumentNumbers,
)
    requires
        is_picked(program, x, chip, was, by) && is_nearest_picked(program, x, chip, was, by),
        was.element == was.kept && has_bits_of(was.kept, to.element),
        to.shape == by.shape@ + was.shape@.drop_first(),
        reads_as(was, next, to.element),
    ensures
        is_nearest_picked(program, means::bits_as(x, to), chip, next, by),
{
    let y = means::bits_as(x, to);
    assert forall|i: HloIndex| next.place(i) == #[trigger] was.place(i) by {}
    reveal(is_nearest_picked);
    if next.shape@.len() > 0 && next.shape@[0] > 0 && by.shape@.len() == 1 {
        assert forall|u: Lowered, a: ArrayIn, t: ArrayIn, r: ProgramLaunch|
            u.p == program && #[trigger] next.is_in(u, a) && #[trigger] by.is_in(u, t)
                && #[trigger] u.happened(r) implies forall|i: HloIndex| #[trigger]
            inside(by.shape@ + next.shape@.drop_first(), i) ==> (number_in(
                by.read(t),
                u,
                r,
                by.place(seq![i[0]]),
            ) matches HloNum::Int(n) ==> i32::MIN <= n <= i32::MAX ==> (y(u.start(r)).at)(chip, i)
                == number_in(
                next.read(a),
                u,
                r,
                next.place(i.update(0, clamped(n, next.shape@[0] as int))),
            )) by {
            assert(was.is_in(u, a));
            let w = u.start(r);
            assert(w.exact) by {
                reveal(world);
            }
            assert(x(w).ty == (Ty {
                element: was.element,
                shape: by.shape@ + was.shape@.drop_first(),
            })) by {
                reveal(is_picked);
            }
            assert forall|i: HloIndex| #[trigger]
                inside(by.shape@ + next.shape@.drop_first(), i) implies (number_in(
                by.read(t),
                u,
                r,
                by.place(seq![i[0]]),
            ) matches HloNum::Int(n) ==> i32::MIN <= n <= i32::MAX ==> (y(w).at)(chip, i)
                == number_in(
                next.read(a),
                u,
                r,
                next.place(i.update(0, clamped(n, next.shape@[0] as int))),
            )) by {
                if let HloNum::Int(n) = number_in(by.read(t), u, r, by.place(seq![i[0]])) {
                    if i32::MIN <= n <= i32::MAX {
                        let k = was.place(i.update(0, clamped(n, was.shape@[0] as int)));
                        assert((x(w).at)(chip, i) == number_in(was.read(a), u, r, k));
                        lemma_as_float(u, r, was.read(a), to.element, k);
                        assert(next.place(i.update(0, clamped(n, was.shape@[0] as int))) == k);
                    }
                }
            }
        }
    }
}

/// The rows that a gather takes are the nearest ones.
proof fn lemma_rows_are_nearest(
    program: Program,
    (x, at, z): (HloMeaning, HloMeaning, HloMeaning),
    to: Ty,
    chip: int,
    (of, by): (ArgumentNumbers, ArgumentNumbers),
)
    requires
        is_placed(program, x, chip, of) && is_placed(program, z, chip, by),
        has_its_numbers(at, z, chip, by.shape@),
        of.shape@.len() > 0 && by.shape@.len() == 1,
        forall|w: RunStart| (#[trigger] x(w)).ty.shape == of.shape@,
        forall|w: RunStart| (#[trigger] at(w)).ty.shape == by.shape@,
        to.element == of.element && to.shape == by.shape@ + of.shape@.drop_first(),
    ensures
        is_nearest_picked(program, means::take_rows(x, at, to), chip, of, by),
{
    let y = means::take_rows(x, at, to);
    reveal(is_nearest_picked);
    if of.shape@[0] > 0 {
        assert forall|u: Lowered, a: ArrayIn, t: ArrayIn, r: ProgramLaunch|
            u.p == program && #[trigger] of.is_in(u, a) && #[trigger] by.is_in(u, t)
                && #[trigger] u.happened(r) implies forall|i: HloIndex| #[trigger]
            inside(by.shape@ + of.shape@.drop_first(), i) ==> (number_in(
                by.read(t),
                u,
                r,
                by.place(seq![i[0]]),
            ) matches HloNum::Int(n) ==> i32::MIN <= n <= i32::MAX ==> (y(u.start(r)).at)(chip, i)
                == number_in(
                of.read(a),
                u,
                r,
                of.place(i.update(0, clamped(n, of.shape@[0] as int))),
            )) by {
            let w = u.start(r);
            assert(w.exact) by {
                reveal(world);
            }
            let (f, g) = (|i: HloIndex| of.place(i), |i: HloIndex| by.place(i));
            assert(numbers_of(x, u, of.read(a), chip, of.shape@, f) && numbers_of(
                z,
                u,
                by.read(t),
                chip,
                by.shape@,
                g,
            )) by {
                reveal(is_placed);
            }
            assert forall|i: HloIndex| #[trigger]
                inside(by.shape@ + of.shape@.drop_first(), i) implies (number_in(
                by.read(t),
                u,
                r,
                by.place(seq![i[0]]),
            ) matches HloNum::Int(n) ==> i32::MIN <= n <= i32::MAX ==> (y(w).at)(chip, i)
                == number_in(
                of.read(a),
                u,
                r,
                of.place(i.update(0, clamped(n, of.shape@[0] as int))),
            )) by {
                if let HloNum::Int(n) = number_in(by.read(t), u, r, by.place(seq![i[0]])) {
                    if i32::MIN <= n <= i32::MAX {
                        let m = clamped(n, of.shape@[0] as int);
                        lemma_row_of(to, (of, by), i, m);
                        reveal(numbers_of);
                        assert((z(w).at)(chip, seq![i[0]]) == number_in(
                            by.read(t),
                            u,
                            r,
                            g(seq![i[0]]),
                        ));
                        assert((at(w).at)(chip, seq![i[0]]) == HloNum::Int(n)) by {
                            reveal(has_its_numbers);
                        }
                        assert(i.take(1) =~= seq![i[0]]);
                        assert(seq![m] + i.skip(1) =~= i.update(0, m));
                        assert((x(w).at)(chip, i.update(0, m)) == number_in(
                            of.read(a),
                            u,
                            r,
                            f(i.update(0, m)),
                        ));
                    }
                }
            }
        }
    }
}

/// **Rows that whole numbers name**: `take_rows` of an array's numbers, by those of another.
proof fn lemma_rows_picked(
    program: Program,
    (x, at): (HloMeaning, HloMeaning),
    to: Ty,
    chip: int,
    (of, by): (ArgumentNumbers, ArgumentNumbers),
)
    requires
        is_origin(program, x, chip, Origin::Placed(of)) && stays_in(program, of),
        names_by(program, at, chip, by) && stays_in(program, by),
        of.shape@.len() > 0 && by.shape@.len() == 1,
        forall|w: RunStart| (#[trigger] x(w)).ty.shape == of.shape@,
        forall|w: RunStart| (#[trigger] at(w)).ty.shape == by.shape@,
        to.element == of.element && to.shape == by.shape@ + of.shape@.drop_first(),
    ensures
        is_origin(program, means::take_rows(x, at, to), chip, Origin::Picked { of, by }),
{
    let y = means::take_rows(x, at, to);
    reveal(names_by);
    let z = choose|z: HloMeaning| #[trigger]
        is_placed(program, z, chip, by) && is_kept(program, z, chip, by) && has_its_numbers(
            at,
            z,
            chip,
            by.shape@,
        );
    lemma_rows_are_nearest(program, (x, at, z), to, chip, (of, by));
    // What a run has there, where the number names a row.
    assert forall|w: RunStart, i: HloIndex, n: int|
        inside(to.shape, i) && (z(w).at)(chip, seq![i[0]]) == HloNum::Int(n) && 0 <= n
            < of.shape@[0] && n <= i32::MAX implies #[trigger] inside(of.shape@, i.update(0, n))
        && inside(by.shape@, seq![i[0]]) && ((#[trigger] y(w)).at)(chip, i) == said(
        w.exact,
        to.element,
        (x(w).at)(chip, i.update(0, n)),
    ) by {
        lemma_row_of(to, (of, by), i, n);
        assert((at(w).at)(chip, seq![i[0]]) == HloNum::Int(n)) by {
            reveal(has_its_numbers);
        }
        assert(i.take(1) =~= seq![i[0]]);
        assert(seq![n] + i.skip(1) =~= i.update(0, n));
    }
    assert(is_picked(program, y, chip, of, by)) by {
        reveal(is_picked);
        reveal(is_placed);
        assert forall|u: Lowered, a: ArrayIn, t: ArrayIn, r: ProgramLaunch|
            u.p == program && #[trigger] of.is_in(u, a) && #[trigger] by.is_in(u, t)
                && #[trigger] u.happened(r) implies {
            &&& y(u.start(r)).ty == to
            &&& forall|i: HloIndex| #[trigger]
                inside(to.shape, i) ==> (number_in(
                    by.read(t),
                    u,
                    r,
                    by.place(seq![i[0]]),
                ) matches HloNum::Int(n) ==> 0 <= n < of.shape@[0] && n <= i32::MAX ==> (y(
                    u.start(r),
                ).at)(chip, i) == number_in(of.read(a), u, r, of.place(i.update(0, n))))
        } by {
            let w = u.start(r);
            assert(w.exact) by {
                reveal(world);
            }
            let (f, g) = (|i: HloIndex| of.place(i), |i: HloIndex| by.place(i));
            assert(numbers_of(x, u, of.read(a), chip, of.shape@, f));
            assert(numbers_of(z, u, by.read(t), chip, by.shape@, g));
            reveal(numbers_of);
            assert forall|i: HloIndex| #[trigger] inside(to.shape, i) implies (number_in(
                by.read(t),
                u,
                r,
                by.place(seq![i[0]]),
            ) matches HloNum::Int(n) ==> 0 <= n < of.shape@[0] && n <= i32::MAX ==> (y(w).at)(
                chip,
                i,
            ) == number_in(of.read(a), u, r, of.place(i.update(0, n)))) by {
                if let HloNum::Int(n) = number_in(by.read(t), u, r, by.place(seq![i[0]])) {
                    if 0 <= n < of.shape@[0] && n <= i32::MAX {
                        lemma_row_of(to, (of, by), i, n);
                        assert((z(w).at)(chip, seq![i[0]]) == number_in(
                            by.read(t),
                            u,
                            r,
                            g(seq![i[0]]),
                        ));
                        assert((x(w).at)(chip, i.update(0, n)) == number_in(
                            of.read(a),
                            u,
                            r,
                            f(i.update(0, n)),
                        ));
                    }
                }
            }
        }
    }
    reveal(is_picked_kept);
    if of.element == of.kept && !float_format(of.kept) && by.element == by.kept && !float_format(
        by.kept,
    ) {
        reveal(is_kept);
        let v = choose|v: int| #[trigger]
            keeps_integers(program, chip, of, v) && forall|w: RunStart, i: HloIndex|
                #![trigger (x(w).at)(chip, i)]
                inside(of.shape@, i) && 0 <= of.place(i) < volume(
                    program.takes[of.take as int].array.ty.shape,
                ) ==> (x(w).at)(chip, i) == kept_at(program, w, chip, of, v, i);
        let q = choose|q: int| #[trigger]
            keeps_integers(program, chip, by, q) && forall|w: RunStart, i: HloIndex|
                #![trigger (z(w).at)(chip, i)]
                inside(by.shape@, i) && 0 <= by.place(i) < volume(
                    program.takes[by.take as int].array.ty.shape,
                ) ==> (z(w).at)(chip, i) == kept_at(program, w, chip, by, q, i);
        let both = (v, q);
        assert(keeps_integers(program, chip, of, both.0) && keeps_integers(
            program,
            chip,
            by,
            both.1,
        ));
        reveal(stays_in);
        assert forall|w: RunStart, i: HloIndex|
            #![trigger (y(w).at)(chip, i)]
            inside(by.shape@ + of.shape@.drop_first(), i) implies (kept_at(
            program,
            w,
            chip,
            by,
            q,
            seq![i[0]],
        ) matches HloNum::Int(n) ==> 0 <= n < of.shape@[0] && n <= i32::MAX ==> (y(w).at)(chip, i)
            == kept_at(program, w, chip, of, v, i.update(0, n))) by {
            if let HloNum::Int(n) = kept_at(program, w, chip, by, q, seq![i[0]]) {
                if 0 <= n < of.shape@[0] && n <= i32::MAX {
                    lemma_row_of(to, (of, by), i, n);
                    assert((z(w).at)(chip, seq![i[0]]) == kept_at(
                        program,
                        w,
                        chip,
                        by,
                        q,
                        seq![i[0]],
                    ));
                    assert((x(w).at)(chip, i.update(0, n)) == kept_at(
                        program,
                        w,
                        chip,
                        of,
                        v,
                        i.update(0, n),
                    ));
                }
            }
        }
    }
}

/// The index of a picked row's element is one of the array's, and that of its number one of the
/// numbers'.
pub(crate) proof fn lemma_row_of(
    to: Ty,
    (of, by): (ArgumentNumbers, ArgumentNumbers),
    i: HloIndex,
    n: int,
)
    requires
        of.shape@.len() > 0 && by.shape@.len() == 1,
        to.shape == by.shape@ + of.shape@.drop_first(),
        inside(to.shape, i) && 0 <= n < of.shape@[0],
    ensures
        inside(of.shape@, i.update(0, n)) && inside(by.shape@, seq![i[0]]),
        i.len() > 0,
{
    reveal(inside);
    assert(0 <= i[0] < to.shape[0]);
    let j = i.update(0, n);
    assert forall|d: int| 0 <= d < j.len() implies 0 <= #[trigger] j[d] < of.shape@[d] by {
        if d > 0 {
            assert(0 <= i[d] < to.shape[d]);
            assert(to.shape[d] == of.shape@.drop_first()[d - 1]);
        }
    }
}

/// Index `i` of a part, whose row is row `n` of the rows to choose from, stands in the whole at
/// `i` moved by `first`: its row number and its number are the ones there.
#[verifier::opaque]
spec fn stands_as(
    (of, by): (ArgumentNumbers, ArgumentNumbers),
    (its, own): (ArgumentNumbers, ArgumentNumbers),
    from: Seq<u64>,
    first: Seq<u64>,
    i: HloIndex,
    n: int,
) -> bool {
    let j = moved_by(i, first);
    &&& inside(from, j) && i.update(0, n).len() == i.len()
    &&& own.place(seq![i[0]]) == by.place(seq![j[0]])
    &&& its.place(i.update(0, n)) == of.place(j.update(0, n))
}

/// Each index of the part does, with each row.
#[verifier::opaque]
spec fn all_stand(
    (of, by): (ArgumentNumbers, ArgumentNumbers),
    (its, own): (ArgumentNumbers, ArgumentNumbers),
    from: Seq<u64>,
    first: Seq<u64>,
) -> bool {
    forall|i: HloIndex, n: int|
        inside(own.shape@ + its.shape@.drop_first(), i) && 0 <= n < of.shape@[0]
            ==> #[trigger] stands_as((of, by), (its, own), from, first, i, n)
}

/// One of them does.
proof fn lemma_stands_as(
    (of, by): (ArgumentNumbers, ArgumentNumbers),
    (its, own): (ArgumentNumbers, ArgumentNumbers),
    first: Seq<u64>,
    (i, n): (HloIndex, int),
)
    requires
        of.shape@.len() > 0 && by.shape@.len() == 1 && i.len() == of.shape@.len(),
        first.len() == i.len(),
        ({
            let (g, f) = (
                moved_by(seq![i[0]], seq![first[0]]),
                moved_by(i.update(0, n), first.update(0, 0)),
            );
            &&& inside(by.shape@, g) && by.place(g) == own.place(seq![i[0]])
            &&& inside(of.shape@, f) && of.place(f) == its.place(i.update(0, n))
        }),
    ensures
        stands_as((of, by), (its, own), by.shape@ + of.shape@.drop_first(), first, i, n),
{
    let (j, from) = (moved_by(i, first), by.shape@ + of.shape@.drop_first());
    assert(moved_by(seq![i[0]], seq![first[0]]) =~= seq![j[0]]);
    assert(moved_by(i.update(0, n), first.update(0, 0)) =~= j.update(0, n));
    assert(inside(from, j)) by {
        reveal(inside);
        assert forall|d: int| 0 <= d < j.len() implies 0 <= #[trigger] j[d] < from[d] by {
            if d == 0 {
                assert(0 <= seq![j[0]][0] < by.shape@[0]);
            } else {
                assert(j[d] == j.update(0, n)[d]);
                assert(from[d] == of.shape@.drop_first()[d - 1]);
            }
        }
    }
    reveal(stands_as);
}

/// The part has the arrays of the whole, row numbers and rows, and as many rows to choose from.
spec fn is_part_of(
    (of, by): (ArgumentNumbers, ArgumentNumbers),
    (its, own): (ArgumentNumbers, ArgumentNumbers),
    to: Ty,
) -> bool {
    &&& its.take == of.take && its.element == of.element && its.kept == of.kept
    &&& own.take == by.take && own.element == by.element && own.kept == by.kept
    &&& its.shape@.len() > 0 && its.shape@[0] == of.shape@[0] && own.shape@.len() == 1
    &&& to == (Ty { element: its.element, shape: own.shape@ + its.shape@.drop_first() })
}

/// One number of a part of picked rows, in a run whose memory has the row's number.
proof fn lemma_part_number(
    (y, x): (HloMeaning, HloMeaning),
    (to, chip): (Ty, int),
    (of, by): (ArgumentNumbers, ArgumentNumbers),
    (its, own): (ArgumentNumbers, ArgumentNumbers),
    (first, h): (Seq<u64>, spec_fn(HloIndex) -> HloIndex),
    (u, a, t, r): (Lowered, ArrayIn, ArrayIn, ProgramLaunch),
    (i, n): (HloIndex, int),
)
    requires
        is_picked(u.p, x, chip, of, by) && has_those_of(y, x, to, chip, h),
        is_part_of((of, by), (its, own), to),
        stands_as((of, by), (its, own), by.shape@ + of.shape@.drop_first(), first, i, n),
        h(i) == moved_by(i, first),
        its.is_in(u, a) && own.is_in(u, t) && u.happened(r),
        inside(to.shape, i) && 0 <= n < of.shape@[0] && n <= i32::MAX,
        number_in(own.read(t), u, r, own.place(seq![i[0]])) == HloNum::Int(n),
    ensures
        (y(u.start(r)).at)(chip, i) == number_in(its.read(a), u, r, its.place(i.update(0, n))),
{
    let (w, j) = (u.start(r), moved_by(i, first));
    reveal(stands_as);
    assert(of.is_in(u, a) && by.is_in(u, t));
    assert(of.read(a) == its.read(a) && by.read(t) == own.read(t));
    assert(w.exact) by {
        reveal(world);
    }
    assert((x(w).at)(chip, j) == number_in(of.read(a), u, r, of.place(j.update(0, n)))) by {
        reveal(is_picked);
    }
    assert((y(w).at)(chip, i) == (x(w).at)(chip, j)) by {
        reveal(has_those_of);
    }
}

/// The part is picked rows.
proof fn lemma_part_is_picked(
    program: Program,
    (y, x): (HloMeaning, HloMeaning),
    to: Ty,
    chip: int,
    (of, by): (ArgumentNumbers, ArgumentNumbers),
    (its, own): (ArgumentNumbers, ArgumentNumbers),
    (first, h): (Seq<u64>, spec_fn(HloIndex) -> HloIndex),
)
    requires
        is_picked(program, x, chip, of, by) && has_those_of(y, x, to, chip, h),
        is_part_of((of, by), (its, own), to),
        all_stand((of, by), (its, own), by.shape@ + of.shape@.drop_first(), first),
        forall|i: HloIndex| #[trigger] h(i) == moved_by(i, first),
    ensures
        is_picked(program, y, chip, its, own),
{
    let from = by.shape@ + of.shape@.drop_first();
    reveal(is_picked);
    assert forall|u: Lowered, a: ArrayIn, t: ArrayIn, r: ProgramLaunch|
        u.p == program && #[trigger] its.is_in(u, a) && #[trigger] own.is_in(u, t)
            && #[trigger] u.happened(r) implies {
        &&& y(u.start(r)).ty == to
        &&& forall|i: HloIndex| #[trigger]
            inside(own.shape@ + its.shape@.drop_first(), i) ==> (number_in(
                own.read(t),
                u,
                r,
                own.place(seq![i[0]]),
            ) matches HloNum::Int(n) ==> 0 <= n < its.shape@[0] && n <= i32::MAX ==> (y(
                u.start(r),
            ).at)(chip, i) == number_in(its.read(a), u, r, its.place(i.update(0, n))))
    } by {
        assert(y(u.start(r)).ty == to) by {
            reveal(has_those_of);
        }
        assert forall|i: HloIndex| #[trigger]
            inside(own.shape@ + its.shape@.drop_first(), i) implies (number_in(
            own.read(t),
            u,
            r,
            own.place(seq![i[0]]),
        ) matches HloNum::Int(n) ==> 0 <= n < its.shape@[0] && n <= i32::MAX ==> (y(u.start(r)).at)(
            chip,
            i,
        ) == number_in(its.read(a), u, r, its.place(i.update(0, n)))) by {
            if let HloNum::Int(n) = number_in(own.read(t), u, r, own.place(seq![i[0]])) {
                if 0 <= n < its.shape@[0] && n <= i32::MAX {
                    assert(stands_as((of, by), (its, own), from, first, i, n)) by {
                        reveal(all_stand);
                    }
                    assert(h(i) == moved_by(i, first));
                    lemma_part_number(
                        (y, x),
                        (to, chip),
                        (of, by),
                        (its, own),
                        (first, h),
                        (u, a, t, r),
                        (i, n),
                    );
                }
            }
        }
    }
}

/// And the nearest ones: the part has all rows to choose from.
proof fn lemma_part_is_nearest(
    program: Program,
    (y, x): (HloMeaning, HloMeaning),
    to: Ty,
    chip: int,
    (of, by): (ArgumentNumbers, ArgumentNumbers),
    (its, own): (ArgumentNumbers, ArgumentNumbers),
    (first, h): (Seq<u64>, spec_fn(HloIndex) -> HloIndex),
)
    requires
        is_nearest_picked(program, x, chip, of, by) && has_those_of(y, x, to, chip, h),
        is_part_of((of, by), (its, own), to),
        all_stand((of, by), (its, own), by.shape@ + of.shape@.drop_first(), first),
        forall|i: HloIndex| #[trigger] h(i) == moved_by(i, first),
        of.shape@.len() > 0 && by.shape@.len() == 1,
    ensures
        is_nearest_picked(program, y, chip, its, own),
{
    let from = by.shape@ + of.shape@.drop_first();
    reveal(is_nearest_picked);
    if its.shape@.len() > 0 && its.shape@[0] > 0 && own.shape@.len() == 1 {
        assert forall|u: Lowered, a: ArrayIn, t: ArrayIn, r: ProgramLaunch|
            u.p == program && #[trigger] its.is_in(u, a) && #[trigger] own.is_in(u, t)
                && #[trigger] u.happened(r) implies forall|i: HloIndex| #[trigger]
            inside(own.shape@ + its.shape@.drop_first(), i) ==> (number_in(
                own.read(t),
                u,
                r,
                own.place(seq![i[0]]),
            ) matches HloNum::Int(n) ==> i32::MIN <= n <= i32::MAX ==> (y(u.start(r)).at)(chip, i)
                == number_in(
                its.read(a),
                u,
                r,
                its.place(i.update(0, clamped(n, its.shape@[0] as int))),
            )) by {
            let w = u.start(r);
            assert(of.is_in(u, a) && by.is_in(u, t));
            assert(of.read(a) == its.read(a) && by.read(t) == own.read(t));
            assert(w.exact) by {
                reveal(world);
            }
            assert forall|i: HloIndex| #[trigger]
                inside(own.shape@ + its.shape@.drop_first(), i) implies (number_in(
                own.read(t),
                u,
                r,
                own.place(seq![i[0]]),
            ) matches HloNum::Int(n) ==> i32::MIN <= n <= i32::MAX ==> (y(w).at)(chip, i)
                == number_in(
                its.read(a),
                u,
                r,
                its.place(i.update(0, clamped(n, its.shape@[0] as int))),
            )) by {
                if let HloNum::Int(n) = number_in(own.read(t), u, r, own.place(seq![i[0]])) {
                    if i32::MIN <= n <= i32::MAX {
                        let (m, j) = (clamped(n, of.shape@[0] as int), moved_by(i, first));
                        assert(stands_as((of, by), (its, own), from, first, i, m)) by {
                            reveal(all_stand);
                        }
                        reveal(stands_as);
                        assert((x(w).at)(chip, j) == number_in(
                            of.read(a),
                            u,
                            r,
                            of.place(j.update(0, m)),
                        ));
                        assert(h(i) == j);
                        assert((y(w).at)(chip, i) == (x(w).at)(chip, j)) by {
                            reveal(has_those_of);
                        }
                    }
                }
            }
        }
    }
}

/// And so is it of integers that memory has, in every run.
proof fn lemma_part_is_kept(
    program: Program,
    (y, x): (HloMeaning, HloMeaning),
    to: Ty,
    chip: int,
    (of, by): (ArgumentNumbers, ArgumentNumbers),
    (its, own): (ArgumentNumbers, ArgumentNumbers),
    (first, h): (Seq<u64>, spec_fn(HloIndex) -> HloIndex),
)
    requires
        is_picked_kept(program, x, chip, of, by) && has_those_of(y, x, to, chip, h),
        is_part_of((of, by), (its, own), to),
        its.strides@.len() == its.shape@.len() && own.strides@.len() == own.shape@.len(),
        all_stand((of, by), (its, own), by.shape@ + of.shape@.drop_first(), first),
        forall|i: HloIndex| #[trigger] h(i) == moved_by(i, first),
    ensures
        is_picked_kept(program, y, chip, its, own),
{
    let from = by.shape@ + of.shape@.drop_first();
    reveal(is_picked_kept);
    if its.element == its.kept && !float_format(its.kept) && own.element == own.kept
        && !float_format(own.kept) {
        let v = choose|v: (int, int)| #[trigger]
            keeps_integers(program, chip, of, v.0) && #[trigger] keeps_integers(
                program,
                chip,
                by,
                v.1,
            ) && forall|w: RunStart, i: HloIndex|
                #![trigger (x(w).at)(chip, i)]
                inside(from, i) ==> (kept_at(
                    program,
                    w,
                    chip,
                    by,
                    v.1,
                    seq![i[0]],
                ) matches HloNum::Int(n) ==> 0 <= n < of.shape@[0] && n <= i32::MAX ==> (x(w).at)(
                    chip,
                    i,
                ) == kept_at(program, w, chip, of, v.0, i.update(0, n)));
        assert(keeps_integers(program, chip, its, v.0) && keeps_integers(program, chip, own, v.1))
            by {
            reveal(keeps_integers);
        }
        assert forall|w: RunStart, i: HloIndex|
            #![trigger (y(w).at)(chip, i)]
            inside(own.shape@ + its.shape@.drop_first(), i) implies (kept_at(
            program,
            w,
            chip,
            own,
            v.1,
            seq![i[0]],
        ) matches HloNum::Int(n) ==> 0 <= n < its.shape@[0] && n <= i32::MAX ==> (y(w).at)(chip, i)
            == kept_at(program, w, chip, its, v.0, i.update(0, n))) by {
            if let HloNum::Int(n) = kept_at(program, w, chip, own, v.1, seq![i[0]]) {
                if 0 <= n < its.shape@[0] && n <= i32::MAX {
                    let j = moved_by(i, first);
                    assert(stands_as((of, by), (its, own), from, first, i, n)) by {
                        reveal(all_stand);
                    }
                    reveal(stands_as);
                    assert(kept_at(program, w, chip, by, v.1, seq![j[0]]) == HloNum::Int(n));
                    assert((x(w).at)(chip, j) == kept_at(
                        program,
                        w,
                        chip,
                        of,
                        v.0,
                        j.update(0, n),
                    ));
                    assert(h(i) == j);
                    assert((y(w).at)(chip, i) == (x(w).at)(chip, j)) by {
                        reveal(has_those_of);
                    }
                }
            }
        }
    }
}

/// **A part of picked rows** is rows of a part of the array, by a part of the numbers.
proof fn lemma_part_picked(
    program: Program,
    (y, x): (HloMeaning, HloMeaning),
    to: Ty,
    chip: int,
    (of, by): (ArgumentNumbers, ArgumentNumbers),
    (its, own): (ArgumentNumbers, ArgumentNumbers),
    first: Seq<u64>,
)
    requires
        is_origin(program, x, chip, Origin::Picked { of, by }),
        stays_in(program, of) && stays_in(program, by),
        of.shape@.len() > 0 && by.shape@.len() == 1,
        first.len() == to.shape.len() && to.shape.len() == of.shape@.len(),
        goes_on_as(of, its, |i: HloIndex| moved_by(i, first.update(0, 0))),
        goes_on_as(by, own, |i: HloIndex| moved_by(i, seq![first[0]])),
        its.shape@ == to.shape.update(0, of.shape@[0]) && own.shape@ == seq![to.shape[0]],
        has_those_of(y, x, to, chip, |i: HloIndex| moved_by(i, first)),
        to.element == of.element,
    ensures
        is_origin(program, y, chip, Origin::Picked { of: its, by: own }),
        stays_in(program, its) && stays_in(program, own),
        to.shape == own.shape@ + its.shape@.drop_first(),
{
    let from = by.shape@ + of.shape@.drop_first();
    let h = |i: HloIndex| moved_by(i, first);
    assert(to.shape =~= own.shape@ + its.shape@.drop_first());
    assert(has_those_of(y, x, to, chip, h)) by {
        reveal(has_those_of);
    }
    reveal(goes_on_as);
    assert(stays_in(program, its) && stays_in(program, own)) by {
        reveal(stays_in);
        assert forall|i: HloIndex| #[trigger] inside(its.shape@, i) implies 0 <= its.place(i)
            < volume(program.takes[its.take as int].array.ty.shape) by {
            assert(inside(of.shape@, moved_by(i, first.update(0, 0))));
        }
        assert forall|i: HloIndex| #[trigger] inside(own.shape@, i) implies 0 <= own.place(i)
            < volume(program.takes[own.take as int].array.ty.shape) by {
            assert(inside(by.shape@, moved_by(i, seq![first[0]])));
        }
    }
    assert(all_stand((of, by), (its, own), from, first)) by {
        reveal(all_stand);
        assert forall|i: HloIndex, n: int|
            inside(own.shape@ + its.shape@.drop_first(), i) && 0 <= n
                < of.shape@[0] implies #[trigger] stands_as(
            (of, by),
            (its, own),
            from,
            first,
            i,
            n,
        ) by {
            assert(i.len() == to.shape.len()) by {
                reveal(inside);
            }
            lemma_row_of(to, (its, own), i, n);
            assert(inside(by.shape@, moved_by(seq![i[0]], seq![first[0]])));
            assert(inside(of.shape@, moved_by(i.update(0, n), first.update(0, 0))));
            lemma_stands_as((of, by), (its, own), first, (i, n));
        }
    }
    lemma_part_is_picked(program, (y, x), to, chip, (of, by), (its, own), (first, h));
    lemma_part_is_kept(program, (y, x), to, chip, (of, by), (its, own), (first, h));
    lemma_part_is_nearest(program, (y, x), to, chip, (of, by), (its, own), (first, h));
}

// ---------------------------------------------------------------- What the operations are
/// **One run: each operation of the walk is its meaning of the operands' values.**
proof fn lemma_operation_at(
    module: crate::ir::Module,
    v: Val,
    op: Operation,
    from: Seq<Val>,
    to: Ty,
    w: RunStart,
)
    requires
        is_made_by(module, v, op, from, to) && from.len() > 0,
    ensures
        ({
            let (y, x) = (module.m(v)(w), module.m(from[0])(w));
            &&& op is Reshape ==> y == crate::meaning::ops::reshape(w, x, to)
            &&& op is BitcastConvert ==> y == crate::meaning::ops::bits_as(w, x, to)
            &&& op is Convert ==> y == crate::meaning::ops::convert(w, x, to)
            &&& op matches Operation::Slice { from: first, .. } ==> y == crate::meaning::ops::slice(
                w,
                first@,
                x,
                to,
            )
            &&& op is TakeRows && from.len() > 1 ==> y == crate::meaning::ops::take_rows(
                w,
                x,
                module.m(from[1])(w),
                to,
            )
        }),
{
    reveal(crate::meaning::result);
    let given = from.map_values(|x: Val| module.m(x));
    let xs = means::all_in(given, w);
    assert(module.m(v)(w) == crate::meaning::result(w, op, module.calls@, xs, (v.0 as int, 0), to));
    assert(xs.len() == from.len() && xs[0] == given[0](w) && given[0] == module.m(from[0]));
    if from.len() > 1 {
        assert(xs[1] == given[1](w) && given[1] == module.m(from[1]));
    }
}

/// **Each operation of the walk is its meaning of the operands.**
proof fn lemma_operation(module: crate::ir::Module, v: Val, op: Operation, from: Seq<Val>, to: Ty)
    requires
        is_made_by(module, v, op, from, to) && from.len() > 0,
    ensures
        op is Reshape ==> module.m(v) == means::reshape(module.m(from[0]), to),
        op is BitcastConvert ==> module.m(v) == means::bits_as(module.m(from[0]), to),
        op is Convert ==> module.m(v) == means::convert(module.m(from[0]), to),
        op matches Operation::Slice { from: first, .. } ==> module.m(v) == means::slice(
            first@,
            module.m(from[0]),
            to,
        ),
        op is TakeRows && from.len() > 1 ==> module.m(v) == means::take_rows(
            module.m(from[0]),
            module.m(from[1]),
            to,
        ),
{
    let (m, x) = (module.m(v), module.m(from[0]));
    let is = match op {
        Operation::Reshape => means::reshape(x, to),
        Operation::BitcastConvert => means::bits_as(x, to),
        Operation::Convert => means::convert(x, to),
        Operation::Slice { from: first, .. } => means::slice(first@, x, to),
        Operation::TakeRows => if from.len() > 1 {
            means::take_rows(x, module.m(from[1]), to)
        } else {
            m
        },
        _ => m,
    };
    assert forall|w: RunStart| #[trigger] m(w) == is(w) by {
        lemma_operation_at(module, v, op, from, to, w);
    }
    assert(m =~= is);
}

/// Another shape has the elements in their order.
proof fn lemma_reshape_has(x: HloMeaning, from: Seq<u64>, to: Ty, chip: int)
    requires
        forall|w: RunStart| (#[trigger] x(w)).ty.shape == from,
    ensures
        has_those_of(
            means::reshape(x, to),
            x,
            to,
            chip,
            |i: HloIndex| unflat(from, flat(to.shape, i)),
        ),
{
    reveal(has_those_of);
}

/// A part has the elements from its first index on.
proof fn lemma_slice_has(x: HloMeaning, first: Seq<u64>, to: Ty, chip: int)
    ensures
        has_those_of(means::slice(first, x, to), x, to, chip, |i: HloIndex| moved_by(i, first)),
{
    reveal(has_those_of);
    assert forall|w: RunStart, i: HloIndex|
        #![trigger (means::slice(first, x, to)(w).at)(chip, i)]
        inside(to.shape, i) implies (means::slice(first, x, to)(w).at)(chip, i) == said(
        w.exact,
        to.element,
        (x(w).at)(chip, moved_by(i, first)),
    ) by {
        assert(moved_by(i, first) =~= Seq::new(i.len(), |d: int| i[d] + first[d]));
    }
}

/// An integer type that has every number of an i32, those below 0 too: of a row that no item has
/// the number may be any.
fn names_rows(e: Element) -> (r: bool)
    ensures
        r ==> !float_format(e) && !(e is Bool) && range(e).0 <= i32::MIN && i32::MAX <= range(e).1,
{
    matches!(e, Element::I32 | Element::I64)
}

// ---------------------------------------------------------------- The walk
/// The shape of rows of `of` that the numbers `by` name.
fn is_shape_of_rows(to: &[u64], by: &[u64], of: &[u64]) -> (r: bool)
    ensures
        r ==> by@.len() == 1 && of@.len() > 0 && to@ == by@ + of@.drop_first(),
{
    if by.len() != 1 || of.is_empty() || to.len() != of.len() || to[0] != by[0] {
        return false;
    }
    let mut d: usize = 1;
    while d < to.len()
        invariant
            1 <= d <= to@.len() && to@.len() == of@.len(),
            forall|e: int| 1 <= e < d ==> #[trigger] to@[e] == of@[e],
        decreases to@.len() - d,
    {
        if to[d] != of[d] {
            return false;
        }
        d += 1;
    }
    assert(to@ =~= by@ + of@.drop_first());
    true
}

impl<'a> Steps<'a> {
    /// What the walk owes of value `v`: that the finding is so, and that it has the value's type.
    pub(crate) open spec fn found(self, v: Val, chip: u64, origin: Origin) -> bool {
        &&& v.0 < self.kept_types().len()
        &&& is_origin(self.it().program(), self.it().m(v), chip as int, origin)
        &&& has_type(self.it().program(), origin, self.kept_types()[v.0 as int].spec())
    }

    /// **Where `v` stands on chip `chip`.**
    pub(crate) fn origin(&self, v: Val, chip: u64) -> (r: Result<Origin, NoPlace>)
        ensures
            self.right() ==> (r matches Ok(o) ==> self.found(v, chip, o)),
            self.right() ==> (r matches Ok(o) ==> is_origin(
                self.it().program(),
                self.it().m(v),
                chip as int,
                o,
            )),
        decreases v.0, 0int,
    {
        let Some(to) = self.ty(v) else {
            return Err("a value that the module has not");
        };
        if self.is_input(v) {
            return self.whole_argument(v, chip, to);
        }
        let Some((op, from)) = self.maker(v) else {
            return Err("a value of a call");
        };
        let computed = "a value that was computed";
        if from.is_empty() || from[0].0 >= v.0 {
            return Err(computed);
        }
        let x = from[0];
        proof {
            if self.right() {
                lemma_operation(self.it(), v, *op, from@, to.spec());
            }
        }
        match op {
            Operation::Reshape => match self.origin(x, chip) {
                Ok(origin) => self.reshaped((v, x), chip, to, origin),
                Err(why) => Err(why),
            },
            Operation::BitcastConvert => match self.origin(x, chip) {
                Ok(origin) => self.cast((v, x), chip, to, origin),
                Err(why) => Err(why),
            },
            Operation::Slice { from: first, .. } => match self.origin(x, chip) {
                Ok(origin) => self.sliced((v, x), chip, (first.as_slice(), to), origin),
                Err(why) => Err(why),
            },
            Operation::TakeRows => {
                if from.len() != 2 || from[1].0 >= v.0 {
                    return Err(computed);
                }
                let of = match self.origin(x, chip) {
                    Ok(Origin::Placed(of)) => of,
                    Ok(_) => return Err("rows of rows that numbers name"),
                    Err(why) => return Err(why),
                };
                let by = match self.numbers(from[1], chip) {
                    Ok(by) => by,
                    Err(why) => return Err(why),
                };
                let fits = is_shape_of_rows(
                    to.shape.as_slice(),
                    by.shape.as_slice(),
                    of.shape.as_slice(),
                );
                if !fits || !same_element(to.element, of.element) {
                    return Err("rows of another type than the array's");
                }
                proof {
                    if self.right() {
                        self.lemma_type(x);
                        self.lemma_type(from@[1]);
                        lemma_rows_picked(
                            self.it().program(),
                            (self.it().m(x), self.it().m(from@[1])),
                            to.spec(),
                            chip as int,
                            (of, by),
                        );
                    }
                }
                Ok(Origin::Picked { of, by })
            },
            _ => Err(computed),
        }
    }

    /// An input of the text that is an argument, whole on the chip.
    fn whole_argument(&self, v: Val, chip: u64, to: &Type) -> (r: Result<Origin, NoPlace>)
        requires
            v.0 < self.kept_types().len() && *to == self.kept_types()[v.0 as int],
        ensures
            self.right() ==> (r matches Ok(o) ==> self.found(v, chip, o)),
    {
        let Some(take) = self.argument(v, chip) else {
            return Err("an input that the chip has not, or has a part of");
        };
        let Some(strides) = row_major(to.shape.as_slice()) else {
            return Err("more numbers than there are");
        };
        let p = ArgumentNumbers {
            take,
            element: to.element,
            kept: to.element,
            shape: slice_to_vec(to.shape.as_slice()),
            strides,
            origin: 0,
        };
        proof {
            if self.right() {
                let program = self.it().program();
                let ty = program.takes[take as int].array.ty;
                self.lemma_type(v);
                let w = arbitrary::<RunStart>();
                assert(self.it().m(v)(w).ty == to.spec());
                assert(input(v.0 as int, ty)(w).ty == ty);
                lemma_argument_placed(program, chip as int, (take as int, v.0 as int), p);
            }
        }
        Ok(Origin::Placed(p))
    }

    /// Another shape of value `x`.
    fn reshaped(&self, (v, x): (Val, Val), chip: u64, to: &Type, origin: Origin) -> (r: Result<
        Origin,
        NoPlace,
    >)
        requires
            v.0 < self.kept_types().len() && *to == self.kept_types()[v.0 as int],
            self.right() ==> self.found(x, chip, origin) && self.it().m(v) == means::reshape(
                self.it().m(x),
                to.spec(),
            ),
        ensures
            self.right() ==> (r matches Ok(o) ==> self.found(v, chip, o)),
    {
        let Origin::Placed(was) = origin else {
            return Err("another shape of rows that numbers name");
        };
        if !same_element(was.element, to.element) {
            return Err("another shape in another type");
        }
        match was.reshaped(to.shape.as_slice()) {
            Err(why) => Err(why),
            Ok(next) => {
                proof {
                    if self.right() {
                        self.lemma_type(x);
                        lemma_reshape_has(self.it().m(x), was.shape@, to.spec(), chip as int);
                        reveal(goes_on_as);
                        lemma_goes_on(
                            self.it().program(),
                            (self.it().m(v), self.it().m(x)),
                            to.spec(),
                            chip as int,
                            |i: HloIndex| unflat(was.shape@, flat(to.shape@, i)),
                            (was, next),
                        );
                    }
                }
                Ok(Origin::Placed(next))
            },
        }
    }

    /// The bits of value `x` read as numbers.
    fn cast(&self, (v, x): (Val, Val), chip: u64, to: &Type, origin: Origin) -> (r: Result<
        Origin,
        NoPlace,
    >)
        requires
            v.0 < self.kept_types().len() && *to == self.kept_types()[v.0 as int],
            self.right() ==> self.found(x, chip, origin) && self.it().m(v) == means::bits_as(
                self.it().m(x),
                to.spec(),
            ),
        ensures
            self.right() ==> (r matches Ok(o) ==> self.found(v, chip, o)),
    {
        let Some(from) = self.ty(x) else {
            return Err("a value that the module has not");
        };
        if !same_shape(from.shape.as_slice(), to.shape.as_slice()) {
            return Err("bits under another shape");
        }
        read_as_bits(
            origin,
            to.element,
            Ghost((self.right(), self.it().program(), self.it().m(x), chip as int, from.spec())),
        )
    }

    /// **Where the numbers of `v` stand on the chip**, or, with `bits_of`, the numbers of that type
    /// whose bits `v` has.
    pub(crate) fn numbers_seen(&self, v: Val, chip: u64, bits_of: Option<Element>) -> (r: Result<
        Origin,
        NoPlace,
    >)
        ensures
            self.right() ==> (r matches Ok(o) ==> {
                let shape = self.kept_types()[v.0 as int].shape@;
                &&& v.0 < self.kept_types().len()
                &&& is_origin(
                    self.it().program(),
                    (ValueSeen { value: v, bits_of, of: SeenAs::Itself }).meaning(self.values()),
                    chip as int,
                    o,
                )
                &&& has_type(
                    self.it().program(),
                    o,
                    Ty {
                        element: match bits_of {
                            Some(e) => e,
                            None => self.kept_types()[v.0 as int].element,
                        },
                        shape,
                    },
                )
            }),
    {
        let origin = match self.origin(v, chip) {
            Ok(origin) => origin,
            Err(why) => return Err(why),
        };
        match bits_of {
            None => Ok(origin),
            Some(element) => {
                proof {
                    if self.right() {
                        assert(self.values().ty(v) == self.kept_types()[v.0 as int].spec());
                    }
                }
                let ghost ty = self.kept_types()[v.0 as int].spec();
                read_as_bits(
                    origin,
                    element,
                    Ghost((self.right(), self.it().program(), self.it().m(v), chip as int, ty)),
                )
            },
        }
    }

    /// The part of value `x` that begins at index `first`.
    fn sliced(
        &self,
        (v, x): (Val, Val),
        chip: u64,
        (first, to): (&[u64], &Type),
        origin: Origin,
    ) -> (r: Result<Origin, NoPlace>)
        requires
            v.0 < self.kept_types().len() && *to == self.kept_types()[v.0 as int],
            self.right() ==> self.found(x, chip, origin) && self.it().m(v) == means::slice(
                first@,
                self.it().m(x),
                to.spec(),
            ),
        ensures
            self.right() ==> (r matches Ok(o) ==> self.found(v, chip, o)),
    {
        let other = "a part in another type or of another number of dimensions";
        proof {
            lemma_slice_has(self.it().m(x), first@, to.spec(), chip as int);
        }
        match origin {
            Origin::Placed(was) => {
                if !same_element(was.element, to.element) {
                    return Err(other);
                }
                match was.part(first, to.shape.as_slice()) {
                    Err(why) => Err(why),
                    Ok(next) => {
                        proof {
                            if self.right() {
                                reveal(goes_on_as);
                                lemma_goes_on(
                                    self.it().program(),
                                    (self.it().m(v), self.it().m(x)),
                                    to.spec(),
                                    chip as int,
                                    |i: HloIndex| moved_by(i, first@),
                                    (was, next),
                                );
                            }
                        }
                        Ok(Origin::Placed(next))
                    },
                }
            },
            Origin::Picked { of, by } => {
                if !same_element(of.element, to.element) || first.is_empty() || first.len()
                    != to.shape.len() || of.shape.is_empty() {
                    return Err(other);
                }
                // The first dimension is that of the numbers; the array keeps all its rows.

                let mut from_rows = slice_to_vec(first);
                let mut to_rows = slice_to_vec(to.shape.as_slice());
                from_rows.set(0, 0);
                to_rows.set(0, of.shape[0]);
                let mut from_numbers: Vec<u64> = Vec::new();
                let mut to_numbers: Vec<u64> = Vec::new();
                from_numbers.push(first[0]);
                to_numbers.push(to.shape[0]);
                let its = match of.part(from_rows.as_slice(), to_rows.as_slice()) {
                    Ok(its) => its,
                    Err(why) => return Err(why),
                };
                let own = match by.part(from_numbers.as_slice(), to_numbers.as_slice()) {
                    Ok(own) => own,
                    Err(why) => return Err(why),
                };
                proof {
                    if self.right() {
                        reveal(goes_on_as);
                        assert(from_numbers@ =~= seq![first@[0]]);
                        assert(to_numbers@ =~= seq![to.shape@[0]]);
                        lemma_part_picked(
                            self.it().program(),
                            (self.it().m(v), self.it().m(x)),
                            to.spec(),
                            chip as int,
                            (of, by),
                            (its, own),
                            first@,
                        );
                    }
                }
                Ok(Origin::Picked { of: its, by: own })
            },
        }
    }

    /// **Where whole numbers stand that name rows**, in whichever integer type.
    fn numbers(&self, v: Val, chip: u64) -> (r: Result<ArgumentNumbers, NoPlace>)
        ensures
            self.right() ==> (r matches Ok(by) ==> {
                &&& v.0 < self.kept_types().len() && by.whole()
                &&& names_by(self.it().program(), self.it().m(v), chip as int, by)
                &&& stays_in(self.it().program(), by)
                &&& by.shape@ == self.kept_types()[v.0 as int].shape@
            }),
        decreases v.0, 1int,
    {
        let Some(to) = self.ty(v) else {
            return Err("a value that the module has not");
        };
        let mut x = v;
        if let Some((op, from)) = self.maker(v) {
            if from.len() == 1 && from[0].0 < v.0 && names_rows(to.element) {
                if let Operation::Convert = op {
                    proof {
                        if self.right() {
                            lemma_operation(self.it(), v, *op, from@, to.spec());
                        }
                    }
                    x = from[0];
                }
            }
        }
        let same = match self.ty(x) {
            Some(t) => same_shape(t.shape.as_slice(), to.shape.as_slice()),
            None => false,
        };
        if !same {
            return Err("row numbers under another shape");
        }
        match self.origin(x, chip) {
            Ok(Origin::Placed(by)) => {
                proof {
                    if self.right() {
                        let (at, z) = (self.it().m(v), self.it().m(x));
                        assert(has_its_numbers(at, z, chip as int, by.shape@)) by {
                            reveal(has_its_numbers);
                            reveal(converted);
                        }
                        assert(is_placed(self.it().program(), z, chip as int, by));
                        reveal(names_by);
                    }
                }
                Ok(by)
            },
            Ok(_) => Err("row numbers that other numbers name"),
            Err(why) => Err(why),
        }
    }
}

/// **The bits at such places read as numbers.** Once, from the integers that memory has to the
/// floats that they are: what went through floats and back is no copy, since a chip may change
/// their bits. `of`: whether anything is known, the program, the value, the chip and the value's
/// type.
fn read_as_bits(origin: Origin, to: Element, of: Ghost<(bool, Program, HloMeaning, int, Ty)>) -> (r:
    Result<Origin, NoPlace>)
    requires
        ({
            let (known, program, x, chip, ty) = of@;
            known ==> is_origin(program, x, chip, origin) && has_type(program, origin, ty)
        }),
    ensures
        ({
            let (known, program, x, chip, ty) = of@;
            let ty = Ty { element: to, shape: ty.shape };
            known ==> (r matches Ok(o) ==> is_origin(program, means::bits_as(x, ty), chip, o)
                && has_type(program, o, ty))
        }),
{
    let twice = "bits that are read as something else more than once";
    let ghost (known, program, x, chip, ty) = of@;
    let ghost ty = Ty { element: to, shape: ty.shape };
    match origin {
        Origin::Placed(was) => {
            if !same_element(was.element, was.kept) || !takes_bits(was.kept, to) {
                return Err(twice);
            }
            let next = read_as_numbers(&was, to);
            proof {
                if known {
                    lemma_cast(program, x, ty, chip, (was, next));
                }
            }
            Ok(Origin::Placed(next))
        },
        Origin::Picked { of: was, by } => {
            if !same_element(was.element, was.kept) || !takes_bits(was.kept, to) {
                return Err(twice);
            }
            let next = read_as_numbers(&was, to);
            proof {
                if known {
                    lemma_cast_picked(program, x, ty, chip, (was, next), by);
                }
            }
            Ok(Origin::Picked { of: next, by })
        },
    }
}

/// The same places with their bits read as numbers of `to`.
fn read_as_numbers(was: &ArgumentNumbers, to: Element) -> (r: ArgumentNumbers)
    ensures
        reads_as(*was, r, to),
{
    ArgumentNumbers {
        take: was.take,
        element: to,
        kept: was.kept,
        shape: slice_to_vec(was.shape.as_slice()),
        strides: slice_to_vec(was.strides.as_slice()),
        origin: was.origin,
    }
}

} // verus!
