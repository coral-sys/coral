//! **An array of rows keeps what the event does not name** (`check_columns`): it is made of
//! blocks, and each block is named by the event's write views in every launch, or is the same rows
//! and columns of the array that the result is written over.
use crate::checked::asked::No;
#[cfg(verus_keep_ghost)]
use crate::checked::blocks::{
    are_blocks, has_types, is_block, lemma_has_types, lemma_in_a_block, made_of,
};
use crate::checked::blocks::{blocks, Block};
use crate::checked::origin::{are_rows, Origin, Steps};
#[cfg(verus_keep_ghost)]
use crate::checked::origin::{keeps_integers, lemma_which_kept};
#[cfg(verus_keep_ghost)]
use crate::checked::outputs::is_left;
use crate::checked::outputs::{elements, Left};
use super::named::{all_named, named, Lies, Named};
#[cfg(verus_keep_ghost)]
use super::named::{lies_at, may_write};
#[cfg(verus_keep_ghost)]
use super::{has_whole, kept::*, lemma_result_rests, result_rests};
use crate::builder::same_element;
use crate::compose::dense::{stored, Starts};
#[cfg(verus_keep_ghost)]
use crate::ir::float_format;
use crate::ir::{is_float, Element, Module};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, ops::*, unit::*, wire::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{bytes::*, rows::cell};
use coral_plan_schema::data::ViewWire;
use vstd::prelude::*;

verus! {

/// Value `b.value` is the block's own rows and columns of the argument that `left` is written over.
#[verifier::opaque]
spec fn is_old(module: Module, left: Left<'_>, wide: int, b: Block) -> bool {
    left.over matches Some(t) && !float_format(left.array.element) && !(left.array.element is Bool)
        && exists|v: int| #[trigger]
        rows_of_argument(
            module.program(),
            module.m(b.value),
            left.chip as int,
            (t as int, v),
            (b.rows as int, b.columns as int, wide, b.row * wide + b.column),
        )
}

/// Whether the block was there.
fn was_there(module: &Module, steps: &Steps<'_>, left: &Left<'_>, b: &Block, wide: u64) -> (r: bool)
    requires
        steps.right() && steps.it() == *module,
    ensures
        r ==> is_old(*module, *left, wide as int, *b),
{
    let Some(over) = left.over else {
        return false;
    };
    let e = left.array.element;
    if is_float(e) || matches!(e, Element::Bool) {
        return false;
    }
    let p = match steps.origin(b.value, left.chip) {
        Ok(Origin::Placed(p)) => p,
        _ => return false,
    };
    let Some(before) = b.row.checked_mul(wide) else {
        return false;
    };
    let Some(first) = before.checked_add(b.column) else {
        return false;
    };
    if p.take != over || !same_element(p.element, p.kept) || is_float(p.kept) || !are_rows(
        &p,
        wide,
        first,
        b.columns,
    ) || p.shape[0] < b.rows {
        return false;
    }
    proof {
        let (program, y, c) = (module.program(), module.m(b.value), left.chip as int);
        let ty = program.takes[over as int].array.ty;
        let v = lemma_which_kept(program, y, c, p);
        reveal(keeps_integers);
        assert(0 <= over < program.takes.len()) by {
            reveal(crate::proofs::stored::is_argument);
        }
        let of = (b.rows as int, b.columns as int, wide as int, b.row * wide + b.column);
        assert forall|w: RunStart, r: int, e: int| 0 <= r < b.rows && 0 <= e < b.columns implies {
            let n = of.3 + r * wide + e;
            0 <= n < volume(ty.shape) ==> #[trigger] cell(y(w), c, r, e) == (
            crate::proofs::module::input(v, ty)(w).at)(c, unflat(ty.shape, n))
        } by {
            assert(inside(p.shape@, seq![r, e])) by {
                reveal(inside);
            }
            assert(p.element_at(r, e) == of.3 + r * wide + e);
        }
        assert(rows_of_argument(program, y, c, (over as int, v), of)) by {
            reveal(rows_of_argument);
        }
        reveal(is_old);
    }
    true
}

/// A block that was there comes back.
proof fn lemma_old_back(
    u: UnitBytes,
    module: Module,
    steps: &Steps<'_>,
    (g, left): (int, Left<'_>),
    wide: int,
    b: Block,
)
    requires
        steps.right() && steps.it() == module && u.p == module.program(),
        is_left(module, steps.kept_types(), launch_of(u.k), g, left),
        is_old(module, left, wide, b) && wide > 0,
        is_block(steps.values(), left.value, wide, b),
    ensures
        comes_back_whole(u, g, wide, b),
{
    reveal(is_old);
    steps.lemma_right();
    lemma_finished_fits(u, module);
    lemma_has_types(steps);
    lemma_left_given(module, steps.kept_types(), launch_of(u.k), g, left);
    let t = left.over->0;
    let v = choose|v: int| #[trigger]
        rows_of_argument(
            module.program(),
            module.m(b.value),
            left.chip as int,
            (t as int, v),
            (b.rows as int, b.columns as int, wide, b.row * wide + b.column),
        );
    assert(steps.values().ty(left.value) == u.p.gives[g].array.ty && u.p.gives[g].into
        == ResultPlace::InPlace(t as int)) by {
        reveal(is_left);
    }
    lemma_block_back(u, steps.values(), g, (left.chip as int, left.value), (t as int, v), wide, b);
}

/// Whether each block is named whole or was there.
#[allow(clippy::ptr_arg, reason = "the statement reads the lists")]
fn all_kept(
    module: &Module,
    steps: &Steps<'_>,
    left: &Left<'_>,
    all: &Vec<Block>,
    names: &Vec<Named>,
    wide: u64,
) -> (r: bool)
    requires
        steps.right() && steps.it() == *module,
    ensures
        r ==> forall|n: int|
            0 <= n < all@.len() ==> has_whole(names@, #[trigger] all@[n]) || is_old(
                *module,
                *left,
                wide as int,
                all@[n],
            ),
{
    let mut n = 0;
    while n < all.len()
        invariant
            n <= all.len() && steps.right() && steps.it() == *module,
            forall|k: int|
                0 <= k < n ==> has_whole(names@, #[trigger] all@[k]) || is_old(
                    *module,
                    *left,
                    wide as int,
                    all@[k],
                ),
        decreases all.len() - n,
    {
        if !all_named(&all[n], names) && !was_there(module, steps, left, &all[n], wide) {
            return false;
        }
        n += 1;
    }
    true
}

/// The result as rows of `wide` numbers, each block of it held against the write views.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
fn check_as_rows(
    (module, steps): (&Module, &Steps<'_>),
    writes: &Vec<ViewWire>,
    left: &Left<'_>,
    wide: u64,
) -> (r: Result<(), No>)
    requires
        steps.right() && steps.it() == *module,
    ensures
        r is Ok ==> forall|u: UnitBytes, g: int|
            u.p == module.program() && u.k.events[0].writes == read_views(writes@)
                && #[trigger] is_left(*module, steps.kept_types(), launch_of(u.k), g, *left)
                ==> #[trigger] result_rests(u, g),
{
    if wide == 0 {
        return Err("rows of no numbers");
    }
    let at = Lies { buffer: left.buffer, first: left.first, element: left.array.element };
    let names = named(writes, at, elements(left.array), wide);
    let all = blocks(steps, left.value, wide)?;
    if !all_kept(module, steps, left, &all, &names, wide) {
        return Err("a part of a result that is neither named by the event nor what was there");
    }
    proof {
        let f = steps.values();
        assert forall|u: UnitBytes, g: int|
            u.p == module.program() && u.k.events[0].writes == read_views(writes@)
                && #[trigger] is_left(
                *module,
                steps.kept_types(),
                launch_of(u.k),
                g,
                *left,
            ) implies #[trigger] result_rests(u, g) by {
            lemma_left_given(*module, steps.kept_types(), launch_of(u.k), g, *left);
            assert(lies_at(u, g, at) && f.ty(left.value).shape == u.p.gives[g].array.ty.shape) by {
                reveal(lies_at);
                reveal(is_left);
            }
            assert forall|x: int| #[trigger] u.has_element(g, x) implies exists|n: int|
                0 <= n < all@.len() && #[trigger] all@[n].has(x / wide as int, x % wide as int) by {
                let n = lemma_in_a_block(f, left.value, wide as int, all@, x);
                assert(all@[n].has(x / wide as int, x % wide as int));
            }
            assert forall|n: int| 0 <= n < all@.len() implies has_whole(names@, #[trigger] all@[n])
                || comes_back_whole(u, g, wide as int, all@[n]) by {
                if !has_whole(names@, all@[n]) {
                    assert(is_block(f, left.value, wide as int, all@[n])) by {
                        reveal(made_of);
                        reveal(are_blocks);
                    }
                    lemma_old_back(u, *module, steps, (g, *left), wide as int, all@[n]);
                }
            }
            lemma_result_rests(u, g, wide as int, all@, names@);
        }
    }
    Ok(())
}

/// The numbers of a row by a write view into the result, where it has rows there.
fn width_by(w: &ViewWire, left: &Left<'_>) -> Result<u64, No> {
    if w.cells.len() != 1 || w.cells[0].buffer.0 != left.buffer.0 || w.bounds.is_empty() {
        return Err("a result that no write view names");
    }
    let starts = Starts { array: left.first, table: 0 };
    let at = stored(w, &w.bounds[0], elements(left.array), starts)?;
    Ok(at.width)
}

/// **Whether everything of result `left`, an array of rows, that the event does not name comes back
/// as it was**, read as rows of the width that one of the write views has.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
pub(crate) fn check_columns(
    of: (&Module, &Steps<'_>),
    writes: &Vec<ViewWire>,
    left: &Left<'_>,
) -> (r: Result<(), No>)
    requires
        of.1.right() && of.1.it() == *of.0,
    ensures
        r is Ok ==> forall|u: UnitBytes, g: int|
            u.p == of.0.program() && u.k.events[0].writes == read_views(writes@)
                && #[trigger] is_left(*of.0, of.1.kept_types(), launch_of(u.k), g, *left)
                ==> #[trigger] result_rests(u, g),
{
    let none = "a result that no write view names";
    let mut why = none;
    let mut n = 0;
    while n < writes.len()
        invariant
            n <= writes.len() && of.1.right() && of.1.it() == *of.0,
        decreases writes.len() - n,
    {
        let own = writes[n].cells.len() == 1 && writes[n].cells[0].buffer.0 == left.buffer.0;
        if own {
            match width_by(&writes[n], left) {
                Err(no) => why = no,
                Ok(wide) => match check_as_rows(of, writes, left, wide) {
                    Ok(()) => return Ok(()),
                    Err(no) => why = no,
                },
            }
        }
        n += 1;
    }
    Err(why)
}

} // verus!
