//! **The value that the text makes for some items alone is gathered from the node** (`check_some`):
//! row `k` is the node's row for the item that entry `k` of the list names.
//!
//! It goes along the walk's list, since a value may be made of an earlier one. Of each the note
//! says that it is the operator of its operands, for so many rows as the list has entries. What is
//! asked beside it is where these operands come from: rows that the text takes out of a value with
//! a row for each item, by the same list; an array that is one for all; or an earlier value of the
//! list, which goes by the same list too.
use super::super::asked::No;
#[cfg(verus_keep_ghost)]
use super::super::blocks::{has_types, lemma_has_types};
use super::super::nodes::same_operator;
use super::super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::super::note::{all_hold, ModuleValues};
use super::super::origin::Steps;
use super::joined::check_joined_one;
use super::of_lines::check_read_one;
use super::*;
use crate::builder::{finished::NotedModule, same_element, same_shape};
use crate::emit::OperatorInput;
use crate::ir::Operation;
#[cfg(verus_keep_ghost)]
use crate::meaning::{ops, result, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::for_some::*;

verus! {

/// **Value `n` of the walk's list is what it says**: it stands behind those that it is made of, has
/// the length that names it, and is gathered from the node by its list.
#[verifier::opaque]
pub(crate) open spec fn some_right(some: Seq<ForSome>, f: ModuleValues, n: int) -> bool {
    let s = some[n];
    &&& goes_back(some, n) && may_be_for_some(s.of) && 0 < s.long
    &&& has_length(s.of, attr_words(s.words@), s.long as nat)
    &&& f.has(s.value) && f.has(s.which) && f.ty(s.which).shape.len() == 1
    &&& gathered(
        (f.m)(s.value),
        full_of(some, f, n),
        (f.m)(s.which),
        (f.ty(s.which).shape[0] as int, s.items as int),
    )
}

/// Whether `taken` are the rows of `all` that the list names: a line of the text takes them.
fn check_taken(steps: &Steps<'_>, (all, taken): (Val, Val), which: Val, items: u64) -> (r: Result<
    (),
    No,
>)
    requires
        steps.right(),
    ensures
        r is Ok ==> {
            let f = steps.values();
            &&& f.has(which) && f.ty(which).shape.len() == 1
            &&& gathered(
                (f.m)(taken),
                (f.m)(all),
                (f.m)(which),
                (f.ty(which).shape[0] as int, items as int),
            )
        },
{
    let other = "rows that no line of the text takes by the list";
    let Some((op, from)) = steps.maker(taken) else {
        return Err(other);
    };
    if !matches!(op, Operation::TakeRows) || from.len() != 2 || from[0].0 != all.0 || from[1].0
        != which.0 {
        return Err(other);
    }
    let (Some(a), Some(t), Some(w)) = (steps.ty(all), steps.ty(taken), steps.ty(which)) else {
        return Err("a value that the module has not");
    };
    if a.shape.len() != 2 || t.shape.len() != 2 || w.shape.len() != 1 {
        return Err("rows, or a list, of another shape");
    }
    if w.shape[0] != t.shape[0] || a.shape[1] != t.shape[1] || items > a.shape[0] || !same_element(
        a.element,
        t.element,
    ) {
        return Err("rows of another length than those that they are taken from");
    }
    proof {
        let f = steps.values();
        let (from_ty, to, list) = (f.ty(all), f.ty(taken), f.ty(which));
        lemma_has_types(steps);
        assert(typed_as((f.m)(all), from_ty) && typed_as((f.m)(which), list)) by {
            reveal(has_types);
            reveal(typed_as);
        }
        let of = (list.shape[0] as int, items as int);
        assert(list.shape =~= seq![to.shape[0]]);
        lemma_taken_gathered((f.m)(all), (f.m)(which), (from_ty, to, list), of);
        let made = |v: RunStart| ops::take_rows(v, (f.m)(all)(v), (f.m)(which)(v), to);
        assert((f.m)(taken) =~= made) by {
            reveal(result);
            assert(from@[0] == all && from@[1] == which);
        }
    }
    Ok(())
}

/// Whether operand `x` of value `n` of the list has in the note what it has to have: its rows by
/// the list.
fn check_some_operand(
    steps: &Steps<'_>,
    some: &[ForSome],
    n: usize,
    (x, given): (SomeOperand, OperatorInput),
) -> (r: Result<(), No>)
    requires
        steps.right() && n < some@.len(),
        forall|j: int| 0 <= j < n ==> #[trigger] some_right(some@, steps.values(), j),
        steps.values().has(some@[n as int].which) && steps.values().ty(
            some@[n as int].which,
        ).shape.len() == 1,
    ensures
        r is Ok ==> {
            let (f, s) = (steps.values(), some@[n as int]);
            &&& x matches SomeOperand::Same(j) ==> j < n
            &&& operand_gathered(
                f.operand(given),
                operand_full(some@, f, x),
                (f.m)(s.which),
                (f.ty(s.which).shape[0] as int, s.items as int),
            )
        },
{
    let s = &some[n];
    let ghost f = steps.values();
    let ghost of = (f.ty(s.which).shape[0] as int, s.items as int);
    match (x, given) {
        (SomeOperand::Taken(all), OperatorInput::Rows(taken)) => {
            check_taken(steps, (all, taken), s.which, s.items)?;
            proof {
                lemma_rows_gathered((f.m)(taken), (f.m)(all), (f.m)(s.which), of);
            }
            Ok(())
        },
        (SomeOperand::Flat(v), OperatorInput::Flat(own)) => {
            if v.0 != own.0 {
                return Err("another array than the note's");
            }
            proof {
                lemma_flat_gathered((f.m)(v), (f.m)(s.which), of);
            }
            Ok(())
        },
        (SomeOperand::Same(j), OperatorInput::Rows(own)) => {
            if j >= n {
                return Err("a value that is made of a later one");
            }
            let t = &some[j];
            if t.value.0 != own.0 || t.which.0 != s.which.0 || t.items != s.items {
                return Err("rows that go by another list");
            }
            proof {
                assert(some_right(some@, f, j as int));
                reveal(some_right);
                lemma_rows_gathered((f.m)(own), full_of(some@, f, j as int), (f.m)(s.which), of);
            }
            Ok(())
        },
        _ => Err("an operand of another kind than the note's"),
    }
}

/// The value is gathered, if each of its operands is.
proof fn lemma_some_right(
    some: Seq<ForSome>,
    f: ModuleValues,
    n: int,
    xs: Seq<OperandMeaning>,
    rows: int,
)
    requires
        0 <= n < some.len() && goes_back(some, n) && may_be_for_some(some[n].of),
        joins_of(some[n]) is None,
        0 < some[n].long && has_length(some[n].of, attr_words(some[n].words@), some[n].long as nat),
        some[n].of.lowers(attr_words(some[n].words@), rows, xs, (f.m)(some[n].value)),
        all_gathered(xs, all_full(some, f, n), (f.m)(some[n].which), (rows, some[n].items as int)),
    ensures
        gathered(
            (f.m)(some[n].value),
            full_of(some, f, n),
            (f.m)(some[n].which),
            (rows, some[n].items as int),
        ),
{
    let (s, all) = (some[n], all_full(some, f, n));
    let (w, long) = (attr_words(s.words@), s.long as nat);
    let (v, list, of) = ((f.m)(s.value), (f.m)(s.which), (rows, s.items));
    lemma_full_is(some, f, n);
    match s.of {
        ProvedOperator::Concat => lemma_made_for_some::<Concat>(w, (xs, all), list, of, long, v),
        ProvedOperator::RmsNorm => lemma_made_for_some::<RmsNorm>(w, (xs, all), list, of, long, v),
        ProvedOperator::Slice => lemma_made_for_some::<Slice>(w, (xs, all), list, of, long, v),
        ProvedOperator::BlockEntry => lemma_made_for_some::<ShapedOp<BlockEntry>>(
            w,
            (xs, all),
            list,
            of,
            long,
            v,
        ),
        ProvedOperator::RotatePairs => {
            lemma_made_for_some::<RotatePairs>(w, (xs, all), list, of, long, v)
        },
        ProvedOperator::MxCodes => {
            lemma_rounded_for_some::<PartOp<MxCodes>>(w, (xs, all), list, of, long, v)
        },
        ProvedOperator::MxScales => {
            lemma_rounded_for_some::<PartOp<MxScales>>(w, (xs, all), list, of, long, v)
        },
        _ => {},
    }
}

/// Whether value `n` of the walk's list is what it says, if those before it are.
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
fn check_one(f: &NotedModule, steps: &Steps<'_>, some: &[ForSome], n: usize) -> (r: Result<(), No>)
    requires
        steps.right() && steps.it() == f.it() && steps.values() == f.values(),
        n < some@.len(),
        forall|j: int| 0 <= j < n ==> #[trigger] some_right(some@, f.values(), j),
    ensures
        r is Ok ==> some_right(some@, f.values(), n as int),
{
    let s = &some[n];
    let notes = f.notes();
    if s.note >= notes.len() {
        return Err("a value for some items without a note");
    }
    if let LoweringNote::Joined { .. } = &notes[s.note] {
        proof {
            assert(notes@[s.note as int].holds(f.values())) by {
                reveal(all_hold);
            }
        }
        return check_joined_one(steps, some, n, &notes[s.note]);
    }
    if joined_of(s).is_some() {
        return Err("a join for some items whose note is not over all chips' parts");
    }
    if let LoweringNote::OfLines(own) = &notes[s.note] {
        let listed = match steps.ty(s.which) {
            Some(t) if t.shape.len() == 1 => Some(t.shape[0]),
            _ => None,
        };
        proof {
            let g = f.values();
            assert(notes@[s.note as int].holds(g)) by {
                reveal(all_hold);
            }
            assert(own.holds(g)) by {
                reveal(LoweringNote::holds);
            }
            if let Some(k) = listed {
                assert(g.ty(s.which).shape =~= seq![k]);
            }
        }
        return check_read_one(Ghost(f.values()), some, n, (own, listed));
    }
    let LoweringNote::Made { of, words, rows, operands, value, .. } = &notes[s.note] else {
        return Err("a value for some items whose note is no operator's");
    };
    if value.0 != s.value.0 || !same_operator(*of, s.of) || !same_shape(words, &s.words) {
        return Err("a note of another value, or of another operator");
    }
    match long_of(s.of, &s.words) {
        Some(long) if long == s.long => {},
        _ => {
            return Err("a value for some items of another length, or of an operator that has none");
        },
    }
    let (Some(list), Some(_)) = (steps.ty(s.which), steps.ty(s.value)) else {
        return Err("a value that the module has not");
    };
    if list.shape.len() != 1 || list.shape[0] != *rows {
        return Err("a list with another number of entries than the value has rows");
    }
    if operands.len() != s.operands.len() {
        return Err("another number of operands than the note has");
    }
    let ghost g = f.values();
    let ghost xs = operands@.map_values(|x: OperatorInput| g.operand(x));
    let ghost all = all_full(some@, g, n as int);
    let ghost at = (*rows as int, s.items as int);
    let mut a: usize = 0;
    while a < operands.len()
        invariant
            steps.right() && steps.values() == f.values() && g == f.values(),
            n < some@.len() && *s == some@[n as int] && operands@.len() == s.operands@.len(),
            forall|j: int| 0 <= j < n ==> #[trigger] some_right(some@, g, j),
            g.has(s.which) && g.ty(s.which).shape.len() == 1 && g.ty(s.which).shape[0] == *rows,
            xs == operands@.map_values(|x: OperatorInput| g.operand(x)),
            all == all_full(some@, g, n as int) && at == (*rows as int, s.items as int),
            a <= operands@.len(),
            forall|k: int|
                0 <= k < a ==> (#[trigger] s.operands@[k] matches SomeOperand::Same(j) ==> j < n),
            forall|k: int|
                0 <= k < a ==> operand_gathered(#[trigger] xs[k], all[k], (g.m)(s.which), at),
        decreases operands@.len() - a,
    {
        check_some_operand(steps, some, n, (s.operands[a], operands[a]))?;
        assert(xs[a as int] == g.operand(operands@[a as int]));
        assert(all[a as int] == operand_full(some@, g, s.operands@[a as int]));
        a += 1;
    }
    proof {
        assert(all_gathered(xs, all, (g.m)(s.which), at)) by {
            reveal(all_gathered);
        }
        assert(notes@[s.note as int].holds(g)) by {
            reveal(all_hold);
        }
        assert(s.of.lowers(attr_words(s.words@), *rows as int, xs, (g.m)(s.value))) by {
            reveal(LoweringNote::holds);
        }
        lemma_some_right(some@, g, n as int, xs, *rows as int);
        reveal(some_right);
    }
    Ok(())
}

/// **Whether every value of the walk's list is what it says**, and else the first that is not, and
/// why.
pub(crate) fn check_some(f: &NotedModule, steps: &Steps<'_>, some: &[ForSome]) -> (r: Result<
    (),
    (usize, No),
>)
    requires
        steps.right() && steps.it() == f.it() && steps.values() == f.values(),
    ensures
        r is Ok ==> forall|n: int|
            0 <= n < some@.len() ==> #[trigger] some_right(some@, f.values(), n),
{
    let mut n: usize = 0;
    while n < some.len()
        invariant
            steps.right() && steps.it() == f.it() && steps.values() == f.values(),
            n <= some@.len(),
            forall|j: int| 0 <= j < n ==> #[trigger] some_right(some@, f.values(), j),
        decreases some@.len() - n,
    {
        if let Err(no) = check_one(f, steps, some, n) {
            return Err((n, no));
        }
        n += 1;
    }
    Ok(())
}

} // verus!
