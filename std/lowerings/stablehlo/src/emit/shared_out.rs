//! **Rows that the chips share out.** What every chip has alike each can go on with for all rows,
//! or for its own run of them; a gather then gives all rows to every chip. An operator behind
//! another one goes on with the chip's own rows, and so the gather between them is read by nobody:
//! it says what the value of the contract's node is, and a compiler takes it out.
//!
//! Each function gives a value both ways (`Shared`): with all rows, and as the chip's own ones. A
//! note says of both that they are one value ([`LoweringNote::OwnRows`]), and the functions take no
//! pair of which none does.
#![cfg_attr(
    not(test),
    allow(dead_code, reason = "no plan shares its rows out yet")
)]
use super::dense::{by_its_operator, exact_enough, format, in_format, own_rows};
use super::experts::{choice::choice, routed::routed_choice};
use super::{NormInput, OperatorInput};
#[cfg(verus_keep_ghost)]
use super::meanings;
use crate::builder::ModuleBuilder;
#[cfg(verus_keep_ghost)]
use crate::builder::lengths_left;
use crate::checked::{nodes::is_rounding, note::LoweringNote};
#[cfg(verus_keep_ghost)]
use crate::checked::{
    note::{is_own_rows, is_rows, lemma_own_rows_kept, ModuleValues},
    shared_out::lemma_shares_out,
};
use crate::ir::{Fold, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
use crate::layout::Cut;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, HloMeaning};
use crate::proofs::operators::ProvedOperator;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    experts::{by_score::*, choice::*, places::lemma_middle_of_three, shared_choice::*},
    own_sums::{lemma_own_sums, OwnSizes, OwnSums},
    rows::*,
    shared_out::*,
    shared_rows::exchanged,
};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_dense::{experts::choice::ExpertChoice, routed::RoutedChoice};
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

#[cfg(test)]
mod tests;

verus! {

/// A value with a row an item, of which each chip has its own run of the rows in hand.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shared {
    /// All rows, on every chip.
    pub all: Val,
    /// The chip's own: of `rows / chips` a chip, those behind the chips before it.
    pub own: Val,
    /// The number of the note that says that both are one value. Another number is no harm: the
    /// functions look at the note (`is_said`).
    pub said: usize,
}

/// An operand of an operator by shared-out rows.
#[derive(Clone, Copy, Debug)]
pub(crate) enum SharedInput {
    /// A row an item.
    Rows(Shared),
    /// One for all items, as a weight.
    Flat(Val),
}

fn refuse<T>(why: &'static str) -> (r: Result<T, EmitError>)
    ensures
        r is Err,
{
    Err(EmitError::Shape { at: "shared-out rows", why })
}

/// How many chips there are, and how many rows each has for itself.
fn runs(b: &ModuleBuilder, rows: u64) -> (r: Result<(u64, u64), EmitError>)
    ensures
        r matches Ok(of) ==> {
            &&& of.0 == b.on() && 0 < of.0 <= i32::MAX
            &&& rows as int % of.0 as int == 0 && of.1 == rows as int / of.0 as int
            &&& rows == of.0 * of.1 && rows == of.1 * of.0
        },
{
    let chips = b.chips();
    if chips == 0 || chips > i32::MAX as u64 || !rows.is_multiple_of(chips) {
        return refuse(
            "rows that the chips do not divide, so that a second chip would make one again",
        );
    }
    proof {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(rows as int, chips as int);
        vstd::arithmetic::mul::lemma_mul_is_commutative(chips as int, rows as int / chips as int);
    }
    Ok((chips, rows / chips))
}

/// A note of the builder says that `x` is one value of `rows` rows both ways.
fn is_said(b: &ModuleBuilder, x: Shared, rows: u64) -> (r: bool)
    ensures
        r ==> is_own_rows(b.values(), rows, x.all, x.own),
{
    b.has_right_books();
    match b.note_at(x.said) {
        Some(LoweringNote::OwnRows { rows: n, all, own }) => {
            let same = *n == rows && all.0 == x.all.0 && own.0 == x.own.0;
            proof {
                if same {
                    b.lemma_noted(x.said as int);
                    reveal(LoweringNote::holds);
                    assert(*all == x.all && *own == x.own);
                }
            }
            same
        },
        _ => false,
    }
}

/// The note that `all` and `own` are one value of `rows` rows.
fn tell(b: &mut ModuleBuilder, rows: u64, (all, own): (Val, Val)) -> (r: Shared)
    requires
        is_own_rows(old(b).values(), rows, all, own),
    ensures
        final(b).grows(*old(b)),
        r.all == all && r.own == own,
{
    let said = b.notes_made();
    proof {
        reveal(LoweringNote::holds);
    }
    b.note(LoweringNote::OwnRows { rows, all, own });
    Shared { all, own, said }
}

/// A note of a made value is as true with the wish as without.
proof fn lemma_made_asked(n: LoweringNote, m: LoweringNote, f: ModuleValues)
    requires
        n is Made && m is Made && n.holds(f),
        m->Made_of == n->Made_of && m->Made_words@ == n->Made_words@ && m->Made_rows
            == n->Made_rows,
        m->Made_operands@ == n->Made_operands@ && m->Made_value == n->Made_value,
    ensures
        m.holds(f),
{
    reveal(LoweringNote::holds);
}

/// And so is that of a look-up in a table of words.
proof fn lemma_words_asked(n: LoweringNote, m: LoweringNote, f: ModuleValues)
    requires
        n is LookedUpInWords && m is LookedUpInWords && n.holds(f),
        m->LookedUpInWords_places == n->LookedUpInWords_places,
        m->LookedUpInWords_entries == n->LookedUpInWords_entries,
        m->LookedUpInWords_width == n->LookedUpInWords_width,
        m->LookedUpInWords_rows == n->LookedUpInWords_rows,
        m->LookedUpInWords_numbers == n->LookedUpInWords_numbers,
        m->LookedUpInWords_table == n->LookedUpInWords_table,
        m->LookedUpInWords_value == n->LookedUpInWords_value,
    ensures
        m.holds(f),
{
    reveal(LoweringNote::holds);
}

/// **Asks the check to show that every chip has `value` alike**, which each made for itself: the
/// note of the lowering that made it, behind the first `before`, once more and with that wish. It
/// is no promise: the check takes the node then only where each operand is alike on all chips. A
/// value with a note of another kind stays as it is.
pub(crate) fn ask_alike(b: &mut ModuleBuilder, value: Val, before: usize)
    ensures
        final(b).grows(*old(b)),
{
    broadcast use ModuleBuilder::lemma_keeps_itself;

    b.has_right_books();
    let Some(n) = b.note_of(value, before) else {
        return;
    };
    let again = match b.note_at(n) {
        Some(LoweringNote::Made { of, words, rows, operands, value, .. }) => LoweringNote::Made {
            of: *of,
            words: slice_to_vec(words.as_slice()),
            rows: *rows,
            operands: slice_to_vec(operands.as_slice()),
            alike: true,
            value: *value,
        },
        Some(
            LoweringNote::LookedUpInWords {
                places,
                entries,
                width,
                rows,
                numbers,
                table,
                value,
                ..
            },
        ) => LoweringNote::LookedUpInWords {
            places: *places,
            entries: *entries,
            width: *width,
            rows: *rows,
            numbers: *numbers,
            table: *table,
            alike: true,
            value: *value,
        },
        _ => return,
    };
    proof {
        let was = b.noted()[n as int];
        b.lemma_noted(n as int);
        if was is Made {
            lemma_made_asked(was, again, b.values());
        } else {
            lemma_words_asked(was, again, b.values());
        }
    }
    b.note(again);
}

/// `own` of every chip, one chip's behind the other's, on all: `size` are the chips and the rows of
/// them all.
fn gathered(b: &mut ModuleBuilder, own: Val, size: (u64, u64)) -> (r: Result<Shared, EmitError>)
    requires
        0 < size.0 && size.0 == old(b).on() && size.1 as int % size.0 as int == 0,
        is_rows(old(b).type_of(own), (size.1 as int / size.0 as int) as u64),
    ensures
        final(b).grows(*old(b)),
        r matches Ok(s) ==> {
            let of = old(b).type_of(own);
            let to = Ty { element: of.element, shape: seq![size.1, of.shape[1]] };
            &&& old(b).has(own) && s.own == own
            &&& final(b).has_as(s.all, to, one_behind_another(old(b).m(own), to, size.0))
            &&& gathers(final(b).m(s.all), old(b).m(own), (size.0 as int, size.1 as int))
        },
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    let ghost was = *b;
    let (chips, rows) = size;
    let all = b.all_gather(own, Cut { axis: 0, parts: chips })?;
    proof {
        let of = was.type_of(own);
        let to = Ty { element: of.element, shape: seq![rows, of.shape[1]] };
        let all_of = (chips as int, rows as int);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(rows as int, chips as int);
        vstd::arithmetic::mul::lemma_mul_is_commutative(chips as int, of.shape[0] as int);
        vstd::arithmetic::mul::lemma_mul_basics(of.shape[0] as int);
        assert(of.shape.update(0, rows) =~= to.shape);
        if chips == 1 {
            assert(of.shape =~= to.shape);
        }
        was.lemma_typed_as(own);
        lemma_gathers(was.m(own), of, to, chips);
        lemma_has_its_rows_of(b.m(all), was.m(own), all_of);
        assert(is_own_rows(b.values(), rows, all, own)) by {
            reveal(is_own_rows);
            assert(of.shape =~= seq![of.shape[0], of.shape[1]]);
        }
    }
    Ok(tell(b, rows, (all, own)))
}

/// The chip's own rows of a value that every chip has whole, `[rows, n]`.
///
/// # Errors
/// Another shape, or rows that the chips do not divide.
pub(crate) fn own_rows_of(b: &mut ModuleBuilder, all: Val, rows: u64) -> (r: Result<
    Shared,
    EmitError,
>)
    ensures
        final(b).grows(*old(b)),
        r matches Ok(s) ==> s.all == all && is_own_rows(final(b).values(), rows, s.all, s.own),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    let ghost was = *b;
    let (chips, each) = runs(b, rows)?;
    let own = own_rows(b, all, (rows, chips, each))?;
    proof {
        was.lemma_typed_as(all);
        lemma_own_rows(was.m(all), was.type_of(all), (chips, each));
        assert(is_own_rows(b.values(), rows, all, own)) by {
            reveal(is_own_rows);
        }
    }
    let ghost laid = *b;
    let s = tell(b, rows, (all, own));
    proof {
        b.lemma_values_kept(laid);
        lemma_own_rows_kept((rows, all, own), b.values(), laid.values());
    }
    Ok(s)
}

/// `y` is what a chip takes of `x` for its own rows: these rows of it, or all of what is one for
/// all items.
spec fn is_share(b: ModuleValues, rows: u64, y: OperatorInput, x: OperatorInput) -> bool {
    match (y, x) {
        (OperatorInput::Rows(own), OperatorInput::Rows(all)) => is_own_rows(b, rows, all, own),
        (OperatorInput::Flat(own), OperatorInput::Flat(all)) => own == all && b.has(all),
        _ => false,
    }
}

/// The operands both ways: first what the chip takes for its own rows, then with all rows.
fn both_ways(b: &ModuleBuilder, rows: u64, inputs: &[SharedInput]) -> (r: Result<
    (Vec<OperatorInput>, Vec<OperatorInput>),
    EmitError,
>)
    ensures
        r matches Ok((ys, xs)) ==> ys@.len() == xs@.len() && forall|a: int|
            0 <= a < xs@.len() ==> is_share(b.values(), rows, #[trigger] ys@[a], xs@[a]),
{
    let mut ys: Vec<OperatorInput> = Vec::new();
    let mut xs: Vec<OperatorInput> = Vec::new();
    let mut a: usize = 0;
    while a < inputs.len()
        invariant
            a <= inputs@.len() && ys@.len() == a && xs@.len() == a,
            forall|k: int| 0 <= k < a ==> is_share(b.values(), rows, #[trigger] ys@[k], xs@[k]),
        decreases inputs@.len() - a,
    {
        let (y, x) = match inputs[a] {
            SharedInput::Rows(s) => {
                if !is_said(b, s, rows) {
                    return refuse("an operand of which no note says that it is one both ways");
                }
                (OperatorInput::Rows(s.own), OperatorInput::Rows(s.all))
            },
            SharedInput::Flat(v) => {
                if !b.knows(v) {
                    return refuse("the module has no such value");
                }
                (OperatorInput::Flat(v), OperatorInput::Flat(v))
            },
        };
        ys.push(y);
        xs.push(x);
        a += 1;
    }
    Ok((ys, xs))
}

/// What the operands both ways are to a lowering of a chip's own rows, and to the note of all.
proof fn lemma_both_ways(
    (now, was): (ModuleBuilder, ModuleBuilder),
    rows: u64,
    (ys, xs): (Seq<OperatorInput>, Seq<OperatorInput>),
)
    requires
        now.keeps(was) && now.on() == was.on() && ys.len() == xs.len(),
        forall|a: int| 0 <= a < xs.len() ==> is_share(was.values(), rows, #[trigger] ys[a], xs[a]),
    ensures
        forall|a: int| 0 <= a < xs.len() ==> now.values().has((#[trigger] xs[a]).val()),
        ({
            let each = xs.map_values(|x: OperatorInput| now.values().operand(x));
            forall|a: int|
                0 <= a < xs.len() ==> has_its_rows_of(
                    #[trigger] meanings(was, ys)[a],
                    each[a],
                    (was.on() as int, rows as int),
                )
        }),
{
    reveal(is_own_rows);
    let each = xs.map_values(|x: OperatorInput| now.values().operand(x));
    assert forall|a: int| 0 <= a < xs.len() implies now.values().has((#[trigger] xs[a]).val())
        && now.m(xs[a].val()) == was.m(xs[a].val()) by {
        assert(is_share(was.values(), rows, ys[a], xs[a]));
        assert(was.has(xs[a].val()));
        now.lemma_keeps(was, xs[a].val());
    }
    assert forall|a: int| 0 <= a < xs.len() implies has_its_rows_of(
        #[trigger] meanings(was, ys)[a],
        each[a],
        (was.on() as int, rows as int),
    ) by {
        assert(is_share(was.values(), rows, ys[a], xs[a]));
        assert(now.values().has(xs[a].val()));
        if let OperatorInput::Flat(v) = xs[a] {
            lemma_flat_has_its_rows(was.m(v), (was.on() as int, rows as int));
        }
    }
}

/// **Operator `of` of these operands: each chip for its own rows, and a gather of them**, with its
/// note.
///
/// # Errors
/// Those of the operator, rows that the chips do not divide, or an operand that is not said to be
/// one value both ways.
pub(crate) fn operator(
    b: &mut ModuleBuilder,
    of: ProvedOperator,
    words: &[u64],
    rows: u64,
    inputs: &[SharedInput],
) -> (r: Result<Shared, EmitError>)
    ensures
        final(b).grows(*old(b)),
        r matches Ok(s) ==> final(b).has(s.all) && final(b).has(s.own),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    let (chips, each) = runs(b, rows)?;
    if is_rounding(of) {
        return refuse("an operator that rounds a row, which has a way of its own");
    }
    let (ys, xs) = both_ways(b, rows, inputs)?;
    let ghost was = *b;
    let own = by_its_operator(b, NormInput::AsStored, of, words, each, ys.as_slice())?;
    let ghost m_own = b.m(own);
    let s = gathered(b, own, (chips, rows))?;
    let note = LoweringNote::SharedOut {
        of,
        words: slice_to_vec(words),
        rows,
        operands: xs,
        value: s.all,
    };
    proof {
        lemma_both_ways((*b, was), rows, (ys@, xs@));
        lemma_shares_out(
            of,
            attr_words(words@),
            (chips as int, rows as int),
            (xs@.map_values(|x: OperatorInput| b.values().operand(x)), meanings(was, ys@)),
            (b.m(s.all), m_own),
        );
        reveal(LoweringNote::holds);
    }
    b.note(note);
    Ok(s)
}

/// The chip's own rows of all chips' parts, a line for each part: one exchange. `same` are the
/// parts, `[rows, n]`; the sizes are all rows, the chips, the rows of each and `n`.
fn lines_of_parts(
    b: &mut ModuleBuilder,
    same: Val,
    (rows, chips, each, n): (u64, u64, u64, u64),
) -> (r: Result<Val, EmitError>)
    requires
        0 < chips && chips == old(b).on() && rows == chips * each && rows == each * chips,
        rows as int / chips as int == each,
        old(b).type_of(same).shape == seq![rows, n],
    ensures
        final(b).grows(*old(b)),
        r matches Ok(v) ==> {
            let (size, e) = (OwnSizes { chips, each, n }, old(b).type_of(same).element);
            let beside = exchanged(old(b).m(same), size.beside(e), chips);
            &&& old(b).has(same) && chips * n <= u64::MAX
            &&& typed_as(beside, size.beside(e))
            &&& final(b).has_as(v, size.lines(e), means::reshape(beside, size.lines(e)))
        },
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    let ghost size = OwnSizes { chips, each, n };
    let ghost e = b.type_of(same).element;
    let beside = b.all_to_all(same, Cut { axis: 1, parts: chips }, 0)?;
    proof {
        vstd::arithmetic::mul::lemma_mul_is_commutative(chips as int, n as int);
        vstd::arithmetic::mul::lemma_mul_basics(n as int);
        vstd::arithmetic::mul::lemma_mul_basics(each as int);
        assert(seq![rows, n].update(0, each).update(1, (n * chips) as u64) =~= size.beside(
            e,
        ).shape);
        if chips == 1 {
            assert(seq![rows, n] =~= size.beside(e).shape);
        }
        assert(b.type_of(beside) == size.beside(e));
        b.lemma_typed_as(beside);
        assert([each, chips, n]@ =~= size.lines(e).shape);
        assert(size.beside(e).shape.len() != size.lines(e).shape.len());
    }
    b.reshape(beside, &[each, chips, n])
}

/// The values of a sum by owners, up to the chip's own sums.
spec fn sums_of(
    (x, same): (HloMeaning, HloMeaning),
    m: (HloMeaning, HloMeaning, HloMeaning, HloMeaning),
    own: HloMeaning,
    all: HloMeaning,
) -> OwnSums {
    OwnSums { x, same, beside: m.0, apart: m.1, wide: m.2, added: m.3, own, all }
}

/// **The sum of all chips' parts, each row by its owner**: `part` is `[rows, n]` on each chip, and
/// the words are those of `coral/add` over the chips: `n`, how many parts, the sum's format. In one
/// exchange each chip gets its own rows of every part, side by side in the chips' order, and adds
/// them. So no chip has a row of the whole sum but its own.
///
/// **The parts cross in the format of the sum, become f32 at home, are added there by one
/// `reduce` in the compiler's order, and are rounded once behind it.** That order is allowed for
/// one reason: ONE chip makes the row, the row's owner, and all have it from there by the gather,
/// so no two chips can have two roundings of it. Where a value is made by all chips, each for
/// itself, this function must not stand; it refuses rows that the chips do not divide, for a second
/// chip would make one again.
///
/// # Errors
/// Another shape or other words, or rows that the chips do not divide.
pub(crate) fn sum(b: &mut ModuleBuilder, words: &[u64], rows: u64, part: Val) -> (r: Result<
    Shared,
    EmitError,
>)
    ensures
        final(b).grows(*old(b)),
        r matches Ok(s) ==> final(b).has(s.all) && final(b).has(s.own),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    let (chips, each) = runs(b, rows)?;
    if words.len() != 3 || words[1] != chips {
        return refuse("a sum of another number of parts than there are chips");
    }
    let n = words[0];
    let stored = format("shared-out rows", words[2])?;
    if !b.knows(part) || b.shape(part).len() != 2 || b.shape(part)[0] != rows || b.shape(part)[1]
        != n {
        return refuse("parts of another shape than the sum's words say");
    }
    let ghost was = *b;
    let ghost size = OwnSizes { chips, each, n };
    let same = in_format(b, part, stored)?;
    let ghost m_same = b.m(same);
    proof {
        b.lemma_typed_as(same);
    }
    proof {
        assert(b.type_of(same).shape =~= seq![rows, n]);
    }
    let apart = lines_of_parts(b, same, (rows, chips, each, n))?;
    let ghost m_apart = b.m(apart);
    let wide = exact_enough(b, apart)?;
    let ghost m_wide = b.m(wide);
    proof {
        b.lemma_typed_as(wide);
    }
    let added = b.reduce(Fold::Add, wide, &[1])?;
    let ghost m_added = b.m(added);
    proof {
        b.lemma_typed_as(added);
        lemma_middle_of_three(0, 0, 0);
        assert([1usize]@ =~= seq![1usize]);
        assert(lengths_left(size.lines(Element::F32).shape, seq![1usize]) =~= seq![each, n]);
        assert(b.type_of(added) == size.sums(Element::F32));
    }
    let own = in_format(b, added, stored)?;
    let ghost m_own = b.m(own);
    proof {
        b.lemma_typed_as(own);
    }
    let s = gathered(b, own, (chips, rows))?;
    let note = LoweringNote::Joined {
        of: ProvedOperator::Add,
        words: slice_to_vec(words),
        rows,
        parts: part,
        value: s.all,
    };
    proof {
        was.lemma_typed_as(part);
        let v = sums_of(
            (was.m(part), m_same),
            (exchanged(m_same, size.beside(stored), chips), m_apart, m_wide, m_added),
            m_own,
            b.m(s.all),
        );
        assert(v.made(size, was.type_of(part).element, stored));
        lemma_own_sums(attr_words(words@), v, size, (was.type_of(part).element, stored));
        reveal(LoweringNote::holds);
    }
    b.note(note);
    Ok(s)
}

/// What a chip's choice for its own rows is, once it was gathered: one for all chips, and right of
/// all rows of the operands `xs`, of which the chip's own are `ys`.
proof fn lemma_choice_gathered(
    right: Right,
    (chips, each, rows): (u64, u64, u64),
    (experts, chosen): (u64, u64),
    (xs, ys): (Seq<OperandMeaning>, Seq<OperandMeaning>),
    (all, own): (HloMeaning, HloMeaning),
)
    requires
        0 < chips && rows == chips * each,
        rows as int % chips as int == 0 && rows as int / chips as int == each,
        typed_as(own, Ty { element: Element::I32, shape: seq![each, chosen] }),
        takes_experts(own, experts as nat, chosen as nat),
        all == one_behind_another(
            own,
            Ty { element: Element::I32, shape: seq![rows, chosen] },
            chips,
        ),
        gathers(all, own, (chips as int, rows as int)),
        right_on_its_own(right, (chips as int, each as int), ys, own),
        xs.len() == ys.len(),
        forall|a: int|
            0 <= a < xs.len() ==> has_its_rows_of(
                #[trigger] ys[a],
                xs[a],
                (chips as int, rows as int),
            ),
    ensures
        made_by_the_owner(right, (chips as int, rows as int), xs, all),
        chooses_for_all(all, chips as int, rows as int, experts as nat, chosen as nat),
{
    lemma_gathered_is_shared(right, (chips as int, rows as int), (xs, ys), (all, own));
    lemma_gathered_for_all(own, (chips, each, rows), (experts, chosen));
}

/// **The choice of experts, each row by its owner**: `coral/expert-choice` of the logits, or with a
/// bias `coral/routed-choice` of both, with its note. A row's choice is one on all chips, by the
/// gather.
///
/// # Errors
/// Those of the choice, rows that the chips do not divide, or logits that are not said to be one
/// value both ways.
pub(crate) fn chosen(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    logits: Shared,
    bias: Option<Val>,
) -> (r: Result<Shared, EmitError>)
    ensures
        final(b).grows(*old(b)),
        r matches Ok(s) ==> final(b).has(s.all) && final(b).has(s.own),
{
    broadcast use ModuleBuilder::lemma_keeps_itself;

    b.has_right_books();
    let (chips, each) = runs(b, rows)?;
    if !is_said(b, logits, rows) {
        return refuse("logits of which no note says that they are one both ways");
    }
    match bias {
        None => largest_chosen(b, words, (chips, each, rows), logits),
        Some(by) => ranked_chosen(b, words, (chips, each, rows), logits, by),
    }
}

/// The note of a choice without a bias holds.
proof fn lemma_largest_holds(
    (now, was): (ModuleBuilder, ModuleBuilder),
    note: LoweringNote,
    (chips, each, rows): (u64, u64, u64),
    (experts, chosen): (u64, u64),
    logits: Shared,
    own: HloMeaning,
)
    requires
        was.wf() && now.keeps(was) && now.on() == was.on() && chips == was.on(),
        0 < chips && rows == chips * each,
        rows as int % chips as int == 0 && rows as int / chips as int == each,
        is_own_rows(was.values(), rows, logits.all, logits.own),
        is_logits(was.type_of(logits.own), each, experts),
        typed_as(own, Ty { element: Element::I32, shape: seq![each, chosen] }),
        1 <= chosen <= experts <= i32::MAX,
        takes_experts(own, experts as nat, chosen as nat),
        takes_largest(own, was.m(logits.own), chosen as nat),
        note matches LoweringNote::Experts { words, rows: r, logits: l, bias, by_owner, value } && {
            let to = Ty { element: Element::I32, shape: seq![rows, chosen] };
            &&& words@ == seq![experts, chosen, 0, 1, 1] && r == rows && l == logits.all
            &&& bias is None && by_owner
            &&& now.has_as(value, to, one_behind_another(own, to, chips))
            &&& gathers(now.m(value), own, (chips as int, rows as int))
        },
    ensures
        note.holds(now.values()),
{
    let (size, ws) = ((chips as int, rows as int), attr_words(note->Experts_words@));
    assert(was.has(logits.all) && was.has(logits.own)) by {
        reveal(is_own_rows);
    }
    now.lemma_keeps(was, logits.all);
    was.lemma_typed_as(logits.own);
    assert(ws =~= seq![experts as nat, chosen as nat, 0, 1, 1]);
    lemma_own_largest_accepted(
        (was.m(logits.own), own),
        was.type_of(logits.own),
        (chips as int, each),
        (experts, chosen),
        ws,
    );
    let xs = seq![OperandMeaning::Rows(was.m(logits.all))];
    let ys = seq![OperandMeaning::Rows(was.m(logits.own))];
    assert(has_its_rows_of(ys[0], xs[0], size) && is_logits(now.type_of(logits.all), rows, experts))
        by {
        reveal(is_own_rows);
        assert(was.type_of(logits.all).shape =~= seq![rows, experts]);
    }
    lemma_choice_gathered(
        accepted::<ExpertChoice>(ws),
        (chips, each, rows),
        (experts, chosen),
        (xs, ys),
        (now.m(note->Experts_value), own),
    );
    reveal(LoweringNote::holds);
}

/// The note of a choice with a bias holds.
proof fn lemma_ranked_holds(
    (now, was): (ModuleBuilder, ModuleBuilder),
    note: LoweringNote,
    (chips, each, rows): (u64, u64, u64),
    (experts, chosen): (u64, u64),
    (logits, by): (Shared, Val),
    own: HloMeaning,
)
    requires
        was.wf() && now.keeps(was) && now.on() == was.on() && chips == was.on(),
        0 < chips && rows == chips * each,
        rows as int % chips as int == 0 && rows as int / chips as int == each,
        is_own_rows(was.values(), rows, logits.all, logits.own),
        is_logits(was.type_of(logits.own), each, experts),
        was.has(by) && is_bias(was.type_of(by), experts),
        typed_as(own, Ty { element: Element::I32, shape: seq![each, chosen] }),
        1 <= chosen <= experts <= i32::MAX,
        takes_experts(own, experts as nat, chosen as nat),
        ranks_by_score(own, was.m(logits.own), was.m(by), (each, experts, chosen)),
        note matches LoweringNote::Experts { words, rows: r, logits: l, bias, by_owner, value } && {
            let to = Ty { element: Element::I32, shape: seq![rows, chosen] };
            &&& words@ == seq![experts, chosen] && r == rows && l == logits.all
            &&& bias == Some(by) && by_owner
            &&& now.has_as(value, to, one_behind_another(own, to, chips))
            &&& gathers(now.m(value), own, (chips as int, rows as int))
        },
    ensures
        note.holds(now.values()),
{
    let (size, ws) = ((chips as int, rows as int), attr_words(note->Experts_words@));
    assert(was.has(logits.all) && was.has(logits.own)) by {
        reveal(is_own_rows);
    }
    now.lemma_keeps(was, logits.all);
    now.lemma_keeps(was, by);
    was.lemma_typed_as(logits.own);
    was.lemma_typed_as(by);
    assert(ws =~= seq![experts as nat, chosen as nat]);
    lemma_own_ranked_accepted(
        (was.m(logits.own), was.m(by), own),
        (was.type_of(logits.own), was.type_of(by)),
        (chips as int, each),
        (experts, chosen),
        ws,
    );
    let xs = seq![OperandMeaning::Rows(was.m(logits.all)), OperandMeaning::Flat(was.m(by))];
    let ys = seq![OperandMeaning::Rows(was.m(logits.own)), OperandMeaning::Flat(was.m(by))];
    assert(has_its_rows_of(ys[0], xs[0], size) && is_logits(now.type_of(logits.all), rows, experts))
        by {
        reveal(is_own_rows);
        assert(was.type_of(logits.all).shape =~= seq![rows, experts]);
    }
    lemma_flat_has_its_rows(was.m(by), size);
    assert forall|a: int| 0 <= a < xs.len() implies has_its_rows_of(
        #[trigger] ys[a],
        xs[a],
        size,
    ) by {
        assert(a == 0 || a == 1);
    }
    lemma_choice_gathered(
        accepted::<RoutedChoice>(ws),
        (chips, each, rows),
        (experts, chosen),
        (xs, ys),
        (now.m(note->Experts_value), own),
    );
    reveal(LoweringNote::holds);
}

/// [`chosen`] without a bias.
fn largest_chosen(
    b: &mut ModuleBuilder,
    words: &[u64],
    (chips, each, rows): (u64, u64, u64),
    logits: Shared,
) -> (r: Result<Shared, EmitError>)
    requires
        0 < chips && chips == old(b).on() && rows == chips * each,
        rows as int % chips as int == 0 && rows as int / chips as int == each,
        is_own_rows(old(b).values(), rows, logits.all, logits.own),
    ensures
        final(b).grows(*old(b)),
        r matches Ok(s) ==> final(b).has(s.all) && final(b).has(s.own),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    let ghost was = *b;
    let own = choice(b, words, each, &[OperatorInput::Rows(logits.own)])?;
    let ghost m_own = b.m(own);
    proof {
        b.lemma_typed_as(own);
    }
    let s = gathered(b, own, (chips, rows))?;
    let note = LoweringNote::Experts {
        words: slice_to_vec(words),
        rows,
        logits: logits.all,
        bias: None,
        by_owner: true,
        value: s.all,
    };
    proof {
        lemma_largest_holds(
            (*b, was),
            note,
            (chips, each, rows),
            (words@[0], words@[1]),
            logits,
            m_own,
        );
    }
    b.note(note);
    Ok(s)
}

/// [`chosen`] with a bias for each expert.
fn ranked_chosen(
    b: &mut ModuleBuilder,
    words: &[u64],
    (chips, each, rows): (u64, u64, u64),
    logits: Shared,
    bias: Val,
) -> (r: Result<Shared, EmitError>)
    requires
        0 < chips && chips == old(b).on() && rows == chips * each,
        rows as int % chips as int == 0 && rows as int / chips as int == each,
        is_own_rows(old(b).values(), rows, logits.all, logits.own),
    ensures
        final(b).grows(*old(b)),
        r matches Ok(s) ==> final(b).has(s.all) && final(b).has(s.own),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    let ghost was = *b;
    let mine = [OperatorInput::Rows(logits.own), OperatorInput::Flat(bias)];
    let own = routed_choice(b, words, each, &mine)?;
    let ghost m_own = b.m(own);
    proof {
        b.lemma_typed_as(own);
    }
    let s = gathered(b, own, (chips, rows))?;
    let note = LoweringNote::Experts {
        words: slice_to_vec(words),
        rows,
        logits: logits.all,
        bias: Some(bias),
        by_owner: true,
        value: s.all,
    };
    proof {
        assert(mine@[0].val() == logits.own && mine@[1].val() == bias);
        lemma_ranked_holds(
            (*b, was),
            note,
            (chips, each, rows),
            (words@[0], words@[1]),
            (logits, bias),
            m_own,
        );
    }
    b.note(note);
    Ok(s)
}

} // verus!
