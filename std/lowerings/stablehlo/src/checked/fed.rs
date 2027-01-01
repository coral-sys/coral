//! **The two ports of a fed word** ([`super::note::LoweringNote::Fed`]). The first is the host's
//! token of each item (`check_first_tokens`). The second is the pick of an earlier step, for the
//! items whose word is not 0 (`check_first_picks`): it has as many members as the word says, one or
//! none, and conditions that keep the pick's number inside the array.
//!
//! **Each is what the first chip has, whichever chip asks.** The picks lie there alone, and what
//! another chip has in their place means nothing. So the values are looked for on chip 0, and the
//! promise is of any chip.
//!
//! **That the array has as many picks as the conditions say** is asked here: the sum that the
//! number stays below is by the contract's own facts no more than the rows of the array that the
//! program takes. A view may say more than two things of the number, as every served one does; two
//! that are enough are looked for, and the others only narrow it.
#[cfg(verus_keep_ghost)]
use super::asked::array_at;
use super::asked::{Asked, No};
#[cfg(verus_keep_ghost)]
use super::noted::{fewer_items, knows_rows, names_rows, tokens_in_every_row};
#[cfg(verus_keep_ghost)]
use super::origin::strided;
use super::origin::{Origin, ArgumentNumbers, Steps};
#[cfg(verus_keep_ghost)]
use super::origin::{
    is_kept, is_nearest_picked, is_origin, is_picked, is_picked_kept, is_placed, keeps_integers,
};
use super::ports::{begins, check_port, has_format, has_room};
#[cfg(verus_keep_ghost)]
use super::ports::{
    is_held, lemma_fits, lemma_one_cell_read, lemma_port_read, port_is, port_right, shown::*,
};
#[cfg(verus_keep_ghost)]
use super::traced::{lemma_row_of, stays_in};
use crate::builder::same_element;
#[cfg(verus_keep_ghost)]
use crate::compose::dense::picked::{reads_picked, run_of_words};
use crate::compose::dense::{
    picked::picked_by,
    rows::{is_always, whole_steps},
    Columns, Index, Stands, Starts,
};
use crate::compose::formats::{bytes, has_words};
use crate::compose::ranges::most_said;
#[cfg(verus_keep_ghost)]
use crate::compose::ranges::at_most;
use crate::emit::OperatorInput;
use crate::ir::{Element, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    border::{element_bytes, taken_at, world},
    num::{whole, HloNum},
    ops::{clamped, index_at, inside, volume, HloIndex},
    unit::*,
    wire::*,
    HloMeaning,
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::*, compose::*, feed::*, module::taken_of, outputs::as_port, picked::*, ports::*,
    read_as::names_rows_of, rows::*, stored::lemma_argument_there, words::*,
};
use coral_plan_schema::data::{LinearWire, PortWire, VarWire, WordKindWire};
use coral_plan_schema::ids::BufferIxWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_basics, lemma_mul_is_commutative};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The host's tokens
/// **Whether port `p` is each item's token of the host, as the first chip has it** in `leaf`.
pub(crate) fn check_first_tokens(
    asked: Asked<'_>,
    steps: &Steps<'_>,
    (p, chip): (usize, u64),
    leaf: Val,
) -> (r: Result<(), No>)
    requires
        p < asked.contract.inputs@.len(),
    ensures
        asked.right() && steps.right() && r is Ok ==> port_right(
            steps.it().program(),
            *asked.contract,
            asked.codecs@,
            (p as int, chip as int),
            OperandMeaning::Rows(of_first_chip(steps.values().chips, (steps.values().m)(leaf))),
        ) && forall|u: Lowered| #[trigger]
            is_held(u, steps.it().program(), *asked.contract, asked.codecs@) ==> knows_rows(
                u,
                (steps.values().m)(leaf),
                Element::I32,
            ),
{
    proof {
        reveal(of_first_chip);
    }
    check_port(asked, steps, (p, 0), OperatorInput::Rows(leaf), None)?;
    let origin = match steps.numbers_seen(leaf, 0, None) {
        Ok(origin) => origin,
        Err(why) => return Err(why),
    };
    let at = match &origin {
        Origin::Placed(at) => at,
        Origin::Picked { .. } => {
            return Err("a token of the host that a word names");
        },
    };
    if !same_element(at.element, Element::I32) || !same_element(at.kept, Element::I32)
        || at.shape.len() != 2 {
        return Err("tokens of the host that are no row of an i32");
    }
    if !has_room(asked, at.shape[0]) {
        return Err("more items than the value has rows");
    }
    let to = match begins(asked, steps, at) {
        Ok(to) => to,
        Err(why) => return Err(why),
    };
    proof {
        if asked.right() && steps.right() {
            let (program, z) = (steps.it().program(), (steps.values().m)(leaf));
            let chips = steps.values().chips;
            let x = OperandMeaning::Rows(of_first_chip(chips, z));
            reveal(port_right);
            assert forall|u: Lowered| #[trigger]
                is_held(u, program, *asked.contract, asked.codecs@) implies port_is(
                u,
                p as int,
                chip as int,
                x,
            ) by {
                assert(port_is(u, p as int, 0, OperandMeaning::Rows(z)));
                let a = array_at(to.0, to.1, at.kept);
                assert(at.is_in(u, a) && u.p.chips == chips);
                assert(has_rows_for(u, at.shape@[0] as int));
                lemma_tokens_are_port(u, (p as int, chip as int), z, *at, a);
            }
            assert forall|u: Lowered| #[trigger]
                is_held(u, program, *asked.contract, asked.codecs@) implies knows_rows(
                u,
                z,
                Element::I32,
            ) by {
                lemma_placed_known(u, z, *at, array_at(to.0, to.1, at.kept));
            }
        }
    }
    Ok(())
}

/// In one unit.
proof fn lemma_tokens_are_port(
    u: Lowered,
    (p, chip): (int, int),
    z: HloMeaning,
    at: ArgumentNumbers,
    a: ArrayIn,
)
    requires
        port_is(u, p, 0, OperandMeaning::Rows(z)),
        is_placed(u.p, z, 0, at) && at.is_in(u, a),
        at.element == Element::I32 && at.shape@.len() == 2,
        has_rows_for(u, at.shape@[0] as int),
    ensures
        port_is(u, p, chip, OperandMeaning::Rows(of_first_chip(u.p.chips as int, z))),
{
    reveal(tensors_at);
    reveal(of_first_chip);
    let place = |i: HloIndex| at.place(i);
    let n = PlacedNumbers { array: at.read(a), chip: 0, shape: at.shape@, place };
    assert(numbers_of(z, u, n.array, 0, n.shape, n.place)) by {
        reveal(is_placed);
    }
    reveal(port_is);
    let x = OperandMeaning::Rows(of_first_chip(u.p.chips as int, z));
    assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies {
        let ts = tensors_at(x, u.start(r), chip, i);
        ts is Some && port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p], i) == ts
    } by {
        assert(tensors_at(OperandMeaning::Rows(z), u.start(r), 0, i) is Some);
        assert(is_row(z(u.start(r)), 0, i) && tensors_at(OperandMeaning::Rows(z), u.start(r), 0, i)
            == Some(seq![row_of(z(u.start(r)), 0, i)])) by {
            reveal(tensor_of);
        }
        assert(i < n.shape[0]) by {
            reveal(has_rows_for);
        }
        lemma_first_chips_row(u, z, n, LaunchItem { r, i }, chip);
    }
}

// ---------------------------------------------------------------- How many members an item has
/// A word for each item: word `column + item * i` of a buffer.
struct MemberWord {
    table: BufferIxWire,
    kind: WordKindWire,
    column: i64,
    item: i64,
}

/// Item `i`'s word of a buffer that has a place; 0 where memory does not have it.
spec fn members_by(m: Mem, args: Args, w: MemberWord, i: int) -> int {
    let kind = read_word_kind(w.kind);
    let at = word_width(kind) * (w.column + w.item * i);
    match read_bytes(m, addr_plus(args.base[BufferId(w.table.0 as nat)], at), word_width(kind)) {
        Some(bs) => decode_word(kind, bs),
        None => 0,
    }
}

/// A port whose number of members is one word has as many for item `i` as that word says.
proof fn lemma_one_word((m, args): (Mem, Args), q: Port, word: Word, w: MemberWord, i: int)
    requires
        q.pin.get() is None && q.members.words == seq![(1int, word)],
        eval_linear(args, seq![i], q.members.linear) == Some(0int),
        eval_linear(args, seq![i], word.index) == Some(w.column + w.item * i),
        word.buffer == BufferId(w.table.0 as nat) && word.kind == read_word_kind(w.kind),
        args.base.contains_key(word.buffer),
    ensures
        member_count(m, args, q, i) == members_by(m, args, w, i),
{
    let (pt, ws, a) = (seq![i], q.members.words, q.members);
    let said = word_value(m, args, pt, word);
    reveal_with_fuel(sum_words, 2);
    assert(ws.len() == 1 && ws[0] == (1int, word));
    assert(sum_words(m, args, pt, ws, 0) == Some(0int));
    assert(sum_words(m, args, pt, ws, 1) == said);
    assert(eval_affine(m, args, pt, a) == said);
    assert(pin_eval(m, args, q.pin, pt, a) == said);
}

/// The sum is `constant + item * i` for item `i`, at the point of the item alone.
fn item_steps(l: &LinearWire) -> (r: Option<(i64, i64)>)
    ensures
        r matches Some(s) ==> forall|args: Args, i: int| #[trigger]
            eval_linear(args, seq![i], read_linear(*l)) == Some(s.0 + s.1 * i),
{
    if !l.stride_terms.is_empty() || l.terms.len() > 1 {
        return None;
    }
    let item = if l.terms.is_empty() {
        0
    } else {
        match &l.terms[0].1 {
            VarWire::Dim(d) if *d == 0 => l.terms[0].0,
            _ => return None,
        }
    };
    proof {
        let s = read_linear(*l);
        assert forall|args: Args, i: int| #[trigger]
            eval_linear(args, seq![i], s) == Some(l.constant + item * i) by {
            reveal_with_fuel(sum_terms, 2);
            reveal_with_fuel(sum_strides, 1);
            lemma_mul_basics(i);
        }
    }
    Some((l.constant, item))
}

/// The one word that says how many members each item has, of a port without zeros and pin.
fn member_word(port: &PortWire) -> (r: Result<MemberWord, No>)
    ensures
        r matches Ok(w) ==> ({
            let q = read_port(*port);
            &&& q.view == read_view(port.view) && reads_view(read_by_all(q), q.view)
            &&& forall|m: Mem, args: Args, i: int|
                args.base.contains_key(BufferId(w.table.0 as nat)) ==> #[trigger] member_count(
                    m,
                    args,
                    q,
                    i,
                ) == members_by(m, args, w, i)
        }),
{
    let other = "a number of members that is not one word of each item";
    if port.pin.is_some() || !port.zero.is_empty() {
        return Err("picks with a pin, or with zeros in place of some");
    }
    if port.members.words.len() != 1 || port.members.words[0].0 != 1 || !is_always(
        &port.members.linear,
        0,
    ) {
        return Err(other);
    }
    let word = &port.members.words[0].1;
    let Some((column, item)) = item_steps(&word.index) else {
        return Err(other);
    };
    let w = MemberWord {
        table: BufferIxWire(word.buffer.0),
        kind: crate::compose::sums::copy_kind(&word.kind),
        column,
        item,
    };
    proof {
        reveal(read_port);
        let q = read_port(*port);
        assert(q.zero =~= Seq::empty());
        assert(q.members.words[0] == (1int, read_word(*word)));
        assert(reads_view(read_by_all(q), q.view)) by {
            assert(read_by_all(q).members == as_port(q.view).members);
        }
        assert forall|m: Mem, args: Args, i: int|
            args.base.contains_key(BufferId(w.table.0 as nat)) implies #[trigger] member_count(
            m,
            args,
            q,
            i,
        ) == members_by(m, args, w, i) by {
            lemma_no_pin();
            assert(eval_linear(args, seq![i], q.members.linear) == Some(0int));
            assert(eval_linear(args, seq![i], read_linear(word.index)) == Some(column + item * i));
            assert(q.members.words =~= seq![(1int, read_word(*word))]);
            lemma_one_word((m, args), q, read_word(*word), w, i);
        }
    }
    Ok(w)
}

// ---------------------------------------------------------------- The picks
/// Where the picks are looked for in the view: the columns, the number's place, and below what.
struct FoundPicks {
    columns: Columns,
    index: Index,
    below: LinearWire,
}

/// By the facts the sum `below` is in no launch more than `rows`.
#[verifier::opaque]
spec fn never_over(facts: Seq<MemAssert>, below: Linear, rows: int) -> bool {
    exists|most: int| #[trigger] at_most(facts, below, most) && most <= rows
}

/// One number that says so is enough.
proof fn lemma_never_over(facts: Seq<MemAssert>, below: Linear, rows: int, most: int)
    requires
        at_most(facts, below, most) && most <= rows,
    ensures
        never_over(facts, below, rows),
{
    reveal(never_over);
}

/// What the finder found holds in each launch.
proof fn lemma_found_fits(asked: Asked<'_>, u: Lowered, limit: WordLimit)
    requires
        asked.right() && u.k == read_contract(*asked.contract) && 0 <= limit.entries,
        never_over(read_asserts(asked.facts@), limit.below, limit.entries),
    ensures
        fits_always(u, limit),
{
    reveal(never_over);
    lemma_fits(asked, u, limit);
}

/// Two of the view's conditions that keep the number inside an array of `rows`.
fn picks_inside(asked: Asked<'_>, port: &PortWire, starts: Starts, rows: u64) -> (r: Result<
    FoundPicks,
    No,
>)
    ensures
        r matches Ok(f) ==> {
            &&& reads_picked(read_view(port.view), f.columns, f.index, read_linear(f.below), starts)
            &&& never_over(read_asserts(asked.facts@), read_linear(f.below), rows as int)
        },
{
    let view = &port.view;
    let many = view.guards.len();
    let mut low: usize = 0;
    while low < many
        invariant
            low <= many && many == view.guards@.len() && *view == port.view,
        decreases many - low,
    {
        let mut high: usize = 0;
        while high < many
            invariant
                high <= many && low < many && many == view.guards@.len() && *view == port.view,
            decreases many - high,
        {
            if let Ok(Stands::Picked { columns, index, below }) = picked_by(
                view,
                &asked.contract.items.linear,
                starts,
                Some((low, high)),
            ) {
                if let Some(most) = most_said(asked.facts, &below) {
                    if most <= 0 || most as u64 <= rows {
                        proof {
                            let facts = read_asserts(asked.facts@);
                            lemma_never_over(facts, read_linear(below), rows as int, most as int);
                        }
                        return Ok(FoundPicks { columns, index, below });
                    }
                }
            }
            high += 1;
        }
        low += 1;
    }
    Err("a pick's number that may name one that the array has not")
}

/// **Whether port `p` is the pick of each item whose word is not 0, as the first chip has it**: the
/// words are `has`, and `picks` has each item's pick by its number.
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
pub(crate) fn check_first_picks(
    asked: Asked<'_>,
    steps: &Steps<'_>,
    (p, chip): (usize, u64),
    (has, picks): (Val, Val),
) -> (r: Result<(), No>)
    requires
        p < asked.contract.inputs@.len(),
    ensures
        asked.right() && steps.right() && r is Ok ==> port_right(
            steps.it().program(),
            *asked.contract,
            asked.codecs@,
            (p as int, chip as int),
            OperandMeaning::List(
                Element::I64,
                fed_members(
                    of_first_chip(steps.values().chips, (steps.values().m)(has)),
                    of_first_chip(steps.values().chips, (steps.values().m)(picks)),
                ),
            ),
        ) && forall|u: Lowered| #[trigger]
            is_held(u, steps.it().program(), *asked.contract, asked.codecs@) ==> knows_rows(
                u,
                (steps.values().m)(has),
                Element::I32,
            ) && knows_rows(u, (steps.values().m)(picks), Element::I64),
{
    proof {
        reveal(of_first_chip);
    }
    let port = &asked.contract.inputs[p];
    let word = member_word(port)?;
    // The words that say who takes a pick.
    let origin_has = match steps.numbers_seen(has, 0, None) {
        Ok(origin) => origin,
        Err(why) => return Err(why),
    };
    let Origin::Placed(on) = &origin_has else {
        return Err("words that other words name");
    };
    let to_has = match begins(asked, steps, on) {
        Ok(to) => to,
        Err(why) => return Err(why),
    };
    if !are_words(steps, on, &word, to_has) {
        return Err("other words than those that count the port's members");
    }
    // The picks, and the numbers that name them.

    let origin_picks = match steps.numbers_seen(picks, 0, None) {
        Ok(origin) => origin,
        Err(why) => return Err(why),
    };
    let Origin::Picked { of, by } = &origin_picks else {
        return Err("picks that no word names");
    };
    let to = match begins(asked, steps, of) {
        Ok(to) => to,
        Err(why) => return Err(why),
    };
    let table = match begins(asked, steps, by) {
        Ok(to) => to,
        Err(why) => return Err(why),
    };
    let view = &port.view;
    if view.cells.len() != 1 || view.cells[0].buffer.0 != to.0.0 {
        return Err("picks of another buffer than the port's");
    }
    if !same_element(of.element, Element::I64) || !has_format(asked, view, of.element)
        || view.cells[0].width != bytes(of.element) {
        return Err("picks that are read in another format than the port's");
    }
    if view.bounds.len() != 3 || !is_always(&view.bounds[1], 1) {
        return Err("a view of more than one pick an item");
    }
    if of.shape.len() != 2 || of.strides.len() != 2 || of.shape[1] != 1 || of.origin != 0 {
        return Err("picks that do not stand one behind the other");
    }
    let rows = of.shape[0];
    let starts = Starts { array: to.1, table: table.1 };
    let found = picks_inside(asked, port, starts, rows)?;
    let FoundPicks { columns: c, index, below } = found;
    if c.count != 1 || c.width != 1 || c.first != 0 || (rows > 1 && of.strides[0] != 1) {
        return Err("other numbers of the array than the port's");
    }
    if index.table.0 != table.0.0 || !has_words(by.kept, index.kind) || !same_element(
        by.element,
        by.kept,
    ) || !same_element(by.kept, Element::I32) || by.shape.len() != 1 || by.strides.len() != 1
        || by.origin != index.column {
        return Err("a pick's number from another table than the port's");
    }
    let steps_match = match index.width {
        Some(words) => by.strides[0] == words,
        None => by.strides[0] == 0,
    };
    if by.shape[0] > 1 && !steps_match {
        return Err("other row numbers of the table than the port's");
    }
    if rows == 0 || rows > i32::MAX as u64 {
        return Err("no picks, or more than an i32 counts");
    }
    if !same_element(of.kept, Element::I64) {
        return Err("picks that are read as another type than they have");
    }
    if !has_room(asked, by.shape[0]) || !has_room(asked, on.shape[0]) {
        return Err("more items than the values have rows");
    }
    proof {
        if asked.right() && steps.right() {
            let (program, f) = (steps.it().program(), steps.values());
            let (x, z) = ((f.m)(has), (f.m)(picks));
            let list = fed_members(of_first_chip(f.chips, x), of_first_chip(f.chips, z));
            let v = read_view(port.view);
            lemma_one_cell_read(*view);
            reveal(port_right);
            assert forall|u: Lowered| #[trigger]
                is_held(u, program, *asked.contract, asked.codecs@) implies port_is(
                u,
                p as int,
                chip as int,
                OperandMeaning::List(Element::I64, list),
            ) by {
                lemma_port_read(asked, u, *port, p as int);
                let run = run_of_words(v, c, index, of.element, by.kept, starts);
                let limit = WordLimit { below: read_linear(below), entries: rows as int };
                let it = PickedPort {
                    of: *of,
                    a: array_at(to.0, to.1, of.kept),
                    by: *by,
                    t: array_at(table.0, table.1, by.kept),
                    run,
                    limit,
                };
                lemma_picks_agree(it);
                lemma_found_fits(asked, u, limit);
                let t = array_at(to_has.0, to_has.1, on.kept);
                assert(stands_picked(as_port(v), u.rd, run, limit.below)) by {
                    reveal(reads_picked);
                }
                assert forall|args: Args, pt: Point| #[trigger]
                    eval_linear(args, pt, v.bounds[1]) == Some(1int) by {
                    reveal(read_view);
                    assert(v.bounds[1] == read_linear(view.bounds@[1]));
                }
                lemma_stands_fed(u, *port, p as int, it, word, (*on, t));
                assert(u.p.takes[on.take as int] == taken_of(steps.it().takes@[on.take as int]));
                lemma_words_shown(u, x, *on, t);
                lemma_picks_read(u, z, it);
                lemma_picks_are_port(u, (p as int, chip as int), (x, z), it, (*on, t));
            }
            assert forall|u: Lowered| #[trigger]
                is_held(u, program, *asked.contract, asked.codecs@) implies knows_rows(
                u,
                x,
                Element::I32,
            ) && knows_rows(u, z, Element::I64) by {
                lemma_placed_known(u, x, *on, array_at(to_has.0, to_has.1, on.kept));
                lemma_picked_known(
                    u,
                    z,
                    (*of, *by),
                    (array_at(to.0, to.1, of.kept), array_at(table.0, table.1, by.kept)),
                );
            }
        }
    }
    Ok(())
}

/// The words `on`, in the array that begins at `to`, are those that count the members: i32s, one
/// for each row, and their array has i32s.
fn are_words(
    steps: &Steps<'_>,
    on: &ArgumentNumbers,
    w: &MemberWord,
    to: (BufferIxWire, i64),
) -> (r: bool)
    ensures
        r ==> {
            let t = steps.it().takes@[on.take as int];
            &&& on.take < steps.it().takes@.len() && t.array.element == on.kept
            &&& on.element == Element::I32 && on.kept == Element::I32
            &&& on.shape@.len() == 1 && on.strides@.len() == 1
            &&& w.table.0 == to.0.0 && read_word_kind(w.kind) == WordKind::I32
            &&& w.column == to.1 / 4 + on.origin && to.1 % 4 == 0 && w.item == on.strides@[0]
        },
{
    let module = steps.whole();
    if on.take >= module.takes.len() || !same_element(module.takes[on.take].array.element, on.kept)
        || !same_element(on.element, Element::I32) || !same_element(on.kept, Element::I32)
        || on.shape.len() != 1 || on.strides.len() != 1 {
        return false;
    }
    if w.table.0 != to.0.0 || !matches!(w.kind, WordKindWire::I32) || w.item < 0 || w.item as u64
        != on.strides[0] {
        return false;
    }
    let Some(skip) = whole_steps(to.1, 4) else {
        return false;
    };
    let Some(column) = w.column.checked_sub(skip as i64) else {
        return false;
    };
    column >= 0 && column as u64 == on.origin
}

/// These words, as the port's proof has them: only the table counts.
spec fn words_of(on: ArgumentNumbers, t: ArrayIn) -> PickedRun {
    PickedRun {
        array: t,
        first: 0,
        width: 1,
        count: 1,
        table: on.read(t),
        kind: WordKind::I32,
        column: on.origin as int,
        words: on.strides@[0] as int,
    }
}

/// The members are counted by the item's word.
proof fn lemma_counted(on: ArgumentNumbers, w: MemberWord, t: ArrayIn, m: Mem, args: Args, i: int)
    requires
        read_word_kind(w.kind) == WordKind::I32 && BufferId(w.table.0 as nat) == t.buffer,
        t.start % 4 == 0 && w.column == t.start / 4 + on.origin && w.item == on.strides@[0],
        on.element == Element::I32,
    ensures
        members_by(m, args, w, i) == match word_of(words_of(on, t), m, args, i) {
            Some(n) => n,
            None => 0,
        },
{
    reveal(word_of);
    let own = i * on.strides@[0] + on.origin;
    lemma_mul_is_commutative(w.item as int, i);
    assert(4 * (w.column + w.item * i) == t.start + own * 4) by {
        assert(4 * (t.start / 4) == t.start);
    }
    assert(addr_plus(args.base[t.buffer], 4 * (w.column + w.item * i)) == addr_plus(
        t.begins(args),
        own * 4,
    ));
}

/// The picks stand one behind the other from the array's first number, as the view has them.
proof fn lemma_picks_agree(it: PickedPort)
    requires
        ({
            let PickedPort { of, a, by, t, run, limit } = it;
            &&& of.read(a) == run.array && by.read(t) == run.table && by.element == by.kept
            &&& word_in(run.table.element) == Some(run.kind)
            &&& of.shape@.len() == 2 && of.shape@[1] == 1 && of.strides@.len() == 2
            &&& of.origin == 0 && (of.shape@[0] > 1 ==> of.strides@[0] == 1)
            &&& run.first == 0 && run.width == 1 && run.count == 1
            &&& limit.entries == of.shape@[0] && of.shape@[0] <= i32::MAX
            &&& by.shape@.len() == 1 && by.strides@.len() == 1 && by.origin == run.column
            &&& by.shape@[0] <= 1 || by.strides@[0] == run.words
        }),
    ensures
        it.agrees(),
{
    let (of, run) = (it.of, it.run);
    assert forall|n: int, e: int|
        0 <= n < of.shape@[0] && 0 <= e < run.count implies #[trigger] of.element_at(n, e)
        == run.first + n * run.width + e by {
        super::origin::lemma_two_strides(of.origin as int, of.strides@, n, e);
        lemma_mul_basics(n);
        lemma_mul_basics(of.strides@[0] as int);
        lemma_mul_basics(of.strides@[1] as int);
    }
}

/// **The port over the picks is one that `stands_fed` speaks of.**
proof fn lemma_stands_fed(
    u: Lowered,
    port: PortWire,
    p: int,
    it: PickedPort,
    w: MemberWord,
    (on, t): (ArgumentNumbers, ArrayIn),
)
    requires
        u.k.inputs[p] == read_port(port),
        read_port(port).view == read_view(port.view),
        reads_view(read_by_all(read_port(port)), read_view(port.view)),
        stands_picked(as_port(read_view(port.view)), u.rd, it.run, it.limit.below),
        forall|args: Args, pt: Point| #[trigger]
            eval_linear(args, pt, read_view(port.view).bounds[1]) == Some(1int),
        read_word_kind(w.kind) == WordKind::I32 && BufferId(w.table.0 as nat) == t.buffer,
        t.start % 4 == 0 && w.column == t.start / 4 + on.origin && w.item == on.strides@[0],
        on.element == Element::I32,
        forall|m: Mem, args: Args, i: int|
            args.base.contains_key(BufferId(w.table.0 as nat)) ==> #[trigger] member_count(
                m,
                args,
                read_port(port),
                i,
            ) == members_by(m, args, w, i),
    ensures
        stands_fed(
            u.k.inputs[p],
            u.rd,
            FedRun { pick: it.run, has: words_of(on, t) },
            it.limit.below,
        ),
{
    let words = words_of(on, t);
    let q = read_port(port);
    lemma_same_port(u.rd, read_by_all(q), read_view(port.view));
    reveal(stands_fed);
    assert forall|m: Mem, args: Args, i: int|
        args.base.contains_key(words.table.buffer) implies #[trigger] member_count(m, args, q, i)
        == match word_of(words, m, args, i) {
        Some(n) => n,
        None => 0,
    } by {
        assert(member_count(m, args, q, i) == members_by(m, args, w, i));
        lemma_counted(on, w, t, m, args, i);
    }
}

/// **The words are shown**: each item's is there, since each byte of an argument has a value, and
/// it is the value's number.
proof fn lemma_words_shown(u: Lowered, x: HloMeaning, on: ArgumentNumbers, t: ArrayIn)
    requires
        is_placed(u.p, x, 0, on) && on.is_in(u, t) && stays_in(u.p, on),
        on.element == Element::I32 && on.kept == Element::I32,
        on.shape@.len() == 1 && on.strides@.len() == 1,
        u.p.takes[on.take as int].array.ty.element == Element::I32,
        has_rows_for(u, on.shape@[0] as int),
    ensures
        shows_words(u, words_of(on, t), x),
{
    let place = |i: HloIndex| on.place(i);
    assert(numbers_of(x, u, on.read(t), 0, on.shape@, place)) by {
        reveal(is_placed);
    }
    reveal(shows_words);
    assert forall|r: ProgramLaunch, i: int| #[trigger] u.item(r, i) && u.happened(r) implies x(
        u.start(r),
    ).ty.element == Element::I32 && (word_of(words_of(on, t), r.m0, r.args, i) matches Some(n)
        && index_at(x(u.start(r)), 0, i) == HloNum::Int(n) && whole(Element::I32, n) == HloNum::Int(
        n,
    )) by {
        assert(i < on.shape@[0]) by {
            reveal(has_rows_for);
        }
        assert(inside(on.shape@, seq![i])) by {
            reveal(inside);
        }
        let n = i * on.strides@[0] + on.origin;
        lemma_one_stride(on, i);
        assert(x(u.start(r)).ty == (Ty { element: Element::I32, shape: on.shape@ }) && index_at(
            x(u.start(r)),
            0,
            i,
        ) == number_in(on.read(t), u, r, n)) by {
            reveal(numbers_of);
            assert(place(seq![i]) == n);
        }
        lemma_word_there(u, r, on, t, i);
        let bytes = element_bytes(r.m0, t.begins(r.args), Element::I32, n);
        lemma_word_is_element(u.rd, Element::I32, WordKind::I32, bytes->0);
        lemma_of_its_type(u, on.read(t), r, n);
        reveal(word_of);
    }
}

/// The place of an item's word.
proof fn lemma_one_stride(on: ArgumentNumbers, i: int)
    requires
        on.strides@.len() == 1,
    ensures
        on.place(seq![i]) == i * on.strides@[0] + on.origin,
{
    let (none, first) = (on.strides@.drop_last(), seq![i].drop_last());
    assert(none.len() == 0 && seq![i].last() == i && on.strides@.last() == on.strides@[0]);
    assert(strided(on.origin as int, none, first) == on.origin);
}

/// Memory has the item's word.
proof fn lemma_word_there(u: Lowered, r: ProgramLaunch, on: ArgumentNumbers, t: ArrayIn, i: int)
    requires
        u.happened(r) && on.is_in(u, t) && stays_in(u.p, on),
        on.kept == Element::I32 && on.shape@.len() == 1 && on.strides@.len() == 1,
        u.p.takes[on.take as int].array.ty.element == Element::I32,
        0 <= i < on.shape@[0],
    ensures
        element_bytes(r.m0, t.begins(r.args), Element::I32, i * on.strides@[0] + on.origin) is Some,
{
    let (l, k) = (launch_of(u.k), on.take as int);
    let n = i * on.strides@[0] + on.origin;
    assert(launched(u.p, u.k, r.args, r.m0) && taken_at(u.p, l, r.args, r.m0, k) is Some) by {
        reveal(Lowered::happened);
        reveal(placed);
    }
    lemma_points_to(l, u.p.takes[k].slot, t, r.args, r.m0);
    lemma_one_stride(on, i);
    assert(inside(on.shape@, seq![i])) by {
        reveal(inside);
    }
    assert(0 <= on.place(seq![i]) < crate::meaning::ops::volume(u.p.takes[k].array.ty.shape)) by {
        reveal(stays_in);
    }
    lemma_argument_there(u.p, u.k, r.args, r.m0, k, n);
}

/// The value's type: a row for each number that names one.
proof fn lemma_picked_type(u: Lowered, z: HloMeaning, x: PickedPort, r: ProgramLaunch)
    requires
        is_picked(u.p, z, 0, x.of, x.by) && x.of.is_in(u, x.a) && x.by.is_in(u, x.t),
        x.agrees() && u.happened(r),
    ensures
        z(u.start(r)).ty == (Ty {
            element: x.of.element,
            shape: seq![x.by.shape@[0], x.of.shape@[1]],
        }),
{
    reveal(is_picked);
    assert(x.by.shape@ + x.of.shape@.drop_first() =~= seq![x.by.shape@[0], x.of.shape@[1]]);
}

/// Number `e` of row `i` is that of the row which item `i`'s word names.
proof fn lemma_pick_at(
    u: Lowered,
    z: HloMeaning,
    x: PickedPort,
    r: ProgramLaunch,
    (i, e): (int, int),
    n: int,
)
    requires
        is_picked(u.p, z, 0, x.of, x.by) && x.of.is_in(u, x.a) && x.by.is_in(u, x.t),
        x.agrees() && u.happened(r),
        0 <= i < x.by.shape@[0] && 0 <= e < x.run.count,
        word_of(x.run, r.m0, r.args, i) == Some(n) && 0 <= n < x.limit.entries,
    ensures
        cell(z(u.start(r)), 0, i, e) == number_in(
            x.run.array,
            u,
            r,
            number_at(run_at(x.run, n), i, e),
        ),
{
    let (of, by, j) = (x.of, x.by, seq![i, e]);
    let shape = by.shape@ + of.shape@.drop_first();
    lemma_word_is_named(u, r, x, i);
    assert(inside(shape, j)) by {
        assert(shape =~= seq![by.shape@[0], of.shape@[1]]);
        reveal(inside);
    }
    assert(seq![j[0]] == seq![i] && j.update(0, n) =~= seq![n, e]);
    assert((z(u.start(r)).at)(0, j) == number_in(of.read(x.a), u, r, of.place(j.update(0, n)))) by {
        reveal(is_picked);
    }
    assert(of.element_at(n, e) == number_at(run_at(x.run, n), i, e));
}

/// **The picks are read**: row `i` of the value is the pick that the contract's word of item `i`
/// names.
proof fn lemma_picks_read(u: Lowered, z: HloMeaning, x: PickedPort)
    requires
        is_picked(u.p, z, 0, x.of, x.by) && x.of.is_in(u, x.a) && x.by.is_in(u, x.t),
        x.agrees() && has_rows_for(u, x.by.shape@[0] as int),
    ensures
        shows_picked(u, x.run, x.limit.entries, z, 0),
{
    let (run, limit) = (x.run, x.limit);
    reveal(shows_picked);
    assert forall|r: ProgramLaunch, i: int| #[trigger] u.item(r, i) && u.happened(r) implies z(
        u.start(r),
    ).ty.element == run.array.element && z(u.start(r)).ty.shape.len() == 2 && z(
        u.start(r),
    ).ty.shape[1] == run.count && (word_of(run, r.m0, r.args, i) matches Some(n) ==> 0 <= n
        < limit.entries ==> forall|e: int|
        0 <= e < run.count ==> #[trigger] cell(z(u.start(r)), 0, i, e) == number_in(
            run.array,
            u,
            r,
            number_at(run_at(run, n), i, e),
        )) by {
        lemma_picked_type(u, z, x, r);
        assert(0 <= i < x.by.shape@[0]) by {
            reveal(has_rows_for);
        }
        if let Some(n) = word_of(run, r.m0, r.args, i) {
            if 0 <= n < limit.entries {
                assert forall|e: int| 0 <= e < run.count implies #[trigger] cell(
                    z(u.start(r)),
                    0,
                    i,
                    e,
                ) == number_in(run.array, u, r, number_at(run_at(run, n), i, e)) by {
                    lemma_pick_at(u, z, x, r, (i, e), n);
                }
            }
        }
    }
}

/// **The port over the picks is on any chip what the first chip has.**
proof fn lemma_picks_are_port(
    u: Lowered,
    (p, chip): (int, int),
    v: (HloMeaning, HloMeaning),
    x: PickedPort,
    (on, t): (ArgumentNumbers, ArrayIn),
)
    requires
        0 <= p < u.k.inputs.len() && u.rd.codecs == u.sem.codecs,
        x.agrees() && x.run.count == 1 && x.of.element == Element::I64,
        has_numbers(u.rd, Element::I64) && x.of.is_in(u, x.a) && on.is_in(u, t),
        fits_always(u, x.limit),
        stands_fed(
            u.k.inputs[p],
            u.rd,
            FedRun { pick: x.run, has: words_of(on, t) },
            x.limit.below,
        ),
        shows_words(u, words_of(on, t), v.0),
        shows_picked(u, x.run, x.limit.entries, v.1, 0),
    ensures
        ({
            let chips = u.p.chips as int;
            let list = fed_members(of_first_chip(chips, v.0), of_first_chip(chips, v.1));
            port_is(u, p, chip, OperandMeaning::List(Element::I64, list))
        }),
{
    reveal(tensors_at);
    reveal(of_first_chip);
    let at = FedRun { pick: x.run, has: words_of(on, t) };
    assert(port_feeds(u, p, at, x.limit)) by {
        reveal(port_feeds);
        assert forall|r: ProgramLaunch, i: int| #[trigger]
            u.item(r, i) && u.happened(r) implies r.args.base.contains_key(at.pick.array.buffer)
            && r.args.base.contains_key(at.has.table.buffer) && x.limit.fits(r.args) by {
            lemma_has_base(u, r, x.of, x.a);
            lemma_has_base(u, r, on, t);
            reveal(fits_always);
        }
    }
    reveal(port_is);
    assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies {
        let chips = u.p.chips as int;
        let list = fed_members(of_first_chip(chips, v.0), of_first_chip(chips, v.1));
        let ts = tensors_at(OperandMeaning::List(Element::I64, list), u.start(r), chip, i);
        ts is Some && port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p], i) == ts
    } by {
        lemma_item_fed(u, p, at, x.limit, v, LaunchItem { r, i }, chip);
    }
}

// ---------------------------------------------------------------- Every row
/// What is kept of an argument has the argument's type.
proof fn lemma_kept_type(u: Lowered, chip: int, on: ArgumentNumbers, v: int)
    requires
        keeps_integers(u.p, chip, on, v),
    ensures
        u.p.takes[on.take as int].array.ty.element == on.kept,
{
    reveal(keeps_integers);
}

/// **Number `n` of an array of integers that the program takes is there**, and is one that its type
/// has, in each launch that happened.
proof fn lemma_number_there(u: Lowered, r: ProgramLaunch, on: ArgumentNumbers, t: ArrayIn, n: int)
    requires
        u.happened(r) && on.is_in(u, t) && on.element == on.kept && word_in(on.kept) is Some,
        u.p.takes[on.take as int].array.ty.element == on.kept,
        0 <= n < volume(u.p.takes[on.take as int].array.ty.shape),
    ensures
        number_in(on.read(t), u, r, n) matches HloNum::Int(k) && whole(on.kept, k) == HloNum::Int(
            k,
        ),
{
    let (l, k) = (launch_of(u.k), on.take as int);
    assert(launched(u.p, u.k, r.args, r.m0) && taken_at(u.p, l, r.args, r.m0, k) is Some) by {
        reveal(Lowered::happened);
        reveal(placed);
    }
    lemma_points_to(l, u.p.takes[k].slot, t, r.args, r.m0);
    lemma_argument_there(u.p, u.k, r.args, r.m0, k, n);
    let bytes = element_bytes(r.m0, t.begins(r.args), on.kept, n);
    lemma_word_is_element(u.rd, on.kept, word_in(on.kept)->0, bytes->0);
    lemma_of_its_type(u, on.read(t), r, n);
}

/// **Every row of integers at their places in an argument is known.**
proof fn lemma_placed_known(u: Lowered, x: HloMeaning, on: ArgumentNumbers, t: ArrayIn)
    requires
        is_origin(u.p, x, 0, Origin::Placed(on)) && on.is_in(u, t) && stays_in(u.p, on),
        on.element == on.kept && word_in(on.kept) is Some,
    ensures
        knows_rows(u, x, on.kept),
{
    assert(u.p.takes[on.take as int].array.ty.element == on.kept) by {
        reveal(is_kept);
        let v = choose|v: int| #[trigger] keeps_integers(u.p, 0, on, v);
        lemma_kept_type(u, 0, on, v);
    }
    let place = |i: HloIndex| on.place(i);
    assert(numbers_of(x, u, on.read(t), 0, on.shape@, place)) by {
        reveal(is_placed);
    }
    reveal(knows_rows);
    assert forall|r: ProgramLaunch, i: HloIndex|
        #![trigger (x(u.start(r)).at)(0, i)]
        u.happened(r) && inside(x(u.start(r)).ty.shape, i) implies ((x(u.start(r)).at)(
        0,
        i,
    ) matches HloNum::Int(n) && whole(on.kept, n) == HloNum::Int(n)) by {
        assert(x(u.start(r)).ty.shape == on.shape@ && (x(u.start(r)).at)(0, i) == number_in(
            on.read(t),
            u,
            r,
            place(i),
        )) by {
            reveal(numbers_of);
        }
        assert(0 <= on.place(i) < volume(u.p.takes[on.take as int].array.ty.shape)) by {
            reveal(stays_in);
        }
        lemma_number_there(u, r, on, t, on.place(i));
    }
}

/// **Every row that a word names is known**, whatever the word: each is a row of the array, since a
/// gather takes a number that names none to the nearest one.
proof fn lemma_picked_known(
    u: Lowered,
    x: HloMeaning,
    (of, by): (ArgumentNumbers, ArgumentNumbers),
    (a, t): (ArrayIn, ArrayIn),
)
    requires
        is_origin(u.p, x, 0, Origin::Picked { of, by }),
        of.is_in(u, a) && by.is_in(u, t) && stays_in(u.p, of) && stays_in(u.p, by),
        of.element == of.kept && word_in(of.kept) is Some,
        by.element == Element::I32 && by.kept == Element::I32,
        of.shape@.len() > 0 && of.shape@[0] > 0 && by.shape@.len() == 1,
    ensures
        knows_rows(u, x, of.kept),
{
    assert(u.p.takes[of.take as int].array.ty.element == of.kept
        && u.p.takes[by.take as int].array.ty.element == by.kept) by {
        reveal(is_picked_kept);
        let v = choose|v: (int, int)| #[trigger]
            keeps_integers(u.p, 0, of, v.0) && #[trigger] keeps_integers(u.p, 0, by, v.1);
        lemma_kept_type(u, 0, of, v.0);
        lemma_kept_type(u, 0, by, v.1);
    }
    let to = Ty { element: of.element, shape: by.shape@ + of.shape@.drop_first() };
    reveal(knows_rows);
    assert forall|r: ProgramLaunch, i: HloIndex|
        #![trigger (x(u.start(r)).at)(0, i)]
        u.happened(r) && inside(x(u.start(r)).ty.shape, i) implies ((x(u.start(r)).at)(
        0,
        i,
    ) matches HloNum::Int(n) && whole(of.kept, n) == HloNum::Int(n)) by {
        assert(x(u.start(r)).ty == to) by {
            reveal(is_picked);
        }
        let first = seq![i[0]];
        lemma_row_of(to, (of, by), i, 0);
        assert(0 <= by.place(first) < volume(u.p.takes[by.take as int].array.ty.shape)) by {
            reveal(stays_in);
        }
        lemma_number_there(u, r, by, t, by.place(first));
        let n = number_in(by.read(t), u, r, by.place(first))->Int_0;
        let m = clamped(n, of.shape@[0] as int);
        lemma_row_of(to, (of, by), i, m);
        let k = of.place(i.update(0, m));
        assert(0 <= k < volume(u.p.takes[of.take as int].array.ty.shape)) by {
            reveal(stays_in);
        }
        lemma_number_there(u, r, of, a, k);
        assert((x(u.start(r)).at)(0, i) == number_in(of.read(a), u, r, k)) by {
            reveal(is_nearest_picked);
        }
    }
}

/// **Every row of the fed tokens is a word of the vocabulary**, on every chip: what the first chip
/// takes in is an integer in each row, of a row that no item has too, and the note's
/// `in_vocabulary` is of every integer.
pub(crate) proof fn lemma_every_row(u: Lowered, v: FedValues, m: HloMeaning, vocab: int, rows: u64)
    requires
        in_vocabulary(m, v, u.p.chips as int, vocab, rows as int),
        knows_rows(u, v.leaf, Element::I32) && knows_rows(u, v.has, Element::I32),
        knows_rows(u, v.picks, Element::I64),
        typed_as(v.leaf, Ty { element: Element::I32, shape: seq![rows, 1] }),
        typed_as(v.picks, Ty { element: Element::I64, shape: seq![rows, 1] }),
        typed_as(v.has, Ty { element: Element::I32, shape: seq![rows] }),
    ensures
        tokens_in_every_row(u, m, vocab, rows as int),
{
    reveal(tokens_in_every_row);
    assert forall|r: ProgramLaunch, c: int, i: int|
        #![trigger cell(m(u.start(r)), c, i, 0)]
        u.happened(r) && 0 <= c < u.p.chips && 0 <= i < rows implies (cell(
        m(u.start(r)),
        c,
        i,
        0,
    ) matches HloNum::Int(k) && 0 <= k < vocab) by {
        let w = u.start(r);
        assert(w.chips == u.p.chips) by {
            reveal(world);
        }
        assert((v.leaf)(w).ty.shape == seq![rows, 1u64] && (v.picks)(w).ty.shape == seq![rows, 1u64]
            && (v.has)(w).ty.shape == seq![rows]) by {
            reveal(typed_as);
        }
        let (one, two) = (seq![i], seq![i, 0int]);
        assert(inside(seq![rows], one) && inside(seq![rows, 1u64], two)) by {
            reveal(inside);
        }
        assert(((v.has)(w).at)(0, one) is Int && ((v.leaf)(w).at)(0, two) is Int && ((v.picks)(
            w,
        ).at)(0, two) is Int) by {
            reveal(knows_rows);
        }
        let n = taken_in(v, w, 0, i);
        assert(n is Int && whole(Element::I64, n->Int_0) == n) by {
            reveal(knows_rows);
        }
        reveal(in_vocabulary);
    }
}

// ---------------------------------------------------------------- What a token names
/// An item that has its inputs has both operands of the fed word.
proof fn lemma_both_known(
    u: Lowered,
    chip: int,
    (p, q): (int, int),
    v: FedValues,
    r: ProgramLaunch,
    i: int,
)
    requires
        ({
            let xs = feed_operands(u.p.chips as int, v);
            port_is(u, p, chip, xs[0]) && port_is(u, q, chip, xs[1])
        }),
        u.happened(r) && u.item(r, i),
    ensures
        all_known(feed_operands(u.p.chips as int, v), u.start(r), chip, i),
{
    reveal(tensors_at);
    let (xs, w) = (feed_operands(u.p.chips as int, v), u.start(r));
    assert(tensors_at(xs[0], w, chip, i) is Some && tensors_at(xs[1], w, chip, i) is Some) by {
        reveal(port_is);
    }
    reveal(all_known);
    assert forall|a: int| 0 <= a < xs.len() implies #[trigger] tensors_at(
        xs[a],
        w,
        chip,
        i,
    ) is Some by {
        assert(a == 0 || a == 1);
    }
}

/// The token of item `i` of run `r` is a word of the vocabulary on every chip, by what the two
/// ports give on chip `chip`.
proof fn lemma_fed_word_here(
    u: Lowered,
    chip: int,
    (p, q): (int, int),
    v: FedValues,
    m: HloMeaning,
    (vocab, rows): (int, u64),
    (r, i): (ProgramLaunch, int),
)
    requires
        ({
            let xs = feed_operands(u.p.chips as int, v);
            port_is(u, p, chip, xs[0]) && port_is(u, q, chip, xs[1])
        }),
        in_vocabulary(m, v, u.p.chips as int, vocab, rows as int),
        fewer_items(u, rows as int),
        typed_as(v.leaf, Ty { element: Element::I32, shape: seq![rows, 1] }),
        typed_as(v.picks, Ty { element: Element::I64, shape: seq![rows, 1] }),
        u.happened(r) && u.item(r, i),
    ensures
        i < rows,
        forall|c: int|
            0 <= c < u.p.chips ==> (#[trigger] cell(m(u.start(r)), c, i, 0) matches HloNum::Int(k)
                && 0 <= k < vocab),
{
    lemma_both_known(u, chip, (p, q), v, r, i);
    lemma_feed_operands(u.p.chips as int, v, u.start(r), chip, i, rows);
    assert(i < rows) by {
        reveal(fewer_items);
    }
    reveal(in_vocabulary);
}

/// **On every chip a token names a row of a table with a row for each of the vocabulary.** The two
/// ports, read on any one chip, give that what the first chip takes in is an integer of its type,
/// and then the note's `in_vocabulary` says the rest.
pub(crate) proof fn lemma_fed_names_rows(
    u: Lowered,
    chip: int,
    (p, q): (int, int),
    v: FedValues,
    m: HloMeaning,
    vocab: int,
    rows: u64,
)
    requires
        ({
            let xs = feed_operands(u.p.chips as int, v);
            port_is(u, p, chip, xs[0]) && port_is(u, q, chip, xs[1])
        }),
        in_vocabulary(m, v, u.p.chips as int, vocab, rows as int),
        fewer_items(u, rows as int),
        typed_as(v.leaf, Ty { element: Element::I32, shape: seq![rows, 1] }),
        typed_as(v.picks, Ty { element: Element::I64, shape: seq![rows, 1] }),
        typed_as(m, Ty { element: Element::I32, shape: seq![rows, 1] }),
    ensures
        forall|c: int| 0 <= c < u.p.chips ==> #[trigger] names_rows(u, c, m, vocab),
{
    let chips = u.p.chips as int;
    assert forall|c: int| 0 <= c < chips implies #[trigger] names_rows(u, c, m, vocab) by {
        assert forall|r: ProgramLaunch, i: int|
            u.happened(r) && #[trigger] u.item(r, i) implies names_rows_of(
            m(u.start(r)),
            vocab,
            c,
            i,
        ) by {
            let w = u.start(r);
            lemma_fed_word_here(u, chip, (p, q), v, m, (vocab, rows), (r, i));
            assert(cell(m(w), c, i, 0) matches HloNum::Int(k) && 0 <= k < vocab);
            assert(m(w).ty.shape == seq![rows, 1u64]) by {
                reveal(typed_as);
            }
            reveal(names_rows_of);
        }
        reveal(names_rows);
    }
}

} // verus!
