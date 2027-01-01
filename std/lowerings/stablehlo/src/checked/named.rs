//! **The row numbers that a port reads name rows of the table that they are looked up in**
//! (`check_named`): the contract asks it of each launch, as two facts about the words of the port
//! (`int_pre`), that each is 0 or more and that each is less than the table's rows. A lookup among
//! the bits of numbers needs it ([`super::made`]): where a number names no row the text gives the
//! integer 0, and nobody says that this is the bits of zero.
//!
//! Where the array lies is not asked here. That the numbers are the port's is what
//! `ports::check_port` shows (`port_is`), and the port's numbers are its words.
use super::asked::{is_number, Asked, No};
#[cfg(verus_keep_ghost)]
use super::blocks::{has_types, lemma_has_types};
use super::held::{NodesAsked, PortAsked, PortRead};
#[cfg(verus_keep_ghost)]
use super::held::{lemma_unit, HeldAgainst};
#[cfg(verus_keep_ghost)]
use super::note::ModuleValues;
#[cfg(verus_keep_ghost)]
use super::noted::names_rows;
#[cfg(verus_keep_ghost)]
use super::ports::port_is;
#[cfg(verus_keep_ghost)]
use super::tables::reads_codecs;
#[cfg(verus_keep_ghost)]
use crate::compose::dense::rows::{reads_columns, run_of_columns};
use crate::compose::dense::rows::whole_steps;
use crate::compose::dense::{stands, Columns, Stands, Starts};
use crate::compose::formats::{bytes, format_of};
#[cfg(verus_keep_ghost)]
use crate::compose::formats::names_format;
use crate::compose::sums::{equal_sums, kind_number};
use crate::emit::OperatorInput;
use crate::ir::{is_float, Element};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, wire::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::ArrayIn, compose::*, outputs::as_port, ports::*, read_as::names_rows_of, rows::*,
    words::*,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::decodes_word;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::{ContractWire, RegisteredSpecWire};
use coral_plan_schema::data::{AssertWire, LinearWire, PortWire, VarWire, WordKindWire, WordWire};
use coral_plan_schema::ids::BufferIxWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{no_codecs, CodecId};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- One word an item
/// Item `i` has word `first + i * step` of the buffer.
#[derive(Clone, Copy)]
pub(super) struct ItemWords {
    /// The buffer.
    pub buffer: BufferIxWire,
    /// How a word is read.
    pub kind: WordKindWire,
    /// The word of item 0.
    pub first: i64,
    /// From item to item.
    pub step: i64,
}

impl ItemWords {
    /// The word of item `i`, as the buffer's own number of it.
    pub(super) open spec fn at(self, i: int) -> int {
        self.first + self.step * i
    }

    /// The words that lie so many behind these.
    pub(super) open spec fn behind(self, q: int) -> ItemWords {
        ItemWords { first: (self.first + q) as i64, ..self }
    }

    /// What it is, where memory has it.
    pub(super) open spec fn value(self, m: Mem, args: Args, i: int) -> Option<int> {
        let (b, k) = (BufferId(self.buffer.0 as nat), read_word_kind(self.kind));
        if args.base.contains_key(b) {
            match read_bytes(
                m,
                addr_plus(args.base[b], word_width(k) * self.at(i)),
                word_width(k),
            ) {
                Some(bs) => Some(decode_word(k, bs)),
                None => None,
            }
        } else {
            None
        }
    }

    /// [`Self::behind`], where the buffer's own numbers reach so far.
    pub(super) fn words_behind(self, q: i64) -> (r: Option<ItemWords>)
        ensures
            r matches Some(w) ==> w == self.behind(q as int) && self.first + q <= i64::MAX,
    {
        let first = self.first.checked_add(q)?;
        Some(ItemWords { first, ..self })
    }

    /// Whether `w` is that word, at a point whose one coordinate is the item.
    fn is_word(&self, w: &WordWire) -> (r: bool)
        ensures
            r ==> forall|m: Mem, args: Args, i: int| #[trigger]
                word_value(m, args, seq![i], read_word(*w)) == self.value(m, args, i),
    {
        let l = &w.index;
        if w.buffer.0 != self.buffer.0 || kind_number(&w.kind) != kind_number(&self.kind)
            || l.constant != self.first || !l.stride_terms.is_empty() || l.terms.len() != 1 {
            return false;
        }
        let by_item = match &l.terms[0].1 {
            VarWire::Dim(d) => *d == 0,
            _ => false,
        };
        if !by_item || l.terms[0].0 != self.step {
            return false;
        }
        proof {
            assert forall|m: Mem, args: Args, i: int| #[trigger]
                word_value(m, args, seq![i], read_word(*w)) == self.value(m, args, i) by {
                reveal_with_fuel(sum_terms, 2);
                reveal_with_fuel(sum_strides, 1);
                let index = read_linear(*l);
                assert(index.terms[0] == (self.step as int, Var::Dim(DimId(0))));
                assert(var_val(args, seq![i], index.terms[0].1) == Some(i));
                assert(eval_linear(args, seq![i], index) == Some(self.at(i)));
            }
        }
        true
    }
}

/// Item `i` is one of as many as the sum says.
pub(super) open spec fn is_counted(items: Linear, args: Args, i: int) -> bool {
    eval_linear(args, Seq::empty(), items) matches Some(n) && 0 <= i < n
}

/// A sum that has a value where there is no coordinate has the same at every point.
proof fn lemma_no_coordinate(args: Args, pt: Point, l: Linear)
    requires
        eval_linear(args, Seq::empty(), l) is Some,
    ensures
        eval_linear(args, pt, l) == eval_linear(args, Seq::empty(), l),
{
    lemma_first_terms(args, pt, l.terms, l.terms.len());
    lemma_first_strides(args, pt, l.stride_terms, l.stride_terms.len());
}

/// The first `n` of its terms have.
proof fn lemma_first_terms(args: Args, pt: Point, ts: Seq<(int, Var)>, n: nat)
    requires
        n <= ts.len(),
        sum_terms(args, Seq::empty(), ts, n) is Some,
    ensures
        sum_terms(args, pt, ts, n) == sum_terms(args, Seq::empty(), ts, n),
    decreases n,
{
    if n > 0 {
        lemma_first_terms(args, pt, ts, (n - 1) as nat);
        assert(var_val(args, Seq::empty(), ts[n - 1].1) is Some);
    }
}

/// And it has no term by a coordinate.
proof fn lemma_first_strides(args: Args, pt: Point, ss: Seq<(DimId, ParamId)>, n: nat)
    requires
        n <= ss.len(),
        sum_strides(args, Seq::empty(), ss, n) is Some,
    ensures
        sum_strides(args, pt, ss, n) == sum_strides(args, Seq::empty(), ss, n),
    decreases n,
{
    if n > 0 {
        assert(var_val(args, Seq::empty(), Var::Dim(ss[n - 1].0)) is None);
    }
}

// ---------------------------------------------------------------- What the facts say of it
/// Which side of its range a fact says of a word.
#[derive(Clone, Copy)]
pub(super) enum Side {
    /// It is so many or more.
    Least(u32),
    /// It is less than so many.
    Below(u64),
}

impl Side {
    /// The number is on the right side.
    pub(super) open spec fn of(self, n: int) -> bool {
        match self {
            Side::Least(least) => least <= n,
            Side::Below(rows) => n < rows,
        }
    }
}

/// Memory has each item's word, on the right side.
pub(super) open spec fn is_kept(
    w: ItemWords,
    items: Linear,
    side: Side,
    m: Mem,
    args: Args,
) -> bool {
    forall|i: int|
        is_counted(items, args, i) ==> (#[trigger] w.value(m, args, i) matches Some(n) && side.of(
            n,
        ))
}

/// Whether the fact says so: `x + k >= 0` or `k - x >= 0`, of the word `x` of each item.
fn says(f: &AssertWire, w: &ItemWords, items: &LinearWire, side: Side) -> (r: bool)
    ensures
        r ==> forall|m: Mem, args: Args|
            #![trigger holds(no_codecs(), m, args, IMap::empty(), read_assert(*f), IMap::empty())]
            holds(no_codecs(), m, args, IMap::empty(), read_assert(*f), IMap::empty()) ==> is_kept(
                *w,
                read_linear(*items),
                side,
                m,
                args,
            ),
{
    let (rank, bounds, guards, conclusion) = match f {
        AssertWire::AllHold { rank, bounds, guards, conclusion } => (
            rank,
            bounds,
            guards,
            conclusion,
        ),
        _ => return false,
    };
    let l = &conclusion.linear;
    if *rank != 1 || bounds.len() != 1 || !guards.is_empty() || !l.terms.is_empty()
        || !l.stride_terms.is_empty() || conclusion.words.len() != 1 {
        return false;
    }
    let factor = conclusion.words[0].0;
    let right = match side {
        Side::Least(least) => factor == 1 && l.constant <= -(least as i64),
        Side::Below(rows) => factor == -1 && (l.constant < 0 || (l.constant as u64) < rows),
    };
    if !right || !equal_sums(&bounds[0], items) || !w.is_word(&conclusion.words[0].1) {
        return false;
    }
    proof {
        assert forall|m: Mem, args: Args|
            #![trigger holds(no_codecs(), m, args, IMap::empty(), read_assert(*f), IMap::empty())]
            holds(
                no_codecs(),
                m,
                args,
                IMap::empty(),
                read_assert(*f),
                IMap::empty(),
            ) implies is_kept(*w, read_linear(*items), side, m, args) by {
            assert forall|i: int| is_counted(read_linear(*items), args, i) implies (
            #[trigger] w.value(m, args, i) matches Some(n) && side.of(n)) by {
                lemma_says(*f, *w, *items, side, (m, args, i));
            }
        }
    }
    true
}

/// A sum of a number and one word, that or its negative.
proof fn lemma_one_word(m: Mem, args: Args, pt: Point, a: Affine)
    requires
        a.words.len() == 1 && a.linear.terms.len() == 0 && a.linear.stride_terms.len() == 0,
        a.words[0].0 == 1 || a.words[0].0 == -1,
    ensures
        eval_affine(m, args, pt, a) == match word_value(m, args, pt, a.words[0].1) {
            Some(x) => Some(
                a.linear.constant + if a.words[0].0 == 1 {
                    x
                } else {
                    -x
                },
            ),
            None => None,
        },
{
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 2);
    if let Some(x) = word_value(m, args, pt, a.words[0].1) {
        lemma_mul_basics(x);
        lemma_mul_unary_negation(1, x);
    }
}

/// Such a fact at item `i`.
proof fn lemma_says(
    f: AssertWire,
    w: ItemWords,
    items: LinearWire,
    side: Side,
    at: (Mem, Args, int),
)
    requires
        f matches AssertWire::AllHold { rank, bounds, guards, conclusion: c } && rank == 1
            && bounds@.len() == 1 && guards@.len() == 0 && c.words@.len() == 1
            && c.linear.terms@.len() == 0 && c.linear.stride_terms@.len() == 0 && read_linear(
            bounds@[0],
        ) == read_linear(items) && word_value(at.0, at.1, seq![at.2], read_word(c.words@[0].1))
            == w.value(at.0, at.1, at.2) && match side {
            Side::Least(least) => c.words@[0].0 == 1 && c.linear.constant <= -least,
            Side::Below(rows) => c.words@[0].0 == -1 && c.linear.constant < rows,
        },
        holds(no_codecs(), at.0, at.1, IMap::empty(), read_assert(f), IMap::empty()),
        is_counted(read_linear(items), at.1, at.2),
    ensures
        w.value(at.0, at.1, at.2) matches Some(n) && side.of(n),
{
    let (m, args, i) = at;
    reveal(read_assert);
    if let MemAssert::AllHold { rank, bounds, guards, conclusion } = read_assert(f) {
        let pt: Point = seq![i];
        assert(bounds.len() == 1 && bounds[0] == read_linear(items));
        lemma_no_coordinate(args, pt, bounds[0]);
        assert(in_box(args, pt, rank, bounds));
        assert(guards_hold(m, args, pt, guards));
        assert(eval_affine(m, args, pt, conclusion) matches Some(c) && c >= 0);
        assert(conclusion.words.len() == 1 && conclusion.linear.terms.len() == 0
            && conclusion.linear.stride_terms.len() == 0);
        lemma_one_word(m, args, pt, conclusion);
    }
}

/// Whether one of the facts says so.
pub(super) fn is_said(facts: &[AssertWire], w: &ItemWords, items: &LinearWire, side: Side) -> (r:
    bool)
    ensures
        r ==> forall|m: Mem, args: Args| #[trigger]
            ints_hold(read_asserts(facts@), m, args) ==> is_kept(
                *w,
                read_linear(*items),
                side,
                m,
                args,
            ),
{
    let mut k: usize = 0;
    while k < facts.len()
        invariant
            k <= facts@.len(),
        decreases facts@.len() - k,
    {
        if says(&facts[k], w, items, side) {
            proof {
                let all = read_asserts(facts@);
                assert(all[k as int] == read_assert(facts@[k as int]));
            }
            return true;
        }
        k += 1;
    }
    false
}

// ---------------------------------------------------------------- The port's numbers are its words
/// How the words of an integer type are read, where a contract has such words.
fn words_of(e: Element) -> (r: Option<WordKindWire>)
    ensures
        r matches Some(k) ==> word_in(e) == Some(read_word_kind(k)) && word_width(read_word_kind(k))
            == width(e),
{
    match e {
        Element::I32 => Some(WordKindWire::I32),
        Element::U32 => Some(WordKindWire::U32),
        Element::I64 => Some(WordKindWire::I64),
        _ => None,
    }
}

/// **Port `p` has one row an item, whose first number is the item's word**: what is found. The rows
/// are counted from the first item's own, wherever in its buffer that begins: what lies before it
/// need not be whole rows of this width.
pub(super) open spec fn is_item_word(
    c: ContractWire,
    codecs: Seq<RegisteredSpecWire>,
    p: PortWire,
    w: ItemWords,
    (at, e): (Columns, Element),
) -> bool {
    let (view, items) = (read_view(p.view), read_linear(c.items.linear));
    let n = p.view.codec as int;
    &&& p.pin is None && p.zero@.len() == 0 && c.items.words@.len() == 0
    &&& forall|m: Mem, args: Args, i: int| #[trigger]
        eval_affine(m, args, seq![i], read_affine(p.members)) == Some(1int)
    &&& view.bounds.len() == 3 && view.bounds[0] == items && view.cells.len() == 1
    &&& view.cells[0].dtype.width == width(e) && view.cells[0].buffer == BufferId(w.buffer.0 as nat)
    &&& n < codecs.len() && names_format(codecs[n].id@, e) && view.codec == CodecId(n as nat)
    &&& reads_columns(view, at, false, w.first * width(e)) && at.count > 0
    &&& at.row == 0 && at.first == 0 && w.step == at.width && w.first >= 0
    &&& word_in(e) == Some(read_word_kind(w.kind)) && word_width(read_word_kind(w.kind)) == width(e)
}

/// **The facts keep each item's word to one side**, in each launch of the contract.
pub(super) open spec fn facts_keep(c: ContractWire, w: ItemWords, side: Side) -> bool {
    forall|m: Mem, args: Args| #[trigger]
        ints_hold(read_asserts(c.events@[0].int_pre@), m, args) ==> is_kept(
            w,
            read_linear(c.items.linear),
            side,
            m,
            args,
        )
}

/// **Port `p` is one word an item, and the facts keep it to the rows of a table**: what is found.
spec fn is_named(
    c: ContractWire,
    codecs: Seq<RegisteredSpecWire>,
    p: PortWire,
    w: ItemWords,
    (at, e): (Columns, Element),
    rows: u64,
) -> bool {
    &&& is_item_word(c, codecs, p, w, (at, e)) && at.count == 1
    &&& facts_keep(c, w, Side::Least(0)) && facts_keep(c, w, Side::Below(rows))
}

/// The first word of each item of the port, if it has a row of whole numbers for each.
pub(super) fn find_words(asked: Asked<'_>, port: &PortWire) -> (r: Result<
    (ItemWords, Columns, Element),
    No,
>)
    requires
        asked.right(),
    ensures
        r matches Ok(x) ==> is_item_word(*asked.contract, asked.codecs@, *port, x.0, (x.1, x.2)),
{
    let (items, view) = (&asked.contract.items, &port.view);
    if port.pin.is_some() || !port.zero.is_empty() || !port.members.words.is_empty() || !is_number(
        &port.members.linear,
        1,
    ) {
        return Err("whole numbers of a port that has not one member for each item");
    }
    if !items.words.is_empty() || view.bounds.len() != 3 || !equal_sums(
        &view.bounds[0],
        &items.linear,
    ) {
        return Err("whole numbers of another number of items");
    }
    let other = "whole numbers that are not a row for each item";
    if view.cells.len() != 1 {
        return Err(other);
    }
    // The first item's row begins at the view's own first byte.

    let start = view.cells[0].offset.linear.constant;
    let c = match stands(view, &items.linear, Starts { array: start, table: 0 })? {
        Stands::Rows(c) => c,
        _ => return Err(other),
    };
    if c.count == 0 || c.row != 0 || c.first != 0 {
        return Err(other);
    }
    let Some(e) = format_of(asked.codecs, view.codec) else {
        return Err("a format that no program has");
    };
    let Some(kind) = words_of(e) else {
        return Err("numbers in a format that no fact speaks of");
    };
    if view.cells[0].width != bytes(e) {
        return Err("whole numbers of another width than their format");
    }
    let Some(first) = whole_steps(start, bytes(e)) else {
        return Err("whole numbers that begin inside a word");
    };
    if c.width > i64::MAX as u64 {
        return Err("whole numbers past every place");
    }
    let w = ItemWords {
        buffer: view.cells[0].buffer,
        kind,
        first: first as i64,
        step: c.width as i64,
    };
    proof {
        reveal(read_view);
        assert forall|m: Mem, args: Args, i: int| #[trigger]
            eval_affine(m, args, seq![i], read_affine(port.members)) == Some(1int) by {
            reveal_with_fuel(sum_words, 1);
            assert(eval_linear(args, seq![i], read_linear(port.members.linear)) == Some(1int));
        }
    }
    Ok((w, c, e))
}

/// Whether the facts say of the port's words that they name rows of a table of so many.
fn find_named(asked: Asked<'_>, port: &PortWire, rows: u64) -> (r: Result<
    Ghost<(ItemWords, Columns, Element)>,
    No,
>)
    requires
        asked.right(),
    ensures
        r matches Ok(x) ==> is_named(
            *asked.contract,
            asked.codecs@,
            *port,
            x@.0,
            (x@.1, x@.2),
            rows,
        ),
{
    let (w, c, e) = find_words(asked, port)?;
    if c.count != 1 {
        return Err("row numbers that are not one for each item");
    }
    let items = &asked.contract.items.linear;
    if !is_said(asked.facts, &w, items, Side::Least(0)) || !is_said(
        asked.facts,
        &w,
        items,
        Side::Below(rows),
    ) {
        return Err("row numbers of which the contract does not say that they name rows");
    }
    Ok(Ghost((w, c, e)))
}

/// The port stands in the run of its words, and has the item.
pub(super) proof fn lemma_port_stands(
    c: ContractWire,
    codecs: Seq<RegisteredSpecWire>,
    p: PortWire,
    w: ItemWords,
    of: (Columns, Element),
    rd: ByteReading,
    (args, i): (Args, int),
)
    requires
        is_item_word(c, codecs, p, w, of) && reads_codecs(rd, codecs),
        is_counted(read_linear(c.items.linear), args, i),
    ensures
        ({
            let run = run_of_columns(read_view(p.view), of.0, false, of.1, w.first * width(of.1));
            &&& stands_in(read_port(p), rd, run) && has_item(read_port(p), args, i)
            &&& decodes_word(rd.codecs, (rd.codec)(of.1), read_word_kind(w.kind))
        }),
{
    let (port, view, e) = (read_port(p), read_view(p.view), of.1);
    let run = run_of_columns(view, of.0, false, e, w.first * width(e));
    reveal(read_port);
    lemma_no_pin();
    assert(port.view == view && port.members == read_affine(p.members) && port.zero.len() == 0);
    assert((rd.codec)(e) == view.codec && decodes_word(
        rd.codecs,
        view.codec,
        read_word_kind(w.kind),
    )) by {
        reveal(reads_codecs);
        assert(names_format(codecs[p.view.codec as int].id@, e));
    }
    assert(stands_in(port, rd, run)) by {
        reveal(reads_columns);
        assert(stands_in(as_port(view), rd, run));
        reveal(stands_in);
        assert forall|m: Mem, args: Args, i: int| #[trigger]
            member_count(m, args, port, i) == 1 by {
            assert(eval_affine(m, args, seq![i], port.members) == Some(1int));
        }
    }
    assert(has_item(port, args, i)) by {
        reveal(has_item);
        assert forall|x: int| #[trigger] in_items(view, args, point_of(i, x)) by {
            lemma_no_coordinate(args, point_of(i, x), read_linear(c.items.linear));
        }
    }
}

/// The bytes of number `q` of a run's row are those of the item's word that many behind its first.
pub(super) proof fn lemma_same_bytes(w: ItemWords, run: RowRun, q: int, m: Mem, args: Args, i: int)
    requires
        run.array == (ArrayIn {
            buffer: BufferId(w.buffer.0 as nat),
            start: w.first * width(run.array.element),
            element: run.array.element,
        }),
        word_width(read_word_kind(w.kind)) == width(run.array.element),
        i64::MIN <= w.first + q <= i64::MAX,
        w.behind(q).at(i) == w.first + number_at(run, i, q),
        w.behind(q).value(m, args, i) is Some,
    ensures
        bytes_in(run, m, args, i, q) matches Some(bs) && bs.len() == word_width(
            read_word_kind(w.kind),
        ) && w.behind(q).value(m, args, i) == Some(decode_word(read_word_kind(w.kind), bs)),
{
    let (k, place) = (read_word_kind(w.kind), number_at(run, i, q));
    let base = args.base[BufferId(w.buffer.0 as nat)];
    let size = width(run.array.element) as int;
    assert(w.first * size + place * size == word_width(k) * w.behind(q).at(i)) by {
        lemma_mul_is_distributive_add_other_way(size, w.first as int, place);
        lemma_mul_is_commutative(w.behind(q).at(i), size);
    }
    assert(addr_plus(addr_plus(base, w.first * size), place * size) == addr_plus(
        base,
        word_width(k) * w.behind(q).at(i),
    ));
    assert(bytes_in(run, m, args, i, q) == read_bytes(
        m,
        addr_plus(base, word_width(k) * w.behind(q).at(i)),
        word_width(k),
    ));
}

/// Number `q` that the contract has of item `i` at a port of 32-bit words is what its four bytes in
/// the port's run are, so it is one of 32 bits.
proof fn lemma_number_read(
    (c, codecs): (ContractWire, Seq<RegisteredSpecWire>),
    p: PortWire,
    w: ItemWords,
    of: (Columns, Element),
    rd: ByteReading,
    q: int,
    at: (Mem, Args, int),
)
    requires
        is_item_word(c, codecs, p, w, of) && reads_codecs(rd, codecs),
        of.1 is U32 && 0 <= q < of.0.count,
        is_counted(read_linear(c.items.linear), at.1, at.2),
        at.1.base.contains_key(BufferId(w.buffer.0 as nat)),
        port_tensors(rd.codecs, at.0, at.1, read_port(p), at.2) is Some,
    ensures
        ({
            let ts = port_tensors(rd.codecs, at.0, at.1, read_port(p), at.2)->0;
            let run = run_of_columns(read_view(p.view), of.0, false, of.1, w.first * width(of.1));
            let bs = bytes_in(run, at.0, at.1, at.2, q)->0;
            &&& ts.len() == 1 && ts[0].len() == of.0.count
            &&& bs.len() == 4 && ts[0][q] == decode_word(WordKind::U32, bs) as real
        }),
{
    let ((m, args, i), port, e) = (at, read_port(p), of.1);
    let run = run_of_columns(read_view(p.view), of.0, false, e, w.first * width(e));
    lemma_port_stands(c, codecs, p, w, of, rd, (args, i));
    lemma_port_reads(rd, m, args, port, run, i);
    assert(bytes_in(run, m, args, i, q) is Some) by {
        reveal(run_known);
    }
    let bs = bytes_in(run, m, args, i, q)->0;
    assert(run_of(rd, run, m, args, i).len() == run.count && run_of(rd, run, m, args, i)[q]
        == real_of(float_of(rd, e, bs))) by {
        reveal(run_of);
    }
    assert(bs.len() == 4);
    assert(float_of(rd, e, bs) == HloNum::Real(decode_word(WordKind::U32, bs) as real)) by {
        reveal(decodes_word);
    }
}

/// The four bytes of number `q` in a run of rows are the item's word that many behind its first.
proof fn lemma_word_found(w: ItemWords, run: RowRun, q: int, m: Mem, args: Args, i: int)
    requires
        run.array == (ArrayIn {
            buffer: BufferId(w.buffer.0 as nat),
            start: w.first * width(run.array.element),
            element: run.array.element,
        }),
        run.row == 0 && run.first == 0 && run.width == w.step && !run.shared,
        word_width(read_word_kind(w.kind)) == width(run.array.element),
        i64::MIN <= w.first + q <= i64::MAX,
        w.behind(q).value(m, args, i) is Some,
    ensures
        bytes_in(run, m, args, i, q) is Some,
        w.behind(q).value(m, args, i) == Some(
            decode_word(read_word_kind(w.kind), bytes_in(run, m, args, i, q)->0),
        ),
{
    assert(w.behind(q).at(i) == w.first + number_at(run, i, q)) by {
        lemma_mul_is_commutative(w.step as int, i);
    }
    lemma_same_bytes(w, run, q, m, args, i);
}

/// **And it is the item's word that many behind its first.**
pub(super) proof fn lemma_number_there(
    (c, codecs): (ContractWire, Seq<RegisteredSpecWire>),
    p: PortWire,
    w: ItemWords,
    of: (Columns, Element),
    rd: ByteReading,
    q: int,
    at: (Mem, Args, int),
)
    requires
        is_item_word(c, codecs, p, w, of) && reads_codecs(rd, codecs),
        of.1 is U32 && 0 <= q < of.0.count && w.first + q <= i64::MAX,
        is_counted(read_linear(c.items.linear), at.1, at.2),
        at.1.base.contains_key(BufferId(w.buffer.0 as nat)),
        port_tensors(rd.codecs, at.0, at.1, read_port(p), at.2) is Some,
    ensures
        ({
            let ts = port_tensors(rd.codecs, at.0, at.1, read_port(p), at.2)->0;
            &&& ts.len() == 1 && ts[0].len() == of.0.count
            &&& 0real <= ts[0][q] < 4294967296real
            &&& w.behind(q).value(at.0, at.1, at.2) matches Some(n) ==> ts[0][q] == n as real
        }),
{
    lemma_number_read((c, codecs), p, w, of, rd, q, at);
    let (m, args, i) = at;
    if w.behind(q).value(m, args, i) is Some {
        let run = run_of_columns(read_view(p.view), of.0, false, of.1, w.first * width(of.1));
        lemma_word_found(w, run, q, m, args, i);
    }
}

/// The one number that the contract has of item `i` at the port is the item's word.
proof fn lemma_number_is_word(
    (c, codecs): (ContractWire, Seq<RegisteredSpecWire>),
    p: PortWire,
    w: ItemWords,
    of: (Columns, Element),
    rows: u64,
    rd: ByteReading,
    at: (Mem, Args, int),
)
    requires
        is_named(c, codecs, p, w, of, rows) && reads_codecs(rd, codecs),
        ints_hold(read_asserts(c.events@[0].int_pre@), at.0, at.1),
        is_counted(read_linear(c.items.linear), at.1, at.2),
        port_tensors(rd.codecs, at.0, at.1, read_port(p), at.2) is Some,
    ensures
        w.value(at.0, at.1, at.2) matches Some(n) && 0 <= n < rows && port_tensors(
            rd.codecs,
            at.0,
            at.1,
            read_port(p),
            at.2,
        ) == Some(seq![seq![n as real]]),
{
    let ((m, args, i), port, e) = (at, read_port(p), of.1);
    let run = run_of_columns(read_view(p.view), of.0, false, e, w.first * width(e));
    lemma_port_stands(c, codecs, p, w, of, rd, (args, i));
    assert(w.value(m, args, i) matches Some(n) && Side::Least(0).of(n) && Side::Below(rows).of(n));
    assert(w.at(i) == w.first + number_at(run, i, 0)) by {
        lemma_mul_is_commutative(w.step as int, i);
    }
    assert(w.behind(0) == w);
    lemma_same_bytes(w, run, 0, m, args, i);
    lemma_port_reads(rd, m, args, port, run, i);
    let (bs, n) = (bytes_in(run, m, args, i, 0)->0, w.value(m, args, i)->0);
    assert(float_of(rd, e, bs) == HloNum::Real(n as real)) by {
        reveal(decodes_word);
    }
    assert(run_of(rd, run, m, args, i) =~= seq![n as real]) by {
        reveal(run_of);
    }
}

/// A row of integers whose one number is such a one names a row.
proof fn lemma_one_named(x: HloMeaning, w: RunStart, (c, i): (int, int), n: int, rows: int)
    requires
        tensors_at(OperandMeaning::Rows(x), w, c, i) == Some(seq![seq![n as real]]),
        !float_format(x(w).ty.element) && 0 <= n < rows,
    ensures
        names_rows_of(x(w), rows, c, i),
{
    reveal(tensors_at);
    let v = x(w);
    let row = row_of(v, c, i);
    assert(is_row(v, c, i) && row == seq![n as real]) by {
        reveal(tensor_of);
        assert(seq![row][0] == seq![seq![n as real]][0]);
    }
    reveal(names_rows_of);
    assert forall|q: int| 0 <= q < v.ty.shape[1] implies (#[trigger] cell(
        v,
        c,
        i,
        q,
    ) matches HloNum::Int(k) && 0 <= k < rows) by {
        assert(row.len() == v.ty.shape[1] && row[q] == real_of(cell(v, c, i, q))) by {
            reveal(row_of);
        }
        assert(is_known(v.ty.element, cell(v, c, i, q))) by {
            reveal(is_row);
        }
        assert(q == 0 && row[0] == n as real);
    }
}

/// **An integer value that is such a port names rows.**
proof fn lemma_named(
    u: Lowered,
    c: ContractWire,
    codecs: Seq<RegisteredSpecWire>,
    (p, chip): (int, int),
    found: (ItemWords, Columns, Element),
    rows: u64,
    (x, to): (HloMeaning, Ty),
)
    requires
        u.k == read_contract(c) && c.events@.len() > 0,
        u.rd.codecs == u.sem.codecs && reads_codecs(u.rd, codecs),
        0 <= p < c.inputs@.len(),
        is_named(c, codecs, c.inputs@[p], found.0, (found.1, found.2), rows),
        port_is(u, p, chip, OperandMeaning::Rows(x)),
        typed_as(x, to) && !float_format(to.element),
    ensures
        names_rows(u, chip, x, rows as int),
{
    reveal(tensors_at);
    let port = c.inputs@[p];
    assert(u.k.inputs[p] == read_port(port) && u.k.items == read_affine(c.items)
        && u.k.events[0].int_pre == read_asserts(c.events@[0].int_pre@)) by {
        reveal(read_contract);
        reveal(read_event);
    }
    reveal(names_rows);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && #[trigger] u.item(r, i) implies names_rows_of(
        x(u.start(r)),
        rows as int,
        chip,
        i,
    ) by {
        assert(ints_hold(u.k.events[0].int_pre, r.m0, r.args)) by {
            reveal(Lowered::happened);
        }
        assert(is_counted(read_linear(c.items.linear), r.args, i)) by {
            reveal_with_fuel(sum_words, 1);
            assert(u.k.items.words.len() == 0);
        }
        let ts = tensors_at(OperandMeaning::Rows(x), u.start(r), chip, i);
        assert(ts is Some && port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p], i) == ts) by {
            reveal(port_is);
        }
        let of = (found.1, found.2);
        lemma_number_is_word((c, codecs), port, found.0, of, rows, u.rd, (r.m0, r.args, i));
        assert(x(u.start(r)).ty == to) by {
            reveal(typed_as);
        }
        let n = found.0.value(r.m0, r.args, i)->0;
        lemma_one_named(x, u.start(r), (chip, i), n, rows as int);
    }
}

// ---------------------------------------------------------------- What is asked of the port
/// **What is asked of a port stands** once the port reads the operand, in each unit that this is,
/// and every row is known where the operand asks for it.
#[verifier::opaque]
pub(crate) open spec fn is_answered(h: HeldAgainst, ask: PortAsked) -> bool {
    forall|u: Lowered| #[trigger]
        h.is_unit(u) && port_is(u, ask.port as int, ask.chip as int, ask.read.meaning(h.f.values()))
            && ask.read.in_every_row(u, h.f.values()) ==> ask.stands(u, h.f.values())
}

/// **Whether the row numbers that are asked for name rows of their table**, by the contract's
/// facts. Of an operand that is no row numbers nothing is asked here.
pub(crate) fn check_named(x: NodesAsked<'_>, ask: &PortAsked) -> (r: Result<(), No>)
    requires
        x.right() && ask.port < x.asked.contract.inputs@.len(),
    ensures
        r is Ok ==> is_answered(x.held(), *ask),
{
    let rows = match ask.below {
        Some(rows) => rows,
        None => {
            proof {
                reveal(is_answered);
            }
            return Ok(());
        },
    };
    let v = match ask.read {
        PortRead::Operand { x: OperatorInput::Rows(v), bits_of: None } => v,
        _ => return Err("row numbers that are read as something else"),
    };
    let Some(own) = x.steps.ty(v) else {
        return Err("a value that the module has not");
    };
    if is_float(own.element) {
        return Err("row numbers that are read as something else");
    }
    let found = find_named(x.asked, &x.asked.contract.inputs[ask.port], rows)?;
    proof {
        let (h, f, c) = (x.held(), x.f.values(), *x.asked.contract);
        lemma_has_types(x.steps);
        reveal(is_answered);
        assert forall|u: Lowered| #[trigger]
            h.is_unit(u) && port_is(u, ask.port as int, ask.chip as int, ask.read.meaning(f))
                && ask.read.in_every_row(u, f) implies ask.stands(u, f) by {
            lemma_unit(h, u);
            assert(typed_as((f.m)(v), f.ty(v))) by {
                reveal(has_types);
                reveal(typed_as);
            }
            lemma_named(
                u,
                c,
                x.asked.codecs@,
                (ask.port as int, ask.chip as int),
                found@,
                rows,
                ((f.m)(v), f.ty(v)),
            );
        }
    }
    Ok(())
}

} // verus!
