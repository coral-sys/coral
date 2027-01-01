//! A view of rows that index words name: which row a word stands for, which word an item has, and
//! below what the view's own two conditions keep it. What it says of the view is proved
//! ([`picked_rows`]): the port that has it reads the rows that its words choose.
use super::super::sums::{copy_kind, kind_number, linear_form};
use super::super::view::Not;
use super::rows::{is_always, plain, steps_from, steps_of, whole_steps};
use super::{Columns, Index, Stands, Starts};
#[cfg(verus_keep_ghost)]
use super::rows::{counts_items, is_plain, lemma_one_member, lemma_view_parts, stepped, ViewSteps};
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::width, wire::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::{array_places::ArrayIn, outputs::as_port, picked::*, ports::*, words::word_in};
use coral_plan_schema::data::{AffineWire, LinearWire, ViewWire, WordKindWire};
use coral_plan_schema::ids::BufferIxWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::member_count;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `memory::View` hides

verus! {

/// The rows that these words choose, of the arrays of types `e` and `words` that begin at these
/// bytes of their buffers.
// verus-lint: allow(no-new-open-spec): the words of a promise, which each port's proof takes
pub(crate) open spec fn run_of_words(
    v: View,
    c: Columns,
    index: Index,
    e: Element,
    words: Element,
    starts: Starts,
) -> PickedRun {
    PickedRun {
        array: ArrayIn { buffer: v.cells[0].buffer, start: starts.array as int, element: e },
        first: c.first as int,
        width: c.width as int,
        count: c.count as nat,
        table: ArrayIn {
            buffer: BufferId(index.table.0 as nat),
            start: starts.table as int,
            element: words,
        },
        kind: read_word_kind(index.kind),
        column: index.column as int,
        words: match index.width {
            Some(n) => n as int,
            None => 0,
        },
    }
}

/// **The view reads the rows that these words choose**, each word below `below`, whatever type of
/// the cell's width its numbers have, if the view's codec is that type's, and whatever type of the
/// words' kind the table has.
#[verifier::opaque]
pub(crate) open spec fn reads_picked(
    v: View,
    c: Columns,
    index: Index,
    below: Linear,
    starts: Starts,
) -> bool {
    forall|rd: crate::meaning::border::ByteReading, e: Element, words: Element|
        (rd.codec)(e) == v.codec && width(e) == v.cells[0].dtype.width && word_in(words) == Some(
            read_word_kind(index.kind),
        ) ==> #[trigger] stands_picked(
            as_port(v),
            rd,
            run_of_words(v, c, index, e, words, starts),
            below,
        )
}

/// The only word that a sum reads: `factor` times word `column + item * i` of a table, for item
/// `i`.
struct WordAt {
    factor: i64,
    table: BufferIxWire,
    kind: WordKindWire,
    column: i64,
    item: i64,
}

/// What a view never has more of than one, by its bounds.
#[derive(Clone, Copy)]
struct Single {
    item: bool,
    number: bool,
}

/// A point of a view of one member, with these bounds.
spec fn is_point(pt: Point, only: Single) -> bool {
    &&& pt.len() == 3 && pt[1] == 0
    &&& only.item ==> pt[0] == 0
    &&& only.number ==> pt[2] == 0
}

/// The sum reads this word, and no other.
#[verifier::opaque]
spec fn reads_only(a: Affine, w: WordAt, only: Single) -> bool {
    &&& a.words.len() == 1 && a.words[0].0 == w.factor
    &&& a.words[0].1.buffer == BufferId(w.table.0 as nat)
    &&& a.words[0].1.kind == read_word_kind(w.kind)
    &&& forall|args: Args, pt: Point|
        is_point(pt, only) ==> #[trigger] eval_linear(args, pt, a.words[0].1.index) == Some(
            w.column + w.item * pt[0],
        )
}

/// The word's number for item `i`; none where memory has none.
spec fn word_for(m: Mem, args: Args, w: WordAt, i: int) -> Option<int> {
    let kind = read_word_kind(w.kind);
    if args.base.contains_key(BufferId(w.table.0 as nat)) {
        match read_bytes(
            m,
            addr_plus(
                args.base[BufferId(w.table.0 as nat)],
                word_width(kind) * (w.column + w.item * i),
            ),
            word_width(kind),
        ) {
            Some(bs) => Some(decode_word(kind, bs)),
            None => None,
        }
    } else {
        None
    }
}

/// Such a sum is its variables and the word.
proof fn lemma_reads_only(a: Affine, w: WordAt, only: Single, m: Mem, args: Args, pt: Point)
    requires
        reads_only(a, w, only) && is_point(pt, only),
    ensures
        eval_affine(m, args, pt, a) == match (
            eval_linear(args, pt, a.linear),
            word_for(m, args, w, pt[0]),
        ) {
            (Some(x), Some(n)) => Some(x + w.factor * n),
            _ => None,
        },
{
    reveal(reads_only);
    reveal_with_fuel(sum_words, 2);
    assert(eval_linear(args, pt, a.words[0].1.index) == Some(w.column + w.item * pt[0]));
}

/// The one word of a sum.
fn only_word(a: &AffineWire, only: Single) -> (r: Result<WordAt, Not>)
    ensures
        r matches Ok(w) ==> reads_only(read_affine(*a), w, only),
{
    if a.words.len() != 1 {
        return Err("an offset by more than one index word");
    }
    let word = &a.words[0].1;
    let s = steps_of(&word.index)?;
    if s.element != 0 && !only.number {
        return Err("an index word for each number of a row");
    }
    let item = if only.item {
        0
    } else {
        s.item
    };
    let w = WordAt {
        factor: a.words[0].0,
        table: BufferIxWire(word.buffer.0),
        kind: copy_kind(&word.kind),
        column: s.constant,
        item,
    };
    proof {
        let sum = read_affine(*a);
        assert(sum.words[0] == (a.words@[0].0 as int, read_word(a.words@[0].1)));
        assert forall|args: Args, pt: Point| is_point(pt, only) implies #[trigger] eval_linear(
            args,
            pt,
            sum.words[0].1.index,
        ) == Some(w.column + w.item * pt[0]) by {
            assert(eval_linear(args, pt, read_linear(word.index)) == Some(stepped(s, pt)));
            lemma_mul_basics(pt[2]);
            lemma_mul_basics(s.element as int);
            lemma_mul_basics(pt[0]);
            lemma_mul_basics(s.item as int);
        }
        reveal(reads_only);
    }
    Ok(w)
}

/// The sum is `factor` times this very word, and variables.
fn is_times(a: &AffineWire, w: &WordAt, factor: i64, only: Single) -> (r: bool)
    ensures
        r ==> reads_only(read_affine(*a), WordAt { factor, ..*w }, only),
{
    match only_word(a, only) {
        Ok(own) => {
            let same = own.factor == factor && own.table.0 == w.table.0 && kind_number(&own.kind)
                == kind_number(&w.kind) && own.column == w.column && own.item == w.item;
            proof {
                reveal(reads_only);
            }
            same
        },
        Err(_) => false,
    }
}

/// The conditions say of the word that it is 0 or more, and below `below`.
#[verifier::opaque]
spec fn keeps_below(guards: Seq<Affine>, w: WordAt, only: Single, below: Linear) -> bool {
    forall|m: Mem, args: Args, pt: Point|
        is_point(pt, only) && #[trigger] guards_hold(m, args, pt, guards) ==> (word_for(
            m,
            args,
            w,
            pt[0],
        ) matches Some(n) && 0 <= n && (eval_linear(args, pt, below) matches Some(b) && n < b))
}

/// Below what a view's two conditions keep the word: one says that it is not negative, the other
/// that it is no more than a sum.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
fn below_of(guards: &Vec<AffineWire>, w: &WordAt, only: Single) -> (r: Result<LinearWire, Not>)
    ensures
        r matches Ok(below) ==> keeps_below(read_affines(guards@), *w, only, read_linear(below)),
{
    if guards.len() != 2 {
        return Err("an index word whose range the view does not say");
    }
    match below_by(guards, w, only, (0, 1)) {
        Ok(below) => Ok(below),
        Err(_) => below_by(guards, w, only, (1, 0)),
    }
}

/// Below what two of a view's conditions keep the word: number `by.0` says that it is not negative,
/// number `by.1` that it is no more than a sum. What the others say only narrows it.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
fn below_by(guards: &Vec<AffineWire>, w: &WordAt, only: Single, by: (usize, usize)) -> (r: Result<
    LinearWire,
    Not,
>)
    ensures
        r matches Ok(below) ==> keeps_below(read_affines(guards@), *w, only, read_linear(below)),
{
    let unsaid = "an index word whose range the view does not say";
    let (least, most) = by;
    if least >= guards.len() || most >= guards.len() {
        return Err(unsaid);
    }
    if !is_always(&guards[least].linear, 0) || !is_times(&guards[least], w, 1, only) || !is_times(
        &guards[most],
        w,
        -1,
        only,
    ) {
        return Err(unsaid);
    }
    let none: Vec<bool> = Vec::new();
    let form = linear_form(&guards[most].linear, none.as_slice())?;
    let Some(constant) = form.constant.checked_add(1) else {
        return Err("a number of more than 64 bits");
    };
    let ghost was = read_linear(form);
    let below = LinearWire { constant, terms: form.terms, stride_terms: Vec::new() };
    proof {
        lemma_below(guards@, (least as int, most as int), *w, only, was, read_linear(below));
    }
    Ok(below)
}

/// Such conditions keep the word there: number `by.0` says that it is not negative, number `by.1`
/// that it is no more than `top`, and `below` is one more.
proof fn lemma_below(
    guards: Seq<AffineWire>,
    by: (int, int),
    w: WordAt,
    only: Single,
    top: Linear,
    below: Linear,
)
    requires
        0 <= by.0 < guards.len() && 0 <= by.1 < guards.len(),
        reads_only(read_affine(guards[by.0]), WordAt { factor: 1, ..w }, only),
        reads_only(read_affine(guards[by.1]), WordAt { factor: (-1) as i64, ..w }, only),
        forall|args: Args, pt: Point| #[trigger]
            eval_linear(args, pt, read_linear(guards[by.0].linear)) == Some(0int),
        super::super::sums::same_sum(read_linear(guards[by.1].linear), top, Seq::empty()),
        top.stride_terms.len() == 0 && below.stride_terms.len() == 0,
        below.terms =~= top.terms && below.constant == top.constant + 1,
    ensures
        keeps_below(read_affines(guards), w, only, below),
{
    let gs = read_affines(guards);
    assert forall|m: Mem, args: Args, pt: Point|
        is_point(pt, only) && #[trigger] guards_hold(m, args, pt, gs) implies (word_for(
        m,
        args,
        w,
        pt[0],
    ) matches Some(n) && 0 <= n && (eval_linear(args, pt, below) matches Some(b) && n < b)) by {
        let (low, high) = (read_affine(guards[by.0]), read_affine(guards[by.1]));
        assert(gs[by.0] == low && gs[by.1] == high);
        assert(eval_affine(m, args, pt, gs[by.0]) is Some);
        assert(eval_affine(m, args, pt, gs[by.1]) is Some);
        lemma_reads_only(low, WordAt { factor: 1, ..w }, only, m, args, pt);
        lemma_reads_only(high, WordAt { factor: (-1) as i64, ..w }, only, m, args, pt);
        assert(eval_linear(args, pt, low.linear) == Some(0int));
        assert(eval_linear(args, pt, top) == eval_linear(args, pt, high.linear)) by {
            reveal(super::super::sums::same_sum);
            reveal(super::super::sums::zeros_at);
        }
        reveal_with_fuel(sum_strides, 1);
        assert(word_for(m, args, WordAt { factor: 1, ..w }, pt[0]) == word_for(m, args, w, pt[0]));
        assert(word_for(m, args, WordAt { factor: (-1) as i64, ..w }, pt[0]) == word_for(
            m,
            args,
            w,
            pt[0],
        ));
    }
    reveal(keeps_below);
}

/// **The rows that a view's index words name**, where it is a view of such rows.
pub(crate) fn picked_rows(v: &ViewWire, items: &LinearWire, starts: Starts) -> (r: Result<
    Stands,
    Not,
>)
    ensures
        r matches Ok(s) ==> counts_items(read_view(*v), read_linear(*items)) && (
        s matches Stands::Picked { columns, index, below } && reads_picked(
            read_view(*v),
            columns,
            index,
            read_linear(below),
            starts,
        )),
{
    picked_by(v, items, starts, None)
}

/// The same, where `by` says which two of the view's conditions keep the word (`below_by`); without
/// it the view has two and no more.
pub(crate) fn picked_by(
    v: &ViewWire,
    items: &LinearWire,
    starts: Starts,
    by: Option<(usize, usize)>,
) -> (r: Result<Stands, Not>)
    ensures
        r matches Ok(s) ==> counts_items(read_view(*v), read_linear(*items)) && (
        s matches Stands::Picked { columns, index, below } && reads_picked(
            read_view(*v),
            columns,
            index,
            read_linear(below),
            starts,
        )),
{
    let count = plain(v, items)?;
    let only = Single { item: is_always(&v.bounds[0], 1), number: count == 1 };
    let cell = &v.cells[0];
    let w = only_word(&cell.offset, only)?;
    let s = steps_of(&cell.offset.linear)?;
    if cell.width > i64::MAX as u64 || (!only.number && s.element != cell.width as i64) {
        return Err("the numbers of a row do not stand side by side");
    }
    if s.item != 0 && !only.item {
        return Err("an offset by an index word and by the item");
    }
    let unaligned = "a place inside a number";
    let (Some(first), Some(width)) = (
        steps_from(s.constant, starts.array, cell.width),
        whole_steps(w.factor, cell.width),
    ) else {
        return Err(unaligned);
    };
    if width == 0 {
        return Err(unaligned);
    }
    if first >= width {
        return Err("an index word counts from another row than the first");
    }
    if count > width - first {
        return Err("a row that goes on in the next one");
    }
    // The word's place in the table, which may begin behind the buffer's first word.

    let Some(skip) = whole_steps(starts.table, word_bytes_of(&w.kind)) else {
        return Err(unaligned);
    };
    if w.column < skip as i64 || w.item < 0 {
        return Err(unaligned);
    }
    let column = (w.column - skip as i64) as u64;
    let words = if w.item == 0 {
        None
    } else {
        Some(w.item as u64)
    };
    if w.item > 0 && column >= w.item as u64 {
        return Err("an item's index word stands in another item's row");
    }
    let below = match by {
        None => below_of(&v.guards, &w, only)?,
        Some(by) => below_by(&v.guards, &w, only, by)?,
    };
    let columns = Columns { width, row: 0, first, count };
    let index = Index {
        table: BufferIxWire(w.table.0),
        kind: copy_kind(&w.kind),
        width: words,
        column,
    };
    proof {
        lemma_mul_is_distributive_add_other_way(
            word_width(read_word_kind(w.kind)) as int,
            skip as int,
            column as int,
        );
        lemma_reads_picked(*v, s, w, only, columns, index, (read_linear(below), starts));
    }
    Ok(Stands::Picked { columns, index, below })
}

/// The bytes of such a word.
fn word_bytes_of(kind: &WordKindWire) -> (r: u64)
    ensures
        r == word_width(read_word_kind(*kind)),
{
    match kind {
        WordKindWire::U8 => 1,
        WordKindWire::U32 | WordKindWire::I32 => 4,
        WordKindWire::U64 | WordKindWire::I64 => 8,
    }
}

/// The byte of number `e` of row `n`, as the offset adds it up.
proof fn lemma_picked_place(s: ViewSteps, c: Columns, w: int, n: int, i: int, e: int, start: int)
    requires
        s.constant == start + c.first * w,
        s.item == 0 || i == 0,
        s.element == w || e == 0,
    ensures
        s.constant + s.item * i + s.element * e + (c.width * w) * n == start + (n * c.width
            + c.first + e) * w,
{
    let (width, first) = (c.width as int, c.first as int);
    assert(n * width + first + e == n * width + (first + e));
    lemma_mul_is_distributive_add_other_way(w, n * width, first + e);
    lemma_mul_is_distributive_add_other_way(w, first, e);
    lemma_mul_is_associative(n, width, w);
    lemma_mul_is_commutative(n, width * w);
    lemma_mul_is_commutative(w, e);
    lemma_mul_basics(s.element as int);
    lemma_mul_basics(s.item as int);
    lemma_mul_basics(i);
    lemma_mul_basics(w);
}

/// Item `i`'s word is the table's.
proof fn lemma_word_for(m: Mem, args: Args, w: WordAt, at: PickedRun, i: int)
    requires
        at.table.buffer == BufferId(w.table.0 as nat),
        word_in(at.table.element) == Some(at.kind) && at.kind == read_word_kind(w.kind),
        w.column * word_width(at.kind) == at.table.start + at.column * word_width(at.kind),
        at.words == w.item,
        word_for(m, args, w, i) is Some,
    ensures
        word_of(at, m, args, i) == word_for(m, args, w, i),
{
    reveal(word_of);
    let (b, more) = (word_width(at.kind) as int, w.item * i);
    lemma_mul_is_commutative(w.item as int, i);
    lemma_mul_is_commutative(b, w.column + more);
    lemma_mul_is_distributive_add_other_way(b, w.column as int, more);
    lemma_mul_is_distributive_add_other_way(b, more, at.column);
    assert(addr_plus(args.base[at.table.buffer], b * (w.column + more)) == addr_plus(
        at.table.begins(args),
        (i * at.words + at.column) * b,
    ));
}

/// A view with this word and these steps reads the rows that the words choose.
proof fn lemma_reads_picked(
    v: ViewWire,
    s: ViewSteps,
    w: WordAt,
    only: Single,
    c: Columns,
    index: Index,
    of: (Linear, Starts),
)
    requires
        is_plain(v, c.count as int) && c.row == 0,
        only.number ==> c.count == 1,
        only.item ==> forall|args: Args, pt: Point| #[trigger]
            eval_linear(args, pt, read_linear(v.bounds@[0])) == Some(1int),
        reads_only(read_affine(v.cells@[0].offset), w, only),
        keeps_below(read_affines(v.guards@), w, only, of.0),
        forall|args: Args, pt: Point|
            pt.len() == 3 && pt[1] == 0 ==> #[trigger] eval_linear(
                args,
                pt,
                read_linear(v.cells@[0].offset.linear),
            ) == Some(stepped(s, pt)),
        only.number || s.element == v.cells@[0].width,
        only.item || s.item == 0,
        s.constant == of.1.array + c.first * v.cells@[0].width,
        w.factor == c.width * v.cells@[0].width,
        index.table.0 == w.table.0 && index.kind == w.kind,
        w.column * word_width(read_word_kind(w.kind)) == of.1.table + index.column * word_width(
            read_word_kind(w.kind),
        ),
        w.item == (match index.width {
            Some(n) => n as int,
            None => 0,
        }),
    ensures
        reads_picked(read_view(v), c, index, of.0, of.1),
{
    let (below, starts) = of;
    let (view, size) = (read_view(v), v.cells@[0].width as int);
    let p = as_port(view);
    lemma_view_parts(v);
    lemma_no_pin();
    assert(view.guards == read_affines(v.guards@)) by {
        reveal(read_view);
    }
    reveal(reads_picked);
    assert forall|rd: crate::meaning::border::ByteReading, e: Element, words: Element|
        (rd.codec)(e) == view.codec && width(e) == view.cells[0].dtype.width && word_in(words)
            == Some(read_word_kind(index.kind)) implies #[trigger] stands_picked(
        p,
        rd,
        run_of_words(view, c, index, e, words, starts),
        below,
    ) by {
        let at = run_of_words(view, c, index, e, words, starts);
        assert forall|m: Mem, args: Args, i: int| #[trigger] member_count(m, args, p, i) == 1 by {
            lemma_one_member(view, m, args, i);
        }
        assert forall|m: Mem, args: Args, i: int, x: int|
            0 <= x < at.count && in_items(view, args, point_of(i, x)) && #[trigger] guards_hold(
                m,
                args,
                point_of(i, x),
                view.guards,
            ) implies (word_of(at, m, args, i) matches Some(n) && 0 <= n && (eval_linear(
            args,
            point_of(i, x),
            below,
        ) matches Some(b) && n < b) && eval_affine(m, args, point_of(i, x), view.cells[0].offset)
            == Some(at.array.start + number_at(run_at(at, n), i, x) * width(at.array.element))) by {
            let pt = point_of(i, x);
            assert(pt.len() == 3 && pt[0] == i && pt[1] == 0 && pt[2] == x);
            if only.item {
                assert(eval_linear(args, pt, view.bounds[0]) == Some(1int));
            }
            assert(is_point(pt, only));
            reveal(keeps_below);
            let n = word_for(m, args, w, i)->0;
            lemma_word_for(m, args, w, at, i);
            lemma_reads_only(view.cells[0].offset, w, only, m, args, pt);
            assert(eval_linear(args, pt, view.cells[0].offset.linear) == Some(stepped(s, pt)));
            lemma_picked_place(s, c, size, n, i, x, starts.array as int);
        }
        reveal(stands_picked);
    }
}

} // verus!
