//! `coral/slice` where each chip takes another run of its rows (`emit::dense::own_run`): on chip
//! `c` the result is the slice from the chip's own first number on, the one with rank `c`'s words.
//!
//! The text looks the chip's first number up in a table of all of them (`is_own`), and takes of the
//! runs that occur the one that begins there. A run is said element by element, so the bits of
//! numbers are moved like the numbers.
#[cfg(verus_keep_ghost)]
use crate::builder::{one_i32, part_of, together, ModuleBuilder};
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Number, Order, Ty, Val};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{moves::*, picked::lemma_row_taken, rows::*};
use vstd::prelude::*;

verus! {

/// The rows that runs are taken of, and what is alike in all runs.
pub ghost struct RunsOf {
    /// The rows.
    pub x: HloMeaning,
    /// Their element type.
    pub element: Element,
    /// How many there are, one an item.
    pub rows: u64,
    /// The lines of a row.
    pub lines: u64,
    /// The numbers of a line.
    pub columns: u64,
    /// The numbers taken of each line.
    pub some: u64,
}

impl RunsOf {
    /// The type of a run.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which the operator's proof names
    pub open spec fn run_ty(self) -> Ty {
        Ty { element: self.element, shape: seq![self.rows, (self.lines * self.some) as u64] }
    }

    /// On chip `c` the value is the run from number `first` on.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which the operator's proof names
    pub open spec fn is_on(self, m: HloMeaning, c: int, first: u64) -> bool {
        moved_on(
            m,
            seq![self.x],
            c,
            self.rows as int,
            self.lines * self.some,
            run_from(self.columns as int, first as int, self.some as int),
        )
    }
}

// ---------------------------------------------------------------- The runs that occur
/// Value `v` is on every chip the run from `first` on, which ends inside a line.
#[verifier::opaque]
pub open spec fn is_run(b: ModuleBuilder, v: Val, first: u64, of: RunsOf) -> bool {
    &&& b.has(v) && b.type_of(v) == of.run_ty() && typed_as(b.m(v), of.run_ty())
    &&& first + of.some <= of.columns && of.lines * of.some <= u64::MAX
    &&& forall|c: int| #[trigger] of.is_on(b.m(v), c, first)
}

/// Each value of the list is the run from the number beside it on.
#[verifier::opaque]
pub open spec fn are_runs(b: ModuleBuilder, runs: Seq<(u64, Val)>, of: RunsOf) -> bool {
    forall|j: int| 0 <= j < runs.len() ==> is_run(b, (#[trigger] runs[j]).1, runs[j].0, of)
}

/// One of the first `n` runs begins at `first`.
#[verifier::opaque]
pub open spec fn among(runs: Seq<(u64, Val)>, n: int, first: u64) -> bool {
    exists|j: int| 0 <= j < n && (#[trigger] runs[j]).0 == first
}

/// With one run more, its first number is among them, and those before stay so.
pub(crate) proof fn lemma_one_run_more(had: Seq<(u64, Val)>, run: (u64, Val), first: u64)
    ensures
        among(had, had.len() as int, first) || run.0 == first ==> among(
            had.push(run),
            had.len() as int + 1,
            first,
        ),
{
    reveal(among);
    let all = had.push(run);
    if among(had, had.len() as int, first) {
        let j = choose|j: int| 0 <= j < had.len() && (#[trigger] had[j]).0 == first;
        assert(all[j].0 == first);
    } else if run.0 == first {
        assert(all[had.len() as int].0 == first);
    }
}

/// Runs stay what they were while calls are added.
pub proof fn lemma_runs_stay(
    before: ModuleBuilder,
    now: ModuleBuilder,
    runs: Seq<(u64, Val)>,
    of: RunsOf,
)
    requires
        now.keeps(before),
    ensures
        are_runs(before, runs, of) ==> are_runs(now, runs, of),
{
    reveal(are_runs);
    if are_runs(before, runs, of) {
        assert forall|j: int| 0 <= j < runs.len() implies is_run(
            now,
            (#[trigger] runs[j]).1,
            runs[j].0,
            of,
        ) by {
            assert(is_run(before, runs[j].1, runs[j].0, of));
            reveal(is_run);
            now.lemma_keeps(before, runs[j].1);
        }
    }
}

// ---------------------------------------------------------------- The chip's own first number
/// The type of a list of one i32.
// verus-lint: allow(no-new-open-spec): the words of a statement, which the operator's proof names
pub open spec fn one_number() -> Ty {
    Ty { element: Element::I32, shape: seq![1] }
}

/// The list of the number `n` alone.
// verus-lint: allow(no-new-open-spec): the words of a statement, which the operator's proof names
pub open spec fn the_number(n: u64) -> HloMeaning {
    means::constant(Number::Int(n as i64), one_number())
}

/// The value is on each chip `c` the chip's own number `firsts[c]`.
#[verifier::opaque]
pub open spec fn is_own(m: HloMeaning, firsts: Seq<u64>) -> bool {
    forall|w: RunStart, c: int|
        0 <= c < firsts.len() ==> #[trigger] (m(w).at)(c, seq![0int]) == HloNum::Int(
            firsts[c] as int,
        )
}

/// The same at every place.
#[verifier::opaque]
pub open spec fn own_everywhere(m: HloMeaning, firsts: Seq<u64>) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        0 <= c < firsts.len() ==> #[trigger] (m(w).at)(c, i) == HloNum::Int(firsts[c] as int)
}

/// The values are the first numbers, one each, as far as they go.
#[verifier::opaque]
pub open spec fn are_numbers(b: ModuleBuilder, table: Seq<Val>, firsts: Seq<u64>) -> bool {
    table.len() <= firsts.len() && forall|j: int|
        0 <= j < table.len() ==> {
            &&& b.has(#[trigger] table[j]) && b.type_of(table[j]) == one_number()
            &&& firsts[j] <= i32::MAX && b.m(table[j]) == the_number(firsts[j])
        }
}

/// Lists of one number are as long together as there are lists.
proof fn lemma_ones_together(tys: Seq<Ty>)
    requires
        forall|j: int| 0 <= j < tys.len() ==> #[trigger] tys[j] == one_number(),
    ensures
        together(tys, 0) == tys.len(),
    decreases tys.len(),
{
    if tys.len() > 0 {
        let less = tys.drop_last();
        assert forall|j: int| 0 <= j < less.len() implies #[trigger] less[j] == one_number() by {
            assert(less[j] == tys[j]);
        }
        lemma_ones_together(less);
    }
}

/// What the builder is given for the table.
pub(crate) proof fn lemma_table(b: ModuleBuilder, table: Seq<Val>, firsts: Seq<u64>)
    requires
        are_numbers(b, table, firsts),
        table.len() == firsts.len() > 0,
        firsts.len() <= i32::MAX,
    ensures
        ({
            let tys = table.map_values(|p: Val| b.type_of(p));
            &&& tys[0] == one_number() && together(tys, 0) == firsts.len()
            &&& tys[0].shape.update(0, firsts.len() as u64) == seq![firsts.len() as u64]
        }),
{
    reveal(are_numbers);
    let tys = table.map_values(|p: Val| b.type_of(p));
    assert forall|j: int| 0 <= j < tys.len() implies #[trigger] tys[j] == one_number() by {
        assert(b.has(table[j]));
    }
    lemma_ones_together(tys);
    assert(tys[0].shape.update(0, firsts.len() as u64) =~= seq![firsts.len() as u64]);
}

/// Element `k` of lists of one number, one behind the other.
proof fn lemma_behind_ones(parts: Seq<HloValue>, firsts: Seq<u64>, c: int, k: int)
    requires
        parts.len() == firsts.len(),
        0 <= k < parts.len(),
        forall|j: int|
            0 <= j < parts.len() ==> (#[trigger] parts[j]).ty == one_number() && (parts[j].at)(
                c,
                seq![0int],
            ) == HloNum::Int(firsts[j] as int),
    ensures
        behind(parts, 0, c, seq![k]) == HloNum::Int(firsts[k] as int),
    decreases parts.len(),
{
    assert(parts[0].ty.shape[0] == 1);
    if k > 0 {
        let (rest, less) = (parts.drop_first(), firsts.drop_first());
        assert forall|j: int| 0 <= j < rest.len() implies (#[trigger] rest[j]).ty == one_number()
            && (rest[j].at)(c, seq![0int]) == HloNum::Int(less[j] as int) by {
            assert(rest[j] == parts[j + 1] && less[j] == firsts[j + 1]);
        }
        lemma_behind_ones(rest, less, c, k - 1);
        assert(seq![k].update(0, k - 1) =~= seq![k - 1]);
    }
}

/// **The table read at the chip's number gives the chip's own.**
pub(crate) proof fn lemma_own(b: ModuleBuilder, table: Seq<Val>, firsts: Seq<u64>)
    requires
        0 < firsts.len() <= i32::MAX && table.len() == firsts.len(),
        are_numbers(b, table, firsts),
    ensures
        is_own(
            means::take_rows(
                means::concatenate(
                    0,
                    table.map_values(|p: Val| b.m(p)),
                    Ty { element: Element::I32, shape: seq![firsts.len() as u64] },
                ),
                means::reshape(part_of(1), one_number()),
                one_number(),
            ),
            firsts,
        ),
{
    let parts = table.map_values(|p: Val| b.m(p));
    let to = Ty { element: Element::I32, shape: seq![firsts.len() as u64] };
    let (all, chip) = (means::concatenate(0, parts, to), means::reshape(part_of(1), one_number()));
    let out = means::take_rows(all, chip, one_number());
    reveal(is_own);
    assert forall|w: RunStart, c: int| 0 <= c < firsts.len() implies #[trigger] (out(w).at)(
        c,
        seq![0int],
    ) == HloNum::Int(firsts[c] as int) by {
        reveal(number);
        assert((chip(w).at)(c, seq![0int]) == HloNum::Int(c)) by {
            reveal(converted);
            reveal(two);
            reveal(two_integers);
            assert(c / 1 == c);
        }
        let none = Seq::<int>::empty();
        lemma_row_taken(w, all(w), chip(w), one_number(), c, 0, none);
        assert(index_at(chip(w), c, 0) == HloNum::Int(c));
        assert(seq![0int] + none =~= seq![0int]);
        assert(seq![c] + none =~= seq![c]);
        let there = means::all_in(parts, w);
        assert forall|j: int| 0 <= j < there.len() implies (#[trigger] there[j]).ty == one_number()
            && (there[j].at)(c, seq![0int]) == HloNum::Int(firsts[j] as int) by {
            reveal(are_numbers);
            assert(b.has(table[j]) && b.m(table[j]) == the_number(firsts[j]));
            assert(there[j] == b.m(table[j])(w));
        }
        lemma_behind_ones(there, firsts, c, c);
    }
}

/// The chip's number at every place of a run.
pub(crate) proof fn lemma_own_everywhere(own: HloMeaning, firsts: Seq<u64>, to: Ty)
    requires
        is_own(own, firsts),
        typed_as(own, one_number()),
        to.element is I32,
    ensures
        own_everywhere(
            means::broadcast(Seq::<usize>::empty(), means::reshape(own, one_i32()), to),
            firsts,
        ),
{
    let m = means::broadcast(Seq::<usize>::empty(), means::reshape(own, one_i32()), to);
    reveal(own_everywhere);
    assert forall|w: RunStart, c: int, i: HloIndex| 0 <= c < firsts.len() implies #[trigger] (m(
        w,
    ).at)(c, i) == HloNum::Int(firsts[c] as int) by {
        reveal(typed_as);
        reveal(is_own);
        let dims = Seq::<usize>::empty();
        let none = Seq::<int>::empty();
        assert(Seq::new(dims.len(), |d: int| i[dims[d] as int]) =~= none);
        reveal_with_fuel(flat, 1);
        reveal_with_fuel(unflat, 2);
        assert(own(w).ty.shape == seq![1u64]);
        assert(unflat(seq![1u64], 0) =~= seq![0int]);
        assert((own(w).at)(c, seq![0int]) == HloNum::Int(firsts[c] as int));
    }
}

// ---------------------------------------------------------------- The choice among them
/// Which chips have their own run so far: those whose first number is one of the first `n` runs',
/// or the last one's.
#[verifier::opaque]
pub open spec fn chosen_so_far(
    m: HloMeaning,
    runs: Seq<(u64, Val)>,
    n: int,
    firsts: Seq<u64>,
    of: RunsOf,
) -> bool {
    forall|c: int|
        0 <= c < firsts.len() && (among(runs, n, firsts[c]) || firsts[c] == runs.last().0)
            ==> #[trigger] of.is_on(m, c, firsts[c])
}

/// At first it is the last run.
pub(crate) proof fn lemma_last_run(
    b: ModuleBuilder,
    runs: Seq<(u64, Val)>,
    firsts: Seq<u64>,
    of: RunsOf,
)
    requires
        runs.len() > 0,
        are_runs(b, runs, of),
    ensures
        b.has(runs.last().1) && b.type_of(runs.last().1) == of.run_ty(),
        chosen_so_far(b.m(runs.last().1), runs, 0, firsts, of),
{
    reveal(are_runs);
    assert(is_run(b, runs[runs.len() - 1].1, runs[runs.len() - 1].0, of));
    reveal(is_run);
    reveal(chosen_so_far);
    reveal(among);
}

/// Run `n` of the list is there.
pub(crate) proof fn lemma_run_there(b: ModuleBuilder, runs: Seq<(u64, Val)>, n: int, of: RunsOf)
    requires
        0 <= n < runs.len(),
        are_runs(b, runs, of),
    ensures
        b.has(runs[n].1) && b.type_of(runs[n].1) == of.run_ty(),
{
    reveal(are_runs);
    assert(is_run(b, runs[n].1, runs[n].0, of));
    reveal(is_run);
}

/// The values of one choice.
pub ghost struct ChoiceValues {
    /// The chip's own first number, at every place.
    pub own: HloMeaning,
    /// The run that this choice may take.
    pub other: HloMeaning,
    /// What there was.
    pub run: HloMeaning,
}

/// The calls of one choice.
// verus-lint: allow(no-new-open-spec): the calls of the lowering in one term, which its proof unfolds
pub open spec fn choice(v: ChoiceValues, first: u64, of: RunsOf) -> HloMeaning {
    let numbers = Ty { element: Element::I32, shape: of.run_ty().shape };
    let here = Ty { element: Element::Bool, shape: of.run_ty().shape };
    means::select(
        means::compare(Order::Eq, v.own, means::constant(Number::Int(first as i64), numbers), here),
        v.other,
        v.run,
        of.run_ty(),
    )
}

/// One choice on one chip: the other run where the chip's number is its first, else what there was.
proof fn lemma_choice_on(v: ChoiceValues, first: u64, firsts: Seq<u64>, of: RunsOf, c: int)
    requires
        0 <= c < firsts.len() && first <= i32::MAX,
        own_everywhere(v.own, firsts),
        typed_as(v.other, of.run_ty()) && typed_as(v.run, of.run_ty()),
        of.is_on(
            if firsts[c] == first {
                v.other
            } else {
                v.run
            },
            c,
            firsts[c],
        ),
    ensures
        of.is_on(choice(v, first, of), c, firsts[c]),
{
    let new = choice(v, first, of);
    let was = if firsts[c] == first {
        v.other
    } else {
        v.run
    };
    let from = run_from(of.columns as int, firsts[c] as int, of.some as int);
    reveal(moved_on);
    assert forall|w: RunStart, i: int, e: int|
        (w.exact || !float_format(new(w).ty.element)) && 0 <= c < w.chips && 0 <= i < of.rows && 0
            <= e < of.lines * of.some implies #[trigger] cell(new(w), c, i, e) == cell(
        seq![of.x][from(e).0](w),
        c,
        i,
        from(e).1,
    ) by {
        reveal(typed_as);
        reveal(select);
        reveal(own_everywhere);
        reveal(number);
        reveal(compared);
        assert(((v.own)(w).at)(c, seq![i, e]) == HloNum::Int(firsts[c] as int));
        assert(cell(new(w), c, i, e) == cell(was(w), c, i, e));
        assert(was(w).ty == of.run_ty());
    }
}

/// **One choice more.**
pub(crate) proof fn lemma_choice(
    b: ModuleBuilder,
    v: ChoiceValues,
    runs: Seq<(u64, Val)>,
    n: int,
    firsts: Seq<u64>,
    of: RunsOf,
)
    requires
        0 <= n < runs.len() && runs[n].0 <= i32::MAX,
        are_runs(b, runs, of) && v.other == b.m(runs[n].1),
        own_everywhere(v.own, firsts),
        typed_as(v.run, of.run_ty()),
        chosen_so_far(v.run, runs, n, firsts, of),
    ensures
        chosen_so_far(choice(v, runs[n].0, of), runs, n + 1, firsts, of),
{
    reveal(are_runs);
    assert(is_run(b, runs[n].1, runs[n].0, of));
    reveal(is_run);
    reveal(chosen_so_far);
    let first = runs[n].0;
    assert forall|c: int|
        0 <= c < firsts.len() && (among(runs, n + 1, firsts[c]) || firsts[c]
            == runs.last().0) implies #[trigger] of.is_on(choice(v, first, of), c, firsts[c]) by {
        if firsts[c] != first {
            assert(among(runs, n, firsts[c]) || firsts[c] == runs.last().0) by {
                reveal(among);
            }
            assert(of.is_on(v.run, c, firsts[c]));
        } else {
            assert(of.is_on(v.other, c, first));
        }
        lemma_choice_on(v, first, firsts, of, c);
    }
}

/// After all choices every chip has its own.
pub(crate) proof fn lemma_all_chosen(
    m: HloMeaning,
    runs: Seq<(u64, Val)>,
    firsts: Seq<u64>,
    of: RunsOf,
)
    requires
        runs.len() > 0,
        chosen_so_far(m, runs, runs.len() - 1, firsts, of),
        forall|c: int|
            0 <= c < firsts.len() ==> among(runs, runs.len() as int, #[trigger] firsts[c]),
    ensures
        forall|c: int| 0 <= c < firsts.len() ==> #[trigger] of.is_on(m, c, firsts[c]),
{
    reveal(chosen_so_far);
    assert forall|c: int| 0 <= c < firsts.len() implies #[trigger] of.is_on(m, c, firsts[c]) by {
        assert(among(runs, runs.len() as int, firsts[c]));
        reveal(among);
    }
}

} // verus!
