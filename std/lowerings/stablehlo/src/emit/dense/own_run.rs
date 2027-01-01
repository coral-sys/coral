//! `coral/slice` where each chip takes another run of its rows.
use super::super::OperatorInput;
use super::{moves::slice, refuse};
use crate::builder::ModuleBuilder;
use crate::checked::note::LoweringNote;
use crate::ir::{Element, Number, Order, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::proofs::{moves::*, own_run::*, rows::*};
use crate::proofs::own_run::RunsOf;
use crate::why::EmitError;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// `coral/slice` of which each chip has a first number of its own: `firsts[c]` on chip `c`,
/// whatever the words say. The chip looks its own up in the table of them all, and that one chooses
/// among the runs that occur. Each of these is cut out where its number says, so one that is not
/// inside the row is refused here and not moved on the chip.
pub(crate) fn own_run(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    x: Val,
    firsts: &[u64],
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& firsts@.len() == old(b).on() && old(b).has(x) && final(b).has(v)
            &&& final(b).type_of(v) == (Ty {
                element: old(b).type_of(x).element,
                shape: seq![rows, (words@[0] * words@[3]) as u64],
            })
            &&& forall|c: int|
                0 <= c < firsts@.len() ==> #[trigger] moved_on(
                    final(b).m(v),
                    seq![old(b).m(x)],
                    c,
                    rows as int,
                    words@[0] * words@[3],
                    run_from(words@[1] as int, firsts@[c] as int, words@[3] as int),
                )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if words.len() != 4 {
        return refuse("slice", "not four words");
    }
    if firsts.len() as u64 != b.chips() || firsts.len() > i32::MAX as usize {
        return refuse("slice", "not one first number a chip");
    }
    if !b.knows(x) {
        return refuse("slice", "the module has no such value");
    }
    b.has_right_books();
    let ghost was = *b;
    let ghost of = RunsOf {
        x: was.m(x),
        element: was.type_of(x).element,
        rows,
        lines: words@[0],
        columns: words@[1],
        some: words@[3],
    };
    let runs = runs_of(b, words, rows, x, firsts, Ghost(of))?;
    let ghost cut = *b;
    let own = own_first(b, firsts)?;
    if runs.is_empty() {
        return refuse("slice", "no first number");
    }
    proof {
        if was.wf() {
            lemma_runs_stay(cut, *b, runs@, of);
        }
    }
    let run = chosen(b, own, &runs, Ghost(of), Ghost(firsts@))?;
    let note = LoweringNote::OwnRun {
        words: slice_to_vec(words),
        rows,
        firsts: slice_to_vec(firsts),
        x,
        value: run,
    };
    proof {
        if was.wf() {
            assert forall|c: int| 0 <= c < firsts@.len() implies #[trigger] moved_on(
                b.m(run),
                seq![was.m(x)],
                c,
                rows as int,
                words@[0] * words@[3],
                run_from(words@[1] as int, firsts@[c] as int, words@[3] as int),
            ) by {
                assert(of.is_on(b.m(run), c, firsts@[c]));
            }
            b.lemma_keeps(was, x);
            let now = b.values();
            assert((now.m)(x) == was.m(x) && (now.m)(run) == b.m(run));
            reveal(LoweringNote::holds);
        }
    }
    b.note(note);
    Ok(run)
}

/// The least of the numbers from `from` on.
fn least_from(firsts: &[u64], from: u64) -> (r: Option<u64>)
    ensures
        r matches Some(n) ==> n >= from,
        forall|c: int|
            0 <= c < firsts@.len() && #[trigger] firsts@[c] >= from ==> (r matches Some(n) && n
                <= firsts@[c]),
{
    let mut least: Option<u64> = None;
    let mut k: usize = 0;
    while k < firsts.len()
        invariant
            k <= firsts@.len(),
            least matches Some(n) ==> n >= from,
            forall|c: int|
                0 <= c < k && #[trigger] firsts@[c] >= from ==> (least matches Some(n) && n
                    <= firsts@[c]),
        decreases firsts@.len() - k,
    {
        let first = firsts[k];
        let less = match least {
            Some(n) => first < n,
            None => true,
        };
        if first >= from && less {
            least = Some(first);
        }
        k += 1;
    }
    least
}

/// The runs that occur, each once and by its first number, the least first.
fn runs_of(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    x: Val,
    firsts: &[u64],
    Ghost(of): Ghost<RunsOf>,
) -> (r: Result<Vec<(u64, Val)>, EmitError>)
    requires
        words@.len() == 4,
        of.rows == rows && of.lines == words@[0] && of.columns == words@[1] && of.some == words@[3],
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(x) && of.x == old(b).m(x) && of.element == old(b).type_of(
            x,
        ).element ==> (r matches Ok(runs) ==> are_runs(*final(b), runs@, of) && forall|c: int|
            0 <= c < firsts@.len() ==> among(runs@, runs@.len() as int, #[trigger] firsts@[c])),
{
    let ghost was = *b;
    let ghost good = was.wf() && was.has(x) && of.x == was.m(x) && of.element == was.type_of(
        x,
    ).element;
    let mut runs: Vec<(u64, Val)> = Vec::new();
    let mut next = least_from(firsts, 0);
    proof {
        b.lemma_keeps_itself();
        reveal(are_runs);
    }
    while next.is_some()
        invariant
            words@.len() == 4,
            of.rows == rows && of.lines == words@[0] && of.columns == words@[1] && of.some
                == words@[3],
            was == *old(b),
            was.wf() ==> b.grows(was),
            good == (was.wf() && was.has(x) && of.x == was.m(x) && of.element == was.type_of(
                x,
            ).element),
            good ==> are_runs(*b, runs@, of),
            forall|c: int|
                0 <= c < firsts@.len() ==> among(runs@, runs@.len() as int, #[trigger] firsts@[c])
                    || (next matches Some(n) && n <= firsts@[c]),
        decreases
                (if next is Some {
                    u64::MAX - next->0 + 1
                } else {
                    0
                }),
    {
        broadcast use {
            ModuleBuilder::lemma_keeps,
            ModuleBuilder::lemma_keeps_itself,
            ModuleBuilder::lemma_keeps_through,
        };

        let Some(first) = next else {
            return refuse("slice", "no first number");
        };
        let ghost before = *b;
        let ghost had = runs@;
        let run = slice(
            b,
            &[words[0], words[1], first, words[3]],
            rows,
            &[OperatorInput::Rows(x)],
        )?;
        runs.push((first, run));
        next =
        if first == u64::MAX {
            None
        } else {
            least_from(firsts, first + 1)
        };
        proof {
            if good {
                lemma_runs_stay(before, *b, had, of);
                b.lemma_typed_as(run);
                assert(is_run(*b, run, first, of)) by {
                    reveal(is_run);
                    reveal(moved);
                }
                assert(are_runs(*b, runs@, of)) by {
                    reveal(are_runs);
                    assert forall|j: int| 0 <= j < runs@.len() implies is_run(
                        *b,
                        (#[trigger] runs@[j]).1,
                        runs@[j].0,
                        of,
                    ) by {
                        if j < had.len() {
                            assert(runs@[j] == had[j]);
                        }
                    }
                }
            }
            assert forall|c: int| 0 <= c < firsts@.len() implies among(
                runs@,
                runs@.len() as int,
                #[trigger] firsts@[c],
            ) || (next matches Some(n) && n <= firsts@[c]) by {
                lemma_one_run_more(had, (first, run), firsts@[c]);
            }
        }
    }
    Ok(runs)
}

/// The chip's own first number, looked up in the table of them all.
fn own_first(b: &mut ModuleBuilder, firsts: &[u64]) -> (r: Result<Val, EmitError>)
    requires
        firsts@.len() <= i32::MAX,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && firsts@.len() == old(b).on() ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v) == one_number()
            &&& is_own(final(b).m(v), firsts@)
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let mut table: Vec<Val> = Vec::new();
    let mut k: usize = 0;
    proof {
        reveal(are_numbers);
    }
    while k < firsts.len()
        invariant
            k <= firsts@.len(),
            table@.len() == k,
            was == *old(b),
            was.wf() ==> b.grows(was),
            was.wf() ==> are_numbers(*b, table@, firsts@),
        decreases firsts@.len() - k,
    {
        broadcast use {
            ModuleBuilder::lemma_keeps,
            ModuleBuilder::lemma_keeps_itself,
            ModuleBuilder::lemma_keeps_through,
        };

        if firsts[k] > i32::MAX as u64 {
            return refuse("slice", "a first number that no i32 has");
        }
        let ghost had = table@;
        let number = b.constant(Number::Int(firsts[k] as i64), Element::I32, &[1])?;
        table.push(number);
        proof {
            assert([1u64]@ =~= seq![1u64]);
            if was.wf() {
                reveal(are_numbers);
                assert forall|j: int| 0 <= j < table@.len() implies {
                    &&& b.has(#[trigger] table@[j]) && b.type_of(table@[j]) == one_number()
                    &&& firsts@[j] <= i32::MAX && b.m(table@[j]) == the_number(firsts@[j])
                } by {
                    if j < had.len() {
                        assert(table@[j] == had[j]);
                    }
                }
            }
        }
        k += 1;
    }
    let ghost made = *b;
    let all = b.concatenate(&table, 0)?;
    let chip = b.part_index(firsts.len() as u64)?;
    let chip = b.reshape(chip, &[1])?;
    let own = b.take_rows(all, chip)?;
    proof {
        if was.wf() && firsts@.len() == was.on() {
            lemma_table(made, table@, firsts@);
            assert([1u64]@ =~= seq![1u64]);
            assert(Seq::<u64>::empty().len() != seq![1u64].len());
            assert(seq![1u64] + seq![firsts@.len() as u64].skip(1) =~= seq![1u64]);
            assert(was.on() / firsts@.len() as u64 == 1) by {
                vstd::arithmetic::div_mod::lemma_div_by_self(firsts@.len() as int);
            }
            lemma_own(made, table@, firsts@);
        }
    }
    Ok(own)
}

/// Of the runs the one whose first number is the chip's own.
fn chosen(
    b: &mut ModuleBuilder,
    own: Val,
    runs: &[(u64, Val)],
    Ghost(of): Ghost<RunsOf>,
    Ghost(firsts): Ghost<Seq<u64>>,
) -> (r: Result<Val, EmitError>)
    requires
        runs@.len() > 0,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(own) && old(b).type_of(own) == one_number() && is_own(
            old(b).m(own),
            firsts,
        ) && are_runs(*old(b), runs@, of) && firsts.len() == old(b).on() && (forall|c: int|
            0 <= c < firsts.len() ==> among(runs@, runs@.len() as int, #[trigger] firsts[c])) ==> (
        r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v) == of.run_ty()
            &&& forall|c: int|
                0 <= c < firsts.len() ==> #[trigger] of.is_on(final(b).m(v), c, firsts[c])
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let ghost good = was.wf() && was.has(own) && was.type_of(own) == one_number() && is_own(
        was.m(own),
        firsts,
    ) && are_runs(was, runs@, of) && firsts.len() == was.on();
    let ghost m_first = was.m(own);
    let last = runs.len() - 1;
    let mut run = runs[last].1;
    proof {
        if good {
            lemma_last_run(was, runs@, firsts, of);
            was.lemma_typed_as(own);
        }
    }
    if !b.knows(run) {
        return refuse("slice", "the module has no such value");
    }
    let shape = slice_to_vec(b.shape(run));
    let empty: [u64; 0] = [];
    let nowhere: [usize; 0] = [];
    let own = b.reshape(own, &empty)?;
    let own = b.broadcast(own, &shape, &nowhere)?;
    let ghost m_own = b.m(own);
    let ghost numbers = Ty { element: Element::I32, shape: of.run_ty().shape };
    proof {
        if good {
            assert(empty@ =~= Seq::<u64>::empty() && nowhere@ =~= Seq::<usize>::empty());
            assert(one_number().shape.len() != empty@.len());
            assert(shape@ == of.run_ty().shape);
            lemma_own_everywhere(m_first, firsts, numbers);
        }
    }
    let mut k: usize = 0;
    while k < last
        invariant
            k <= last < runs@.len() && last == runs@.len() - 1,
            was == *old(b),
            was.wf() ==> b.grows(was),
            numbers == (Ty { element: Element::I32, shape: of.run_ty().shape }),
            good ==> {
                &&& was.wf() && are_runs(was, runs@, of) && shape@ == of.run_ty().shape
                &&& own_everywhere(m_own, firsts) && b.has_as(own, numbers, m_own)
                &&& b.has(run) && b.type_of(run) == of.run_ty()
                &&& chosen_so_far(b.m(run), runs@, k as int, firsts, of)
            },
        decreases last - k,
    {
        broadcast use {
            ModuleBuilder::lemma_keeps,
            ModuleBuilder::lemma_keeps_itself,
            ModuleBuilder::lemma_keeps_through,
        };

        let (first, other) = runs[k];
        if first > i32::MAX as u64 {
            return refuse("slice", "a first number that no i32 has");
        }
        let ghost before = *b;
        let ghost m_run = b.m(run);
        proof {
            if good {
                lemma_runs_stay(was, before, runs@, of);
                lemma_run_there(before, runs@, k as int, of);
                before.lemma_typed_as(run);
            }
        }
        let number = b.constant(Number::Int(first as i64), Element::I32, &shape)?;
        let here = b.compare(Order::Eq, own, number)?;
        run = b.select(here, other, run)?;
        proof {
            if good {
                let v = ChoiceValues { own: m_own, other: before.m(other), run: m_run };
                assert(b.m(run) == choice(v, first, of));
                lemma_choice(before, v, runs@, k as int, firsts, of);
            }
        }
        k += 1;
    }
    proof {
        if good && (forall|c: int|
            0 <= c < firsts.len() ==> among(runs@, runs@.len() as int, #[trigger] firsts[c])) {
            lemma_all_chosen(b.m(run), runs@, firsts, of);
        }
    }
    Ok(run)
}

} // verus!
