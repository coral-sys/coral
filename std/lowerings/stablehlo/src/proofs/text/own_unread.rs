//! **No line takes anything from what the run has of its own** (`lemma_no_line_reads_own`): what
//! the lines of a text say is the same for every `own`. The trusted sentence on a file and its
//! lines (`lines_held`, [`crate::meaning::believed`]) says so, and this makes it a fact.
//!
//! Three operations read it. A clamp and a draw do, and no text has one among its lines: they are
//! abbreviations, which are written out. A sort by integers does where a key is not known, and a
//! line reads such a key as the integer that it finds there, so its keys are all known. By floats a
//! sort says nothing where a key is not known, and reads no order then.
#[cfg(verus_keep_ghost)]
use super::follows_runs::{all_whole, lemma_integers_compare};
#[cfg(verus_keep_ghost)]
use super::same_meaning::text_says;
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedCall;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Instruction, Module, Operation, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    lines::is_abbreviation, lines_say::*, ops, ops::*, result, text::*, RunStart, RunsOwn,
};
#[cfg(verus_keep_ghost)]
use crate::proofs::module::specs;
use vstd::prelude::*;

verus! {

/// The line stands for itself, and one that sorts has keys.
spec fn asks_no_own(s: Instruction) -> bool {
    !is_abbreviation(s.op) && (s.op is SortDescending ==> s.operands@.len() > 0)
}

/// The same run with something else of its own.
spec fn owning(w: RunStart, own: RunsOwn) -> RunStart {
    RunStart { own, ..w }
}

/// A sort whose integer keys are all known asks for no order.
proof fn lemma_sort_reads_no_own(
    w: RunStart,
    own: RunsOwn,
    at: int,
    (keys, x): (HloValue, HloValue),
    to: Ty,
)
    requires
        float_format(keys.ty.element) || all_whole(keys),
    ensures
        sorted(owning(w, own), at, keys, x, to) == sorted(w, at, keys, x, to),
{
    let v = owning(w, own);
    let (a, b) = (sorted(v, at, keys, x, to), sorted(w, at, keys, x, to));
    reveal(sorted);
    assert forall|c: int, i: HloIndex| #[trigger] (a.at)(c, i) == (b.at)(c, i) by {
        let ks = line(keys, c, i);
        if !float_format(keys.ty.element) {
            assert forall|k: int| 0 <= k < ks.len() implies #[trigger] ks[k] is Int by {
                assert((keys.at)(c, i.drop_last().push(k)) is Int);
            }
            lemma_integers_compare(ks);
        }
        assert(comes_from(v, at, keys, c, i) == comes_from(w, at, keys, c, i));
    }
    assert(a.at =~= b.at);
}

/// An operation that is a line by itself makes the same, whatever the run has of its own.
proof fn lemma_operation_reads_no_own(
    w: RunStart,
    own: RunsOwn,
    (op, calls): (Operation, Seq<PinnedCall>),
    xs: Seq<HloValue>,
    at: (int, int),
    to: Ty,
)
    requires
        !is_abbreviation(op),
        op is SortDescending ==> float_format(xs[0].ty.element) || all_whole(xs[0]),
    ensures
        result(owning(w, own), op, calls, xs, at, to) == result(w, op, calls, xs, at, to),
{
    reveal(result);
    if op is SortDescending {
        lemma_sort_reads_no_own(w, own, at.0, (xs[0], xs[at.1]), to);
    } else {
        reveal(ops::select);
        reveal(ops::take_along);
        reveal(ops::put_rows);
        reveal(ops::put_rows_all_differ);
        reveal(ops::dot);
        reveal(ops::reduce);
        reveal(ops::all_reduce);
        reveal(ops::all_gather);
        reveal(ops::all_to_all);
    }
}

/// The lines, one after another.
proof fn lemma_lines_read_no_own(
    w: RunStart,
    own: RunsOwn,
    picks: LinePicks,
    (inputs, calls): (Seq<Ty>, Seq<PinnedCall>),
    lines: Seq<Instruction>,
)
    requires
        forall|n: int| 0 <= n < lines.len() ==> asks_no_own(#[trigger] lines[n]),
    ensures
        lines_say(owning(w, own), picks, inputs, calls, lines) == lines_say(
            w,
            picks,
            inputs,
            calls,
            lines,
        ),
    decreases lines.len(),
{
    let v = owning(w, own);
    reveal_with_fuel(lines_say, 2);
    if lines.len() == 0 {
        assert(lines_say(v, picks, inputs, calls, lines) =~= lines_say(
            w,
            picks,
            inputs,
            calls,
            lines,
        ));
    } else {
        let (before, s) = (lines.drop_last(), lines.last());
        assert forall|n: int| 0 <= n < before.len() implies asks_no_own(#[trigger] before[n]) by {
            assert(before[n] == lines[n]);
        }
        assert(s == lines[lines.len() - 1] && asks_no_own(s));
        lemma_lines_read_no_own(w, own, picks, (inputs, calls), before);
        let vs = lines_say(w, picks, inputs, calls, before);
        let (xs, at) = (line_reads(s, vs, picks, vs.len() as int), vs.len() as int);
        assert forall|k: int| 0 <= k < s.results@.len() implies result(
            v,
            s.op,
            calls,
            xs,
            (at, k),
            (#[trigger] s.results@[k]).spec(),
        ) == result(w, s.op, calls, xs, (at, k), s.results@[k].spec()) by {
            if s.op is SortDescending {
                assert(xs[0] == read_as(vs[s.operands@[0].0 as int], pick_of(picks, at, 0)));
            }
            lemma_operation_reads_no_own(w, own, (s.op, calls), xs, (at, k), s.results@[k].spec());
        }
        assert(lines_say(v, picks, inputs, calls, lines) =~= lines_say(
            w,
            picks,
            inputs,
            calls,
            lines,
        ));
    }
}

/// **What the lines of a text say is the same, whatever the run has of its own.**
pub proof fn lemma_no_line_reads_own(w: RunStart, own: RunsOwn, picks: LinePicks, l: Module)
    requires
        writes(l),
    ensures
        text_says(RunStart { own, ..w }, picks, l) == text_says(w, picks, l),
{
    assert forall|n: int| 0 <= n < l.steps@.len() implies asks_no_own(#[trigger] l.steps@[n]) by {
        reveal(writes);
        assert(step_writes(l, n));
        reveal(step_writes);
    }
    lemma_lines_read_no_own(w, own, picks, (specs(l.inputs@), l.calls@), l.steps@);
}

} // verus!
