//! **The values of a run, one by one**: what a line says ([`crate::meaning::lines_say`]), and what
//! is said of a step of a module, of the values of the whole run. A step reads what stands before
//! it, so the
//! whole list serves for every step.
#[cfg(verus_keep_ghost)]
use crate::builder::lemma_result_typed;
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedCall;
#[cfg(verus_keep_ghost)]
use crate::ir::{Instruction, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{lines_say::*, ops::*, result, text::*, values, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::module::specs;
use vstd::prelude::*;

verus! {

/// How many values there are before step `n`.
pub(crate) open spec fn made_before(ins: Seq<Ty>, steps: Seq<Instruction>, n: int) -> int {
    types_made(ins, steps.take(n)).len() as int
}

/// One step more.
pub(crate) proof fn lemma_made_next(ins: Seq<Ty>, steps: Seq<Instruction>, n: int)
    requires
        0 <= n < steps.len(),
    ensures
        made_before(ins, steps, n + 1) == made_before(ins, steps, n) + steps[n].results@.len(),
        types_made(ins, steps.take(n + 1)) == types_made(ins, steps.take(n)) + specs(
            steps[n].results@,
        ),
{
    let now = steps.take(n + 1);
    assert(now.drop_last() =~= steps.take(n));
    assert(now.last() == steps[n]);
    assert(specs(steps[n].results@).len() == steps[n].results@.len());
}

/// They never get fewer.
pub(crate) proof fn lemma_made_grow(ins: Seq<Ty>, steps: Seq<Instruction>, n: int, k: int)
    requires
        0 <= n <= k <= steps.len(),
    ensures
        ins.len() <= made_before(ins, steps, n) <= made_before(ins, steps, k),
    decreases k,
{
    if n < k {
        lemma_made_next(ins, steps, k - 1);
        lemma_made_grow(ins, steps, n, k - 1);
    } else if 0 < n {
        lemma_made_next(ins, steps, n - 1);
        lemma_made_grow(ins, steps, n - 1, n - 1);
    } else {
        assert(steps.take(0) =~= Seq::<Instruction>::empty());
    }
}

// ---------------------------------------------------------------- What the lines say
/// The step reads values that are made before it.
pub(crate) open spec fn reads_before(s: Instruction, n: int) -> bool {
    forall|j: int| 0 <= j < s.operands@.len() ==> (#[trigger] s.operands@[j]).0 < n
}

/// There are as many as there are types, and each has its type.
pub(crate) proof fn lemma_lines_typed(
    (w, picks): (RunStart, LinePicks),
    ins: Seq<Ty>,
    calls: Seq<PinnedCall>,
    lines: Seq<Instruction>,
)
    ensures
        ({
            let (vs, ts) = (lines_say(w, picks, ins, calls, lines), types_made(ins, lines));
            vs.len() == ts.len() && forall|u: int|
                0 <= u < vs.len() ==> (#[trigger] vs[u]).ty == ts[u]
        }),
    decreases lines.len(),
{
    reveal(lines_say);
    if lines.len() > 0 {
        let s = lines.last();
        let before = lines_say(w, picks, ins, calls, lines.drop_last());
        let (vs, ts) = (lines_say(w, picks, ins, calls, lines), types_made(ins, lines));
        let (n, xs) = (before.len() as int, line_reads(s, before, picks, before.len() as int));
        lemma_lines_typed((w, picks), ins, calls, lines.drop_last());
        assert(specs(s.results@).len() == s.results@.len());
        assert forall|u: int| 0 <= u < vs.len() implies (#[trigger] vs[u]).ty == ts[u] by {
            if u >= n {
                let to = s.results@[u - n].spec();
                lemma_result_typed(w, s.op, calls, xs, (n, u - n), to);
                assert(specs(s.results@)[u - n] == to);
            }
        }
    }
}

/// The values before line `n` are the first ones of all.
proof fn lemma_lines_prefix(
    (w, picks): (RunStart, LinePicks),
    ins: Seq<Ty>,
    calls: Seq<PinnedCall>,
    lines: Seq<Instruction>,
    n: int,
)
    requires
        0 <= n <= lines.len(),
    ensures
        ({
            let (some, all) = (
                lines_say(w, picks, ins, calls, lines.take(n)),
                lines_say(w, picks, ins, calls, lines),
            );
            some.len() == made_before(ins, lines, n) && some.len() <= all.len() && forall|u: int|
                0 <= u < some.len() ==> #[trigger] some[u] == all[u]
        }),
    decreases lines.len() - n,
{
    lemma_lines_typed((w, picks), ins, calls, lines.take(n));
    if n < lines.len() {
        lemma_lines_prefix((w, picks), ins, calls, lines, n + 1);
        let now = lines.take(n + 1);
        assert(now.drop_last() =~= lines.take(n));
        reveal(lines_say);
        let (some, next) = (
            lines_say(w, picks, ins, calls, lines.take(n)),
            lines_say(w, picks, ins, calls, now),
        );
        assert(next.len() >= some.len());
        assert forall|u: int| 0 <= u < some.len() implies #[trigger] some[u] == next[u] by {}
    } else {
        assert(lines.take(n) =~= lines);
    }
}

/// **What line `n` says**, by the values of all lines.
pub(crate) proof fn lemma_line_says(
    (w, picks): (RunStart, LinePicks),
    ins: Seq<Ty>,
    calls: Seq<PinnedCall>,
    lines: Seq<Instruction>,
    n: int,
)
    requires
        0 <= n < lines.len() && reads_before(lines[n], made_before(ins, lines, n)),
    ensures
        ({
            let (vs, s, at) = (
                lines_say(w, picks, ins, calls, lines),
                lines[n],
                made_before(ins, lines, n),
            );
            &&& at + s.results@.len() <= vs.len()
            &&& forall|k: int|
                0 <= k < s.results@.len() ==> #[trigger] vs[at + k] == result(
                    w,
                    s.op,
                    calls,
                    line_reads(s, vs, picks, at),
                    (at, k),
                    s.results@[k].spec(),
                )
        }),
{
    let (now, s) = (lines.take(n + 1), lines[n]);
    let (all, vs) = (lines_say(w, picks, ins, calls, lines), lines_say(w, picks, ins, calls, now));
    assert(now.drop_last() =~= lines.take(n));
    assert(now.last() == s);
    let before = lines_say(w, picks, ins, calls, lines.take(n));
    lemma_lines_prefix((w, picks), ins, calls, lines, n + 1);
    lemma_lines_prefix((w, picks), ins, calls, lines, n);
    let at = before.len() as int;
    assert(line_reads(s, before, picks, at) =~= line_reads(s, all, picks, at));
    reveal(lines_say);
    assert forall|k: int| 0 <= k < s.results@.len() implies #[trigger] all[at + k] == result(
        w,
        s.op,
        calls,
        line_reads(s, all, picks, at),
        (at, k),
        s.results@[k].spec(),
    ) by {
        assert(vs[at + k] == result(
            w,
            s.op,
            calls,
            line_reads(s, before, picks, at),
            (at, k),
            s.results@[k].spec(),
        ));
    }
}

/// An input, as the lines find it.
pub(crate) proof fn lemma_line_input(
    (w, picks): (RunStart, LinePicks),
    ins: Seq<Ty>,
    calls: Seq<PinnedCall>,
    lines: Seq<Instruction>,
    v: int,
)
    requires
        0 <= v < ins.len(),
    ensures
        v < lines_say(w, picks, ins, calls, lines).len(),
        lines_say(w, picks, ins, calls, lines)[v] == made(w, ins[v], w.inputs[v]),
{
    lemma_lines_prefix((w, picks), ins, calls, lines, 0);
    assert(lines.take(0).len() == 0);
    reveal(lines_say);
    let some = lines_say(w, picks, ins, calls, lines.take(0));
    assert(some.len() == ins.len() && some[v] == made(w, ins[v], w.inputs[v]));
}

/// What a step reads of the values `vs` of its module.
pub(crate) open spec fn read_by(s: Instruction, vs: Seq<HloValue>) -> Seq<HloValue> {
    Seq::new(s.operands@.len(), |j: int| vs[s.operands@[j].0 as int])
}

// ---------------------------------------------------------------- What is said of them
/// The values of a program before step `n` are the first ones of all, and as many as the types.
proof fn lemma_said_prefix(
    w: RunStart,
    ins: Seq<Ty>,
    calls: Seq<PinnedCall>,
    steps: Seq<Instruction>,
    n: int,
)
    requires
        0 <= n <= steps.len(),
    ensures
        ({
            let (some, all) = (values(w, ins, calls, steps.take(n)), values(w, ins, calls, steps));
            some.len() == made_before(ins, steps, n) && some.len() <= all.len() && forall|u: int|
                0 <= u < some.len() ==> #[trigger] some[u] == all[u]
        }),
    decreases steps.len() - n,
{
    lemma_said_many(w, ins, calls, steps.take(n));
    if n < steps.len() {
        lemma_said_prefix(w, ins, calls, steps, n + 1);
        let now = steps.take(n + 1);
        assert(now.drop_last() =~= steps.take(n));
        reveal(values);
        let (some, next) = (values(w, ins, calls, steps.take(n)), values(w, ins, calls, now));
        assert(next.len() >= some.len());
        assert forall|u: int| 0 <= u < some.len() implies #[trigger] some[u] == next[u] by {}
    } else {
        assert(steps.take(n) =~= steps);
    }
}

/// As many as the types.
proof fn lemma_said_many(w: RunStart, ins: Seq<Ty>, calls: Seq<PinnedCall>, steps: Seq<Instruction>)
    ensures
        values(w, ins, calls, steps).len() == types_made(ins, steps).len(),
    decreases steps.len(),
{
    reveal(values);
    if steps.len() > 0 {
        lemma_said_many(w, ins, calls, steps.drop_last());
        assert(specs(steps.last().results@).len() == steps.last().results@.len());
    }
}

/// **What is said of step `n`**, by the values of the whole program.
pub(crate) proof fn lemma_said_step(
    w: RunStart,
    ins: Seq<Ty>,
    calls: Seq<PinnedCall>,
    steps: Seq<Instruction>,
    n: int,
)
    requires
        0 <= n < steps.len() && reads_before(steps[n], made_before(ins, steps, n)),
    ensures
        ({
            let (vs, s, at) = (values(w, ins, calls, steps), steps[n], made_before(ins, steps, n));
            &&& at + s.results@.len() <= vs.len()
            &&& forall|k: int|
                0 <= k < s.results@.len() ==> #[trigger] vs[at + k] == result(
                    w,
                    s.op,
                    calls,
                    read_by(s, vs),
                    (at, k),
                    s.results@[k].spec(),
                )
        }),
{
    let (now, s) = (steps.take(n + 1), steps[n]);
    let (all, vs) = (values(w, ins, calls, steps), values(w, ins, calls, now));
    assert(now.drop_last() =~= steps.take(n));
    assert(now.last() == s);
    let before = values(w, ins, calls, steps.take(n));
    lemma_said_prefix(w, ins, calls, steps, n + 1);
    lemma_said_prefix(w, ins, calls, steps, n);
    let at = before.len() as int;
    let xs = Seq::new(s.operands@.len(), |j: int| before[s.operands@[j].0 as int]);
    assert(xs =~= read_by(s, all));
    reveal(values);
    assert forall|k: int| 0 <= k < s.results@.len() implies #[trigger] all[at + k] == result(
        w,
        s.op,
        calls,
        read_by(s, all),
        (at, k),
        s.results@[k].spec(),
    ) by {
        assert(vs[at + k] == result(w, s.op, calls, xs, (at, k), s.results@[k].spec()));
    }
}

/// An input as it is said.
pub(crate) proof fn lemma_said_input(
    w: RunStart,
    ins: Seq<Ty>,
    calls: Seq<PinnedCall>,
    steps: Seq<Instruction>,
    v: int,
)
    requires
        0 <= v < ins.len(),
    ensures
        v < values(w, ins, calls, steps).len() && values(w, ins, calls, steps)[v] == made(
            w,
            ins[v],
            w.inputs[v],
        ),
{
    lemma_said_prefix(w, ins, calls, steps, 0);
    assert(steps.take(0).len() == 0);
    reveal(values);
    let some = values(w, ins, calls, steps.take(0));
    assert(some.len() == ins.len() && some[v] == made(w, ins[v], w.inputs[v]));
}

} // verus!
