//! **A file that holds what the lines of a text say has a run** (`lemma_a_run_of_lines`), whatever
//! each chip is given: there are bytes for each result that hold what the lines say, where each
//! line finds 0 for every integer of which nothing is said. So what is believed of a file and its
//! lines (`file_holds_lines`, [`crate::meaning::believed`]) is no sentence that only a file without
//! a run could keep.
//!
//! It is the same of the lines that `lemma_a_run_is_there` ([`crate::proofs::a_run`]) is of the
//! module, and by the same lemma for one step: 0 is an integer of every type, so what a line reads
//! fits its type where the value does (`lemma_read_fits`).
#[cfg(verus_keep_ghost)]
use super::file_lines::{lemma_one_border, lemma_one_world, lemma_world_whole};
#[cfg(verus_keep_ghost)]
use super::follows::lemma_one_type;
#[cfg(verus_keep_ghost)]
use super::same_meaning::*;
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedCall;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Instruction, Module, Ty, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    believed::*, border::*, lines::is_written_out, lines_say::*, num::*, ops::*, result, text::*,
    RunStart, RunsOwn,
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{a_run::*, fitting::*, module::*};
use vstd::prelude::*;

verus! {

/// Each line finds 0 where nothing is said.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn finds_zero() -> LinePicks {
    |at: int, j: int, c: int, i: HloIndex| 0
}

/// Where a value fits its type, so does what a line reads of it.
proof fn lemma_read_fits(x: HloValue, at: int, j: int)
    requires
        fits(x),
    ensures
        fits(read_as(x, pick_of(finds_zero(), at, j))),
{
    let y = read_as(x, pick_of(finds_zero(), at, j));
    reveal(fits);
    assert forall|c: int, i: HloIndex| fits_type(y.ty.element, #[trigger] (y.at)(c, i)) by {
        assert(fits_type(x.ty.element, (x.at)(c, i)));
    }
}

/// Result `k` of a line fits, if what is before it does.
proof fn lemma_line_fits(
    w: RunStart,
    calls: Seq<PinnedCall>,
    s: Instruction,
    before: Seq<HloValue>,
    (types, own): (Seq<Ty>, Seq<bool>),
    k: int,
)
    requires
        !w.exact && kernels_fit(w.kernels) && step_alike(types, own, s),
        before.len() == types.len() && own.len() == types.len() && 0 <= k < s.results@.len(),
        forall|v: int|
            0 <= v < types.len() ==> (#[trigger] before[v]).ty == types[v] && (own[v] || fits(
                before[v],
            )),
    ensures
        ({
            let (to, at) = (s.results@[k].spec(), before.len() as int);
            let v = result(w, s.op, calls, line_reads(s, before, finds_zero(), at), (at, k), to);
            v.ty == to && (s.op is ChipIndex || fits(v))
        }),
{
    let (to, n) = (s.results@[k].spec(), before.len() as int);
    let (xs, at) = (line_reads(s, before, finds_zero(), n), (n, k));
    lemma_type_of(w, s.op, calls, xs, at, to);
    if !(s.op is ChipIndex) {
        let kinds = Seq::new(s.operands@.len(), |j: int| types[s.operands@[j].0 as int]);
        assert(types_of(xs) =~= kinds) by {
            assert forall|j: int| 0 <= j < s.operands@.len() implies (#[trigger] xs[j]).ty
                == types[s.operands@[j].0 as int] by {
                assert(s.operands@[j].0 < types.len());
            }
        }
        assert(is_alike(s.op, types_of(xs), k, to));
        if !(s.op is Convert) {
            assert forall|j: int| 0 <= j < xs.len() implies fits(#[trigger] xs[j]) by {
                assert(s.operands@[j].0 < types.len() && !own[s.operands@[j].0 as int]);
                lemma_read_fits(before[s.operands@[j].0 as int], n, j);
            }
        }
        lemma_step_fits(w, s.op, calls, xs, at, to);
    }
}

/// **Every value that the lines say fits**, but for a chip's own number, and each is of the type
/// that its line names.
proof fn lemma_lines_fit(
    w: RunStart,
    inputs: Seq<Ty>,
    calls: Seq<PinnedCall>,
    lines: Seq<Instruction>,
)
    requires
        !w.exact && kernels_fit(w.kernels) && inputs_fit(w, inputs),
        all_alike(inputs, lines),
    ensures
        ({
            let (all, types) = (
                lines_say(w, finds_zero(), inputs, calls, lines),
                types_made(inputs, lines),
            );
            let own = chips_own(inputs.len(), lines);
            &&& all.len() == types.len() && own.len() == types.len()
            &&& forall|v: int|
                0 <= v < types.len() ==> (#[trigger] all[v]).ty == types[v] && (own[v] || fits(
                    all[v],
                ))
        }),
    decreases lines.len(),
{
    let all = lines_say(w, finds_zero(), inputs, calls, lines);
    reveal(lines_say);
    if lines.len() == 0 {
        assert forall|v: int| 0 <= v < inputs.len() implies fits(#[trigger] all[v]) by {
            reveal(inputs_fit);
            lemma_made_fits(w, inputs[v], w.inputs[v]);
        }
    } else {
        let (front, s) = (lines.drop_last(), lines.last());
        lemma_lines_fit(w, inputs, calls, front);
        let before = lines_say(w, finds_zero(), inputs, calls, front);
        let (types, own) = (types_made(inputs, front), chips_own(inputs.len(), front));
        let n = before.len() as int;
        assert(step_alike(types, own, s));
        assert forall|k: int| 0 <= k < s.results@.len() implies {
            let v = #[trigger] all[n + k];
            v.ty == s.results@[k].spec() && (s.op is ChipIndex || fits(v))
        } by {
            assert(all[n + k] == result(
                w,
                s.op,
                calls,
                line_reads(s, before, finds_zero(), n),
                (n, k),
                s.results@[k].spec(),
            ));
            lemma_line_fits(w, calls, s, before, (types, own), k);
        }
        assert forall|v: int| 0 <= v < types_made(inputs, lines).len() implies (
        #[trigger] all[v]).ty == types_made(inputs, lines)[v] && (chips_own(inputs.len(), lines)[v]
            || fits(all[v])) by {
            if v < n {
                assert(all[v] == before[v]);
            } else {
                assert(all[n + (v - n)] == all[v]);
            }
        }
    }
}

/// What the program gives when chip `c` holds the bytes of what the lines say of its results.
spec fn gives_of(p: Program, l: Module, said: Seq<HloValue>) -> Seq<ChipHolds> {
    Seq::new(
        p.chips,
        |c: int|
            ChipHolds {
                arrays: Seq::new(
                    those_on(given_arrays(p), c).len(),
                    |v: int|
                        ArrayBytes {
                            bytes: array_for(
                                own_type(given_arrays(p)[those_on(given_arrays(p), c)[v]]),
                                said[l.outputs@[v].0 as int],
                                c,
                            ),
                        },
                ),
            },
    )
}

/// The kind of an output's array is the type that the lines say of it.
proof fn lemma_output_kind((m, l): (Module, Module), w: RunStart, own: RunsOwn, (c, v): (int, int))
    requires
        is_written_out(m, l) && m.right() && outputs_follow(w, finds_zero(), l, m, own),
        0 <= c < m.chips && 0 <= v < those_on(given_arrays(l.program()), c).len(),
    ensures
        ({
            let given = given_arrays(l.program());
            &&& v < m.outputs@.len()
            &&& own_type(given[those_on(given, c)[v]]) == text_says(
                w,
                finds_zero(),
                l,
            )[l.outputs@[v].0 as int].ty
        }),
{
    let (x, arrays) = (modules_run(w, own), arrays_given(m.gives@));
    lemma_one_border(m, l);
    let kinds = m.outputs@.map_values(|o: Val| m.m(o)(x).ty);
    assert(own_types_are(arrays, c, kinds)) by {
        reveal(Module::right);
        assert(m.right_in(x));
        reveal(Module::right_in);
        reveal(border_is);
        reveal(types_on_all);
    }
    reveal(own_types_are);
    assert(kinds[v] == module_says(x, m)[m.outputs@[v].0 as int].ty);
    let (said, meant) = (
        text_says(w, finds_zero(), l)[l.outputs@[v].0 as int],
        module_says(x, m)[m.outputs@[v].0 as int],
    );
    assert(follows(said, meant)) by {
        reveal(outputs_follow);
        assert(0 <= v < m.outputs@.len());
    }
    lemma_one_type(said, meant);
}

/// **There is a run**: whatever the chips are given, bytes for each result that hold what the lines
/// say, for something that a run can have of its own and for 0 wherever a line finds an integer of
/// which nothing is said.
pub proof fn lemma_a_run_of_lines(
    m: Module,
    l: Module,
    rd: ByteReading,
    takes: Seq<ChipHolds>,
) -> (r: (RunsOwn, Seq<ChipHolds>))
    requires
        is_written_out(m, l) && writes(l) && m.right(),
        has_runs(l) && kernels_fit(rd.kernels),
    ensures
        lines_held(l, rd, (r.0, finds_zero()), takes, r.1),
{
    let own = lemma_some_own();
    let (p, inputs) = (l.program(), specs(l.inputs@));
    let w = given_world(p, rd, takes, own);
    let said = text_says(w, finds_zero(), l);
    let gives = gives_of(p, l, said);
    lemma_one_border(m, l);
    lemma_one_world(m, l, rd, takes, own);
    lemma_given_fits(m, rd, takes, own);
    assert(!w.exact && w.kernels == rd.kernels) by {
        reveal(given_world);
    }
    lemma_runs_alike(l);
    lemma_lines_fit(w, inputs, l.calls@, l.steps@);
    lemma_world_whole(m, rd, takes, own);
    let other = theorem_lines_say(m, l, w, finds_zero());
    assert forall|c: int, v: int|
        0 <= c < l.chips && 0 <= v < those_on(
            given_arrays(p),
            c,
        ).len() implies #[trigger] line_output_kept(l, rd, said, gives, c, v) by {
        lemma_output_kind((m, l), w, other, (c, v));
        let given = given_arrays(p);
        let kind = own_type(given[those_on(given, c)[v]]);
        assert(l.outputs@.len() == m.outputs@.len()) by {
            lemma_as_many_outputs(m, l);
        }
        let x = said[l.outputs@[v].0 as int];
        assert(x.ty == kind && fits(x));
        assert(gives[c].arrays[v].bytes == array_for(kind, x, c));
        lemma_volume_is_none_below(kind.shape);
        vstd::arithmetic::mul::lemma_mul_nonnegative(
            volume(kind.shape),
            width(kind.element) as int,
        );
        assert forall|i: HloIndex| #[trigger] inside(kind.shape, i) implies holds_element(
            rd,
            kind.element,
            (x.at)(c, i),
            bytes_at(gives[c].arrays[v].bytes, kind.element, flat(kind.shape, i)),
        ) by {
            lemma_array_held(rd, kind, x, c, i);
        }
        reveal(line_output_kept);
    }
    reveal(lines_held);
    (own, gives)
}

/// The written-out module has the module's outputs, one by one.
proof fn lemma_as_many_outputs(m: Module, l: Module)
    requires
        is_written_out(m, l),
    ensures
        l.outputs@.len() == m.outputs@.len(),
{
    reveal(is_written_out);
    reveal(crate::meaning::lines::all_stand);
}

} // verus!
