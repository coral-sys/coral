//! **The pin and the members of a port that is said as the step's** (`moved_affine`: `t - c` for
//! the token `t`): at item `i + c` it has what the port as it stands has at item `i`. So it is of
//! the index of a name, which keeps the form by which the members are counted.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::card_rows::{
    affine_counts_plainly, counts_plainly, lemma_moved_affine, lemma_moved_linear, moved_affine,
    moved_linear, moved_word, step_point, token_factor,
};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::{by_blocks, from_token_word};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{member_count, Port};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_basics;
use vstd::prelude::*;

verus! {

/// A guard's value for a row at item `i` is the moved guard's at item `i + c`.
proof fn lemma_moved_guard(m: Mem, args: Args, g: Affine, c: int, i: int, j: int)
    requires
        affine_counts_plainly(g),
    ensures
        eval_affine(m, args, pin_point(i + c, 0, j), moved_affine(g, c)) == eval_affine(
            m,
            args,
            pin_point(i, 0, j),
            g,
        ),
{
    let pt = pin_point(i, 0, j);
    assert(step_point(pt, c) =~= pin_point(i + c, 0, j));
    lemma_moved_affine(m, args, pt, g, c);
}

/// Guards that hold at a point: so do others that have the same values at another.
proof fn lemma_guards_as(
    m: Mem,
    args: Args,
    (pt, gs): (Point, Seq<Affine>),
    (pt2, gs2): (Point, Seq<Affine>),
)
    requires
        gs.len() == gs2.len() && guards_hold(m, args, pt, gs),
        forall|k: int|
            0 <= k < gs.len() ==> eval_affine(m, args, pt, gs[k]) == #[trigger] eval_affine(
                m,
                args,
                pt2,
                gs2[k],
            ),
    ensures
        guards_hold(m, args, pt2, gs2),
{
    assert forall|k: int| 0 <= k < gs2.len() implies match #[trigger] eval_affine(
        m,
        args,
        pt2,
        gs2[k],
    ) {
        Some(g) => g >= 0,
        None => false,
    } by {
        assert(eval_affine(m, args, pt, gs[k]) == eval_affine(m, args, pt2, gs2[k]));
    }
}

/// Row `j` passes the pin's guards at item `i` if it passes those of the moved pin at item `i + c`,
/// and only then.
proof fn lemma_moved_hit(m: Mem, args: Args, p: Pin, p2: Pin, c: int, i: int, j: int)
    requires
        p2.guards.len() == p.guards.len(),
        forall|k: int|
            0 <= k < p.guards.len() ==> affine_counts_plainly(#[trigger] p.guards[k])
                && p2.guards[k] == moved_affine(p.guards[k], c),
    ensures
        pin_hit(m, args, p2, i + c, j) == pin_hit(m, args, p, i, j),
{
    let (pt, pt2) = (pin_point(i, 0, j), pin_point(i + c, 0, j));
    if guards_hold(m, args, pt, p.guards) {
        assert forall|k: int| 0 <= k < p.guards.len() implies eval_affine(m, args, pt, p.guards[k])
            == #[trigger] eval_affine(m, args, pt2, p2.guards[k]) by {
            lemma_moved_guard(m, args, p.guards[k], c, i, j);
        }
        lemma_guards_as(m, args, (pt, p.guards), (pt2, p2.guards));
    }
    if guards_hold(m, args, pt2, p2.guards) {
        assert forall|k: int| 0 <= k < p.guards.len() implies eval_affine(
            m,
            args,
            pt2,
            p2.guards[k],
        ) == #[trigger] eval_affine(m, args, pt, p.guards[k]) by {
            lemma_moved_guard(m, args, p.guards[k], c, i, j);
        }
        lemma_guards_as(m, args, (pt2, p2.guards), (pt, p.guards));
    }
}

/// The first `n` rows that pass the pin's guards at item `i` pass those of the moved pin at item
/// `i + c`, and no other.
proof fn lemma_moved_hits(m: Mem, args: Args, p: Pin, p2: Pin, c: int, i: int, n: nat)
    requires
        p2.guards.len() == p.guards.len(),
        forall|k: int|
            0 <= k < p.guards.len() ==> affine_counts_plainly(#[trigger] p.guards[k])
                && p2.guards[k] == moved_affine(p.guards[k], c),
    ensures
        pin_hits(m, args, p2, i + c, n) == pin_hits(m, args, p, i, n),
    decreases n,
{
    if n > 0 {
        lemma_moved_hits(m, args, p, p2, c, i, (n - 1) as nat);
        lemma_moved_hit(m, args, p, p2, c, i, n - 1);
    }
}

/// **The pin at item `i` of a unit is that of the unit said as the step's at item `i + c`**: its
/// guards have `t - c` there for the token.
pub proof fn lemma_moved_pin(m: Mem, args: Args, p: Pin, p2: Pin, c: int, i: int)
    requires
        p2.count == p.count && p2.guards.len() == p.guards.len(),
        forall|k: int|
            0 <= k < p.guards.len() ==> affine_counts_plainly(#[trigger] p.guards[k])
                && p2.guards[k] == moved_affine(p.guards[k], c),
    ensures
        pinned_at(m, args, p2, i + c) == pinned_at(m, args, p, i),
{
    reveal(pinned_at);
    lemma_moved_hits(m, args, p, p2, c, i, pin_count(args, p));
}

/// A moved term reads the coordinates that it read before.
proof fn lemma_moved_reads(a: Affine, c: int, n: nat)
    ensures
        affine_pinned(moved_affine(a, c), n) == affine_pinned(a, n),
{
    let b = moved_affine(a, c);
    assert(b.words.len() == a.words.len());
    assert(linear_pinned(b.linear, n) == linear_pinned(a.linear, n)) by {
        lemma_linear_reads(a.linear, c, n);
    }
    assert forall|k: int| 0 <= k < a.words.len() implies linear_pinned(b.words[k].1.index, n)
        == linear_pinned((#[trigger] a.words[k]).1.index, n) by {
        assert(b.words[k] == moved_word(a.words[k], c));
        lemma_linear_reads(a.words[k].1.index, c, n);
    }
    if affine_pinned(a, n) {
        assert forall|k: int| 0 <= k < b.words.len() implies linear_pinned(
            (#[trigger] b.words[k]).1.index,
            n,
        ) by {
            assert(linear_pinned(a.words[k].1.index, n));
        }
    }
    if affine_pinned(b, n) {
        assert forall|k: int| 0 <= k < a.words.len() implies linear_pinned(
            (#[trigger] a.words[k]).1.index,
            n,
        ) by {
            assert(linear_pinned(b.words[k].1.index, n));
        }
    }
}

/// So does a term without words.
proof fn lemma_linear_reads(l: Linear, c: int, n: nat)
    ensures
        linear_pinned(moved_linear(l, c), n) == linear_pinned(l, n),
{
    let k = moved_linear(l, c);
    assert(k.terms == l.terms && k.stride_terms == l.stride_terms);
}

/// **A port has at item `i` as many members as the port said as the step's has at item `i + c`.**
pub proof fn lemma_moved_count(m: Mem, args: Args, port: Port, port2: Port, c: int, i: int)
    requires
        affine_counts_plainly(port.members) && port2.members == moved_affine(port.members, c),
        match (port.pin.get(), port2.pin.get()) {
            (None, None) => true,
            (Some(p), Some(p2)) => p2.count == p.count && p2.guards.len() == p.guards.len()
                && forall|k: int|
                0 <= k < p.guards.len() ==> affine_counts_plainly(#[trigger] p.guards[k])
                    && p2.guards[k] == moved_affine(p.guards[k], c),
            _ => false,
        },
    ensures
        member_count(m, args, port2, i + c) == member_count(m, args, port, i),
{
    let (a, a2) = (port.members, port2.members);
    let (q, q2): (Point, Point) = (seq![i], seq![i + c]);
    lemma_moved_reads(a, c, 1);
    match (port.pin.get(), port2.pin.get()) {
        (Some(p), Some(p2)) => {
            lemma_moved_pin(m, args, p, p2, c, i);
            if let Some(x) = pinned_at(m, args, p, i) {
                assert(step_point(pin_point(i, 0, x), c) =~= pin_point(i + c, 0, x));
                lemma_moved_affine(m, args, pin_point(i, 0, x), a, c);
            }
        },
        _ => {
            assert(step_point(q, c) =~= q2);
            lemma_moved_affine(m, args, q, a, c);
        },
    }
    assert(pin_eval(m, args, port2.pin, q2, a2) == pin_eval(m, args, port.pin, q, a));
}

/// **The index of a name keeps its form when it is moved**: how it counts the members of a port,
/// and the word of item `i`, which is the moved one's at item `i + c`.
pub proof fn lemma_moved_index(m: Mem, args: Args, a: Affine, c: int, i: int)
    requires
        affine_counts_plainly(a),
    ensures
        from_token_word(moved_affine(a, c)) == from_token_word(a),
        by_blocks(moved_affine(a, c)) == by_blocks(a),
        moved_affine(a, c).linear.terms == a.linear.terms,
        from_token_word(a) ==> word_value(m, args, seq![i + c], moved_affine(a, c).words[0].1)
            == word_value(m, args, seq![i], a.words[0].1),
{
    let b = moved_affine(a, c);
    let ts = a.linear.terms;
    if ts.len() == 1 && ts[0].1 == Var::Dim(DimId(1)) {
        reveal_with_fuel(token_factor, 2);
        assert(c * token_factor(ts, ts.len()) == 0) by {
            lemma_mul_basics(c);
        }
    }
    assert(b.words.len() == a.words.len());
    if a.words.len() == 1 {
        assert(b.words[0] == moved_word(a.words[0], c));
        if from_token_word(a) {
            assert(counts_plainly(a.words[0].1.index)) by {
                reveal(affine_counts_plainly);
            }
            assert(step_point(seq![i], c) =~= seq![i + c]);
            lemma_moved_linear(args, seq![i], a.words[0].1.index, c);
        }
    }
}

} // verus!
