//! Integer facts that hold of some known bytes hold of every memory with those bytes
//! (`lemma_ints_hold_extend`): the step from what `ints_ok` checks to the device's memory.
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// `m2` has every byte `m1` has, with the same value.
// verus-lint: allow(no-new-open-spec): the premise of lemma_ints_hold_extend, which its callers prove
#[verifier::opaque]
pub open spec fn extends(m1: Mem, m2: Mem) -> bool {
    forall|x: Addr| #[trigger]
        m1.bytes.contains_key(x) ==> m2.bytes.contains_key(x) && m2.bytes[x] == m1.bytes[x]
}

/// **Integer facts of some known bytes hold of every memory that has those bytes.** Every guard and
/// value the facts read is defined on the known bytes already, so more bytes change none of them.
pub proof fn lemma_ints_hold_extend(asserts: Seq<MemAssert>, m1: Mem, m2: Mem, args: Args)
    requires
        extends(m1, m2),
        ints_hold(asserts, m1, args),
    ensures
        ints_hold(asserts, m2, args),
{
    reveal(ints_hold);
    assert forall|k: int| 0 <= k < asserts.len() implies !(asserts[k] is Stores) && holds(
        no_codecs(),
        m2,
        args,
        IMap::empty(),
        #[trigger] asserts[k],
        IMap::empty(),
    ) by {
        lemma_holds_extend(asserts[k], m1, m2, args);
    }
}

proof fn lemma_holds_extend(a: MemAssert, m1: Mem, m2: Mem, args: Args)
    requires
        extends(m1, m2),
        !(a is Stores),
        holds(no_codecs(), m1, args, IMap::empty(), a, IMap::empty()),
    ensures
        holds(no_codecs(), m2, args, IMap::empty(), a, IMap::empty()),
{
    reveal(holds);
    match a {
        MemAssert::Stores { .. } => {},
        MemAssert::AllHold { rank, bounds, guards, conclusion } => {
            assert forall|pt: Point| #[trigger]
                in_box(args, pt, rank, bounds) implies guards_defined(m2, args, pt, guards) && (
            guards_hold(m2, args, pt, guards) ==> (eval_affine(
                m2,
                args,
                pt,
                conclusion,
            ) matches Some(c) && c >= 0)) by {
                lemma_guards_extend(m1, m2, args, pt, guards);
                if guards_hold(m1, args, pt, guards) {
                    lemma_affine_extend(m1, m2, args, pt, conclusion);
                }
            }
        },
        MemAssert::Distinct { rank, bounds, guards, value } => {
            assert forall|pt: Point| #[trigger]
                in_box(args, pt, rank, bounds) implies guards_defined(m2, args, pt, guards) && (
            guards_hold(m2, args, pt, guards) == guards_hold(m1, args, pt, guards)) && (guards_hold(
                m2,
                args,
                pt,
                guards,
            ) ==> eval_affine(m2, args, pt, value) is Some && eval_affine(m2, args, pt, value)
                == eval_affine(m1, args, pt, value)) by {
                lemma_guards_extend(m1, m2, args, pt, guards);
                if guards_hold(m1, args, pt, guards) {
                    lemma_affine_extend(m1, m2, args, pt, value);
                }
            }
        },
        MemAssert::Apart { left, right } => {
            assert forall|pt: Point| #[trigger]
                in_box(args, pt, left.rank, left.bounds) implies guards_defined(
                m2,
                args,
                pt,
                left.guards,
            ) && (guards_hold(m2, args, pt, left.guards) == guards_hold(m1, args, pt, left.guards))
                && (guards_hold(m2, args, pt, left.guards) ==> eval_affine(
                m2,
                args,
                pt,
                left.value,
            ) is Some && eval_affine(m2, args, pt, left.value) == eval_affine(
                m1,
                args,
                pt,
                left.value,
            )) by {
                lemma_guards_extend(m1, m2, args, pt, left.guards);
                if guards_hold(m1, args, pt, left.guards) {
                    lemma_affine_extend(m1, m2, args, pt, left.value);
                }
            }
            assert forall|pt: Point| #[trigger]
                in_box(args, pt, right.rank, right.bounds) implies guards_defined(
                m2,
                args,
                pt,
                right.guards,
            ) && (guards_hold(m2, args, pt, right.guards) == guards_hold(
                m1,
                args,
                pt,
                right.guards,
            )) && (guards_hold(m2, args, pt, right.guards) ==> eval_affine(
                m2,
                args,
                pt,
                right.value,
            ) is Some && eval_affine(m2, args, pt, right.value) == eval_affine(
                m1,
                args,
                pt,
                right.value,
            )) by {
                lemma_guards_extend(m1, m2, args, pt, right.guards);
                if guards_hold(m1, args, pt, right.guards) {
                    lemma_affine_extend(m1, m2, args, pt, right.value);
                }
            }
        },
    }
}

proof fn lemma_guards_extend(m1: Mem, m2: Mem, args: Args, pt: Point, gs: Seq<Affine>)
    requires
        extends(m1, m2),
        guards_defined(m1, args, pt, gs),
    ensures
        guards_defined(m2, args, pt, gs),
        guards_hold(m2, args, pt, gs) == guards_hold(m1, args, pt, gs),
{
    reveal(guards_defined);
    reveal(guards_hold);
    assert forall|k: int|
        #![trigger eval_affine(m1, args, pt, gs[k])]
        #![trigger eval_affine(m2, args, pt, gs[k])]
        0 <= k < gs.len() implies eval_affine(m2, args, pt, gs[k]) == eval_affine(
        m1,
        args,
        pt,
        gs[k],
    ) && eval_affine(m1, args, pt, gs[k]) is Some by {
        assert(eval_affine(m1, args, pt, gs[k]) is Some);
        lemma_affine_extend(m1, m2, args, pt, gs[k]);
    }
}

proof fn lemma_affine_extend(m1: Mem, m2: Mem, args: Args, pt: Point, a: Affine)
    requires
        extends(m1, m2),
        eval_affine(m1, args, pt, a) is Some,
    ensures
        eval_affine(m2, args, pt, a) == eval_affine(m1, args, pt, a),
{
    lemma_words_extend(m1, m2, args, pt, a.words, a.words.len());
}

proof fn lemma_words_extend(m1: Mem, m2: Mem, args: Args, pt: Point, ws: Seq<(int, Word)>, n: nat)
    requires
        extends(m1, m2),
        sum_words(m1, args, pt, ws, n) is Some,
    ensures
        sum_words(m2, args, pt, ws, n) == sum_words(m1, args, pt, ws, n),
    decreases n,
{
    reveal(sum_words);
    if n > 0 {
        lemma_words_extend(m1, m2, args, pt, ws, (n - 1) as nat);
        lemma_word_extend(m1, m2, args, pt, ws[n - 1].1);
    }
}

proof fn lemma_word_extend(m1: Mem, m2: Mem, args: Args, pt: Point, w: Word)
    requires
        extends(m1, m2),
        word_value(m1, args, pt, w) is Some,
    ensures
        word_value(m2, args, pt, w) == word_value(m1, args, pt, w),
{
    reveal(extends);
    reveal(read_bytes);
    let (a, n) = (word_addr(args, pt, w)->Some_0, word_width(w.kind));
    assert(read_bytes(m1, a, n) is Some);
    assert forall|k: int| 0 <= k < n implies #[trigger] m2.bytes.contains_key(addr_plus(a, k))
        && m2.bytes[addr_plus(a, k)] == m1.bytes[addr_plus(a, k)] by {
        assert(m1.bytes.contains_key(addr_plus(a, k)));
    }
    let (s1, s2) = (
        Seq::new(n, |k: int| m1.bytes[addr_plus(a, k)]),
        Seq::new(n, |k: int| m2.bytes[addr_plus(a, k)]),
    );
    assert forall|k: int| 0 <= k < n implies s1[k] == s2[k] by {
        assert(m2.bytes.contains_key(addr_plus(a, k)));
    }
    assert(s1 =~= s2);
}

} // verus!
