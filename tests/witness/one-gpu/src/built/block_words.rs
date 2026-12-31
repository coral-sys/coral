//! **A copy of a record's block says that the words of its two ends are the same, and they are**
//! (`lemma_copied`), at any memory whose two ends hold the same bytes. No word's value is read: two
//! words of the same four bytes are one number.
#[cfg(verus_keep_ghost)]
use {
    super::{deploy::*, run::*, size::*, stated::*},
    coral_plan_ir::facts::{pair_den, word_d0_den},
    coral_plan_ir::ids::BufferIx,
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::no_codecs,
    coral_spec::execution::memory::*,
    crate::fits::lemma_num,
    crate::values::lemma_term,
};
use vstd::prelude::*;

verus! {

/// Buffer `b` lies in slot `s`.
pub open spec fn lies_in(a: Args, b: u64, s: nat) -> bool {
    a.base.contains_key(BufferId(b as nat)) && a.base[BufferId(b as nat)] == slot_addr(s)
}

/// Word `d0` of the two ends has a value, and it is one.
proof fn lemma_same_word(m: Mem, a: Args, pt: Point, x: u64, y: u64, s: nat, t: nat)
    requires
        ends_same(m, s, t) && lies_in(a, x, s) && lies_in(a, y, t),
        pt.len() == 1 && 0 <= pt[0] < BLOCK_WORDS,
    ensures
        word_value(m, a, pt, word_d0_den(BufferIx(x))) is Some,
        word_value(m, a, pt, word_d0_den(BufferIx(x))) == word_value(
            m,
            a,
            pt,
            word_d0_den(BufferIx(y)),
        ),
{
    let i = pt[0];
    let (wx, wy) = (word_d0_den(BufferIx(x)), word_d0_den(BufferIx(y)));
    let (ax, ay) = (addr_plus(slot_addr(s), 4 * i), addr_plus(slot_addr(t), 4 * i));
    lemma_term(a, pt, 0, 1, dim(0), i);
    assert(wx.index == term(0, 1, dim(0)) && wy.index == term(0, 1, dim(0)));
    assert(word_addr(a, pt, wx) == Some(ax) && word_addr(a, pt, wy) == Some(ay));
    assert forall|b: int|
        #![trigger addr_plus(ax, b)]
        #![trigger addr_plus(ay, b)]
        0 <= b < 4 implies m.bytes.contains_key(addr_plus(ax, b)) && m.bytes.contains_key(
        addr_plus(ay, b),
    ) && m.bytes[addr_plus(ax, b)] == m.bytes[addr_plus(ay, b)] by {
        let o = (4 * i + b) as nat;
        assert(byte_same(m, s, t, o));
        assert(addr_plus(ax, b) == addr_plus(slot_addr(s), o as int) && addr_plus(ay, b)
            == addr_plus(slot_addr(t), o as int));
    }
    let (bx, by) = (
        Seq::new(4, |b: int| m.bytes[addr_plus(ax, b)]),
        Seq::new(4, |b: int| m.bytes[addr_plus(ay, b)]),
    );
    assert(read_bytes(m, ax, 4) == Some(bx) && read_bytes(m, ay, 4) == Some(by));
    assert(bx =~= by);
}

/// Word `d0` of one end less that of the other is 0.
proof fn lemma_pair(m: Mem, a: Args, x: u64, y: u64, s: nat, t: nat)
    requires
        ends_same(m, s, t) && lies_in(a, x, s) && lies_in(a, y, t),
    ensures
        pair_den(BufferIx(x), BufferIx(y), BLOCK_WORDS as int) is AllHold,
        holds(
            no_codecs(),
            m,
            a,
            IMap::empty(),
            pair_den(BufferIx(x), BufferIx(y), BLOCK_WORDS as int),
            IMap::empty(),
        ),
{
    let n = BLOCK_WORDS as int;
    let (wx, wy) = (word_d0_den(BufferIx(x)), word_d0_den(BufferIx(y)));
    let c = Affine { linear: num(0), words: seq![(1int, wx), (-1int, wy)] };
    assert(pair_den(BufferIx(x), BufferIx(y), n) == (MemAssert::AllHold {
        rank: 1,
        bounds: seq![num(n)],
        guards: Seq::empty(),
        conclusion: c,
    }));
    assert forall|pt: Point| #[trigger] in_box(a, pt, 1, seq![num(n)]) implies eval_affine(
        m,
        a,
        pt,
        c,
    ) == Some(0int) by {
        lemma_num(m, a, pt, n);
        lemma_num(m, a, pt, 0);
        assert(seq![num(n)][0] == num(n));
        assert(eval_linear(a, pt, seq![num(n)][0]) == Some(n));
        lemma_same_word(m, a, pt, x, y, s, t);
        reveal_with_fuel(sum_words, 3);
        assert(c.words.len() == 2 && c.words[0] == (1int, wx) && c.words[1] == (-1int, wy));
    }
}

/// **A copy of the block says that the words of its two ends are the same**, and they are. `from`
/// lies in slot `s`, `to` in slot `t`.
pub proof fn lemma_copied(m: Mem, a: Args, to: u64, from: u64, s: nat, t: nat)
    requires
        ends_same(m, s, t) && lies_in(a, from, s) && lies_in(a, to, t),
    ensures
        ints_hold(copied_words(to, from, BLOCK_WORDS as int), m, a),
{
    let n = BLOCK_WORDS as int;
    assert(ends_same(m, t, s)) by {
        assert forall|o: nat| o < 4 * BLOCK_WORDS implies #[trigger] byte_same(m, t, s, o) by {
            assert(byte_same(m, s, t, o));
        }
    }
    lemma_pair(m, a, to, from, t, s);
    lemma_pair(m, a, from, to, s, t);
    let p = copied_words(to, from, n);
    assert(p.len() == 2 && p[0] == pair_den(BufferIx(to), BufferIx(from), n) && p[1] == pair_den(
        BufferIx(from),
        BufferIx(to),
        n,
    ));
}

} // verus!
