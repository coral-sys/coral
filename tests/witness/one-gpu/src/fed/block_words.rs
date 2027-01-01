//! **The words of a record's block, and what the plan says of them** at a memory that has the block
//! (`stated::block_there`): the value of each word (`lemma_word`), that a copy's two ends have the
//! same words (`lemma_copied`), the facts of the two words that say which output a row takes on the
//! GPU (`lemma_feed_facts`), and which bytes the lookup reads there (`lemma_kept_read`).
#[cfg(verus_keep_ghost)]
use {
    coral_plan_ir::facts::{pair_den, word_d0_den},
    coral_plan_ir::ids::BufferIx,
    coral_spec::execution::plan_verifier::view_touches,
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::no_codecs,
    coral_spec::execution::memory::{View, *},
    super::{
        deploy::*,
        feed::*,
        fits::lemma_num,
        run::*,
        stated::{block_there, token_there},
    },
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- One word
/// Word `i` of record `k`'s block. Record 2 has position 1, the filler for its token, and takes a
/// token on the GPU: entry 0.
pub open spec fn block_word(k: nat, i: int) -> int {
    if k != 2 {
        0
    } else if i == 0 || i == 10 {
        1
    } else if i == 2 {
        0x7fff_ffff
    } else {
        0
    }
}

/// Its four bytes read as that number.
proof fn lemma_word_bytes(k: nat, i: int, bs: Seq<u8>)
    requires
        0 <= i < 12,
        bs.len() == 4 && forall|b: int|
            0 <= b < 4 ==> #[trigger] bs[b] == block_byte(k, (4 * i + b) as nat),
    ensures
        decode_word(WordKind::I32, bs) == block_word(k, i),
{
    assert(bs[0] == block_byte(k, (4 * i) as nat) && bs[1] == block_byte(k, (4 * i + 1) as nat));
    assert(bs[2] == block_byte(k, (4 * i + 2) as nat) && bs[3] == block_byte(
        k,
        (4 * i + 3) as nat,
    ));
}

/// **A word that a term loads from a slot with the block is the block's**: word `i`, where the
/// term's index is `i`.
pub proof fn lemma_word(m: Mem, a: Args, pt: Point, w: Word, s: nat, k: nat, i: int)
    requires
        block_there(m, s, k),
        a.base.contains_key(w.buffer) && a.base[w.buffer] == slot_addr(s),
        w.kind is I32 && eval_linear(a, pt, w.index) == Some(i) && 0 <= i < 12,
    ensures
        word_value(m, a, pt, w) == Some(block_word(k, i)),
{
    let at = addr_plus(slot_addr(s), 4 * i);
    assert(word_addr(a, pt, w) == Some(at));
    assert forall|b: int| 0 <= b < 4 implies (#[trigger] m.bytes.contains_key(addr_plus(at, b)))
        && m.bytes[addr_plus(at, b)] == block_byte(k, (4 * i + b) as nat) by {
        let o = (4 * i + b) as nat;
        assert(addr_plus(at, b) == addr_plus(slot_addr(s), o as int));
        assert(m.bytes.contains_key(addr_plus(slot_addr(s), o as int)));
    }
    let bs = Seq::new(4, |b: int| m.bytes[addr_plus(at, b)]);
    assert(read_bytes(m, at, 4) == Some(bs));
    assert forall|b: int| 0 <= b < 4 implies #[trigger] bs[b] == block_byte(
        k,
        (4 * i + b) as nat,
    ) by {
        assert(m.bytes.contains_key(addr_plus(at, b)));
    }
    lemma_word_bytes(k, i, bs);
}

// ---------------------------------------------------------------- Terms
/// `c + n * v`, where the variable has the value `x`.
pub proof fn lemma_term(a: Args, pt: Point, c: int, n: int, v: Var, x: int)
    requires
        var_val(a, pt, v) == Some(x),
    ensures
        eval_linear(a, pt, term(c, n, v)) == Some(c + n * x),
{
    let l = term(c, n, v);
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    assert(l.terms.len() == 1 && l.terms[0] == (n, v));
    assert(l.stride_terms.len() == 0);
}

/// `l + n * word`, at the block's one row, where `l` is `c`.
proof fn lemma_of_word(m: Mem, a: Args, pt: Point, l: Linear, n: int, at: int, k: nat, c: int)
    requires
        there(m, a, k),
        pt.len() > 0 && pt[0] == 0,
        eval_linear(a, pt, l) == Some(c),
        0 <= at < 12,
    ensures
        eval_affine(m, a, pt, of_word(l, n, at)) == Some(c + n * block_word(k, at)),
{
    let t = of_word(l, n, at);
    lemma_term(a, pt, at, 1, dim(0), 0);
    lemma_word(m, a, pt, feed_word(at), 17, k, at);
    reveal_with_fuel(sum_words, 2);
    assert(t.words.len() == 1 && t.words[0] == (n, feed_word(at)));
}

/// Record `k`'s block is on the GPU, where buffer 3 lies, and the record's parameter `prev`, the
/// number of outputs that it finds, is `k - 1`.
pub open spec fn there(m: Mem, a: Args, k: nat) -> bool {
    &&& block_there(m, 17, k) && 0 < k < 3
    &&& a.base.contains_key(BufferId(3)) && a.base[BufferId(3)] == slot_addr(17)
    &&& a.ints.contains_key(ParamId(1)) && a.ints[ParamId(1)] == k - 1
}

// ---------------------------------------------------------------- Facts
/// Two lists of facts that hold, one after the other.
pub proof fn lemma_ints_both(x: Seq<MemAssert>, y: Seq<MemAssert>, m: Mem, a: Args)
    requires
        ints_hold(x, m, a) && ints_hold(y, m, a),
    ensures
        ints_hold(x + y, m, a),
{
    let s = x + y;
    assert forall|i: int| 0 <= i < s.len() implies !(s[i] is Stores) && holds(
        no_codecs(),
        m,
        a,
        IMap::empty(),
        #[trigger] s[i],
        IMap::empty(),
    ) by {
        if i < x.len() {
            assert(s[i] == x[i]);
        } else {
            assert(s[i] == y[i - x.len()]);
        }
    }
}

/// The fact holds, and says neither what a place stores nor that two places lie apart.
#[verifier::opaque]
pub open spec fn fact_right(f: MemAssert, m: Mem, a: Args) -> bool {
    !(f is Stores) && !(f is Apart) && holds(no_codecs(), m, a, IMap::empty(), f, IMap::empty())
}

/// A list of such facts holds.
pub proof fn lemma_facts_right(s: Seq<MemAssert>, m: Mem, a: Args)
    requires
        forall|i: int| 0 <= i < s.len() ==> fact_right(#[trigger] s[i], m, a),
    ensures
        ints_hold(s, m, a),
        forall|i: int| 0 <= i < s.len() ==> !((#[trigger] s[i]) is Apart),
{
    reveal(fact_right);
}

/// `l` is `c` at the block's one row.
#[verifier::opaque]
spec fn at_row(a: Args, l: Linear, c: int) -> bool {
    forall|pt: Point| pt.len() == 1 && #[trigger] pt[0] == 0 ==> eval_linear(a, pt, l) == Some(c)
}

/// So is a number.
proof fn lemma_num_at_row(m: Mem, a: Args, c: int)
    ensures
        at_row(a, num(c), c),
{
    reveal(at_row);
    assert forall|pt: Point| pt.len() == 1 && #[trigger] pt[0] == 0 implies eval_linear(
        a,
        pt,
        num(c),
    ) == Some(c) by {
        lemma_num(m, a, pt, c);
    }
}

/// And `prev - 1`.
proof fn lemma_prev_at_row(m: Mem, a: Args, k: nat)
    requires
        there(m, a, k),
    ensures
        at_row(a, term(-1, 1, prev()), k - 2),
{
    reveal(at_row);
    assert forall|pt: Point| pt.len() == 1 && #[trigger] pt[0] == 0 implies eval_linear(
        a,
        pt,
        term(-1, 1, prev()),
    ) == Some(k - 2) by {
        lemma_term(a, pt, -1, 1, prev(), k - 1);
    }
}

/// A fact of the block's one row, without a guard or with the one that the row takes a word on the
/// GPU.
proof fn lemma_row_says(m: Mem, a: Args, k: nat, guarded: bool, l: Linear, n: int, at: int, c: int)
    requires
        there(m, a, k) && 0 <= at < 12,
        at_row(a, l, c),
        (!guarded || k == 2) ==> c + n * block_word(k, at) >= 0,
    ensures
        fact_right(
            row_says(
                if guarded {
                    fed_guard()
                } else {
                    Seq::empty()
                },
                of_word(l, n, at),
            ),
            m,
            a,
        ),
{
    reveal(fact_right);
    reveal(at_row);
    let gs = if guarded {
        fed_guard()
    } else {
        Seq::empty()
    };
    assert forall|pt: Point| #[trigger] in_box(a, pt, 1, seq![num(1)]) implies guards_defined(
        m,
        a,
        pt,
        gs,
    ) && (guards_hold(m, a, pt, gs) ==> (eval_affine(m, a, pt, of_word(l, n, at)) matches Some(v)
        && v >= 0)) by {
        lemma_num(m, a, pt, 1);
        assert(seq![num(1)][0] == num(1));
        assert(pt.len() == 1 && pt[0] == 0);
        lemma_of_word(m, a, pt, l, n, at, k, c);
        if guarded {
            lemma_fed_guard(m, a, pt, k);
        }
    }
}

/// The guard `has >= 1` has a value at the block's row, and holds in record 2 alone.
proof fn lemma_fed_guard(m: Mem, a: Args, pt: Point, k: nat)
    requires
        there(m, a, k),
        pt.len() > 0 && pt[0] == 0,
    ensures
        guards_defined(m, a, pt, fed_guard()),
        guards_hold(m, a, pt, fed_guard()) <==> k == 2,
{
    let gs = fed_guard();
    lemma_num(m, a, pt, -1);
    lemma_of_word(m, a, pt, num(-1), 1, 10, k, -1);
    assert(gs.len() == 1 && gs[0] == of_word(num(-1), 1, 10));
    if guards_hold(m, a, pt, gs) {
        assert(eval_affine(m, a, pt, gs[0]) == Some(-1 + block_word(k, 10)));
    }
}

/// The six facts, one by one.
proof fn lemma_six_facts()
    ensures
        feed_facts().len() == 6,
        feed_facts()[0] == row_says(Seq::empty(), of_word(num(0), 1, 10)) && feed_facts()[1]
            == row_says(Seq::empty(), of_word(num(1), -1, 10)),
        feed_facts()[2] == row_says(Seq::empty(), of_word(num(0x8000_0000), 1, 11)),
        feed_facts()[3] == row_says(fed_guard(), of_word(num(0), 1, 11)) && feed_facts()[4]
            == row_says(fed_guard(), of_word(num(0), -1, 11)),
        feed_facts()[5] == row_says(fed_guard(), of_word(term(-1, 1, prev()), -1, 11)),
{
}

/// **The facts of the two words hold.**
pub proof fn lemma_feed_facts(m: Mem, a: Args, k: nat)
    requires
        there(m, a, k),
    ensures
        ints_hold(feed_facts(), m, a),
        forall|i: int| 0 <= i < feed_facts().len() ==> !((#[trigger] feed_facts()[i]) is Apart),
{
    lemma_num_at_row(m, a, 0);
    lemma_num_at_row(m, a, 1);
    lemma_num_at_row(m, a, 0x8000_0000);
    lemma_prev_at_row(m, a, k);
    lemma_row_says(m, a, k, false, num(0), 1, 10, 0);
    lemma_row_says(m, a, k, false, num(1), -1, 10, 1);
    lemma_row_says(m, a, k, false, num(0x8000_0000), 1, 11, 0x8000_0000);
    lemma_row_says(m, a, k, true, num(0), 1, 11, 0);
    lemma_row_says(m, a, k, true, num(0), -1, 11, 0);
    lemma_row_says(m, a, k, true, term(-1, 1, prev()), -1, 11, k - 2);
    lemma_six_facts();
    let s = feed_facts();
    assert forall|i: int| 0 <= i < s.len() implies fact_right(#[trigger] s[i], m, a) by {
        assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4 || i == 5);
    }
    lemma_facts_right(s, m, a);
}

/// The token's eight bytes read as the number that the record gives: 1, then 0.
proof fn lemma_token_word(m: Mem, a: Args, pt: Point, k: nat)
    requires
        token_there(m, k) && 0 < k < 3,
        a.base.contains_key(BufferId(4)) && a.base[BufferId(4)] == slot_addr(18),
        pt.len() > 0 && pt[0] == 0,
    ensures
        word_value(m, a, pt, token_word()) == Some(2 - k),
{
    let w = token_word();
    let at = addr_plus(slot_addr(18), 8 * 0int);
    lemma_term(a, pt, 0, 1, dim(0), 0);
    assert(eval_linear(a, pt, w.index) == Some(0int));
    assert(word_addr(a, pt, w) == Some(at));
    assert forall|b: int| 0 <= b < 8 implies (#[trigger] m.bytes.contains_key(addr_plus(at, b)))
        && m.bytes[addr_plus(at, b)] == token_byte(k, b as nat) by {
        assert(addr_plus(at, b) == addr_plus(slot_addr(18), (b as nat) as int));
        assert(m.bytes.contains_key(addr_plus(slot_addr(18), (b as nat) as int)));
    }
    let bs = Seq::new(8, |b: int| m.bytes[addr_plus(at, b)]);
    assert(read_bytes(m, at, 8) == Some(bs));
    assert forall|b: int| 0 <= b < 8 implies #[trigger] bs[b] == token_byte(k, b as nat) by {
        assert(m.bytes.contains_key(addr_plus(at, b)));
    }
    let (lo, hi) = (bs.subrange(0, 4), bs.subrange(4, 8));
    assert(lo[0] == bs[0] && lo[1] == bs[1] && lo[2] == bs[2] && lo[3] == bs[3]);
    assert(hi[0] == bs[4] && hi[1] == bs[5] && hi[2] == bs[6] && hi[3] == bs[7]);
    assert(decode_word(WordKind::I64, bs) == 2 - k);
}

/// One of the sampler's two facts, `c + n * token >= 0`.
proof fn lemma_token_says(m: Mem, a: Args, k: nat, c: int, n: int)
    requires
        token_there(m, k) && 0 < k < 3,
        a.base.contains_key(BufferId(4)) && a.base[BufferId(4)] == slot_addr(18),
        c + n * (2 - k) >= 0,
    ensures
        fact_right(row_says(Seq::empty(), of_token(c, n)), m, a),
{
    reveal(fact_right);
    let gs = Seq::<Affine>::empty();
    assert forall|pt: Point| #[trigger] in_box(a, pt, 1, seq![num(1)]) implies guards_defined(
        m,
        a,
        pt,
        gs,
    ) && (guards_hold(m, a, pt, gs) ==> (eval_affine(m, a, pt, of_token(c, n)) matches Some(v) && v
        >= 0)) by {
        lemma_num(m, a, pt, 1);
        lemma_num(m, a, pt, c);
        assert(seq![num(1)][0] == num(1));
        assert(pt.len() == 1 && pt[0] == 0);
        lemma_token_word(m, a, pt, k);
        reveal_with_fuel(sum_words, 2);
        let t = of_token(c, n);
        assert(t.words.len() == 1 && t.words[0] == (n, token_word()));
    }
}

/// **The sampler's token is 0 or 1**, where the memory has it.
pub proof fn lemma_token_facts(m: Mem, a: Args, k: nat)
    requires
        token_there(m, k) && 0 < k < 3,
        a.base.contains_key(BufferId(4)) && a.base[BufferId(4)] == slot_addr(18),
    ensures
        ints_hold(token_facts(), m, a),
{
    lemma_token_says(m, a, k, 0, 1);
    lemma_token_says(m, a, k, 1, -1);
    let s = token_facts();
    assert(s.len() == 2);
    assert forall|i: int| 0 <= i < s.len() implies fact_right(#[trigger] s[i], m, a) by {
        assert(i == 0 || i == 1);
    }
    lemma_facts_right(s, m, a);
}

/// **`prev` is 0 or 1**, whatever the memory.
pub proof fn lemma_prev_bounds(m: Mem, a: Args, p: int)
    requires
        a.ints.contains_key(ParamId(1)) && a.ints[ParamId(1)] == p && 0 <= p <= 1,
    ensures
        ints_hold(seq![prev_bounded(0, 1), prev_bounded(1, -1)], m, a),
{
    let s = seq![prev_bounded(0, 1), prev_bounded(1, -1)];
    assert forall|pt: Point, c: int, n: int|
        #![trigger eval_affine(m, a, pt, plain(term(c, n, prev())))]
        eval_affine(m, a, pt, plain(term(c, n, prev()))) == Some(c + n * p) by {
        lemma_term(a, pt, c, n, prev(), p);
        reveal_with_fuel(sum_words, 1);
    }
    assert(s.len() == 2 && s[0] == prev_bounded(0, 1) && s[1] == prev_bounded(1, -1));
}

// ---------------------------------------------------------------- A copy's two ends
/// One of the two facts of `copied_words` holds: each of the 12 words of one end less the same word
/// of the other is at least 0, since the two are equal.
proof fn lemma_pair(m: Mem, a: Args, x: u64, y: u64, s: nat, t: nat, k: nat)
    requires
        block_there(m, s, k) && block_there(m, t, k),
        a.base.contains_key(BufferId(x as nat)) && a.base[BufferId(x as nat)] == slot_addr(s),
        a.base.contains_key(BufferId(y as nat)) && a.base[BufferId(y as nat)] == slot_addr(t),
    ensures
        pair_den(BufferIx(x), BufferIx(y), 12) is AllHold,
        holds(
            no_codecs(),
            m,
            a,
            IMap::empty(),
            pair_den(BufferIx(x), BufferIx(y), 12),
            IMap::empty(),
        ),
{
    let (wx, wy) = (word_d0_den(BufferIx(x)), word_d0_den(BufferIx(y)));
    let c = Affine { linear: num(0), words: seq![(1int, wx), (-1int, wy)] };
    assert(pair_den(BufferIx(x), BufferIx(y), 12) == (MemAssert::AllHold {
        rank: 1,
        bounds: seq![num(12)],
        guards: Seq::empty(),
        conclusion: c,
    }));
    assert forall|pt: Point| #[trigger] in_box(a, pt, 1, seq![num(12)]) implies eval_affine(
        m,
        a,
        pt,
        c,
    ) == Some(0int) by {
        lemma_num(m, a, pt, 12);
        lemma_num(m, a, pt, 0);
        assert(seq![num(12)][0] == num(12));
        lemma_term(a, pt, 0, 1, dim(0), pt[0]);
        lemma_word(m, a, pt, wx, s, k, pt[0]);
        lemma_word(m, a, pt, wy, t, k, pt[0]);
        reveal_with_fuel(sum_words, 3);
        assert(c.words.len() == 2 && c.words[0] == (1int, wx) && c.words[1] == (-1int, wy));
    }
}

/// **A copy of the block says that the 12 words of its two ends are the same**, and they are.
pub proof fn lemma_copied(m: Mem, a: Args, to: u64, from: u64, s: nat, t: nat, k: nat)
    requires
        block_there(m, s, k) && block_there(m, t, k),
        a.base.contains_key(BufferId(to as nat)) && a.base[BufferId(to as nat)] == slot_addr(s),
        a.base.contains_key(BufferId(from as nat)) && a.base[BufferId(from as nat)] == slot_addr(t),
    ensures
        ints_hold(copied_words(to, from, 12), m, a),
{
    lemma_pair(m, a, to, from, s, t, k);
    lemma_pair(m, a, from, to, t, s, k);
    let p = copied_words(to, from, 12);
    assert(p.len() == 2 && p[0] == pair_den(BufferIx(to), BufferIx(from), 12) && p[1] == pair_den(
        BufferIx(from),
        BufferIx(to),
        12,
    ));
}

// ---------------------------------------------------------------- What the lookup reads of the
// kept token
/// The bytes of word `at` of the block lie in its slot.
proof fn lemma_feed_word_bytes(a: Args, pt: Point, at: int, x: Addr)
    requires
        a.base.contains_key(BufferId(3)) && a.base[BufferId(3)] == slot_addr(17),
        pt.len() > 0 && pt[0] == 0 && 0 <= at < 12,
        word_bytes(a, pt, feed_word(at)).contains(x),
    ensures
        slot_bytes(17).contains(x),
{
    lemma_term(a, pt, at, 1, dim(0), 0);
    let first = addr_plus(slot_addr(17), 4 * at);
    assert(word_addr(a, pt, feed_word(at)) == Some(first));
    assert(byte_range(first, 4).contains(x));
    assert(in_slot(x, 17));
}

/// The view's one point, and its one cell there: the kept token's 8 bytes.
proof fn lemma_kept_point(m: Mem, a: Args, k: nat, p: Point)
    requires
        there(m, a, k),
        a.base.contains_key(BufferId(4)) && a.base[BufferId(4)] == slot_addr(18),
    ensures
        in_box(a, p, kept_entry_view().rank, kept_entry_view().bounds) <==> p == seq![0int],
        guards_hold(m, a, seq![0int], kept_entry_view().guards) <==> k == 2,
        cell_bytes(m, a, seq![0int], kept_cell(num(0))) == slot_bytes(18),
        kept_entry_view().cells.len() == 1 && kept_entry_view().cells[0] == kept_cell(num(0))
            && kept_entry_view().write_units.len() == 0,
{
    let v = kept_entry_view();
    let pt: Point = seq![0];
    lemma_num(m, a, p, 1);
    lemma_num(m, a, pt, 0);
    assert(v.bounds.len() == 1 && v.bounds[0] == num(1));
    if in_box(a, p, v.rank, v.bounds) {
        assert(p =~= pt);
    }
    lemma_fed_guard(m, a, pt, k);
    lemma_of_word(m, a, pt, num(0), 8, 11, k, 0);
    assert(cell_addr(m, a, pt, kept_cell(num(0))) == Some(slot_addr(18)));
    assert(cell_bytes(m, a, pt, kept_cell(num(0))) =~= slot_bytes(18));
}

/// The words that the view's guard and cell load lie in the block.
proof fn lemma_kept_words(a: Args, x: Addr)
    requires
        a.base.contains_key(BufferId(3)) && a.base[BufferId(3)] == slot_addr(17),
        guards_reads(a, seq![0int], kept_entry_view().guards).contains(x) || cells_reads(
            a,
            seq![0int],
            kept_entry_view().cells,
        ).contains(x),
    ensures
        slot_bytes(17).contains(x),
{
    let (v, pt) = (kept_entry_view(), seq![0int]);
    let (g, c) = (of_word(num(-1), 1, 10), kept_cell(num(0)));
    assert(v.guards.len() == 1 && v.guards[0] == g && g.words.len() == 1 && g.words[0].1
        == feed_word(10));
    assert(v.cells.len() == 1 && v.cells[0] == c && c.offset.words.len() == 1 && c.offset.words[0].1
        == feed_word(11));
    if guards_reads(a, pt, v.guards).contains(x) {
        assert(affine_reads(a, pt, g).contains(x));
        lemma_feed_word_bytes(a, pt, 10, x);
    } else {
        assert(affine_reads(a, pt, c.offset).contains(x));
        lemma_feed_word_bytes(a, pt, 11, x);
    }
}

/// **The kept token is read in record 2 alone**: beside words of the block, the view's bytes are
/// the token's 8, or none.
pub proof fn lemma_kept_read(m: Mem, a: Args, k: nat)
    requires
        there(m, a, k),
        a.base.contains_key(BufferId(4)) && a.base[BufferId(4)] == slot_addr(18),
    ensures
        forall|x: Addr| #[trigger]
            view_footprint(m, a, kept_entry_view()).contains(x) ==> slot_bytes(17).contains(x) || k
                == 2 && slot_bytes(18).contains(x),
        k == 2 ==> forall|x: Addr| #[trigger]
            slot_bytes(18).contains(x) ==> view_footprint(m, a, kept_entry_view()).contains(x),
{
    let v = kept_entry_view();
    let pt: Point = seq![0];
    lemma_kept_point(m, a, k, pt);
    if k == 2 {
        assert forall|x: Addr| #[trigger] slot_bytes(18).contains(x) implies view_footprint(
            m,
            a,
            v,
        ).contains(x) by {
            assert(cell_bytes(m, a, pt, v.cells[0]).contains(x));
            assert(in_box(a, pt, v.rank, v.bounds));
        }
    }
    assert(a.base.contains_key(BufferId(3)) && a.base[BufferId(3)] == slot_addr(17)) by {
        reveal(there);
    }
    assert forall|x: Addr| #[trigger] view_footprint(m, a, v).contains(x) implies slot_bytes(
        17,
    ).contains(x) || k == 2 && slot_bytes(18).contains(x) by {
        let p = choose|p: Point| #[trigger]
            in_box(a, p, v.rank, v.bounds) && (guards_reads(a, p, v.guards).contains(x)
                || cells_reads(a, p, v.cells).contains(x) || cells_reads(
                a,
                p,
                v.write_units,
            ).contains(x) || (guards_hold(m, a, p, v.guards) && cells_bytes(
                m,
                a,
                p,
                v.cells,
            ).contains(x)));
        lemma_kept_point(m, a, k, p);
        if guards_reads(a, pt, v.guards).contains(x) || cells_reads(a, pt, v.cells).contains(x) {
            lemma_kept_words(a, x);
        } else if cells_reads(a, pt, v.write_units).contains(x) {
            reveal(cells_reads);
        } else {
            assert(v.cells[0] == kept_cell(num(0)));
        }
    }
}

/// The view names two buffers: the kept token's cells and the block's words.
pub proof fn lemma_kept_touches(b: BufferId)
    ensures
        view_touches(kept_entry_view(), b) <==> b.0 == 3 || b.0 == 4,
{
    let v = kept_entry_view();
    let g = of_word(num(-1), 1, 10);
    assert(v.cells.len() == 1 && v.cells[0] == kept_cell(num(0)) && v.guards.len() == 1
        && v.guards[0] == g && v.write_units.len() == 0);
    assert(g.words.len() == 1 && g.words[0] == (1int, feed_word(10)));
    assert(v.cells[0].offset.words.len() == 1 && v.cells[0].offset.words[0] == (
        8int,
        feed_word(11),
    ));
}

} // verus!
