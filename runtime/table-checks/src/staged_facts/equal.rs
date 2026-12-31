//! **An upload's word equality is proved, not evaluated.** An upload that copies a block from the
//! host's slot states, after it, that every word of its device buffer equals the slot's word at the
//! same place: the two facts of the plan verifier's `words_equal` (`copy::host`), whose meaning is
//! `pair_den`. Evaluating them over the block in every step would cost what the block holds.
//! Instead, `staged_equal` recognizes such a fact by that meaning (`pair_of`), finds the staged
//! tables of its two buffers at byte 0, and compares their bytes over the fact's words;
//! `lemma_equality_in` proves that equal bytes give the fact. The engine owes what it owes for
//! every staged table: memory at the upload's end holds the table's bytes, for the slot because the
//! host's fill wrote them and the upload does not write its slot.
use super::StagedTable;
use coral_plan_devices::copy::host::pair_of;
use coral_plan_ir::data::AssertData;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::{byte_in, fact_in, staged_in, table_in},
    coral_math::index::lemma_split_digits,
    coral_plan_ir::facts::pair_den,
    coral_plan_ir::facts::word_d0_den,
    coral_plan_ir::ids::BufferIx,
    coral_spec::model::eval::{no_codecs, CodecEnv, Env},
    coral_spec::execution::memory::{
        addr_plus, decode_word, le_u32, Args, Mem, eval_affine, eval_linear, guards_hold, holds,
        in_box, read_bytes, sum_terms, sum_words, word_value, Affine, BufferId, Linear, MemAssert,
        Names, Point, WordKind,
    },
    vstd::arithmetic::mul::{
        lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
        lemma_mul_nonnegative,
    },
};

verus! {

/// **Fact `f` is one half of an upload's word equality** between `dst` and `src` over `n` words:
/// `words_equal`'s meaning, either way round (`pair_den(dst, src, n)` or `pair_den(src, dst, n)`),
/// its `4 * n` bytes inside the block's `len`.
pub closed spec fn equality_half(f: AssertData, dst: u64, src: u64, n: i64, len: int) -> bool {
    &&& 0 <= n && 4 * (n as int) <= len
    &&& f.den() == pair_den(BufferIx(dst), BufferIx(src), n as int) || f.den() == pair_den(
        BufferIx(src),
        BufferIx(dst),
        n as int,
    )
}

/// Memory `m` has the same bytes at buffers `a` and `b` over their first `len` bytes, all
/// initialized. `staged_equal` shows it each step from the staged tables of an upload's device
/// buffer and its slot (reveal it).
#[verifier::opaque]
pub open spec fn bytes_equal(m: Mem, args: Args, a: u64, b: u64, len: int) -> bool {
    &&& args.base.contains_key(BufferId(a as nat)) && args.base.contains_key(BufferId(b as nat))
    &&& forall|j: int| 0 <= j < len ==> #[trigger] same_byte(m, args, a, b, j)
}

/// Byte `j` of buffers `a` and `b` is initialized in both and the same.
// verus-lint: allow(no-new-open-spec): one byte of the opaque `bytes_equal`, unfolded with it
pub open spec fn same_byte(m: Mem, args: Args, a: u64, b: u64, j: int) -> bool {
    let pa = addr_plus(args.base[BufferId(a as nat)], j);
    let pb = addr_plus(args.base[BufferId(b as nat)], j);
    m.bytes.contains_key(pa) && m.bytes.contains_key(pb) && m.bytes[pa] == m.bytes[pb]
}

/// The 32-bit words at one coordinate of `x` and `y` read equal bytes, so they have one value.
proof fn lemma_words_agree(m: Mem, args: Args, pt: Point, x: u64, y: u64, n: int, len: int)
    requires
        bytes_equal(m, args, x, y, len),
        pt.len() == 1,
        0 <= pt[0] < n,
        4 * n <= len,
    ensures
        word_value(m, args, pt, word_d0_den(BufferIx(x))) is Some,
        word_value(m, args, pt, word_d0_den(BufferIx(x))) == word_value(
            m,
            args,
            pt,
            word_d0_den(BufferIx(y)),
        ),
{
    reveal(bytes_equal);
    reveal_with_fuel(sum_terms, 2);
    let (wa, wb) = (word_d0_den(BufferIx(x)), word_d0_den(BufferIx(y)));
    let i = pt[0];
    let (ba, bb) = (BufferId(x as nat), BufferId(y as nat));
    assert(eval_linear(args, pt, wa.index) == Some(i));
    assert(eval_linear(args, pt, wb.index) == Some(i));
    lemma_mul_inequality(i + 1, n, 4);
    lemma_mul_is_distributive_add_other_way(4, i, 1);
    lemma_mul_is_commutative(4, i);
    lemma_mul_nonnegative(4, i);
    assert(4 * i + 4 <= len);
    assert forall|j: int| 0 <= j < 4 implies m.bytes.contains_key(
        #[trigger] addr_plus(addr_plus(args.base[ba], 4 * i), j),
    ) && m.bytes.contains_key(addr_plus(addr_plus(args.base[bb], 4 * i), j)) && m.bytes[addr_plus(
        addr_plus(args.base[ba], 4 * i),
        j,
    )] == m.bytes[addr_plus(addr_plus(args.base[bb], 4 * i), j)] by {
        assert(0 <= 4 * i + j < len);
        assert(same_byte(m, args, x, y, 4 * i + j));
        assert(addr_plus(addr_plus(args.base[ba], 4 * i), j) == addr_plus(
            args.base[ba],
            4 * i + j,
        ));
        assert(addr_plus(addr_plus(args.base[bb], 4 * i), j) == addr_plus(
            args.base[bb],
            4 * i + j,
        ));
        assert(m.bytes[addr_plus(args.base[ba], 4 * i + j)] == m.bytes[addr_plus(
            args.base[bb],
            4 * i + j,
        )]);
    }
    let ra = read_bytes(m, addr_plus(args.base[ba], 4 * i), 4);
    let rb = read_bytes(m, addr_plus(args.base[bb], 4 * i), 4);
    assert(ra is Some && rb is Some);
    assert(ra->Some_0 =~= rb->Some_0);
}

/// `1 * a - 1 * b` with no linear part, where the two words have one value: zero.
proof fn lemma_two_words(m: Mem, args: Args, pt: Point, c: Affine)
    requires
        c.words.len() == 2,
        c.words[0].0 == 1,
        c.words[1].0 == -1,
        c.linear.constant == 0,
        c.linear.terms.len() == 0,
        c.linear.stride_terms.len() == 0,
        word_value(m, args, pt, c.words[0].1) is Some,
        word_value(m, args, pt, c.words[0].1) == word_value(m, args, pt, c.words[1].1),
    ensures
        eval_affine(m, args, pt, c) == Some(0int),
{
    reveal_with_fuel(sum_words, 3);
    let v = word_value(m, args, pt, c.words[0].1)->Some_0;
    assert(sum_words(m, args, pt, c.words, 1) == Some(v));
    assert(sum_words(m, args, pt, c.words, 2) == Some(0int));
}

/// `pair_den(x, y, n)` holds where `x` and `y` have the same bytes over the `4 * n` bytes its words
/// read.
proof fn lemma_pair_holds(m: Mem, args: Args, x: u64, y: u64, n: int, len: int)
    requires
        bytes_equal(m, args, x, y, len) || bytes_equal(m, args, y, x, len),
        0 <= n,
        4 * n <= len,
    ensures
        forall|cx: CodecEnv, names: Names, env: Env| #[trigger]
            holds(cx, m, args, names, pair_den(BufferIx(x), BufferIx(y), n), env),
{
    let bounds = seq![Linear { constant: n, terms: Seq::empty(), stride_terms: Seq::empty() }];
    let conclusion = Affine {
        linear: Linear { constant: 0, terms: Seq::empty(), stride_terms: Seq::empty() },
        words: seq![(1int, word_d0_den(BufferIx(x))), (-1int, word_d0_den(BufferIx(y)))],
    };
    assert forall|pt: Point| #[trigger] in_box(args, pt, 1, bounds) implies (eval_affine(
        m,
        args,
        pt,
        conclusion,
    ) matches Some(v) && v >= 0) by {
        assert(eval_linear(args, pt, bounds[0]) == Some(n));
        assert(0 <= pt[0] < n);
        if bytes_equal(m, args, x, y, len) {
            lemma_words_agree(m, args, pt, x, y, n, len);
        } else {
            lemma_words_agree(m, args, pt, y, x, n, len);
        }
        lemma_two_words(m, args, pt, conclusion);
    }
}

/// Two runs of four bytes that read as one 32-bit word are the same bytes: a number has one digit
/// of base 256 at each place.
proof fn lemma_one_word(a: Seq<u8>, b: Seq<u8>)
    requires
        a.len() == 4 && b.len() == 4,
        decode_word(WordKind::I32, a) == decode_word(WordKind::I32, b),
    ensures
        a[0] == b[0] && a[1] == b[1] && a[2] == b[2] && a[3] == b[3],
{
    assert(le_u32(a) == le_u32(b));
    // One digit at a time: what stands above it, times 256, and the digit.
    let (a1, b1) = (
        (a[1] + 256 * a[2] + 65536 * a[3]) as nat,
        (b[1] + 256 * b[2] + 65536 * b[3]) as nat,
    );
    assert(a1 * 256 + a[0] == b1 * 256 + b[0]);
    lemma_split_digits(a1, a[0] as nat, 256);
    lemma_split_digits(b1, b[0] as nat, 256);
    let (a2, b2) = ((a[2] + 256 * a[3]) as nat, (b[2] + 256 * b[3]) as nat);
    assert(a1 == a2 * 256 + a[1] && b1 == b2 * 256 + b[1]);
    lemma_split_digits(a2, a[1] as nat, 256);
    lemma_split_digits(b2, b[1] as nat, 256);
    lemma_split_digits(a[3] as nat, a[2] as nat, 256);
    lemma_split_digits(b[3] as nat, b[2] as nat, 256);
}

/// The index of a pair's word at the point `pt` is its one coordinate.
proof fn lemma_word_index(args: Args, pt: Point, b: BufferIx)
    requires
        pt.len() == 1,
    ensures
        eval_linear(args, pt, word_d0_den(b).index) == Some(pt[0]),
{
    reveal_with_fuel(sum_terms, 2);
}

/// A fact without guards says its conclusion at each point of its box.
proof fn lemma_fact_at(m: Mem, args: Args, a: MemAssert, pt: Point)
    requires
        holds(no_codecs(), m, args, IMap::empty(), a, IMap::empty()),
        a is AllHold && a->AllHold_guards.len() == 0,
        in_box(args, pt, a->AllHold_rank, a->AllHold_bounds),
    ensures
        eval_affine(m, args, pt, a->AllHold_conclusion) matches Some(v) && v >= 0,
{
    assert(guards_hold(m, args, pt, a->AllHold_guards));
}

/// The difference of two words has a value only where both words have one.
proof fn lemma_difference_of(m: Mem, args: Args, pt: Point, c: Affine)
    requires
        c.words.len() == 2 && c.words[0].0 == 1 && c.words[1].0 == -1,
        c.linear.constant == 0 && c.linear.terms.len() == 0 && c.linear.stride_terms.len() == 0,
        eval_affine(m, args, pt, c) matches Some(v) && v >= 0,
    ensures
        word_value(m, args, pt, c.words[0].1) matches Some(a) && word_value(
            m,
            args,
            pt,
            c.words[1].1,
        ) matches Some(b) && a >= b,
{
    reveal_with_fuel(sum_words, 3);
    assert(sum_words(m, args, pt, c.words, 2) is Some);
    assert(sum_words(m, args, pt, c.words, 1) is Some);
}

/// Where a pair's fact holds, both words have a value, and the first is at least the second.
proof fn lemma_difference(m: Mem, args: Args, pt: Point, x: BufferIx, y: BufferIx, n: int)
    requires
        holds(no_codecs(), m, args, IMap::empty(), pair_den(x, y, n), IMap::empty()),
        pt.len() == 1 && 0 <= pt[0] < n,
    ensures
        word_value(m, args, pt, word_d0_den(x)) matches Some(a) && word_value(
            m,
            args,
            pt,
            word_d0_den(y),
        ) matches Some(b) && a >= b,
{
    let f = pair_den(x, y, n);
    assert(eval_linear(args, pt, f->AllHold_bounds[0]) == Some(n));
    lemma_fact_at(m, args, f, pt);
    lemma_difference_of(m, args, pt, f->AllHold_conclusion);
}

/// A 32-bit word that has a value is four initialized bytes, and its value is theirs.
proof fn lemma_word_read(m: Mem, args: Args, pt: Point, b: BufferIx) -> (r: Seq<u8>)
    requires
        pt.len() == 1,
        word_value(m, args, pt, word_d0_den(b)) is Some,
    ensures
        r.len() == 4 && word_value(m, args, pt, word_d0_den(b)) == Some(
            decode_word(WordKind::I32, r),
        ),
        forall|k: int|
            0 <= k < 4 ==> {
                let a = addr_plus(args.base[BufferId(b.0 as nat)], 4 * pt[0] + k);
                m.bytes.contains_key(a) && #[trigger] r[k] == m.bytes[a]
            },
{
    lemma_word_index(args, pt, b);
    let base = args.base[BufferId(b.0 as nat)];
    let a = addr_plus(base, 4 * pt[0]);
    let r = read_bytes(m, a, 4)->Some_0;
    assert(read_bytes(m, a, 4) is Some);
    assert forall|k: int| 0 <= k < 4 implies m.bytes.contains_key(addr_plus(base, 4 * pt[0] + k))
        && #[trigger] r[k] == m.bytes[addr_plus(base, 4 * pt[0] + k)] by {
        assert(addr_plus(a, k) == addr_plus(base, 4 * pt[0] + k));
        assert(m.bytes.contains_key(addr_plus(a, k)));
    }
    r
}

/// **Lemma: the bytes agree where the word equality holds**, the pair both ways: the first `4 * n`
/// bytes of the two buffers are initialized and the same. This is the converse of
/// `lemma_pair_holds`: what a fill's contract states of its slot, as bytes.
pub proof fn lemma_pair_bytes(m: Mem, args: Args, x: BufferIx, y: BufferIx, n: int)
    requires
        holds(no_codecs(), m, args, IMap::empty(), pair_den(x, y, n), IMap::empty()),
        holds(no_codecs(), m, args, IMap::empty(), pair_den(y, x, n), IMap::empty()),
    ensures
        forall|j: int| 0 <= j < 4 * n ==> #[trigger] same_byte(m, args, x.0, y.0, j),
{
    assert forall|j: int| 0 <= j < 4 * n implies #[trigger] same_byte(m, args, x.0, y.0, j) by {
        let (i, k) = (j / 4, j % 4);
        let pt = seq![i];
        lemma_difference(m, args, pt, x, y, n);
        lemma_difference(m, args, pt, y, x, n);
        let (rx, ry) = (lemma_word_read(m, args, pt, x), lemma_word_read(m, args, pt, y));
        lemma_one_word(rx, ry);
        assert(4 * pt[0] + k == j);
        assert(rx[k] == ry[k]);
    }
}

/// **Lemma: the word equality holds where the bytes agree.** Fact `f` is half of an upload's word
/// equality between `dst` and `src` over `n` words, and memory `m` has the same bytes at both over
/// the block's `len` bytes (the upload staged the slot's block into its device buffer): then `f`
/// holds in `m`.
pub proof fn lemma_equality_in(
    m: Mem,
    args: Args,
    f: AssertData,
    dst: u64,
    src: u64,
    n: i64,
    len: int,
)
    requires
        equality_half(f, dst, src, n, len),
        bytes_equal(m, args, dst, src, len),
    ensures
        fact_in(m, args, f),
{
    reveal(fact_in);
    assert forall|cx: CodecEnv, names: Names, env: Env| #[trigger]
        holds(cx, m, args, names, f.den(), env) by {
        lemma_pair_holds(m, args, dst, src, n as int, len);
        lemma_pair_holds(m, args, src, dst, n as int, len);
    }
}

// ---------------------------------------------------------------- Each step
/// The staged table at byte 0 of buffer `b`, if there is one.
fn table_at(tables: &[StagedTable], b: u64) -> (r: Option<usize>)
    ensures
        r matches Some(i) ==> i < tables@.len() && tables@[i as int].buffer.0 == b
            && tables@[i as int].offset == 0,
{
    let mut i: usize = 0;
    while i < tables.len()
        invariant
            i <= tables@.len(),
        decreases tables@.len() - i,
    {
        if tables[i].buffer.0 == b && tables[i].offset == 0 {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Tables `ta` and `tb` at byte 0 of buffers `x` and `y`, held by `m`, with the same first `len`
/// bytes: those bytes are equal in `m`.
proof fn lemma_tables_equal(
    m: Mem,
    args: Args,
    ta: StagedTable,
    tb: StagedTable,
    x: u64,
    y: u64,
    len: int,
)
    requires
        table_in(m, args, ta),
        table_in(m, args, tb),
        ta.buffer.0 == x && ta.offset == 0,
        tb.buffer.0 == y && tb.offset == 0,
        0 <= len <= ta.bytes@.len(),
        len <= tb.bytes@.len(),
        forall|q: int| 0 <= q < len ==> ta.bytes@[q] == tb.bytes@[q],
    ensures
        bytes_equal(m, args, x, y, len),
{
    reveal(table_in);
    reveal(bytes_equal);
    let ba = BufferId(x as nat);
    let bb = BufferId(y as nat);
    assert(args.base.contains_key(ba) && args.base.contains_key(bb));
    assert forall|q: int| 0 <= q < len implies #[trigger] same_byte(m, args, x, y, q) by {
        assert(byte_in(m, addr_plus(args.base[ba], ta.offset + q), ta.bytes@[q]));
        assert(byte_in(m, addr_plus(args.base[bb], tb.offset + q), tb.bytes@[q]));
        assert(ta.bytes@[q] == tb.bytes@[q]);
    }
    assert(bytes_equal(m, args, x, y, len));
}

/// A word pair between `dst` and `src`, either way round, inside `len` bytes, is `equality_half`.
pub(super) proof fn lemma_half(f: AssertData, dst: u64, src: u64, n: i64, len: int)
    requires
        0 <= n && 4 * (n as int) <= len,
        f.den() == pair_den(BufferIx(dst), BufferIx(src), n as int) || f.den() == pair_den(
            BufferIx(src),
            BufferIx(dst),
            n as int,
        ),
    ensures
        equality_half(f, dst, src, n, len),
{
}

/// **Fact `f` holds because two staged tables agree**: `f` is one half of `words_equal`'s word
/// equality between buffers `x` and `y` over `n` words, both buffers have a staged table at byte 0,
/// and the two tables' first `4 * n` bytes are equal. Costs `4 * n` byte comparisons; `false` says
/// nothing about `f`, which is then evaluated as any fact.
pub(super) fn staged_equal(f: &AssertData, tables: &[StagedTable]) -> (r: bool)
    ensures
        r ==> forall|m: Mem, args: Args| #[trigger]
            staged_in(m, args, tables@) ==> fact_in(m, args, *f),
{
    let (x, y, n) = match pair_of(f) {
        Some((xb, yb, n)) => (xb.0, yb.0, n),
        None => return false,
    };
    let (i, j) = match (table_at(tables, x), table_at(tables, y)) {
        (Some(i), Some(j)) => (i, j),
        _ => return false,
    };
    let (a, b) = (tables[i].bytes, tables[j].bytes);
    if n < 0 || n as u64 > (a.len() / 4) as u64 || n as u64 > (b.len() / 4) as u64 {
        return false;
    }
    let len: usize = 4 * n as usize;
    let mut k: usize = 0;
    while k < len
        invariant
            k <= len,
            len <= a@.len(),
            len <= b@.len(),
            forall|q: int| 0 <= q < k ==> a@[q] == b@[q],
        decreases len - k,
    {
        if a[k] != b[k] {
            return false;
        }
        k += 1;
    }
    proof {
        assert forall|m: Mem, args: Args| #[trigger] staged_in(m, args, tables@) implies fact_in(
            m,
            args,
            *f,
        ) by {
            reveal(staged_in);
            assert(table_in(m, args, tables@[i as int]));
            assert(table_in(m, args, tables@[j as int]));
            lemma_tables_equal(m, args, tables@[i as int], tables@[j as int], x, y, len as int);
            lemma_equality_in(m, args, *f, x, y, n, len as int);
        }
    }
    true
}

} // verus!
#[cfg(test)]
mod tests {
    use super::super::{facts_hold, FactScratch, Upload};
    use super::*;
    use coral_plan_devices::copy::host::words_equal;
    use coral_plan_ir::data::{AffineData, LinearData, VarData, WordData};
    use coral_spec::model::value::WordKindData;
    use coral_plan_ir::ids::BufferIx;

    const DST: u64 = 1;
    const SLOT: u64 = 2;

    fn linear_term(c: i64, terms: Vec<(i64, VarData)>) -> LinearData {
        LinearData {
            constant: c,
            terms,
            stride_terms: vec![],
        }
    }

    fn word(b: u64, kind: WordKindData) -> WordData {
        WordData {
            buffer: BufferIx(b),
            index: linear_term(0, vec![(1, VarData::Dim(0))]),
            kind,
        }
    }

    /// `a[x] - b[x] >= 0` over `x < n`, as the plan builder writes it.
    fn diff(a: u64, b: u64, n: i64, kind: WordKindData) -> AssertData {
        AssertData::AllHold {
            rank: 1,
            bounds: vec![linear_term(n, vec![])],
            guards: vec![],
            conclusion: AffineData {
                linear: linear_term(0, vec![]),
                words: vec![(1, word(a, kind)), (-1, word(b, kind))],
            },
        }
    }

    /// A block of 512 words (2,048 bytes), with no two neighbouring bytes alike.
    fn block() -> Vec<u8> {
        (0..2048u32).map(|i| (i * 7 % 251) as u8).collect()
    }

    fn table(buffer: u64, offset: u64, bytes: &[u8]) -> StagedTable<'_> {
        StagedTable {
            buffer: BufferIx(buffer),
            offset,
            bytes,
        }
    }

    fn proved(f: &AssertData, tables: &[StagedTable]) -> bool {
        staged_equal(f, tables)
    }

    fn check(facts: &[AssertData], tables: &[StagedTable]) -> Result<(), usize> {
        let up = Upload {
            params: &[],
            tables,
            before: &[],
            needs_proof: &[],
            start: Ghost::assume_new(),
            end: Ghost::assume_new(),
            args: Ghost::assume_new(),
        };
        facts_hold(facts, &up, &mut FactScratch::new()).map_err(|e| e.fact)
    }

    #[test]
    fn the_staged_block_and_its_slot_prove_words_equal() {
        let (b, other) = (block(), [9u8; 16]);
        // The upload writes buffer 1 from slot 2, 512 words; another table comes first.
        let tables = [table(5, 0, &other), table(DST, 0, &b), table(SLOT, 0, &b)];
        let facts = words_equal(BufferIx(DST), BufferIx(SLOT), 512);
        assert!(facts.iter().all(|f| proved(f, &tables)));
        assert_eq!(check(&facts, &tables), Ok(()));
        // Fewer words than the block holds.
        assert!(words_equal(BufferIx(DST), BufferIx(SLOT), 3)
            .iter()
            .all(|f| proved(f, &tables)));
    }

    #[test]
    fn one_byte_of_difference_refuses_the_step() {
        let b = block();
        let mut c = b.clone();
        c[2047] ^= 1;
        let tables = [table(DST, 0, &b), table(SLOT, 0, &c)];
        let facts = words_equal(BufferIx(DST), BufferIx(SLOT), 512);
        assert!(facts.iter().all(|f| !proved(f, &tables)));
        // Evaluated instead: the last word differs, so one of the two halves is false there.
        assert!(check(&facts, &tables).is_err());
        // A difference past the fact's words does not matter.
        assert!(words_equal(BufferIx(DST), BufferIx(SLOT), 511)
            .iter()
            .all(|f| proved(f, &tables)));
    }

    #[test]
    fn no_slot_table_at_byte_zero_proves_nothing() {
        let b = block();
        let facts = words_equal(BufferIx(DST), BufferIx(SLOT), 512);
        // The slot is not staged: its words are not known, so the facts are refused.
        let only_dst = [table(DST, 0, &b)];
        assert!(facts.iter().all(|f| !proved(f, &only_dst)));
        assert_eq!(check(&facts, &only_dst), Err(0));
        // The slot's table is not at byte 0.
        let moved = [table(DST, 0, &b), table(SLOT, 64, &b)];
        assert!(facts.iter().all(|f| !proved(f, &moved)));
        // More words than the slot's table holds.
        let short = [table(DST, 0, &b), table(SLOT, 0, &b[..2044])];
        assert!(facts.iter().all(|f| !proved(f, &short)));
    }

    #[test]
    fn only_words_equal_form_is_proved() {
        let b = block();
        let tables = [table(DST, 0, &b), table(SLOT, 0, &b)];
        let i32 = || WordKindData::I32;
        assert!(proved(&diff(DST, SLOT, 512, i32()), &tables));
        // `words_equal` is of 32-bit words only.
        assert!(!proved(&diff(DST, SLOT, 256, WordKindData::I64), &tables));
        // Two word kinds.
        let mut f = diff(DST, SLOT, 512, i32());
        if let AssertData::AllHold { conclusion, .. } = &mut f {
            conclusion.words[1].1.kind = WordKindData::U32;
        }
        assert!(!proved(&f, &tables));
        // The index of the slot's word is one too high.
        let mut f = diff(DST, SLOT, 512, i32());
        if let AssertData::AllHold { conclusion, .. } = &mut f {
            conclusion.words[1].1.index = linear_term(1, vec![(1, VarData::Dim(0))]);
        }
        assert!(!proved(&f, &tables));
        // A guard, or a constant in the conclusion.
        let mut f = diff(DST, SLOT, 512, i32());
        if let AssertData::AllHold { guards, .. } = &mut f {
            guards.push(AffineData {
                linear: linear_term(0, vec![]),
                words: vec![],
            });
        }
        assert!(!proved(&f, &tables));
        let mut f = diff(DST, SLOT, 512, i32());
        if let AssertData::AllHold { conclusion, .. } = &mut f {
            conclusion.linear.constant = 1;
        }
        assert!(!proved(&f, &tables));
        // A negative word count.
        assert!(!proved(&diff(DST, SLOT, -1, i32()), &tables));
    }
}
