//! The plan's index terms, evaluated: at a point, under the record's parameters, reading only the
//! staged words. Every result is the core's own value of the term; `None` means that a sum leaves
//! 64 bits, a variable has no value or a word is not staged. Linear terms are the plan verifier's
//! own evaluator (`args`); this file adds the words, read in place from the staging slot at an
//! offset inside a buffer.
use coral_plan_analysis::args::{linear_ints, mul_add};
use coral_plan_ir::data::{AffineData, LinearData, VarData, WordData};
use coral_spec::model::value::WordKindData;
use coral_plan_ir::ids::BufferIx;
use super::FactCause;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    coral_plan_analysis::args::{ints_den, pt_den},
    coral_plan_ir::data::affines_den,
    coral_spec::execution::memory::{
        Args, Mem, addr_plus, decode_word, eval_affine, eval_linear, guards_defined, guards_hold,
        read_bytes, sum_strides, sum_terms, sum_words, var_val, word_value, word_width, Addr,
        BufferId, DimId, Linear, Point, Var, Word,
    },
};
use coral_plan_ir::data::kind_width;

verus! {

/// The bytes about to be staged for one table: buffer `buffer` from byte `offset` on.
pub struct StagedTable<'a> {
    /// The buffer they go to.
    pub buffer: BufferIx,
    /// The first byte they go to, counted from the buffer's base.
    pub offset: u64,
    /// The bytes.
    pub bytes: &'a [u8],
}

/// The record's integer parameters are `params`, by number.
#[verifier::opaque]
pub open spec fn params_are(params: Seq<i64>, args: Args) -> bool {
    args.ints == ints_den(params)
}

/// Memory `m` holds byte `x` at `a`.
// verus-lint: allow(no-new-open-spec): names one byte of the opaque `table_in`, unfolded with it
pub open spec fn byte_in(m: Mem, a: Addr, x: u8) -> bool {
    m.bytes.contains_key(a) && m.bytes[a] == x
}

/// Memory `m` holds table `t`'s bytes at its place in its buffer.
#[verifier::opaque]
pub open spec fn table_in(m: Mem, args: Args, t: StagedTable) -> bool {
    let b = BufferId(t.buffer.0 as nat);
    &&& args.base.contains_key(b)
    &&& forall|k: int|
        0 <= k < t.bytes@.len() ==> byte_in(
            m,
            addr_plus(args.base[b], t.offset + k),
            #[trigger] t.bytes@[k],
        )
}

/// Memory `m` holds every staged table.
#[verifier::opaque]
pub open spec fn staged_in(m: Mem, args: Args, tables: Seq<StagedTable>) -> bool {
    forall|i: int| 0 <= i < tables.len() ==> table_in(m, args, #[trigger] tables[i])
}

/// **A table is staged once an upload has put its bytes at `at`**, the address of the table's place
/// in its buffer.
pub proof fn lemma_table_in(m: Mem, args: Args, t: StagedTable, at: Addr)
    requires
        args.base.contains_key(BufferId(t.buffer.0 as nat)),
        addr_plus(args.base[BufferId(t.buffer.0 as nat)], t.offset as int) == at,
        forall|k: int|
            0 <= k < t.bytes@.len() ==> byte_in(m, #[trigger] addr_plus(at, k), t.bytes@[k]),
    ensures
        table_in(m, args, t),
{
    reveal(table_in);
    let b = BufferId(t.buffer.0 as nat);
    assert forall|k: int| 0 <= k < t.bytes@.len() implies byte_in(
        m,
        addr_plus(args.base[b], t.offset + k),
        #[trigger] t.bytes@[k],
    ) by {
        assert(addr_plus(args.base[b], t.offset + k) == addr_plus(at, k));
    }
}

/// `q` starts with `p`.
pub(super) open spec fn extends(q: Point, p: Point) -> bool {
    p.len() <= q.len() && forall|k: int| 0 <= k < p.len() ==> q[k] == p[k]
}

/// A linear term's value, under all arguments with the record's parameters (a linear term reads no
/// memory and no base address).
pub(super) fn evaluate_linear(l: &LinearData, params: &[i64], pt: &[i64]) -> (r: Option<i64>)
    ensures
        r matches Some(x) ==> forall|args: Args| #[trigger]
            params_are(params@, args) ==> eval_linear(args, pt_den(pt@), l.den()) == Some(x as int),
{
    let ghost a0 = Args { ints: ints_den(params@), base: IMap::empty() };
    let r = linear_ints(Ghost(a0), params, pt, l);
    proof {
        if let Some(x) = r {
            assert forall|args: Args| #[trigger] params_are(params@, args) implies eval_linear(
                args,
                pt_den(pt@),
                l.den(),
            ) == Some(x as int) by {
                reveal(params_are);
                lemma_linear_ints(args, a0, pt_den(pt@), l.den());
            }
        }
    }
    r
}

/// The terms of a linear term read only the arguments' parameters.
proof fn lemma_terms_ints(a1: Args, a2: Args, q: Point, ts: Seq<(int, Var)>, n: nat)
    requires
        a1.ints == a2.ints,
    ensures
        sum_terms(a1, q, ts, n) == sum_terms(a2, q, ts, n),
    decreases n,
{
    if n > 0 {
        lemma_terms_ints(a1, a2, q, ts, (n - 1) as nat);
        assert(var_val(a1, q, ts[n - 1].1) == var_val(a2, q, ts[n - 1].1));
    }
}

/// The stride terms read only the arguments' parameters.
proof fn lemma_strides_ints(
    a1: Args,
    a2: Args,
    q: Point,
    ss: Seq<(coral_spec::execution::memory::DimId, coral_spec::execution::memory::ParamId)>,
    n: nat,
)
    requires
        a1.ints == a2.ints,
    ensures
        sum_strides(a1, q, ss, n) == sum_strides(a2, q, ss, n),
    decreases n,
{
    if n > 0 {
        lemma_strides_ints(a1, a2, q, ss, (n - 1) as nat);
        assert(var_val(a1, q, Var::Param(ss[n - 1].1)) == var_val(a2, q, Var::Param(ss[n - 1].1)));
    }
}

/// A linear term reads only the arguments' parameters.
pub(super) proof fn lemma_linear_ints(a1: Args, a2: Args, q: Point, l: Linear)
    requires
        a1.ints == a2.ints,
    ensures
        eval_linear(a1, q, l) == eval_linear(a2, q, l),
{
    lemma_terms_ints(a1, a2, q, l.terms, l.terms.len());
    lemma_strides_ints(a1, a2, q, l.stride_terms, l.stride_terms.len());
}

/// The staged table that holds bytes `at .. at + width` of buffer `b`.
pub(super) fn table_of(tables: &[StagedTable], b: BufferIx, at: u64, width: u64) -> (r: Option<
    usize,
>)
    ensures
        r matches Some(t) ==> t < tables@.len() && tables@[t as int].buffer == b
            && tables@[t as int].offset <= at && at + width <= tables@[t as int].offset
            + tables@[t as int].bytes@.len(),
{
    let mut i: usize = 0;
    while i < tables.len()
        invariant
            i <= tables.len(),
        decreases tables.len() - i,
    {
        let t = &tables[i];
        if t.buffer.0 == b.0 && t.offset <= at {
            let from = at - t.offset;
            let len = t.bytes.len() as u64;
            if from <= len && width <= len - from {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

/// Four staged bytes as a number.
#[inline]
fn read_le_u32(s: &[u8], at: usize) -> (r: u64)
    requires
        at + 4 <= s.len(),
    ensures
        r as int == coral_spec::execution::memory::le_u32(s@.subrange(at as int, at + 4)),
        r < 0x1_0000_0000,
{
    // One bounds check for all four bytes.
    let b = vstd::slice::slice_subrange(s, at, at + 4);
    b[0] as u64 + 256 * (b[1] as u64) + 65536 * (b[2] as u64) + 16777216 * (b[3] as u64)
}

/// [`decode_word_bytes`] for the kinds of four bytes, which are always a number.
#[inline(always)]
pub(super) fn decode_four_bytes(k: WordKindData, s: &[u8], at: usize) -> (r: i64)
    requires
        word_width(k.den()) == 4,
        at + 4 <= s.len(),
    ensures
        r as int == decode_word(k.den(), s@.subrange(at as int, at + 4)) && -0x1_0000_0000 < r
            < 0x1_0000_0000,
{
    let v = read_le_u32(s, at) as i64;
    if let WordKindData::I32 = k {
        if v >= 0x8000_0000 {
            return v - 0x1_0000_0000;
        }
    }
    v
}

/// [`decode_word_bytes`] for the kinds of eight bytes.
fn decode_eight_bytes(k: WordKindData, s: &[u8], at: usize) -> (r: Option<i64>)
    requires
        k is U64 || k is I64,
        at + 8 <= s.len(),
    ensures
        r matches Some(x) ==> x as int == decode_word(k.den(), s@.subrange(at as int, at + 8)),
{
    hide(coral_spec::execution::memory::le_u32);
    let (lo, hi) = (read_le_u32(s, at), read_le_u32(s, at + 4));
    proof {
        let b = s@.subrange(at as int, at + 8);
        assert(b.subrange(0, 4) =~= s@.subrange(at as int, at + 4));
        assert(b.subrange(4, 8) =~= s@.subrange(at + 4, at + 8));
    }
    if hi < 0x8000_0000 {
        Some((lo + 0x1_0000_0000 * hi) as i64)
    } else if let WordKindData::I64 = k {
        Some((lo as i64) + 0x1_0000_0000 * (hi as i64 - 0x1_0000_0000))
    } else {
        None
    }
}

/// The word of kind `k` at byte `at`; `None` for an unsigned word past 63 bits.
pub(super) fn decode_word_bytes(k: WordKindData, s: &[u8], at: usize) -> (r: Option<i64>)
    requires
        at + word_width(k.den()) <= s.len(),
    ensures
        r matches Some(x) ==> x as int == decode_word(
            k.den(),
            s@.subrange(at as int, at + word_width(k.den())),
        ),
{
    match k {
        WordKindData::U8 => Some(s[at] as i64),
        WordKindData::U32 => Some(read_le_u32(s, at) as i64),
        WordKindData::I32 => {
            let v = read_le_u32(s, at) as i64;
            Some(
                if v >= 0x8000_0000 {
                    v - 0x1_0000_0000
                } else {
                    v
                },
            )
        },
        WordKindData::U64 | WordKindData::I64 => decode_eight_bytes(k, s, at),
    }
}

/// Where word `i` of buffer `b` lies: the table that holds it, and its first byte there.
fn place_of(b: BufferIx, kind: WordKindData, i: i64, tables: &[StagedTable]) -> (r: Option<
    (usize, usize),
>)
    ensures
        r matches Some((t, from)) ==> t < tables@.len() && tables@[t as int].buffer == b && from
            + word_width(kind.den()) <= tables@[t as int].bytes@.len() && tables@[t as int].offset
            + from == word_width(kind.den()) * i,
{
    let width = kind_width(&kind);
    if i < 0 {
        return None;
    }
    if i > WORD_INDEX_CAP {
        return None;
    }
    assert(0 <= width * i <= 8 * WORD_INDEX_CAP) by {
        assert(width == 1 || width == 4 || width == 8);
    }
    let pos = i as u64 * width;
    let t = table_of(tables, b, pos, width)?;
    let from = pos - tables[t].offset;
    if from > tables[t].bytes.len() as u64 {
        return None;
    }
    Some((t, from as usize))
}

/// A value, or `NoValue` if there is none.
pub(super) fn valued(x: Option<i64>) -> (r: Result<i64, FactCause>)
    ensures
        r matches Ok(v) ==> x == Some(v),
{
    match x {
        Some(v) => Ok(v),
        None => Err(FactCause::NoValue),
    }
}

/// Word `i` of buffer `b`, from the staged bytes; `None` when it is not staged or has no 64-bit
/// value. It is the word of every memory that has those bytes: the check runs before anyone can
/// name the memory a record starts in.
pub fn staged_word(b: BufferIx, kind: WordKindData, i: i64, tables: &[StagedTable]) -> (r: Option<
    i64,
>)
    ensures
        r matches Some(x) ==> forall|m: Mem, args: Args| #[trigger]
            staged_in(m, args, tables@) ==> super::page_words::buffer_word(
                m,
                args,
                b,
                kind,
                i as int,
            ) == Some(x as int),
{
    let (t, from) = place_of(b, kind, i, tables)?;
    let x = decode_word_bytes(kind, tables[t].bytes, from)?;
    proof {
        let at = word_width(kind.den()) * i;
        assert forall|m: Mem, args: Args| #[trigger]
            staged_in(m, args, tables@) implies super::page_words::buffer_word(
            m,
            args,
            b,
            kind,
            i as int,
        ) == Some(x as int) by {
            lemma_read(m, args, tables@, t as int, at, word_width(kind.den()));
            super::page_words::lemma_word_of_bytes(m, args, b, kind, i as int);
        }
    }
    Some(x)
}

/// An index word's value, from the staged bytes. `NotProved`: the upload does not stage this word,
/// so only a proof can speak of it.
fn evaluate_index_word(w: &WordData, params: &[i64], pt: &[i64], tables: &[StagedTable]) -> (r:
    Result<i64, FactCause>)
    ensures
        r matches Ok(x) ==> forall|m: Mem, args: Args| #[trigger]
            staged_in(m, args, tables@) && params_are(params@, args) ==> word_value(
                m,
                args,
                pt_den(pt@),
                w.den(),
            ) == Some(x as int),
{
    let i = match evaluate_linear(&w.index, params, pt) {
        Some(i) => i,
        None => return Err(FactCause::NoValue),
    };
    let (t, from) = match place_of(w.buffer, w.kind, i, tables) {
        Some(p) => p,
        None => return Err(FactCause::NotProved),
    };
    let x = valued(decode_word_bytes(w.kind, tables[t].bytes, from))?;
    proof {
        assert forall|m: Mem, args: Args| #[trigger]
            staged_in(m, args, tables@) && params_are(params@, args) implies word_value(
            m,
            args,
            pt_den(pt@),
            w.den(),
        ) == Some(x as int) by {
            lemma_word_value(m, args, tables@, t as int, pt_den(pt@), *w, i as int);
        }
    }
    Ok(x)
}

/// A word inside a staged table has the value of the table's bytes.
pub(super) proof fn lemma_word_value(
    m: Mem,
    args: Args,
    tables: Seq<StagedTable>,
    t: int,
    q: Point,
    w: WordData,
    i: int,
)
    requires
        staged_in(m, args, tables),
        0 <= t < tables.len(),
        tables[t].buffer == w.buffer,
        eval_linear(args, q, w.index.den()) == Some(i),
        tables[t].offset <= word_width(w.kind.den()) * i,
        word_width(w.kind.den()) * i + word_width(w.kind.den()) <= tables[t].offset
            + tables[t].bytes@.len(),
    ensures
        ({
            let from = word_width(w.kind.den()) * i - tables[t].offset;
            word_value(m, args, q, w.den()) == Some(
                decode_word(
                    w.kind.den(),
                    tables[t].bytes@.subrange(from, from + word_width(w.kind.den())),
                ),
            )
        }),
{
    lemma_read(m, args, tables, t, word_width(w.kind.den()) * i, word_width(w.kind.den()));
}

/// A word index past this is in no buffer.
const WORD_INDEX_CAP: i64 = 0x0100_0000_0000_0000;

/// Reading bytes `at .. at + width` of a buffer gives the bytes of the staged table that holds
/// them.
pub(super) proof fn lemma_read(
    m: Mem,
    args: Args,
    tables: Seq<StagedTable>,
    t: int,
    at: int,
    width: nat,
)
    requires
        staged_in(m, args, tables),
        0 <= t < tables.len(),
        tables[t].offset <= at,
        at + width <= tables[t].offset + tables[t].bytes@.len(),
    ensures
        args.base.contains_key(BufferId(tables[t].buffer.0 as nat)),
        read_bytes(m, addr_plus(args.base[BufferId(tables[t].buffer.0 as nat)], at), width) == Some(
            tables[t].bytes@.subrange(at - tables[t].offset, at - tables[t].offset + width),
        ),
{
    reveal(staged_in);
    reveal(table_in);
    let base = args.base[BufferId(tables[t].buffer.0 as nat)];
    let s = tables[t].bytes@;
    let from = at - tables[t].offset;
    assert(table_in(m, args, tables[t]));
    assert forall|k: int| 0 <= k < width implies #[trigger] m.bytes.contains_key(
        addr_plus(addr_plus(base, at), k),
    ) && m.bytes[addr_plus(addr_plus(base, at), k)] == s[from + k] by {
        let j = from + k;
        assert(0 <= j < s.len());
        let x = s[j];
        assert(addr_plus(addr_plus(base, at), k) == addr_plus(base, tables[t].offset + j));
    }
    assert(Seq::new(width, |k: int| m.bytes[addr_plus(addr_plus(base, at), k)]) =~= s.subrange(
        from,
        from + width,
    ));
}

/// The sum of an affine term's words, extended by one word.
pub(super) proof fn lemma_words(m: Mem, args: Args, q: Point, a: AffineData, i: nat)
    ensures
        sum_words(m, args, q, a.den().words, 0) == Some(0int),
        a.den().words.len() == a.words@.len(),
        i < a.words@.len() ==> match (
            sum_words(m, args, q, a.den().words, i),
            word_value(m, args, q, a.words@[i as int].1.den()),
        ) {
            (Some(s), Some(x)) => sum_words(m, args, q, a.den().words, i + 1) == Some(
                s + a.words@[i as int].0 * x,
            ),
            _ => true,
        },
{
    if i < a.words@.len() {
        assert(a.den().words[i as int] == (
            a.words@[i as int].0 as int,
            a.words@[i as int].1.den(),
        ));
    }
}

/// `sum` is `base` plus the first `i` loaded words of `a`.
#[verifier::opaque]
spec fn summed(m: Mem, args: Args, q: Point, a: AffineData, i: nat, base: int, sum: int) -> bool {
    sum_words(m, args, q, a.den().words, i) == Some(sum - base)
}

/// Adds word `i` of an affine term.
fn add_affine_word(
    a: &AffineData,
    i: usize,
    at: (Ghost<int>, i64),
    params: &[i64],
    pt: &[i64],
    tables: &[StagedTable],
) -> (r: Result<i64, FactCause>)
    requires
        i < a.words@.len(),
        forall|m: Mem, args: Args| #[trigger]
            staged_in(m, args, tables@) && params_are(params@, args) ==> summed(
                m,
                args,
                pt_den(pt@),
                *a,
                i as nat,
                at.0@,
                at.1 as int,
            ),
    ensures
        r matches Ok(x) ==> forall|m: Mem, args: Args| #[trigger]
            staged_in(m, args, tables@) && params_are(params@, args) ==> summed(
                m,
                args,
                pt_den(pt@),
                *a,
                i as nat + 1,
                at.0@,
                x as int,
            ),
{
    let x = evaluate_index_word(&a.words[i].1, params, pt, tables)?;
    let y = valued(mul_add(at.1, a.words[i].0, x))?;
    proof {
        assert forall|m: Mem, args: Args| #[trigger]
            staged_in(m, args, tables@) && params_are(params@, args) implies summed(
            m,
            args,
            pt_den(pt@),
            *a,
            i as nat + 1,
            at.0@,
            y as int,
        ) by {
            reveal(summed);
            lemma_words(m, args, pt_den(pt@), *a, i as nat);
        }
    }
    Ok(y)
}

/// The sum of a base and an affine term's words.
fn add_affine_words(
    a: &AffineData,
    base: i64,
    params: &[i64],
    pt: &[i64],
    tables: &[StagedTable],
) -> (r: Result<i64, FactCause>)
    ensures
        r matches Ok(x) ==> forall|m: Mem, args: Args| #[trigger]
            staged_in(m, args, tables@) && params_are(params@, args) ==> summed(
                m,
                args,
                pt_den(pt@),
                *a,
                a.words@.len(),
                base as int,
                x as int,
            ),
{
    let mut sum: i64 = base;
    assert forall|m: Mem, args: Args| #[trigger]
        staged_in(m, args, tables@) && params_are(params@, args) implies summed(
        m,
        args,
        pt_den(pt@),
        *a,
        0,
        base as int,
        sum as int,
    ) by {
        reveal(summed);
        lemma_words(m, args, pt_den(pt@), *a, 0);
    }
    let mut i: usize = 0;
    while i < a.words.len()
        invariant
            i <= a.words.len(),
            forall|m: Mem, args: Args| #[trigger]
                staged_in(m, args, tables@) && params_are(params@, args) ==> summed(
                    m,
                    args,
                    pt_den(pt@),
                    *a,
                    i as nat,
                    base as int,
                    sum as int,
                ),
        decreases a.words.len() - i,
    {
        sum = add_affine_word(a, i, (Ghost(base as int), sum), params, pt, tables)?;
        i += 1;
    }
    Ok(sum)
}

/// An affine term's value.
pub(super) fn evaluate_affine(
    a: &AffineData,
    params: &[i64],
    pt: &[i64],
    tables: &[StagedTable],
) -> (r: Result<i64, FactCause>)
    ensures
        r matches Ok(x) ==> forall|m: Mem, args: Args| #[trigger]
            staged_in(m, args, tables@) && params_are(params@, args) ==> eval_affine(
                m,
                args,
                pt_den(pt@),
                a.den(),
            ) == Some(x as int),
{
    let base = valued(evaluate_linear(&a.linear, params, pt))?;
    let x = add_affine_words(a, base, params, pt, tables)?;
    proof {
        assert forall|m: Mem, args: Args| #[trigger]
            staged_in(m, args, tables@) && params_are(params@, args) implies eval_affine(
            m,
            args,
            pt_den(pt@),
            a.den(),
        ) == Some(x as int) by {
            reveal(summed);
        }
    }
    Ok(x)
}

/// Whether every guard holds, if each has a value.
pub(super) fn evaluate_guards(
    gs: &[AffineData],
    params: &[i64],
    pt: &[i64],
    tables: &[StagedTable],
) -> (r: Result<bool, FactCause>)
    ensures
        r matches Ok(b) ==> forall|m: Mem, args: Args| #[trigger]
            staged_in(m, args, tables@) && params_are(params@, args) ==> guards_defined(
                m,
                args,
                pt_den(pt@),
                affines_den(gs@),
            ) && (guards_hold(m, args, pt_den(pt@), affines_den(gs@)) == b),
{
    let ghost d = affines_den(gs@);
    let ghost q = pt_den(pt@);
    let ghost mut vals: Seq<int> = Seq::empty();
    let ghost mut neg: int = 0;
    let mut all = true;
    let mut i: usize = 0;
    while i < gs.len()
        invariant
            i <= gs.len(),
            d == affines_den(gs@),
            q == pt_den(pt@),
            vals.len() == i,
            all ==> forall|k: int| 0 <= k < i ==> #[trigger] vals[k] >= 0,
            !all ==> 0 <= neg < i && vals[neg] < 0,
            forall|m: Mem, args: Args| #[trigger]
                staged_in(m, args, tables@) && params_are(params@, args) ==> forall|k: int|
                    0 <= k < i ==> #[trigger] eval_affine(m, args, q, d[k]) == Some(vals[k]),
        decreases gs.len() - i,
    {
        assert(d[i as int] == gs@[i as int].den());
        let x = evaluate_affine(&gs[i], params, pt, tables)?;
        let ghost v0 = vals;
        proof {
            vals = vals.push(x as int);
            assert forall|m: Mem, args: Args| #[trigger]
                staged_in(m, args, tables@) && params_are(params@, args) implies forall|k: int|
                0 <= k < i + 1 ==> #[trigger] eval_affine(m, args, q, d[k]) == Some(vals[k]) by {
                assert forall|k: int| 0 <= k < i + 1 implies #[trigger] eval_affine(
                    m,
                    args,
                    q,
                    d[k],
                ) == Some(vals[k]) by {
                    if k < i {
                        assert(vals[k] == v0[k]);
                    }
                }
            }
        }
        if x < 0 {
            if all {
                proof {
                    neg = i as int;
                }
            }
            all = false;
        }
        proof {
            if all {
                assert forall|k: int| 0 <= k < i + 1 implies #[trigger] vals[k] >= 0 by {
                    if k < i {
                        assert(vals[k] == v0[k]);
                    }
                }
            } else {
                assert(vals[neg] < 0) by {
                    if neg < i {
                        assert(vals[neg] == v0[neg]);
                    }
                }
            }
        }
        i += 1;
    }
    proof {
        assert forall|m: Mem, args: Args| #[trigger]
            staged_in(m, args, tables@) && params_are(params@, args) implies guards_defined(
            m,
            args,
            q,
            d,
        ) && (guards_hold(m, args, q, d) == all) by {
            assert(d.len() == gs@.len());
            assert(forall|k: int|
                0 <= k < d.len() ==> #[trigger] eval_affine(m, args, q, d[k]) == Some(vals[k]));
            if all {
                assert forall|k: int| 0 <= k < d.len() implies match #[trigger] eval_affine(
                    m,
                    args,
                    q,
                    d[k],
                ) {
                    Some(g) => g >= 0,
                    None => false,
                } by {
                    assert(vals[k] >= 0);
                }
            } else {
                assert(eval_affine(m, args, q, d[neg]) == Some(vals[neg]));
            }
        }
    }
    Ok(all)
}

// ---------------------------------------------------------------- A guard along the last
// coordinate
/// How much the first `n` terms grow when coordinate `k` grows by one. No other variable depends on
/// it.
spec fn growth(ts: Seq<(int, Var)>, k: int, n: nat) -> int
    decreases n,
{
    if n == 0 {
        0
    } else {
        growth(ts, k, (n - 1) as nat) + if ts[n - 1].1 == Var::Dim(DimId(k as nat)) {
            ts[n - 1].0
        } else {
            0
        }
    }
}

/// `growth` of a term's linear part in coordinate `k`.
fn compute_growth(l: &LinearData, k: usize) -> (r: Option<i64>)
    ensures
        r matches Some(c) ==> c == growth(l.den().terms, k as int, l.den().terms.len())
            && l.den().stride_terms.len() == 0,
{
    if !l.stride_terms.is_empty() {
        return None;
    }
    let mut c: i64 = 0;
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len() == l.den().terms.len(),
            c == growth(l.den().terms, k as int, i as nat),
        decreases l.terms@.len() - i,
    {
        assert(l.den().terms[i as int] == (
            l.terms@[i as int].0 as int,
            l.terms@[i as int].1.den(),
        ));
        if let VarData::Dim(d) = &l.terms[i].1 {
            if *d == k as u64 {
                c = c.checked_add(l.terms[i].0)?;
            }
        }
        i += 1;
    }
    Some(c)
}

/// Terms that have a value where the last coordinate is 0 have one at every other value of it, and
/// the value grows by `growth` per step.
proof fn lemma_terms_last(args: Args, p: Point, v: int, ts: Seq<(int, Var)>, n: nat)
    requires
        0 < p.len(),
        n <= ts.len(),
        sum_terms(args, p.push(0), ts, n) is Some,
    ensures
        sum_terms(args, p.push(v), ts, n) == Some(
            sum_terms(args, p.push(0), ts, n)->Some_0 + growth(ts, p.len() as int, n) * v,
        ),
    decreases n,
{
    if n > 0 {
        lemma_terms_last(args, p, v, ts, (n - 1) as nat);
        let (c, x) = ts[n - 1];
        let (g, all) = (growth(ts, p.len() as int, (n - 1) as nat), growth(ts, p.len() as int, n));
        assert(p.push(v)[0] == p[0] && p.push(0)[0] == p[0]);
        if x == Var::Dim(DimId(p.len())) {
            assert(all == g + c);
            vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(v, g, c);
            vstd::arithmetic::mul::lemma_mul_basics(c);
            assert(var_val(args, p.push(v), x) == Some(v) && var_val(args, p.push(0), x) == Some(
                0int,
            ));
        } else {
            assert(all == g);
            assert(var_val(args, p.push(v), x) == var_val(args, p.push(0), x));
        }
    } else {
        vstd::arithmetic::mul::lemma_mul_basics(v);
    }
}

/// A guard at a point with one coordinate more: `at` is how much its linear part grows with that
/// coordinate, the linear part's value where it is 0, and that value with the words of the start
/// added.
proof fn lemma_along_last(m: Mem, args: Args, p: Point, v: int, g: AffineData, at: (int, int, int))
    requires
        0 < p.len() && g.linear.den().stride_terms.len() == 0 && at.0 == growth(
            g.linear.den().terms,
            p.len() as int,
            g.linear.den().terms.len(),
        ),
        eval_linear(args, p.push(0), g.linear.den()) == Some(at.1),
        summed(m, args, p, g, g.words@.len(), at.1, at.2),
    ensures
        eval_affine(m, args, p.push(v), g.den()) == Some(at.2 + at.0 * v),
{
    reveal(summed);
    let l = g.linear.den();
    lemma_terms_last(args, p, v, l.terms, l.terms.len());
    lemma_words_prefix(m, args, p, p.push(v), g.den().words, g.den().words.len());
    assert(g.den().words.len() == g.words@.len());
}

/// **Guard `g` at every point that starts with `pt` and has one coordinate more**: its value where
/// that coordinate is 0, and how much it grows with it. `None`: a word of the guard reads that
/// coordinate, or a number leaves 64 bits.
pub(super) fn along_last(
    g: &AffineData,
    params: &[i64],
    pt: &mut Vec<i64>,
    tables: &[StagedTable],
) -> (r: Option<(i64, i64)>)
    requires
        0 < old(pt)@.len(),
    ensures
        final(pt)@ == old(pt)@,
        r matches Some(x) ==> forall|m: Mem, args: Args, v: int| #[trigger]
            staged_in(m, args, tables@) && params_are(params@, args) ==> #[trigger] eval_affine(
                m,
                args,
                pt_den(old(pt)@).push(v),
                g.den(),
            ) == Some(x.0 + x.1 * v),
{
    let ghost p = pt_den(pt@);
    let c = compute_growth(&g.linear, pt.len())?;
    pt.push(0);
    let base = evaluate_linear(&g.linear, params, pt.as_slice());
    let _ = pt.pop();
    assert(pt@ =~= old(pt)@);
    assert(pt_den(pt@.push(0)) =~= p.push(0));
    let base = base?;
    match add_affine_words(g, base, params, pt.as_slice(), tables) {
        Ok(x) => {
            proof {
                assert forall|m: Mem, args: Args, v: int| #[trigger]
                    staged_in(m, args, tables@) && params_are(
                        params@,
                        args,
                    ) implies #[trigger] eval_affine(m, args, p.push(v), g.den()) == Some(
                    x + c * v,
                ) by {
                    assert(eval_linear(args, p.push(0), g.linear.den()) == Some(base as int));
                    lemma_along_last(m, args, p, v, *g, (c as int, base as int, x as int));
                }
            }
            Some((x, c))
        },
        Err(_) => None,
    }
}

/// **Word `w` is staged at every point that starts with `pt` and has one coordinate more, from 0 up
/// to but not including `b`**, whatever it is there. The words that it reads there follow each
/// other in one table, or are one word.
fn is_staged_along(
    w: &WordData,
    params: &[i64],
    pt: &mut Vec<i64>,
    tables: &[StagedTable],
    b: i64,
) -> (ok: bool)
    requires
        0 < old(pt)@.len() && 0 < b,
    ensures
        final(pt)@ == old(pt)@,
        ok ==> forall|m: Mem, args: Args, v: int| #[trigger]
            staged_in(m, args, tables@) && params_are(params@, args) && 0 <= v < b
                ==> #[trigger] word_value(m, args, pt_den(old(pt)@).push(v), w.den()) is Some,
{
    let ghost p = pt_den(pt@);
    let Some(c) = compute_growth(&w.index, pt.len()) else {
        return false;
    };
    pt.push(0);
    let first = evaluate_linear(&w.index, params, pt.as_slice());
    let _ = pt.pop();
    assert(pt@ =~= old(pt)@);
    assert(pt_den(pt@.push(0)) =~= p.push(0));
    let Some(i) = first else {
        return false;
    };
    if (c != 0 && c != 1) || i < 0 {
        return false;
    }
    if i > WORD_INDEX_CAP || b > WORD_INDEX_CAP {
        return false;
    }
    let width = kind_width(&w.kind);
    let many = if c == 0 {
        1
    } else {
        b as u64
    };
    assert(width == 1 || width == 4 || width == 8);
    let Some(t) = table_of(tables, w.buffer, i as u64 * width, many * width) else {
        return false;
    };
    proof {
        assert forall|m: Mem, args: Args, v: int| #[trigger]
            staged_in(m, args, tables@) && params_are(params@, args) && 0 <= v
                < b implies #[trigger] word_value(m, args, p.push(v), w.den()) is Some by {
            let l = w.index.den();
            assert(eval_linear(args, p.push(0), l) == Some(i as int));
            lemma_terms_last(args, p, v, l.terms, l.terms.len());
            assert(eval_linear(args, p.push(v), l) == Some(i + c * v));
            assert(0 <= c * v <= many - 1) by {
                vstd::arithmetic::mul::lemma_mul_basics(v);
            }
            assert(width * i <= width * (i + c * v) && width * (i + c * v) + width <= i * width
                + many * width) by {
                let (w, at) = (width as int, i + c * v);
                lemma_mul_inequality(i as int, at, w);
                lemma_mul_inequality(at + 1, i + many, w);
                lemma_mul_is_distributive_add_other_way(w, at, 1);
                lemma_mul_is_distributive_add_other_way(w, i as int, many as int);
                lemma_mul_is_commutative(w, i as int);
                lemma_mul_is_commutative(w, at);
            }
            lemma_word_value(m, args, tables@, t as int, p.push(v), *w, i + c * v);
        }
    }
    true
}

/// **Guard `g` has a value at every such point.** Its words may read the last coordinate.
pub(super) fn is_valued_along(
    g: &AffineData,
    params: &[i64],
    pt: &mut Vec<i64>,
    tables: &[StagedTable],
    b: i64,
) -> (ok: bool)
    requires
        0 < old(pt)@.len() && 0 < b,
    ensures
        final(pt)@ == old(pt)@,
        ok ==> forall|m: Mem, args: Args, v: int| #[trigger]
            staged_in(m, args, tables@) && params_are(params@, args) && 0 <= v < b
                ==> #[trigger] eval_affine(m, args, pt_den(old(pt)@).push(v), g.den()) is Some,
{
    let ghost p = pt_den(pt@);
    if compute_growth(&g.linear, pt.len()).is_none() {
        return false;
    }
    pt.push(0);
    let first = evaluate_linear(&g.linear, params, pt.as_slice());
    let _ = pt.pop();
    assert(pt@ =~= old(pt)@);
    assert(pt_den(pt@.push(0)) =~= p.push(0));
    if first.is_none() {
        return false;
    }
    let mut j: usize = 0;
    while j < g.words.len()
        invariant
            j <= g.words@.len() && 0 < pt@.len() && 0 < b,
            pt@ == old(pt)@ && p == pt_den(pt@),
            forall|m: Mem, args: Args, v: int| #[trigger]
                staged_in(m, args, tables@) && params_are(params@, args) && 0 <= v < b
                    ==> #[trigger] sum_words(m, args, p.push(v), g.den().words, j as nat) is Some,
        decreases g.words@.len() - j,
    {
        if !is_staged_along(&g.words[j].1, params, pt, tables, b) {
            return false;
        }
        proof {
            assert forall|m: Mem, args: Args, v: int| #[trigger]
                staged_in(m, args, tables@) && params_are(params@, args) && 0 <= v
                    < b implies #[trigger] sum_words(
                m,
                args,
                p.push(v),
                g.den().words,
                j as nat + 1,
            ) is Some by {
                assert(word_value(m, args, p.push(v), g.words@[j as int].1.den()) is Some);
                assert(sum_words(m, args, p.push(v), g.den().words, j as nat) is Some);
                lemma_words(m, args, p.push(v), *g, j as nat);
            }
        }
        j += 1;
    }
    proof {
        assert forall|m: Mem, args: Args, v: int| #[trigger]
            staged_in(m, args, tables@) && params_are(params@, args) && 0 <= v
                < b implies #[trigger] eval_affine(m, args, p.push(v), g.den()) is Some by {
            let l = g.linear.den();
            assert(eval_linear(args, p.push(0), l) is Some);
            lemma_terms_last(args, p, v, l.terms, l.terms.len());
            assert(sum_words(m, args, p.push(v), g.den().words, g.words@.len()) is Some);
            lemma_words(m, args, p.push(v), *g, 0);
        }
    }
    true
}

/// Words that have a value at the start of a point have the same at the point.
pub(super) proof fn lemma_words_prefix(
    m: Mem,
    args: Args,
    p: Point,
    q: Point,
    ws: Seq<(int, Word)>,
    n: nat,
)
    requires
        extends(q, p),
        n <= ws.len(),
        sum_words(m, args, p, ws, n) is Some,
    ensures
        sum_words(m, args, q, ws, n) == sum_words(m, args, p, ws, n),
    decreases n,
{
    if n > 0 {
        lemma_words_prefix(m, args, p, q, ws, (n - 1) as nat);
        let w = ws[n - 1].1;
        assert(word_value(m, args, p, w) is Some);
        lemma_linear_prefix(args, p, q, w.index);
    }
}

/// A linear term that has a value at the start of a point has the same value at the point.
pub(super) proof fn lemma_linear_prefix(args: Args, p: Point, q: Point, l: Linear)
    requires
        extends(q, p),
        eval_linear(args, p, l) is Some,
    ensures
        eval_linear(args, q, l) == eval_linear(args, p, l),
{
    lemma_terms_prefix(args, p, q, l, l.terms.len());
    lemma_strides_prefix(args, p, q, l, l.stride_terms.len());
}

/// A variable that has a value at the start of a point has the same value at the point.
proof fn lemma_var_prefix(args: Args, p: Point, q: Point, v: Var)
    requires
        extends(q, p),
        var_val(args, p, v) is Some,
    ensures
        var_val(args, q, v) == var_val(args, p, v),
{
}

proof fn lemma_terms_prefix(args: Args, p: Point, q: Point, l: Linear, n: nat)
    requires
        extends(q, p),
        sum_terms(args, p, l.terms, n) is Some,
    ensures
        sum_terms(args, q, l.terms, n) == sum_terms(args, p, l.terms, n),
    decreases n,
{
    if n > 0 {
        lemma_terms_prefix(args, p, q, l, (n - 1) as nat);
        lemma_var_prefix(args, p, q, l.terms[n - 1].1);
    }
}

proof fn lemma_strides_prefix(args: Args, p: Point, q: Point, l: Linear, n: nat)
    requires
        extends(q, p),
        sum_strides(args, p, l.stride_terms, n) is Some,
    ensures
        sum_strides(args, q, l.stride_terms, n) == sum_strides(args, p, l.stride_terms, n),
    decreases n,
{
    if n > 0 {
        lemma_strides_prefix(args, p, q, l, (n - 1) as nat);
        lemma_var_prefix(args, p, q, Var::Dim(l.stride_terms[n - 1].0));
        lemma_var_prefix(args, p, q, Var::Param(l.stride_terms[n - 1].1));
    }
}

} // verus!
