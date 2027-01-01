//! **What a copy from a device to a host may say of the words it brings** (`copies_words_to_host`):
//! that one word of the host is the word of the device at the same place, one word a fact, and only
//! of a word of which a fact before the copy says that it is there. Then the facts after the copy
//! follow from the bytes it moves (`lemma_arrives`): the copy promises nothing that the vendors'
//! copy call does not give.
//!
//! The fact before is the point. A fact after the copy that compares two words also says that both
//! are there, and a copy leaves a word that nobody wrote unwritten. So of the words of a step, some
//! of which have no live row, a copy says nothing; of a count, which the unit that counts leaves
//! with "it is at least 0", it says that it arrives.
#![allow(
    clippy::len_zero,
    reason = "Verus specifies Vec::len, which the proofs read"
)]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use super::*;
use coral_plan_ir::ids::BufferIx;
use coral_plan_analysis::span::*;
use coral_plan_analysis::bytes_apart::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::*;
#[cfg(verus_keep_ghost)]
use {
    super::meets::{
        form_names,
        run::{block_at, lemma_form_bits, lemma_move_ids, lemma_no_shift},
        same_byte, CopyMove,
    },
    coral_math::index::lemma_signed,
    coral_plan_analysis::room::at_box,
};
use coral_graph_ir::steps::count;
use coral_spec::model::value::WordKindData;

pub mod host_facts;

verus! {

/// Word `x` is a signed 32-bit word at a place that is one number.
pub closed spec fn fixed_word(x: WordData) -> bool {
    x.kind is I32 && x.index.terms@.len() == 0 && x.index.stride_terms@.len() == 0
}

/// Fact `a` is of no coordinate and under no guard, and says that a sum of `n` words is at least 0.
pub closed spec fn flat_fact(a: AssertData, n: int) -> bool {
    a matches AssertData::AllHold { rank, bounds, guards, conclusion } && rank == 0 && bounds@.len()
        == 0 && guards@.len() == 0 && conclusion.linear.constant == 0
        && conclusion.linear.terms@.len() == 0 && conclusion.linear.stride_terms@.len() == 0
        && conclusion.words@.len() == n
}

/// Fact `a` says that word `at` of buffer `b` is there: it is at least 0.
pub closed spec fn word_is_known(a: AssertData, b: BufferIx, at: i64) -> bool {
    let w = a->AllHold_conclusion.words@[0];
    flat_fact(a, 1) && w.0 == 1 && fixed_word(w.1) && w.1.buffer.0 == b.0 && w.1.index.constant
        == at
}

/// **Fact `a` after the copy says that one word arrives**: a word of the buffer written is at least
/// the word at the same place of the buffer read, or the other way round. The write lies at the
/// read's offset, so the same place is the moved word; the word lies in the bytes that the copy
/// moves at every argument in `f`'s ranges; and a fact before the copy says that the word read is
/// there.
pub closed spec fn arrives(f: FrameData, k: ContractData, a: AssertData) -> bool {
    let e = k.events@[0];
    let (r, w) = (e.reads@[0], e.writes@[0]);
    let (x, y) = (a->AllHold_conclusion.words@[0], a->AllHold_conclusion.words@[1]);
    &&& flat_fact(a, 2) && x.0 == 1 && y.0 == -1 && fixed_word(x.1) && fixed_word(y.1)
        && x.1.index.constant == y.1.index.constant
    &&& x.1.buffer.0 == w.cells@[0].buffer.0 && y.1.buffer.0 == r.cells@[0].buffer.0 || x.1.buffer.0
        == r.cells@[0].buffer.0 && y.1.buffer.0 == w.cells@[0].buffer.0
    &&& w.cells@.len() >= 1 && w.cells@[0].offset.den() == r.cells@[0].offset.den()
    &&& place_within(
        f.params@,
        block_first(r),
        r.bounds@[0].den(),
        r.cells@[0].width as int,
        Place { buf: x.1.buffer, l: x.1.index.den(), bs: seq![], k: 4, w: 4 },
    )
    &&& exists|i: int|
        0 <= i < e.int_pre@.len() && word_is_known(
            #[trigger] e.int_pre@[i],
            r.cells@[0].buffer,
            x.1.index.constant,
        )
}

/// Cell `c`'s buffer is in frame `f`, on a listed host.
pub closed spec fn cell_on_host(ds: Seq<DeviceData>, f: FrameData, c: CellData) -> bool {
    let b = c.buffer.0;
    b < f.buffers@.len() && f.buffers@[b as int].alloc < f.allocs@.len()
        && f.allocs@[f.buffers@[b as int].alloc as int].device < ds.len()
        && ds[f.allocs@[f.buffers@[b as int].alloc as int].device as int].kind is Host
}

/// **The copy brings words to a host and says of each that it arrives**: its launch is on a device
/// with a host as the peer, all that it writes lies on a host, and every fact after it is one of
/// `arrives`.
pub closed spec fn copies_words_to_host(
    ds: Seq<DeviceData>,
    f: FrameData,
    k: ContractData,
) -> bool {
    let e = k.events@[0];
    &&& host_to_device(ds, e.launches@[0])
    &&& forall|w: int, c: int|
        0 <= w < e.writes@.len() && 0 <= c < e.writes@[w].write_units@.len() ==> cell_on_host(
            ds,
            f,
            #[trigger] e.writes@[w].write_units@[c],
        )
    &&& forall|i: int| 0 <= i < e.int_post@.len() ==> arrives(f, k, #[trigger] e.int_post@[i])
}

// ---------------------------------------------------------------- Why it is no new promise
/// Four bytes that are alike, each written or not, are one word.
proof fn lemma_word_moved(m0: Mem, a0: Addr, m1: Mem, a1: Addr)
    requires
        forall|z: int|
            0 <= z < 4 ==> #[trigger] same_byte(m1, addr_plus(a1, z), m0, addr_plus(a0, z)),
    ensures
        read_bytes(m0, a0, 4) is Some ==> read_bytes(m1, a1, 4) == read_bytes(m0, a0, 4),
{
    if read_bytes(m0, a0, 4) is Some {
        assert forall|z: int| 0 <= z < 4 implies #[trigger] m1.bytes.contains_key(addr_plus(a1, z))
            && m1.bytes[addr_plus(a1, z)] == m0.bytes[addr_plus(a0, z)] by {
            assert(same_byte(m1, addr_plus(a1, z), m0, addr_plus(a0, z)));
            assert(m0.bytes.contains_key(addr_plus(a0, z)));
        }
        let (x, y) = (read_bytes(m0, a0, 4)->Some_0, read_bytes(m1, a1, 4)->Some_0);
        assert(read_bytes(m1, a1, 4) is Some);
        assert forall|z: int| 0 <= z < 4 implies #[trigger] y[z] == x[z] by {
            assert(m1.bytes.contains_key(addr_plus(a1, z)));
        }
        assert(y =~= x);
    }
}

/// The word at a fixed place: its address and its value.
proof fn lemma_fixed_word(m: Mem, args: Args, x: WordData)
    requires
        fixed_word(x),
        args.base.contains_key(BufferId(x.buffer.0 as nat)),
    ensures
        word_value(m, args, seq![], x.den()) == match read_bytes(
            m,
            addr_plus(args.base[BufferId(x.buffer.0 as nat)], 4 * x.index.constant),
            4,
        ) {
            Some(bs) => Some(decode_word(WordKind::I32, bs)),
            None => None,
        },
{
    assert(x.index.den().terms =~= seq![] && x.index.den().stride_terms =~= seq![]);
    assert(sum_terms(args, seq![], x.index.den().terms, 0) == Some(0int));
    assert(sum_strides(args, seq![], x.index.den().stride_terms, 0) == Some(0int));
    assert(eval_linear(args, seq![], x.index.den()) == Some(x.index.constant as int));
}

/// What a flat fact of one word says: the word is there.
proof fn lemma_there(m: Mem, args: Args, a: AssertData, b: BufferIx, at: i64)
    requires
        word_is_known(a, b, at),
        holds(no_codecs(), m, args, IMap::empty(), a.den(), IMap::empty()),
    ensures
        word_value(m, args, seq![], a->AllHold_conclusion.words@[0].1.den()) is Some,
{
    reveal(AssertData::den);
    let (c, d) = (a->AllHold_conclusion, a.den());
    let p = Seq::<int>::empty();
    assert(d->AllHold_bounds =~= seq![] && d->AllHold_guards =~= seq![]);
    assert(in_box(args, p, d->AllHold_rank, d->AllHold_bounds));
    assert(guards_hold(m, args, p, d->AllHold_guards));
    assert(eval_affine(m, args, p, d->AllHold_conclusion) is Some);
    assert(d->AllHold_conclusion.words.len() == 1 && d->AllHold_conclusion.words[0].1
        == c.words@[0].1.den());
    reveal_with_fuel(sum_words, 2);
    assert(sum_words(m, args, p, d->AllHold_conclusion.words, 1) is Some);
}

/// A flat fact of two words that are one number holds.
proof fn lemma_pair_holds(m: Mem, args: Args, a: AssertData)
    requires
        flat_fact(a, 2),
        a->AllHold_conclusion.words@[0].0 == 1,
        a->AllHold_conclusion.words@[1].0 == -1,
        word_value(m, args, seq![], a->AllHold_conclusion.words@[0].1.den()) is Some,
        word_value(m, args, seq![], a->AllHold_conclusion.words@[0].1.den()) == word_value(
            m,
            args,
            seq![],
            a->AllHold_conclusion.words@[1].1.den(),
        ),
    ensures
        holds(no_codecs(), m, args, IMap::empty(), a.den(), IMap::empty()),
{
    reveal(AssertData::den);
    let (c, d) = (a->AllHold_conclusion, a.den());
    let l = d->AllHold_conclusion;
    assert(d->AllHold_bounds =~= seq![] && d->AllHold_guards =~= seq![]);
    assert(l.linear.terms =~= seq![] && l.linear.stride_terms =~= seq![]);
    assert(l.words =~= seq![(1int, c.words@[0].1.den()), (-1int, c.words@[1].1.den())]);
    assert forall|p: Point| #[trigger]
        in_box(args, p, d->AllHold_rank, d->AllHold_bounds) implies guards_defined(
        m,
        args,
        p,
        d->AllHold_guards,
    ) && eval_affine(m, args, p, l) == Some(0int) by {
        assert(p =~= seq![]);
        assert(sum_terms(args, p, l.linear.terms, 0) == Some(0int) && sum_strides(
            args,
            p,
            l.linear.stride_terms,
            0,
        ) == Some(0int));
        let v = word_value(m, args, p, c.words@[0].1.den())->Some_0;
        lemma_signed(v);
        reveal_with_fuel(sum_words, 3);
        assert(sum_words(m, args, p, l.words, 1) == Some(v));
        assert(sum_words(m, args, p, l.words, 2) == Some(0int));
    }
}

/// The run of a copy: the first byte that it reads and the first that it writes, how many it moves,
/// and the memories before and after it.
ghost struct Moved {
    source: Addr,
    destination: Addr,
    bytes: nat,
    before: Mem,
    after: Mem,
}

/// The `n` bytes from `s` have come to `d` on another device, each written or not as it was, and
/// nothing else changed.
spec fn came(t: Moved) -> bool {
    &&& t.source.device != t.destination.device && forall|j: int|
        0 <= j < t.bytes ==> #[trigger] same_byte(
            t.after,
            addr_plus(t.destination, j),
            t.before,
            addr_plus(t.source, j),
        )
    &&& agree_on(t.before, t.after, byte_range(t.destination, t.bytes).complement())
}

/// Word `at` of the block that came, if it was there, is at the same place in the buffer written,
/// and still where it was read.
proof fn lemma_word_came(kd: ContractData, mv: CopyMove, args: Args, t: Moved, lo: int, at: int)
    requires
        came(t),
        lo <= 4 * at && 4 * at + 4 <= lo + t.bytes,
        t.source == addr_plus(args.base[mv.source], lo),
        t.destination == addr_plus(args.base[mv.destination], lo),
    ensures
        ({
            let (from, home) = (
                addr_plus(args.base[mv.source], 4 * at),
                addr_plus(args.base[mv.destination], 4 * at),
            );
            read_bytes(t.before, from, 4) is Some ==> read_bytes(t.after, home, 4) == read_bytes(
                t.before,
                from,
                4,
            ) && read_bytes(t.after, from, 4) == read_bytes(t.before, from, 4)
        }),
{
    let (from, home) = (
        addr_plus(args.base[mv.source], 4 * at),
        addr_plus(args.base[mv.destination], 4 * at),
    );
    assert forall|z: int| 0 <= z < 4 implies #[trigger] same_byte(
        t.after,
        addr_plus(home, z),
        t.before,
        addr_plus(from, z),
    ) by {
        let j = 4 * at - lo + z;
        assert(addr_plus(home, z) == addr_plus(t.destination, j) && addr_plus(from, z) == addr_plus(
            t.source,
            j,
        ));
        assert(same_byte(t.after, addr_plus(t.destination, j), t.before, addr_plus(t.source, j)));
    }
    assert forall|z: int| 0 <= z < 4 implies #[trigger] same_byte(
        t.after,
        addr_plus(from, z),
        t.before,
        addr_plus(from, z),
    ) by {
        assert(byte_range(t.destination, t.bytes).complement().contains(addr_plus(from, z)));
    }
    lemma_word_moved(t.before, from, t.after, home);
    lemma_word_moved(t.before, from, t.after, from);
}

/// Where the block lies, for a copy without a shift, and that the word of a fact lies in it.
proof fn lemma_in_the_block(
    f: FrameData,
    kd: ContractData,
    mv: CopyMove,
    args: Args,
    to: (Addr, Addr, nat),
    a: AssertData,
) -> (lo: int)
    requires
        copy_form(kd),
        form_names(kd, mv),
        block_at(kd, mv, args, to.0, to.1, to.2),
        params_in(args, f.params@),
        arrives(f, kd, a),
    ensures
        args.base.contains_key(mv.source) && args.base.contains_key(mv.destination),
        to.0 == addr_plus(args.base[mv.source], lo) && to.1 == addr_plus(
            args.base[mv.destination],
            lo,
        ),
        lo <= 4 * a->AllHold_conclusion.words@[0].1.index.constant && 4
            * a->AllHold_conclusion.words@[0].1.index.constant + 4 <= lo + to.2,
{
    let r = kd.events@[0].reads@[0];
    let x = a->AllHold_conclusion.words@[0].1;
    lemma_no_shift(kd, mv, args);
    reveal(block_at);
    let p = Seq::<int>::empty();
    assert(x.index.den().terms =~= seq![] && x.index.den().stride_terms =~= seq![]);
    assert(sum_terms(args, p, x.index.den().terms, 0) == Some(0int) && sum_strides(
        args,
        p,
        x.index.den().stride_terms,
        0,
    ) == Some(0int));
    assert(eval_linear(args, p, x.index.den()) == Some(x.index.constant as int));
    let there = Place { buf: x.buffer, l: x.index.den(), bs: seq![], k: 4, w: 4 };
    assert(at_box(args, p, there.bs));
    reveal(place_within);
    assert(eval_linear(args, p, there.l) is Some);
    eval_linear(args, p, block_first(r))->Some_0
}

/// **What the copy says of a word follows from the bytes it moved**: where the `n` bytes from `s`
/// have come to `d` on another device, each written or not as it was, nothing else changed, and the
/// facts before the copy held, fact `i` after the copy holds. So whoever trusts that the copy moves
/// its bytes trusts nothing more for this fact.
pub proof fn lemma_arrives(
    f: FrameData,
    kd: ContractData,
    mv: CopyMove,
    args: Args,
    ms: (Mem, Mem),
    to: (Addr, Addr, nat),
    i: int,
)
    requires
        copy_form(kd),
        form_names(kd, mv),
        block_at(kd, mv, args, to.0, to.1, to.2),
        params_in(args, f.params@),
        0 <= i < kd.events@[0].int_post@.len(),
        arrives(f, kd, kd.events@[0].int_post@[i]),
        to.0.device != to.1.device,
        forall|j: int|
            0 <= j < to.2 ==> #[trigger] same_byte(
                ms.1,
                addr_plus(to.1, j),
                ms.0,
                addr_plus(to.0, j),
            ),
        agree_on(ms.0, ms.1, byte_range(to.1, to.2).complement()),
        ints_hold(kd.den().events[0].int_pre, ms.0, args),
    ensures
        holds(
            no_codecs(),
            ms.1,
            args,
            IMap::empty(),
            kd.events@[0].int_post@[i].den(),
            IMap::empty(),
        ),
{
    let ((s, d, n), (m0, m1), e) = (to, ms, kd.events@[0]);
    let a = e.int_post@[i];
    let (x, y) = (a->AllHold_conclusion.words@[0].1, a->AllHold_conclusion.words@[1].1);
    let (b, at) = (e.reads@[0].cells@[0].buffer, x.index.constant);
    lemma_form_bits(kd, mv);
    lemma_move_ids(kd, mv);
    let lo = lemma_in_the_block(f, kd, mv, args, to, a);
    lemma_word_came(
        kd,
        mv,
        args,
        Moved { source: s, destination: d, bytes: n, before: m0, after: m1 },
        lo,
        at as int,
    );
    let q = choose|q: int|
        0 <= q < e.int_pre@.len() && word_is_known(#[trigger] e.int_pre@[q], b, at);
    lemma_before(m0, args, kd, q);
    lemma_there(m0, args, e.int_pre@[q], b, at);
    lemma_fixed_word(m0, args, e.int_pre@[q]->AllHold_conclusion.words@[0].1);
    lemma_fixed_word(m1, args, x);
    lemma_fixed_word(m1, args, y);
    lemma_pair_holds(m1, args, a);
}

/// Of the facts before the copy each holds.
proof fn lemma_before(m: Mem, args: Args, kd: ContractData, q: int)
    requires
        kd.events@.len() == 1,
        0 <= q < kd.events@[0].int_pre@.len(),
        ints_hold(kd.den().events[0].int_pre, m, args),
    ensures
        holds(no_codecs(), m, args, IMap::empty(), kd.events@[0].int_pre@[q].den(), IMap::empty()),
{
    crate::devices::lemma_contract_den(kd);
    coral_plan_ir::facts::lemma_event_den(kd.events@[0]);
    assert(kd.den().events[0].int_pre[q] == kd.events@[0].int_pre@[q].den());
}

// ---------------------------------------------------------------- Decided
fn check_fixed_word(x: &WordData) -> (r: bool)
    ensures
        r == fixed_word(*x),
{
    matches!(x.kind, WordKindData::I32) && x.index.terms.len() == 0 && x.index.stride_terms.len()
        == 0
}

/// The words of a `flat_fact`.
fn flat_words(a: &AssertData, n: usize) -> (r: Option<&Vec<(i64, WordData)>>)
    ensures
        r matches Some(ws) ==> flat_fact(*a, n as int) && *ws == a->AllHold_conclusion.words
            && ws@.len() == n,
{
    match a {
        AssertData::AllHold { rank, bounds, guards, conclusion } => {
            let l = &conclusion.linear;
            if *rank == 0 && bounds.len() == 0 && guards.len() == 0 && l.constant == 0
                && l.terms.len() == 0 && l.stride_terms.len() == 0 && conclusion.words.len() == n {
                Some(&conclusion.words)
            } else {
                None
            }
        },
        _ => None,
    }
}

/// Some fact of `fs` says that word `at` of buffer `b` is there.
fn some_is_there(fs: &Vec<AssertData>, b: BufferIx, at: i64, steps: &mut u64) -> (r: bool)
    ensures
        r ==> exists|i: int| 0 <= i < fs@.len() && word_is_known(#[trigger] fs@[i], b, at),
{
    let mut i: usize = 0;
    while i < fs.len()
        decreases fs@.len() - i,
    {
        count(steps, 1);
        if let Some(ws) = flat_words(&fs[i], 1) {
            if ws[0].0 == 1 && check_fixed_word(&ws[0].1) && ws[0].1.buffer.0 == b.0
                && ws[0].1.index.constant == at {
                assert(word_is_known(fs@[i as int], b, at));
                return true;
            }
        }
        i += 1;
    }
    false
}

/// `arrives`, decided.
fn check_word_arrives(f: &FrameData, k: &ContractData, a: &AssertData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> arrives(*f, *k, *a),
{
    if k.events.len() == 0 || k.events[0].reads.len() == 0 || k.events[0].writes.len() == 0 {
        return false;
    }
    let e = &k.events[0];
    let (r, w) = (&e.reads[0], &e.writes[0]);
    if !check_block_read(r) || r.cells.len() == 0 || r.bounds.len() == 0 || w.cells.len() == 0
        || r.cells[0].width > i64::MAX as u64 || !same_wordless_affine(
        &w.cells[0].offset,
        &r.cells[0].offset,
    ) {
        return false;
    }
    let ws = match flat_words(a, 2) {
        Some(ws) => ws,
        None => return false,
    };
    let (x, y) = (&ws[0].1, &ws[1].1);
    if ws[0].0 != 1 || ws[1].0 != -1 || !check_fixed_word(x) || !check_fixed_word(y)
        || x.index.constant != y.index.constant {
        return false;
    }
    let (src, dst) = (r.cells[0].buffer, w.cells[0].buffer);
    if !((x.buffer.0 == dst.0 && y.buffer.0 == src.0) || (x.buffer.0 == src.0 && y.buffer.0
        == dst.0)) {
        return false;
    }
    let first = first_block_byte(r);
    let none: Vec<LinearData> = Vec::new();
    proof {
        assert(linears_den(none@) =~= seq![]);
    }
    check_offset_within_span(
        &f.params,
        &first,
        &r.bounds[0],
        r.cells[0].width as i64,
        PlaceRef { buf: x.buffer, l: &x.index, bs: &none, k: 4, w: 4 },
    ) && some_is_there(&e.int_pre, src, x.index.constant, steps)
}

fn check_cell_on_host(ds: &[DeviceData], f: &FrameData, c: &CellData) -> (r: bool)
    ensures
        r == cell_on_host(ds@, *f, *c),
{
    let b = c.buffer.0;
    if b >= f.buffers.len() as u64 {
        return false;
    }
    let a = f.buffers[b as usize].alloc;
    a < f.allocs.len() as u64 && check_is_host(ds, f.allocs[a as usize].device)
}

/// Every cell lies on a host.
fn check_cells_on_host(ds: &[DeviceData], f: &FrameData, cs: &Vec<CellData>) -> (r: bool)
    ensures
        r ==> forall|c: int| 0 <= c < cs@.len() ==> cell_on_host(ds@, *f, #[trigger] cs@[c]),
{
    let mut c: usize = 0;
    while c < cs.len()
        invariant
            c <= cs@.len(),
            forall|n: int| 0 <= n < c ==> cell_on_host(ds@, *f, #[trigger] cs@[n]),
        decreases cs@.len() - c,
    {
        if !check_cell_on_host(ds, f, &cs[c]) {
            return false;
        }
        c += 1;
    }
    true
}

/// `copies_words_to_host`, decided.
pub fn check_copies_to_host(
    ds: &[DeviceData],
    f: &FrameData,
    k: &ContractData,
    steps: &mut u64,
) -> (r: bool)
    ensures
        r ==> k.events@.len() > 0 && copies_words_to_host(ds@, *f, *k),
{
    if k.events.len() == 0 || k.events[0].launches.len() == 0 {
        return false;
    }
    let e = &k.events[0];
    let l = &e.launches[0];
    let from_device = match l.peer {
        Some(p) => l.device < ds.len() as u64 && !check_is_host(ds, l.device) && check_is_host(
            ds,
            p,
        ),
        None => false,
    };
    if !from_device {
        return false;
    }
    let mut w: usize = 0;
    while w < e.writes.len()
        invariant
            k.events@.len() > 0,
            *e == k.events@[0],
            w <= e.writes@.len(),
            forall|n: int, c: int|
                0 <= n < w && 0 <= c < e.writes@[n].write_units@.len() ==> cell_on_host(
                    ds@,
                    *f,
                    #[trigger] e.writes@[n].write_units@[c],
                ),
        decreases e.writes@.len() - w,
    {
        if !check_cells_on_host(ds, f, &e.writes[w].write_units) {
            return false;
        }
        w += 1;
    }
    let mut i: usize = 0;
    while i < e.int_post.len()
        invariant
            k.events@.len() > 0,
            *e == k.events@[0],
            i <= e.int_post@.len(),
            forall|n: int| 0 <= n < i ==> arrives(*f, *k, #[trigger] e.int_post@[n]),
        decreases e.int_post@.len() - i,
    {
        if !check_word_arrives(f, k, &e.int_post[i], steps) {
            return false;
        }
        i += 1;
    }
    true
}

} // verus!
