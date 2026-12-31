//! **What an upload's check refuses, and what it must accept**, for one fact that reads a table
//! which the upload does not write: the staged word differs from the table's word (`Apart`), as the
//! cache write's new cell differs from each cell that the block table gives an old row.
#[cfg(verus_keep_ghost)]
use {
    super::*, crate::session::concurrent_copies::copies_off_staged,
    coral_spec::execution::plan_verifier::is_host, coral_spec::model::eval::no_codecs,
};
use vstd::prelude::*;

verus! {

/// Byte `o` of the GPU: 0 is the table's word, 8 is where the upload stages its own.
spec fn gpu(o: int) -> Addr {
    Addr { device: DeviceId(1), offset: o }
}

/// The word of buffer `b`, one byte.
spec fn word_of(b: BufferId) -> Family {
    let none = Linear { constant: 0, terms: Seq::empty(), stride_terms: Seq::empty() };
    Family {
        rank: 0,
        bounds: Seq::empty(),
        guards: Seq::empty(),
        value: Affine {
            linear: none,
            words: seq![(1int, Word { buffer: b, index: none, kind: WordKind::U8 })],
        },
    }
}

/// Event `e` uploads the byte at `dst`, from `slot` on the host. Its fact after the upload is that
/// this byte differs from the table's.
spec fn small(e: AtomicEvent, args: Args, slot: DevRange, dst: DevRange) -> bool {
    &&& e.int_pre == Seq::<MemAssert>::empty()
    &&& e.int_post == seq![
        MemAssert::Apart { left: word_of(BufferId(1)), right: word_of(BufferId(0)) },
    ]
    &&& args.base.contains_key(BufferId(0)) && args.base[BufferId(0)] == gpu(0)
    &&& args.base.contains_key(BufferId(1)) && args.base[BufferId(1)] == gpu(8)
    &&& slot.device() == DeviceId(0) && slot.len() == 1
    &&& dst.device() == DeviceId(1) && dst.base() == 8 && dst.len() == 1
}

/// The table's word is `t`, and nothing else is known.
// verus-lint: allow(bytes): one word of the table
spec fn table_is(t: u8) -> Mem {
    Mem { bytes: IMap::empty().insert(gpu(0), t) }
}

/// The value of a word whose byte is known.
proof fn lemma_word(m: Mem, args: Args, b: BufferId, x: Addr, p: Point)
    requires
        args.base.contains_key(b) && args.base[b] == x,
        m.bytes.contains_key(x),
    ensures
        eval_affine(m, args, p, word_of(b).value) == Some(m.bytes[x] as int),
{
    let v = word_of(b).value;
    let w = v.words[0].1;
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 2);
    assert(eval_linear(args, p, w.index) == Some(0int));
    assert(addr_plus(x, (word_width(w.kind) * 0) as int) == x);
    assert(forall|k: int| 0 <= k < 1 ==> #[trigger] addr_plus(x, k) == x);
    assert(read_bytes(m, x, 1)->0[0] == m.bytes[x]);
}

/// The fact holds exactly if the two words differ.
proof fn lemma_fact(e: AtomicEvent, args: Args, slot: DevRange, dst: DevRange, m: Mem)
    requires
        small(e, args, slot, dst),
        m.bytes.contains_key(gpu(0)) && m.bytes.contains_key(gpu(8)),
    ensures
        ints_hold(e.int_post, m, args) <==> m.bytes[gpu(8)] != m.bytes[gpu(0)],
{
    let f = e.int_post[0];
    let p = Seq::<int>::empty();
    assert forall|q: Point| q.len() == 0 implies q == p by {
        assert(q =~= p);
    }
    lemma_word(m, args, BufferId(1), gpu(8), p);
    lemma_word(m, args, BufferId(0), gpu(0), p);
    assert(in_box(args, p, 0, Seq::empty()));
    if m.bytes[gpu(8)] != m.bytes[gpu(0)] {
        assert(holds(no_codecs(), m, args, IMap::empty(), f, IMap::empty()));
    } else if ints_hold(e.int_post, m, args) {
        assert(holds(no_codecs(), m, args, IMap::empty(), e.int_post[0], IMap::empty()));
        assert(in_box(args, p, word_of(BufferId(1)).rank, word_of(BufferId(1)).bounds));
        assert(in_box(args, p, word_of(BufferId(0)).rank, word_of(BufferId(0)).bounds));
        assert(guards_hold(m, args, p, word_of(BufferId(1)).guards) && guards_hold(
            m,
            args,
            p,
            word_of(BufferId(0)).guards,
        ));
        assert(false);
    }
}

/// Two memories, before and after the upload of byte `b`, where the table has `t`.
// verus-lint: allow(bytes): one staged byte and one word of the table
proof fn lemma_around(
    e: AtomicEvent,
    args: Args,
    slot: DevRange,
    dst: DevRange,
    b: u8,
    t: u8,
) -> (m: (Mem, Mem))
    requires
        small(e, args, slot, dst),
    ensures
        ints_hold(e.int_pre, m.0, args) && holds_at(m.0, slot@, seq![b]) && has_bytes(
            m.0,
            table_is(t),
        ),
        same_outside(m.0, m.1, dst.addrs()) && holds_at(m.1, dst@, seq![b]),
        ints_hold(e.int_post, m.1, args) <==> b != t,
{
    let s = Addr { device: slot.device(), offset: slot.base() as int };
    let m0 = Mem { bytes: IMap::empty().insert(gpu(0), t).insert(s, b) };
    let m1 = Mem { bytes: m0.bytes.insert(gpu(8), b) };
    reveal(holds_at);
    assert(slot.device() == slot@.device() && slot.base() == slot@.base() && dst.device()
        == dst@.device() && dst.base() == dst@.base());
    reveal(has_bytes);
    assert(dst.addrs().contains(gpu(8)));
    assert(forall|x: Addr| #[trigger] dst.addrs().contains(x) ==> x == gpu(8));
    lemma_fact(e, args, slot, dst, m1);
    (m0, m1)
}

/// **A good upload passes if the check knows the GPU's table, and fails if it knows nothing.** From
/// a memory with another table the same good upload breaks its fact, so a check over every memory
/// is false for it. That is no counterexample to a check that uses what the log left.
// verus-lint: allow(bytes): one staged byte and one word of the table
proof fn lemma_other_table_is_none(
    e: AtomicEvent,
    args: Args,
    slot: DevRange,
    dst: DevRange,
    b: u8,
    t: u8,
)
    requires
        small(e, args, slot, dst),
        b != t,
    ensures
        upload_checked(e, args, slot, dst, seq![b], table_is(t)),
        !upload_checked(e, args, slot, dst, seq![b], Mem { bytes: IMap::empty() }),
{
    reveal(upload_checked);
    assert forall|m0: Mem, m1: Mem|
        #![trigger ints_hold(e.int_pre, m0, args), ints_hold(e.int_post, m1, args)]
        ints_hold(e.int_pre, m0, args) && holds_at(m0, slot@, seq![b]) && has_bytes(m0, table_is(t))
            && same_outside(m0, m1, dst.addrs()) && holds_at(m1, dst@, seq![b]) implies ints_hold(
        e.int_post,
        m1,
        args,
    ) by {
        reveal(has_bytes);
        reveal(holds_at);
        assert(dst.device() == dst@.device() && dst.base() == dst@.base());
        assert(table_is(t).bytes.dom().contains(gpu(0)));
        assert(dst.addrs().complement().contains(gpu(0)));
        let i = 0int;
        assert(gpu(8) == (Addr { device: dst.device(), offset: dst.base() + i }));
        assert(0 <= i < seq![b].len() && m1.bytes[Addr {
            device: dst.device(),
            offset: dst.base() + i,
        }] == seq![b][i]);
        lemma_fact(e, args, slot, dst, m1);
    }
    let m = lemma_around(e, args, slot, dst, b, b);
    assert(has_bytes(m.0, Mem { bytes: IMap::empty() })) by {
        reveal(has_bytes);
    }
}

/// **A record whose staged word breaks the fact at the GPU's own table is refused**: its new cell
/// is that of an old row.
// verus-lint: allow(bytes): one staged byte, which is the table's word
proof fn lemma_taken_cell_refused(e: AtomicEvent, args: Args, slot: DevRange, dst: DevRange, t: u8)
    requires
        small(e, args, slot, dst),
    ensures
        !upload_checked(e, args, slot, dst, seq![t], table_is(t)),
{
    reveal(upload_checked);
    let m = lemma_around(e, args, slot, dst, t, t);
}

/// **The last upload of a byte counts**: `log_left` does not give what an earlier update left.
proof fn lemma_last_upload_counts(d: Deployment, r: Run, dev: DeviceId, x: Addr)
    requires
        r.logs[dev].len() == 2 && x.device == dev,
        r.logs[dev][0] is Op && r.logs[dev][1] is Op && !off_step_stream(r.logs[dev][0])
            && !off_step_stream(r.logs[dev][1]),
        r.logs[dev][0]->Op_staged is Some && r.logs[dev][0]->Op_staged->Some_0.bytes.contains_key(
            x,
        ),
        r.logs[dev][1]->Op_staged is Some && r.logs[dev][1]->Op_staged->Some_0.bytes.contains_key(
            x,
        ),
    ensures
        log_left(d, r, dev, 1).bytes[x] == r.logs[dev][0]->Op_staged->Some_0.bytes[x],
        log_left(d, r, dev, 2).bytes[x] == r.logs[dev][1]->Op_staged->Some_0.bytes[x],
{
    reveal_with_fuel(log_left, 3);
}

/// **A byte to which a later entry may store is not known**, and neither is a staged byte on
/// another device.
proof fn lemma_stored_byte_unknown(d: Deployment, r: Run, dev: DeviceId, x: Addr, y: Addr)
    requires
        r.logs[dev].len() == 2,
        r.logs[dev][0] is Op && r.logs[dev][0]->Op_staged is Some && !off_step_stream(
            r.logs[dev][1],
        ),
        !(r.logs[dev][1] is Op && r.logs[dev][1]->Op_staged is Some),
        entry_stores(d, r, r.logs[dev][1]).contains(x),
        y.device != dev,
    ensures
        !log_left(d, r, dev, 2).bytes.contains_key(x),
        !log_left(d, r, dev, 2).bytes.contains_key(y),
{
    reveal_with_fuel(log_left, 3);
}

/// **A restore submitted between a table's upload and its reader removes nothing** (the honest
/// run). Entry 0 is the table's upload, entry 1 is a copy on the copy stream, wherever it writes,
/// and the reader's check reads what the first two left. If entry 1 were on the steps' queue, the
/// byte would be gone if the copy may store to it (`lemma_stored_byte_unknown`).
proof fn lemma_copy_between_passed_over(d: Deployment, r: Run, dev: DeviceId, x: Addr)
    requires
        r.logs[dev].len() == 3 && x.device == dev,
        r.logs[dev][0] is Op && r.logs[dev][0]->Op_staged is Some && !off_step_stream(
            r.logs[dev][0],
        ),
        r.logs[dev][0]->Op_staged->Some_0.bytes.contains_key(x),
        off_step_stream(r.logs[dev][1]),
    ensures
        log_left(d, r, dev, 2).bytes.contains_key(x),
        log_left(d, r, dev, 2).bytes[x] == r.logs[dev][0]->Op_staged->Some_0.bytes[x],
{
    reveal_with_fuel(log_left, 3);
}

/// **`log_left` has no byte that a restore staged**, since nothing says when it was there.
proof fn lemma_copied_byte_unknown(d: Deployment, r: Run, dev: DeviceId, x: Addr)
    requires
        r.logs[dev].len() == 1 && off_step_stream(r.logs[dev][0]),
    ensures
        !log_left(d, r, dev, 1).bytes.contains_key(x),
{
    reveal_with_fuel(log_left, 2);
}

/// **A restore into the table's bytes is refused** (the lying run), by the session's fact
/// `copies_off_staged` and not by the log. Entry 0 is the table's upload, and entry 1 is a copy on
/// the copy stream that staged the same byte or may store to it.
proof fn lemma_copy_into_table_refused(d: Deployment, r: Run, dev: DeviceId, x: Addr)
    requires
        r.logs.contains_key(dev) && !is_host(d.devices, dev) && r.logs[dev].len() == 2,
        r.logs[dev][0] is Op && r.logs[dev][0]->Op_staged is Some && !off_step_stream(
            r.logs[dev][0],
        ),
        r.logs[dev][0]->Op_staged->Some_0.bytes.contains_key(x),
        off_step_stream(r.logs[dev][1]) && (entry_stores(d, r, r.logs[dev][1]).contains(x)
            || r.logs[dev][1]->Op_staged is Some
            && r.logs[dev][1]->Op_staged->Some_0.bytes.contains_key(x)),
    ensures
        !copies_off_staged(d, r),
{
    if copies_off_staged(d, r) {
        reveal(copies_off_staged);
        assert(!entry_stores(d, r, r.logs[dev][1]).contains(x));
        assert(false);
    }
}

} // verus!
