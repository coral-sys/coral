//! CPU tests of the plain checks that the raw calls make before a device call.
use super::*;
use crate::backend::vendor::raw::mem::read_whole;
use crate::pack::encodes_none;

/// **A scalar passes only at its width**: 4- and 8-byte values in range become their two's
/// complement bytes. Negative controls: a value above or below its width's range, and a width other
/// than 4 or 8, are refused, not masked.
#[test]
fn a_scalar_passes_only_when_it_fits_its_width() {
    let s = |value: i128, width: u64| slot_of(&ResolvedWord::Scalar { value, width }, 0);
    let sc = crate::backend::REFUSED_SCALAR;
    assert_eq!(s(7, 4), Ok(Slot::Scalar { value: 7, width: 4 }));
    assert_eq!(
        s(-1, 4),
        Ok(Slot::Scalar {
            value: 0xffff_ffff,
            width: 4
        })
    );
    assert_eq!(
        s(0xffff_ffff, 4),
        Ok(Slot::Scalar {
            value: 0xffff_ffff,
            width: 4
        })
    );
    assert_eq!(
        s(-1, 8),
        Ok(Slot::Scalar {
            value: u64::MAX,
            width: 8
        })
    );
    assert_eq!(s(0x1_0000_0000, 4), Err(sc), "past 4 bytes");
    assert_eq!(s(-0x8000_0001, 4), Err(sc), "below 4 bytes");
    assert_eq!(s(1, 2), Err(sc), "a width the core does not have");
    assert_eq!(s(1, 260), Err(sc), "a width past u8");
    assert_eq!(
        slot_of(
            &ResolvedWord::Ptr {
                device: 1,
                offset: 0x100
            },
            1
        ),
        Ok(Slot::Ptr(0x100))
    );
    let other = slot_of(
        &ResolvedWord::Ptr {
            device: 2,
            offset: 0x100,
        },
        1,
    );
    assert_eq!(
        other,
        Err(crate::backend::REFUSED_PTR_DEVICE),
        "another device's pointer"
    );
}

/// **A copy pair passes only when its lengths agree.** Negative controls: a destination one byte
/// longer, a pair of zero bytes, overlapping ranges, and another device's row.
#[test]
fn a_copy_pair_passes_only_when_its_lengths_agree() {
    let r = |base: u64, len: u64| DevRange::new(0, base, len);
    let on = CopyDevices {
        dev_id: 0,
        slots: &[],
    };
    let copy_pairs = |p: &[(DevRange, DevRange)]| super::copy_pairs(p, on);
    let ok = vec![(RawAddr::Device(0x900), RawAddr::Device(0x100), 64)];
    assert_eq!(copy_pairs(&[(r(0x100, 64), r(0x900, 64))]), Ok(ok));
    let pairs = [(r(0x100, 64), r(0x900, 64)), (r(0x100, 64), r(0x900, 65))];
    assert_eq!(
        copy_pairs(&pairs),
        Err(-9001),
        "pair 1 of unequal lengths names itself"
    );
    let zero = [(r(0x100, 64), r(0x900, 64)), (r(0x100, 0), r(0x900, 0))];
    assert_eq!(
        copy_pairs(&zero),
        Err(crate::backend::REFUSED_ZERO_COPY * 1000 - 1),
        "pair 1 of zero bytes"
    );
    let over = [(r(0x100, 64), r(0x120, 64))];
    assert_eq!(
        copy_pairs(&over),
        Err(crate::backend::REFUSED_COPY_OVERLAP * 1000),
        "overlapping ranges"
    );
    assert!(
        copy_pairs(&[(r(0x100, 64), r(0x140, 64))]).is_ok(),
        "adjacent ranges do not overlap"
    );
    // Two rows are not compared for overlap: the pair is refused by the row it names, not as an
    // overlap.
    let other = [(r(0x100, 64), DevRange::new(1, 0x100, 64))];
    assert_eq!(
        copy_pairs(&other),
        Err(crate::backend::REFUSED_COPY_DEVICE * 1000),
        "another device's row"
    );
}

/// **A copy's address carries the kind of memory that its row names**: this device's row is device
/// memory, and a host row is mapped host memory, for each of a handle's hosts. Negative controls,
/// each refused by name: a range on another device's row, a staging range on the other host's row,
/// one that ends a byte past its allocation, and one of a freed slot (not listed any more).
#[test]
fn a_copys_address_carries_the_kind_of_memory_of_its_device() {
    let slots = [(8, 0x9000, 64), (9, 0xa000, 64)];
    let pairs = |a: DevRange, b: DevRange, slots: &[(u64, u64, u64)]| {
        copy_pairs(&[(a, b)], CopyDevices { dev_id: 1, slots })
    };
    let at = |row: u64, base: u64, len: u64| DevRange::new(row, base, len);
    for (row, base) in [(8, 0x9000), (9, 0xa000)] {
        let up = pairs(at(row, base, 64), at(1, 0x100, 64), &slots);
        assert_eq!(
            up,
            Ok(vec![(
                RawAddr::Device(0x100),
                RawAddr::MappedHost(base),
                64
            )]),
            "upload, row {row}"
        );
        let down = pairs(at(1, 0x100, 64), at(row, base, 64), &slots);
        assert_eq!(
            down,
            Ok(vec![(
                RawAddr::MappedHost(base),
                RawAddr::Device(0x100),
                64
            )]),
            "read-back, row {row}"
        );
    }
    let no = Err(crate::backend::REFUSED_COPY_DEVICE * 1000);
    assert_eq!(
        pairs(at(1, 0x100, 64), at(2, 0x900, 64), &slots),
        no,
        "another device's row"
    );
    assert_eq!(
        pairs(at(9, 0x9000, 64), at(1, 0x100, 64), &slots),
        no,
        "the other host row"
    );
    assert_eq!(
        pairs(at(8, 0x9001, 64), at(1, 0x100, 64), &slots),
        no,
        "past its allocation's end"
    );
    assert_eq!(
        pairs(at(8, 0x9000, 64), at(1, 0x100, 64), &slots[1..]),
        no,
        "a freed slot"
    );
}

/// **A collective's words become its call**: an all-reduce sum's buffer and count (in place), and
/// an all-gather's send buffer, receive buffer and count. Negative controls: a word too many, a
/// count that is a pointer, an op code that is not served, a negative count, another device's
/// buffer and a count of zero.
#[test]
fn a_collectives_words_become_its_call() {
    let p = |offset: u64| ResolvedWord::Ptr { device: 0, offset };
    let n = |value: i128| ResolvedWord::Scalar { value, width: 8 };
    let ar = coll_words(0, 9, &[p(0x100), n(4096)], 0).expect("an all-reduce");
    assert_eq!(
        (ar.send, ar.recv, ar.count, ar.dtype),
        (0x100, 0x100, 4096, 9)
    );
    let ag = coll_words(1, 9, &[p(0x100), p(0x900), n(64)], 0).expect("an all-gather");
    assert_eq!((ag.send, ag.recv, ag.count), (0x100, 0x900, 64));
    assert!(
        coll_words(0, 9, &[p(0x100), n(4096), n(1)], 0).is_err(),
        "a word too many"
    );
    assert!(
        coll_words(1, 9, &[p(0x100), p(0x900), p(0)], 0).is_err(),
        "a count that is a pointer"
    );
    assert!(
        coll_words(2, 9, &[p(0x100), n(1)], 0).is_err(),
        "an op not served"
    );
    assert!(
        coll_words(0, 9, &[p(0x100), n(-1)], 0).is_err(),
        "a negative count"
    );
    assert!(
        coll_words(0, 9, &[p(0x100), n(4096)], 1).is_err(),
        "another device's buffer"
    );
    assert_eq!(
        coll_words(0, 9, &[p(0x100), n(0)], 0).err(),
        Some(crate::backend::REFUSED_EMPTY_COLL),
        "zero elements"
    );
    assert!(
        coll_words(1, 9, &[p(0x100), p(0x900), n(1)], 0).is_ok(),
        "control: one element"
    );
}

/// **Every served collective has its words, and only those**: `lib_words::coll` reads an op code of
/// the table from one of the two word lists, and refuses every other op code with both. So a
/// collective that is added to only one of the two places fails this test.
#[test]
fn every_served_collective_has_its_words() {
    let p = |offset: u64| ResolvedWord::Ptr { device: 0, offset };
    let n = || ResolvedWord::Scalar {
        value: 64,
        width: 8,
    };
    for op in 0..=u8::MAX {
        let read = [vec![p(0x100), n()], vec![p(0x100), p(0x900), n()]]
            .iter()
            .any(|w| lib_words::coll(op, w, 0).is_ok());
        assert_eq!(coll_op(op).is_some(), read, "op {op}");
        assert!(
            coll_op(op).is_none_or(|c| coll_number(c) == Some(op)),
            "op {op}: there and back"
        );
    }
}

/// **Two picks of one digest are told apart by the call's rows.** Picks of one product and
/// algorithm for the buckets (0, 64] and (64, 128] share a launch digest. A call of 128 rows is
/// taken by the second alone, and one of 64 rows by the first alone, since a bucket's low end is
/// excluded. The same holds for six adjacent buckets under one digest. Control: a kernel takes any
/// words.
#[test]
fn picks_of_one_digest_are_chosen_by_their_rows() {
    use super::super::{Entry, ResolvedWord};
    let pick = |lo: u64, hi: u64| Entry {
        digest: vec![7; 32],
        kernel: None,
        sizes: Vec::new(),
        by_value: Vec::new(),
        pick: Some(0),
        coll: None,
        block: vec![1, 1, 1],
        rows: (lo, hi),
    };
    let p = |offset: u64| ResolvedWord::Ptr { device: 0, offset };
    let m = |value: i128| ResolvedWord::Scalar { value, width: 8 };
    let words = |rows: i128| {
        vec![
            p(0x100),
            p(0x200),
            p(0x300),
            m(rows),
            ResolvedWord::Null,
            m(0),
        ]
    };
    let (m64, m128) = (pick(0, 64), pick(64, 128));
    assert!(
        m128.takes(&words(128)) && !m64.takes(&words(128)),
        "128 rows: the (64, 128] pick"
    );
    assert!(
        m64.takes(&words(64)) && !m128.takes(&words(64)),
        "64 rows: (0, 64], the low end excluded"
    );
    assert!(!m64.takes(&words(0)), "no rows: no bucket");
    // Six picks with one digest and adjacent buckets. Every row count from 1 to 32 is taken by
    // exactly one of them, the one whose (lo, hi] holds it, and 0 and 33 by none.
    let six: Vec<Entry> = [(0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 32)]
        .map(|(lo, hi)| pick(lo, hi))
        .into();
    for rows in 1..=32u64 {
        let takers: Vec<&Entry> = six
            .iter()
            .filter(|e| e.takes(&words(rows.into())))
            .collect();
        assert_eq!(takers.len(), 1, "{rows} rows: exactly one pick");
        assert!(takers[0].rows.0 < rows && rows <= takers[0].rows.1);
    }
    assert!(
        six.iter()
            .all(|e| !e.takes(&words(0)) && !e.takes(&words(33))),
        "outside every bucket: none"
    );
    let kernel = Entry {
        pick: None,
        rows: (0, 0),
        ..pick(0, 0)
    };
    assert!(
        kernel.takes(&words(128)) && kernel.takes(&[]),
        "a kernel takes any words"
    );
}

/// **A call runs only its entry's kernel**: `call_of` gives a call for an entry whose digest and
/// block are the call's. Negative controls, each refused: a call whose code differs from the
/// entry's digest, one with another block, and one with a grid of two dimensions.
#[test]
fn a_call_runs_only_its_entrys_kernel() {
    use super::super::{call_of, Entry};
    use coral_runtime_plugin::plugin::resolve::ResolvedCall;
    let e = Entry {
        digest: vec![7; 32],
        kernel: None,
        sizes: vec![8],
        by_value: Vec::new(),
        pick: None,
        coll: None,
        block: vec![256, 1, 1],
        rows: (0, 0),
    };
    let call = |code, grid, block| ResolvedCall {
        code,
        words: vec![],
        grid,
        block,
        comm: None,
    };
    assert!(call_of(&e, call(vec![7; 32], vec![4, 1, 1], vec![256, 1, 1])).is_ok());
    assert_eq!(
        call_of(&e, call(vec![8; 32], vec![4, 1, 1], vec![256, 1, 1])).err(),
        Some(-10),
        "another digest"
    );
    assert_eq!(
        call_of(&e, call(vec![7; 32], vec![4, 1, 1], vec![128, 1, 1])).err(),
        Some(-6),
        "another block"
    );
    assert_eq!(
        call_of(&e, call(vec![7; 32], vec![4, 1], vec![256, 1, 1])).err(),
        Some(-8),
        "a grid of two dimensions"
    );
}

/// **An op is taken whole or refused at its first wrong call**, named by its place after `from`.
/// Kernels pass the check of their words and then need a loaded kernel, which this test does not
/// have. A product and a collective are taken alone. Negative controls: a slot of another size, a
/// slot too few, another device's pointer, a grid without an item, a product and a collective
/// beside another call, and wrong words of each.
#[test]
fn an_op_is_refused_at_its_first_wrong_call() {
    use coral_runtime_plugin::plugin::resolve::{CommunicatorPlace, ResolvedCall};
    let p = |device: u64| ResolvedWord::Ptr {
        device,
        offset: 0x100,
    };
    let n = |value: i128, width: u64| ResolvedWord::Scalar { value, width };
    let of = |sizes: &[usize], pick, coll, words, grid| KernelCall {
        kernel: None,
        sizes: sizes.to_vec(),
        by_value: Vec::new(),
        pick,
        coll,
        call: ResolvedCall {
            code: vec![7; 32],
            words,
            grid,
            block: vec![1; 3],
            comm: None,
        },
    };
    let kernel = |words, grid: [u32; 3]| of(&[8, 4], None, None, words, grid.to_vec());
    let right = || kernel(vec![p(1), n(7, 4)], [1; 3]);
    let pick = |rows| {
        of(
            &[],
            Some(3),
            None,
            vec![p(1), p(1), p(1), rows, ResolvedWord::Null, n(0, 8)],
            vec![1; 3],
        )
    };
    let on = |mut c: KernelCall| {
        c.call.comm = Some(CommunicatorPlace {
            comm: 0,
            rank: 1,
            world: 2,
        });
        c
    };
    let alone = |count| of(&[], None, Some((0, 9)), vec![p(1), count], vec![1; 3]);
    let coll = |count| on(alone(count));
    let code = |calls: &[KernelCall], from| ready(calls, 1, from, &encodes_none).err();
    assert_eq!(
        code(&[right()], 0),
        Some(at(UNKNOWN_KERNEL, 0)),
        "its words are right"
    );
    assert_eq!(
        code(&[kernel(vec![p(1), n(7, 8)], [1; 3])], 5),
        Some(at(REFUSED_SIZES, 5)),
        "another size"
    );
    assert_eq!(
        code(&[kernel(vec![p(1)], [1; 3])], 0),
        Some(at(REFUSED_SIZES, 0)),
        "a slot too few"
    );
    let other = crate::backend::REFUSED_PTR_DEVICE;
    assert_eq!(
        code(&[kernel(vec![p(2), n(7, 4)], [1; 3])], 0),
        Some(at(other, 0)),
        "another device"
    );
    assert_eq!(
        code(&[kernel(vec![p(1), n(7, 4)], [1, 0, 1])], 0),
        Some(at(REFUSED_ZERO_GRID, 0)),
        "no item"
    );
    assert_eq!(
        code(&[right(), pick(n(32, 4))], 2),
        Some(at(REFUSED_MIXED, 3)),
        "a product after a kernel"
    );
    assert_eq!(
        code(&[coll(n(8, 8)), right()], 2),
        Some(at(REFUSED_MIXED, 2)),
        "a collective before a kernel"
    );
    let words = crate::backend::REFUSED_WORDS;
    assert_eq!(
        code(&[pick(p(1))], 4),
        Some(at(words, 4)),
        "a pointer for a product's rows"
    );
    assert_eq!(
        code(&[coll(p(1))], 4),
        Some(at(words, 4)),
        "a pointer for a collective's count"
    );
    assert_eq!(
        code(&[alone(n(8, 8))], 4),
        Some(at(REFUSED_COLLECTIVE_NO_COMM, 4)),
        "a collective that names no communicator would pass for a kernel in the order of a graph"
    );
    assert_eq!(
        code(&[on(pick(n(32, 4)))], 4),
        Some(at(REFUSED_COMM_NOT_COLLECTIVE, 4)),
        "a product that names one"
    );
    // A kernel's handle comes from a card alone, so of a kernel's launch the check itself is asked.
    assert_eq!(own_comm(&right()), Ok(()));
    assert_eq!(own_comm(&on(right())), Err(REFUSED_COMM_NOT_COLLECTIVE));
    assert!(
        matches!(ready(&[pick(n(32, 4))], 1, 0, &encodes_none), Ok(TakenOp::Pick(r)) if (r.pick, r.m) == (3, 32))
    );
    assert!(
        matches!(ready(&[coll(n(8, 8))], 1, 0, &encodes_none), Ok(TakenOp::Coll(c)) if c.count == 8)
    );
    assert!(
        matches!(ready(&[], 1, 0, &encodes_none), Ok(TakenOp::Kernels(ks)) if ks.is_empty()),
        "an op of no call"
    );
    // A refusal in a capture's third op counts the calls of the ops before it.
    let all = |ops: &[&[KernelCall]]| ready_ops(ops, 1, &encodes_none).err();
    let (one, two) = ([pick(n(32, 4))], [coll(n(8, 8))]);
    assert_eq!(
        all(&[&one, &two, &[right(), pick(n(32, 4))]]),
        Some(at(REFUSED_MIXED, 3)),
        "the fourth call"
    );
    assert_eq!(
        all(&[&one, &[coll(p(1))], &two]),
        Some(at(words, 1)),
        "the second call"
    );
    assert!(ready_ops(&[&one, &two, &one], 1, &encodes_none).is_ok_and(|ops| ops.len() == 3));
    // `pack` asks this same check, for the whole op.
    let asked = super::super::op_refusal(&[right(), pick(n(32, 4))], 1);
    assert_eq!(
        (asked, super::super::op_refusal(&[coll(n(8, 8))], 1)),
        (Some(at(REFUSED_MIXED, 1)), None)
    );
}

/// **A pick's six words become its run**: A, B, C = D, rows, workspace, and the workspace's size.
/// Negative controls: a pointer of another device, a row count that does not fit its width, and
/// five words.
#[test]
fn a_picks_words_become_its_run() {
    let p = |offset: u64| ResolvedWord::Ptr { device: 0, offset };
    let n4 = |value: i128| ResolvedWord::Scalar { value, width: 4 };
    let n8 = |value: i128| ResolvedWord::Scalar { value, width: 8 };
    let w = [
        p(0x1000),
        p(0x2000),
        p(0x3000),
        n4(32),
        ResolvedWord::Null,
        n8(0),
    ];
    let r = pick_run(7, &w, 0).expect("a run");
    assert_eq!(
        (r.pick, r.m, r.addrs, r.workspace, r.workspace_len),
        (7, 32, [0x1000, 0x2000, 0x3000, 0x3000], 0, 0)
    );
    assert!(pick_run(7, &w, 1).is_err(), "another device's operands");
    let wide = [
        p(0x1000),
        p(0x2000),
        p(0x3000),
        n4(0x1_0000_0000),
        ResolvedWord::Null,
        n8(0),
    ];
    assert!(pick_run(7, &wide, 0).is_err(), "a row count past its width");
    assert!(pick_run(7, &w[..5], 0).is_err(), "five words");
}

/// **A host read gives only bytes that it read.** Negative control: a reader that refuses gives
/// nothing, not zeros.
#[test]
fn a_host_read_gives_only_bytes_it_read() {
    assert_eq!(
        read_whole(3, |v| {
            v.copy_from_slice(&[1, 2, 3]);
            true
        }),
        Some(vec![1, 2, 3])
    );
    assert_eq!(read_whole(3, |_| false), None);
}
