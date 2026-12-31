//! Tests of the device that need no GPU.
use super::*;

/// **A GPU opens only inside its lease job**: the lease equal to the job id passes. Negative
/// controls: no lease, an empty lease, a lease of another job, and a lease with no job id are each
/// refused, naming why.
#[test]
fn the_lease_must_name_this_job() {
    assert!(lease_refusal(Some("625803"), Some("625803")).is_none());
    assert!(matches!(
        lease_refusal(None, Some("625803")),
        Some(DeviceOpenRefusal::NoLease)
    ));
    assert!(matches!(
        lease_refusal(Some(""), Some("625803")),
        Some(DeviceOpenRefusal::NoLease)
    ));
    assert!(matches!(
        lease_refusal(Some("625803"), Some("625804")),
        Some(DeviceOpenRefusal::OtherJob { ref lease, job: Some(ref j) }) if lease == "625803" && j == "625804"
    ));
    assert!(matches!(
        lease_refusal(Some("625803"), None),
        Some(DeviceOpenRefusal::OtherJob { job: None, .. })
    ));
}

/// **A kernel is its digest, entry, block, shared memory and cluster together**: by its digest
/// alone, another entry of one code object would get the first kernel. Negative controls: a second
/// entry of one code object, and the same entry with another block, with other shared memory and in
/// a cluster, are each another kernel; the same five find the first load.
#[test]
fn a_kernel_is_keyed_by_digest_entry_block_and_shared_memory() {
    let key = |name: &str, block: [u32; 3], smem: u32| KernelKey {
        digest: [7; 32],
        name: name.as_bytes().to_vec(),
        block,
        shared_mem_bytes: smem,
        cluster: NO_CLUSTER,
    };
    let mut t = HashMap::new();
    t.insert(key("rms_norm", [256, 1, 1], 0), 1);
    assert_eq!(t.get(&key("rms_norm", [256, 1, 1], 0)), Some(&1));
    assert_eq!(
        t.get(&key("silu_mul", [256, 1, 1], 0)),
        None,
        "another entry of the same object"
    );
    assert_eq!(
        t.get(&key("rms_norm", [512, 1, 1], 0)),
        None,
        "another block"
    );
    assert_eq!(
        t.get(&key("rms_norm", [256, 1, 1], 4096)),
        None,
        "other shared memory"
    );
    let paired = KernelKey {
        cluster: [2, 1, 1],
        ..key("rms_norm", [256, 1, 1], 0)
    };
    assert_eq!(t.get(&paired), None, "launched in a cluster");
    t.insert(key("silu_mul", [256, 1, 1], 0), 2);
    assert_eq!(
        (
            t.get(&key("rms_norm", [256, 1, 1], 0)),
            t.get(&key("silu_mul", [256, 1, 1], 0))
        ),
        (Some(&1), Some(&2))
    );
}

/// **A ticket belongs to its device's runtime**: a ticket of GPU 1, of another vendor's GPU 0, or
/// of another runtime over GPU 1 (another handle) is not this one's (every device call refuses it);
/// its own is.
#[test]
fn a_ticket_of_another_device_is_not_this_ones() {
    let t = Ticket {
        ordinal: 1,
        slot: 0,
        stream: 0,
        serial: 7,
    };
    assert!(!t.is_of(0, 7), "another ordinal");
    assert!(
        !t.is_of(1, 8),
        "another runtime over the same device, or another vendor's GPU of this ordinal"
    );
    assert!(t.is_of(1, 7));
}

/// **A pinned set read from its list**: (path, bytes, pin) under its root. Negative controls: a
/// file off its pin (by name), a line with no pin, a missing file (by its line), a list of another
/// form and an empty list.
#[test]
fn a_pinned_set_reads_from_its_list_and_names_a_file_off_its_pin() {
    use libs::read_pinned;
    let root = std::env::temp_dir().join(format!("simt-read-pinned-{}", std::process::id()));
    std::fs::create_dir_all(root.join("so")).unwrap();
    std::fs::write(root.join("so/a.so"), b"alpha").unwrap();
    std::fs::write(root.join("so/b.so"), b"beta").unwrap();
    let hex = |b: &[u8]| {
        coral_tcb::digest::sha256(b)
            .iter()
            .map(|x| format!("{x:02x}"))
            .collect::<String>()
    };
    let list = format!("so/a.so {}\nso/b.so {}\n", hex(b"alpha"), hex(b"beta"));
    let files = read_pinned(&list, &root).unwrap();
    assert_eq!(files.len(), 2);
    assert_eq!(
        (files[0].0.as_str(), files[0].1.as_slice()),
        ("so/a.so", &b"alpha"[..])
    );
    let why = |list: &str| read_pinned(list, &root).unwrap_err();
    assert_eq!(
        why(&list.replace(&hex(b"beta"), &hex(b"not beta"))),
        "files off their pin: [\"so/b.so\"]"
    );
    assert!(why("so/a.so\n").contains("line 1"));
    assert!(why(&format!("so/c.so {}\n", hex(b"x"))).contains("so/c.so"));
    assert!(
        why(list.trim_end()).contains("not of the form"),
        "no newline at the end"
    );
    assert!(why("").contains("not of the form"), "an empty list");
    std::fs::remove_dir_all(&root).unwrap();
}

/// **A collective's key holds the call and all that its library was opened under.** Controls:
/// another call, element type, group size or value of a variable gives another key; a type that the
/// settings do not list, or that no key can hold, has none.
#[test]
fn a_collectives_key_names_its_call_and_its_librarys_settings() {
    use super::comm::{coll_code, CollSettings};
    use coral_driver_ffi::gpu::CollOp;
    let env = vec![
        ("A_LIST".to_string(), Some("ring".to_string())),
        ("B_SIZE".to_string(), None),
    ];
    let under = CollSettings {
        world: 2,
        env: env.clone(),
        types: vec![7, 9, 300],
    };
    let ar = coll_code(CollOp::AllReduceSum, 9, &under).expect("a listed type");
    assert_eq!(
        (ar.op, ar.dtype, ar.world, ar.peers.as_slice(), &ar.env),
        (0, 9, 2, &[][..], &env)
    );
    assert_eq!(
        coll_code(CollOp::Broadcast { root: 1 }, 9, &under)
            .expect("listed")
            .peers,
        vec![1]
    );
    assert_eq!(
        coll_code(CollOp::SendRecv { src: 0, dst: 1 }, 9, &under)
            .expect("listed")
            .peers,
        vec![0, 1]
    );
    let key = |op, dtype, under: &CollSettings| {
        coll_code(op, dtype, under).map(|c| crate::key::coll_code_key(&c))
    };
    let own = key(CollOp::AllReduceSum, 9, &under);
    assert!(own
        .as_ref()
        .is_some_and(|k| crate::key::tests::validate(k).is_ok()));
    assert_ne!(key(CollOp::AllGather, 9, &under), own);
    assert_ne!(key(CollOp::AllReduceSum, 7, &under), own);
    assert_eq!(
        key(CollOp::AllReduceSum, 4, &under),
        None,
        "a type that is not listed"
    );
    assert_eq!(
        key(CollOp::AllReduceSum, 300, &under),
        None,
        "a type past a key's byte"
    );
    for (at, (name, _)) in env.iter().enumerate() {
        let mut other = under.clone();
        other.env[at].1 = Some("x".into());
        assert_ne!(key(CollOp::AllReduceSum, 9, &other), own, "{name}");
    }
    assert_ne!(
        key(CollOp::AllReduceSum, 9, &CollSettings { world: 3, ..under }),
        own,
        "another size"
    );
}

/// **A failed wait at close frees nothing**: the device's runtime drops before its allocations and
/// host slots (`Owned`), so the guard of `coral_driver_ffi` acts before any of them is freed: a
/// failed wait marks the device abandoned, and every allocation dropped after that is leaked (its
/// own control is `teardown_with_failed_sync_frees_nothing`). Here stand-ins record the order: a
/// runtime that marks the device abandoned when its wait fails, and allocations that count a free
/// unless it is. Negative controls: a wait that succeeds frees each allocation once; and the wrong
/// order, allocations first, frees them all before the failed wait.
#[test]
fn a_failed_wait_at_close_frees_nothing() {
    use std::cell::Cell;
    std::thread_local! {
        static WAIT_FAILS: Cell<bool> = const { Cell::new(false) };
        static ABANDONED: Cell<bool> = const { Cell::new(false) };
        static FREES: Cell<usize> = const { Cell::new(0) };
    }
    /// A runtime whose drop waits, and marks the device abandoned when the wait fails.
    struct Rt;
    impl Drop for Rt {
        fn drop(&mut self) {
            if WAIT_FAILS.with(Cell::get) {
                ABANDONED.with(|a| a.set(true));
            }
        }
    }
    /// An allocation whose drop frees it unless the device was abandoned.
    struct Alloc;
    impl Drop for Alloc {
        fn drop(&mut self) {
            if !ABANDONED.with(Cell::get) {
                FREES.with(|f| f.set(f.get() + 1));
            }
        }
    }
    let reset = |fails: bool| {
        WAIT_FAILS.with(|w| w.set(fails));
        ABANDONED.with(|a| a.set(false));
        FREES.with(|f| f.set(0));
    };
    let frees = || FREES.with(Cell::get);
    reset(true);
    drop(Owned {
        rt: Rt,
        buffers: vec![Alloc, Alloc],
        host: vec![Alloc],
    });
    assert_eq!(frees(), 0, "a failed wait, then a free");
    reset(false);
    drop(Owned {
        rt: Rt,
        buffers: vec![Alloc, Alloc],
        host: vec![Alloc],
    });
    assert_eq!(
        frees(),
        3,
        "a wait that succeeds frees each allocation once"
    );
    /// The wrong order: allocations first, then the runtime.
    struct AllocationsFirst {
        _buffers: Vec<Alloc>,
        _host: Vec<Alloc>,
        _rt: Rt,
    }
    reset(true);
    drop(AllocationsFirst {
        _buffers: vec![Alloc, Alloc],
        _host: vec![Alloc],
        _rt: Rt,
    });
    assert_eq!(
        frees(),
        3,
        "allocations dropped before the runtime are freed before the failed wait"
    );
}

/// **A failed call that can queue work may be in flight; simt's own refusal before it is not**: a
/// stream wait, a kernel launch, a copy, a graph launch, a BLASLt product or a collective whose
/// vendor or binding returns an error counts as possibly queued (no vendor text says an error means
/// nothing went). Control: simt's own refusals before the call (negative codes) for a launch, a
/// wait, a pick and a collective are not.
#[test]
fn a_failed_queuing_call_is_in_flight_unless_simt_refused_it() {
    use crate::backend::{REFUSED_COMM, REFUSED_KERNEL_SIZES, REFUSED_PICK_ROWS, REFUSED_TICKET};
    assert!(
        queuing_failed(VendorError::INVALID_VALUE).in_flight,
        "a binding's code 1 out of matmul_call or run_coll"
    );
    assert!(
        queuing_failed(VendorError::check(700).unwrap_err()).in_flight,
        "a vendor status"
    );
    assert!(
        !queuing_failed(own_refusal(REFUSED_PICK_ROWS)).in_flight,
        "BLASLt: simt refused before the library"
    );
    assert!(
        !queuing_failed(own_refusal(REFUSED_COMM * 1000 - 1)).in_flight,
        "RCCL: simt refused before the library"
    );
    assert!(
        queuing_failed(VendorError::check(1).unwrap_err()).in_flight,
        "a kernel launch's or a stream wait's vendor error"
    );
    assert!(
        !queuing_failed(own_refusal(REFUSED_KERNEL_SIZES)).in_flight,
        "a launch simt refused before the vendor"
    );
    assert!(
        !queuing_failed(own_refusal(REFUSED_TICKET)).in_flight,
        "a wait simt refused before the vendor"
    );
}

/// A slot has one holder. `here` has one candidate for a type without `Clone`, and two for one with
/// it, which makes the call ambiguous: a slot that derives `Clone` (or `Copy`) does not compile
/// here.
const _: fn() = || {
    trait NoClone<A> {
        fn here() {}
    }
    impl<T: ?Sized> NoClone<()> for T {}
    impl<T: Clone> NoClone<u8> for T {}
    <HostSlot as NoClone<_>>::here();
    <crate::backend::SimtSlot as NoClone<_>>::here();
};
