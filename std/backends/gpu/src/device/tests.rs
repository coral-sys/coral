//! Tests of the device that need no GPU.
use super::*;
use std::ffi::{OsStr, OsString};
use std::os::unix::ffi::OsStrExt;

/// What the lease's look says, in one word a row of its table, and what it tells the caller.
fn looked(lease: Option<&OsStr>, job: Option<&OsStr>, require: Option<&OsStr>) -> (String, String) {
    let Some(why) = lease_refusal(lease, job, require) else {
        return ("opens".into(), String::new());
    };
    let row = match &why {
        DeviceOpenRefusal::NoLease { .. } => "not given".into(),
        DeviceOpenRefusal::OtherJob { job: Some(_), .. } => "another job's".into(),
        DeviceOpenRefusal::OtherJob { job: None, .. } => "no job".into(),
        DeviceOpenRefusal::LeaseRequired => "required".into(),
        DeviceOpenRefusal::LeaseMalformed { name, .. } => format!("malformed {name}"),
        DeviceOpenRefusal::Ffi(e) => format!("the driver's: {e}"),
    };
    (row, why.to_string())
}

/// **When a GPU may be opened, the whole table**: on hardware of one's own, where neither a lease
/// nor a job is named, unless a lease is required; and in a job whose id the lease is. Every other
/// row is refused by its own name, and the words say which variables are set.
#[test]
fn the_lease_table() {
    let word = |s: &'static str| Some(OsStr::new(s));
    for (lease, job, off, on) in [
        (None, None, "opens", "required"),
        (None, word("17"), "not given", "not given"),
        (word("17"), word("17"), "opens", "opens"),
        (word("local"), word("local"), "opens", "opens"),
        (word("16"), word("17"), "another job's", "another job's"),
        (word("170"), word("17"), "another job's", "another job's"),
        (word("16"), None, "no job", "no job"),
    ] {
        for (require, want) in [(None, off), (word("0"), off), (word("1"), on)] {
            let (row, said) = looked(lease, job, require);
            assert_eq!(row, want, "{lease:?} {job:?} {require:?}: {said}");
            if row != "opens" {
                assert!(said.contains(LEASE_ENV) && said.contains(JOB_ENV), "{said}");
                assert_eq!(
                    said.ends_with("set both to one word"),
                    row == "required",
                    "{said}"
                );
                for set in [lease, job].into_iter().flatten().filter_map(OsStr::to_str) {
                    assert!(said.contains(&format!(" is {set}")), "{set}: {said}");
                }
            }
        }
    }
}

/// **A variable that is set to no word is refused, and never read as unset**: as unset, it would
/// open a GPU. Each such value, in the lease, in the job and in both, whether a lease is required
/// or not; and every value of the third variable but `0` and `1`.
#[test]
fn a_malformed_variable_of_the_lease_is_refused() {
    let good = OsStr::new("17");
    let (blank, high) = ("1\u{a0}7", OsStr::from_bytes(b"17\xff"));
    let bad = ["", " ", "17 ", " 17", "1 7", "17\n", "\t", "1\u{0}7", blank].map(OsStr::new);
    for value in bad.into_iter().chain([high]) {
        for require in [None, Some(OsStr::new("0")), Some(OsStr::new("1"))] {
            for (lease, job, name) in [
                (Some(value), None, LEASE_ENV),
                (Some(value), Some(good), LEASE_ENV),
                (None, Some(value), JOB_ENV),
                (Some(good), Some(value), JOB_ENV),
                (Some(value), Some(value), JOB_ENV),
            ] {
                let (row, said) = looked(lease, job, require);
                assert_eq!(row, format!("malformed {name}"), "{lease:?} {job:?}");
                assert!(
                    said.starts_with(&format!("{name} is set to {value:?}")),
                    "{said}"
                );
            }
        }
    }
    let ways = ["", " ", "yes", "true", "01", "2", "1 ", "0\n"].map(OsStr::new);
    for value in ways.into_iter().chain([high]) {
        for (lease, job) in [(None, None), (Some(good), Some(good))] {
            let (row, said) = looked(lease, job, Some(value));
            assert_eq!(row, format!("malformed {REQUIRE_LEASE_ENV}"), "{value:?}");
            assert!(
                said.starts_with(&format!("{REQUIRE_LEASE_ENV} is {value:?}")),
                "{said}"
            );
        }
    }
}

/// **The rule on the lines that the launcher is tested on too** (`lease_cases.txt`), since it holds
/// the same rule in a language of its own.
#[test]
fn the_lease_cases_that_the_launcher_shares() {
    let value = |word: &str| -> Option<OsString> {
        let mut pieces = word.strip_prefix('=')?.split('%');
        let mut bytes = pieces.next().unwrap_or_default().as_bytes().to_vec();
        for piece in pieces {
            bytes.push(u8::from_str_radix(&piece[..2], 16).unwrap());
            bytes.extend_from_slice(&piece.as_bytes()[2..]);
        }
        Some(OsStr::from_bytes(&bytes).to_owned())
    };
    let lines = include_str!("lease_cases.txt").lines();
    let mut asked = 0;
    for line in lines.filter(|l| !l.starts_with('#')) {
        let words: Vec<&str> = line.split(' ').collect();
        let [lease, job, require, want] = words[..] else {
            panic!("no case: {line}")
        };
        let (lease, job, require) = (value(lease), value(job), value(require));
        let row = looked(lease.as_deref(), job.as_deref(), require.as_deref()).0;
        let row = row.replace("malformed ", "malformed:").replace("'s", "s");
        assert_eq!(row.replace(' ', "-"), want, "{line}");
        asked += 1;
    }
    assert!(asked > 100, "{asked} cases");
}

/// **A build that tries things on a card needs a lease whatever the variable says**; any other
/// build takes what is set.
#[test]
fn a_build_for_trials_on_a_card_needs_a_lease() {
    for set in [None, Some("0"), Some("1"), Some("yes")] {
        let set = set.map(OsString::from);
        assert_eq!(lease::required(true, set.clone()), Some("1".into()));
        assert_eq!(lease::required(false, set.clone()), set);
    }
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
