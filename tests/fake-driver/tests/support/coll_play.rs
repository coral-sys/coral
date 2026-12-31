//! **What a collective library is asked, call by call**: the same play on two pretend H100s with
//! the fake NCCL (`coll_calls_nccl.rs`) and on two pretend MI210s with the fake RCCL
//! (`coll_calls_rccl.rs`). It prints every call that reaches the library, so two builds of the
//! binding can be compared, and asserts what must hold for each: which calls reach it, in which
//! order, and which are refused before. Each vendor's play ends with a look at what is loaded that
//! fails, which is the process's, so each runs in a process of its own.

use coral_backend_gpu::backend::vendor::VendorDriver;
use coral_backend_gpu::device::comm::Collectives;
use coral_backend_gpu::device::Gpu;
use coral_driver_ffi::gpu::{CollCall, CollOp, RankOf};
use coral_ffi_fakes::recorder::{take_calls, Call};

const BF16: i32 = 9;
/// Elements of a call, and the bytes of a rank's memory.
const COUNT: usize = 16;
const ROOM: usize = 4096;

/// The calls that reached the library or the stream since the last question, printed under `what`.
fn told(what: &str) -> Vec<Call> {
    let calls: Vec<_> = take_calls()
        .into_iter()
        .filter(|c| !matches!(c, Call::Malloc(..) | Call::EventQuery { .. }))
        .collect();
    for c in &calls {
        println!("CALL {what}: {c:?}");
    }
    if calls.is_empty() {
        println!("CALL {what}: none");
    }
    calls
}

pub fn play<V: VendorDriver>(c: &Collectives<V>, gpus: [Gpu<V>; 2]) {
    let [mut a, mut b] = gpus;
    let at = [&mut a, &mut b].map(|g| g.alloc(ROOM).expect("memory"));
    told("open");
    println!(
        "SAYS {:?} {} {:?}",
        c.settings().env,
        c.world(),
        c.settings().types
    );
    let id = c.unique_id().expect("an id");
    let rank = |rank| RankOf { rank, nranks: 2 };
    let outside = a.join_comm(c, &id, RankOf { rank: 2, nranks: 2 }).err();
    println!("SAYS a rank outside its group: {outside:?}");
    assert!(outside.is_some() && told("a rank outside its group").is_empty());
    let comms = [
        a.join_comm(c, &id, rank(0)).expect("rank 0"),
        b.join_comm(c, &id, rank(1)).expect("rank 1"),
    ];
    assert_eq!(
        told("two joins")
            .iter()
            .filter(|x| matches!(x, Call::CommInit(_)))
            .count(),
        2
    );

    // Rank 0 makes every call, both ends of a pair among them. Rank 1's first call is left for the
    // look that fails.
    let ops = [
        CollOp::AllReduceSum,
        CollOp::AllGather,
        CollOp::Broadcast { root: 0 },
        CollOp::ReduceScatterSum,
        CollOp::SendRecv { src: 0, dst: 1 },
        CollOp::SendRecv { src: 1, dst: 0 },
    ];
    for op in ops {
        for record in [false, true] {
            let call = CollCall {
                op,
                send: at[0],
                recv: at[0] + (ROOM / 2) as u64,
                count: COUNT,
                dtype: BF16,
            };
            let made = a.collective(0, c, &comms[0], call, record);
            println!(
                "SAYS {op:?} record {record}: {:?}",
                made.map(|t| t.is_some())
            );
            let halves = told(&format!("{op:?} record {record}"));
            let halves = halves.iter().filter(|x| matches!(x, Call::Coll(_))).count();
            assert_eq!(halves, 1, "{op:?}: the rank's half");
        }
    }
    // A type that no call here has.
    let odd = CollCall {
        op: CollOp::AllReduceSum,
        send: at[0],
        recv: at[0],
        count: COUNT,
        dtype: 77,
    };
    println!(
        "SAYS a type of none: {:?}",
        a.collective(0, c, &comms[0], odd, false).err()
    );
    assert!(
        told("a type of none").is_empty(),
        "refused before the library"
    );
    let [first, kept] = comms;

    // From here on the environment is not the one that the library was opened under.
    std::env::set_var("NCCL_CORAL_TEST", "1");
    let sum = CollCall {
        op: CollOp::AllReduceSum,
        send: at[1],
        recv: at[1],
        count: COUNT,
        dtype: BF16,
    };
    let looked = b.collective(0, c, &kept, sum, false).err();
    println!("SAYS the first call whose look fails: {looked:?}");
    assert!(looked.is_some());
    assert!(
        told("the first call whose look fails")
            .iter()
            .any(|x| matches!(x, Call::Coll(_))),
        "the look comes after the call"
    );
    println!(
        "SAYS the next: {:?}",
        b.collective(0, c, &kept, sum, false).err()
    );
    assert!(!told("the call after a failed look")
        .iter()
        .any(|x| matches!(x, Call::Coll(_))));
    let id = c.unique_id();
    println!("SAYS an id after a failed look: {id:?}");
    assert!(id.is_err());
    let late = b.join_comm(c, &[5; 128], rank(1)).err();
    println!("SAYS a join after a failed look: {late:?}");
    assert!(
        late.is_some()
            && !told("a join after a failed look")
                .iter()
                .any(|x| matches!(x, Call::CommInit(_)))
    );
    println!(
        "SAYS the ends: {:?}",
        [
            a.end_comm(first).err().map(|(why, _)| why),
            b.end_comm(kept).err().map(|(why, _)| why)
        ]
    );
    let ends = told("the ends");
    assert!(ends.iter().any(|x| matches!(x, Call::CommEnd(_))));
}
