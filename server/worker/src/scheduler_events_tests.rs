//! Tests for [`SchedulerEvents`] and [`BatchedRequestWent`]: the lines of the record log, the
//! reports of cached prompt tokens, the counters, and the order of requests when one is rejected at
//! once.
use super::*;
use crate::counts::line;
use coral_runtime_requests::{IntKind, NamedTensorWire, RequestWire, TensorCodecWire, TensorDataWire};
use std::sync::Mutex;

fn req_wire(token: u8, label: u64) -> RequestWire {
    let data = TensorDataWire {
        codec: TensorCodecWire::Int(IntKind::U32),
        shape: vec![1],
        bytes: vec![token, 0, 0, 0],
    };
    RequestWire {
        inputs: vec![NamedTensorWire {
            name: "token".into(),
            data,
        }],
        params: vec![],
        rule: 0,
        label,
    }
}

fn req_id(number: u64) -> ReqIdWire {
    ReqIdWire { session: 1, number }
}

fn make_log() -> (RecordLog, impl Fn() -> Vec<String>) {
    let lines = Arc::new(Mutex::new(Vec::new()));
    let to = Arc::clone(&lines);
    let log = RecordLog::new(
        |b| [b[0]; 32],
        Box::new(move |l| to.lock().expect("no panic").push(l.to_string())),
    );
    (log, move || lines.lock().expect("no panic").clone())
}

#[test]
fn record_log_writes_req_rec_and_drop_and_skips_requests_left_out() {
    let (log, lines) = make_log();
    for (token, label, number) in [(0xaa, 0, 5), (0xbb, 1, 6)] {
        log.asks(&req_wire(token, label));
        log.admitted(label, number);
    }
    let mut seen = SchedulerEvents::new(64, 0, &[]).with_record_log(log.clone());
    seen.let_in(req_id(5), 20);
    seen.let_in(req_id(6), 4);

    // The first 16 of the 20 prompt tokens of request 5. Request 6 is left out (`take` is 0).
    let requests = [
        BatchedRequestWent::of(req_id(5), 0, 20, 16),
        BatchedRequestWent::of(req_id(6), 0, 4, 0),
    ]
    .into_iter()
    .flatten();
    seen.went(InvocationIdWire(1), 2, requests);
    // The last 4 prompt tokens of request 5, and the whole prompt of request 6.
    let requests = [
        BatchedRequestWent::of(req_id(5), 16, 20, 4),
        BatchedRequestWent::of(req_id(6), 0, 4, 4),
    ]
    .into_iter()
    .flatten();
    seen.went(InvocationIdWire(2), 3, requests);
    // Decode step: both go on from a token that the model made.
    let requests = [
        BatchedRequestWent::of(req_id(5), 20, 20, 1),
        BatchedRequestWent::of(req_id(6), 4, 4, 1),
    ];
    seen.went(InvocationIdWire(3), 1, requests.into_iter().flatten());
    seen.dropped_batched_request(Some(InvocationIdWire(3)), req_id(6));

    assert_eq!(
        lines(),
        [
            "REQ 5 aaaaaaaaaaaaaaaa 20",
            "REQ 6 bbbbbbbbbbbbbbbb 4",
            "REC 1 2 5:0:16",
            "REC 2 3 5:16:4 6:0:4",
            "REC 3 1 5:w:1 6:w:1",
            "DROP 3 6",
        ]
    );
}

#[test]
fn cached_prompt_tokens_are_reported_with_the_first_batch_once_and_released_on_drop() {
    let cached = CachedPromptTokens::default();
    let mut seen = SchedulerEvents::new(64, 0, &[]).with_cached_prompt_tokens(cached.clone());

    let [s0, s1, s2] = [0, 1, 2].map(|label| {
        let receiver = cached.asks(label);
        cached.admitted(label, 10 + label);
        receiver
    });
    seen.let_in(req_id(10), 20);
    seen.let_in(req_id(11), 32);
    seen.let_in(req_id(12), 8);

    // Request 10 starts with nothing cached, request 11 after 16 cached prompt tokens, and request
    // 12 leaves before it runs.
    seen.went(
        InvocationIdWire(1),
        0,
        [
            BatchedRequestWent::of(req_id(10), 0, 20, 20).expect("active"),
            BatchedRequestWent::of(req_id(11), 16, 32, 16).expect("active"),
        ],
    );
    seen.dropped(req_id(12));
    // Later batches must not change the reported number.
    seen.went(
        InvocationIdWire(2),
        0,
        [
            BatchedRequestWent::of(req_id(10), 20, 20, 1).expect("active"),
            BatchedRequestWent::of(req_id(11), 32, 32, 1).expect("active"),
        ],
    );
    seen.dropped(req_id(10));
    seen.dropped(req_id(11));

    assert_eq!((s0.get(), s1.get(), s2.get()), (Some(0), Some(16), None));
    assert_eq!(cached.held(), 0);
    let counts = seen.counts();
    let of = |n: &std::sync::atomic::AtomicU64| n.load(Ordering::Relaxed);
    // Request 12 is in neither number: no batch ran it.
    assert_eq!(
        (of(&counts.prompt_tokens), of(&counts.cached_prompt_tokens)),
        (20 + 32, 16)
    );
}

#[test]
fn counts_reflect_batches_put_off_refused_unserved_and_held_most() {
    let mut seen = SchedulerEvents::new(40, 0, &[]);
    seen.let_in(req_id(1), 12);
    seen.went(
        InvocationIdWire(1),
        0,
        [BatchedRequestWent::of(req_id(1), 0, 12, 12).expect("active")],
    );
    seen.held_most(7);
    seen.held_most(3);
    seen.put_off("ClientsFull");
    seen.refused("NotCompleted");
    seen.unserved();
    seen.pages_evicted(2);
    seen.pages_evicted(3);

    let text = line(&seen.counts().list(), "test");
    assert!(text.contains("records_sent=1"), "{text}");
    assert!(text.contains("records_refused[NotCompleted]=1"), "{text}");
    assert!(text.contains("records_put_off[ClientsFull]=1"), "{text}");
    assert!(text.contains("pages_held_most=7"), "{text}");
    assert!(text.contains("pages=40"), "{text}");
    assert!(text.contains("prompt_tokens=12"), "{text}");
    assert!(text.contains("requests_unserved=1"), "{text}");
    assert!(text.contains("cache_pages_let_go=5"), "{text}");
}

#[test]
fn a_rejected_request_has_its_line_and_the_next_one_its_own() {
    // A request that is rejected at once (`fits_whole_pool`) still calls `let_in` and `dropped`, so
    // the next request keeps its own digest.
    let (log, lines) = make_log();
    for (token, label, number) in [(0x11, 0, 1), (0x22, 1, 2)] {
        log.asks(&req_wire(token, label));
        log.admitted(label, number);
    }
    let mut seen = SchedulerEvents::new(10, 0, &[]).with_record_log(log.clone());
    seen.let_in(req_id(1), 200);
    seen.unserved();
    seen.dropped(req_id(1));
    seen.let_in(req_id(2), 8);
    assert_eq!(
        lines(),
        ["REQ 1 1111111111111111 200", "REQ 2 2222222222222222 8"]
    );
    assert_eq!(seen.counts().unserved.load(Ordering::Relaxed), 1);
}
