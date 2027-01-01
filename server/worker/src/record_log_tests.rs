//! A request's line has the digest of its own input and the number under which it was admitted, in
//! whichever order the answers come, and a refused request takes no number from the one after it.
use super::*;
use coral_runtime_requests::{IntKind, NamedTensorWire, TensorCodecWire, TensorDataWire};

fn asks(token: u8, label: u64) -> RequestWire {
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

/// A log whose digest is the first byte 32 times, and a function that gives the lines that it
/// wrote.
fn log() -> (RecordLog, impl Fn() -> Vec<String>) {
    let lines = Arc::new(Mutex::new(Vec::new()));
    let to = Arc::clone(&lines);
    let line = Box::new(move |l: &str| to.lock().expect("no panic").push(l.to_string()));
    (RecordLog::new(|b| [b[0]; 32], line), move || {
        lines.lock().expect("no panic").clone()
    })
}

#[test]
fn each_request_gets_the_digest_of_its_own_input() {
    let (log, lines) = log();
    for (label, token) in (0..).zip([0xaa, 0xbb, 0xcc]) {
        log.asks(&asks(token, label));
    }
    // The session refused the second, and admitted the others as 7 and 8. The second client has no
    // answer yet, and that delays nobody.
    for (label, number, tokens) in [(0, 7, 3), (2, 8, 4)] {
        log.admitted(label, number);
        log.let_in(number, tokens);
    }
    assert_eq!(
        lines(),
        ["REQ 7 aaaaaaaaaaaaaaaa 3", "REQ 8 cccccccccccccccc 4"]
    );
    assert_eq!(log.held(), 1);
    log.refused(1);
    assert_eq!((lines().len(), log.held()), (2, 0));
}

#[test]
fn an_untested_driver_has_a_line_of_its_own() {
    let (log, lines) = log();
    log.untested_driver("595.45.04");
    assert_eq!(
        lines(),
        ["UNTESTED-DRIVER 595.45.04 outside the tested guarantee"]
    );
}

/// Two runs with exchanged inputs have the same `REC` lines and different `REQ` lines.
#[test]
fn exchanged_inputs_are_told_apart() {
    let run = |tokens: [u8; 2]| {
        let (log, lines) = log();
        for (n, w) in (0..).zip(tokens) {
            log.asks(&asks(w, n));
            log.admitted(n, n);
            log.let_in(n, 1);
        }
        let part = |id, input| Portion {
            id,
            input,
            steps: 1,
            request_slot: 0,
            pages: 0,
        };
        log.sent(InvocationIdWire(0), 2, &[part(0, Some(0)), part(1, None)]);
        lines()
    };
    let (one, two) = (run([1, 2]), run([2, 1]));
    assert_eq!(
        (&one[2], &two[2]),
        (&"REC 0 2 0:0:1 1:w:1".to_string(), &one[2])
    );
    assert_ne!(one[..2], two[..2]);
    assert_eq!(one, run([1, 2]));
}

/// **A batched request says where it goes on**: `w` for one that goes on from a token that the
/// model made, and a piece of a prompt names its first token. A part that ran for nothing has a
/// line of its own.
#[test]
fn a_batched_request_says_where_it_goes_on() {
    let (log, lines) = log();
    let part = |id, input| Portion {
        id,
        input,
        steps: 1,
        request_slot: 0,
        pages: 0,
    };
    log.sent(
        InvocationIdWire(3),
        2,
        &[part(5, None), part(6, None), part(7, Some(4))],
    );
    log.dropped(Some(InvocationIdWire(3)), 6);
    assert_eq!(lines(), ["REC 3 2 5:w:1 6:w:1 7:4:1", "DROP 3 6"]);
}

/// A log whose reader is gone, as with a closed standard error, loses its lines and nothing else.
#[test]
fn a_line_that_cannot_be_written_is_lost() {
    struct Closed;
    impl std::io::Write for Closed {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::ErrorKind::BrokenPipe.into())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Err(std::io::ErrorKind::BrokenPipe.into())
        }
    }
    let log = RecordLog::to(|b| [b[0]; 32], Closed);
    log.asks(&asks(1, 0));
    log.admitted(0, 0);
    log.let_in(0, 1);
    log.sent(InvocationIdWire(0), 2, &[]);
}

#[test]
fn a_record_has_its_pages_and_its_end() {
    let (log, lines) = log();
    let requests = || [(7, &[3, 1, 12][..]), (9, &[][..])].into_iter();
    log.window_pages(InvocationIdWire(5), None, requests());
    log.window_pages(InvocationIdWire(5), Some(StoreIdWire(2)), requests());
    log.back(InvocationIdWire(5));
    assert_eq!(
        lines(),
        ["WIN 5 7:3,1,12 9:", "WIN 5 store2 7:3,1,12 9:", "BACK 5"]
    );
}
