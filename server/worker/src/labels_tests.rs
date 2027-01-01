//! A client that is told of its request is told of its own, and one that got none leaves nothing.
use super::*;

fn request() -> RequestWire {
    RequestWire {
        inputs: vec![],
        params: vec![],
        rule: 0,
        label: 9,
    }
}

fn labels() -> (Labels, RecordLog, CachedPromptTokens) {
    let log = RecordLog::new(|_| [0; 32], Box::new(|_| ()));
    let cached = CachedPromptTokens::default();
    let reports = RequestReports {
        log: Some(log.clone()),
        cached: Some(cached.clone()),
        own_text: None,
        greedy: None,
    };
    (Labels::new(reports), log, cached)
}

/// No two requests have the same label, whatever their clients wrote.
#[test]
fn each_request_has_another_label() {
    let labels = Labels::new(RequestReports::default());
    let given = [(); 3].map(|()| {
        let mut r = request();
        let _asked = labels.label(&mut r, false);
        r.label
    });
    assert_eq!(given, [0, 1, 2]);
}

/// **A client that goes without its answer leaves nothing**, and the ones after it still get their
/// own reports.
#[test]
fn one_that_goes_untold_silences_nobody() {
    let (labels, log, cached) = labels();
    let [mut first, mut second] = [request(), request()];
    let gone = labels.label(&mut first, false);
    let stays = labels.label(&mut second, false);
    drop(gone);
    assert_eq!((log.held(), cached.held()), (1, 1));
    // The session had let the first one in just before its client went.
    labels.admitted(first.label, 5);
    labels.admitted(second.label, 6);
    let of_second = stays.admitted().expect("reports are asked for");
    drop(cached.owes(5));
    cached.owes(6).say(crate::cached::First {
        tokens: 16,
        draft_counts: None,
    });
    log.let_in(5, 1);
    log.let_in(6, 1);
    assert_eq!(of_second.get(), Some(16));
    assert_eq!((log.held(), cached.held()), (0, 0));
}

/// **A request counts as waiting from the queue on until it is let in**, whichever of the two its
/// client's thread and the loop say first, and one that nobody lets in until its client goes.
#[test]
fn a_request_waits_from_the_queue_until_it_is_let_in() {
    let labels = Labels::new(RequestReports::default());
    let mut r = request();
    let first = labels.label(&mut r, false);
    assert_eq!(labels.queued(), 0, "it is not in the queue yet");
    first.asked();
    assert_eq!(labels.queued(), 1);
    labels.admitted(r.label, 5);
    assert_eq!(labels.queued(), 0, "it is let in");
    let second = labels.label(&mut r, false);
    labels.admitted(r.label, 6);
    second.asked();
    assert_eq!(
        labels.queued(),
        0,
        "it was let in before its client said so"
    );
    let third = labels.label(&mut r, false);
    third.asked();
    assert_eq!(labels.queued(), 1);
    drop((first, second, third));
    // The loop's word about one whose client is gone leaves nothing.
    labels.admitted(r.label, 7);
    assert_eq!((labels.queued(), labels.asking.read().0.len()), (0, 0));
}
