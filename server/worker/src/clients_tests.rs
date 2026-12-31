//! Which client sleeps under which number, and what a stream counts as its client reads.
use super::*;
use std::sync::atomic::AtomicUsize;
use std::task::Wake;

#[derive(Default)]
struct Woken(AtomicUsize);

impl Wake for Woken {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::AcqRel);
    }
}

fn sleeper() -> (Arc<Woken>, Waker) {
    let woken = Arc::<Woken>::default();
    (Arc::clone(&woken), woken.into())
}

/// The session gives the number back while it is still being told of it: the waker is already
/// there.
#[test]
fn a_number_given_back_at_once_wakes_its_client() {
    let clients = Arc::<Clients>::default();
    let (woken, w) = sleeper();
    Place::new(&clients).sleep(w, |n| clients.wake(n));
    assert_eq!(woken.0.load(Ordering::Acquire), 1);
}

/// Each stream has a number of its own, a client is woken once for each time it sleeps, and a
/// dropped stream leaves nothing behind.
#[test]
fn each_client_is_woken_by_its_own_number() {
    let clients = Arc::<Clients>::default();
    let places = [(); 3].map(|()| Place::new(&clients));
    let sleepers = [(); 3].map(|()| sleeper());
    let mut numbers = Vec::new();
    for (p, (_, w)) in places.iter().zip(&sleepers) {
        p.sleep(w.clone(), |n| numbers.push(n));
    }
    clients.wake_all([numbers[1], numbers[1], WaitingClient(99)]);
    let woken = || {
        sleepers
            .iter()
            .map(|(w, _)| w.0.load(Ordering::Acquire))
            .collect::<Vec<_>>()
    };
    assert_eq!(woken(), [0, 1, 0]);
    let [first, _, _] = places;
    drop(first);
    clients.wake(numbers[0]);
    assert_eq!(woken(), [0, 1, 0]);
    assert_eq!(clients.lock().len(), 1, "only the third sleeps");
}

/// The system suspended a client's thread while it held the map: whoever wakes another client goes
/// on, and that one is woken the next time.
#[test]
fn a_client_that_sleeps_at_its_place_holds_up_nobody() {
    let clients = Arc::<Clients>::default();
    let (woken, w) = sleeper();
    let place = Place::new(&clients);
    let mut number = WaitingClient(0);
    place.sleep(w, |n| number = n);
    let busy = clients.lock();
    clients.wake_all([number]);
    assert!(!clients.wake_owed() && woken.0.load(Ordering::Acquire) == 0);
    drop(busy);
    assert!(clients.wake_owed() && clients.wake_owed());
    assert_eq!(woken.0.load(Ordering::Acquire), 1);
}

/// The same at the server's end: whoever wakes everybody gives up after a while, and says so.
#[test]
fn a_client_that_sleeps_at_its_place_holds_up_no_end() {
    let clients = Arc::<Clients>::default();
    let (woken, w) = sleeper();
    let place = Place::new(&clients);
    place.sleep(w, |_| ());
    let busy = clients.lock();
    assert!(!clients.wake_everybody() && woken.0.load(Ordering::Acquire) == 0);
    drop(busy);
    assert!(clients.wake_everybody() && woken.0.load(Ordering::Acquire) == 1);
}

/// A stream that has these items.
struct Pieces(std::collections::VecDeque<StreamItemWire>);

impl ItemStream for Pieces {
    fn try_next(&mut self) -> Option<StreamItemWire> {
        self.0.pop_front()
    }
    fn wake_on(&mut self, _: WaitingClient) {}
    fn stop(self, _: u32) {}
}

/// **A reply that ends early counts the draft tokens that its client read.** Three decode steps
/// have three draft tokens each. The first gives four tokens. The second is cut at a stop token
/// after two, so one of its draft tokens counts as accepted. The third runs past a stop string and
/// is never read. The server's own count of accepted tokens has the first two as well. The token
/// from prefill has no draft tokens.
#[test]
fn a_reply_counts_the_draft_tokens_its_client_read() {
    let clients = Arc::<Clients>::default();
    let mut counts = SchedulerMetrics::default();
    counts.configure_draft_width(3);
    let (counts, cached) = (
        Arc::new(counts),
        crate::cached::CachedPromptTokens::default(),
    );
    let slot = cached.asks(3);
    cached.admitted(3, 0);
    let (says, draft_counts) = DraftCounts::new();
    cached.owes(0).say(crate::cached::First {
        tokens: 0,
        draft_counts: Some(draft_counts),
    });
    for n in [3, 3, 3] {
        counts.record_submitted_drafts(n);
        says.send(n).expect("its client is there");
    }
    let piece = |at, tokens: &[u32]| {
        StreamItemWire::Chunk(ChunkWire {
            at,
            data: coral_runtime_requests::tensor::of_u32s(tokens),
            settled: true,
        })
    };
    let mut stream = ClientStream {
        items: Pieces(
            [
                piece(0, &[9]),
                piece(1, &[1, 2, 3, 4]),
                piece(5, &[5, 6]),
                piece(7, &[7, 8, 9, 1]),
            ]
            .into(),
        ),
        place: Place::new(&clients),
        cached: Some(slot),
        counts: Some(Arc::clone(&counts)),
        draft_counts: None,
        draft_usage: ProposedTokens::default(),
    };
    let mut heard = vec![];
    for _ in 0..3 {
        assert!(stream.try_next().is_some());
        heard.push(stream.proposed_tokens().map(|g| (g.kept, g.refused)));
    }
    stream.stop(0);
    assert_eq!(heard, [Some((0, 0)), Some((3, 0)), Some((4, 2))]);
    let told: Vec<u64> = counts
        .list()
        .iter()
        .filter(|c| {
            c.name == "draft_steps"
                || c.name.starts_with("draft_tokens_submitted")
                || c.name.starts_with("draft_tokens_accepted")
        })
        .map(|c| c.value)
        .collect();
    assert_eq!(told, [3, 9, 4, 2, 1, 1]);
}

/// **Without speculative decoding a stream reads no draft counts**, though its cached prompt tokens
/// are reported: the counts that came with the first batch stay where they are, and the usage has
/// no such numbers.
#[test]
fn a_stream_without_speculative_decoding_reads_no_draft_counts() {
    let clients = Arc::<Clients>::default();
    let cached = crate::cached::CachedPromptTokens::default();
    let slot = cached.asks(3);
    cached.admitted(3, 0);
    cached.owes(0).say(crate::cached::First {
        tokens: 4,
        draft_counts: Some(DraftCounts::new().1),
    });
    let piece = |at| {
        StreamItemWire::Chunk(ChunkWire {
            at,
            data: coral_runtime_requests::tensor::of_u32s(&[7]),
            settled: true,
        })
    };
    let mut stream = ClientStream {
        items: Pieces([piece(0), piece(1), piece(2)].into()),
        place: Place::new(&clients),
        cached: Some(slot.clone()),
        counts: None,
        draft_counts: None,
        draft_usage: ProposedTokens::default(),
    };
    while stream.try_next().is_some() {}
    assert_eq!((stream.cached(), stream.proposed_tokens()), (Some(4), None));
    assert!(
        slot.uses_speculative_decoding(),
        "the draft counts are for a server with speculative decoding"
    );
}
