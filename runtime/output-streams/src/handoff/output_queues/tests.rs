//! The output queues without a session: what their clients read, who is woken, and that a sleeping
//! client holds up nobody.
use super::*;
use crate::handoff::Book;

/// An item: request, number, and whether it is the last.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Item(u64, u32, bool);

impl EndsReading for Item {
    fn is_last(&self) -> bool {
        self.2
    }
}

/// The token of an item, for request `.0`.
#[derive(Debug, PartialEq, Eq)]
struct Plain(u64, Item);

impl QueuedItem<Item> for Plain {
    type Entry = ();

    fn ends(&self) -> bool {
        self.1.is_last()
    }
}

/// Makes the tokens, and shows the request's number.
struct Anyone;

impl LetsOut<Item, Plain, ReqId> for Anyone {
    fn open(
        &mut self,
        x: Item,
        c: &ReqId,
        _first: Ghost<Self>,
        _given: Ghost<Seq<Item>>,
        _sent: Ghost<Seq<Item>>,
    ) -> Plain {
        Plain(c.0, x)
    }
}

impl LetsOutAll<Item, Plain, ReqId> for Anyone {}

impl Shows<ReqId> for Anyone {
    fn show(&self, q: &ReqId) -> ReqId {
        ReqId(q.0)
    }
}

type OutputQueues<W> = Outgoing<Item, Plain, W>;
type Client<W> = Inbox<Item, Plain, W, GhostPersistentSubmap<nat, Item>>;

fn open<W>(o: &mut OutputQueues<W>, q: u64) -> (usize, Client<W>) {
    let (book, empty) = Book::new();
    let (i, c, _) = o.open(ReqId(q), empty, book.empty_piece(), Ghost::assume_new());
    (i, c)
}

fn push<W>(o: &mut OutputQueues<W>, i: usize, x: Item) {
    let m = Book::new().0.mark(Ghost::assume_new(), Ghost::assume_new());
    if x.2 {
        o.push_last(i, x, m);
    } else {
        o.push(i, x, m);
    }
}

/// One call; whether nothing waits on.
fn once<W>(o: &mut OutputQueues<W>, wake: &mut Vec<W>) -> bool {
    let released_by_request = &mut Tracked::assume_new();
    o.release_all_pending(
        &mut Anyone,
        &Anyone,
        (Tracked::assume_new(), Ghost::assume_new()),
        released_by_request,
        None,
        wake,
    )
}

/// All that waits. The wakers.
fn let_out<W>(o: &mut OutputQueues<W>) -> Vec<W> {
    let mut wake = Vec::new();
    while !once(o, &mut wake) {}
    wake
}

/// All that a client can read now.
fn read<W>(c: &mut Client<W>) -> Vec<u32> {
    std::iter::from_fn(|| c.pop()).map(|w| w.1 .1).collect()
}

/// No client sees a token before all are let out, and then each sees its own, in order and once.
#[test]
fn all_tokens_of_a_step_are_shown_together() {
    let mut o = OutputQueues::<()>::new(2, 4);
    let ((a, mut ra), (b, mut rb)) = (open(&mut o, 7), open(&mut o, 8));
    push(&mut o, a, Item(7, 1, false));
    push(&mut o, b, Item(8, 1, false));
    push(&mut o, a, Item(7, 2, false));
    assert_eq!((ra.pop(), rb.pop()), (None, None), "nothing is let out");
    let_out(&mut o);
    push(&mut o, a, Item(7, 3, false));
    assert_eq!(ra.pop(), Some(Plain(7, Item(7, 1, false))));
    assert_eq!((read(&mut ra), read(&mut rb)), (vec![2], vec![1]));
    let_out(&mut o);
    assert_eq!((read(&mut ra), read(&mut rb)), (vec![3], vec![]));
}

/// The last item goes in for a client that is full, and the client reads it after the others.
#[test]
fn a_full_client_hears_the_end() {
    let mut o = OutputQueues::<()>::new(1, 2);
    let (i, mut r) = open(&mut o, 1);
    push(&mut o, i, Item(1, 1, false));
    push(&mut o, i, Item(1, 2, false));
    assert_eq!(o.room(i), 0);
    let_out(&mut o);
    assert_eq!(o.room(i), 0, "it has read nothing");
    push(&mut o, i, Item(1, 3, true));
    let_out(&mut o);
    assert_eq!(
        (read(&mut r), r.check_read_last(), r.pop()),
        (vec![1, 2, 3], true, None)
    );
}

/// A place goes to the next request as soon as its last item was let out, however slow its client
/// is: that client goes on reading its own tokens, and touches nobody's.
#[test]
fn a_place_goes_on_and_its_client_reads_on() {
    let mut o = OutputQueues::<u8>::new(1, 2);
    let (i, mut a) = open(&mut o, 1);
    push(&mut o, i, Item(1, 1, false));
    push(&mut o, i, Item(1, 2, true));
    assert_eq!(
        open(&mut o, 9).0,
        1,
        "its end waits, so another place is made"
    );
    let_out(&mut o);
    let (j, mut b) = open(&mut o, 2);
    assert_eq!(
        (i, j),
        (0, 0),
        "given again, though its client has read nothing"
    );
    assert!(!b.park(5));
    push(&mut o, j, Item(2, 5, false));
    assert!(a.park(9), "its own words are there");
    assert_eq!(let_out(&mut o), vec![5]);
    assert_eq!(
        (read(&mut a), read(&mut b), o.noted_reader_state(j)),
        (vec![1, 2], vec![5], ReaderState::StillReading)
    );
    a.leave(ReaderState::Dropped);
    assert_eq!(
        o.peek_reader_state(j),
        ReaderState::StillReading,
        "the first one's leaving is not the second one's"
    );
    b.leave(ReaderState::Stopped(3));
    b.leave(ReaderState::Dropped);
    assert_eq!(
        o.peek_reader_state(j),
        ReaderState::Stopped(3),
        "the first leaving counts"
    );
    o.look();
    assert_eq!(
        (o.noted_reader_state(j), o.room_now(j)),
        (ReaderState::Stopped(3), 0)
    );
}

/// **A client that stops inside its critical section holds up no other client and no step**: the
/// others get their tokens, step after step. Its own tokens wait, and arrive afterwards, once and
/// in order.
#[test]
fn a_client_that_sleeps_in_its_section_waits_alone() {
    let mut o = OutputQueues::<()>::new(2, 8);
    let ((a, mut ra), (b, mut rb)) = (open(&mut o, 1), open(&mut o, 2));
    let (list, held) = ra.lock.take();
    for n in 1..=5 {
        push(&mut o, a, Item(1, n, false));
        push(&mut o, b, Item(2, n, false));
        assert!(
            !once(&mut o, &mut Vec::new()),
            "it says that something waits on"
        );
        assert_eq!(read(&mut rb), vec![n]);
    }
    o.look();
    assert_eq!(
        (o.noted_reader_state(a), o.room(a), o.room(b)),
        (ReaderState::StillReading, 3, 8)
    );
    push(&mut o, a, Item(1, 6, true));
    assert!(!once(&mut o, &mut Vec::new()));
    assert_eq!(open(&mut o, 3).0, 2, "its place is not given to another");
    let before = (o.lock_miss_count(), o.room_now(a), o.peek_reader_state(a));
    assert_eq!(
        before,
        (7, 0, ReaderState::StillReading),
        "six times as words went out, and once at the look"
    );
    assert_eq!(
        o.lock_miss_count(),
        8,
        "its last word is pushed, so nobody asks for its room; how it left was asked for"
    );
    held.put(list);
    assert!(once(&mut o, &mut Vec::new()));
    assert_eq!(
        (read(&mut ra), ra.check_read_last()),
        (vec![1, 2, 3, 4, 5, 6], true)
    );
}

/// The waker comes back once, with the tokens that it waits for; a client that got nothing keeps
/// its own.
#[test]
fn who_got_a_token_is_woken() {
    let mut o = OutputQueues::<u8>::new(2, 4);
    let ((a, ra), (b, rb)) = (open(&mut o, 1), open(&mut o, 2));
    assert!(!ra.park(1) && !rb.park(2));
    assert_eq!(let_out(&mut o), vec![]);
    push(&mut o, a, Item(1, 1, false));
    assert_eq!(let_out(&mut o), vec![1]);
    assert!(ra.park(1), "a word is there");
    push(&mut o, b, Item(2, 1, false));
    assert_eq!(let_out(&mut o), vec![2]);
}

/// The outbox learns what a client freed by a look or by letting out, and until then counts on
/// less.
#[test]
fn a_look_finds_the_room() {
    let mut o = OutputQueues::<()>::new(1, 3);
    let (i, mut r) = open(&mut o, 1);
    (1..=3).for_each(|n| push(&mut o, i, Item(1, n, false)));
    let_out(&mut o);
    assert_eq!((read(&mut r), o.room(i)), (vec![1, 2, 3], 0));
    push(&mut o, i, Item(1, 4, true));
    o.look();
    assert_eq!(read(&mut r), vec![], "a look lets nothing out");
    let_out(&mut o);
    assert_eq!(read(&mut r), vec![4]);
    let (i, mut r) = open(&mut o, 2);
    push(&mut o, i, Item(2, 1, false));
    let_out(&mut o);
    assert_eq!((o.room(i), read(&mut r)), (2, vec![1]));
    o.look();
    assert_eq!(o.room(i), 3);
}

/// No waker is dropped while its list is taken: one whose end uses that very list would wait for
/// itself.
#[test]
fn a_waker_that_uses_its_list_as_it_goes() {
    struct Uses(
        std::sync::Weak<TryLock<Shown<Item, Plain, Uses>, ShownInv>>,
        Arc<std::sync::atomic::AtomicU32>,
    );
    impl Drop for Uses {
        fn drop(&mut self) {
            if let Some(list) = self.0.upgrade() {
                let (s, held) = list
                    .take_within(1)
                    .expect("its list is taken as the waker goes");
                held.put(s);
                self.1.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    let went = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let mut o = OutputQueues::<Uses>::new(1, 2);
    let (_, mut c) = open(&mut o, 1);
    let uses = |c: &Client<Uses>| Uses(Arc::downgrade(&c.lock), Arc::clone(&went));
    assert!(!c.park(uses(&c)));
    assert!(!c.park(uses(&c)), "the first one goes");
    assert_eq!(went.load(Ordering::Relaxed), 1);
    c.leave(ReaderState::Dropped);
    assert_eq!(
        went.load(Ordering::Relaxed),
        2,
        "and the second one, as its client leaves"
    );
}

/// **A list whose client left has no memory**, whichever end goes last, and nothing is put there
/// any more: the lock never drops what it holds.
#[test]
fn a_client_that_left_leaves_no_list() {
    let room = |o: &OutputQueues<u8>, i: usize| {
        let (s, held) = o.sides[i].lock.take();
        let room = (s.words.len(), s.words.capacity(), s.waiting.is_some());
        held.put(s);
        room
    };
    let mut o = OutputQueues::<u8>::new(3, 4);
    // One leaves behind its last token, which it read; one leaves with tokens unread, and more come
    // for it; one leaves before it had any.
    let ((a, mut ra), (b, mut rb), (c, mut rc)) =
        (open(&mut o, 1), open(&mut o, 2), open(&mut o, 3));
    assert_eq!(room(&o, a), (0, 5, false));
    rc.leave(ReaderState::Dropped);
    for n in 1..=3 {
        push(&mut o, a, Item(1, n, n == 3));
        push(&mut o, b, Item(2, n, false));
        push(&mut o, c, Item(3, n, n == 3));
    }
    let_out(&mut o);
    assert_eq!((read(&mut ra), ra.check_read_last()), (vec![1, 2, 3], true));
    ra.leave(ReaderState::Dropped);
    assert!(!rb.park(7) || rb.pop().is_some());
    rb.leave(ReaderState::Stopped(1));
    assert_eq!(read(&mut rb), vec![], "it left, so it reads nothing more");
    push(&mut o, b, Item(2, 4, true));
    let_out(&mut o);
    for i in [a, b, c] {
        assert_eq!(room(&o, i), (0, 0, false), "place {i}");
    }
}

/// Clients on threads of their own, who sleep until they are woken, come and leave: each reads all
/// of its own words, in order, and nobody sleeps on. The list of what was pushed keeps its first
/// size, the shared one goes with its client, and there are no more places than requests at once.
#[test]
fn sleeping_clients_miss_nothing() {
    const REQUESTS: u64 = 400;
    const CAP: usize = 5;
    const AT_ONCE: usize = 6;
    let words = |q: u64| 1 + (q * 7 % 23) as u32;
    let mut o = OutputQueues::<std::thread::Thread>::new(AT_ONCE, CAP);
    std::thread::scope(|s| {
        let (mut next, mut live) = (0, Vec::new());
        while next < REQUESTS || !live.is_empty() {
            while next < REQUESTS && live.len() < AT_ONCE {
                let (i, mut c) = open(&mut o, next);
                live.push((next, i, 0));
                let (q, n) = (next, words(next));
                next += 1;
                s.spawn(move || {
                    // Every eleventh leaves half way.
                    let stops = if q % 11 == 0 { n / 2 } else { n };
                    let mut had = 0;
                    while had < stops {
                        match c.pop() {
                            Some(w) => {
                                had += 1;
                                assert_eq!(w, Plain(q, Item(q, had, had == n)));
                            }
                            None if c.park(std::thread::current()) => {}
                            None => std::thread::park(),
                        }
                    }
                    c.leave(ReaderState::Dropped);
                });
            }
            for (q, i, said) in &mut live {
                let n = words(*q);
                if o.noted_reader_state(*i) != ReaderState::StillReading {
                    push(&mut o, *i, Item(*q, *said + 1, true));
                    *said = n;
                } else if *said + 1 == n || o.room(*i) > 0 {
                    *said += 1;
                    push(&mut o, *i, Item(*q, *said, *said == n));
                }
            }
            live.retain(|(q, _, said)| *said < words(*q));
            let_out(&mut o).into_iter().for_each(|t| t.unpark());
        }
    });
    assert_eq!(o.sides.len(), AT_ONCE);
    for d in &o.sides {
        let (s, held) = d.lock.take();
        // Its last client left, and took its list along.
        assert_eq!(
            (s.words.capacity(), d.mine.pending.capacity()),
            (0, CAP + 1)
        );
        held.put(s);
    }
}
