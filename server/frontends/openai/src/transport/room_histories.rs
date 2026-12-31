//! Random histories of a [`Room`], compared step by step with a plain model of each slot's state.
use super::*;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Waker};

struct Dice(u64);

impl Dice {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as usize % n
    }
}

type Call = Pin<Box<dyn Future<Output = ()> + Send>>;

/// A connection: its slot, and its wait to be asked to close. `call` is `None` once that wait is
/// over.
struct Conn {
    connection_slot: Arc<ConnectionSlot>,
    call: Option<Call>,
}

fn open(room: &Arc<Room>) -> Conn {
    let mut wait = Box::pin(async { room.connection_slot().await });
    let std::task::Poll::Ready(Some(connection_slot)) =
        wait.as_mut().poll(&mut Context::from_waker(Waker::noop()))
    else {
        panic!("a connection slot is free")
    };
    let connection_slot = Arc::new(connection_slot);
    let call = Some(call(&connection_slot));
    Conn {
        connection_slot,
        call,
    }
}

/// A wait to be asked to close. Once polled it holds the connection slot, so it must be dropped
/// before the connection's own handle for the slot to be given back.
fn call(connection_slot: &Arc<ConnectionSlot>) -> Call {
    let connection_slot = Arc::downgrade(connection_slot);
    Box::pin(async move {
        if let Some(connection_slot) = connection_slot.upgrade() {
            connection_slot.asked_to_close().await;
        }
    })
}

fn ready(call: &mut Option<Call>) -> bool {
    let Some(c) = call else { return false };
    let is = c
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
        .is_ready();
    if is {
        *call = None;
    }
    is
}

/// The state of a connection slot in the model.
#[derive(Clone, Copy, Debug, PartialEq)]
enum M {
    Busy,
    Idle,
    AskedToClose,
    Slow,
}

/// Runs one history of `steps` steps and returns how many connections were asked to close in it.
fn history(seed: u64, steps: usize) -> usize {
    let mut dice = Dice(seed);
    let most = 1 + dice.below(12);
    let kept = dice.below(most + 1);
    let room = Room::new(most, kept);
    let mut conns: Vec<Conn> = Vec::new();
    let (mut model, mut queue): (HashMap<u64, M>, Vec<u64>) = (HashMap::new(), Vec::new());
    let (mut calls, mut log) = (0, Vec::new());
    // The task of [`Room::keep`], played by this loop. `sleeps`: it waits for a notification alone,
    // with no time set to look again. `called`: a notification is there that it has not acted on.
    let (mut sleeps, mut called) = (true, false);
    for step in 0..steps {
        let at = if conns.is_empty() {
            0
        } else {
            dice.below(conns.len())
        };
        let what = dice.below(10);
        log.push((what, at));
        let case = || {
            format!(
                "seed {seed}, most {most}, kept {kept}, step {step}, last {:?}",
                &log[log.len().saturating_sub(12)..]
            )
        };
        let id = conns.get(at).map(|c| c.connection_slot.id);
        match (what, id) {
            (0 | 1, _) if model.len() < most => {
                let c = open(&room);
                model.insert(c.connection_slot.id, M::Busy);
                conns.push(c);
            }
            (2, Some(id)) => {
                // The connection is dropped, whatever its state. Its wait goes first, as it may
                // hold the connection slot.
                let c = conns.remove(at);
                drop(c.call);
                drop(c.connection_slot);
                model.remove(&id);
                queue.retain(|q| *q != id);
            }
            (3, Some(id)) => {
                conns[at].connection_slot.busy();
                if model[&id] != M::Slow {
                    model.insert(id, M::Busy);
                    queue.retain(|q| *q != id);
                }
            }
            (4..=6, Some(id)) => {
                conns[at].connection_slot.idle();
                if model[&id] == M::Busy {
                    model.insert(id, M::Idle);
                    queue.push(id);
                }
            }
            (7, Some(id)) if model[&id] == M::AskedToClose => {
                conns[at].connection_slot.slow();
                model.insert(id, M::Slow);
            }
            (8, Some(id)) => {
                // The connection checks whether it was asked to close. It closes only if it was and
                // has no request in hand.
                let had = conns[at].call.is_some();
                let goes = ready(&mut conns[at].call);
                assert!(
                    !goes || matches!(model[&id], M::AskedToClose),
                    "one that is {:?} goes: {}",
                    model[&id],
                    case()
                );
                // If it was asked, it finds out, however many notifications there were before.
                assert!(
                    !had || goes == (model[&id] == M::AskedToClose),
                    "told, and does not hear it: {}",
                    case()
                );
                if goes {
                    // Sometimes a request comes at that moment; otherwise it closes, at once or
                    // slowly.
                    match dice.below(3) {
                        0 => {
                            conns[at].connection_slot.busy();
                            model.insert(id, M::Busy);
                            conns[at].call = Some(call(&conns[at].connection_slot));
                        }
                        1 => {
                            conns[at].connection_slot.slow();
                            model.insert(id, M::Slow);
                        }
                        _ => {
                            drop(conns.remove(at));
                            model.remove(&id);
                        }
                    }
                }
            }
            _ => {}
        }
        let asked_to_close =
            |m: &HashMap<u64, M>| m.values().filter(|x| **x == M::AskedToClose).count();
        let free = most - model.len();
        let missing = kept.saturating_sub(free + asked_to_close(&model));
        let mut wait = std::pin::pin!(room.changed.notified());
        called |= wait
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
            .is_ready();
        // The line never stalls: the keeper does not sleep for good while connection slots are
        // missing and an idle connection is there.
        assert!(
            !sleeps || called || missing == 0 || queue.is_empty(),
            "{missing} missing, nobody is called: {}",
            case()
        );
        // The keeper acts only when it is awake, and not always at once.
        if sleeps && !called || dice.below(4) == 0 {
            continue;
        }
        // At a moment when one of those in line, drawn at random, has just been idle long enough,
        // or when all have.
        let since: Vec<Instant> = room.lock().idle.values().map(|w| w.since).collect();
        let now = match dice.below(3) {
            0 if !since.is_empty() => since[dice.below(since.len())] + QUIET,
            _ => Instant::now() + 2 * QUIET,
        };
        let before: Vec<u64> = queue.clone();
        let may = since.iter().filter(|s| **s + QUIET <= now).count();
        let n = missing.min(may);
        let again = room.tell(now);
        (sleeps, called) = (again.is_none(), false);
        for id in queue.drain(..n) {
            model.insert(id, M::AskedToClose);
        }
        calls += n;
        let line = room.lock();
        for (id, m) in &model {
            let is = match line.connection_slots[id] {
                ConnectionState::Busy => M::Busy,
                ConnectionState::Idle(_) => M::Idle,
                ConnectionState::AskedToClose => M::AskedToClose,
                ConnectionState::Slow => M::Slow,
            };
            assert_eq!(
                is,
                *m,
                "connection slot {id}, in line before {before:?}, {missing} missing, {may} in time: {}",
                case()
            );
        }
        assert_eq!(
            (line.connection_slots.len(), line.asked_to_close),
            (model.len(), asked_to_close(&model)),
            "{}",
            case()
        );
        assert_eq!(
            line.idle.values().map(|w| w.id).collect::<Vec<_>>(),
            queue,
            "the line: {}",
            case()
        );
        assert_eq!(room.free.available_permits(), free, "{}", case());
        // When slots are still missing and an idle connection was not asked, the keeper knows when
        // to look again.
        assert_eq!(
            again.is_some(),
            missing > n && !queue.is_empty(),
            "it does not look again: {}",
            case()
        );
    }
    drop(conns);
    let line = room.lock();
    assert_eq!(
        (
            line.connection_slots.len(),
            line.idle.len(),
            line.asked_to_close,
            room.free.available_permits()
        ),
        (0, 0, 0, most),
        "seed {seed}: something is counted that is gone"
    );
    calls
}

/// **After each step of a random history the room agrees with the plain model**: who is asked to
/// close, who is next, and who finds out.
#[test]
fn a_room_is_what_a_plain_list_says() {
    let asked_to_close: usize = (0..2_000).map(|seed| history(seed, 200)).sum();
    assert!(
        asked_to_close > 10_000,
        "{asked_to_close} told: the histories try little"
    );
}
