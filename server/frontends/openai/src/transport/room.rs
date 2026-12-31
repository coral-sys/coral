//! **Room for the next client.** Every open connection has a [`ConnectionSlot`], and some slots are
//! to stay free. When fewer are free, [`Room`] chooses the connections that must close: only those
//! without a request in hand, the one that has been idle longest first, and only as many as are
//! missing.
//!
//! How many are missing is computed again at each change, from the free slots and the connections
//! that were asked to close and are not gone yet. So no request to close is lost, and no connection
//! is closed for a slot that another one is about to free. All of this is under one lock, which is
//! never held across an await.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore};
use tokio::time::Instant;

/// How long a connection must have been without a request before it can be asked to close. A client
/// that was waiting to be accepted has sent its first line by then. The system holds only
/// [`super::QUEUE`] waiting clients, and one past those tries again after a second, so idle
/// connections have to close faster than new clients come.
pub(super) const QUIET: Duration = Duration::from_millis(100);

/// The state of an open connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConnectionState {
    /// It has a request in hand, or no client yet.
    Busy,
    /// It has no request in hand. The number is its key in [`Line::idle`].
    Idle(u64),
    /// It was asked to close, and its slot is counted as about to be free.
    AskedToClose,
    /// It is closing, but still has bytes to send that its client does not take, so its slot is not
    /// counted on.
    Slow,
}

/// An idle connection, waiting in line to be asked to close.
struct Waits {
    id: u64,
    since: Instant,
    asked_to_close: Arc<Notify>,
}

#[derive(Default)]
struct Line {
    connection_slots: HashMap<u64, ConnectionState>,
    idle: BTreeMap<u64, Waits>,
    /// How many connections are [`ConnectionState::AskedToClose`].
    asked_to_close: usize,
    /// The last number given out, to a connection slot or to a place in line.
    next: u64,
}

impl Line {
    fn number(&mut self) -> u64 {
        self.next += 1;
        self.next
    }

    /// Sets the state of connection slot `id` to `is`, or removes the slot, and undoes what its old
    /// state had counted. For [`ConnectionState::Idle`] the caller adds the entry in `idle`.
    fn set(&mut self, id: u64, is: Option<ConnectionState>) {
        let was = match is {
            Some(is) => self.connection_slots.insert(id, is),
            None => self.connection_slots.remove(&id),
        };
        match was {
            Some(ConnectionState::Idle(place)) => drop(self.idle.remove(&place)),
            Some(ConnectionState::AskedToClose) => self.asked_to_close -= 1,
            Some(ConnectionState::Busy | ConnectionState::Slow) | None => {}
        }
        if is == Some(ConnectionState::AskedToClose) {
            self.asked_to_close += 1;
        }
    }
}

/// The slots of one server's connections, and who must close when few are free.
pub(super) struct Room {
    free: Arc<Semaphore>,
    /// How many connection slots should stay free.
    kept: usize,
    line: Mutex<Line>,
    /// Wakes [`Room::keep`]: slots may be missing.
    changed: Notify,
}

impl Room {
    /// Room for `most` connections (at least 1), of which `kept` slots should stay free.
    pub(super) fn new(most: usize, kept: usize) -> Arc<Self> {
        let free = Arc::new(Semaphore::new(most.clamp(1, Semaphore::MAX_PERMITS)));
        Arc::new(Room {
            free,
            kept,
            line: Mutex::default(),
            changed: Notify::new(),
        })
    }

    fn lock(&self) -> MutexGuard<'_, Line> {
        self.line.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether no connection slot is free.
    pub(super) fn full(&self) -> bool {
        self.free.available_permits() == 0
    }

    /// Whether another connection has to be asked to close.
    fn missing(&self, line: &Line) -> bool {
        self.free.available_permits() + line.asked_to_close < self.kept
    }

    /// Sets the state of connection slot `id` to `is`, or removes the slot. Every change ends with
    /// a check of what is missing, under the same lock, so the last of several concurrent changes
    /// sees them all.
    fn set(&self, id: u64, is: Option<ConnectionState>) {
        let mut line = self.lock();
        line.set(id, is);
        self.look(&line);
    }

    fn look(&self, line: &Line) {
        // With nobody in line there is nobody to ask. The next connection that turns idle checks
        // again.
        if self.missing(line) && !line.idle.is_empty() {
            // Only the task of [`Room::keep`] waits for this, and a notification that comes before
            // it waits is kept for it.
            self.changed.notify_one();
        }
    }

    /// Waits for a free connection slot. It never returns `None`, since nothing closes the
    /// semaphore.
    pub(super) async fn connection_slot(self: &Arc<Self>) -> Option<ConnectionSlot> {
        let permit = self.free.clone().acquire_owned().await.ok()?;
        let id = {
            let mut line = self.lock();
            let id = line.number();
            line.set(id, Some(ConnectionState::Busy));
            self.look(&line);
            id
        };
        Some(ConnectionSlot {
            room: self.clone(),
            id,
            asked_to_close: Arc::default(),
            permit: Some(permit),
        })
    }

    /// Asks as many idle connections to close as are missing, but only those that have been idle
    /// for [`QUIET`] at `now`. Returns when to look again even if nothing changes: when the next
    /// one will have been idle that long. `None`: only a change can make another call useful.
    fn tell(&self, now: Instant) -> Option<Instant> {
        let mut line = self.lock();
        while self.missing(&line) {
            let first = line.idle.first_key_value()?.1;
            let (id, at, asked_to_close) =
                (first.id, first.since + QUIET, first.asked_to_close.clone());
            if at > now {
                return Some(at);
            }
            line.set(id, Some(ConnectionState::AskedToClose));
            asked_to_close.notify_one();
        }
        None
    }

    /// Asks connections to close whenever slots are missing, for as long as it runs.
    pub(super) async fn keep(&self) {
        loop {
            match self.tell(Instant::now()) {
                None => self.changed.notified().await,
                Some(at) => tokio::select! {
                    () = self.changed.notified() => {}
                    () = tokio::time::sleep_until(at) => {}
                },
            }
        }
    }
}

/// A connection's slot, given back when it is dropped. It starts without a client, which counts as
/// busy.
pub(super) struct ConnectionSlot {
    room: Arc<Room>,
    id: u64,
    asked_to_close: Arc<Notify>,
    permit: Option<OwnedSemaphorePermit>,
}

impl ConnectionSlot {
    /// The connection has no request in hand: it goes to the end of the line. One that was asked to
    /// close already keeps its state.
    pub(super) fn idle(&self) {
        let mut line = self.room.lock();
        if line.connection_slots.get(&self.id) == Some(&ConnectionState::Busy) {
            let place = line.number();
            line.set(self.id, Some(ConnectionState::Idle(place)));
            line.idle.insert(
                place,
                Waits {
                    id: self.id,
                    since: Instant::now(),
                    asked_to_close: self.asked_to_close.clone(),
                },
            );
            self.room.look(&line);
        }
    }

    /// The connection has a request in hand. If it was asked to close and has not begun to, it
    /// stays open, and the next one is asked instead. One that is [`ConnectionState::Slow`] keeps
    /// its state: it is closing.
    pub(super) fn busy(&self) {
        let mut line = self.room.lock();
        if line.connection_slots.get(&self.id) != Some(&ConnectionState::Slow) {
            line.set(self.id, Some(ConnectionState::Busy));
            self.room.look(&line);
        }
    }

    /// Returns when the connection must close: it was asked to, and no request came since.
    pub(super) async fn asked_to_close(&self) {
        loop {
            self.asked_to_close.notified().await;
            if self.room.lock().connection_slots.get(&self.id)
                == Some(&ConnectionState::AskedToClose)
            {
                return;
            }
        }
    }

    /// The connection was asked to close and is still sending: another one is asked in its stead.
    pub(super) fn slow(&self) {
        self.room.set(self.id, Some(ConnectionState::Slow));
    }
}

impl Drop for ConnectionSlot {
    fn drop(&mut self) {
        // The permit goes back first. For a moment the slot is then counted twice, as free and as
        // about to be free. That can only make it seem that enough are free, and the check below
        // corrects it.
        drop(self.permit.take());
        self.room.set(self.id, None);
    }
}

#[cfg(test)]
#[path = "room_histories.rs"]
mod histories;

#[cfg(test)]
mod tests {
    use super::*;

    /// A room of 10 with 2 kept free, and `n` connections with a client.
    fn room(n: usize) -> (Arc<Room>, Vec<ConnectionSlot>) {
        let room = Room::new(10, 2);
        let connection_slots = (0..n).map(|_| connection_slot(&room)).collect();
        (room, connection_slots)
    }

    fn connection_slot(room: &Arc<Room>) -> ConnectionSlot {
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime");
        rt.block_on(room.connection_slot())
            .expect("a connection slot")
    }

    /// Asks those that have been idle long enough to close, and returns which of `connection_slots`
    /// have been asked.
    fn asked_to_close(room: &Room, connection_slots: &[ConnectionSlot]) -> Vec<usize> {
        room.tell(Instant::now() + QUIET);
        let line = room.lock();
        assert_eq!(
            line.asked_to_close,
            line.connection_slots
                .values()
                .filter(|is| **is == ConnectionState::AskedToClose)
                .count()
        );
        assert_eq!(
            line.idle.len(),
            line.connection_slots
                .values()
                .filter(|is| matches!(is, ConnectionState::Idle(_)))
                .count()
        );
        (0..connection_slots.len())
            .filter(|i| {
                line.connection_slots[&connection_slots[*i].id] == ConnectionState::AskedToClose
            })
            .collect()
    }

    /// **Many turn idle together while one connection slot is missing: one is asked to close**, the
    /// first of them, and no other, however often the room is checked.
    #[test]
    fn one_goes_for_one_that_is_missing() {
        let (room, mut connection_slots) = room(9);
        assert_eq!(
            asked_to_close(&room, &connection_slots),
            [0; 0],
            "nobody is idle"
        );
        connection_slots.iter().for_each(ConnectionSlot::idle);
        for _ in 0..3 {
            assert_eq!(asked_to_close(&room, &connection_slots), [0]);
        }
        drop(connection_slots.remove(0));
        assert_eq!(
            asked_to_close(&room, &connection_slots),
            [0; 0],
            "there is room now"
        );
    }

    /// Nobody is asked to close before it has been idle for [`QUIET`], and `tell` says when that
    /// will be.
    #[test]
    fn a_new_one_has_its_time() {
        let (room, connection_slots) = room(9);
        let from = Instant::now();
        connection_slots[4].idle();
        let at = room.tell(from).expect("it is not its time");
        assert!(at >= from + QUIET && room.lock().asked_to_close == 0);
        assert_eq!(room.tell(at), None);
        assert_eq!(asked_to_close(&room, &connection_slots), [4]);
    }

    /// **A request that arrives together with the request to close is served, and another
    /// connection closes**: the first one is busy again, and does not close for the old
    /// notification.
    #[test]
    fn a_request_that_comes_with_the_call_gives_the_turn_back() {
        let (room, connection_slots) = room(9);
        connection_slots[..3].iter().for_each(ConnectionSlot::idle);
        assert_eq!(asked_to_close(&room, &connection_slots), [0]);
        connection_slots[0].busy();
        assert_eq!(asked_to_close(&room, &connection_slots), [1]);
        // Its request is over at once: the old notification is still there, and it has a new place
        // in line.
        connection_slots[0].idle();
        assert_eq!(asked_to_close(&room, &connection_slots), [1]);
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .expect("a runtime");
        let goes = |i: usize| {
            rt.block_on(async {
                tokio::time::timeout(
                    Duration::from_millis(20),
                    connection_slots[i].asked_to_close(),
                )
                .await
                .is_ok()
            })
        };
        assert_eq!((goes(0), goes(1), goes(2)), (false, true, false));
    }

    /// **Two clients come at once: two connections are asked to close**, without waiting for a
    /// third client.
    #[test]
    fn two_go_for_two() {
        let (room, mut connection_slots) = room(8);
        connection_slots.iter().for_each(ConnectionSlot::idle);
        assert_eq!(
            asked_to_close(&room, &connection_slots),
            [0; 0],
            "2 are free"
        );
        connection_slots.extend([connection_slot(&room), connection_slot(&room)]);
        assert_eq!(asked_to_close(&room, &connection_slots), [0, 1]);
    }

    /// **A short request counts as use**, even when it is over before anybody checks.
    #[test]
    fn a_short_request_goes_to_the_end_of_the_line() {
        let (room, connection_slots) = room(9);
        connection_slots.iter().for_each(ConnectionSlot::idle);
        connection_slots[0].busy();
        connection_slots[0].idle();
        assert_eq!(asked_to_close(&room, &connection_slots), [1]);
    }

    /// A connection that was asked to close and still sends holds up nobody: another one is asked.
    /// It still gives its slot back.
    #[test]
    fn a_slow_one_is_not_counted_on() {
        let (room, mut connection_slots) = room(9);
        connection_slots.iter().for_each(ConnectionSlot::idle);
        assert_eq!(asked_to_close(&room, &connection_slots), [0]);
        connection_slots[0].slow();
        assert_eq!(asked_to_close(&room, &connection_slots), [1]);
        connection_slots[0].idle();
        connection_slots[0].busy();
        assert_eq!(
            asked_to_close(&room, &connection_slots),
            [1],
            "it goes, whatever comes"
        );
        connection_slots.truncate(1);
        connection_slots.clear();
        let line = room.lock();
        assert_eq!(
            (
                line.connection_slots.len(),
                line.idle.len(),
                line.asked_to_close,
                room.free.available_permits()
            ),
            (0, 0, 0, 10)
        );
    }
}
