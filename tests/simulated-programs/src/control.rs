//! **What a test holds of the device**: it says when an execution ends, plants a fault, and reads
//! what was left over.
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use coral_backend_compiled_driver::arrays::Waited;
use coral_backend_compiled_driver::refusal::DriverError;

/// When an execution or a read-back is over, or a copy to a chip. They end in the order in which
/// they began, the copies in a line of their own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pace {
    /// After it was asked for so many times whether the foremost one is over. A wait lets the time
    /// pass.
    Polls(u64),
    /// When the test says so, by [`TestHand::end`], and for the copies by [`TestHand::end_copies`].
    Told,
}

/// A call of the driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(missing_docs, reason = "each is the driver's function of its name")]
pub enum DriverCall {
    Load,
    ToDevice,
    Execute,
    Read,
    Free,
    Unload,
    Close,
}

/// What goes wrong at a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceFault {
    /// The driver refuses it.
    Refuse,
    /// Nobody knows whether the execution began. Of [`DriverCall::Execute`] alone.
    Uncertain,
    /// It begins and then fails. Of [`DriverCall::Execute`], [`DriverCall::Read`] and
    /// [`DriverCall::ToDevice`], as the next two.
    Failed,
    /// It ends well, but after the first wait for it has given up.
    Late,
    /// It never ends.
    Hang,
}

/// `RESOURCE_EXHAUSTED` of the library's codes.
const NO_ROOM_CODE: i32 = 8;

/// How a chip without room says so.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoRoom {
    /// The call that sends the array is refused.
    AtTheCall,
    /// The call goes well, and the array's arrival fails.
    ByTheArrival,
}

/// A chip that has no room for an array over so many bytes.
#[derive(Clone, Copy, Debug)]
struct Full {
    chip: usize,
    over: u64,
    says: NoRoom,
}

/// What the device has seen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceReport {
    /// Executions that began.
    pub executions: u64,
    /// The most executions and read-backs that were in flight together.
    pub in_flight: usize,
    /// Elements with a mark ([`crate::value`]) that a read-back brought to the host. The host gets
    /// [`crate::driver::OPEN`] or a not-a-number in their place.
    pub open_numbers_read: u64,
    /// Results that were compared over the chips, as the copies that `Opening::same_on_all` names,
    /// and were the same on all.
    pub same_compared: u64,
    /// Whether the device was closed.
    pub closed: bool,
    /// Arrays that nobody freed before the close.
    pub arrays_left: usize,
    /// Programs that nobody unloaded before the close.
    pub programs_left: usize,
}

/// Which line an event stands in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EventLine {
    /// The executions and the read-backs.
    Work,
    /// The copies to the chips.
    Copies,
}

/// An event: its line, and its place there.
pub(crate) type EventAt = (EventLine, usize);

/// One execution, read-back or copy.
#[derive(Debug)]
struct Event {
    over: bool,
    /// Asks until it is over, once it is the foremost.
    left: u64,
    never: bool,
    /// The next wait gives up.
    late: bool,
    fails: Option<DriverError>,
    /// The copies that it needs before it can end.
    needs: Vec<usize>,
}

/// Events that end one after the other.
#[derive(Debug)]
struct Line {
    pace: Pace,
    events: Vec<Event>,
    /// The first event that is not over.
    front: usize,
    /// How many events may end by the test's word.
    told: usize,
}

impl Line {
    fn new(pace: Pace) -> Self {
        Line {
            pace,
            events: vec![],
            front: 0,
            told: 0,
        }
    }

    /// Ends the foremost events that may end now, of those that `may` lets.
    fn settle(&mut self, may: impl Fn(&Event) -> bool) {
        while let Some(e) = self.events.get_mut(self.front) {
            let told = self.pace != Pace::Told || self.front < self.told;
            if e.never || e.late || e.left > 0 || !told || !may(e) {
                break;
            }
            e.over = true;
            self.front += 1;
        }
    }

    fn is_over(&self, at: usize) -> bool {
        self.events.get(at).is_some_and(|e| e.over)
    }

    /// The foremost was asked for once more.
    fn asked(&mut self) {
        if let Some(e) = self.events.get_mut(self.front) {
            e.left = e.left.saturating_sub(1);
            if e.left == 0 {
                e.late = false;
            }
        }
    }

    /// Time passes: whatever only needs that is over, up to event `upto`.
    fn pass(&mut self, upto: usize) {
        for e in self.events.iter_mut().take(upto + 1).skip(self.front) {
            if !e.late {
                e.left = 0;
            }
        }
    }

    /// Lets `n` more events end by the test's word.
    fn tell(&mut self, n: usize) {
        self.told = self.events.len().min(self.front + n);
    }

    fn running(&self) -> usize {
        self.events.len() - self.front
    }
}

#[derive(Debug)]
struct State {
    work: Line,
    copies: Line,
    planted: Vec<(DriverCall, u64, DeviceFault)>,
    full: Vec<Full>,
    report: DeviceReport,
}

/// More asks that a late event needs when nobody waits for it.
const LATE: u64 = 100;
/// The longest that a wait for something that does not end takes the test's time.
const PATIENCE: Duration = Duration::from_millis(20);

impl State {
    fn line(&mut self, line: EventLine) -> &mut Line {
        match line {
            EventLine::Work => &mut self.work,
            EventLine::Copies => &mut self.copies,
        }
    }

    /// Ends the foremost events of both lines that may end now.
    fn settle(&mut self) {
        self.copies.settle(|_| true);
        let State { work, copies, .. } = self;
        work.settle(|e| e.needs.iter().all(|c| copies.is_over(*c)));
    }

    /// The last copy that the foremost work still waits for.
    fn needed(&self) -> Option<usize> {
        let foremost = self.work.events.get(self.work.front)?;
        let open = foremost.needs.iter().filter(|c| !self.copies.is_over(**c));
        open.copied().max()
    }

    /// The line whose foremost event is in the way of `line`'s.
    fn in_the_way(&self, line: EventLine) -> EventLine {
        match line {
            EventLine::Work if self.needed().is_none() => EventLine::Work,
            _ => EventLine::Copies,
        }
    }
}

/// The test's hand on a device.
#[derive(Clone, Debug)]
pub struct TestHand {
    shared: Arc<(Mutex<State>, Condvar)>,
}

impl TestHand {
    pub(crate) fn new(pace: Pace, copies: Pace) -> Self {
        let state = State {
            work: Line::new(pace),
            copies: Line::new(copies),
            planted: vec![],
            full: vec![],
            report: DeviceReport::default(),
        };
        TestHand {
            shared: Arc::new((Mutex::new(state), Condvar::new())),
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.shared.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Plants `fault` at a call of this kind, after `skip` more of them. It strikes once.
    pub fn plant(
        &self,
        call: DriverCall,
        skip: u64,
        fault: DeviceFault,
    ) -> Result<(), DriverError> {
        let begins = matches!(
            call,
            DriverCall::Execute | DriverCall::Read | DriverCall::ToDevice
        );
        let fits = match fault {
            DeviceFault::Refuse => true,
            DeviceFault::Uncertain => call == DriverCall::Execute,
            DeviceFault::Failed | DeviceFault::Late | DeviceFault::Hang => begins,
        };
        if !fits {
            let why = format!("{fault:?} is no fault of {call:?}");
            return Err(DriverError::refused(why));
        }
        self.state().planted.push((call, skip, fault));
        Ok(())
    }

    /// From now on chip `chip` has no room for an array of more than `over` bytes, and says so as
    /// `says` has it.
    pub fn no_room(&self, chip: usize, over: u64, says: NoRoom) {
        self.state().full.push(Full { chip, over, says });
    }

    /// Every chip has room again.
    pub fn room(&self) {
        self.state().full.clear();
    }

    /// How the chip says that it has no room for an array of `bytes`, if it has none.
    pub(crate) fn full(&self, chip: usize, bytes: u64) -> Option<(NoRoom, DriverError)> {
        let s = self.state();
        let full = s.full.iter().find(|f| f.chip == chip && bytes > f.over)?;
        let why = DriverError::worded(
            NO_ROOM_CODE,
            format!("no memory on chip {chip} for an array of {bytes} bytes"),
        );
        Some((full.says, why))
    }

    /// Ends the `n` foremost executions and read-backs under [`Pace::Told`], and says how many
    /// there were. One that takes an array whose copy still runs does not end.
    pub fn end(&self, n: usize) -> usize {
        self.end_of(EventLine::Work, n)
    }

    /// Ends the `n` foremost copies to the chips under [`Pace::Told`], and says how many there
    /// were.
    pub fn end_copies(&self, n: usize) -> usize {
        self.end_of(EventLine::Copies, n)
    }

    fn end_of(&self, line: EventLine, n: usize) -> usize {
        let mut s = self.state();
        let before = s.line(line).front;
        s.line(line).tell(n);
        s.settle();
        self.shared.1.notify_all();
        s.line(line).front - before
    }

    /// How many copies to the chips still run. It does not count as an ask.
    pub fn copies_running(&self) -> usize {
        let mut s = self.state();
        s.copies.settle(|_| true);
        s.copies.running()
    }

    /// Whether this copy still runs, without counting as an ask.
    pub(crate) fn copy_runs(&self, copy: usize) -> bool {
        let mut s = self.state();
        s.copies.settle(|_| true);
        !s.copies.is_over(copy)
    }

    /// What the device has seen.
    pub fn report(&self) -> DeviceReport {
        self.state().report
    }

    pub(crate) fn note(&self, change: impl FnOnce(&mut DeviceReport)) {
        change(&mut self.state().report);
    }

    /// The fault planted at this call, if there is one.
    pub(crate) fn strikes(&self, call: DriverCall) -> Option<DeviceFault> {
        let mut s = self.state();
        let mut hit = None;
        s.planted.retain_mut(|(at, skip, fault)| {
            if *at != call || hit.is_some() && *skip == 0 {
                return true;
            }
            if *skip == 0 {
                hit = Some(*fault);
                return false;
            }
            *skip -= 1;
            true
        });
        hit
    }

    /// Something begins, with a planted fault. It fails at its end when `fails` says why, and does
    /// not end before the copies `needs`.
    pub(crate) fn begin(
        &self,
        line: EventLine,
        fault: Option<DeviceFault>,
        fails: Option<DriverError>,
        needs: Vec<usize>,
    ) -> EventAt {
        let mut s = self.state();
        let late = fault == Some(DeviceFault::Late);
        let planted =
            (fault == Some(DeviceFault::Failed)).then(|| DriverError::refused("a planted failure"));
        let own = s.line(line);
        let left = match own.pace {
            Pace::Polls(n) => n,
            Pace::Told => 0,
        };
        own.events.push(Event {
            over: false,
            left: left + if late { LATE } else { 0 },
            never: fault == Some(DeviceFault::Hang),
            late,
            fails: fails.or(planted),
            needs,
        });
        let at = own.events.len() - 1;
        if line == EventLine::Work {
            s.report.in_flight = s.report.in_flight.max(s.work.running());
        }
        (line, at)
    }

    /// Whether an event is over, without counting as an ask.
    pub(crate) fn is_over(&self, (line, at): EventAt) -> bool {
        self.state().line(line).is_over(at)
    }

    /// Whether an event is over; its failure once it is. To ask for work whose copies still run
    /// asks for those.
    pub(crate) fn ready(&self, (line, at): EventAt) -> Result<bool, DriverError> {
        let mut s = self.state();
        s.settle();
        let Some(e) = s.line(line).events.get(at) else {
            return Err(DriverError::refused("the event is not of this device"));
        };
        if e.over {
            return e.fails.clone().map_or(Ok(true), Err);
        }
        let first = s.in_the_way(line);
        s.line(first).asked();
        Ok(false)
    }

    /// Waits for an event, for `limit` at most.
    pub(crate) fn wait(&self, (line, at): EventAt, limit: Duration) -> Result<Waited, DriverError> {
        let until = Instant::now() + limit.min(Duration::from_secs(3600));
        let mut s = self.state();
        if at >= s.line(line).events.len() {
            return Err(DriverError::refused("the event is not of this device"));
        }
        loop {
            // Time passes for what is waited for, and for the copies that it needs.
            let needs = match line {
                EventLine::Work => {
                    let open = s.work.front.min(at)..=at;
                    s.work.events[open].iter().flat_map(|e| &e.needs).max()
                }
                EventLine::Copies => None,
            };
            if let Some(copy) = needs.copied() {
                s.copies.pass(copy);
            }
            s.line(line).pass(at);
            s.settle();
            let own = &s.line(line).events[at];
            if own.over {
                return own.fails.clone().map_or(Ok(Waited::Done), Err);
            }
            let way = s.in_the_way(line);
            let way = s.line(way);
            let foremost = &mut way.events[way.front];
            if foremost.never || foremost.late {
                if foremost.late {
                    foremost.late = false;
                    foremost.left = 0;
                }
                drop(s);
                std::thread::sleep(limit.min(PATIENCE));
                return Ok(Waited::Late);
            }
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Ok(Waited::Late);
            }
            let woken = self.shared.1.wait_timeout(s, left);
            s = woken.unwrap_or_else(PoisonError::into_inner).0;
        }
    }

    /// Lets everything end that can, and says how many executions and read-backs do not, and how
    /// many copies.
    pub(crate) fn drain(&self) -> (usize, usize) {
        let mut s = self.state();
        for line in [EventLine::Copies, EventLine::Work] {
            for e in &mut s.line(line).events {
                e.left = 0;
                e.late = false;
            }
        }
        s.settle();
        (s.work.running(), s.copies.running())
    }
}
