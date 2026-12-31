//! **The lanes of a capture**: lane 0 is the GPU's stream 0, lane 1 its stream 1, forked off and
//! joined by events that are recorded and waited for inside the capture. The driver makes plain
//! edges of those (assumption `graph-edges`), and what it made is held against the order as it is
//! read back ([`crate::capture::check`]), so a wait left out here refuses the graph. A graph joins
//! its second lane before its end: whatever runs behind it on stream 0 waits for all of it.
use std::collections::HashMap;

use coral_driver_ffi::{DriverRuntime, EventHandle, VendorError};
use coral_runtime_plugin::device_order::LaneOrder;

/// The order of a capture's calls, and the events made for it so far.
pub(super) struct Lanes<'a> {
    order: &'a LaneOrder,
    /// Whether a call of the other lane waits for this one, or it is the last of lane 1.
    told: Vec<bool>,
    /// The last call of lane 1, if it has one.
    last: Option<usize>,
    /// The event behind each call that is told.
    events: HashMap<usize, EventHandle>,
    /// The event at the start of the capture, where lane 1 begins with no wait of its own.
    start: Option<EventHandle>,
}

impl<'a> Lanes<'a> {
    /// The lanes for `n` calls in `order`. `None`: the order is of another number of calls, or of
    /// more than `lanes`, what this GPU records.
    pub(super) fn of(order: &'a LaneOrder, n: usize, lanes: usize) -> Option<Self> {
        let calls = order.calls();
        if calls.len() != n || calls.iter().any(|c| c.lane >= lanes) {
            return None;
        }
        let mut told = vec![false; n];
        for c in calls {
            for w in &c.after {
                told[*w] |= calls[*w].lane != c.lane;
            }
        }
        let last = calls.iter().rposition(|c| c.lane == 1);
        if let Some(l) = last {
            told[l] = true;
        }
        Some(Self {
            order,
            told,
            last,
            events: HashMap::new(),
            start: None,
        })
    }

    /// The stream of call `i`.
    pub(super) fn stream(&self, i: usize) -> u32 {
        u32::from(self.order.calls()[i].lane == 1)
    }

    /// The calls of the other lane that call `i` waits for.
    fn waits(&self, i: usize) -> impl Iterator<Item = usize> + '_ {
        let calls = self.order.calls();
        calls[i]
            .after
            .iter()
            .copied()
            .filter(move |w| calls[*w].lane != calls[i].lane)
    }

    /// Before call `i`: its stream waits for what it waits for. Before the first one lane 1 is
    /// forked off, if its first call waits for none: a stream joins a capture only by a wait.
    pub(super) fn before(&mut self, i: usize, rt: &mut DriverRuntime) -> Result<(), VendorError> {
        if i == 0 {
            let first = self.order.calls().iter().position(|c| c.lane == 1);
            if first.is_some_and(|f| self.waits(f).next().is_none()) {
                let e = rt.event_create(0)?;
                self.start = Some(e);
                rt.event_record_on(0, e)?;
                rt.stream_wait_event(1, e)?;
            }
        }
        self.waits(i).try_for_each(|w| {
            let e = self.events.get(&w).ok_or(VendorError::INVALID_VALUE)?;
            rt.stream_wait_event(self.stream(i), *e)
        })
    }

    /// Behind call `i`: its event, if a call waits for it. Behind the last call of all, stream 0
    /// waits for the last one of lane 1.
    pub(super) fn behind(&mut self, i: usize, rt: &mut DriverRuntime) -> Result<(), VendorError> {
        if self.told[i] {
            let e = rt.event_create(0)?;
            self.events.insert(i, e);
            rt.event_record_on(self.stream(i), e)?;
        }
        match self.last {
            Some(l) if i + 1 == self.told.len() => {
                rt.stream_wait_event(0, *self.events.get(&l).ok_or(VendorError::INVALID_VALUE)?)
            }
            _ => Ok(()),
        }
    }

    /// The capture is closed, so its events are edges and nobody waits for them any more.
    pub(super) fn end(self, rt: &mut DriverRuntime) -> Result<(), VendorError> {
        self.start
            .into_iter()
            .chain(self.events.into_values())
            .try_for_each(|e| rt.event_destroy(e))
    }
}
