//! **Which weights go to the chips before the first launch**, and what the host still holds of them
//! ([`Early`]). The start packs every launch of every plan before it uploads the weights, so by
//! then it is known which array each launch takes of which range.
//!
//! These are lists and counts, and no proof rests on them: a wrong one sends an array that nobody
//! takes, or one later, and changes no byte. What is sent is asked of the memory again
//! (`launch/early.rs`).
use super::super::programs::{Call, Loaded};
use super::super::lies;
use super::super::words;
use super::{copy_of, Leaving, Span};
use super::launch::taking::same_array;
use crate::own::DeviceValue;
use coral_plan_schema::program::{ProgramArrayWire, ProgramTakesWire};
use std::collections::VecDeque;
use vstd::prelude::*;

verus! {

/// A copy with fewer bytes stays on the host though the chips have all of it, where the opener says
/// nothing else. A table of a step is changed in parts, and this is above the longest of them.
pub const HOST_KEEPS: u64 = 4 << 20;

/// The most bytes that the host holds of the weights that are on their way, one weight more or
/// less. Each is there twice until it has come: as the memory's bytes, and as those that the driver
/// reads. One of more than half of this goes alone.
pub const MOST_ON_THE_HOST: u64 = 4 << 30;

/// **What the device holds on the host of a load's bytes**, for a start, which has to know before a
/// device is open whether the host has room.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostHolds {
    /// The most bytes that the host holds of weights on their way, each of them twice, or twice the
    /// longest if that is more. When the chips are slower than what reads the checkpoint, the load
    /// waits. The bytes of the next weight may come meanwhile.
    pub weights: u64,
    /// The most bytes of zeros that are on their way at once, one store more. They go when all
    /// weights have come, so the two never stand together.
    pub zeros: u64,
    /// A copy with fewer bytes stays on the host, for as long as the device is open.
    pub keeps_below: u64,
}

/// Beside the checkpoint's own bytes a load therefore holds all copies shorter than `keeps_below`,
/// and of the longer ones at most `weights`, or twice the longest, and the longest once more. A
/// weight that comes in pieces is one copy, if its pieces come one behind another: the pieces of
/// others that are not whole meanwhile are in no bound.
///
/// **Long copies that do not leave are left out of that sum**, and no bound of this file counts
/// them ([`StayedCopy`] has them all, with the reason): two programs take one as different arrays,
/// a program takes a part of it or takes it for good, or its launch was not packed yet when its
/// bytes came. No start can see that before the launches are packed. A session has packed every
/// launch of every plan before it gives the device the first weight (`PathParts::open` comes before
/// `run_load`), so the last kind does not come up there. A plan that is served has none of the
/// others: a test over each such plan has to say so.
pub const HOST_HOLDS: HostHolds = HostHolds {
    weights: MOST_ON_THE_HOST,
    zeros: MOST_ON_THE_HOST / 2,
    keeps_below: HOST_KEEPS,
};

/// **What was sent to the chips before the first launch**, for the operator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EarlyWeights {
    /// How many arrays, one for each chip that has the weight.
    pub arrays: u64,
    /// Their bytes.
    pub bytes: u64,
    /// The bytes that the host still holds, in copies of every length.
    pub on_host: u64,
    /// The long copies among them.
    pub stayed: Vec<StayedCopy>,
}

/// A long copy that stayed on the host.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StayedCopy {
    /// Its bytes.
    pub bytes: u64,
    /// Why.
    pub why: &'static str,
}

/// **The zeros that went to the chips before the first launch**: what a program takes for good, and
/// nobody has written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EarlyZeros {
    /// How many arrays.
    pub arrays: u64,
    /// Their bytes.
    pub bytes: u64,
}

/// **Who hears what was sent early.** Each is told once, in this order, in the first wait after the
/// start's uploads, also when there was nothing to send. Nothing is promised of it.
pub trait HearsSent: Send {
    /// These weights were sent, and all of them have come.
    fn hears(&self, sent: &EarlyWeights);

    /// These zeros were sent behind them, and all have come.
    fn hears_zeros(&self, sent: &EarlyZeros);
}

/// An argument of a packed launch: its range, and what its program takes there.
pub(super) struct PackedTake {
    pub(super) span: Span,
    pub(super) takes: ProgramTakesWire,
}

/// A launch that was packed before: its program's place in the table, and its addresses.
pub(super) struct NotedCall {
    program: usize,
    at: Vec<u64>,
}

/// The weights of a start, between their pieces and their arrival.
pub(super) struct Early {
    /// A copy with fewer bytes stays on the host though the chips have all of it.
    pub(super) keeps: u64,
    /// The most bytes that the host holds of what is on its way.
    pub(super) most: u64,
    /// What the packed launches take, in the order of the addresses, each once.
    pub(super) names: Vec<PackedTake>,
    /// The launches whose names are in the list, each once, in the order of
    /// [`NotedCall::is_before`]. Every step packs its launches anew, and nearly all of them were
    /// packed before.
    pub(super) noted: Vec<NotedCall>,
    /// Whether the device took a launch. From then on nothing is sent before a launch asks for it.
    pub(super) launched: bool,
    /// Whether bytes came since the last wait.
    pub(super) changed: bool,
    /// Those of which bytes came, and that may be whole by them.
    pub(super) waiting: VecDeque<PackedTake>,
    /// Those that were sent, in that order.
    pub(super) going: VecDeque<Leaving>,
    pub(super) going_bytes: u64,
    /// What was sent.
    pub(super) sent: EarlyWeights,
    /// The arrays of zeros that were sent, in that order, each with its bytes.
    pub(super) zeros_going: VecDeque<(DeviceValue, u64)>,
    pub(super) zeros_going_bytes: u64,
    /// What was sent of them.
    pub(super) zeros: EarlyZeros,
    /// Who hears it. `None`: it was told, or nobody asked.
    pub(super) hears: Option<Box<dyn HearsSent>>,
}

fn same_span(a: Span, b: Span) -> bool {
    a.at == b.at && a.len == b.len
}

/// Whether two ranges share a byte.
fn share(a: Span, b: Span) -> bool {
    let (a_end, b_end) = (a.at.saturating_add(a.len), b.at.saturating_add(b.len));
    a.at < b_end && b.at < a_end
}

fn again(takes: &ProgramTakesWire) -> ProgramTakesWire {
    ProgramTakesWire { slot: takes.slot, array: copy_of(&takes.array), donated: takes.donated }
}

impl NotedCall {
    fn of(call: &Call) -> Self {
        let mut at = Vec::new();
        let mut i: usize = 0;
        while i < call.at.len()
            decreases call.at.len() - i,
        {
            at.push(call.at[i]);
            i += 1;
        }
        NotedCall { program: call.program, at }
    }

    /// The first place at which the addresses differ, or the length of the shorter list.
    fn differs(&self, call: &Call) -> usize {
        let mut i: usize = 0;
        while i < self.at.len() && i < call.at.len() && self.at[i] == call.at[i]
            decreases self.at.len() - i,
        {
            i += 1;
        }
        i
    }

    /// By the program, then by the first address that differs. All launches of one program have the
    /// same number of addresses.
    fn is_before(&self, call: &Call) -> bool {
        if self.program != call.program {
            return self.program < call.program;
        }
        let i = self.differs(call);
        if i < self.at.len() && i < call.at.len() {
            self.at[i] < call.at[i]
        } else {
            self.at.len() < call.at.len()
        }
    }

    fn is_same(&self, call: &Call) -> bool {
        self.program == call.program && self.at.len() == call.at.len() && self.differs(call)
            == self.at.len()
    }
}

impl Early {
    pub(super) fn new(keeps: u64, hears: Option<Box<dyn HearsSent>>) -> Self {
        Early {
            keeps,
            most: MOST_ON_THE_HOST,
            names: Vec::new(),
            noted: Vec::new(),
            launched: false,
            changed: false,
            waiting: VecDeque::new(),
            going: VecDeque::new(),
            going_bytes: 0,
            sent: EarlyWeights { arrays: 0, bytes: 0, on_host: 0, stayed: Vec::new() },
            zeros_going: VecDeque::new(),
            zeros_going_bytes: 0,
            zeros: EarlyZeros { arrays: 0, bytes: 0 },
            hears,
        }
    }

    /// All weights that were sent have come. `tell_unwritten` comes behind it in the same wait, or
    /// the device has ended.
    pub(super) fn tell(&self) {
        if let Some(hears) = &self.hears {
            hears.hears(&self.sent);
        }
    }

    /// All zeros that were sent have come. After it nothing is told any more.
    pub(super) fn tell_unwritten(&mut self) {
        let mut hears = None;
        core::mem::swap(&mut self.hears, &mut hears);
        if let Some(hears) = hears {
            hears.hears_zeros(&self.zeros);
        }
    }

    /// Name `i`, if its program takes it for good and every packed launch that names a byte of it
    /// takes just this array.
    pub(super) fn taken_for_good(&self, i: usize) -> Option<PackedTake> {
        if i >= self.names.len() {
            return None;
        }
        let one = &self.names[i];
        if !one.takes.donated || !self.one_way(one.span, &one.takes.array) {
            return None;
        }
        Some(PackedTake { span: one.span, takes: again(&one.takes) })
    }

    /// An array of `len` zeros was sent.
    pub(super) fn zeros_went(&mut self, value: DeviceValue, len: u64) {
        self.zeros_going_bytes = self.zeros_going_bytes.saturating_add(len);
        self.zeros.arrays = self.zeros.arrays.saturating_add(1);
        self.zeros.bytes = self.zeros.bytes.saturating_add(len);
        self.zeros_going.push_back((value, len));
    }

    /// Whether too much would be on its way with `len` bytes of zeros more.
    pub(super) fn is_too_much_zeros(&self, len: u64) -> bool {
        self.zeros_going_bytes.saturating_add(len) > self.most / 2
    }

    /// The oldest array of zeros that is on its way, taken out.
    pub(super) fn oldest_zeros(&mut self) -> (r: Option<DeviceValue>)
        ensures
            r is Some ==> final(self).zeros_going@.len() < old(self).zeros_going@.len(),
    {
        let (value, len) = self.zeros_going.pop_front()?;
        self.zeros_going_bytes = self.zeros_going_bytes.saturating_sub(len);
        Some(value)
    }

    /// How many of the names begin before `at`.
    fn before(&self, at: u64) -> (r: usize)
        ensures
            r <= self.names@.len(),
    {
        let (mut low, mut high) = (0usize, self.names.len());
        while low < high
            invariant
                low <= high <= self.names@.len(),
            decreases high - low,
        {
            let middle = low + (high - low) / 2;
            if self.names[middle].span.at < at {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        low
    }

    /// How many of the noted launches stand before `call`.
    fn calls_before(&self, call: &Call) -> (r: usize)
        ensures
            r <= self.noted@.len(),
    {
        let (mut low, mut high) = (0usize, self.noted.len());
        while low < high
            invariant
                low <= high <= self.noted@.len(),
            decreases high - low,
        {
            let middle = low + (high - low) / 2;
            if self.noted[middle].is_before(call) {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        low
    }

    /// Remembers what a packed launch takes. One that was packed before adds no name, so it is
    /// found by its addresses and its arguments are not looked at.
    ///
    /// The list grows after the first launch too: a step size may be packed only then, and
    /// [`Early::one_way`] has to know what it takes before the host gives a copy up.
    pub(super) fn note(&mut self, program: &Loaded, call: &Call) {
        let place = self.calls_before(call);
        if place < self.noted.len() && self.noted[place].is_same(call) {
            return;
        }
        self.noted.insert(place, NotedCall::of(call));
        let mut i: usize = 0;
        while i < program.wire.takes.len()
            decreases program.wire.takes.len() - i,
        {
            let takes = &program.wire.takes[i];
            let slot = takes.slot as usize;
            if slot < call.at.len() {
                if let Some(len) = lies::bytes(&takes.array) {
                    self.add(Span { at: call.at[slot], len }, takes);
                }
            }
            i += 1;
        }
    }

    fn add(&mut self, span: Span, takes: &ProgramTakesWire) {
        // Every launch of a plan names its weights anew, so most are known.
        let first = self.before(span.at);
        let mut i = first;
        while i < self.names.len()
            decreases self.names.len() - i,
        {
            let known = &self.names[i];
            if known.span.at != span.at {
                break;
            }
            if same_span(known.span, span) && known.takes.donated == takes.donated && same_array(
                &known.takes.array,
                &takes.array,
            ) {
                return;
            }
            i += 1;
        }
        self.names.insert(first, PackedTake { span, takes: again(takes) });
    }

    /// Whether every packed launch that names a byte of `span` takes all of it as `array`. Then no
    /// launch needs the host's bytes once the chips have that array.
    pub(super) fn one_way(&self, span: Span, array: &ProgramArrayWire) -> bool {
        let mut i: usize = 0;
        while i < self.names.len()
            decreases self.names.len() - i,
        {
            let named = &self.names[i];
            if share(named.span, span) && !(same_span(named.span, span) && same_array(
                &named.takes.array,
                array,
            )) {
                return false;
            }
            i += 1;
        }
        true
    }

    /// Why the host keeps its copy of `span`.
    pub(super) fn why_it_stays(&self, span: Span) -> &'static str {
        let mut first: Option<usize> = None;
        let mut i: usize = 0;
        while i < self.names.len()
            invariant
                first matches Some(k) ==> k < self.names.len(),
            decreases self.names.len() - i,
        {
            let named = &self.names[i];
            if share(named.span, span) {
                if !same_span(named.span, span) {
                    return words::STAYS_FOR_A_PART;
                }
                if named.takes.donated {
                    return words::STAYS_FOR_GOOD;
                }
                if let Some(k) = first {
                    if !same_array(&self.names[k].takes.array, &named.takes.array) {
                        return words::STAYS_FOR_TWO_TYPES;
                    }
                }
                first = Some(i);
            }
            i += 1;
        }
        if first.is_some() {
            words::STAYS_UNTIL_TAKEN
        } else {
            words::STAYS_UNNAMED
        }
    }

    /// Bytes came for `span`: every weight that has some of them may be whole now.
    pub(super) fn bytes_came(&mut self, span: Span) {
        self.changed = true;
        let mut i: usize = 0;
        while i < self.names.len()
            decreases self.names.len() - i,
        {
            let named = &self.names[i];
            if named.span.at >= span.at.saturating_add(span.len) {
                return;
            }
            if !named.takes.donated && share(named.span, span) {
                self.waiting.push_back(PackedTake { span: named.span, takes: again(&named.takes) });
            }
            i += 1;
        }
    }

    /// Whether the host would hold too much with one more weight of `len` bytes on its way.
    pub(super) fn is_too_much(&self, len: u64) -> bool {
        self.going_bytes.saturating_add(len) > self.most / 2
    }

    /// A weight was sent as `arrays` arrays.
    pub(super) fn went(&mut self, one: Leaving, arrays: usize)
        ensures
            final(self).waiting@ == old(self).waiting@,
    {
        self.going_bytes = self.going_bytes.saturating_add(one.span.len);
        self.sent.arrays = self.sent.arrays.saturating_add(arrays as u64);
        self.sent.bytes = self.sent.bytes.saturating_add(
            one.span.len.saturating_mul(arrays as u64),
        );
        self.going.push_back(one);
    }

    /// The oldest that is on its way, taken out.
    pub(super) fn oldest(&mut self) -> (r: Option<Leaving>)
        ensures
            final(self).waiting@ == old(self).waiting@,
            r is Some ==> final(self).going@.len() < old(self).going@.len(),
            r is None ==> old(self).going@.len() == 0 && final(self).going@ == old(self).going@,
    {
        let first = self.going.pop_front()?;
        self.going_bytes = self.going_bytes.saturating_sub(first.span.len);
        Some(first)
    }

    /// The one that was taken out goes on.
    pub(super) fn goes_on(&mut self, first: Leaving)
        ensures
            final(self).waiting@ == old(self).waiting@,
    {
        self.going_bytes = self.going_bytes.saturating_add(first.span.len);
        self.going.push_front(first);
    }
}

} // verus!
#[cfg(test)]
impl super::RangeContents {
    /// A test's bound for what the host holds of the weights that it sends.
    pub(in crate::seam) fn holds_at_most(&mut self, most: u64) {
        self.early.most = most;
    }

    /// A test's zeros that are called sent, and were not.
    pub(in crate::seam) fn says_that_zeros_went(&mut self, value: DeviceValue) {
        self.early.zeros_went(value, 1);
    }

    /// The bytes that the memory has on the host.
    pub(in crate::seam) fn host_bytes(&self) -> u64 {
        let laid = (0..=self.next).filter_map(|n| match self.laid.get(&n) {
            Some(super::Laid::Host { bytes, .. }) => Some(bytes.len() as u64),
            _ => None,
        });
        laid.sum()
    }
}

#[cfg(test)]
mod tests {
    use super::{Early, NotedCall};
    use crate::seam::programs::Call;

    /// A launch is found again whichever were noted before it, and one that differs in its program
    /// or in any address is another.
    #[test]
    fn a_noted_launch_is_found_again() {
        let mut early = Early::new(0, None);
        let call = |k: u64| Call {
            program: (k % 3) as usize,
            text: [0; 32],
            at: vec![k / 3 % 2, 5, k / 6 % 7, k / 42],
        };
        for round in 0..2 {
            // 59 has no factor in common with 126, so each comes once, out of order.
            for k in (0..126).map(|k| k * 59 % 126) {
                let call = call(k);
                let place = early.calls_before(&call);
                let known = early.noted.get(place).is_some_and(|it| it.is_same(&call));
                assert_eq!(known, round == 1, "{k}");
                if !known {
                    early.noted.insert(place, NotedCall::of(&call));
                }
            }
            assert_eq!(early.noted.len(), 126);
        }
    }
}
