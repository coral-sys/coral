//! **Does the memory check see what each pointer does?** ([`moved`]). One pointer of one launch is
//! moved by [`STEP`] bytes, all else as in the right run, and the run has to show it
//! ([`Controls::shows`]). A pointer whose move shows nothing is told by name: either there is a
//! reason in the contract, or the check is blind there.
//!
//! | a slot is | when |
//! |---|---|
//! | [`Said::Seen`] | the outputs are others, or a byte changed that no launch may write |
//! | [`Said::SeenOverOthers`] | the same, once other numbers stand in its buffer: its own repeat after the move's bytes, as a weight that is 1 everywhere |
//! | [`Said::ByFact`] | the launches that ran left words for the unit itself that break an entry fact, and the right ones leave none such |
//! | [`Said::Stopped`] | such a fact stopped the run, and nothing says that the pointer did it: not asked |
//! | [`Said::Blind`] | nothing shows it. With a reason ([`Why`]) that is right; without one it is a fault of the check or of the contract |
//! | [`Said::NotMoved`] | it is not launched: other bytes there would send the kernel out of its memory ([`Not`]) |
//!
//! Whole numbers that a launch reads are never moved: a kernel follows an index, a count or a
//! schedule, and does not check it. The words of a table are asked by themselves
//! ([`super::words`]); any others are told as not asked. Whole numbers that are only written, such
//! as the tokens that a sampler picks, move like the rest.
use super::memory::{Controls, Edit, Shown, Unit, R};
use super::ranges::{both, joined, read_for_more, without, Span};
use std::collections::BTreeSet;

/// How far a pointer is moved: what the buffers of a plan are aligned to, so that a kernel that
/// loads several numbers at once still may.
pub const STEP: i64 = 256;

/// One pointer that a launch is given.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slot {
    pub launch: usize,
    /// Its place among the launch's arguments.
    pub slot: usize,
    /// What it holds on each GPU that makes the launch. An edit moves it on all of them.
    pub on: Vec<On>,
    /// Whether the engine can give the launch another address there: it cannot for a collective,
    /// nor for a library's workspace.
    pub movable: bool,
    /// Whether a launch of the unit reads whole numbers there: by the contract's views of the
    /// buffer, those of other launches with them.
    pub whole_numbers: bool,
    /// Whether they are index words that the step uploaded for a view of the contract: a table.
    pub table: bool,
    /// Whether an input, an output or another launch of the unit has the buffer.
    pub named: bool,
    /// Whether the launch is a library's product. Its binding refuses an operand that does not lie
    /// whole in one allocation; a kernel of ours is not asked that.
    pub product: bool,
}

/// One GPU's address in a slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct On {
    pub to: u64,
    /// The plan's number of that buffer.
    pub number: u64,
    /// The whole buffer that it points into: no launch goes beyond it.
    pub buffer: Span,
    /// What the unit's launches may write there.
    pub writes: Vec<Span>,
}

/// **A unit whose pointers are known.**
pub trait Pointers: Unit {
    /// Every pointer of every launch, in order.
    ///
    /// # Errors
    /// What the engine gives.
    fn pointers(&self) -> R<Vec<Slot>>;
}

/// Why nothing may show a moved pointer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// Slot `slot` of the same launch holds the same address, and its move was seen: the contract
    /// does not say which of them a kernel reads.
    SameAddress { slot: usize },
    /// No input, no output and no other launch has the buffer: a library's workspace, or the
    /// kernels' error word. The engine cannot move the first and does not move the second. A right
    /// run need not touch it.
    Unnamed,
}

/// **What a pointer goes to that no port names and no launch shows**, in the words by which the
/// question is told: an error word, a work buffer, or neither. `stored`: it lies in the step's
/// storage and what is around it was compared, so it took the fill of each run and its old bytes
/// were tried two ways. `kept`: the unit reads it before it writes it; `unnamed`: it only reads it.
/// `reader`: the unit of the plan that reads the buffer for more than to write it again.
#[must_use]
pub fn unnamed(stored: bool, kept: bool, unnamed: bool, reader: Option<usize>) -> String {
    match (reader, stored, kept) {
        (Some(n), ..) => format!("a buffer that no port names, and unit {n} reads it"),
        (None, true, true) => {
            "an error word that nothing in the plan reads but to write it again".into()
        }
        (None, true, false) if !unnamed => {
            "a work buffer, whose old bytes were tried two ways".into()
        }
        _ => "a buffer that nobody else has".into(),
    }
}

/// **What a unit of a plan does to the plan's buffers**, by their numbers.
#[derive(Clone, Debug, Default)]
pub struct Does {
    /// What each event reads, and what it writes, in order; the outputs are written after all of
    /// them.
    pub events: Vec<(Vec<u64>, Vec<u64>)>,
    /// The buffers of its inputs, and those that hold its index words or a word of a fact.
    pub named: Vec<u64>,
    /// It launches nothing on a GPU: the host reads when it comes to it.
    pub by_the_host: bool,
}

impl Does {
    /// Whether it reads the buffer `b` for more than to write it again ([`read_for_more`]).
    fn reads(&self, b: u64) -> bool {
        let only = |x: &[u64]| x.iter().copied().filter(|x| *x == b).collect::<Vec<u64>>();
        let events: Vec<_> = self
            .events
            .iter()
            .map(|(r, w)| (only(r), only(w)))
            .collect();
        read_for_more(&events, &only(&self.named))
    }

    /// What it does first to what stands in the buffer `b`: `Some(true)`, it reads it, for more
    /// than to write it again; `Some(false)`, it writes over it without a look; `None`, neither. An
    /// event that reads the buffer and writes it, as one that adds to an error word, does neither.
    fn first(&self, b: u64) -> Option<bool> {
        let of = |(r, w): &(Vec<u64>, Vec<u64>)| match (r.contains(&b), w.contains(&b)) {
            (true, false) => Some(true),
            (false, true) => Some(false),
            _ => None,
        };
        if self.named.contains(&b) {
            Some(true)
        } else {
            self.events.iter().find_map(of)
        }
    }
}

/// **The unit that reads what the unit `u` of a plan leaves in its buffer `own`**, by its number. A
/// unit that is `None` could read anything. The storage gives the place of a buffer to others after
/// it: `over` has the numbers whose places lie over `own`'s. A unit after `u` that reads one of
/// these before a unit has written it reads what `u` left, as where a buffer is a part of a larger
/// one that has a number too. Once a unit has written it, its bytes are that one's, also in the
/// rows that no request has. The host may come to its read late, so a read of the host's that
/// stands before `u` counts.
#[must_use]
pub fn reader(units: &[Option<Does>], u: usize, own: u64, over: &BTreeSet<u64>) -> Option<usize> {
    let all = |x: &Option<Does>| x.as_ref().is_none_or(|x| x.reads(own));
    if let Some(n) = units.iter().position(all) {
        return Some(n);
    }
    let units: Vec<&Does> = units.iter().flatten().collect();
    let early = |x: &&Does| x.by_the_host && over.iter().any(|b| x.reads(*b));
    if let Some(n) = units.iter().take(u + 1).position(early) {
        return Some(n);
    }
    let mut left = over.clone();
    for (n, x) in units.iter().enumerate().skip(u + 1) {
        if left.iter().any(|b| x.first(*b) == Some(true)) {
            return Some(n);
        }
        left.retain(|b| x.first(*b).is_none());
    }
    None
}

/// Why a pointer was not moved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Not {
    WholeNumbers,
    /// The same, of a table: each word of it is asked by itself.
    Words,
    /// The engine gives the launch no other address there.
    Fixed,
    /// The server holds no memory on either side of the buffer; for a library's product, none in
    /// the same allocation.
    Edge,
    /// On each side where there is memory, what is written through it would land on whole numbers
    /// of another buffer: a kernel follows an index that it finds there, out of its memory, and the
    /// driver ends the program or stands.
    OverNumbers,
}

/// What was seen of one pointer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Said {
    /// Moved by so many bytes, and seen.
    Seen(i64),
    /// The same, over other numbers in its buffer: its own repeat after so many bytes, so that a
    /// move shows nothing there whatever a kernel reads.
    SeenOverOthers(i64),
    /// Moved by so many bytes, and [`Shown::Fact`].
    ByFact(i64),
    /// Moved by so many bytes, and [`Shown::Stopped`].
    Stopped(i64),
    Blind(Option<Why>),
    NotMoved(Not),
}

/// **What the moves of one unit showed**, a line for each pointer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Moved(pub Vec<(Slot, Said)>);

impl Moved {
    /// The slots that nothing showed and no reason excuses, as (launch, slot).
    #[must_use]
    pub fn blind(&self) -> Vec<(usize, usize)> {
        self.0
            .iter()
            .filter(|(_, said)| *said == Said::Blind(None))
            .map(|(s, _)| (s.launch, s.slot))
            .collect()
    }
}

/// `s` moved by `by` bytes.
fn shifted(s: Span, by: i64) -> Option<Span> {
    Some(Span {
        at: s.at.checked_add_signed(by)?,
        ..s
    })
}

/// **Each pointer of `u` moved alone.** To be asked of a unit that the memory check finds clean.
/// Its memory is put back after it.
///
/// # Errors
/// As the memory check; a pointer outside its buffer; a unit without a pointer.
pub fn moved<U: Pointers>(u: &mut U) -> R<Moved> {
    let (name, slots) = (u.name(), u.pointers()?);
    if slots.is_empty() {
        return Err(format!(
            "{name}: no launch has a pointer, so nothing to move"
        ));
    }
    let outside = |o: &On| o.to < o.buffer.at || o.to >= o.buffer.end();
    if let Some(s) = slots
        .iter()
        .find(|s| s.on.is_empty() || s.on.iter().any(outside))
    {
        return Err(format!(
            "{name}: launch {} slot {} points outside its buffer",
            s.launch, s.slot
        ));
    }
    let each: Vec<Span> = u.held().into_iter().map(|h| h.2).collect();
    let held = joined(each.clone());
    // Two allocations may touch, and joined they are one range: over their border a product is not
    // launched.
    let there = |x: Span, product: bool| {
        if product {
            each.iter().any(|h| without(&[x], &[*h]).is_empty())
        } else {
            without(&[x], &held).is_empty()
        }
    };
    let inside = |s: &Slot, by: i64| {
        s.on.iter()
            .all(|o| shifted(o.buffer, by).is_some_and(|x| there(x, s.product)))
    };
    // What is written through a pointer, by its buffer's writes: of one that is only read here too,
    // so some that would do no harm stay.
    let writes = |s: &Slot, by: i64| -> Vec<Span> {
        joined(
            s.on.iter()
                .flat_map(|o| &o.writes)
                .filter_map(|x| shifted(*x, by))
                .collect(),
        )
    };
    let numbers = joined(
        slots
            .iter()
            .filter(|s| s.whole_numbers)
            .flat_map(|s| s.on.iter().map(|o| o.buffer))
            .collect(),
    );
    let mut controls = Controls::new(u)?;
    let mut out: Vec<(Slot, Said)> = Vec::new();
    for s in slots {
        let room: Vec<i64> = [STEP, -STEP]
            .into_iter()
            .filter(|by| inside(&s, *by))
            .collect();
        let said = match room
            .iter()
            .copied()
            .find(|by| both(&writes(&s, *by), &numbers).is_empty())
        {
            _ if s.table => Said::NotMoved(Not::Words),
            _ if !s.named && (s.whole_numbers || !s.movable) => Said::Blind(Some(Why::Unnamed)),
            _ if s.whole_numbers => Said::NotMoved(Not::WholeNumbers),
            _ if !s.movable => Said::NotMoved(Not::Fixed),
            None if room.is_empty() => Said::NotMoved(Not::Edge),
            None => Said::NotMoved(Not::OverNumbers),
            Some(by) => {
                let edit = Edit::Pointer {
                    launch: s.launch,
                    slot: s.slot,
                    by,
                };
                match controls.shows(edit, &writes(&s, by))? {
                    Shown::Result => Said::Seen(by),
                    Shown::Fact(_) => Said::ByFact(by),
                    Shown::Stopped(_) => Said::Stopped(by),
                    Shown::Nothing if !s.named => Said::Blind(Some(Why::Unnamed)),
                    Shown::Nothing => {
                        let buffers: Vec<Span> = s.on.iter().map(|o| o.buffer).collect();
                        let only_read = s.on.iter().all(|o| o.writes.is_empty());
                        let shown = if only_read {
                            controls.shows_over_others(edit, by.unsigned_abs(), &buffers, &[])?
                        } else {
                            None
                        };
                        match shown {
                            Some(Shown::Result) => Said::SeenOverOthers(by),
                            _ => Said::Blind(None),
                        }
                    }
                }
            }
        };
        out.push((s, said));
    }
    controls.end()?;
    // Another slot with the same address excuses a blind one only if its own move was seen.
    let seen: Vec<Slot> = out
        .iter()
        .filter(|x| {
            matches!(
                x.1,
                Said::Seen(_) | Said::SeenOverOthers(_) | Said::ByFact(_)
            )
        })
        .map(|x| x.0.clone())
        .collect();
    for (s, said) in out
        .iter_mut()
        .filter(|(_, said)| *said == Said::Blind(None))
    {
        let same = |x: &&Slot| {
            let there =
                x.on.iter()
                    .zip(&s.on)
                    .all(|(a, b)| (a.buffer.gpu, a.to) == (b.buffer.gpu, b.to));
            x.launch == s.launch && x.on.len() == s.on.len() && there
        };
        *said = Said::Blind(
            seen.iter()
                .find(same)
                .map(|x| Why::SameAddress { slot: x.slot }),
        );
    }
    Ok(Moved(out))
}
