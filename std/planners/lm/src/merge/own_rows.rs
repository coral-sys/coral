//! **An attention in the unit that computes the rows it attends to** ([`split`]): its port keeps
//! what the pages had before the step, and its operand goes on from there with the values that the
//! unit makes for the rows of the request up to its own (`OperandWire::Extended`).
//!
//! With `len[r]` the length of request `r` after the step and `T[r]` its first row in it, the
//! request had `old = len[r] - T[r + 1] + T[r]` positions before the step. Member `j` of a port is
//! position `low + k * j + k - 1`: `k` is 1 where each position has a row of its own, and `low` is
//! where a window begins, or 0. Where each block of `k` positions has one row, `low` is 0. So the
//! port keeps the members with `old - low - k * j - k >= 0`, and that is its new guard.
//!
//! **How many these are** is `old` itself for a text read from its first position on. Behind a
//! window `old - low` may be below 0, in a step of more rows than the window has positions, and for
//! blocks the number is a quotient. No sum of words says either, so the count is a word of the
//! host, which the part's own facts name ([`had_facts`], [`before_facts`]). They are compared
//! whole, their words in the order in which the host's tables and the plan verifier have them.
use super::buffers::stored_in;
use super::join::konst;
use super::NotExtended;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;

/// A value that the unit computes for each of its items and stores.
pub(super) struct Kept {
    /// The buffers that it is stored in.
    pub(super) at: Vec<BufferIxWire>,
    pub(super) node: NodeIdWire,
    /// The body node that computes it.
    pub(super) body: u64,
    /// The pin by which each item finds its place, for a value that lies there once a block of
    /// positions and not once a position: the row of the pool that the item's block has, which is
    /// not the block's number in its request. `None`: a place for each item.
    pub(super) at_pin: Option<PinWire>,
}

/// What an operand goes on with behind its port.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) struct GoesOn {
    /// The body node that computes it.
    pub(super) body: u64,
    /// How many members the operand has with the port's.
    pub(super) count: AffineWire,
    /// Whose values stand behind the port's members.
    pub(super) own: OwnItemsWire,
}

/// The coordinates of a page port: the item, the member and the request.
const ITEM: u64 = 0;
const MEMBER: u64 = 1;
const REQUEST: u64 = 3;

/// The coordinates of a fact about each row and its request.
const ROW: u64 = 0;
const ITS_REQUEST: u64 = 1;
/// The coordinate of a fact about each request.
const EACH_REQUEST: u64 = 0;

/// The group of the keys that name a row of the step by its place in it.
const ROWS_OF_THE_STEP: i64 = -2;

/// `constant` and each of `dims` times its number, and `words`.
fn term(constant: i64, dims: &[(i64, u64)], words: Vec<(i64, WordWire)>) -> AffineWire {
    AffineWire {
        linear: LinearWire {
            constant,
            terms: dims.iter().map(|(k, d)| (*k, VarWire::Dim(*d))).collect(),
            stride_terms: vec![],
        },
        words,
    }
}

/// Entry `r + more` of the table that `first` is entry `r` of.
fn further(first: &WordWire, more: i64) -> WordWire {
    let mut w = first.clone();
    w.index.constant += more;
    w
}

/// `T[r]`, if the pin says that row `t` is one of request `r` from `T[r]` on: its first guard is
/// `t - T[r]`.
fn first_row(pin: &PinWire) -> Option<&WordWire> {
    let guard = pin.guards.first()?;
    let [(_, first)] = &guard.words[..] else {
        return None;
    };
    let from_it = *guard == term(0, &[(1, ITEM)], vec![(-1, first.clone())]);
    let by_request = first.index.terms == [(1, VarWire::Dim(REQUEST))];
    (from_it && by_request && first.index.stride_terms.is_empty()).then_some(first)
}

/// `w`, a word at coordinate `from` alone, at coordinate `to`.
fn at(w: &WordWire, from: u64, to: u64) -> WordWire {
    let mut w = w.clone();
    for (_, v) in &mut w.index.terms {
        if *v == VarWire::Dim(from) {
            *v = VarWire::Dim(to);
        }
    }
    w
}

/// The guards and the conclusion of a fact, without what it is said of.
type Said = (Vec<AffineWire>, AffineWire);

fn asks(facts: &[AssertWire], said: &Said) -> bool {
    facts.iter().any(|f| match f {
        AssertWire::AllHold {
            guards, conclusion, ..
        } => (guards, conclusion) == (&said.0, &said.1),
        _ => false,
    })
}

/// The word of which `facts` say all that `says` has. A fact of the form that is asked for has it
/// in front.
fn word_said(facts: &[AssertWire], says: &dyn Fn(&WordWire) -> Vec<Said>) -> Option<WordWire> {
    let mut in_front = facts.iter().filter_map(|f| match f {
        AssertWire::AllHold { conclusion, .. } => conclusion.words.first().map(|(_, w)| w),
        _ => None,
    });
    let all = |w: &&WordWire| says(w).iter().all(|said| asks(facts, said));
    in_front.find(all).cloned()
}

/// The words by which a port finds its members: how long a request is, its first row, and where
/// the reader's window begins.
struct Reads<'a> {
    len: WordWire,
    first: &'a WordWire,
    low: Option<&'a WordWire>,
}

impl Reads<'_> {
    /// `old - low`: the positions of the request from before the step, from the window's first on.
    fn old(&self) -> Vec<(i64, WordWire)> {
        let mut words = vec![
            (1, self.len.clone()),
            (-1, further(self.first, 1)),
            (1, self.first.clone()),
        ];
        words.extend(self.low.map(|w| (-1, w.clone())));
        words
    }

    /// The same words, or with `sign` -1 their negatives, as a fact has them whose request is
    /// coordinate `request`.
    fn old_in_fact(&self, sign: i64, request: u64) -> Vec<(i64, WordWire)> {
        let words = self.old().into_iter();
        words
            .map(|(k, w)| (sign * k, at(&w, REQUEST, request)))
            .collect()
    }

    /// Row `t` is one of request `r`, in a fact about both.
    fn own_row(&self) -> Vec<AffineWire> {
        let start = at(self.first, REQUEST, ITS_REQUEST);
        vec![
            term(0, &[(1, ROW)], vec![(-1, start.clone())]),
            term(-1, &[(-1, ROW)], vec![(1, further(&start, 1))]),
        ]
    }
}

/// **`had` is how many of a window's members were there before the step**: for each row
/// `max(0, old - low)`.
fn had_facts(r: &Reads<'_>, had: &WordWire) -> Vec<Said> {
    let own = r.own_row();
    let mut below = vec![(1, had.clone())];
    below.extend(r.old_in_fact(-1, ITS_REQUEST));
    let mut above = r.old_in_fact(1, ITS_REQUEST);
    above.push((-1, had.clone()));
    let some = term(-1, &[], vec![(1, had.clone())]);
    vec![
        (vec![], term(0, &[], vec![(1, had.clone())])),
        (own.clone(), term(0, &[], below)),
        (own.into_iter().chain([some]).collect(), term(0, &[], above)),
    ]
}

/// **`before` is how many blocks of `k` positions were closed before the step**: for each request
/// `old / k`, rounded down.
fn before_facts(r: &Reads<'_>, k: i64, before: &WordWire) -> Vec<Said> {
    let mut below = vec![(k, before.clone())];
    below.extend(r.old_in_fact(-1, EACH_REQUEST));
    let mut above = r.old_in_fact(1, EACH_REQUEST);
    above.push((-k, before.clone()));
    let says = |constant, words| (vec![], term(constant, &[], words));
    vec![
        says(0, vec![(1, before.clone())]),
        says(k - 1, below),
        says(0, above),
    ]
}

/// The length `len[r]` by which `facts` say that `closed[t]` blocks of `k` positions are closed at
/// row `t`: `k * closed[t] <= len[r] - T[r + 1] + t + 1`.
fn length_of(
    facts: &[AssertWire],
    first: &WordWire,
    k: i64,
    closed: &WordWire,
) -> Option<WordWire> {
    let says = |len: &WordWire| {
        let r = Reads {
            len: at(len, ITS_REQUEST, REQUEST),
            first,
            low: None,
        };
        let words = vec![
            (1, len.clone()),
            (-1, at(&further(first, 1), REQUEST, ITS_REQUEST)),
            (-k, closed.clone()),
        ];
        vec![(r.own_row(), term(1, &[(1, ROW)], words))]
    };
    word_said(facts, &says).map(|w| at(&w, ITS_REQUEST, REQUEST))
}

/// A word of a table with an entry for each row of the step, wherever the table begins in its
/// buffer.
fn of_row(w: &WordWire) -> bool {
    w.index.terms == [(1, VarWire::Dim(ITEM))] && w.index.stride_terms.is_empty()
}

/// **The port `p`, bound to `t`, with the rows from before the step alone, and what an operand goes
/// on with from there**, in a unit with the names `b` that has computed and stored `kept`. `facts`
/// are what the part that reads `p` asks for, and `rows` is the most rows that the step can have,
/// if a parameter says it.
///
/// # Errors
/// Why no operand of the unit's own rows reads what `p` does.
pub(super) fn split(
    p: &PortWire,
    t: &TargetWire,
    b: &BindingWire,
    kept: &[Kept],
    facts: &[AssertWire],
    rows: Option<i64>,
) -> Result<(PortWire, GoesOn), NotExtended> {
    if b.item_group != konst(ROWS_OF_THE_STEP) || b.item_index != term(0, &[(1, ITEM)], vec![]) {
        return Err(NotExtended::Items);
    }
    if p.mirror.is_some() {
        return Err(NotExtended::Mirror);
    }
    let first = p.pin.as_ref().and_then(first_row);
    let first = first.ok_or(NotExtended::NoPin)?;
    let of_its_request =
        t.group == term(0, &[(1, REQUEST)], vec![]) && t.pin == p.pin && p.zero.is_empty();
    // Member `j` is position `k * j + k - 1` of the request, from the window's first one on.
    let k = match t.index.linear.terms[..] {
        [(k, VarWire::Dim(MEMBER))] if k >= 1 && of_its_request => k,
        _ => return Err(NotExtended::Members),
    };
    let named = |low: Option<&WordWire>| {
        let from = low.map(|w| (1, w.clone())).into_iter().collect();
        t.index == term(k - 1, &[(k, MEMBER)], from)
    };
    // The guard that ends the members at the row's own, and the port's words and new count.
    let (room, reads, count, own) = match &p.members.words[..] {
        [(1, len), (-1, end), more @ ..] if k == 1 && *end == further(first, 1) => {
            let low = match more {
                [] => None,
                [(-1, low)] if of_row(low) => Some(low),
                _ => return Err(NotExtended::Members),
            };
            let up_to_own = p.members == term(1, &[(1, ITEM)], p.members.words.clone());
            if !up_to_own || !named(low) {
                return Err(NotExtended::Members);
            }
            let reads = Reads {
                len: len.clone(),
                first,
                low,
            };
            // Behind a window the sum may be below 0, but not in a step of no more rows than the
            // window has positions.
            let had = low.and_then(|_| word_said(facts, &|w| had_facts(&reads, w)));
            let fits = rows.is_some_and(|n| n <= p.view.bounds[MEMBER as usize].constant);
            let count = match had {
                Some(had) => vec![(1, had)],
                None if low.is_none() || fits => reads.old(),
                None => return Err(NotExtended::PastWindow),
            };
            let room = term(0, &[(1, ITEM), (-1, MEMBER)], p.members.words.clone());
            (room, reads, count, OwnItemsWire::up_to_reader())
        }
        [(1, closed)] if k > 1 && of_row(closed) => {
            let words = p.members.words.clone();
            if p.members != term(0, &[], words.clone()) || !named(None) {
                return Err(NotExtended::Members);
            }
            let len = length_of(facts, first, k, closed).ok_or(NotExtended::NoCount)?;
            let reads = Reads {
                len: len.clone(),
                first,
                low: None,
            };
            let before = word_said(facts, &|w| before_facts(&reads, k, w));
            let before = at(&before.ok_or(NotExtended::NoCount)?, EACH_REQUEST, REQUEST);
            // The row of the last position of the last block that is closed at the reader's.
            let last = vec![(1, further(first, 1)), (-1, len), (k, closed.clone())];
            let own = OwnItemsWire {
                last: term(-1, &[], last),
                every: k.unsigned_abs(),
            };
            (
                term(-1, &[(-1, MEMBER)], words),
                reads,
                vec![(1, before)],
                own,
            )
        }
        _ => return Err(NotExtended::Members),
    };
    let mut old = p.clone();
    let mut guards = old.view.guards.iter_mut().filter(|g| **g == room);
    let (Some(guard), None) = (guards.next(), guards.next()) else {
        return Err(NotExtended::Members);
    };
    *guard = term(-k, &[(-k, MEMBER)], reads.old());
    old.members = term(0, &[], count);
    let from = stored_in(&p.view);
    let made = kept.iter().rev().find(|x| {
        // A row for each position has a place of its own, one for each block that of its block.
        x.node == t.node && x.at == from && x.at_pin.is_some() == (k > 1)
    });
    let made = made.ok_or(NotExtended::Store)?;
    let goes_on = GoesOn {
        body: made.body,
        count: p.members.clone(),
        own,
    };
    Ok((old, goes_on))
}

#[cfg(test)]
mod tests;
