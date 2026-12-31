//! **Which event of a unit leaves a fact, and where in its list** ([`Given`]). A wide step's unit
//! has many events that each wait for all before them and ask all of those for each fact, so the
//! key of a fact is made once.
use super::visit::assert_key;
use coral_plan_schema::data::AssertWire;
use std::cell::RefCell;
use std::collections::BTreeMap;

/// The facts that the events of a unit leave, by event.
pub(super) struct Given<'a> {
    of: Vec<(&'a [AssertWire], RefCell<Seen>)>,
}

/// What was read of one event's list: how many facts, and by each key its first place.
#[derive(Default)]
struct Seen {
    read: usize,
    at: BTreeMap<String, usize>,
}

impl<'a> Given<'a> {
    /// Of the lists `facts`, one an event. None is read yet.
    pub(super) fn new(facts: impl Iterator<Item = &'a [AssertWire]>) -> Given<'a> {
        Given {
            of: facts.map(|list| (list, RefCell::default())).collect(),
        }
    }

    /// The first place of the fact `key` in the list of event `event`. The list is read no further
    /// than that place. `None`: the event does not leave the fact.
    pub(super) fn place(&self, event: u64, key: &str) -> Option<usize> {
        let (facts, seen) = self.of.get(event as usize)?;
        let seen = &mut *seen.borrow_mut();
        while !seen.at.contains_key(key) {
            let made = assert_key(facts.get(seen.read)?);
            seen.at.entry(made).or_insert(seen.read);
            seen.read += 1;
        }
        seen.at.get(key).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coral_plan_schema::data::{AffineWire, LinearWire};

    fn fact(rank: u64) -> AssertWire {
        let linear = LinearWire {
            constant: 0,
            terms: vec![],
            stride_terms: vec![],
        };
        AssertWire::AllHold {
            rank,
            bounds: vec![],
            guards: vec![],
            conclusion: AffineWire {
                linear,
                words: vec![],
            },
        }
    }

    /// The first of two places counts, whichever fact was asked before, and a list is read only as
    /// far as the answer.
    #[test]
    fn a_fact_is_found_at_its_first_place_and_the_rest_is_not_read() {
        let (first, second) = ([fact(3), fact(4), fact(3), fact(5)], [fact(5)]);
        let given = Given::new([&first[..], &second[..]].into_iter());
        let place = |event, rank| given.place(event, &assert_key(&fact(rank)));
        let read = || {
            given
                .of
                .iter()
                .map(|(_, seen)| seen.borrow().read)
                .collect::<Vec<_>>()
        };
        assert_eq!((place(0, 4), read()), (Some(1), vec![2, 0]));
        assert_eq!((place(0, 3), read()), (Some(0), vec![2, 0]));
        assert_eq!(
            (place(0, 5), place(0, 3), read()),
            (Some(3), Some(0), vec![4, 0])
        );
        assert_eq!((place(0, 6), place(1, 3), place(2, 5)), (None, None, None));
        assert_eq!(place(1, 5), Some(0));
    }
}
