//! **What a step may ask of a plan's two lists of rows** ([`row_lists`]), as plain numbers for a
//! scheduler: how many groups of rows of one request it may have, and how many small requests. They
//! are the lengths of the plan's own tables (`record_numbers`), so there is no second place where
//! they stand. The scheduler deals out no more than they hold. Nothing rests on it: the writer
//! counts the entries of each step itself, and refuses one that has more (`StepFault::Entries`).
use super::kept_block::entries::EntryList;
use super::record_numbers::{NumberWord, NumbersPlan};
use vstd::prelude::*;

verus! {

/// The places of a plan's two lists.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RowLists {
    /// The most groups in a step.
    pub groups: u32,
    /// The most rows of a group. A request's rows are cut every so many from its first.
    pub rows: u32,
    /// A request with so many rows in the step, or fewer, is a small one and has no group.
    pub small: u32,
    /// The most small requests in a step.
    pub small_requests: u32,
}

/// **The lists of the plan whose tables of numbers are `plan`.** `Ok(None)`: it has none, and any
/// step that fits its other sizes is right. `Err`: it has one without the other, or two that cut
/// the rows in different ways, and no four numbers say what a step may ask of it. Of two tables
/// that say the same the shorter one counts.
pub fn row_lists(plan: &[NumbersPlan]) -> (r: Result<Option<RowLists>, &'static str>) {
    let mut groups: Option<(u32, u32, u32)> = None;
    let mut small: Option<(u32, u32)> = None;
    let mut i: usize = 0;
    while i < plan.len()
        decreases plan@.len() - i,
    {
        let places = plan[i].words;
        match plan[i].what {
            NumberWord::List(EntryList::Groups(b, s)) => {
                groups =
                Some(
                    match groups {
                        None => (places, b, s),
                        Some((had, b0, s0)) => {
                            if b0 != b || s0 != s {
                                return Err("two lists of groups that cut a request's rows apart");
                            }
                            (
                                if places < had {
                                    places
                                } else {
                                    had
                                },
                                b,
                                s,
                            )
                        },
                    },
                );
            },
            NumberWord::List(EntryList::Small(s)) => {
                small =
                Some(
                    match small {
                        None => (places, s),
                        Some((had, s0)) => {
                            if s0 != s {
                                return Err("two lists of small requests that are not alike");
                            }
                            (
                                if places < had {
                                    places
                                } else {
                                    had
                                },
                                s,
                            )
                        },
                    },
                );
            },
            _ => {},
        }
        i += 1;
    }
    match (groups, small) {
        (None, None) => Ok(None),
        (Some((groups, rows, s)), Some((small_requests, small))) => if s == small {
            Ok(Some(RowLists { groups, rows, small, small_requests }))
        } else {
            Err("a request is small by one list and not by the other")
        },
        _ => Err("a list of groups without one of small requests, or the other way round"),
    }
}

/// The most entries that list `l` can need in a step of `rows` rows of `requests` requests,
/// however the rows are dealt out and however long the requests are: each request has a row that
/// ends a block, and one more for each further `k` of its rows. `None` for the groups: a step may
/// need more of them than a plan has places, and the scheduler keeps to these ([`row_lists`]).
fn most_entries(l: EntryList, rows: u32, requests: u32) -> (n: Option<u32>) {
    let few = if rows < requests {
        rows
    } else {
        requests
    };
    match l {
        EntryList::Closing(0) => Some(rows),
        EntryList::Closing(k) => Some(few + (rows - few) / k),
        EntryList::Groups(_, _) => None,
        EntryList::Small(_) => Some(few),
    }
}

/// **The first list of the plan that a step can overfill whatever its scheduler does**, for steps
/// of `rows` rows of `requests` requests: how many places it has, and how many a step can need.
/// Such a plan does not open, so that no scheduler has to count these entries.
pub fn find_short_list(plan: &[NumbersPlan], rows: u32, requests: u32) -> (r: Option<(u32, u32)>) {
    let mut i: usize = 0;
    while i < plan.len()
        decreases plan@.len() - i,
    {
        if let NumberWord::List(l) = plan[i].what {
            if let Some(needed) = most_entries(l, rows, requests) {
                if plan[i].words < needed {
                    return Some((plan[i].words, needed));
                }
            }
        }
        i += 1;
    }
    None
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::staged_facts::kept_block::step_words::StepWord;
    use coral_spec::model::value::WordKindData::I32;

    fn table(words: u32, what: NumberWord) -> NumbersPlan {
        NumbersPlan {
            at: 0,
            kind: I32,
            words,
            what,
        }
    }

    fn groups(places: u32, b: u32, small: u32) -> NumbersPlan {
        table(places, NumberWord::List(EntryList::Groups(b, small)))
    }

    fn small(places: u32, small: u32) -> NumbersPlan {
        table(places, NumberWord::List(EntryList::Small(small)))
    }

    /// The tables of V4's largest step, in any order and beside others.
    #[test]
    fn a_plan_says_its_places() {
        let others = [
            table(1_024, NumberWord::Step(StepWord::Closed(4))),
            table(288, NumberWord::List(EntryList::Closing(4))),
            table(32, NumberWord::ClosedBefore(4)),
        ];
        let want = Ok(Some(RowLists {
            groups: 6,
            rows: 256,
            small: 1,
            small_requests: 32,
        }));
        assert_eq!(
            row_lists(&others),
            Ok(None),
            "closing rows alone are no limit"
        );
        let mut all = others.to_vec();
        all.extend([small(32, 1), groups(6, 256, 1)]);
        assert_eq!(row_lists(&all), want);
        all.reverse();
        assert_eq!(row_lists(&all), want);
        all.extend([groups(7, 256, 1), small(40, 1)]);
        assert_eq!(row_lists(&all), want, "the shorter table counts");
        all.push(groups(5, 256, 1));
        assert_eq!(row_lists(&all).map(|l| l.map(|l| l.groups)), Ok(Some(5)));
    }

    /// V4's two sizes of a step, and a list of each kind with a place too few.
    #[test]
    fn a_list_that_a_step_can_overfill_is_found() {
        let closing = |places, k| table(places, NumberWord::List(EntryList::Closing(k)));
        let whole = [
            closing(288, 4),
            closing(40, 128),
            small(32, 1),
            groups(6, 256, 1),
        ];
        assert_eq!(find_short_list(&whole, 1_024, 32), None);
        let few = [closing(40, 4), closing(32, 128), small(32, 1)];
        assert_eq!(find_short_list(&few, 32, 32), None);
        for (short, needed) in [
            (closing(279, 4), 280),
            (closing(38, 128), 39),
            (small(31, 1), 32),
        ] {
            let found = find_short_list(&[whole[3], short], 1_024, 32);
            assert_eq!(found, Some((short.words, needed)));
        }
        assert_eq!(find_short_list(&[closing(7, 0)], 8, 2), Some((7, 8)));
    }

    /// Lists for which four numbers are not enough are refused and not guessed.
    #[test]
    fn lists_that_do_not_go_together_are_refused() {
        for plan in [
            vec![groups(6, 256, 1)],
            vec![small(32, 1)],
            vec![groups(6, 256, 8), small(32, 1)],
            vec![groups(6, 256, 1), small(32, 1), groups(6, 128, 1)],
            vec![groups(6, 256, 1), small(32, 1), small(32, 8)],
        ] {
            assert!(row_lists(&plan).is_err());
        }
    }
}
