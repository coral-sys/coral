//! [`crate::sorted`] with a search for the order that lies: whatever it says, no entry is lost or
//! made, or the contract is refused.
use crate::data::*;
use crate::ids::BufferIxWire;
use crate::normal::EventPlaces;
use crate::sorted::{normal, sorted_by, OTHER_PLACES};

fn affine(constant: i64) -> AffineWire {
    AffineWire {
        linear: LinearWire {
            constant,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    }
}

fn view(buffer: u64) -> ViewWire {
    ViewWire {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        cells: vec![CellWire {
            buffer: BufferIxWire(buffer),
            offset: affine(0),
            width: 4,
        }],
        write_units: vec![],
        codec: 0,
        lane: affine(0).linear,
    }
}

/// The number `n` is 0 or more.
fn fact(n: i64) -> AssertWire {
    AssertWire::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: affine(n),
    }
}

/// Two events. The first reads buffer 5 twice and has fact 4 three times on either side of its
/// launches.
fn contract() -> ContractWire {
    let facts = [4, 9, 4, 5, 4].map(fact).to_vec();
    let event = |reads: &[u64], writes: &[u64], facts: Vec<AssertWire>| EventWire {
        launches: vec![],
        preds: vec![2, 0, 1],
        reads: reads.iter().map(|b| view(*b)).collect(),
        writes: writes.iter().map(|b| view(*b)).collect(),
        int_pre: facts.clone(),
        int_post: facts,
    };
    ContractWire {
        events: vec![
            event(&[5, 3, 5, 8], &[7, 6], facts),
            event(&[1, 2], &[], vec![fact(1)]),
        ],
        items: affine(6),
        inputs: vec![],
        body: vec![BodyNodeWire {
            op: 3,
            args: vec![OperandWire::Input(1), OperandWire::Input(0)],
            len: affine(2),
        }],
        outputs: vec![],
    }
}

/// How many entries the lists of `e` have, as a search sees them.
fn lengths(e: &EventWire) -> [usize; 4] {
    [
        e.reads.len(),
        e.writes.len(),
        e.int_pre.len(),
        e.int_post.len(),
    ]
}

/// Places for a list of this length.
type Lie = fn(usize) -> Vec<usize>;

/// The places that `of` gives for the length of each list.
fn told(c: &ContractWire, of: impl Fn(usize) -> Vec<usize>) -> Vec<EventPlaces> {
    let one = |e: &EventWire| {
        let [reads, writes, int_pre, int_post] = lengths(e).map(&of);
        EventPlaces {
            reads,
            writes,
            int_pre,
            int_post,
        }
    };
    c.events.iter().map(one).collect()
}

/// `c` with the entries of each list in one order, and no repeat taken out: what two orders of one
/// contract have alike.
fn entries(mut c: ContractWire) -> ContractWire {
    for e in &mut c.events {
        e.preds.sort_unstable();
        e.reads.sort();
        e.writes.sort();
        e.int_pre.sort();
        e.int_post.sort();
    }
    c
}

/// The contract with no fact twice, by hand.
fn wanted() -> ContractWire {
    let mut c = contract();
    let e = &mut c.events[0];
    for facts in [&mut e.int_pre, &mut e.int_post] {
        *facts = [4, 5, 9].map(fact).to_vec();
    }
    entries(c)
}

#[test]
fn any_places_keep_every_entry_and_all_else() {
    let lies: [(&str, Lie); 6] = [
        ("as it stands", |n| (0..n).collect()),
        ("reversed", |n| (0..n).rev().collect()),
        ("all zeros", |n| vec![0; n]),
        ("all the last number", |n| vec![usize::MAX; n]),
        ("two of one place", |n| (0..n).map(|i| i / 2).collect()),
        ("places past the end", |n| {
            (0..n).map(|i| 900 - 7 * i).collect()
        }),
    ];
    for (what, of) in lies {
        let got = sorted_by(contract(), |c| Ok(told(c, of))).expect(what);
        assert_eq!(entries(got), wanted(), "{what}");
    }
    assert_eq!(entries(normal(contract()).expect("an order")), wanted());
}

/// The numbers are used: a reversed order is another one.
#[test]
fn the_lists_follow_the_places() {
    let by =
        |of: fn(usize) -> Vec<usize>| sorted_by(contract(), |c| Ok(told(c, of))).expect("places");
    let (up, down) = (by(|n| (0..n).collect()), by(|n| (0..n).rev().collect()));
    assert_eq!(up.events[0].reads, [5, 3, 5, 8].map(view));
    assert_eq!(down.events[0].reads, [8, 5, 3, 5].map(view));
    assert_eq!(down.events[0].writes, [6, 7].map(view));
    assert_eq!(down.events[0].int_pre, [9, 5, 4].map(fact));
    assert_eq!(down.events[0].int_post, [9, 5, 4].map(fact));
    assert_eq!(down.events[0].preds, [0, 1, 2]);
}

/// A place too few or too many, in any one list of any event, or an event without places, is a
/// refusal and no lost entry.
#[test]
fn a_place_too_few_or_too_many_is_refused() {
    let whole = |c: &ContractWire| told(c, |n| (0..n).collect());
    let mut asked = 0;
    for event in 0..2 {
        for list in 0..4 {
            for more in [true, false] {
                let got = sorted_by(contract(), |c| {
                    let mut all = whole(c);
                    let e = &mut all[event];
                    let list = [&mut e.reads, &mut e.writes, &mut e.int_pre, &mut e.int_post]
                        .into_iter()
                        .nth(list)
                        .expect("one of four");
                    if more || list.pop().is_none() {
                        list.push(0);
                    }
                    Ok(all)
                });
                assert_eq!(got, Err(OTHER_PLACES), "{event} {list} {more}");
                asked += 1;
            }
        }
    }
    assert_eq!(asked, 16);
    for events in [0, 1, 3] {
        let got = sorted_by(contract(), |c| {
            let mut all = whole(c);
            all.truncate(events);
            all.extend(whole(c).into_iter().take(events - all.len()));
            Ok(all)
        });
        assert_eq!(got, Err(OTHER_PLACES), "{events} events");
    }
    assert_eq!(sorted_by(contract(), |_| Err("no order")), Err("no order"));
}

/// Of a fact that stands there three times one is left, before the launches and behind them. A read
/// that stands there twice stays twice, and so do two facts that differ in one number.
#[test]
fn only_an_exact_repeat_of_a_fact_goes() {
    let e = &normal(contract()).expect("an order").events[0];
    assert_eq!(e.int_pre, [4, 5, 9].map(fact));
    assert_eq!(e.int_post, [4, 5, 9].map(fact));
    let of = |b| e.reads.iter().filter(|v| **v == view(b)).count();
    assert_eq!([of(5), of(3), of(8)], [2, 1, 1]);
}
