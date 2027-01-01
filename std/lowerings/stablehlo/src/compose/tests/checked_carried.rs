//! The check of the state that a request starts from: the contract's facts about the four tables of
//! a recurrent layer's step are found, each missing one is refused by its name, and a port over a
//! store of states is held against the tables and the store that the call has.
use super::super::view::{linear, sum, word};
use super::by_hand::{dim, Hand, LIVE, REQUESTS};
use super::recurrent::{contract, FROM, HELD, MEMORY, TO, Z};
use crate::checked::asked::{Asked, No};
use crate::checked::bytes::named::Lies;
use crate::checked::carried::facts::{asks_some, check_states, StatesSeen};
use crate::checked::carried::view::{check_state_port, StoreSeen};
use crate::ir::Element::{self, F32, I32, U32};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;

/// The store of the inputs that a request keeps, before that of the memories.
const KEPT: usize = MEMORY - 1;
const HAS: usize = TO + 1;
const STARTS: usize = TO + 2;

fn buffer(at: usize) -> BufferIxWire {
    BufferIxWire(at as u64)
}

fn lies(at: usize, element: Element) -> Lies {
    Lies {
        buffer: buffer(at),
        first: 0,
        element,
    }
}

/// The tables as the contract of the cases has them.
fn tables() -> StatesSeen {
    StatesSeen {
        from: lies(FROM, I32),
        to: lies(TO, I32),
        has: lies(HAS, I32),
        starts: lies(STARTS, I32),
        rows: 0,
        served: 1,
        requests: HELD as u64,
        units: Z.units as u64,
    }
}

/// Word `r + more` of a table.
fn at(table: usize, more: i64) -> WordWire {
    word(buffer(table), WordKindWire::I32, more, &[(1, dim(0))])
}

pub(super) fn always(
    bounds: Vec<LinearWire>,
    guards: Vec<AffineWire>,
    conclusion: AffineWire,
) -> AssertWire {
    AssertWire::AllHold {
        rank: bounds.len() as u64,
        bounds,
        guards,
        conclusion,
    }
}

/// `run_starts`, `written_rows` and `rows_started_from` of the kernels' contracts, with the word by
/// which the check names the one that it does not find.
fn facts() -> Vec<(&'static str, AssertWire)> {
    facts_for(HELD as i64, Z.units as i64)
}

/// The same for tables of `held` requests over stores of `units` units.
pub(super) fn facts_for(held: i64, units: i64) -> Vec<(&'static str, AssertWire)> {
    let all = || vec![linear(held, &[])];
    let live = || vec![linear(0, &[(1, REQUESTS)])];
    let past = || vec![linear(held, &[(-1, REQUESTS)])];
    let least = |least: i64, w: WordWire| sum(-least, &[], &[(1, w)]);
    let most = |most: i64, w: WordWire| sum(most, &[], &[(-1, w)]);
    let behind = |table: usize| {
        let index = [(1, dim(0)), (1, REQUESTS)];
        word(buffer(table), WordKindWire::I32, 0, &index)
    };
    let mut said = vec![];
    let mut say = |name, bounds, conclusion| said.push((name, always(bounds, vec![], conclusion)));
    let (here, next) = (at(STARTS, 0), at(STARTS, 1));
    say("run_starts", all(), least(0, here.clone()));
    let rise = |more: i64| sum(-more, &[], &[(1, next.clone()), (-1, here.clone())]);
    say("run_starts", all(), rise(0));
    say("run_starts", live(), rise(1));
    let first = word(buffer(STARTS), WordKindWire::I32, 0, &[]);
    let served = word(buffer(STARTS), WordKindWire::I32, 0, &[(1, REQUESTS)]);
    let last = word(buffer(STARTS), WordKindWire::I32, held, &[]);
    for sign in [1, -1] {
        say("run_starts", vec![], sum(0, &[], &[(sign, first.clone())]));
        for end in [&served, &last] {
            let is_live = sum(0, &[(-sign, LIVE)], &[(sign, end.clone())]);
            say("run_starts", vec![], is_live);
        }
    }
    for (name, table) in [("written_rows", TO), ("rows_started_from", FROM)] {
        say(name, all(), least(0, at(table, 0)));
        say(name, all(), most(units - 1, at(table, 0)));
        say(name, live(), least(1, at(table, 0)));
        say(name, past(), most(0, behind(table)));
    }
    say("rows_started_from", all(), least(0, at(HAS, 0)));
    say("rows_started_from", all(), most(1, at(HAS, 0)));
    let own = |table: usize, guards: Vec<AffineWire>| FamilyWire {
        rank: 1,
        bounds: live(),
        guards,
        value: sum(0, &[], &[(1, at(table, 0))]),
    };
    let family = own(TO, vec![]);
    let distinct = AssertWire::Distinct {
        rank: 1,
        bounds: family.bounds,
        guards: vec![],
        value: family.value,
    };
    said.push(("written_rows", distinct));
    for (above, below) in [(TO, FROM), (FROM, TO)] {
        let guard = sum(-1, &[], &[(1, at(above, 0)), (-1, at(below, 0))]);
        let apart = AssertWire::Apart {
            left: own(TO, vec![]),
            right: own(FROM, vec![guard]),
        };
        said.push(("another one writes (rows_started_from)", apart));
    }
    said
}

/// What the contract asks, without fact `gone`.
fn without(gone: Option<usize>) -> Vec<AssertWire> {
    let all = facts().into_iter().enumerate();
    all.filter(|(n, _)| Some(*n) != gone)
        .map(|(_, (_, f))| f)
        .collect()
}

#[test]
fn a_contract_with_all_three_facts_is_taken() {
    assert_eq!(check_states(&without(None), &tables()), Ok(()));
}

#[test]
fn each_missing_fact_is_refused_by_its_name() {
    let all = facts();
    assert_eq!(all.len(), 22);
    for (n, (name, _)) in all.iter().enumerate() {
        let said = check_states(&without(Some(n)), &tables()).expect_err(name);
        assert!(said.contains(name), "fact {n}: {said}, not {name}");
    }
}

/// The tables exchanged, or a store of one unit more than the facts speak of or one less.
#[test]
fn facts_about_other_tables_are_not_taken() {
    let t = tables();
    let others = [
        StatesSeen {
            from: t.to,
            to: t.from,
            ..t
        },
        StatesSeen { has: t.from, ..t },
        StatesSeen {
            units: t.units - 1,
            ..t
        },
        StatesSeen {
            units: t.units + 1,
            ..t
        },
        StatesSeen {
            requests: t.requests - 1,
            ..t
        },
        StatesSeen { served: 0, ..t },
        StatesSeen { rows: 1, ..t },
    ];
    for (n, other) in others.iter().enumerate() {
        assert!(check_states(&without(None), other).is_err(), "other {n}");
    }
}

/// That a step has a row stands in none of the three: the range of the launch's number says it.
#[test]
fn that_a_step_has_a_row_is_asked_for_itself() {
    let mut said = without(None);
    assert!(!asks_some(&said, 0));
    said.push(always(vec![], vec![], sum(-1, &[(1, LIVE)], &[])));
    assert!(asks_some(&said, 0) && !asks_some(&said, 1));
    said.pop();
    said.push(always(vec![], vec![], sum(0, &[(1, LIVE)], &[])));
    assert!(!asks_some(&said, 0));
}

/// What the check says of the port of node `node`'s first operand, over `store`.
fn port_of(h: &Hand, node: usize, t: &StatesSeen, store: &StoreSeen) -> Result<(), No> {
    let d = h.deployment();
    let contract = &d.contracts[0];
    let event = &contract.events[0];
    let asked = Asked {
        contract,
        launch: &event.launches[0],
        facts: &event.int_pre,
        codecs: &d.policy.codecs,
        ops: &d.policy.ops,
    };
    let OperandWire::Carry { init, cont, .. } = &contract.body[node].args[0] else {
        panic!("an operand that goes on");
    };
    let port = &contract.inputs[usize::try_from(*init).expect("a port")];
    check_state_port(asked, port, cont, t, store)
}

/// The nodes that go on from the row before, each with its store.
fn stores() -> [(usize, StoreSeen); 2] {
    let of = |store, numbers: usize| StoreSeen {
        at: lies(store, U32),
        format: F32,
        numbers: numbers as u64,
    };
    [
        (0, of(KEPT, Z.taps * Z.channels())),
        (2, of(MEMORY, Z.matrix())),
    ]
}

#[test]
fn a_port_over_the_calls_own_store_is_taken() {
    let h = contract(FROM, TO);
    for (node, store) in stores() {
        assert_eq!(port_of(&h, node, &tables(), &store), Ok(()), "node {node}");
    }
}

/// Of the port, of its sum, or of what the call has, something is another.
#[test]
fn a_port_over_another_state_is_refused() {
    let (h, t) = (contract(FROM, TO), tables());
    for (node, store) in stores() {
        let no = |why: &str, h: &Hand, t: &StatesSeen, store: &StoreSeen| {
            let said = port_of(h, node, t, store).expect_err(why);
            assert!(said.contains(why), "node {node}: {said}, not {why}");
        };
        // `from` and `to` exchanged at the call.
        let turned = StatesSeen {
            from: t.to,
            to: t.from,
            ..t
        };
        no("elsewhere in the store", &h, &turned, &store);
        // Another table says which requests have a state.
        no(
            "other conditions",
            &h,
            &StatesSeen { has: t.from, ..t },
            &store,
        );
        // Another layer's store, and one with other numbers.
        let mut other = store;
        other.at.buffer.0 += 90;
        no("another store", &h, &t, &other);
        other = store;
        other.numbers += 1;
        no("one whole unit", &h, &t, &other);
        other = store;
        other.at.first = 4;
        no("elsewhere in the store", &h, &t, &other);
        // Another first row, and a sum that is one row off.
        let mut off = h.clone();
        let OperandWire::Carry { cont, .. } = &mut off.contract.body[node].args[0] else {
            panic!("an operand that goes on");
        };
        cont.linear.constant += 1;
        no("goes on elsewhere", &off, &t, &store);
        // Every request is said to have a state.
        let mut ones = h.clone();
        let OperandWire::Carry { init, .. } = ones.contract.body[node].args[0] else {
            panic!("an operand that goes on");
        };
        ones.contract.inputs[init as usize].members = sum(1, &[], &[]);
        no("another number of states", &ones, &t, &store);
        // The state is shown without asking whether there is one.
        let mut asked = h.clone();
        asked.contract.inputs[init as usize].view.guards.remove(2);
        no("other conditions", &asked, &t, &store);
        let mut free = h.clone();
        free.contract.inputs[init as usize].pin = None;
        no("without a pin", &free, &t, &store);
    }
}
