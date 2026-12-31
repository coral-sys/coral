//! The mixing contracts and the embedding of four cards that are alike, held to those of one card
//! by code of its own: each buffer once a card, the ports of the other cards as mirrors, each
//! result on every card from the one value. And what a contract with a fault in any of these is.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    reason = "test helpers fail the test loudly"
)]
use coral_kernel_h100::contracts::rows::embed::embed_alike;
use coral_kernel_h100::contracts::rows::hyper::{
    hyper_copies, hyper_in, hyper_in_by_parts, hyper_last, hyper_out, hyper_out_in,
    hyper_out_in_by_parts,
};
use coral_plan_schema::data::{ArgWire, AssertWire, ContractWire, ViewWire};
use coral_plan_schema::ids::ParamIxWire;

const CARDS: u64 = 4;

/// The contract of four cards from that of one, buffer `b` of card `q` being `4 * b + q`.
fn four(one: &ContractWire) -> ContractWire {
    let view = |v: &ViewWire, q: u64| {
        let mut v = v.clone();
        assert!(
            v.bounds.len() == v.rank as usize && v.guards.iter().all(|g| g.words.is_empty()),
            "no words here"
        );
        for c in v.cells.iter_mut().chain(&mut v.write_units) {
            assert!(c.offset.words.is_empty(), "no index is read");
            c.buffer.0 = c.buffer.0 * CARDS + q;
        }
        v
    };
    let mut out = one.clone();
    (out.events, out.inputs, out.outputs) = (vec![], vec![], vec![]);
    for (n, e) in one.events.iter().enumerate() {
        for q in 0..CARDS {
            let mut e = e.clone();
            assert!(e.launches.len() == 1 && e.preds.iter().all(|p| *p < n as u64));
            e.preds.iter_mut().for_each(|p| *p = *p * CARDS + q);
            e.launches[0].rank = q;
            for a in e.launches.iter_mut().flat_map(|l| &mut l.args) {
                if let ArgWire::Ptr { buffer, .. } = a {
                    buffer.0 = buffer.0 * CARDS + q;
                }
            }
            e.reads = e.reads.iter().map(|v| view(v, q)).collect();
            e.writes = e.writes.iter().map(|v| view(v, q)).collect();
            // What is asked of index words is asked of the card's own.
            for f in e.int_pre.iter_mut().chain(&mut e.int_post) {
                let AssertWire::AllHold {
                    guards, conclusion, ..
                } = f
                else {
                    panic!("another form of fact: {f:?}")
                };
                for (_, w) in guards
                    .iter_mut()
                    .chain([conclusion])
                    .flat_map(|a| &mut a.words)
                {
                    w.buffer.0 = w.buffer.0 * CARDS + q;
                }
            }
            out.events.push(e);
        }
    }
    for q in 0..CARDS {
        for (n, p) in one.inputs.iter().enumerate() {
            let mut p = p.clone();
            p.view = view(&p.view, q);
            p.mirror = (q > 0).then_some(n as u64);
            out.inputs.push(p);
        }
    }
    for q in 0..CARDS {
        for o in &one.outputs {
            let mut o = o.clone();
            o.view = view(&o.view, q);
            out.outputs.push(o);
        }
    }
    out
}

/// Each contract at `rows` rows: its name, and that of one card and of four.
fn all(rows: usize) -> Vec<(&'static str, ContractWire, ContractWire)> {
    let p = ParamIxWire;
    let mut out = vec![];
    macro_rules! add {
        // The rows of a text, and of each build that four cards run its row for one and that for
        // four.
        ($($name:ident $rows:literal [$($one:literal $four:literal),+]),*) => { $(
            for (i, j) in [$(($one, $four)),+] {
                let make = |i| $name::variant(i, p(3), rows).expect("a row").contract().expect("a contract");
                let one = make(i);
                assert_eq!($name::LAUNCHES.len(), $rows * one.events.len(), "every row of {}", stringify!($name));
                out.push((stringify!($name), one, make(j)));
            }
        )* };
    }
    add!(
        hyper_out 2 [0 1], hyper_out_in 4 [0 2, 1 3], hyper_copies 2 [0 1], hyper_in 2 [0 1],
        hyper_in_by_parts 3 [0 2], hyper_out_in_by_parts 3 [0 2], hyper_last 2 [0 1], embed_alike 2 [0 1]
    );
    out
}

#[test]
fn four_cards_that_are_alike_are_one_card_four_times_with_one_value() {
    for rows in [1, 32, 512] {
        let all = all(rows);
        assert_eq!(all.len(), 9);
        for (name, one, got) in all {
            assert!(
                one.inputs.iter().all(|p| p.mirror.is_none()),
                "{name}: one card has no mirror"
            );
            assert_eq!(got.body, one.body, "{name}: the value is made once");
            let want = four(&one);
            for (n, (got, want)) in got.events.iter().zip(&want.events).enumerate() {
                assert_eq!(
                    got.launches[0].args, want.launches[0].args,
                    "{name} at {rows} rows: the arguments of launch {n}"
                );
                assert_eq!(
                    (&got.preds, &got.reads),
                    (&want.preds, &want.reads),
                    "{name} at {rows} rows: what launch {n} reads"
                );
                assert_eq!(
                    got.writes, want.writes,
                    "{name} at {rows} rows: what launch {n} writes"
                );
                assert_eq!(got, want, "{name} at {rows} rows: launch {n}");
            }
            assert_eq!(got, want, "{name} at {rows} rows");
        }
    }
}

/// Each fault makes another contract, so the equality above sees it.
#[test]
fn a_fault_in_what_is_alike_is_seen() {
    for (name, one, got) in all(32) {
        assert_eq!(got, four(&one), "{name}: without a fault");
        let ports = one.inputs.len();
        type Fault<'a> = (&'a str, &'a dyn Fn(&mut ContractWire));
        let faults: [Fault<'_>; 5] = [
            ("a card's port that nobody holds equal", &|c| {
                c.inputs[ports].mirror = None
            }),
            ("a mirror of another port", &|c| {
                c.inputs[2 * ports].mirror = Some(1)
            }),
            ("a card that shows another card's buffer", &|c| {
                c.inputs[ports].view.cells[0].buffer.0 += 1
            }),
            ("a card without its result", &|c| drop(c.outputs.pop())),
            ("the launches in another order", &|c| c.events.swap(0, 1)),
        ];
        for (what, plant) in faults {
            // One port alone has no other to be taken for.
            if what.starts_with("a mirror of") && ports == 1 {
                continue;
            }
            let mut bad = got.clone();
            plant(&mut bad);
            assert_ne!(bad, four(&one), "{name}: {what}");
        }
    }
}
