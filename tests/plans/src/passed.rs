//! **Two rules of the plan verifier on the buffers that a contract speaks of, asked of the contract
//! alone** (`event_touches` and `contract_cites` of `core/spec/src/execution/plan_verifier.rs`).
//! The verifier ends at the first contract that breaks one; [`unsaid`] names all that a contract
//! does wrong, so one run shows every buffer.
use coral_plan_schema::data::{AffineWire, ArgWire, CellWire, ContractWire, ViewWire};
use coral_plan_schema::ids::BufferIxWire;
use std::collections::BTreeSet;

/// A buffer that a contract speaks of where nothing hands it over.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Unsaid {
    /// The reads or the writes of this event name it, as a cell or as an index word, and no launch
    /// of the event is given it.
    NotPassed(usize, BufferIxWire),
    /// A port, an output or a count of the contract names it, and no event of the contract reads
    /// it.
    NotRead(BufferIxWire),
}

type Buffers = BTreeSet<BufferIxWire>;

fn words(a: &AffineWire, to: &mut Buffers) {
    to.extend(a.words.iter().map(|(_, w)| w.buffer));
}

/// The index words of `v`: of its guards, and of where its cells and write units lie.
fn loads(v: &ViewWire, to: &mut Buffers) {
    v.guards.iter().for_each(|g| words(g, to));
    v.cells
        .iter()
        .chain(&v.write_units)
        .for_each(|c| words(&c.offset, to));
}

/// The buffers of `v`, and its index words.
fn touches(v: &ViewWire, to: &mut Buffers) {
    let own = |c: &CellWire| c.buffer;
    to.extend(v.cells.iter().chain(&v.write_units).map(own));
    loads(v, to);
}

/// What the ports, the outputs and the counts of `c` name.
fn cited(c: &ContractWire) -> Buffers {
    let mut all = Buffers::new();
    words(&c.items, &mut all);
    for p in &c.inputs {
        touches(&p.view, &mut all);
        [&p.members]
            .into_iter()
            .chain(&p.zero)
            .for_each(|a| words(a, &mut all));
    }
    c.body.iter().for_each(|n| words(&n.len, &mut all));
    for o in &c.outputs {
        loads(&o.view, &mut all);
        o.live.iter().for_each(|a| words(a, &mut all));
    }
    all
}

/// The buffers that `c` speaks of where nothing hands them over: none, for a contract that the plan
/// verifier may take.
#[must_use]
pub fn unsaid(c: &ContractWire) -> Vec<Unsaid> {
    let (mut out, mut read) = (vec![], Buffers::new());
    for (n, e) in c.events.iter().enumerate() {
        let mut named = Buffers::new();
        e.reads.iter().for_each(|v| touches(v, &mut named));
        read.extend(&named);
        e.writes.iter().for_each(|v| touches(v, &mut named));
        let given = |a: &ArgWire| {
            if let ArgWire::Ptr { buffer, .. } = a {
                Some(*buffer)
            } else {
                None
            }
        };
        let passed: Buffers = e
            .launches
            .iter()
            .flat_map(|l| &l.args)
            .filter_map(given)
            .collect();
        out.extend(named.difference(&passed).map(|b| Unsaid::NotPassed(n, *b)));
    }
    out.extend(cited(c).difference(&read).map(|b| Unsaid::NotRead(*b)));
    out
}
