//! What a merge of a whole step could get wrong, each planted in plans whose steps are whole, with
//! the word of the plan verifier and that of the check of declarations.
//!
//! **Two faults the plan verifier takes**: the store's fact about the place of a new row lost in
//! one direction, and in the other. The values of the merged contract do not need them, but the
//! program's text does, which reads the step's own rows back from the pages. So a contract without
//! them asks less than its program needs, and the check of declarations refuses it: it is not the
//! join of its parts.
use coral_plan_devices::declared::{other_ports, other_results};
use coral_plan_ir::refusal::Rule;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use std::collections::BTreeSet;

/// One wrong plan.
pub(crate) struct Fault {
    pub(crate) name: &'static str,
    pub(crate) plant: fn(&mut DeploymentWire),
    /// The rule by which the plan verifier refuses it, and words of the cause. `None`: it takes it.
    pub(crate) verifier: Option<(Rule, &'static str)>,
    /// Why the check of declarations refuses it. `None`: the fault is in the plan and in no
    /// contract.
    pub(crate) declared: Option<fn() -> &'static str>,
}

/// An operand that goes on with the unit's own rows: its contract, body node and place there, and
/// what it says.
#[derive(Clone)]
pub(crate) struct GoesOn {
    contract: usize,
    node: usize,
    arg: usize,
    init: usize,
    body: u64,
}
/// Every operand that goes on with its unit's own rows.
pub(crate) fn all(d: &DeploymentWire) -> Vec<GoesOn> {
    let mut found = vec![];
    for (contract, k) in d.contracts.iter().enumerate() {
        for (node, n) in k.body.iter().enumerate() {
            for (arg, a) in n.args.iter().enumerate() {
                if let OperandWire::Extended { init, body, .. } = a {
                    found.push(GoesOn {
                        contract,
                        node,
                        arg,
                        init: *init as usize,
                        body: *body,
                    });
                }
            }
        }
    }
    assert!(!found.is_empty(), "no operand goes on");
    found
}

pub(crate) fn each_port(d: &mut DeploymentWire, change: fn(&mut PortWire)) {
    for g in all(d) {
        change(&mut d.contracts[g.contract].inputs[g.init]);
    }
}

/// The guard that ends the members of a page port: that on the member with three words, or four
/// where the members begin with a window.
pub(crate) fn last_member(p: &mut PortWire) -> &mut AffineWire {
    let member = (-1, VarWire::Dim(1));
    let mut guards = p.view.guards.iter_mut();
    let at = guards.find(|g| g.words.len() >= 3 && g.linear.terms.contains(&member));
    at.expect("a guard on the member")
}

fn rows_more(p: &mut PortWire, n: i64) {
    p.members.linear.constant += n;
    last_member(p).linear.constant += n;
}

fn count(d: &mut DeploymentWire, more: i64) {
    for g in all(d) {
        let a = &mut d.contracts[g.contract].body[g.node].args[g.arg];
        if let OperandWire::Extended { count, .. } = a {
            count.linear.constant += more;
        }
    }
}

/// A table of the step: its buffer, and the entry there that it begins with. Several lie in one
/// buffer, one behind the other.
type Table = (BufferIxWire, i64);

fn table_of(w: &WordWire) -> Table {
    (w.buffer, w.index.constant)
}

/// The table of lengths, that of first rows, that of pages and that of slots, by the operand `g`.
fn tables(d: &DeploymentWire, g: &GoesOn) -> [Table; 4] {
    let k = &d.contracts[g.contract];
    let port = &k.inputs[g.init];
    let [(1, len), (-1, _), (1, first), ..] = &port.members.words[..] else {
        panic!("the words of the count")
    };
    let pool = port.view.cells[0].buffer;
    let own =
        |o: &&OutputWire| o.source == OperandWire::Body(g.body) && o.view.cells[0].buffer == pool;
    let live = &k.outputs.iter().find(own).expect("a store").live;
    let page = &port.view.cells[0].offset.words[0].1;
    [len, first, page, &live[0].words[0].1].map(table_of)
}

/// Takes the facts that `gone` says out of what each whole unit asks for, with their sources.
fn without_fact(d: &mut DeploymentWire, gone: &dyn Fn(&AssertWire, [Table; 4]) -> bool) {
    let mut done = BTreeSet::new();
    for g in all(d) {
        if !done.insert(g.contract) {
            continue;
        }
        let by = tables(d, &g);
        let asked = &mut d.contracts[g.contract].events[0].int_pre;
        let keep: Vec<bool> = asked.iter().map(|a| !gone(a, by)).collect();
        assert!(
            keep.contains(&false),
            "no such fact in contract {}",
            g.contract
        );
        let mut it = keep.iter();
        asked.retain(|_| *it.next().expect("one each"));
        let units = d.plans.iter_mut().flat_map(|p| &mut p.units);
        for u in units.filter(|u| u.contract.0 as usize == g.contract) {
            let mut it = keep.iter();
            u.int_srcs[0].srcs.retain(|_| *it.next().expect("one each"));
        }
    }
}

/// The sign with which `a` reads table `t`, if it does.
fn sign(a: &AffineWire, t: Table) -> Option<i64> {
    let mut words = a.words.iter().filter(|(_, w)| table_of(w) == t);
    words.next().map(|(k, _)| k.signum())
}

/// The slot of a new row is its position's place in the pages, in the direction `way`.
fn in_its_place(a: &AssertWire, [_, _, pages, slots]: [Table; 4], way: i64) -> bool {
    matches!(a, AssertWire::AllHold { rank: 4, conclusion, .. }
        if sign(conclusion, slots) == Some(way) && sign(conclusion, pages) == Some(-way))
}

/// `a` says of each request that the words of these signs, so many entries on in these tables, sum
/// to at least a number.
fn sums(a: &AssertWire, want: &[(i64, Table, i64)]) -> bool {
    let AssertWire::AllHold {
        rank: 1,
        guards,
        conclusion,
        ..
    } = a
    else {
        return false;
    };
    let words = conclusion.words.iter();
    let has: BTreeSet<_> = words
        .map(|(k, w)| (*k, w.buffer.0, w.index.constant))
        .collect();
    let want: BTreeSet<_> = want
        .iter()
        .map(|(k, (b, at), more)| (*k, b.0, at + more))
        .collect();
    guards.is_empty() && conclusion.linear.terms.is_empty() && has == want
}

/// The unit writes its pool again, where no table says.
fn writes_again(d: &mut DeploymentWire) {
    for g in all(d) {
        let k = &mut d.contracts[g.contract];
        let pool = k.inputs[g.init].view.cells[0].buffer;
        let writes = &mut k.events[0].writes;
        let own = writes
            .iter()
            .find(|v| v.cells.iter().any(|c| c.buffer == pool));
        let anywhere = ViewWire {
            guards: vec![],
            ..own.expect("the store").clone()
        };
        writes.push(anywhere);
    }
}

/// The unit computes the rows of its pool and says of none that it is stored.
fn store_untold(d: &mut DeploymentWire) {
    for g in all(d) {
        let k = &d.contracts[g.contract];
        let pool = k.inputs[g.init].view.cells[0].buffer;
        let told: Vec<bool> = k
            .outputs
            .iter()
            .map(|o| o.view.cells[0].buffer != pool)
            .collect();
        let mut it = told.iter();
        d.contracts[g.contract]
            .outputs
            .retain(|_| *it.next().expect("one each"));
        // Those behind it keep their readers. Who read the store itself finds no output.
        let kept = told.iter().filter(|t| **t).count();
        let now = |o: u64| match told.get(o as usize) {
            Some(true) => told[..o as usize].iter().filter(|t| **t).count(),
            _ => kept,
        };
        for p in &mut d.plans {
            let mut its = BTreeSet::new();
            for (u, unit) in p.units.iter_mut().enumerate() {
                if unit.contract.0 as usize == g.contract {
                    its.insert(u);
                    let mut it = told.iter();
                    unit.binding
                        .outputs
                        .retain(|_| *it.next().expect("one each"));
                }
            }
            for ProofHintWire::Pieces { pieces, .. } in &mut p.hints {
                for piece in pieces {
                    if let ValSrcWire::Out { unit, output } = &mut piece.src {
                        if its.contains(&(unit.0 as usize)) {
                            *output = now(*output) as u64;
                        }
                    }
                }
            }
        }
    }
}

/// Exchanges the body nodes of the two operands of each attention: the keys go on with values.
fn values_for_keys(d: &mut DeploymentWire) {
    let found = all(d);
    for g in &found {
        let other = found
            .iter()
            .find(|x| (x.contract, x.node) == (g.contract, g.node) && x.arg != g.arg);
        let to = other.expect("two operands").body;
        let a = &mut d.contracts[g.contract].body[g.node].args[g.arg];
        if let OperandWire::Extended { body, .. } = a {
            *body = to;
        }
    }
}

/// The pin finds the request of a row in the table of lengths.
fn other_pin(d: &mut DeploymentWire) {
    for g in all(d) {
        let [lens, first, ..] = tables(d, &g);
        let there = |p: &mut Option<PinWire>| {
            let guards = &mut p.as_mut().expect("a pin").guards;
            for (_, w) in guards.iter_mut().flat_map(|x| &mut x.words) {
                assert_eq!(w.buffer, first.0);
                w.index.constant += lens.1 - first.1;
                w.buffer = lens.0;
            }
        };
        there(&mut d.contracts[g.contract].inputs[g.init].pin);
        for u in d.plans.iter_mut().flat_map(|p| &mut p.units) {
            if u.contract.0 as usize == g.contract {
                there(&mut u.binding.inputs[g.init].pin);
            }
        }
    }
}

/// The page port takes the pages of the next request.
fn next_request(p: &mut PortWire) {
    for c in &mut p.view.cells {
        let (_, page) = &mut c.offset.words[0];
        let request = page.index.terms.iter().find(|(_, v)| *v == VarWire::Dim(3));
        page.index.constant += request.expect("a table by requests").0;
    }
}

/// The step begins with the rows of the pool under the next request's name.
fn entry_of_the_next(d: &mut DeploymentWire) {
    for g in all(d) {
        for p in &mut d.plans {
            let own = p
                .units
                .iter()
                .filter(|u| u.contract.0 as usize == g.contract);
            let nodes: Vec<_> = own.map(|u| u.binding.inputs[g.init].node.clone()).collect();
            for a in &mut p.entry {
                if let AssertWire::Stores { target, .. } = a {
                    if nodes.contains(&target.node) {
                        target.group.linear.constant = 1;
                    }
                }
            }
        }
    }
}
/// Causes that several faults have.
const COUNT: &str =
    "or which items it takes, is not by the port's own tables as the first event states them";
const POINTS: &str = "the points of a port are not shown to be one for each element of its members";
const NODE: &str =
    "a body node is not a computed node of the derived graph with the contract's op and inputs";
const WRITTEN: &str = "a unit between the source and the reader writes a buffer the read uses";

pub(crate) const FAULTS: &[Fault] = &[
    Fault {
        name: "the port has one row more, which the step itself makes",
        plant: |d| each_port(d, |p| rows_more(p, 1)),
        verifier: Some((Rule::Bindings, COUNT)),
        declared: Some(other_ports),
    },
    Fault {
        name: "the port has one row fewer",
        plant: |d| each_port(d, |p| rows_more(p, -1)),
        verifier: Some((Rule::Bindings, COUNT)),
        declared: Some(other_ports),
    },
    Fault {
        name: "the pin reads another table",
        plant: other_pin,
        verifier: Some((Rule::Bindings, COUNT)),
        declared: Some(other_ports),
    },
    Fault {
        name: "the pages of the next request",
        plant: |d| each_port(d, next_request),
        verifier: Some((Rule::Bindings, POINTS)),
        declared: Some(other_ports),
    },
    Fault {
        name: "the entry fact names the next request",
        plant: entry_of_the_next,
        verifier: Some((
            Rule::ReachingDefs,
            "the slice's target does not name the source's member and element",
        )),
        declared: None,
    },
    Fault {
        name: "the operand ends one row later",
        plant: |d| count(d, 1),
        verifier: Some((Rule::Bindings, COUNT)),
        declared: Some(other_ports),
    },
    Fault {
        name: "the operand ends one row earlier",
        plant: |d| count(d, -1),
        verifier: Some((Rule::Bindings, COUNT)),
        declared: Some(other_ports),
    },
    Fault {
        name: "the keys go on with values",
        plant: values_for_keys,
        verifier: Some((Rule::Bindings, NODE)),
        declared: Some(other_ports),
    },
    Fault {
        name: "the operand's node comes after it",
        plant: |d| {
            for g in all(d) {
                if let OperandWire::Extended { body, .. } =
                    &mut d.contracts[g.contract].body[g.node].args[g.arg]
                {
                    *body = g.node as u64;
                }
            }
        },
        verifier: Some((Rule::Bindings, NODE)),
        declared: Some(other_ports),
    },
    Fault {
        name: "an output copies the port with the unit's rows",
        plant: |d| {
            for g in all(d) {
                let k = &mut d.contracts[g.contract];
                let a = k.body[g.node].args[g.arg].clone();
                k.outputs[0].source = a;
            }
        },
        verifier: Some((Rule::Bindings, "do not have the contract's form")),
        declared: Some(other_results),
    },
    Fault {
        name: "no store is told",
        plant: store_untold,
        verifier: Some((
            Rule::ReachingDefs,
            "a piece names no entry Stores fact or earlier output",
        )),
        declared: Some(other_results),
    },
    Fault {
        name: "the pool is written again, anywhere",
        plant: writes_again,
        verifier: Some((Rule::ReachingDefs, WRITTEN)),
        declared: Some(other_results),
    },
    Fault {
        name: "the unit does not say that it reads the pool",
        plant: |d| {
            for g in all(d) {
                let k = &mut d.contracts[g.contract];
                let pool = k.inputs[g.init].view.cells[0].buffer;
                k.events[0].reads.retain(|v| v.cells[0].buffer != pool);
            }
        },
        verifier: Some((Rule::Devices, "the contract cites a buffer no event reads")),
        declared: Some(other_ports),
    },
    Fault {
        name: "the store does not ask that its slots hold no old row",
        plant: |d| without_fact(d, &|a, _| matches!(a, AssertWire::Apart { .. })),
        verifier: Some((Rule::ReachingDefs, WRITTEN)),
        declared: Some(other_ports),
    },
    Fault {
        name: "the store asks its place in one direction, not the other",
        plant: |d| without_fact(d, &|a, by| in_its_place(a, by, 1)),
        verifier: None,
        declared: Some(other_ports),
    },
    Fault {
        name: "the store asks its place in the other direction, not the one",
        plant: |d| without_fact(d, &|a, by| in_its_place(a, by, -1)),
        verifier: None,
        declared: Some(other_ports),
    },
    Fault {
        name: "nobody asks that a request's rows begin at or behind row 0",
        plant: |d| without_fact(d, &|a, [_, t, ..]| sums(a, &[(1, t, 0)])),
        verifier: Some((
            Rule::Bindings,
            "no fact of the contract bounds the items that an operand takes values of",
        )),
        declared: Some(other_ports),
    },
    Fault {
        name: "nobody asks that the first rows rise",
        plant: |d| without_fact(d, &|a, [_, t, ..]| sums(a, &[(1, t, 1), (-1, t, 0)])),
        verifier: Some((Rule::Bindings, POINTS)),
        declared: Some(other_ports),
    },
    Fault {
        name: "nobody asks that a request had no fewer than 0 rows",
        plant: |d| {
            without_fact(d, &|a, [l, t, ..]| {
                sums(a, &[(1, l, 0), (-1, t, 1), (1, t, 0)])
            })
        },
        verifier: Some((Rule::Bindings, POINTS)),
        declared: Some(other_ports),
    },
];
