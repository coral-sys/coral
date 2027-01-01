//! Nodes of a body that one operator computes together. Each group is told by all of its nodes,
//! their words and their operands; a value between them is no output and stands in no array, so
//! nothing else may read it.
use super::experts::{self, GatedSum, RoutedSum};
use super::ranks::{Does, Ranks};
use super::recurrent::{self, From, Step};
use super::unit::{Reads, Said, Unit};
use super::view::sum_form;
use coral_plan_schema::data::{AffineWire, OperandWire};
use coral_plan_schema::ids::BufferIxWire;
use std::collections::{BTreeMap, BTreeSet};

/// One operator for several nodes; each in a box, since a unit has few.
#[derive(Clone, Debug)]
pub(super) enum Group {
    /// A recurrent layer's step.
    Recurrent(Box<Step>),
    /// The experts of each row, of which every chip has a part.
    Routed(Box<RoutedSum>),
    /// The same with the shared expert, whose gate is one number of each row for all chips.
    Gated(Box<GatedSum>),
    /// The tokens of the rows, from logits of which every chip has a part.
    Choice(Box<Choice>),
}

/// The join of the logits' parts and a token's choice from it, whose rows the chips share. No chip
/// gets the logits of all rows.
#[derive(Clone, Debug)]
pub(super) struct Choice {
    /// What this chip has of the logits.
    pub part: OperandWire,
    /// The settings of each row.
    pub settings: OperandWire,
    /// The position of each row.
    pub position: OperandWire,
}

/// The choice that node `at` is, and the join before it, where nothing else reads the logits and
/// the chips divide the rows. Else the logits are put together and chosen from as they are.
fn shared_choice(unit: &Unit, said: &Said, ranks: &Ranks, at: usize) -> Option<(Choice, usize)> {
    let body = &unit.contract.body;
    let [OperandWire::Body(logits), settings, position] = &body[at].args[..] else {
        return None;
    };
    let join = *ranks.same.get(*logits as usize)?;
    if unit.operator(body[at].op).ok()?.id != "coral/sample"
        || ranks.nodes[at] != Does::Operator
        || ranks.nodes[join] != Does::Gather
    {
        return None;
    }
    let parts = &body[join].args;
    let is_join = |o: &OperandWire| match o {
        OperandWire::Body(j) => ranks.same.get(*j as usize) == Some(&join),
        _ => false,
    };
    let written = (0..body.len()).filter(|n| ranks.nodes[*n] != Does::Nothing);
    let reads = written.flat_map(|n| &body[n].args).filter(|o| is_join(o));
    let stored = unit.contract.outputs.iter().any(|o| is_join(&o.source));
    if reads.count() != 1 || stored || !said.rows.is_multiple_of(parts.len() as u64) {
        return None;
    }
    let choice = Choice {
        part: parts[0].clone(),
        settings: settings.clone(),
        position: position.clone(),
    };
    Some((choice, join))
}

/// The groups of a body.
#[derive(Clone, Debug, Default)]
pub(super) struct Groups {
    /// Each by its last node, whose value the group's operator gives.
    pub at: BTreeMap<usize, Group>,
    /// Their other nodes, which have no value of their own.
    pub inside: BTreeSet<usize>,
    /// Of these the joins before a choice: each is all chips' parts of this operand, one behind the
    /// other.
    pub parts: BTreeMap<usize, OperandWire>,
    /// The ports that a group reads as arrays and nothing reads as numbers.
    pub ports: BTreeSet<usize>,
}

/// An operand of an expected node.
#[derive(Clone, Debug)]
pub(super) enum Arg {
    /// The value of this name, whichever it is: the same one at each of its places.
    Any(&'static str),
    /// The group's node of this number.
    Node(usize),
    /// The value that the item before it had of node `body` of the body, where `cont` is 0 or more,
    /// else port `init`.
    Carry {
        init: u64,
        body: usize,
        cont: AffineWire,
    },
}

/// The nodes of a body from one on, and what the names stand for so far.
pub(super) struct Expected<'a> {
    unit: &'a Unit<'a>,
    first: usize,
    names: BTreeMap<&'static str, OperandWire>,
}

impl<'a> Expected<'a> {
    pub(super) fn new(unit: &'a Unit<'a>, first: usize) -> Self {
        let names = BTreeMap::new();
        Expected { unit, first, names }
    }

    /// What a name stands for.
    pub(super) fn found(&mut self, name: &str) -> Option<OperandWire> {
        self.names.remove(name)
    }

    fn is(&mut self, has: &OperandWire, wanted: &Arg) -> bool {
        match wanted {
            Arg::Any(name) => {
                !matches!(
                    has,
                    OperandWire::Carry { .. } | OperandWire::Extended { .. }
                ) && self.names.entry(name).or_insert_with(|| has.clone()) == has
            }
            Arg::Node(k) => *has == OperandWire::Body((self.first + k) as u64),
            Arg::Carry { init, body, cont } => match has {
                OperandWire::Carry {
                    init: i,
                    body: j,
                    cont: c,
                } => i == init && *j == *body as u64 && sum_form(c, &[]) == sum_form(cont, &[]),
                _ => false,
            },
        }
    }
}

/// Whether the group's node `k` is operator `id` with these words and operands, and its value `len`
/// numbers long.
pub(super) fn is_node(
    e: &mut Expected,
    k: usize,
    id: &str,
    words: &[u64],
    len: u64,
    args: &[Arg],
) -> bool {
    let Some(node) = e.unit.contract.body.get(e.first + k) else {
        return false;
    };
    let long = node.len.words.is_empty() && recurrent::fixed(&node.len.linear) == Some(len);
    let op = e.unit.policy.ops.get(node.op as usize);
    long && op.is_some_and(|op| op.id == id && op.attributes == words)
        && node.args.len() == args.len()
        && node
            .args
            .iter()
            .zip(args)
            .all(|(has, wanted)| e.is(has, wanted))
}

impl Groups {
    /// The groups of the unit's body, of which `said` is read and `ranks` says what joins the
    /// chips.
    pub(super) fn of(unit: &Unit, said: &Said, ranks: &Ranks) -> Groups {
        let (reads, stores) = (&said.reads[..], &said.stores[..]);
        let from = |port: u64| match reads.get(port as usize) {
            Some(Reads::State { buffer, from }) => Some((*buffer, from.clone())),
            _ => None,
        };
        let from: &dyn Fn(u64) -> Option<(BufferIxWire, From)> = &from;
        let mut all = Groups::default();
        for at in 0..unit.contract.body.len() {
            let over_chips = |n: usize| ranks.nodes[n] == Does::Sum;
            if let Some((sum, inside, ports)) = experts::routed_sum(unit, reads, at, &over_chips) {
                all.at.insert(at, Group::Routed(Box::new(sum)));
                all.inside.extend(inside);
                all.ports.extend(ports);
            }
            if let Some((choice, join)) = shared_choice(unit, said, ranks, at) {
                all.parts.insert(join, choice.part.clone());
                all.at.insert(at, Group::Choice(Box::new(choice)));
                all.inside.insert(join);
            }
        }
        for at in 0..unit.contract.body.len() {
            let routed = |n: usize| match all.at.get(&n) {
                Some(Group::Routed(sum)) => Some(&**sum),
                _ => None,
            };
            let does = |n: usize| ranks.nodes[n];
            if let Some((sum, inside, ports)) = experts::gated_sum(unit, reads, at, &routed, &does)
            {
                all.at.insert(at, Group::Gated(Box::new(sum)));
                all.inside.extend(inside);
                all.ports.extend(ports);
            }
        }
        let mut at = 0;
        while at < unit.contract.body.len() {
            let Some(step) = recurrent::step(unit, stores, from, at) else {
                at += 1;
                continue;
            };
            at += recurrent::NODES;
            all.at.insert(at - 1, Group::Recurrent(Box::new(step)));
            all.inside.extend(at - recurrent::NODES..at - 1);
        }
        all
    }
}
