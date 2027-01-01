//! What a step reads of the step before it, on the device: the buffer of the output itself, kept
//! from one plan invocation to the next. At the start of an execution, each entry `i` below the
//! frame parameter [`PREV`] holds the output of pick `i` of the last execution that sampled, under
//! the key that the reading port gives it with `i` for the entry. At the end of an execution that
//! samples, the buffer holds that execution's picks.
use super::frame::{Frame, Home, Table};
use super::names::first_number;
use super::{Target, WalkStep, PARAMS};
use crate::walk::Item;
use coral_plan_schema::graph::ModelGraph;
use coral_plan_schema::data::{
    AffineWire, AssertWire, LinearWire, NodeIdWire, PortWire, TargetWire, VarWire, ViewWire,
};
use coral_plan_schema::ids::{BufferIxWire, ParamIxWire};
use coral_plan_schema::kernel::BatchBucketWire;

/// The role of the frame parameter that comes after [`PARAMS`] in a plan of a graph with a feed
/// edge: how many entries the last execution that sampled wrote. No launch receives it.
pub const PREV: &str = "prev";

/// The role of that buffer in every plan, in addition to the value that it holds.
pub const LAST_PICKS: &str = "last_picks";

/// How the roles begin of the arrays that the other chips of a device have where one of them has
/// the kept outputs. Each is written, no value is said of it, and no value depends on it.
const BESIDE: &str = "beside";

/// The key group of a kept output, whose index is the entry. The steps of the execution itself have
/// group -2.
const KEPT: i64 = -4;

/// The kept outputs of one plan.
pub(super) struct Feed {
    /// The nodes the next step reads.
    nodes: Vec<u64>,
    /// Whether a joint step gathers them to every rank, into a buffer of their own. Otherwise the
    /// buffer is the one in which they are computed.
    gathered: bool,
    /// The first byte of the part that holds them in each rank's buffer, as given by the units that
    /// store them.
    parts: Vec<(u64, i64)>,
    /// The facts that the plan invocation starts from.
    entry: Vec<AssertWire>,
    /// The tables whose words say which entry a row reads, if there are any.
    tables: Vec<BufferIxWire>,
    /// The facts that it leaves, one for each rank and value.
    exit: Vec<((u64, u64, u64), AssertWire)>,
}

impl Feed {
    /// No kept output.
    pub(super) fn none() -> Feed {
        Feed {
            nodes: vec![],
            gathered: false,
            parts: vec![],
            entry: vec![],
            tables: vec![],
            exit: vec![],
        }
    }

    /// The kept outputs of a plan of `graph` with these steps. There are none without a feed edge.
    pub(super) fn of(graph: &ModelGraph, steps: &[WalkStep]) -> Feed {
        let nodes = graph.fed();
        let gathered = steps
            .iter()
            .filter_map(WalkStep::gives_to_all)
            .any(|n| nodes.contains(&n));
        Feed {
            nodes: nodes.iter().map(|n| n.0).collect(),
            gathered,
            ..Feed::none()
        }
    }

    /// Whether `name` is the role of a chip's array beside the kept outputs: [`BESIDE`] and the
    /// chip's number.
    pub(super) fn is_beside(&self, name: &str) -> bool {
        let chip = name.strip_prefix(BESIDE).map(str::parse::<u64>);
        !self.nodes.is_empty() && chip.is_some_and(|n| n.is_ok_and(|n| n > 0))
    }

    fn holds(&self, t: &TargetWire) -> bool {
        self.nodes.contains(&t.node.base.0)
    }

    /// Whether `t` names an output of the step before.
    fn kept(&self, t: &TargetWire) -> bool {
        let group = AffineWire {
            linear: LinearWire {
                constant: KEPT,
                terms: vec![],
                stride_terms: vec![],
            },
            words: vec![],
        };
        self.holds(t) && t.group == group
    }

    /// If the outputs are gathered: the home of a buffer that a unit reads or stores, where `held`
    /// lists its targets and whether each is stored. A unit that reads the outputs of the step
    /// before has the shared home of the kept buffer, and the unit of `items` that gathers them has
    /// the home of the whole buffer. The two are homes of one buffer.
    pub(super) fn home<'t>(
        &self,
        mut held: impl Iterator<Item = (&'t TargetWire, bool)>,
        items: &[Item],
    ) -> Option<Home> {
        let of = |(t, stored): (&TargetWire, bool)| match stored {
            false if self.kept(t) => Some(Home::Shared(LAST_PICKS.into())),
            true if self.holds(t) && items.contains(&Item::Gather(t.node.base)) => {
                Some(Home::Gathered(t.node.base.0))
            }
            _ => None,
        };
        held.find_map(|x| of(x).filter(|_| self.gathered))
    }

    /// Takes in that a unit reads `port`, named `t`. If the step before made the value, the plan
    /// invocation finds every entry that the last one wrote. A port that reads the same node from a
    /// step of this execution, as a copy of the picks does, reads what this execution made.
    pub(super) fn read(&mut self, port: &PortWire, t: &TargetWire) {
        if self.kept(t) {
            self.entry.push(entry_fact(&port.view, t));
            let words = [&port.members, &t.index]
                .into_iter()
                .chain(&port.view.guards);
            self.tables
                .extend(words.flat_map(|a| &a.words).map(|(_, w)| w.buffer));
        }
    }

    /// `tables`, the step tables of a rank in the order in which the units read them, with those
    /// that select kept outputs moved behind the others. The unit that joins the kept outputs is
    /// the first of all, so its tables would come first. But the engine finds the slots of an
    /// execution's rows at the first word of their block (`kv_fact_data` of
    /// `coral-runtime-table-checks`), and a session does not open a plan that has another table
    /// there.
    pub(super) fn last(&self, mut tables: Vec<BufferIxWire>) -> Vec<BufferIxWire> {
        tables.sort_by_key(|b| self.tables.contains(b));
        tables
    }

    /// Takes in that a unit on `rank` stores `out`, named `t`. If the next step reads it, the plan
    /// invocation leaves it there. If several units store a value on a rank, the next execution
    /// reads what the last of them stored.
    pub(super) fn stored(&mut self, rank: u64, out: &ViewWire, t: &TargetWire) {
        if self.holds(t) {
            let key = (rank, t.node.base.0, t.node.sub);
            self.exit.retain(|(k, _)| *k != key);
            self.exit.push((
                key,
                AssertWire::Stores {
                    view: out.clone(),
                    target: t.clone(),
                },
            ));
            self.parts.retain(|(r, _)| *r != rank);
            self.parts.push((rank, first_number(out, t).unwrap_or(0)));
        }
    }

    /// The facts at the start of the plan invocation and at its end.
    pub(super) fn facts(self) -> (Vec<AssertWire>, Vec<AssertWire>) {
        (self.entry, self.exit.into_iter().map(|(_, a)| a).collect())
    }

    /// The buffers of the kept outputs, which outlive a plan invocation: one for each rank and
    /// value, under both of its homes. The next execution finds the outputs at the first byte of
    /// the rank's part, wherever the reading unit is in the plan.
    pub(super) fn tables(&self, frame: &Frame) -> Vec<Table> {
        let homes = frame.homes();
        let part = |rank: u64| {
            self.parts
                .iter()
                .find(|(r, _)| *r == rank)
                .map_or(0, |(_, at)| *at)
        };
        let kept = homes.iter().filter_map(|(r, h, b)| match h {
            Home::Value(n, 0) if !self.gathered && self.nodes.contains(n) => {
                Some((*r, h, part(*r), *b))
            }
            Home::Gathered(n) if self.gathered && self.nodes.contains(n) => Some((*r, h, 0, *b)),
            _ => None,
        });
        // On a device of several chips, one of which has the picks, each other chip has an array of
        // that size in the same argument. It goes from step to step as theirs does, and nobody
        // reads it.
        let beside = homes.iter().filter_map(|(r, h, b)| match h {
            Home::Shared(name) if self.is_beside(name) => {
                Some((*r, vec![(h.clone(), 0)], frame.bytes(*b).unwrap_or(0)))
            }
            _ => None,
        });
        kept.map(|(r, h, at, b)| {
            (
                r,
                vec![(h.clone(), at), (Home::Shared(LAST_PICKS.into()), part(r))],
                frame.bytes(b).unwrap_or(0),
            )
        })
        .chain(beside)
        .collect()
    }
}

/// The parameters of a plan by role, as they are given to a kernel of a store whose
/// pages are counted by `pages`. `feeds`: some node of the graph reads the step before.
pub(super) fn params(feeds: bool, pages: ParamIxWire) -> Vec<(String, ParamIxWire)> {
    let prev = feeds.then_some(PREV);
    let mut all: Vec<_> = PARAMS
        .into_iter()
        .chain(prev)
        .zip(0..)
        .map(|(r, i)| (r.to_string(), ParamIxWire(i)))
        .collect();
    all[0].1 = pages;
    all
}

/// The parameter that counts the pages of store number `of` among the stores of pages: `"pages"`
/// for the first store. The parameters of the further stores come after all those of a plan of
/// `graph` with one such store, so those keep their numbers.
pub(super) fn pages_param(graph: &ModelGraph, of: u64) -> ParamIxWire {
    ParamIxWire(match of {
        0 => 0,
        _ => PARAMS.len() as u64 + u64::from(graph.feeds()) + of - 1,
    })
}

impl Target {
    /// The most outputs of a plan invocation of `class`, with at most `each` for one request: that
    /// many for every request that it holds, but at most one for each step.
    pub(super) fn outputs(&self, class: BatchBucketWire, each: u64) -> u64 {
        class
            .requests
            .min(self.slots)
            .saturating_mul(each)
            .min(class.tokens)
    }
}

/// The range of [`PREV`] in a serving plan of `graph`: from 0 to the most outputs that an execution
/// of any class leaves, where `each` has the most outputs of one request for each class. Even with
/// one output for a request this may be less than the number of slots. A table that stays on the
/// device has a row for each slot, but the picks have an entry only for each output of one
/// execution, and a joining kernel has room for that many.
pub(super) fn prev_range(graph: &ModelGraph, t: &Target, each: &[u64]) -> Option<(i64, i64)> {
    let most = t
        .classes
        .iter()
        .zip(each)
        .map(|(c, n)| t.outputs(*c, *n))
        .max()
        .unwrap_or(0);
    graph.feeds().then_some((0, most as i64))
}

/// What a plan invocation finds of the auxiliary inputs of its requests: for each row that uses
/// one, its value in the unit that the row's word names, as the port reads it. `None`: the port
/// names no unit, so no row of the execution uses one.
pub(super) fn aux_input_fact(port: &ViewWire, t: &TargetWire, rank: u64) -> Option<AssertWire> {
    let view = ViewWire {
        write_units: vec![],
        ..port.clone()
    };
    let target = TargetWire {
        node: own_copy(&t.node, rank),
        ..t.clone()
    };
    view.cells
        .iter()
        .any(|c| !c.offset.words.is_empty())
        .then_some(AssertWire::Stores { view, target })
}

/// Rank `rank`'s copy of a value of which each rank makes one, under the number that it has in the
/// whole plan.
pub(super) fn own_copy(n: &NodeIdWire, rank: u64) -> NodeIdWire {
    NodeIdWire {
        sub: if n.sub == 0 { 0 } else { rank + n.sub },
        ..n.clone()
    }
}

fn plain(terms: Vec<(i64, VarWire)>) -> AffineWire {
    AffineWire {
        linear: LinearWire {
            constant: 0,
            terms,
            stride_terms: vec![],
        },
        words: vec![],
    }
}

/// What the buffer of `port` holds at the start of a plan invocation. The port reads the entry that
/// an index word names, where a guard allows it. The fact is about every entry below [`PREV`], and
/// its first coordinate takes the place of the word in the cells and in the key.
fn entry_fact(port: &ViewWire, t: &TargetWire) -> AssertWire {
    let entry = |a: &AffineWire| {
        // First among the terms, where the unit that stores the entries has its row: the checks
        // compare cells term by term.
        let terms = a
            .words
            .iter()
            .map(|(k, _)| (*k, VarWire::Dim(0)))
            .chain(a.linear.terms.iter().cloned())
            .collect();
        AffineWire {
            linear: LinearWire {
                terms,
                ..a.linear.clone()
            },
            words: vec![],
        }
    };
    let mut view = port.clone();
    view.guards.clear();
    view.write_units.clear();
    if let Some(entries) = view.bounds.first_mut() {
        *entries = plain(vec![(1, VarWire::Param(ParamIxWire(PARAMS.len() as u64)))]).linear;
    }
    view.cells
        .iter_mut()
        .for_each(|c| c.offset = entry(&c.offset));
    AssertWire::Stores {
        view,
        target: TargetWire {
            index: entry(&t.index),
            ..t.clone()
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coral_plan_schema::data::{CellWire, WordKindWire, WordWire};
    use coral_plan_schema::ids::{BufferIxWire, NodeIxWire};

    fn linear(constant: i64, terms: Vec<(i64, VarWire)>) -> LinearWire {
        LinearWire {
            constant,
            terms,
            stride_terms: vec![],
        }
    }

    fn affine(linear: LinearWire, word: Option<(i64, WordWire)>) -> AffineWire {
        AffineWire {
            linear,
            words: word.into_iter().collect(),
        }
    }

    /// `last[src[t]]` from byte `at` of the buffer on, where `has[t]` is 1.
    fn port(at: i64) -> (ViewWire, TargetWire) {
        let row = || linear(0, vec![(1, VarWire::Dim(0))]);
        let src = || WordWire {
            buffer: BufferIxWire(3),
            index: row(),
            kind: WordKindWire::I32,
        };
        let has = WordWire {
            buffer: BufferIxWire(2),
            index: row(),
            kind: WordKindWire::I32,
        };
        let one = || linear(1, vec![]);
        let place = affine(linear(at, vec![(8, VarWire::Dim(2))]), Some((8, src())));
        let view = ViewWire {
            rank: 3,
            bounds: vec![
                linear(0, vec![(1, VarWire::Param(ParamIxWire(1)))]),
                one(),
                one(),
            ],
            guards: vec![affine(linear(-1, vec![]), Some((1, has)))],
            cells: vec![CellWire {
                buffer: BufferIxWire(1),
                offset: place,
                width: 8,
            }],
            write_units: vec![],
            codec: 3,
            lane: linear(0, vec![]),
        };
        let target = TargetWire {
            node: coral_plan_schema::data::NodeIdWire {
                base: NodeIxWire(9),
                sub: 0,
            },
            group: affine(linear(-4, vec![]), None),
            index: affine(linear(0, vec![]), Some((1, src()))),
            element: affine(linear(0, vec![(1, VarWire::Dim(2))]), None),
            pin: None,
        };
        (view, target)
    }

    /// The pages of a further store are counted by a parameter after [`PREV`], if the plan has
    /// that, so no other parameter moves. Each kernel is given the parameter of its own store.
    #[test]
    fn a_further_store_moves_no_parameter() {
        let mut g = ModelGraph::default();
        let op_ix = g
            .op_index("t/word", &[1], coral_plan_schema::graph::Kind::Discrete)
            .expect("a row");
        let made = g.node(op_ix, &[], 1).expect("a node");
        assert_eq!([0, 1, 2].map(|k| pages_param(&g, k).0), [0, 5, 6]);
        g.node(op_ix, &[(made, coral_plan_schema::graph::Reach::Fed)], 1)
            .expect("a reader of the last step's");
        assert_eq!([0, 1, 2].map(|k| pages_param(&g, k).0), [0, 6, 7]);
        let of = |k| {
            params(g.feeds(), pages_param(&g, k))
                .into_iter()
                .map(|(r, p)| (r, p.0))
                .collect::<Vec<_>>()
        };
        let (first, further) = (of(0), of(1));
        assert_eq!(
            (&first[0], &further[0]),
            (&("pages".to_string(), 0), &("pages".to_string(), 6))
        );
        assert_eq!(
            (&first[1..], first[5].clone()),
            (&further[1..], (PREV.to_string(), 5))
        );
    }

    /// Only a port with the key group of the kept outputs finds them at the start of a plan
    /// invocation. A copy of the execution's own picks reads the same node in group -2, and adds no
    /// fact and no table to move.
    #[test]
    fn a_port_that_reads_the_records_own_picks_finds_nothing_kept() {
        let (view, target) = port(0);
        let members = AffineWire {
            linear: linear(1, vec![]),
            words: vec![],
        };
        let port = PortWire {
            view,
            members,
            zero: vec![],
            mirror: None,
            pin: None,
        };
        let read = |group: i64| {
            let mut feed = Feed {
                nodes: vec![9],
                gathered: false,
                parts: vec![],
                entry: vec![],
                tables: vec![],
                exit: vec![],
            };
            feed.read(
                &port,
                &TargetWire {
                    group: affine(linear(group, vec![]), None),
                    ..target.clone()
                },
            );
            (feed.entry.len(), feed.tables.len())
        };
        assert_eq!(read(-2), (0, 0));
        let (facts, tables) = read(KEPT);
        assert!(facts == 1 && tables > 0);
    }

    /// The fact is about every entry that the last execution wrote, in the part of the buffer that
    /// the port reads. For a part that starts later it is the same fact at that offset.
    #[test]
    fn the_fact_is_about_every_entry_from_the_ports_first_byte_on() {
        for at in [0, 256] {
            let (view, target) = port(at);
            let AssertWire::Stores { view: v, target: t } = entry_fact(&view, &target) else {
                panic!("a stored value")
            };
            assert_eq!(
                v.bounds[0],
                linear(
                    0,
                    vec![(1, VarWire::Param(ParamIxWire(PARAMS.len() as u64)))]
                )
            );
            assert_eq!(
                (v.bounds[1..].to_vec(), v.guards.len(), v.codec),
                (view.bounds[1..].to_vec(), 0, view.codec)
            );
            let place = linear(at, vec![(8, VarWire::Dim(0)), (8, VarWire::Dim(2))]);
            assert_eq!(
                v.cells,
                [CellWire {
                    buffer: BufferIxWire(1),
                    offset: affine(place, None),
                    width: 8
                }]
            );
            assert_eq!(
                (t.index, t.group),
                (
                    affine(linear(0, vec![(1, VarWire::Dim(0))]), None),
                    target.group
                )
            );
        }
    }
}
