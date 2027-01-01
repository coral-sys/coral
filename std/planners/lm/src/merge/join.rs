//! Several contracts as one ([`Joined`]): all that they have one after the other, and each value of
//! the unit's own item read from the body. What two parts have alike, as a table that both read,
//! stands there twice: the check of a merged unit's declaration (`joined` of `coral-plan-devices`)
//! lays the parts one behind the other and compares. The rows of a request that the unit itself
//! makes are read from the body too, behind those that the pages had before it
//! ([`super::own_rows`]).
use super::buffers::{each_buffer_of_fact, each_buffer_of_view, stored_in, words_of, Lies};
use super::own_rows::{split, GoesOn, Kept};
use super::{JoinLaunches, Merging, NotMerged};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use std::collections::{BTreeMap, BTreeSet};

/// A value that the unit has once a part of it ran, for a later part that reads it of its own item.
struct Has {
    /// The buffers that it was stored in.
    at: Vec<BufferIxWire>,
    node: NodeIdWire,
    is: OperandWire,
}

/// Contracts that become one.
pub(super) struct Joined {
    contract: ContractWire,
    binding: BindingWire,
    /// The facts that it asks for have these sources.
    srcs: Vec<SrcWire>,
    /// Which unit's fact each one that it leaves is: the unit, its event, the fact's place there.
    posts: Vec<(u64, u64, u64)>,
    /// The units of the plan that it has, in order.
    units: Vec<usize>,
    /// What it launches, part by part.
    launches: Vec<LaunchWire>,
    has: Vec<Has>,
    /// What it stored of its own items, a row each, for a later part that reads the rows of a
    /// request.
    kept: Vec<Kept>,
    /// Every buffer that it writes.
    written: BTreeSet<BufferIxWire>,
    /// Its event's writes, by the buffer that each one's first cell lies in.
    writes_in: BTreeMap<Option<BufferIxWire>, Vec<usize>>,
    /// Every buffer whose whole numbers it goes by, asks a fact about or leaves one about.
    numbers: BTreeSet<BufferIxWire>,
    /// The layers past whose stores it went on: of each, the nodes whose rows its attentions read.
    past: Vec<BTreeSet<u64>>,
    /// It is a unit whose kernel has the word itself (`OperandWire::Extended`), so nothing goes
    /// into it.
    whole: bool,
}

/// Whether an output of the joined body is told, by its node, where a unit went on past a store.
pub(super) type Shown<'a> = &'a dyn Fn(&[BodyNodeWire], &OutputWire, &NodeIdWire) -> bool;

/// The constant `n`.
pub(super) fn konst(n: i64) -> AffineWire {
    AffineWire {
        linear: LinearWire {
            constant: n,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    }
}

/// The element's own coordinate: the value whole, in its order.
fn whole() -> AffineWire {
    AffineWire {
        linear: LinearWire {
            constant: 0,
            terms: vec![(1, VarWire::Dim(2))],
            stride_terms: vec![],
        },
        words: vec![],
    }
}

/// The target names the whole value of item `i` itself.
fn own_item(t: &TargetWire, b: &BindingWire) -> bool {
    t.pin.is_none() && names_own(t, b)
}

/// [`own_item`], whatever the target's pin is.
fn names_own(t: &TargetWire, b: &BindingWire) -> bool {
    t.group == b.item_group && t.index == b.item_index && t.element == whole()
}

/// The two views take in the same cells, in the same form.
fn same_place(a: &ViewWire, b: &ViewWire) -> bool {
    (a.rank, &a.bounds, &a.guards, &a.cells) == (b.rank, &b.bounds, &b.guards, &b.cells)
        && (&a.codec, &a.lane) == (&b.codec, &b.lane)
}

/// The buffer that the view's first cell lies in. Two views of the same cells have the same.
fn first_in(v: &ViewWire) -> Option<BufferIxWire> {
    v.cells.first().map(|c| c.buffer)
}

/// The one event of `k`, if it is one launch of a kernel on one device.
fn program(k: &ContractWire) -> Option<(&EventWire, &LaunchWire)> {
    match &k.events[..] {
        [event] => match &event.launches[..] {
            [l] if l.peer.is_none() && l.comm.is_none() && !l.grid.is_empty() => Some((event, l)),
            _ => None,
        },
        _ => None,
    }
}

/// An operand of `k` reads values of the unit's own items after the members of a port.
fn extends(k: &ContractWire) -> bool {
    let args = k.body.iter().flat_map(|n| &n.args);
    let mut all = args.chain(k.outputs.iter().map(|o| &o.source));
    all.any(|o| matches!(o, OperandWire::Extended { .. }))
}

impl Joined {
    /// Unit `at` by itself; `None` if it is not one launch of a kernel.
    pub(super) fn alone(at: usize, unit: &UnitWire, k: &ContractWire) -> Option<Joined> {
        let (event, launch) = program(k)?;
        let post = |i| (at as u64, 0, i as u64);
        let mut joined = Joined {
            contract: k.clone(),
            binding: unit.binding.clone(),
            srcs: unit.int_srcs.first()?.srcs.clone(),
            posts: (0..event.int_post.len()).map(post).collect(),
            units: vec![at],
            launches: vec![launch.clone()],
            has: vec![],
            kept: vec![],
            past: vec![],
            whole: extends(k),
            written: event.writes.iter().flat_map(stored_in).collect(),
            writes_in: BTreeMap::new(),
            numbers: words_of(k, &unit.binding),
        };
        joined.keep_writes(0, &event.writes);
        joined.keep_left(event);
        let outputs = k.outputs.iter().zip(&unit.binding.outputs);
        let is: Vec<_> = outputs.map(|(o, t)| (o, t, o.source.clone())).collect();
        joined.keep_known(k, &unit.binding, is);
        Some(joined)
    }

    /// Notes `writes`, the event's from number `from` on, by where they lie.
    fn keep_writes(&mut self, from: usize, writes: &[ViewWire]) {
        for (at, v) in (from..).zip(writes) {
            self.writes_in.entry(first_in(v)).or_default().push(at);
        }
    }

    pub(super) fn device(&self) -> u64 {
        self.contract.events[0].launches[0].device
    }

    /// Whether it writes buffer `b`.
    pub(super) fn stores(&self, b: BufferIxWire) -> bool {
        self.written.contains(&b)
    }

    /// The buffers that hold what an operator of `discrete` results gave.
    pub(super) fn choices(&self, discrete: &dyn Fn(u64) -> bool) -> BTreeSet<BufferIxWire> {
        let k = &self.contract;
        let choice = |o: &&OutputWire| match o.source {
            OperandWire::Body(b) => discrete(k.body[b as usize].op),
            _ => false,
        };
        let chosen = k.outputs.iter().filter(choice);
        chosen.flat_map(|o| stored_in(&o.view)).collect()
    }

    /// Notes what the outputs `is` of a part store of its own item, each with what it is in the
    /// joined contract.
    fn keep_known(
        &mut self,
        k: &ContractWire,
        b: &BindingWire,
        is: Vec<(&OutputWire, &TargetWire, OperandWire)>,
    ) {
        for (o, t, now) in is {
            let one = match &o.source {
                OperandWire::Body(_) => true,
                OperandWire::Input(p) => k.inputs[*p as usize].members == konst(1),
                OperandWire::Carry { .. } | OperandWire::Extended { .. } => false,
            };
            // A value that is stored once a block has the pin of its place in its name too.
            if !one || t.pin != o.pin || !names_own(t, b) {
                continue;
            }
            let at = stored_in(&o.view);
            // A row that is not stored, since its place holds it already, is computed all the same.
            if let OperandWire::Body(body) = now {
                self.kept.push(Kept {
                    at: at.clone(),
                    node: t.node.clone(),
                    body,
                    at_pin: o.pin.clone(),
                });
            }
            if o.live.is_empty() && o.pin.is_none() {
                self.has.push(Has {
                    at,
                    node: t.node.clone(),
                    is: now,
                });
            }
        }
    }

    /// Notes the numbers of which a part with this event leaves facts.
    fn keep_left(&mut self, event: &EventWire) {
        for fact in &event.int_post {
            each_buffer_of_fact(&mut fact.clone(), &mut |b| {
                self.numbers.insert(*b);
            });
        }
    }

    /// Takes unit `at` in, whose contract is `k`. If it may not, nothing has changed.
    pub(super) fn take(
        &mut self,
        at: usize,
        unit: &UnitWire,
        k: &ContractWire,
        lies: &Lies<'_>,
        far: Merging,
    ) -> Result<(), NotMerged> {
        let (event, launch) = program(k).ok_or(NotMerged::NotOneProgram)?;
        if self.whole || extends(k) {
            return Err(NotMerged::Extended);
        }
        let b = &unit.binding;
        if launch.device != self.device() {
            return Err(NotMerged::OtherDevice);
        }
        let same = k.items == self.contract.items
            && b.item_group == self.binding.item_group
            && b.item_index == self.binding.item_index;
        if !same {
            return Err(NotMerged::OtherItems);
        }
        let srcs = &unit.int_srcs.first().ok_or(NotMerged::NotOneProgram)?.srcs;
        // A fact that a part leaves word for word is not asked for behind it: no part writes over
        // what it speaks of.
        let left = &self.contract.events[0].int_post;
        let mut open = k.clone();
        let (asked, srcs): (Vec<_>, Vec<_>) = event
            .int_pre
            .iter()
            .cloned()
            .zip(srcs.iter().cloned())
            .filter(|(fact, _)| !left.contains(fact))
            .unzip();
        let inside = |s: &SrcWire| matches!(s, SrcWire::Post { unit, .. } if self.units.contains(&(*unit as usize)));
        if srcs.iter().any(inside) {
            return Err(NotMerged::AsksFact);
        }
        open.events[0].int_pre.clone_from(&asked);
        let numbers = words_of(&open, b);
        if let Some(table) = lies.first_of(&numbers, &self.written) {
            return Err(NotMerged::ReadsStored(table));
        }
        // What each port is in the joined contract, with the ports that it does not have yet.
        let mut new: Vec<(PortWire, TargetWire)> = vec![];
        let mut ports: Vec<OperandWire> = vec![];
        let mut goes_on = false;
        // The kept values that it attends to. Several ranks have one layer's under one number.
        let attended = b.inputs.iter().filter(|t| t.pin.is_some());
        let layer: BTreeSet<u64> = attended.map(|t| t.node.base.0).collect();
        let known = self.past.iter().any(|l| !l.is_disjoint(&layer));
        let goes = known || far.goes_past(self.past.len());
        for (p, t) in k.inputs.iter().zip(&b.inputs) {
            let from = stored_in(&p.view);
            let mine = p.members == konst(1) && p.zero.is_empty() && own_item(t, b);
            let made = |h: &&Has| mine && h.node == t.node && h.at == from;
            if let Some(h) = self.has.iter().rev().find(made) {
                ports.push(h.is.clone());
                continue;
            }
            let mut p = p.clone();
            // The rows that the unit has made of what the port reads.
            let mut own = None;
            let pages = from.into_iter().collect();
            if let Some(b) = lies.first_of(&pages, &self.written) {
                if !goes {
                    return Err(NotMerged::ReadsStored(b));
                }
                let no = |why| NotMerged::NotExtended(b, why);
                let (old, rows) = split(
                    &p,
                    t,
                    &self.binding,
                    &self.kept,
                    &event.int_pre,
                    lies.most(&k.items),
                )
                .map_err(no)?;
                p = old;
                own = Some(rows);
                goes_on = true;
            }
            if let Some(of) = p.mirror {
                match ports.get(of as usize) {
                    Some(OperandWire::Input(q)) => p.mirror = Some(*q),
                    // The copy that it mirrors is a value of the body now, so this one is a value
                    // from memory beside it.
                    _ => return Err(NotMerged::ReadsStored(stored_in(&p.view)[0])),
                }
            }
            let init = (self.contract.inputs.len() + new.len()) as u64;
            new.push((p, t.clone()));
            ports.push(match own {
                Some(GoesOn { body, count, own }) => OperandWire::Extended {
                    init,
                    body,
                    count,
                    own,
                },
                None => OperandWire::Input(init),
            });
        }
        let first = self.contract.body.len() as u64;
        let now = |o: &OperandWire| -> Result<OperandWire, NotMerged> {
            Ok(match o {
                OperandWire::Input(p) => ports[*p as usize].clone(),
                OperandWire::Body(b) => OperandWire::Body(first + b),
                OperandWire::Carry { init, body, cont } => match &ports[*init as usize] {
                    OperandWire::Input(init) => OperandWire::Carry {
                        init: *init,
                        body: first + body,
                        cont: cont.clone(),
                    },
                    // A run of items starts from memory alone.
                    _ => {
                        let port = &k.inputs[*init as usize];
                        return Err(NotMerged::ReadsStored(stored_in(&port.view)[0]));
                    }
                },
                OperandWire::Extended { .. } => return Err(NotMerged::Extended),
            })
        };
        let mut body = vec![];
        for (node, name) in k.body.iter().zip(&b.body_nodes) {
            let args = node.args.iter().map(now).collect::<Result<_, _>>()?;
            let node = BodyNodeWire {
                args,
                ..node.clone()
            };
            body.push((node, name.clone()));
        }
        let mut outputs = vec![];
        for (o, t) in k.outputs.iter().zip(&b.outputs) {
            let source = now(&o.source)?;
            if let (OperandWire::Extended { .. }, OperandWire::Input(p)) = (&source, &o.source) {
                // It copies rows from the pages, and a contract gives no output of several items.
                let from = stored_in(&k.inputs[*p as usize].view);
                return Err(NotMerged::ReadsStored(from[0]));
            }
            outputs.push((o, t, source));
        }
        let stores: BTreeSet<_> = event.writes.iter().flat_map(stored_in).collect();
        if let Some(b) = stores.intersection(&self.written).next() {
            return Err(NotMerged::StoredTwice(*b));
        }
        if let Some(b) = stores.intersection(&self.numbers).next() {
            return Err(NotMerged::StoresNumber(*b));
        }
        // From here on nothing refuses.
        let event_now = &mut self.contract.events[0];
        // What the unit wrote before, whole, is read as a value: the ports have shown it. A read of
        // more, as of the pages, takes in what lay there before it.
        let there = &self.writes_in;
        let made = |v: &&ViewWire| {
            let mut those = there.get(&first_in(v)).into_iter().flatten();
            !those.any(|at| same_place(&event_now.writes[*at], v))
        };
        let read: Vec<_> = event.reads.iter().filter(made).cloned().collect();
        event_now.reads.extend(read);
        let had = event_now.writes.len();
        event_now.writes.extend(event.writes.iter().cloned());
        // A fact that a part before asks for, word for word, is asked for once.
        let (asked, srcs): (Vec<_>, Vec<_>) = asked
            .into_iter()
            .zip(srcs)
            .filter(|(fact, _)| !event_now.int_pre.contains(fact))
            .unzip();
        event_now.int_pre.extend(asked);
        self.srcs.extend(srcs);
        for (i, fact) in event.int_post.iter().enumerate() {
            event_now.int_post.push(fact.clone());
            self.posts.push((at as u64, 0, i as u64));
        }
        self.launches.push(launch.clone());
        for (p, t) in new {
            self.contract.inputs.push(p);
            self.binding.inputs.push(t);
        }
        for (node, name) in body {
            self.contract.body.push(node);
            self.binding.body_nodes.push(name);
        }
        for (o, t, source) in &outputs {
            self.contract.outputs.push(OutputWire {
                source: source.clone(),
                ..(*o).clone()
            });
            self.binding.outputs.push((*t).clone());
        }
        self.keep_writes(had, &event.writes);
        self.written.extend(stores);
        self.numbers.extend(numbers);
        self.keep_left(event);
        if goes_on && !known {
            self.past.push(layer);
        }
        self.keep_known(k, b, outputs);
        self.units.push(at);
        Ok(())
    }

    /// The contract without what lies in the buffers `inside`, its binding and the sources of its
    /// facts. `posts` gets the new place of each fact that it leaves. A unit that went on past a
    /// store tells of its outputs those that `shown` says: a buffer may hold several values, one
    /// after the other, and at the unit's end it has the last alone.
    pub(super) fn finish(
        &self,
        inside: &BTreeSet<BufferIxWire>,
        shown: Shown<'_>,
        posts: &mut BTreeMap<(u64, u64, u64), u64>,
        join: JoinLaunches<'_>,
    ) -> (ContractWire, BindingWire, EventSrcsWire) {
        let (mut contract, mut binding) = (self.contract.clone(), self.binding.clone());
        let stays = |v: &ViewWire| {
            let mut all = true;
            each_buffer_of_view(&mut v.clone(), &mut |b| all &= !inside.contains(b));
            all
        };
        let outputs = std::mem::take(&mut contract.outputs);
        let named = std::mem::take(&mut binding.outputs);
        for (o, t) in outputs.into_iter().zip(named) {
            let told = self.past.is_empty() || shown(&contract.body, &o, &t.node);
            if stays(&o.view) && told {
                contract.outputs.push(o);
                binding.outputs.push(t);
            }
        }
        let event = &mut contract.events[0];
        event.reads.retain(stays);
        event.writes.retain(stays);
        let facts = std::mem::take(&mut event.int_post);
        for (fact, from) in facts.into_iter().zip(&self.posts) {
            let mut all = true;
            each_buffer_of_fact(&mut fact.clone(), &mut |b| all &= !inside.contains(b));
            if all {
                posts.insert(*from, event.int_post.len() as u64);
                event.int_post.push(fact);
            }
        }
        event.launches = vec![join(&self.launches, inside)];
        let srcs = EventSrcsWire {
            srcs: self.srcs.clone(),
        };
        (contract, binding, srcs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coral_plan_schema::ids::{ContractIxWire, NodeIxWire, StreamIxWire};

    /// What the pass notes of a unit that stores the value of its one node with the pin `at` at its
    /// place and the pin `named` in its name.
    fn noted(at: Option<PinWire>, named: Option<PinWire>) -> Joined {
        let item = AffineWire {
            linear: LinearWire {
                constant: 0,
                terms: vec![(1, VarWire::Dim(0))],
                stride_terms: vec![],
            },
            words: vec![],
        };
        let cell = CellWire {
            buffer: BufferIxWire(7),
            offset: item.clone(),
            width: 4,
        };
        let view = ViewWire {
            rank: 3,
            bounds: vec![konst(1).linear; 3],
            guards: vec![],
            cells: vec![cell.clone()],
            write_units: vec![cell],
            codec: 0,
            lane: konst(0).linear,
        };
        let launch = LaunchWire {
            kernel: 0,
            rank: 0,
            device: 1,
            digest: vec![],
            grid: vec![konst(1)],
            block: vec![],
            peer: None,
            args: vec![],
            comm: None,
        };
        let contract = ContractWire {
            events: vec![EventWire {
                launches: vec![launch],
                preds: vec![],
                reads: vec![],
                writes: vec![view.clone()],
                int_pre: vec![],
                int_post: vec![],
            }],
            items: konst(1),
            inputs: vec![],
            body: vec![BodyNodeWire {
                op: 0,
                args: vec![],
                len: konst(1),
            }],
            outputs: vec![OutputWire {
                view,
                source: OperandWire::Body(0),
                live: vec![],
                pin: at,
            }],
        };
        let node = NodeIdWire {
            base: NodeIxWire(5),
            sub: 0,
        };
        let binding = BindingWire {
            body_nodes: vec![node.clone()],
            item_group: konst(-2),
            item_index: item.clone(),
            inputs: vec![],
            outputs: vec![TargetWire {
                node,
                group: konst(-2),
                index: item,
                element: whole(),
                pin: named,
            }],
        };
        let unit = UnitWire {
            contract: ContractIxWire(0),
            binding,
            stream: StreamIxWire(0),
            waits: vec![],
            int_srcs: vec![EventSrcsWire { srcs: vec![] }],
        };
        Joined::alone(0, &unit, &contract).expect("one launch")
    }

    /// **A value stored once a block is noted with its pin, and is handed to nobody as a row**; one
    /// with a place for each item is noted without and handed on; one whose name has another pin
    /// than its place is not noted.
    #[test]
    fn a_value_stored_once_a_block_is_noted_with_its_pin() {
        let pin = |guard| PinWire {
            guards: vec![konst(guard)],
            count: konst(9).linear,
        };
        let of = |j: &Joined| -> Vec<Option<PinWire>> {
            j.kept.iter().map(|k| k.at_pin.clone()).collect()
        };
        let block = noted(Some(pin(3)), Some(pin(3)));
        assert_eq!((of(&block), block.has.len()), (vec![Some(pin(3))], 0));
        let row = noted(None, None);
        assert_eq!((of(&row), row.has.len()), (vec![None], 1));
        for (at, named) in [
            (Some(pin(3)), None),
            (None, Some(pin(3))),
            (Some(pin(3)), Some(pin(4))),
        ] {
            let other = noted(at, named);
            assert_eq!((of(&other), other.has.len()), (vec![], 0));
        }
    }
}
