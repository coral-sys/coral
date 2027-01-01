//! One written form for a kernel's contract. An event's reads, writes, integer facts and
//! predecessors are sets, but a contract lists them in some order. [`normal`] sorts these lists, so
//! that two contracts that differ only in that order get one form. `KernelCatalogWire::select`
//! returns every contract with its lists so sorted: a declared one in the numbers of its
//! declaration, before the plan's go in, and any other in the plan's.
//!
//! The plan verifier checks the sorted contract itself. What a card declares is
//! brought into the same order (`coral_plan_contract_builders::card::of_card`, by a proved
//! function), so that a plan's contract and its declaration list the same things alike.
//!
//! Everything else stays as written, because its order means something (launches, argument slots,
//! events, ports, body, outputs, bounds, cells) or because the verifier's readers match it in order
//! (guards, and the terms of a sum).
//!
//! The numbers of buffers and parameters are the author's choice too, so the lists are not sorted
//! by them. Each number is named by the place where the parts that stay as written first name it,
//! the launches' argument slots before all others. The numbers that only the sorted lists name come
//! after them, in an order that follows from what the lists say (`names`). The contract keeps its
//! own numbers: whatever else names them (the binding, the buffer roles) still fits.
//!
//! **Nothing here is trusted.** [`places`] borrows the contract and gives numbers;
//! [`crate::sorted`] sorts the lists by them, and any numbers give an order of the same entries.
use crate::contract_data::*;
pub use crate::sorted::normal;
use names::{ShapedNames, Work};
use std::collections::{BTreeMap, BTreeSet};

mod names;
#[cfg(test)]
mod tests;

/// How many numbers the search for an order of names may read. One contract's order takes a second
/// at most.
pub const MOST_READS: u64 = 4_000_000;

/// Why [`normal`] refuses a contract whose order takes more.
pub const TOO_MUCH_WORK: &str =
    "the buffers and parameters that only the contract's facts and views name are too much \
                                 alike: to order them takes more than 4000000 reads of a number";

/// Where each entry of an event's sorted lists goes: a number for each, in the order of the list.
pub struct EventPlaces {
    /// Of its reads.
    pub reads: Vec<usize>,
    /// Of its writes.
    pub writes: Vec<usize>,
    /// Of the facts before its launches.
    pub int_pre: Vec<usize>,
    /// Of the facts behind them.
    pub int_post: Vec<usize>,
}

/// The places of the entries of each event of `contract`, whose facts are sorted already.
///
/// # Errors
/// [`TOO_MUCH_WORK`], as [`normal`].
pub fn places(contract: &ContractWire) -> Result<Vec<EventPlaces>, &'static str> {
    places_within(
        contract,
        &mut Work {
            left: MOST_READS,
            refusal: TOO_MUCH_WORK,
        },
    )
}

/// [`places`], with this much work for the order of the names.
fn places_within(
    contract: &ContractWire,
    work: &mut Work,
) -> Result<Vec<EventPlaces>, &'static str> {
    let mut naming = Naming::default();
    kept(&mut contract.clone(), &mut |kind, n| naming.add(kind, *n));
    let (free, items) = free(contract, &naming);
    let kinds: Vec<usize> = free.iter().map(|(kind, _)| *kind as usize).collect();
    for x in names::order(&kinds, items, work)? {
        naming.add(free[x].0, free[x].1);
    }
    let views = |all: &[ViewWire]| ranked(all.iter().map(|v| naming.view(v)).collect());
    let facts = |all: &[AssertWire]| ranked(all.iter().map(|f| naming.fact(f)).collect());
    let of = |e: &EventWire| EventPlaces {
        reads: views(&e.reads),
        writes: views(&e.writes),
        int_pre: facts(&e.int_pre),
        int_post: facts(&e.int_post),
    };
    Ok(contract.events.iter().map(of).collect())
}

/// The place of each of `keys` when they are sorted. Of equal ones the first comes first.
fn ranked<K: Ord>(keys: Vec<K>) -> Vec<usize> {
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_by(|a, b| keys[*a].cmp(&keys[*b]));
    let mut places = vec![0; keys.len()];
    for (at, x) in order.into_iter().enumerate() {
        places[x] = at;
    }
    places
}

/// `contract` and the affine numbers `beside` it, each parameter under the number that `of` has for
/// it. `None`: `of` has none. No order changes.
pub(crate) fn renumbered<'a>(
    contract: &mut ContractWire,
    beside: impl Iterator<Item = &'a mut AffineWire>,
    of: impl Fn(u64) -> Option<u64>,
) -> Option<()> {
    let mut all = Some(());
    let mut see = |kind: Kind, n: &mut u64| match (kind, of(*n)) {
        (Kind::Buffer, _) => {}
        (Kind::Param, Some(to)) => *n = to,
        (Kind::Param, None) => all = None,
    };
    kept(contract, &mut see);
    for EventWire {
        launches: _,
        preds: _,
        reads,
        writes,
        int_pre,
        int_post,
    } in &mut contract.events
    {
        reads
            .iter_mut()
            .chain(writes)
            .for_each(|v| view(v, &mut see));
        int_pre
            .iter_mut()
            .chain(int_post)
            .for_each(|f| fact(f, &mut see));
    }
    beside.for_each(|a| affine(a, &mut see));
    all
}

/// An entry of a sorted list.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum Listed {
    View(ViewWire),
    Fact(Box<AssertWire>),
}

/// The numbers that only the sorted lists of `contract` name, and the entries that name them: an
/// item's names are places in that list of numbers, and its shape stands for the event, the list
/// and the rest of the entry, in which `naming` has a name for every number.
fn free(contract: &ContractWire, naming: &Naming) -> (Vec<(Kind, u64)>, Vec<ShapedNames>) {
    let mut free = vec![];
    let mut found = vec![];
    for (
        at,
        EventWire {
            launches: _,
            preds: _,
            reads,
            writes,
            int_pre,
            int_post,
        },
    ) in contract.events.iter().enumerate()
    {
        let views = [reads, writes]
            .into_iter()
            .zip(0..)
            .flat_map(|(vs, list)| vs.iter().map(move |v| (list, v)));
        let facts = [int_pre, int_post]
            .into_iter()
            .zip(2..)
            .flat_map(|(fs, list)| fs.iter().map(move |f| (list, f)));
        let views = views.map(|(list, v)| (list, Listed::View(v.clone())));
        for (list, mut entry) in
            views.chain(facts.map(|(list, f)| (list, Listed::Fact(Box::new(f.clone())))))
        {
            let mut names = vec![];
            let mut see =
                |kind: Kind, n: &mut u64| {
                    let name = naming.name(kind, *n);
                    if name == NO_NAME {
                        names.push(free.iter().position(|f| *f == (kind, *n)).unwrap_or_else(
                            || {
                                free.push((kind, *n));
                                free.len() - 1
                            },
                        ));
                    }
                    *n = name;
                };
            match &mut entry {
                Listed::View(v) => view(v, &mut see),
                Listed::Fact(f) => fact(f, &mut see),
            }
            if !names.is_empty() {
                found.push(((at, list, entry), names));
            }
        }
    }
    let shapes: BTreeSet<_> = found.iter().map(|(shape, _)| shape).collect();
    let shapes: BTreeMap<_, usize> = shapes.into_iter().zip(0..).collect();
    let items = found
        .iter()
        .map(|(shape, names)| ShapedNames {
            shape: shapes[shape],
            names: names.clone(),
        })
        .collect();
    (free, items)
}

/// The name of a number that has none yet.
const NO_NAME: u64 = u64::MAX;

/// Names for a contract's buffers and parameters: a number's name is its place in the list.
#[derive(Default)]
struct Naming {
    buffers: Vec<u64>,
    params: Vec<u64>,
}

impl Naming {
    fn add(&mut self, kind: Kind, n: u64) {
        let list = match kind {
            Kind::Buffer => &mut self.buffers,
            Kind::Param => &mut self.params,
        };
        if !list.contains(&n) {
            list.push(n);
        }
    }

    /// The name of `n`, or [`NO_NAME`].
    fn name(&self, kind: Kind, n: u64) -> u64 {
        let list = match kind {
            Kind::Buffer => &self.buffers,
            Kind::Param => &self.params,
        };
        list.iter()
            .position(|x| *x == n)
            .map_or(NO_NAME, |at| at as u64)
    }

    /// `v` with names for numbers.
    fn view(&self, v: &ViewWire) -> ViewWire {
        let mut v = v.clone();
        view(&mut v, &mut |kind, n| *n = self.name(kind, *n));
        v
    }

    /// `f` with names for numbers.
    fn fact(&self, f: &AssertWire) -> AssertWire {
        let mut f = f.clone();
        fact(&mut f, &mut |kind, n| *n = self.name(kind, *n));
        f
    }
}

/// What a number in a contract counts.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    Buffer,
    Param,
}

// Each walk below calls `see` with every buffer and parameter number of its value, in written
// order. Every walk takes its record apart with no `..`, so a new field fails to compile until it
// is handled.

/// The parts of a contract that stay as written: first the launches' argument slots, then the rest.
fn kept(k: &mut ContractWire, see: &mut dyn FnMut(Kind, &mut u64)) {
    let ContractWire {
        events,
        items,
        inputs,
        body,
        outputs,
    } = k;
    for a in events
        .iter_mut()
        .flat_map(|e| &mut e.launches)
        .flat_map(|l| &mut l.args)
    {
        arg(a, see);
    }
    for l in events.iter_mut().flat_map(|e| &mut e.launches) {
        let LaunchWire {
            kernel: _,
            rank: _,
            device: _,
            digest: _,
            grid,
            block,
            peer: _,
            args: _,
            comm: _,
        } = l;
        affines(grid, see);
        affines(block, see);
    }
    affine(items, see);
    for PortWire {
        view: v,
        members,
        zero,
        mirror: _,
        pin: p,
    } in inputs
    {
        view(v, see);
        affine(members, see);
        affines(zero, see);
        pin(p, see);
    }
    for BodyNodeWire { op: _, args, len } in body {
        for a in args {
            match a {
                OperandWire::Input(_) | OperandWire::Body(_) => {}
                OperandWire::Carry {
                    init: _,
                    body: _,
                    cont,
                } => affine(cont, see),
                OperandWire::Extended {
                    init: _,
                    body: _,
                    count,
                    own: OwnItemsWire { last, every: _ },
                } => {
                    affine(count, see);
                    affine(last, see);
                }
            }
        }
        affine(len, see);
    }
    for OutputWire {
        view: v,
        source: _,
        live,
        pin: p,
    } in outputs
    {
        view(v, see);
        affines(live, see);
        pin(p, see);
    }
}

fn arg(a: &mut ArgWire, see: &mut dyn FnMut(Kind, &mut u64)) {
    match a {
        ArgWire::Ptr { buffer, offset } => {
            see(Kind::Buffer, &mut buffer.0);
            affine(offset, see);
        }
        ArgWire::Scalar { value, width: _ } => affine(value, see),
        ArgWire::Null => {}
    }
}

fn fact(f: &mut AssertWire, see: &mut dyn FnMut(Kind, &mut u64)) {
    match f {
        AssertWire::Stores {
            view: v,
            target:
                TargetWire {
                    node: _,
                    group,
                    index,
                    element,
                    pin: p,
                },
        } => {
            view(v, see);
            [group, index, element]
                .into_iter()
                .for_each(|a| affine(a, see));
            pin(p, see);
        }
        AssertWire::AllHold {
            rank: _,
            bounds,
            guards,
            conclusion: value,
        }
        | AssertWire::Distinct {
            rank: _,
            bounds,
            guards,
            value,
        } => family(bounds, guards, value, see),
        AssertWire::Apart { left, right } => {
            for FamilyWire {
                rank: _,
                bounds,
                guards,
                value,
            } in [left, right]
            {
                family(bounds, guards, value, see);
            }
        }
    }
}

fn family(
    bounds: &mut [LinearWire],
    guards: &mut [AffineWire],
    value: &mut AffineWire,
    see: &mut dyn FnMut(Kind, &mut u64),
) {
    bounds.iter_mut().for_each(|b| linear(b, see));
    affines(guards, see);
    affine(value, see);
}

fn view(v: &mut ViewWire, see: &mut dyn FnMut(Kind, &mut u64)) {
    let ViewWire {
        rank: _,
        bounds,
        guards,
        cells,
        write_units,
        codec: _,
        lane,
    } = v;
    for CellWire {
        buffer,
        offset,
        width: _,
    } in cells.iter_mut().chain(write_units)
    {
        see(Kind::Buffer, &mut buffer.0);
        affine(offset, see);
    }
    bounds.iter_mut().for_each(|b| linear(b, see));
    affines(guards, see);
    linear(lane, see);
}

fn pin(p: &mut Option<PinWire>, see: &mut dyn FnMut(Kind, &mut u64)) {
    if let Some(PinWire { guards, count }) = p {
        affines(guards, see);
        linear(count, see);
    }
}

fn affines(s: &mut [AffineWire], see: &mut dyn FnMut(Kind, &mut u64)) {
    s.iter_mut().for_each(|a| affine(a, see));
}

fn affine(a: &mut AffineWire, see: &mut dyn FnMut(Kind, &mut u64)) {
    let AffineWire { linear: l, words } = a;
    linear(l, see);
    for (
        _,
        WordWire {
            buffer,
            index,
            kind: _,
        },
    ) in words
    {
        see(Kind::Buffer, &mut buffer.0);
        linear(index, see);
    }
}

fn linear(l: &mut LinearWire, see: &mut dyn FnMut(Kind, &mut u64)) {
    let LinearWire {
        constant: _,
        terms,
        stride_terms,
    } = l;
    for (_, var) in terms {
        match var {
            VarWire::Param(p) => see(Kind::Param, &mut p.0),
            VarWire::Dim(_) | VarWire::ItemDiv(_) | VarWire::ItemMod(_) => {}
        }
    }
    for (_dim, param) in stride_terms {
        see(Kind::Param, param);
    }
}
