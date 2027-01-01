//! **A contract's buffers replaced by others in all that the contract says of them**: its pointers,
//! its views and its facts alike. Such a unit is true to its own words, so only what the graph, the
//! step or the layer asks of it can tell that it is wrong.
use coral_plan_ir::data::{
    AffineData, ArgData, AssertData, BindingData, CellData, ContractData, DeploymentData,
    OperandData, PinData, TargetData, ViewData,
};
use coral_plan_ir::ids::{BufferIx, ContractIx};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::origin::DeclarationOriginWire;
use std::collections::BTreeSet;

/// Asked of each place that a view or a pointer names: its buffer and its first byte.
pub type OnPlace<'a> = &'a mut dyn FnMut(&mut BufferIx, &mut AffineData);
/// Asked of each sum that may read words.
pub type OnSum<'a> = &'a mut dyn FnMut(&mut AffineData);

fn view(v: &mut ViewData, at: OnPlace<'_>, sum: OnSum<'_>) {
    v.guards.iter_mut().for_each(&mut *sum);
    for CellData { buffer, offset, .. } in v.cells.iter_mut().chain(&mut v.write_units) {
        at(buffer, offset);
        sum(offset);
    }
}

fn pin(p: &mut Option<PinData>, sum: OnSum<'_>) {
    p.iter_mut().flat_map(|p| &mut p.guards).for_each(sum);
}

fn target(t: &mut TargetData, sum: OnSum<'_>) {
    [&mut t.group, &mut t.index, &mut t.element]
        .into_iter()
        .for_each(&mut *sum);
    pin(&mut t.pin, sum);
}

fn term(o: &mut OperandData, sum: OnSum<'_>) {
    match o {
        OperandData::Input(_) | OperandData::Body(_) => (),
        OperandData::Carry { cont, .. } => sum(cont),
        OperandData::Extended { count, own, .. } => {
            sum(count);
            sum(&mut own.last);
        }
    }
}

fn fact(f: &mut AssertData, at: OnPlace<'_>, sum: OnSum<'_>) {
    match f {
        AssertData::Stores {
            view: v, target: t, ..
        } => {
            view(v, at, sum);
            target(t, sum);
        }
        AssertData::AllHold {
            guards,
            conclusion: x,
            ..
        }
        | AssertData::Distinct {
            guards, value: x, ..
        } => {
            guards.iter_mut().for_each(&mut *sum);
            sum(x);
        }
        AssertData::Apart { left, right } => {
            for f in [left, right] {
                f.guards.iter_mut().for_each(&mut *sum);
                sum(&mut f.value);
            }
        }
    }
}

/// The buffers of which `f` reads a word.
#[must_use]
pub fn index_word_buffers_of(f: &AssertData) -> Vec<BufferIx> {
    let mut all = vec![];
    fact(&mut f.clone(), &mut |_, _| (), &mut |s| {
        all.extend(s.words.iter().map(|(_, w)| w.buffer))
    });
    all
}

/// Calls `at` for each place that a view of `c` or a pointer of a launch names, and `sum` for each
/// sum that may read words.
pub fn places(c: &mut ContractData, at: OnPlace<'_>, sum: OnSum<'_>) {
    for e in &mut c.events {
        e.reads
            .iter_mut()
            .chain(&mut e.writes)
            .for_each(|v| view(v, at, sum));
        for l in &mut e.launches {
            l.grid.iter_mut().chain(&mut l.block).for_each(&mut *sum);
            for a in &mut l.args {
                match a {
                    ArgData::Ptr { buffer, offset } => {
                        at(buffer, offset);
                        sum(offset);
                    }
                    ArgData::Scalar { value, .. } => sum(value),
                    ArgData::Null => (),
                }
            }
        }
        e.int_pre
            .iter_mut()
            .chain(&mut e.int_post)
            .for_each(|f| fact(f, at, sum));
    }
    sum(&mut c.items);
    for p in &mut c.inputs {
        view(&mut p.view, at, sum);
        sum(&mut p.members);
        p.zero.iter_mut().for_each(&mut *sum);
        pin(&mut p.pin, sum);
    }
    for b in &mut c.body {
        sum(&mut b.len);
        for a in &mut b.args {
            term(a, sum);
        }
    }
    for o in &mut c.outputs {
        view(&mut o.view, at, sum);
        term(&mut o.source, sum);
        o.live.iter_mut().for_each(&mut *sum);
        pin(&mut o.pin, sum);
    }
}

/// Calls `sum` for each sum that the binding of a unit names its values by.
pub fn binding(b: &mut BindingData, sum: OnSum<'_>) {
    sum(&mut b.item_group);
    sum(&mut b.item_index);
    b.inputs
        .iter_mut()
        .chain(&mut b.outputs)
        .for_each(|t| target(t, sum));
}

/// Which buffer stands in the place of each.
pub type MovedTo<'a> = &'a dyn Fn(BufferIx) -> BufferIx;

/// `a` in the place of `b` and `b` in the place of `a`; every other buffer as it is.
pub fn exchanged(a: BufferIx, b: BufferIx) -> impl Fn(BufferIx) -> BufferIx {
    move |x| {
        if x == a {
            b
        } else if x == b {
            a
        } else {
            x
        }
    }
}

fn words(s: &mut AffineData, to: MovedTo<'_>) {
    s.words
        .iter_mut()
        .for_each(|(_, w)| w.buffer = to(w.buffer));
}

/// `c` with `to(b)` in the place of each buffer `b`: in its launches, its views and its facts.
#[must_use]
pub fn renamed(c: &ContractData, to: MovedTo<'_>) -> ContractData {
    let mut c = c.clone();
    places(&mut c, &mut |b, _| *b = to(*b), &mut |s| words(s, to));
    c
}

/// The buffers that `c` names: in a launch, a view or a fact.
#[must_use]
pub fn buffers_of(c: &ContractData) -> BTreeSet<u64> {
    let (mut named, mut read) = (BTreeSet::new(), vec![]);
    let at = &mut |b: &mut BufferIx, _: &mut AffineData| {
        named.insert(b.0);
    };
    places(&mut c.clone(), at, &mut |s| {
        read.extend(s.words.iter().map(|(_, w)| w.buffer.0))
    });
    named.extend(read);
    named
}

/// `o` with each of its buffers `b` at the same byte of `to(b)`.
#[must_use]
pub fn origin(o: &DeclarationOriginWire, to: MovedTo<'_>) -> DeclarationOriginWire {
    let mut o = o.clone();
    o.places
        .iter_mut()
        .for_each(|p| p.buffer = BufferIxWire(to(BufferIx(p.buffer.0)).0));
    o
}

/// **`d` where unit `u` of plan `q` alone has `to(b)` in the place of each buffer `b`**: in its
/// launches, its views, its facts and what its binding reads. Its contract is a new one, after the
/// others.
#[must_use]
pub fn one_unit(d: &DeploymentData, (q, u): (usize, usize), to: MovedTo<'_>) -> DeploymentData {
    let mut d = d.clone();
    let new = ContractIx(d.contracts.len() as u64);
    let unit = &mut d.plans[q].units[u];
    let c = renamed(&d.contracts[unit.contract.0 as usize], to);
    unit.contract = new;
    binding(&mut unit.binding, &mut |s| words(s, to));
    d.contracts.push(c);
    d
}

/// `d` where the launches of unit `u` of plan `q` alone are handed `to(b)` for each buffer `b`, and
/// its contract says what it said. It is a new one, after the others.
#[must_use]
pub fn pointers(d: &DeploymentData, (q, u): (usize, usize), to: MovedTo<'_>) -> DeploymentData {
    let mut d = d.clone();
    let new = ContractIx(d.contracts.len() as u64);
    let mut c =
        d.contracts[std::mem::replace(&mut d.plans[q].units[u].contract, new).0 as usize].clone();
    for a in c
        .events
        .iter_mut()
        .flat_map(|e| &mut e.launches)
        .flat_map(|l| &mut l.args)
    {
        if let ArgData::Ptr { buffer, .. } = a {
            *buffer = to(*buffer);
        }
    }
    d.contracts.push(c);
    d
}

/// The bytes of buffer `b` of plan `q`, where no tile of it hangs on a parameter.
fn bytes(d: &DeploymentData, q: usize, b: BufferIx) -> Option<i64> {
    let f = &d.plans[q].frame;
    let of = f.buffers.get(b.0 as usize)?;
    let tiles = f.allocs[of.alloc as usize]
        .tiles
        .iter()
        .skip(of.first as usize)
        .take(of.count as usize);
    tiles
        .map(|t| (t.terms.is_empty() && t.stride_terms.is_empty()).then_some(t.constant))
        .sum()
}

/// **`d` with buffers `a` and `b` of plan `q` as large as the larger of the two**, in every plan
/// that has them so: the smaller one gets room at its end that nobody uses. `None`: one of them
/// hangs on a parameter.
#[must_use]
pub fn of_one_size(
    d: &DeploymentData,
    q: usize,
    a: BufferIx,
    b: BufferIx,
) -> Option<DeploymentData> {
    let (x, y) = (bytes(d, q, a)?, bytes(d, q, b)?);
    let mut new = d.clone();
    let (small, is, most) = if x < y { (a, x, y) } else { (b, y, x) };
    for (p, plan) in new.plans.iter_mut().enumerate() {
        if bytes(d, p, small) == Some(is) {
            let f = &mut plan.frame;
            let of = &f.buffers[small.0 as usize];
            f.allocs[of.alloc as usize].tiles[(of.first + of.count) as usize - 1].constant +=
                most - is;
        }
    }
    Some(new)
}

/// **`d` with `to(b)` in the place of each buffer `b` in every plan**: in every unit, and in what
/// holds before a step and after it. The buffers lie where they lay, so what was in one is in the
/// other now.
#[must_use]
pub fn every_unit(d: &DeploymentData, to: MovedTo<'_>) -> DeploymentData {
    let mut d = d.clone();
    let (at, sum) = (
        &mut |b: &mut BufferIx, _: &mut AffineData| *b = to(*b),
        &mut |s: &mut AffineData| words(s, to),
    );
    d.contracts.iter_mut().for_each(|c| places(c, at, sum));
    for p in &mut d.plans {
        p.units
            .iter_mut()
            .for_each(|u| binding(&mut u.binding, sum));
        p.entry
            .iter_mut()
            .chain(&mut p.exit)
            .for_each(|f| fact(f, at, sum));
    }
    d
}

/// The buffers that the launches of `c` are handed, argument by argument: `None` for a number.
#[must_use]
pub fn handed(c: &ContractData) -> Vec<Option<BufferIx>> {
    let args = c
        .events
        .iter()
        .flat_map(|e| &e.launches)
        .flat_map(|l| &l.args);
    args.map(|a| match a {
        ArgData::Ptr { buffer, .. } => Some(*buffer),
        _ => None,
    })
    .collect()
}
