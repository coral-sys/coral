//! The buffers that a contract, a fact or a plan names, and a plan's frame without some of them.
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::place::{put, PlaceError, Placed};
use std::collections::{BTreeMap, BTreeSet};

/// What is done to each buffer number.
type Each<'a> = &'a mut dyn FnMut(&mut BufferIxWire);

fn each_of_term(a: &mut AffineWire, f: Each<'_>) {
    a.words.iter_mut().for_each(|(_, w)| f(&mut w.buffer));
}

fn each_of_terms(all: &mut [AffineWire], f: Each<'_>) {
    all.iter_mut().for_each(|a| each_of_term(a, f));
}

fn each_of_pin(pin: &mut Option<PinWire>, f: Each<'_>) {
    if let Some(p) = pin {
        each_of_terms(&mut p.guards, f);
    }
}

/// Every buffer of a view: those of its cells, and those of the words that say where they lie.
pub(super) fn each_buffer_of_view(v: &mut ViewWire, f: Each<'_>) {
    each_of_terms(&mut v.guards, f);
    for c in v.cells.iter_mut().chain(&mut v.write_units) {
        f(&mut c.buffer);
        each_of_term(&mut c.offset, f);
    }
}

fn each_of_target(t: &mut TargetWire, f: Each<'_>) {
    each_of_term(&mut t.group, f);
    each_of_term(&mut t.index, f);
    each_of_term(&mut t.element, f);
    each_of_pin(&mut t.pin, f);
}

/// Every buffer of a fact.
pub(super) fn each_buffer_of_fact(a: &mut AssertWire, f: Each<'_>) {
    match a {
        AssertWire::Stores { view, target } => {
            each_buffer_of_view(view, f);
            each_of_target(target, f);
        }
        AssertWire::AllHold {
            guards, conclusion, ..
        } => {
            each_of_terms(guards, f);
            each_of_term(conclusion, f);
        }
        AssertWire::Distinct { guards, value, .. } => {
            each_of_terms(guards, f);
            each_of_term(value, f);
        }
        AssertWire::Apart { left, right } => {
            for side in [left, right] {
                each_of_terms(&mut side.guards, f);
                each_of_term(&mut side.value, f);
            }
        }
    }
}

/// Every buffer of a binding's names.
fn each_buffer_of_binding(b: &mut BindingWire, f: Each<'_>) {
    each_of_term(&mut b.item_group, f);
    each_of_term(&mut b.item_index, f);
    b.inputs
        .iter_mut()
        .chain(&mut b.outputs)
        .for_each(|t| each_of_target(t, f));
}

fn each_of_operand(o: &mut OperandWire, f: Each<'_>) {
    match o {
        OperandWire::Input(_) | OperandWire::Body(_) => {}
        OperandWire::Carry {
            init: _,
            body: _,
            cont,
        } => each_of_term(cont, f),
        OperandWire::Extended {
            init: _,
            body: _,
            count,
            own,
        } => {
            each_of_term(count, f);
            each_of_term(&mut own.last, f);
        }
    }
}

/// Every buffer of a contract, wherever it is named but in its launches.
fn each_buffer(k: &mut ContractWire, f: Each<'_>) {
    each_of_term(&mut k.items, f);
    for e in &mut k.events {
        e.reads
            .iter_mut()
            .chain(&mut e.writes)
            .for_each(|v| each_buffer_of_view(v, f));
        e.int_pre
            .iter_mut()
            .chain(&mut e.int_post)
            .for_each(|a| each_buffer_of_fact(a, f));
    }
    for p in &mut k.inputs {
        each_buffer_of_view(&mut p.view, f);
        each_of_term(&mut p.members, f);
        each_of_terms(&mut p.zero, f);
        each_of_pin(&mut p.pin, f);
    }
    for BodyNodeWire { op: _, args, len } in &mut k.body {
        args.iter_mut().for_each(|o| each_of_operand(o, f));
        each_of_term(len, f);
    }
    for o in &mut k.outputs {
        each_buffer_of_view(&mut o.view, f);
        each_of_operand(&mut o.source, f);
        each_of_terms(&mut o.live, f);
        each_of_pin(&mut o.pin, f);
    }
}

/// The buffers that a launch names: where its words lie, and with `pointers` where it points.
fn named_by(l: &LaunchWire, pointers: bool) -> BTreeSet<BufferIxWire> {
    let mut all = BTreeSet::new();
    let mut terms: Vec<AffineWire> = l.grid.iter().chain(&l.block).cloned().collect();
    for a in &l.args {
        match a {
            ArgWire::Ptr { buffer, offset } => {
                all.extend(pointers.then_some(*buffer));
                terms.push(offset.clone());
            }
            ArgWire::Scalar { value, .. } => terms.push(value.clone()),
            ArgWire::Null => {}
        }
    }
    each_of_terms(&mut terms, &mut |b| {
        all.insert(*b);
    });
    all
}

/// Every buffer that `k` and its binding `b` name.
pub(super) fn named(k: &ContractWire, b: &BindingWire) -> BTreeSet<BufferIxWire> {
    let launches = k.events.iter().flat_map(|e| &e.launches);
    let mut all: BTreeSet<_> = launches.flat_map(|l| named_by(l, true)).collect();
    each_buffer(&mut k.clone(), &mut |b| {
        all.insert(*b);
    });
    each_buffer_of_binding(&mut b.clone(), &mut |b| {
        all.insert(*b);
    });
    all
}

/// The buffers that a view's cells lie in.
pub(super) fn stored_in(v: &ViewWire) -> Vec<BufferIxWire> {
    let cells = v.cells.iter().chain(&v.write_units);
    let all: BTreeSet<_> = cells.map(|c| c.buffer).collect();
    all.into_iter().collect()
}

/// The buffers whose whole numbers `k` and its binding `b` read: every buffer that a term loads a
/// word of. What `k` leaves is not asked: it may speak of what `k` wrote.
pub(super) fn words_of(k: &ContractWire, b: &BindingWire) -> BTreeSet<BufferIxWire> {
    let mut k = k.clone();
    // Without its cells and pointers a contract names a buffer in words alone.
    let cells = |v: &mut ViewWire| {
        let own = std::mem::take(&mut v.cells).into_iter();
        let own = own.chain(std::mem::take(&mut v.write_units));
        v.guards.extend(own.map(|c| c.offset));
    };
    let mut all = BTreeSet::new();
    for e in &mut k.events {
        e.reads.iter_mut().chain(&mut e.writes).for_each(cells);
        e.int_post.clear();
        all.extend(e.launches.iter().flat_map(|l| named_by(l, false)));
    }
    k.inputs.iter_mut().for_each(|p| cells(&mut p.view));
    k.outputs.iter_mut().for_each(|o| cells(&mut o.view));
    each_buffer(&mut k, &mut |b| {
        all.insert(*b);
    });
    each_buffer_of_binding(&mut b.clone(), &mut |b| {
        all.insert(*b);
    });
    all
}

/// The storage of a plan's buffers: which of them have a byte in common.
pub(super) struct Lies<'a> {
    frame: &'a FrameWire,
    /// The allocations whose buffers share them, each at its own time.
    shared: BTreeSet<u64>,
}

impl<'a> Lies<'a> {
    pub(super) fn of(plan: &'a PlanWire, contracts: &[ContractWire]) -> Lies<'a> {
        Lies {
            frame: &plan.frame,
            shared: shared(plan, contracts),
        }
    }

    /// The two buffers have a tile in common. Two that share a storage at different times do not:
    /// each gets its own.
    pub(super) fn overlap(&self, a: BufferIxWire, b: BufferIxWire) -> bool {
        let of = |b: BufferIxWire| self.frame.buffers.get(b.0 as usize);
        match (of(a), of(b)) {
            (Some(x), Some(y)) if a != b => {
                let meet = x.first < y.first + y.count && y.first < x.first + x.count;
                x.alloc == y.alloc && meet && !self.shared.contains(&x.alloc)
            }
            _ => a == b,
        }
    }

    /// The most that `count` can be, if it is a parameter of the plan.
    pub(super) fn most(&self, count: &AffineWire) -> Option<i64> {
        match (&count.linear.terms[..], count.linear.constant) {
            ([(1, VarWire::Param(p))], 0) if count.words.is_empty() => {
                self.frame.params.get(p.0 as usize).map(|(_, most)| *most)
            }
            _ => None,
        }
    }

    /// One of `these` that lies where one of `those` does.
    pub(super) fn first_of(
        &self,
        these: &BTreeSet<BufferIxWire>,
        those: &BTreeSet<BufferIxWire>,
    ) -> Option<BufferIxWire> {
        let hit = |a: &&BufferIxWire| those.iter().any(|b| self.overlap(**a, *b));
        these.iter().find(hit).copied()
    }
}

/// Where the buffers of a plan go once some have left it.
pub(super) struct Storage {
    /// The new number of each buffer; `None` for one that left.
    pub(super) numbers: Vec<Option<BufferIxWire>>,
    /// Each buffer as the place of itself under its new number, for [`put`].
    places: Vec<Placed>,
    /// The allocations whose buffers shared them, each at its own time.
    shared: BTreeSet<u64>,
}

impl Storage {
    /// Every buffer where it is.
    pub(super) fn as_it_is(plan: &PlanWire) -> Storage {
        let all = 0..plan.frame.buffers.len() as u64;
        Storage::new(
            all.map(|b| Some(BufferIxWire(b))).collect(),
            BTreeSet::new(),
        )
    }

    /// The buffers of `plan` without those `gone`. Buffers that shared one storage, each while the
    /// others were not needed, get one each: a merged unit needs at once what its parts needed one
    /// after the other.
    pub(super) fn of(plan: &PlanWire, lies: Lies<'_>, gone: &BTreeSet<BufferIxWire>) -> Storage {
        let mut next = 0;
        let mut number = |b: u64| {
            (!gone.contains(&BufferIxWire(b))).then(|| {
                next += 1;
                BufferIxWire(next - 1)
            })
        };
        let numbers = (0..plan.frame.buffers.len() as u64).map(&mut number);
        Storage::new(numbers.collect(), lies.shared)
    }

    fn new(numbers: Vec<Option<BufferIxWire>>, shared: BTreeSet<u64>) -> Storage {
        let place =
            |(b, now): (u64, &Option<BufferIxWire>)| Placed::whole(now.unwrap_or(BufferIxWire(b)));
        Storage {
            places: (0..).zip(&numbers).map(place).collect(),
            numbers,
            shared,
        }
    }
}

impl Storage {
    /// The buffers of `plan` with those that stay under their new numbers and those that left
    /// behind them, and that frame: what the parts of a merged unit are written for.
    pub(super) fn before(&self, plan: &PlanWire) -> (Storage, FrameWire) {
        let stay = self.numbers.iter().flatten().count() as u64;
        let mut left = stay;
        let number = |now: &Option<BufferIxWire>| {
            now.unwrap_or_else(|| {
                left += 1;
                BufferIxWire(left - 1)
            })
        };
        let numbers: Vec<BufferIxWire> = self.numbers.iter().map(number).collect();
        let mut buffers: Vec<(BufferIxWire, BufferWire)> = numbers
            .iter()
            .copied()
            .zip(plan.frame.buffers.iter().cloned())
            .collect();
        buffers.sort_by_key(|(b, _)| *b);
        let frame = FrameWire {
            params: plan.frame.params.clone(),
            allocs: plan.frame.allocs.clone(),
            buffers: buffers.into_iter().map(|(_, b)| b).collect(),
        };
        let numbers = numbers.into_iter().map(Some).collect();
        let storage = Storage::new(numbers, BTreeSet::new());
        (storage, frame)
    }

    /// `b` with its new number. A buffer that left keeps its old one, and nothing that stays names
    /// it.
    pub(super) fn number(&self, b: &mut BufferIxWire) {
        if let Some(Some(now)) = self.numbers.get(b.0 as usize) {
            *b = *now;
        }
    }

    /// A contract and its binding with the new numbers.
    ///
    /// # Errors
    /// One of them names a buffer that the plan has not.
    pub(super) fn placed(
        &self,
        contract: ContractWire,
        binding: BindingWire,
    ) -> Result<(ContractWire, BindingWire), PlaceError> {
        put(contract, binding, &self.places)
    }
}

/// The allocations of `plan` with several buffers of which each holds nothing until a unit writes
/// it by its own name. A buffer that is a part of another one is not of this kind: the whole is
/// read, and its parts were written.
fn shared(plan: &PlanWire, contracts: &[ContractWire]) -> BTreeSet<u64> {
    let mut many: BTreeMap<u64, usize> = BTreeMap::new();
    for b in &plan.frame.buffers {
        *many.entry(b.alloc).or_insert(0) += 1;
    }
    let mut own: BTreeSet<u64> = many
        .into_iter()
        .filter(|(_, n)| *n > 1)
        .map(|(a, _)| a)
        .collect();
    let mut found = |b: &BufferIxWire| {
        if let Some(b) = plan.frame.buffers.get(b.0 as usize) {
            own.remove(&b.alloc);
        }
    };
    for fact in plan.entry.iter().chain(&plan.exit) {
        each_buffer_of_fact(&mut fact.clone(), &mut |b| found(b));
    }
    let mut written: BTreeSet<BufferIxWire> = BTreeSet::new();
    for unit in &plan.units {
        for e in &contracts[unit.contract.0 as usize].events {
            // What a kernel writes and reads itself is its own scratch.
            written.extend(e.writes.iter().flat_map(stored_in));
            for v in &e.reads {
                each_buffer_of_view(&mut v.clone(), &mut |b| {
                    if !written.contains(b) {
                        found(b);
                    }
                });
            }
        }
    }
    own
}

/// The frame of `plan` with its buffers in `storage`: an allocation that held only what left is
/// gone, and each buffer of a shared one has its own, behind all others.
pub(super) fn plan_frame(plan: &PlanWire, storage: &Storage) -> FrameWire {
    let old = &plan.frame;
    let stays: Vec<&BufferWire> = old
        .buffers
        .iter()
        .zip(&storage.numbers)
        .filter_map(|(b, n)| n.map(|_| b))
        .collect();
    let named: BTreeSet<u64> = stays.iter().map(|b| b.alloc).collect();
    let empty: BTreeSet<u64> = old.buffers.iter().map(|b| b.alloc).collect();
    let mut allocs = vec![];
    let mut now: BTreeMap<u64, u64> = BTreeMap::new();
    for (a, alloc) in (0..).zip(&old.allocs) {
        let left = empty.contains(&a) && !named.contains(&a);
        if !left && !storage.shared.contains(&a) {
            now.insert(a, allocs.len() as u64);
            allocs.push(alloc.clone());
        }
    }
    let place = |b: &BufferWire| match now.get(&b.alloc) {
        Some(alloc) => BufferWire {
            alloc: *alloc,
            ..b.clone()
        },
        None => {
            let of = &old.allocs[b.alloc as usize];
            let tiles = b.first as usize..(b.first + b.count) as usize;
            allocs.push(AllocWire {
                device: of.device,
                tiles: of.tiles[tiles].to_vec(),
            });
            BufferWire {
                alloc: allocs.len() as u64 - 1,
                first: 0,
                count: b.count,
            }
        }
    };
    let buffers = stays.into_iter().map(place).collect();
    FrameWire {
        params: old.params.clone(),
        allocs,
        buffers,
    }
}
