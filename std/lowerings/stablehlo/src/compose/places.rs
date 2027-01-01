//! Several arrays may lie in one buffer, each at a byte of its own that never changes: a step's
//! tables stand side by side in one block. Here what a contract says is written anew so that each
//! array is a buffer, counted from the array's own first byte. What reads the contract after that
//! knows no place, so none can come into the text.
use crate::builder::count;
use crate::layout::BufferArrays;
use coral_plan_schema::data::{
    AffineWire, AssertWire, BodyNodeWire, CellWire, ContractWire, EventWire, FamilyWire,
    LinearWire, OperandWire, OutputWire, PinWire, PortWire, VarWire, ViewWire, WordWire,
};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::program::{ProgramArrayWire, ProgramPlaceWire};
use std::collections::{BTreeMap, BTreeSet};

/// Where one array lies: its first byte, the first behind it, and its number in the list.
type Lies = (u64, u64, usize);

/// **What a contract says, without where its arrays lie**: in it a buffer is an array of the list,
/// by its number there, and every byte is counted from the array's own first one. It is no contract
/// of a plan: nobody can hold a launch to it, or take it for the one that was declared.
pub(super) struct Unplaced {
    /// How many items there are.
    pub items: AffineWire,
    /// What it reads.
    pub inputs: Vec<PortWire>,
    /// What it computes.
    pub body: Vec<BodyNodeWire>,
    /// What it stores.
    pub outputs: Vec<OutputWire>,
    /// What the launch says that it writes.
    pub writes: Vec<ViewWire>,
    /// The facts that the launch asks for.
    pub relies_on: Vec<AssertWire>,
    /// The facts that it leaves.
    pub leaves: Vec<AssertWire>,
    /// The buffers that are stores of kept values: the place in them hangs on a parameter, which
    /// has one value here.
    pub kept: BTreeSet<BufferIxWire>,
}

/// The place that `v` names with each parameter that has one value as that number; whether there
/// was one.
fn at_its_place(v: &mut ViewWire, params: &[(i64, i64)]) -> bool {
    let mut any = false;
    for cell in v.cells.iter_mut().chain(&mut v.write_units) {
        let terms = cell.offset.linear.terms.len();
        at_its_value(&mut cell.offset.linear, params);
        any |= cell.offset.linear.terms.len() < terms;
    }
    any
}

/// `l` with each parameter that has one value as that number.
fn at_its_value(l: &mut LinearWire, params: &[(i64, i64)]) {
    let mut constant = l.constant;
    l.terms.retain(|(n, v)| {
        let VarWire::Param(p) = v else { return true };
        let value = params.get(p.0 as usize).filter(|(lo, hi)| lo == hi);
        let more = value.and_then(|(only, _)| constant.checked_add(n.checked_mul(*only)?));
        constant = more.unwrap_or(constant);
        more.is_none()
    });
    l.constant = constant;
}

/// The arrays of a plan's buffers, by their places.
pub(super) struct Places<'a> {
    given: &'a BufferArrays,
    /// Those of each buffer, in the order of their bytes.
    in_buffer: BTreeMap<BufferIxWire, Vec<Lies>>,
    /// The buffers in which two arrays share a byte.
    shared: BTreeSet<BufferIxWire>,
}

impl<'a> Places<'a> {
    pub(super) fn of(given: &'a BufferArrays) -> Self {
        let mut in_buffer: BTreeMap<BufferIxWire, Vec<Lies>> = BTreeMap::new();
        for (at, a) in given.arrays.iter().enumerate() {
            let bytes = count(&a.array.shape)
                .and_then(|n| n.checked_mul(a.array.element.bytes()))
                .unwrap_or(u64::MAX);
            let end = a.offset.saturating_add(bytes);
            let of = in_buffer.entry(a.buffer).or_default();
            of.push((a.offset, end, at));
        }
        let mut shared = BTreeSet::new();
        for (buffer, of) in &mut in_buffer {
            of.sort_unstable();
            if of.windows(2).any(|w| w[0].1 > w[1].0) {
                shared.insert(*buffer);
            }
        }
        Places {
            given,
            in_buffer,
            shared,
        }
    }

    /// The array that a buffer of [`Unplaced`] is; `None` where the list has none, or two in one
    /// place.
    pub(super) fn array(&self, buffer: BufferIxWire) -> Option<&'a ProgramArrayWire> {
        let one = self.given.arrays.get(buffer.0 as usize)?;
        (!self.shared.contains(&one.buffer)).then_some(&one.array)
    }

    /// The arrays of a pool that is dealt to the chips, by their numbers in [`Unplaced`], if
    /// `buffer` is the first of them: arrays of one type that fill their buffer end to end, the
    /// `k`-th on chip `k` alone. A contract speaks of the pool as one, from its first byte on, so
    /// in [`Unplaced`] it is that first array.
    pub(super) fn dealt(&self, buffer: BufferIxWire) -> Option<Vec<BufferIxWire>> {
        let first = self.given.arrays.get(buffer.0 as usize)?;
        let of = self.in_buffer.get(&first.buffer)?;
        let begins = of
            .first()
            .is_some_and(|l| (l.0, l.2 as u64) == (0, buffer.0));
        let filled = of.windows(2).all(|w| w[0].1 == w[1].0);
        let alike = (0u32..).zip(of).all(|(k, l)| {
            let a = &self.given.arrays[l.2].array;
            let same = (a.element, &a.shape) == (first.array.element, &first.array.shape);
            same && a.place == ProgramPlaceWire::OnChip(k)
        });
        let own = |l: &Lies| BufferIxWire(l.2 as u64);
        (of.len() > 1 && begins && filled && alike).then(|| of.iter().map(own).collect())
    }

    /// The plan's number of a buffer of [`Unplaced`].
    pub(super) fn in_plan(&self, buffer: BufferIxWire) -> u64 {
        let all = self.given.arrays.len() as u64;
        match self.given.arrays.get(buffer.0 as usize) {
            Some(one) => one.buffer.0,
            None => buffer.0.saturating_sub(all),
        }
    }

    /// The number of a buffer in which the list has no array: behind all of those.
    fn without(&self, buffer: BufferIxWire) -> BufferIxWire {
        BufferIxWire(buffer.0.saturating_add(self.given.arrays.len() as u64))
    }

    /// The array that byte `at` of a buffer is in, and its first byte.
    fn around(&self, buffer: BufferIxWire, at: Option<i64>) -> Option<(BufferIxWire, i64)> {
        let at = u64::try_from(at?).ok()?;
        let of = self.in_buffer.get(&buffer)?;
        let behind = of.partition_point(|l| l.0 <= at);
        let (first, end, own) = *of.get(behind.checked_sub(1)?)?;
        (at < end).then_some((BufferIxWire(own as u64), i64::try_from(first).ok()?))
    }

    /// A pointer to byte `at`: the array that begins there, or a buffer in which the list has none.
    /// `None`: it points into an array.
    pub(super) fn pointer(&self, buffer: BufferIxWire, at: i64) -> Option<BufferIxWire> {
        if !self.in_buffer.contains_key(&buffer) {
            return Some(self.without(buffer));
        }
        let (own, first) = self.around(buffer, Some(at))?;
        (first == at).then_some(own)
    }

    /// What `c`, whose one event is `event`, says of its arrays, each as a buffer. `params`: the
    /// ranges of the plan's parameters. Where a store's place hangs on one that has a single value,
    /// it is that number: a program is not given it.
    pub(super) fn said(
        &self,
        c: &ContractWire,
        event: &EventWire,
        params: &[(i64, i64)],
    ) -> Unplaced {
        let mut said = Unplaced {
            items: c.items.clone(),
            inputs: c.inputs.clone(),
            body: c.body.iter().map(|n| self.node(n)).collect(),
            outputs: c.outputs.clone(),
            writes: event.writes.clone(),
            relies_on: event.int_pre.clone(),
            leaves: event.int_post.clone(),
            kept: BTreeSet::new(),
        };
        let mut kept = vec![];
        for v in &mut said.writes {
            at_its_place(v, params);
        }
        for (at, o) in said.outputs.iter_mut().enumerate() {
            if at_its_place(&mut o.view, params) {
                kept.push(at);
            }
        }
        self.sum(&mut said.items);
        said.writes.iter_mut().for_each(|v| self.view(v));
        for fact in said.relies_on.iter_mut().chain(&mut said.leaves) {
            self.fact(fact);
        }
        for port in &mut said.inputs {
            self.view(&mut port.view);
            self.sum(&mut port.members);
            self.sums(&mut port.zero);
            self.pin(&mut port.pin);
        }
        for o in &mut said.outputs {
            self.view(&mut o.view);
            self.operand(&mut o.source);
            self.sums(&mut o.live);
            self.pin(&mut o.pin);
        }
        let own = kept.iter().flat_map(|at| &said.outputs[*at].view.cells);
        said.kept = own.map(|c| c.buffer).collect();
        said
    }

    fn node(&self, n: &BodyNodeWire) -> BodyNodeWire {
        let mut len = n.len.clone();
        self.sum(&mut len);
        let own = |a: &OperandWire| {
            let mut a = a.clone();
            self.operand(&mut a);
            a
        };
        BodyNodeWire {
            op: n.op,
            args: n.args.iter().map(own).collect(),
            len,
        }
    }

    fn word(&self, w: &mut WordWire) {
        let width = w.kind.width() as i64;
        let at = w.index.constant.checked_mul(width);
        match self.around(w.buffer, at) {
            Some((own, first)) if first % width == 0 => {
                w.buffer = own;
                w.index.constant -= first / width;
            }
            _ => w.buffer = self.without(w.buffer),
        }
    }

    fn sum(&self, a: &mut AffineWire) {
        a.words.iter_mut().for_each(|w| self.word(&mut w.1));
    }

    fn sums(&self, all: &mut [AffineWire]) {
        all.iter_mut().for_each(|a| self.sum(a));
    }

    fn cell(&self, c: &mut CellWire) {
        self.sum(&mut c.offset);
        match self.around(c.buffer, Some(c.offset.linear.constant)) {
            Some((own, first)) => {
                c.buffer = own;
                c.offset.linear.constant -= first;
            }
            None => c.buffer = self.without(c.buffer),
        }
    }

    fn view(&self, v: &mut ViewWire) {
        self.sums(&mut v.guards);
        v.cells.iter_mut().for_each(|c| self.cell(c));
        v.write_units.iter_mut().for_each(|c| self.cell(c));
    }

    fn pin(&self, p: &mut Option<PinWire>) {
        if let Some(p) = p {
            self.sums(&mut p.guards);
        }
    }

    fn operand(&self, o: &mut OperandWire) {
        match o {
            OperandWire::Input(_) | OperandWire::Body(_) => {}
            OperandWire::Carry {
                init: _,
                body: _,
                cont,
            } => self.sum(cont),
            OperandWire::Extended {
                init: _,
                body: _,
                count,
                own,
            } => {
                self.sum(count);
                self.sum(&mut own.last);
            }
        }
    }

    fn family(&self, f: &mut FamilyWire) {
        self.sums(&mut f.guards);
        self.sum(&mut f.value);
    }

    fn fact(&self, f: &mut AssertWire) {
        match f {
            AssertWire::Stores { view, target } => {
                self.view(view);
                self.sum(&mut target.group);
                self.sum(&mut target.index);
                self.sum(&mut target.element);
                self.pin(&mut target.pin);
            }
            AssertWire::AllHold {
                guards, conclusion, ..
            } => {
                self.sums(guards);
                self.sum(conclusion);
            }
            AssertWire::Distinct { guards, value, .. } => {
                self.sums(guards);
                self.sum(value);
            }
            AssertWire::Apart { left, right } => {
                self.family(left);
                self.family(right);
            }
        }
    }
}
