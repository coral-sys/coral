//! **The rows of a unit that joins several operators**, such as a sum and the norm of it, or the
//! norms, the turn and the gate of a head.
//!
//! Each operator's own rows (`super::find_source`) say what it has to read. [`cases`] brings them
//! back to the ports that the unit really has: through a slice to its columns, through a sum to one
//! addend with zeros beside it, through an open gate to the value. Through a norm or a turn the
//! numbers keep their proportions or their size, no more. Where a lookup stands in front, the
//! numbers are written into its table for a set of their own. What cannot be reached is named.
//!
//! So a row's name promises nothing here. Which mistake of which operator the unit's outputs show
//! is worked out from the numbers that the ports really hold ([`crate::fused`]): a wrong result of
//! one operator goes through the others to the outputs, and the judge refuses it there or not.
use super::{plain, size, StepCoverage, PortNumbers, Ports, InputCase, Set, Unit};
use crate::judge::ops::relation;
use crate::judge::stored::Elem;
use crate::fused::UnitStep;
use crate::oracle::family::FamilyOp;
use crate::oracle::picture::swapped_from;
use crate::oracle::{Op, OpArg};

/// A gate this far open is 1 in every format.
const OPEN: f64 = 40.0;

/// A unit's body: its operators in order, the elements of each port at the first live item, and
/// what the unit says of its ports.
struct Body<'a> {
    steps: &'a [UnitStep],
    ports: &'a [usize],
    unit: &'a dyn Unit,
}

/// **The rows of a unit**, and what they leave out, in words.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct JoinedCases {
    /// The rows.
    pub sets: Vec<Set>,
    /// Rows that do not reach the unit's ports, and ports that keep what the step left there.
    pub left_out: Vec<String>,
}

/// The unit as one of its operators sees it.
struct Seen<'a> {
    unit: &'a dyn Unit,
    args: &'a [OpArg],
}

impl Unit for Seen<'_> {
    fn weight(&self, port: usize, from: usize, count: usize) -> Option<Vec<f64>> {
        match self.args.get(port) {
            Some(OpArg::Input(i)) => self.unit.weight(*i, from, count),
            _ => None,
        }
    }

    fn largest(&self, port: usize) -> Option<u64> {
        match self.args.get(port) {
            Some(OpArg::Input(i)) => self.unit.largest(*i),
            _ => None,
        }
    }

    fn absent(&self, port: usize) -> bool {
        matches!(self.args.get(port), Some(OpArg::Input(i)) if self.unit.absent(*i))
    }

    fn keeps(&self, port: usize) -> bool {
        matches!(self.args.get(port), Some(OpArg::Input(i)) if self.unit.keeps(*i))
    }

    fn items(&self) -> usize {
        self.unit.items()
    }

    fn members(&self, port: usize, item: usize) -> usize {
        match self.args.get(port) {
            Some(OpArg::Input(i)) => self.unit.members(*i, item),
            _ => 1,
        }
    }

    fn request(&self, item: usize) -> usize {
        self.unit.request(item)
    }

    fn window_end_gap(&self, port: usize, item: usize, next: usize) -> usize {
        match self.args.get(port) {
            Some(OpArg::Input(i)) => self.unit.window_end_gap(*i, item, next),
            _ => 1,
        }
    }

    fn group(&self, port: usize) -> Option<usize> {
        match self.args.get(port) {
            Some(OpArg::Input(i)) => self.unit.group(*i),
            _ => None,
        }
    }
}

/// What one port of the unit holds so far.
#[derive(Clone, Debug)]
enum Slot {
    /// Nothing yet.
    Free,
    /// Some of its elements.
    Part(Vec<Option<f64>>),
    /// All of it, and no numbers: patterns, or no state.
    Whole(PortNumbers),
}

/// Whether numbers may be left out where others stand already.
#[derive(Clone, Copy, PartialEq)]
enum Taken {
    /// No: then the row waits for another launch row.
    Refused,
    /// Only where the same number stands there, for all that stands is of this row itself: two of
    /// its operands may read it, as the two halves of a row do the gates that made both. A number
    /// that another operator's row put there is not shared, though it be the same: the rows of two
    /// operators in one hide what each would show alone.
    Own,
    /// Yes: these are there to fill up.
    Kept,
}

/// How numbers reached a port.
#[derive(Clone, Copy, PartialEq)]
enum Reach {
    /// The operator reads them as they are.
    Exact,
    /// It reads them in another size, or turned.
    Alike,
}

/// Why numbers do not reach a port.
#[derive(Clone, Debug, PartialEq)]
enum Miss {
    /// Others stand there.
    Taken(usize),
    /// No numbers in front of the unit are known that would give them.
    Unknown(String),
}

impl From<String> for Miss {
    fn from(why: String) -> Miss {
        Miss::Unknown(why)
    }
}

/// **Of each step the first one that is the same**: the same operator over the same operands, or
/// over steps that are the same. A kernel that works on a row in four parts turns each by the same
/// row of one table, so its unit has that lookup four times.
fn firsts(steps: &[UnitStep]) -> Vec<usize> {
    let mut first: Vec<usize> = Vec::with_capacity(steps.len());
    for (s, step) in steps.iter().enumerate() {
        let of = |arg: &OpArg| match arg {
            OpArg::Body(j) => OpArg::Body(first.get(*j).copied().unwrap_or(*j)),
            other => *other,
        };
        let args: Vec<OpArg> = step.args.iter().map(of).collect();
        let same = |j: &usize| {
            let x = &steps[*j];
            first[*j] == *j
                && x.id == step.id
                && x.words == step.words
                && x.args.iter().map(of).eq(args.iter().copied())
        };
        let own = (0..s).find(same).unwrap_or(s);
        first.push(own);
    }
    first
}

/// Why no row sets port `i` ([`Unit::keeps`]).
fn kept(i: usize) -> String {
    format!("port {i} keeps its number, by which a kernel finds its cells")
}

/// Elements of an operand; `None` for one that nothing is said of.
type Wanted = Vec<Option<f64>>;

impl Body<'_> {
    /// Whether some live item has a place of `n` elements at port `i`. A port that is a list of
    /// members, as a request's window, has at each item as many as that item has members; every
    /// other port is as long at all items as at the first.
    fn has_place(&self, i: usize, n: usize) -> bool {
        let (first, members) = (self.ports[i], |item| self.unit.members(i, item));
        let of = members(0);
        let elsewhere = || (1..self.unit.items()).any(|item| members(item) * (first / of) == n);
        first == n || n > 0 && of > 0 && first.is_multiple_of(of) && elsewhere()
    }

    /// Puts `x` where `arg` comes from.
    fn place(
        &self,
        slots: &mut [Slot],
        arg: OpArg,
        x: &Wanted,
        taken: Taken,
    ) -> Result<Reach, Miss> {
        match arg {
            OpArg::Body(j) => self.back(slots, j, x, taken),
            OpArg::Input(i) => {
                let n = *self.ports.get(i).ok_or_else(|| format!("no port {i}"))?;
                if self.unit.keeps(i) {
                    return Err(Miss::Unknown(kept(i)));
                }
                if !self.has_place(i, x.len()) {
                    return Err(Miss::Unknown(format!(
                        "port {i} has {n} elements, the row gives {}",
                        x.len()
                    )));
                }
                if matches!(slots[i], Slot::Free) {
                    slots[i] = Slot::Part(vec![None; x.len()]);
                }
                let Slot::Part(held) = &mut slots[i] else {
                    return if taken == Taken::Kept {
                        Ok(Reach::Exact)
                    } else {
                        Err(Miss::Taken(i))
                    };
                };
                // Two rows for items of other lengths are no row of one item.
                if held.len() != x.len() {
                    let why = format!(
                        "port {i} holds a row of {} elements, this one gives {}",
                        held.len(),
                        x.len()
                    );
                    return Err(Miss::Unknown(why));
                }
                for (at, x) in held.iter_mut().zip(x).filter(|(_, x)| x.is_some()) {
                    match at {
                        None => *at = *x,
                        Some(_) if taken == Taken::Kept || taken == Taken::Own && *at == *x => {}
                        Some(_) => return Err(Miss::Taken(i)),
                    }
                }
                Ok(Reach::Exact)
            }
        }
    }

    /// The numbers of `arg` where a weight alone gives them, as a bias that is added to each row;
    /// `None` for any other.
    fn known(&self, arg: OpArg) -> Option<Vec<f64>> {
        match arg {
            OpArg::Input(i) => self.unit.weight(i, 0, *self.ports.get(i)?),
            OpArg::Body(j) => {
                let step = self.steps.get(j).filter(|s| s.id == "coral/repeat-slice")?;
                let [_, start, length, times] = [0, 1, 2, 3].map(|at| size(&step.words, at).ok());
                let whole = self.known(step.args[0])?;
                Some(whole.get(start?..start? + length?)?.repeat(times?))
            }
        }
    }

    /// Puts numbers in front of operator `j` so that its result is `x`.
    fn back(&self, slots: &mut [Slot], j: usize, x: &Wanted, taken: Taken) -> Result<Reach, Miss> {
        let step = self
            .steps
            .get(j)
            .ok_or_else(|| format!("no operator {j}"))?;
        let word = |at| size(&step.words, at);
        let all = |of: f64| x.iter().map(|x| x.map(|_| of)).collect::<Wanted>();
        let unknown = |id: &str| {
            Miss::Unknown(format!(
                "nothing is known that makes a given result of {id}"
            ))
        };
        match step.id.as_str() {
            "coral/slice" => {
                let (rows, columns, first, count) = (word(0)?, word(1)?, word(2)?, word(3)?);
                let mut wide = vec![None; rows * columns];
                for (r, row) in x.chunks(count).enumerate() {
                    wide[r * columns + first..][..count].copy_from_slice(row);
                }
                self.place(slots, step.args[0], &wide, taken)
            }
            "coral/concat" => {
                let widths = (1..step.words.len())
                    .map(word)
                    .collect::<Result<Vec<_>, _>>()?;
                let (row, mut from, mut reach) = (widths.iter().sum(), 0, Reach::Exact);
                for (arg, width) in step.args.iter().zip(widths) {
                    let part = x
                        .chunks(row)
                        .flat_map(|r| r[from..from + width].to_vec())
                        .collect();
                    if self.place(slots, *arg, &part, taken)? == Reach::Alike {
                        reach = Reach::Alike;
                    }
                    from += width;
                }
                Ok(reach)
            }
            // One addend is the result, the others are zeros. The addend that is reached as it is
            // goes before one that is not. What a weight adds is taken off that addend, which its
            // port then holds rounded.
            "coral/add" => {
                let known: Vec<_> = step.args.iter().map(|arg| self.known(*arg)).collect();
                let free = known.iter().any(Option::is_none);
                let mut left = x.clone();
                for of in known
                    .iter()
                    .flatten()
                    .filter(|of| free && of.len() == x.len())
                {
                    left.iter_mut()
                        .zip(of)
                        .for_each(|(x, of)| *x = x.map(|x| x - of));
                }
                let with = |of: usize, slots: &mut [Slot]| {
                    let zeros = all(0.0);
                    let mut reach = Reach::Exact;
                    if free && known[of].is_some() {
                        return Err(Miss::Unknown("a weight stands there".into()));
                    }
                    for (k, arg) in step
                        .args
                        .iter()
                        .enumerate()
                        .filter(|(k, _)| !free || known[*k].is_none())
                    {
                        let got =
                            self.place(slots, *arg, if k == of { &left } else { &zeros }, taken)?;
                        reach = if k == of { got } else { reach };
                    }
                    Ok::<Reach, Miss>(if left == *x { reach } else { Reach::Alike })
                };
                let tried: Vec<_> = (0..step.args.len())
                    .map(|of| with(of, &mut slots.to_vec()))
                    .collect();
                let of = tried
                    .iter()
                    .position(|t| *t == Ok(Reach::Exact))
                    .or(tried.iter().position(Result::is_ok));
                with(of.unwrap_or(0), slots)
            }
            // Every row of a group is its mean.
            "coral/mean-rows" => {
                let (count, width) = (word(1)?, word(2)?);
                let rows = x
                    .chunks(width)
                    .flat_map(|row| std::iter::repeat_n(row, count))
                    .flatten()
                    .copied()
                    .collect();
                self.place(slots, step.args[0], &rows, taken)
            }
            "coral/swap-axes" => {
                let words = [word(0)?, word(1)?, word(2)?, word(3)?];
                let mut before = vec![None; x.len()];
                x.iter()
                    .enumerate()
                    .for_each(|(at, x)| before[swapped_from(words, at)] = *x);
                self.place(slots, step.args[0], &before, taken)
            }
            // A run that is wanted alike each time. A port that holds a weight keeps it, and what
            // is wanted there is not what comes.
            "coral/repeat-slice" => {
                let (width, start, length) = (word(0)?, word(1)?, word(2)?);
                if x.chunks(length).any(|run| run != &x[..length]) {
                    return Err(Miss::Unknown(
                        "a run that is taken several times cannot be another one each time".into(),
                    ));
                }
                let mut whole = vec![None; width];
                whole[start..start + length].copy_from_slice(&x[..length]);
                self.place(slots, step.args[0], &whole, taken)
                    .map(|_| Reach::Alike)
            }
            "coral/scale" => {
                let by = word(2)? as f64 / word(1)? as f64;
                let x = x.iter().map(|x| x.map(|x| x * by)).collect();
                self.place(slots, step.args[0], &x, taken)
            }
            "coral/gated-sigmoid" => {
                let gates = vec![Some(OPEN); word(0)?];
                self.place(slots, step.args[0], &gates, taken)?;
                self.place(slots, step.args[1], x, taken)
            }
            "coral/rms-norm"
            | "coral/rms-norm-plus-one"
            | "coral/rotate"
            | "coral/rotate-pairs"
            | "coral/layer-norm" => self
                .place(slots, step.args[0], x, taken)
                .map(|_| Reach::Alike),
            id => match Op::from_attributes(id, &step.words) {
                Ok((Op::Family(of), _)) => {
                    for (i, x) in of.in_front(x).ok_or_else(|| unknown(id))? {
                        let arg = step.args.get(i).ok_or_else(|| unknown(id))?;
                        self.place(slots, *arg, &x, taken)?;
                    }
                    Ok(Reach::Alike)
                }
                _ => Err(unknown(id)),
            },
        }
    }

    /// Puts one item of operator `s`'s row into the ports. An operand that nothing can give stays
    /// what the unit makes of it, as the angles of a turn whose position is the port, if another
    /// operand arrives; and so does a port that keeps its number ([`Unit::keeps`]).
    fn put(
        &self,
        slots: &mut [Slot],
        s: usize,
        ports: &[PortNumbers],
        taken: Taken,
    ) -> Result<Reach, Miss> {
        let (mut reach, mut arrived, mut missed) = (Reach::Exact, false, None);
        let stays = |arg: &OpArg| match arg {
            OpArg::Body(_) => true,
            OpArg::Input(i) => self.unit.keeps(*i),
        };
        for (arg, numbers) in self.steps[s].args.iter().zip(ports) {
            match (numbers, arg) {
                (PortNumbers::Held, _) => {}
                (PortNumbers::Of(x), _) => {
                    let mut tried = slots.to_vec();
                    match self.place(
                        &mut tried,
                        *arg,
                        &x.iter().map(|x| Some(*x)).collect(),
                        taken,
                    ) {
                        Ok(how) => {
                            slots.clone_from_slice(&tried);
                            arrived = true;
                            reach = if how == Reach::Alike { how } else { reach };
                        }
                        Err(Miss::Unknown(why)) if stays(arg) => missed = missed.or(Some(why)),
                        Err(miss) => return Err(miss),
                    }
                }
                (_, OpArg::Input(i)) if self.unit.keeps(*i) => missed = missed.or(Some(kept(*i))),
                (_, OpArg::Input(i)) => match slots[*i] {
                    Slot::Free => {
                        slots[*i] = Slot::Whole(numbers.clone());
                        arrived = true;
                    }
                    _ if taken == Taken::Kept => {}
                    _ => return Err(Miss::Taken(*i)),
                },
                (_, OpArg::Body(j)) => {
                    missed = missed.or(Some(format!("operator {j} of the unit computes it")))
                }
            }
        }
        match missed {
            Some(why) if !arrived => Err(Miss::Unknown(why)),
            Some(_) => Ok(Reach::Alike),
            None => Ok(reach),
        }
    }

    /// Whether no numbers are asked of a weight: those would not be written ([`Body::ports`]), and
    /// the row is not there whole.
    fn leaves_the_weights(&self, slots: &[Slot]) -> bool {
        slots
            .iter()
            .enumerate()
            .all(|(i, slot)| matches!(slot, Slot::Free) || self.unit.weight(i, 0, 1).is_none())
    }

    /// The steps through which the numbers of `items`, a row of step `s`, come to it, those that
    /// only move numbers.
    fn through(&self, s: usize, items: &[Ports]) -> Vec<usize> {
        let given = |k: usize| {
            items
                .iter()
                .any(|ports| matches!(ports.get(k), Some(PortNumbers::Of(_))))
        };
        let mut next: Vec<OpArg> = (self.steps[s].args.iter().enumerate())
            .filter(|x| given(x.0))
            .map(|x| *x.1)
            .collect();
        let mut all = Vec::new();
        while let Some(arg) = next.pop() {
            if let OpArg::Body(j) = arg {
                if moves(&self.steps[j]) && !all.contains(&j) {
                    all.push(j);
                    next.extend(&self.steps[j].args);
                }
            }
        }
        all.sort_unstable();
        all
    }

    /// The ports as they stand, those that nothing was said of as the step left them.
    fn ports(&self, slots: Vec<Slot>, row: usize) -> Vec<PortNumbers> {
        let port = |(i, slot): (usize, Slot)| match slot {
            _ if self.unit.weight(i, 0, 1).is_some() => PortNumbers::Held,
            Slot::Free => PortNumbers::Held,
            Slot::Whole(numbers) => numbers,
            Slot::Part(x) => {
                let rest = plain(row, i, x.len());
                PortNumbers::Of(
                    x.into_iter()
                        .zip(rest)
                        .map(|(x, rest)| x.unwrap_or(rest))
                        .collect(),
                )
            }
        };
        slots.into_iter().enumerate().map(port).collect()
    }
}

/// A row of an operator that waits for its place in a launch.
type Waiting = (usize, InputCase);

/// **The rows of a unit** with the operators `steps` and `ports`, the elements of each port at the
/// first live item; a window has its own length at each of the others. Operators whose numbers do
/// not meet share a row, so that a launch takes few.
///
/// Who runs them has to name each row that its step does not take: a row of several items is a run
/// that goes on from one to the next, longer than some steps are, and not every kernel carries a
/// state there.
///
/// # Errors
/// A body with an operator that has no inputs, or whose words are not its own; and one that no row
/// reaches: over no row every kernel would be right.
pub fn cases(steps: &[UnitStep], ports: &[usize], unit: &dyn Unit) -> Result<JoinedCases, String> {
    let mut joined = those_that_reach(steps, ports, unit)?;
    // A set without a row asks nothing.
    joined.sets.retain(|set| !set.cases.is_empty());
    leave_unread(&mut joined.sets, steps, ports.len());
    if joined.sets.is_empty() {
        return Err(format!(
            "no row reaches the unit: {}",
            joined.left_out.join("; ")
        ));
    }
    Ok(joined)
}

/// **A number that no step of the unit reads stays as it stands** ([`PortNumbers::Read`]). Written
/// with the others it would stand in the place of the numbers of another item's row, which reads
/// it: then no row of small numbers is one.
fn leave_unread(sets: &mut [Set], steps: &[UnitStep], ports: usize) {
    let ops: Vec<Option<Op>> = steps
        .iter()
        .map(|step| {
            Op::from_attributes(&step.id, &step.words)
                .ok()
                .map(|of| of.0)
        })
        .collect();
    // By port each step that reads it, and as which operand.
    let readers = |port: usize| -> Vec<(&Option<Op>, usize)> {
        let of = |(step, op)| {
            let args = |step: &UnitStep| step.args.clone().into_iter().enumerate();
            args(step)
                .filter(move |x| x.1 == OpArg::Input(port))
                .map(move |x| (op, x.0))
        };
        steps.iter().zip(&ops).flat_map(of).collect()
    };
    let readers: Vec<_> = (0..ports).map(readers).collect();
    let read = |port: usize, n: usize| {
        let of = |(op, i): &(&Option<Op>, usize)| match op {
            Some(Op::Family(of)) => of.reads(*i, n),
            _ => None,
        };
        let all: Vec<Vec<bool>> = readers[port].iter().map(of).collect::<Option<_>>()?;
        let some = (0..n)
            .map(|i| all.iter().any(|read| read[i]))
            .collect::<Vec<_>>();
        (some.contains(&true) && some.contains(&false)).then_some(some)
    };
    let items = sets
        .iter_mut()
        .flat_map(|set| &mut set.cases)
        .flat_map(|case| &mut case.items);
    for (port, x) in items.flat_map(|item| item.iter_mut().enumerate()) {
        let PortNumbers::Of(numbers) = x else {
            continue;
        };
        if let Some(read) = read(port, numbers.len()) {
            let own = numbers.iter().zip(read).map(|(x, read)| read.then_some(*x));
            *x = PortNumbers::Read(own.collect());
        }
    }
}

fn those_that_reach(
    steps: &[UnitStep],
    ports: &[usize],
    unit: &dyn Unit,
) -> Result<JoinedCases, String> {
    if let [step] = steps {
        // Two operands at one port have one row's numbers for both: that is told below, and so is a
        // port that the unit does not have.
        let own = |args: &Vec<usize>| {
            (0..args.len()).all(|k| args[k] < ports.len() && !args[..k].contains(&args[k]))
        };
        if let Some(args) = step
            .args
            .iter()
            .map(|a| input(*a))
            .collect::<Option<Vec<_>>>()
            .filter(own)
        {
            return alone(step, &args, ports.len(), unit);
        }
    }
    if steps.is_empty() {
        return moved(ports, unit);
    }
    let halves = || super::experts::halves::cases(steps, ports.len(), unit);
    let open = || super::experts::open::cases(steps, ports.len(), unit);
    if let Some(joined) = super::experts::cases(steps, ports.len(), unit)
        .or_else(halves)
        .or_else(open)
    {
        return joined;
    }
    let body = &Body { steps, ports, unit };
    let mut left_out = Vec::new();
    let patterns = body.steps.iter().all(moves);
    let (mut own, mut written) = (Vec::new(), Vec::new());
    let first = firsts(body.steps);
    for (s, step) in body.steps.iter().enumerate() {
        // The rows of the first are its own too. Made for each, two of them never stand in one row,
        // and a table of positions has half a million: every one would be held against every other.
        if first[s] != s {
            continue;
        }
        let source = super::find_source(&step.id)?;
        let made = match source.sets(
            &step.words,
            &Seen {
                unit,
                args: &step.args,
            },
        ) {
            Ok(made) => made,
            // Its rows would be patterns, wherever it reads.
            Err(_) if !patterns && step.id == "coral/swap-axes" => {
                left_out.push(format!(
                    "{s} {}: rows of patterns, in a unit that computes",
                    step.id
                ));
                continue;
            }
            Err(why) => {
                left_out.push(format!("{s} {}: {why}", step.id));
                continue;
            }
        };
        for set in made {
            let bits = set
                .cases
                .iter()
                .flat_map(|r| &r.items)
                .flatten()
                .chain(set.put.iter().map(|(_, x)| x));
            if !patterns && bits.clone().any(|x| matches!(x, PortNumbers::Bits(_))) {
                left_out.push(format!(
                    "{s} {}: rows of patterns, in a unit that computes",
                    step.id
                ));
                break;
            }
            match set
                .put
                .iter()
                .map(|(p, x)| input(step.args[*p]).map(|i| (i, x.clone())))
                .collect::<Option<Vec<_>>>()
            {
                Some(put) if put.is_empty() => own.extend(set.cases.into_iter().map(|r| (s, r))),
                Some(put) => written.push((s, put, set.cases)),
                None => left_out.push(format!(
                    "{s} {}: a set whose port another operator writes",
                    step.id
                )),
            }
        }
    }
    // Four an operator, so that rows side by side do not have the same numbers.
    let some = |s: usize| {
        own.iter()
            .filter(move |(of, r)| *of == s && r.items.len() == 1)
            .take(4)
            .cloned()
    };
    let fill: Vec<Waiting> = (0..steps.len()).flat_map(some).collect();
    // What is written for a set is there for its rows alone, and the ports that these say nothing
    // of have numbers of the others: a step leaves any bits there, those of no number too.
    let mut sets = Vec::new();
    for (s, put, cases) in written {
        let (rows, missed) = share(body, cases.into_iter().map(|r| (s, r)).collect(), &fill);
        left_out.extend(told(steps, missed));
        sets.push(Set {
            put,
            cases: rows,
            ..Set::default()
        });
    }
    let (mut rows, missed) = share(body, own, &[]);
    sets.extend(behind_lookups(body, (missed, fill), &mut left_out));
    rows.extend(super::norm_of_sums::cases(
        steps,
        ports.len(),
        unit,
        &mut left_out,
    ));
    // Of a unit that the made steps' own rows cannot ask: these are whole rows of it already.
    super::after_conv::add(&mut rows, steps, ports.len(), unit);
    if !rows.is_empty() {
        sets.insert(0, Set::of(rows));
    }
    left_out.sort_unstable();
    left_out.dedup();
    Ok(JoinedCases { sets, left_out })
}

/// The rows of a unit without an operator: every pattern at each port that a row may set. A port of
/// whole numbers says where the others go, and stays as it is.
fn moved(ports: &[usize], unit: &dyn Unit) -> Result<JoinedCases, String> {
    let own: Vec<usize> = (0..ports.len())
        .filter(|p| {
            unit.weight(*p, 0, 1).is_none() && unit.largest(*p).is_none() && !unit.keeps(*p)
        })
        .collect();
    if own.is_empty() {
        return Err("a unit that computes nothing and has no port that a row may set".into());
    }
    let mut sets = super::copies::moved(&own.iter().map(|p| ports[*p]).collect::<Vec<_>>());
    for item in sets
        .iter_mut()
        .flat_map(|s| &mut s.cases)
        .flat_map(|r| &mut r.items)
    {
        let mut all = vec![PortNumbers::Held; ports.len()];
        own.iter()
            .zip(item.drain(..))
            .for_each(|(port, x)| all[*port] = x);
        *item = all;
    }
    Ok(JoinedCases {
        sets,
        left_out: Vec::new(),
    })
}

/// The rows of a unit of one operator, whose operand `k` is port `args[k]` of `ports`, each another
/// one: the operator's own, each at its port.
fn alone(
    step: &UnitStep,
    args: &[usize],
    ports: usize,
    unit: &dyn Unit,
) -> Result<JoinedCases, String> {
    let mut sets = super::of(
        &step.id,
        &step.words,
        &Seen {
            unit,
            args: &step.args,
        },
    )?;
    for set in &mut sets {
        set.put.iter_mut().for_each(|(port, _)| *port = args[*port]);
        for item in set.cases.iter_mut().flat_map(|r| &mut r.items) {
            let mut all = vec![PortNumbers::Held; ports];
            args.iter()
                .zip(item.drain(..))
                .for_each(|(port, x)| all[*port] = x);
            *item = all;
        }
    }
    Ok(JoinedCases {
        sets,
        left_out: Vec::new(),
    })
}

/// Whether a step gives back numbers as it read them.
fn moves(s: &UnitStep) -> bool {
    Op::from_attributes(&s.id, &s.words)
        .and_then(|(op, _)| relation(&op, Elem::Bf16))
        .is_ok_and(is_exact)
}

fn is_exact(rel: crate::judge::relation::Relation) -> bool {
    rel == crate::judge::relation::Relation::Exact
}

fn input(arg: OpArg) -> Option<usize> {
    match arg {
        OpArg::Input(i) => Some(i),
        OpArg::Body(_) => None,
    }
}

/// `waiting` in as few rows as their numbers allow, each filled up by the other operators' rows,
/// those of `fill` too; and those that do not reach the ports, with the reason.
fn share(
    body: &Body<'_>,
    waiting: Vec<Waiting>,
    fill: &[Waiting],
) -> (Vec<InputCase>, Vec<(Waiting, String)>) {
    let label = |s: usize, name: &str| format!("{s} {} {name}", body.steps[s].id);
    let (mut rows, mut missed) = (Vec::new(), Vec::new());
    let all = waiting.clone();
    // A table of positions has 131,072 rows, so no turn looks at all of them again: `alone`, the
    // rows of one item by operator, and `left`, how many of each operator's wait.
    let of = |s: usize| move |row: &&Waiting| row.0 == s;
    let alone = |s: usize| {
        all.iter()
            .chain(fill)
            .filter(of(s))
            .map(|(_, r)| r)
            .filter(|r| r.items.len() == 1)
            .collect()
    };
    let alone: Vec<Vec<&InputCase>> = (0..body.steps.len()).map(alone).collect();
    let mut left: Vec<usize> = (0..body.steps.len())
        .map(|s| all.iter().filter(of(s)).count())
        .collect();
    let mut waiting: Vec<Option<Waiting>> = waiting.into_iter().map(Some).collect();
    let firsts = firsts(body.steps);
    let mut first = 0;
    loop {
        first += waiting[first..]
            .iter()
            .take_while(|at| at.is_none())
            .count();
        if first == waiting.len() {
            break;
        }
        let mut slots: Vec<Vec<Slot>> = Vec::new();
        let (mut names, mut one_of, mut in_it) =
            (Vec::new(), Vec::new(), vec![false; body.steps.len()]);
        let mut brings = Vec::new();
        for at in &mut waiting[first..] {
            // Each operator has its row in this one, or none that waits.
            if in_it
                .iter()
                .zip(&left)
                .all(|(in_it, left)| *in_it || *left == 0)
            {
                break;
            }
            let Some((s, row)) = at else { continue };
            // Rows of several items stand alone, and an operator has one row in each.
            if in_it[*s] || !names.is_empty() && (row.items.len() > 1 || slots.len() > 1) {
                continue;
            }
            let fresh = if names.is_empty() {
                vec![vec![Slot::Free; body.ports.len()]; row.items.len()]
            } else {
                slots.clone()
            };
            let taken = if names.is_empty() {
                Taken::Own
            } else {
                Taken::Refused
            };
            let mut tried = fresh;
            let put: Result<Vec<Reach>, Miss> = tried
                .iter_mut()
                .zip(&row.items)
                .map(|(to, ports)| body.put(to, *s, ports, taken))
                .collect();
            match put {
                Ok(reach) => {
                    let alike = if reach.contains(&Reach::Alike) {
                        " (in part or in another size)"
                    } else {
                        ""
                    };
                    names.push(label(*s, &row.name) + alike);
                    if alike.is_empty() && tried.iter().all(|slots| body.leaves_the_weights(slots))
                    {
                        for same in (0..firsts.len()).filter(|j| firsts[*j] == *s) {
                            brings.push(StepCoverage::Own(same, row.shows));
                            let through = body.through(same, &row.items);
                            brings.extend(through.into_iter().map(StepCoverage::Through));
                        }
                    }
                    one_of.extend(std::mem::take(&mut row.one_of));
                    in_it[*s] = true;
                    left[*s] -= 1;
                    slots = tried;
                    *at = None;
                }
                Err(why) if names.is_empty() => {
                    let why = match why {
                        Miss::Taken(i) => format!("its own operands meet at port {i}"),
                        Miss::Unknown(why) => why,
                    };
                    left[*s] -= 1;
                    missed.extend(at.take().map(|row| (row, why)));
                }
                Err(_) => {}
            }
        }
        if names.is_empty() {
            continue;
        }
        // What is still free: the other operators' rows, another one each time.
        let k = rows.len();
        for (s, own) in alone.iter().enumerate() {
            if let Some(row) = own.get(k % own.len().max(1)) {
                for to in &mut slots {
                    let mut tried = to.clone();
                    // A row that does not reach the ports is named above.
                    if body.put(&mut tried, s, &row.items[0], Taken::Kept).is_ok() {
                        *to = tried;
                    }
                }
            }
        }
        let items = slots
            .into_iter()
            .enumerate()
            .map(|(i, s)| body.ports(s, 64 * k + i))
            .collect();
        rows.push(InputCase {
            name: names.join(", "),
            shows: &[],
            items,
            one_of,
            brings,
        });
    }
    (rows, missed)
}

/// In words, the rows of `missed`.
fn told(steps: &[UnitStep], missed: Vec<(Waiting, String)>) -> impl Iterator<Item = String> + '_ {
    missed
        .into_iter()
        .map(|((s, row), why)| format!("{s} {} {}: {why}", steps[s].id, row.name))
}

/// A lookup whose table is a weight, of which a set may write some rows.
struct Lookup {
    step: usize,
    ids: usize,
    table: usize,
    /// How many rows an item reads, and how many numbers a row has.
    places: usize,
    width: usize,
    /// The rows that the ids may name.
    rows: usize,
}

/// The lookups of `body` whose table a set may write.
fn lookups(body: &Body<'_>) -> Vec<Lookup> {
    let of = |(step, s): (usize, &UnitStep)| {
        let (true, &[OpArg::Input(ids), OpArg::Input(table)]) =
            (s.id == "coral/lookup", &s.args[..])
        else {
            return None;
        };
        let (places, rows, width) = (
            size(&s.words, 0).ok()?,
            size(&s.words, 1).ok()?,
            size(&s.words, 2).ok()?,
        );
        if [ids, table].iter().any(|port| *port >= body.ports.len()) || width == 0 || places == 0 {
            return None;
        }
        let known = |port: usize| body.unit.weight(port, 0, 1).is_some();
        let most = body
            .unit
            .largest(ids)
            .and_then(|most| usize::try_from(most).ok())
            .unwrap_or(usize::MAX);
        let named = rows.min(most.saturating_add(1));
        (known(table) && !known(ids) && !body.unit.keeps(ids)).then_some(Lookup {
            step,
            ids,
            table,
            places,
            width,
            rows: named,
        })
    };
    body.steps.iter().enumerate().filter_map(of).collect()
}

/// A unit with more ports than it has: the results of its lookups.
struct Wider<'a> {
    unit: &'a dyn Unit,
    ports: usize,
}

impl Unit for Wider<'_> {
    fn weight(&self, port: usize, from: usize, count: usize) -> Option<Vec<f64>> {
        (port < self.ports).then(|| self.unit.weight(port, from, count))?
    }

    fn largest(&self, port: usize) -> Option<u64> {
        (port < self.ports).then(|| self.unit.largest(port))?
    }

    fn absent(&self, port: usize) -> bool {
        port < self.ports && self.unit.absent(port)
    }

    fn keeps(&self, port: usize) -> bool {
        port < self.ports && self.unit.keeps(port)
    }

    fn items(&self) -> usize {
        self.unit.items()
    }

    fn members(&self, port: usize, item: usize) -> usize {
        if port < self.ports {
            self.unit.members(port, item)
        } else {
            1
        }
    }

    fn request(&self, item: usize) -> usize {
        self.unit.request(item)
    }

    fn window_end_gap(&self, port: usize, item: usize, next: usize) -> usize {
        if port < self.ports {
            self.unit.window_end_gap(port, item, next)
        } else {
            1
        }
    }

    fn group(&self, port: usize) -> Option<usize> {
        (port < self.ports).then(|| self.unit.group(port))?
    }
}

/// **The rows of `missed` that a lookup stands in front of**, as a set of their own: no port of an
/// item gives a wanted result of a lookup, but the first rows of its table can be written for the
/// set, and the ids name them. The result of such a lookup counts as a port here, so what stands
/// between it and the operator is gone through as ever. The rows of `fill`, some of each operator,
/// are for ports that a row says nothing of.
fn behind_lookups(
    body: &Body<'_>,
    (missed, mut fill): (Vec<(Waiting, String)>, Vec<Waiting>),
    left_out: &mut Vec<String>,
) -> Option<Set> {
    let (all, n) = (lookups(body), body.ports.len());
    if all.is_empty() || missed.is_empty() {
        left_out.extend(told(body.steps, missed));
        return None;
    }
    let mut steps = body.steps.to_vec();
    for arg in steps.iter_mut().flat_map(|s| &mut s.args) {
        let of = |j: usize| all.iter().position(|l| l.step == j);
        if let Some(k) = if let OpArg::Body(j) = *arg {
            of(j)
        } else {
            None
        } {
            *arg = OpArg::Input(n + k);
        }
    }
    let ports: Vec<usize> = body
        .ports
        .iter()
        .copied()
        .chain(all.iter().map(|l| l.places * l.width))
        .collect();
    let unit = Wider {
        unit: body.unit,
        ports: n,
    };
    let wide = Body {
        steps: &steps,
        ports: &ports,
        unit: &unit,
    };
    // A lookup's own row would name other rows of the table.
    fill.retain(|(s, _)| all.iter().all(|l| l.step != *s));
    let missed = missed.into_iter().map(|(row, _)| row).collect();
    let (rows, still) = share(&wide, missed, &fill);
    left_out.extend(told(body.steps, still));
    // By table the numbers of its first rows.
    let mut written: Vec<(usize, Vec<f64>)> = Vec::new();
    let named = |item: &mut Vec<PortNumbers>,
                 written: &mut Vec<(usize, Vec<f64>)>|
     -> Result<(), String> {
        for (l, x) in all.iter().zip(item.split_off(n)) {
            let x = match x {
                PortNumbers::Held => continue,
                PortNumbers::Of(x) => x,
                _ => {
                    return Err(format!(
                        "only numbers are written into the table of the lookup {}",
                        l.step
                    ))
                }
            };
            let k = written
                .iter()
                .position(|(table, _)| *table == l.table)
                .unwrap_or(written.len());
            if k == written.len() {
                written.push((l.table, Vec::new()));
            }
            let numbers = &mut written[k].1;
            let first = numbers.len() / l.width;
            if !numbers.len().is_multiple_of(l.width) || first + l.places > l.rows {
                return Err(format!(
                    "the table of the lookup {} has no more rows for it",
                    l.step
                ));
            }
            if item[l.ids] != PortNumbers::Held {
                return Err(format!("the ids of the lookup {} name another row", l.step));
            }
            item[l.ids] = PortNumbers::Of((first..first + l.places).map(|r| r as f64).collect());
            numbers.extend(x);
        }
        Ok(())
    };
    let mut set = Set::default();
    for mut row in rows {
        let before: Vec<usize> = written.iter().map(|(_, x)| x.len()).collect();
        match row
            .items
            .iter_mut()
            .try_for_each(|item| named(item, &mut written))
        {
            Ok(()) => set.cases.push(row),
            Err(why) => {
                // Nothing of a row that is left out is written.
                written.truncate(before.len());
                written
                    .iter_mut()
                    .zip(before)
                    .for_each(|((_, x), n)| x.truncate(n));
                left_out.push(format!("{}: {why}", row.name));
            }
        }
    }
    set.put = written
        .into_iter()
        .map(|(table, x)| (table, PortNumbers::From(0, x)))
        .collect();
    (!set.cases.is_empty()).then_some(set)
}

#[cfg(test)]
#[path = "unit_tests.rs"]
mod tests;
