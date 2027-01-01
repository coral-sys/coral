//! **A unit that says what each chip does.** In a plan that is cut by its graph each buffer lies on
//! one chip, and one unit has the nodes of all chips: part `r` of an operator is chip `r`'s value,
//! and what joins the parts is a node of the body. Every chip runs the same text, so here is worked
//! out who has which value, that all chips do the same up to their own buffers and the number of
//! their part, and which nodes chip 0 has: only those are written down.
//!
//! A unit whose arrays all chips have whole has nothing of this: every port and node is every
//! chip's.
use super::dense::Stands;
use super::pool::Ends;
use super::recurrent::{From, To};
use super::unit::{Reads, Said, Source, Stores, Unit};
use super::view::Not;
use crate::emit::is_choice;
use crate::layout::MeshShape;
use crate::why::EmitError;
use coral_plan_schema::data::{AffineWire, BodyNodeWire, OperandWire, OwnItemsWire, RegisteredSpecWire};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::program::ProgramPlaceWire;
use std::collections::BTreeMap;

/// Who has a value.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum On {
    /// This chip alone.
    Chip(u64),
    /// Every chip, the same.
    Every,
}

/// What the text does for a node of the body.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Does {
    /// Its operator, on chip 0's operands.
    Operator,
    /// Nothing: it is another chip's.
    Nothing,
    /// The sum of all chips' values.
    Sum,
    /// All chips' values one behind the other.
    Gather,
    /// The best of all chips' values, which the chips find together.
    Choose,
    /// A lookup in the chip's own run of a table's rows, which begins at the chip's number times as
    /// many rows as each has.
    OwnRows,
    /// Its operator, for the part that the chip's number says: [`part_word`]. The words are chip
    /// 0's.
    OwnPart,
    /// The chip's own run of a value that every chip has: of as many equal runs as there are chips
    /// the one with the chip's number.
    CutOfAll,
    /// A run of each row, which begins at another number on each chip: [`Ranks::firsts`].
    OwnRun,
}

/// Chip 0's part of a unit, which with its own buffers is every chip's.
pub(super) struct Ranks {
    /// For each port the one that chip 0 reads for it; `None`: another chip's.
    pub ports: Vec<Option<usize>>,
    /// For each node of the body what the text does.
    pub nodes: Vec<Does>,
    /// For each node of the body the one whose value it is: itself, or an earlier one that every
    /// chip has too and that is the same operator on the same values. A plan has one such node for
    /// each chip where they work on what all have; the text writes it once.
    pub same: Vec<usize>,
    /// For each node of the body whether every chip has its value.
    pub everyones: Vec<bool>,
    /// Of each node of the body its chip, and the node whose value in the text it is: chip 0's in
    /// the same place among its own, since all chips run one text. Of a node that every chip has
    /// it is [`Ranks::same`], and the chip is the one that uses the node, where the plan has a node
    /// of the value for each; else chip 0.
    pub twins: Vec<(u64, usize)>,
    /// Whether the unit has the nodes of all chips, each array on one of them.
    pub by_rank: bool,
    /// For each node of which every chip takes another run ([`Does::OwnRun`]) where it begins, chip
    /// by chip.
    pub firsts: BTreeMap<usize, Vec<u64>>,
    /// Of each buffer that the unit stores into, whether chip 0 has it, alone or with all.
    pub stores: Vec<bool>,
    /// Which value of the text a buffer is.
    pub inputs: BTreeMap<BufferIxWire, u32>,
}

/// An operand of a node: a value, or the state of a run of rows, which begins with the port and
/// goes on with what node `body` had of the row before; or the members of the port and behind them
/// the values of node `body` for the rows of the step that `more` names, `cont` in all.
#[derive(Clone, Copy, Debug)]
enum Operand<'a> {
    Is(Source),
    Carry {
        init: usize,
        body: usize,
        cont: &'a AffineWire,
        more: Option<&'a OwnItemsWire>,
    },
}

/// An operand of a chip, by its place among what that chip has.
#[derive(Clone, PartialEq, Eq, Debug)]
enum Own {
    /// What every chip has, by its number in the contract.
    Everyones(Source),
    /// The so-and-so-manieth port of the chip.
    Port(usize),
    /// The so-and-so-manieth node of the chip.
    Node(usize),
    /// The state of a run of rows: its port and its node, each a value as the chip has it, and when
    /// it goes on, with the chip's tables by their places. The last word is `more` of
    /// [`Operand::Carry`].
    Carry(Box<[Own; 2]>, AffineWire, Option<OwnItemsWire>),
}

/// What one chip stores, with its buffers by their places.
#[derive(Clone, PartialEq, Debug)]
struct Kept {
    stores: Stores,
    /// Where the values come from, in the order of the outputs.
    from: Vec<Own>,
}

const ROWS_OF: &str = "coral/lookup-rows";
const RUN_OF: &str = "coral/slice";
const BEST_OF: &str = "coral/choice-by-scores";
const OF_THE_FIRST: &str = "coral/routed-choice";
const ELSEWHERE: Not = "a table on another chip than what it is of";

/// The word of an operator that says which part of something whole it is of, and by how much that
/// word rises from one chip to the next: chip 0's is 0. `None`: chips that do the same have the
/// same words.
fn part_word(op: &RegisteredSpecWire) -> Option<(usize, u64)> {
    match (&op.id[..], &op.attributes[..]) {
        // The first row of the chip's.
        (ROWS_OF, [_, rows, _, _]) => Some((3, *rows)),
        // Which of the parts of a text.
        ("coral/block-scores", [_, _, _, _, _, _, _, _]) => Some((6, 1)),
        ("coral/entries-of-part", [_, _, _, _]) => Some((2, 1)),
        // The chip's first expert, of as many as each chip has.
        (
            "coral/rounded-experts-and-product",
            [_, _, _, _, _, _, _, _, _, _, count, _, _, _, _],
        ) => Some((9, *count)),
        _ => None,
    }
}

impl Ranks {
    /// Whose what is, in `unit`.
    pub(super) fn of(unit: &Unit<'_>, said: &Said, mesh: MeshShape) -> Result<Self, EmitError> {
        let alone = |place| matches!(place, ProgramPlaceWire::OnChip(_));
        let left = |s: &(BufferIxWire, Stores)| unit.array(s.0).is_ok_and(|a| alone(a.place));
        let by_chip =
            said.takes.iter().any(|t| alone(t.array.place)) || said.stores.iter().any(left);
        if mesh.chips == 1 || !by_chip {
            return Self::everyones(unit, said);
        }
        Walk::new(unit, said, mesh.chips)?.ranks()
    }

    /// Every chip has every value.
    fn everyones(unit: &Unit<'_>, said: &Said) -> Result<Self, EmitError> {
        if unit.contract.inputs.iter().any(|p| p.mirror.is_some()) {
            return Err(unit.no("a second copy of a value, where every chip has every array"));
        }
        Ok(Ranks {
            ports: (0..said.reads.len()).map(Some).collect(),
            nodes: vec![Does::Operator; unit.contract.body.len()],
            same: (0..unit.contract.body.len()).collect(),
            everyones: vec![true; unit.contract.body.len()],
            twins: (0..unit.contract.body.len()).map(|b| (0, b)).collect(),
            by_rank: false,
            firsts: BTreeMap::new(),
            stores: vec![true; said.stores.len()],
            inputs: said.inputs.clone(),
        })
    }
}

/// The walk over a contract whose arrays lie on one chip each.
struct Walk<'a> {
    unit: &'a Unit<'a>,
    said: &'a Said,
    chips: u64,
    /// Of each chip the place of each buffer among its arguments.
    places: Vec<BTreeMap<BufferIxWire, u32>>,
    /// Who has each port's value. For a value that has mirrors, every chip.
    ports: Vec<On>,
    /// For a port with mirrors the port that each chip reads.
    copies: BTreeMap<usize, Vec<usize>>,
    /// The place of each port and node among its chip's.
    port_at: Vec<usize>,
    nodes: Vec<On>,
    node_at: Vec<usize>,
    does: Vec<Does>,
    /// [`Ranks::same`].
    same: Vec<usize>,
}

impl<'a> Walk<'a> {
    fn new(unit: &'a Unit<'a>, said: &'a Said, chips: u64) -> Result<Self, EmitError> {
        let mut walk = Walk {
            unit,
            said,
            chips,
            places: vec![BTreeMap::new(); chips as usize],
            ports: vec![],
            copies: BTreeMap::new(),
            port_at: vec![],
            nodes: vec![],
            node_at: vec![],
            does: vec![],
            same: vec![],
        };
        let mut by_argument: Vec<_> = said.inputs.iter().collect();
        by_argument.sort_by_key(|b| b.1);
        for (buffer, _) in by_argument {
            let on = walk.place(*buffer)?;
            for (chip, places) in (0u64..).zip(&mut walk.places) {
                if on == On::Every || on == On::Chip(chip) {
                    let at = places.len() as u32;
                    places.insert(*buffer, at);
                }
            }
        }
        walk.read_ports()?;
        for (at, node) in unit.contract.body.iter().enumerate() {
            let (on, does) = walk.node(node)?;
            let same = walk.written(node, on)?;
            walk.nodes.push(on);
            walk.does
                .push(if same == at { does } else { Does::Nothing });
            walk.same.push(same);
        }
        walk.node_at = walk.numbered(&walk.nodes);
        Ok(walk)
    }

    fn place(&self, buffer: BufferIxWire) -> Result<On, EmitError> {
        let no = |why| Err(self.unit.view(buffer)(why));
        match self.unit.array(buffer)?.place {
            ProgramPlaceWire::OnChip(c) if u64::from(c) < self.chips => Ok(On::Chip(c.into())),
            ProgramPlaceWire::OnChip(_) => no("it lies on a chip that the mesh has not"),
            ProgramPlaceWire::Whole => Ok(On::Every),
            ProgramPlaceWire::Cut { .. } => Err(self.unit.cut_inside(buffer)),
        }
    }

    /// Who has what a port reads: the chip that has its array. Its tables have to be there too.
    fn reader(&self, reads: &Reads) -> Result<On, EmitError> {
        let (buffer, tables) = match reads {
            Reads::Numbers { buffer, at, .. } => match at {
                Stands::Picked { index, .. } => (*buffer, vec![index.table]),
                _ => (*buffer, vec![]),
            },
            Reads::Fed { buffer, at, has } => match at {
                Stands::Picked { index, .. } => (*buffer, vec![index.table, has.table]),
                _ => (*buffer, vec![has.table]),
            },
            Reads::Pool {
                buffer,
                tables,
                ends,
                ..
            } => {
                let mut all = vec![tables.pages, tables.lens, tables.starts];
                if let Ends::OfItsGroup { high, .. } = ends {
                    all.push(*high);
                }
                (*buffer, all)
            }
            Reads::State { buffer, from } => (*buffer, vec![from.from, from.has, from.starts]),
            Reads::Scaled(s) => (s.codes, vec![s.scales]),
            Reads::Kept(k) => {
                let mut tables = k.arrays();
                (tables.remove(0), tables)
            }
            Reads::PictureRows { buffer } => (*buffer, vec![]),
            Reads::Nothing => return Ok(On::Every),
        };
        // Of a pool that is dealt to the chips every chip reads its own part.
        let mut on = if self.unit.pool_arrays(buffer).len() > 1 {
            On::Every
        } else {
            self.place(buffer)?
        };
        if let Reads::Fed { .. } = reads {
            // The picks of chip 0, which the text gives to all.
            let others = self.said.picks.get(&buffer).map_or(0, |o| o.len() as u64);
            if on != On::Every && (on != On::Chip(0) || others + 1 != self.chips) {
                return Err(self.unit.view(buffer)(
                    "picks on one chip that is not the first, or that has not one array for each other chip beside it",
                ));
            }
            on = On::Every;
        }
        for t in tables {
            on = match (on, self.place(t)?) {
                (On::Every, other) | (other, On::Every) => other,
                (one, other) if one == other => one,
                _ => return Err(self.unit.view(t)(ELSEWHERE)),
            };
        }
        Ok(on)
    }

    /// Whose each port is. The mirrors of a port and the port itself are one value, of which each
    /// chip reads the copy that it has.
    fn read_ports(&mut self) -> Result<(), EmitError> {
        let (unit, said) = (self.unit, self.said);
        for (i, reads) in said.reads.iter().enumerate() {
            let on = self.reader(reads)?;
            self.ports.push(on);
            if let Some(of) = unit.contract.inputs[i].mirror {
                let of = of as usize;
                if of >= i {
                    return Err(unit.no("a mirror of a port that comes after it"));
                }
                self.copies.entry(of).or_insert_with(|| vec![of]).push(i);
            }
        }
        for copies in self.copies.values_mut() {
            let mut by_chip = vec![None; self.chips as usize];
            for p in copies.iter() {
                if let On::Chip(c) = self.ports[*p] {
                    if by_chip[c as usize].replace(*p).is_some() {
                        return Err(unit.no("two copies of one value on one chip"));
                    }
                }
            }
            let all: Option<Vec<usize>> = by_chip.into_iter().collect();
            let all = all.filter(|all| all.len() == copies.len());
            *copies =
                all.ok_or_else(|| unit.no("a value with copies, of which not every chip has one"))?;
            for p in copies.iter() {
                self.ports[*p] = On::Every;
            }
        }
        self.port_at = self.numbered(&self.ports);
        Ok(())
    }

    /// The place of each among those of its chip.
    fn numbered(&self, all: &[On]) -> Vec<usize> {
        let mut count = vec![0; self.chips as usize];
        let one = |on: &On| match on {
            On::Every => 0,
            On::Chip(c) => {
                count[*c as usize] += 1;
                count[*c as usize] - 1
            }
        };
        all.iter().map(one).collect()
    }

    fn on(&self, s: Source) -> On {
        match s {
            Source::Port(i) => self.ports[i],
            Source::Body(j) => self.nodes[j],
        }
    }

    /// Whose a node is, and what the text does for it.
    fn node(&self, node: &BodyNodeWire) -> Result<(On, Does), EmitError> {
        let unit = self.unit;
        let op = unit.operator(node.op)?;
        let at = self.nodes.len();
        let mut args = vec![];
        for a in &node.args {
            match self.operand(a, at)? {
                Operand::Is(s) => args.push(s),
                Operand::Carry { init, body, .. } => {
                    args.push(Source::Port(init));
                    // The node itself has no place yet: it is where its operands are.
                    args.extend((body < at).then_some(Source::Body(body)));
                }
            }
        }
        let mut one = None;
        let mut several = false;
        for a in &args {
            if let On::Chip(c) = self.on(*a) {
                several |= one.is_some_and(|o| o != c);
                one = Some(c);
            }
        }
        if !several {
            let on = one.map_or(On::Every, On::Chip);
            if (on, &op.id[..]) == (On::Chip(0), OF_THE_FIRST) {
                // Chip 0 chooses by its own scores and its text gives the choice to all.
                return Ok((On::Every, Does::Operator));
            }
            let part = self.run_of(op).filter(|c| self.is_for_chip(at, *c));
            if let (On::Every, Some(chip)) = (on, part) {
                // Every chip could make every run. Run `r` is chip `r`'s, as in a plan that gives
                // a value to all and has each chip cut its own part of it.
                let does = if chip == 0 {
                    Does::CutOfAll
                } else {
                    Does::Nothing
                };
                return Ok((On::Chip(chip), does));
            }
            if on != On::Every && is_choice(&op.id) {
                // The text gives the first chip's choice to all.
                return Err(unit.no("a choice that a chip makes from values of its own"));
            }
            let does = match on {
                On::Chip(0) if op.id == ROWS_OF => Does::OwnRows,
                On::Chip(0) if part_word(op).is_some() => Does::OwnPart,
                On::Every | On::Chip(0) => Does::Operator,
                On::Chip(_) => Does::Nothing,
            };
            return Ok((on, does));
        }
        // Part `r` is chip `r`'s, and every part is there once.
        let in_order = args.len() as u64 == self.chips
            && (0..).zip(&args).all(|(r, a)| self.on(*a) == On::Chip(r));
        let words = &op.attributes[..];
        let does = match (&op.id[..], words) {
            ("coral/add", [_, count, _]) if *count == self.chips => Does::Sum,
            ("coral/concat", [1, widths @ ..])
                if widths.len() as u64 == self.chips && widths.iter().all(|w| *w == widths[0]) =>
            {
                Does::Gather
            }
            (BEST_OF, [parts, ..]) if *parts == self.chips => Does::Choose,
            _ => {
                return Err(unit.no("an operator over the values of several chips that is no sum and no list of their equal parts, and no choice among the parts of all"))
            }
        };
        if in_order {
            Ok((On::Every, does))
        } else {
            Err(unit
                .no("a join that does not take the part of each chip once and in the chips' order"))
        }
    }

    /// The number of the run that `op` cuts out of a value of as many equal runs as there are
    /// chips; `None`: it is another operator, or no such run.
    fn run_of(&self, op: &RegisteredSpecWire) -> Option<u64> {
        let (RUN_OF, &[1, all, first, own]) = (&op.id[..], &op.attributes[..]) else {
            return None;
        };
        let equal = own > 0 && own.checked_mul(self.chips) == Some(all);
        let chip = first.checked_div(own)?;
        (equal && first.is_multiple_of(own) && chip < self.chips).then_some(chip)
    }

    /// Whether chip `chip` alone uses what node `at` makes: each node that takes it reads
    /// something that lies on that chip, and nothing that lies on another. The experts that a row
    /// chooses may be as many as there are chips, and there every chip uses every one of the runs.
    fn is_for_chip(&self, at: usize, chip: u64) -> bool {
        let takes = |a: &OperandWire| matches!(a, OperandWire::Body(j) if *j as usize == at);
        let body = self.unit.contract.body.iter();
        let mut users = body.filter(|n| n.args.iter().any(takes)).peekable();
        let is_the_chips = |n: &BodyNodeWire| {
            let mut own = n.args.iter().filter_map(|a| match a {
                OperandWire::Input(i) => match self.ports.get(*i as usize) {
                    Some(On::Chip(c)) => Some(*c),
                    _ => None,
                },
                _ => None,
            });
            own.next() == Some(chip) && own.all(|c| c == chip)
        };
        users.peek().is_some() && users.all(is_the_chips)
    }

    /// An operand of node `at` of the body.
    fn operand(&self, o: &'a OperandWire, at: usize) -> Result<Operand<'a>, EmitError> {
        let (init, body, cont, more) = match o {
            OperandWire::Carry { init, body, cont } => (init, body, cont, None),
            OperandWire::Extended {
                init,
                body,
                count,
                own,
            } => (init, body, count, Some(own)),
            _ => return Ok(Operand::Is(self.unit.source(o, at)?)),
        };
        let (init, body) = (*init as usize, *body as usize);
        if init >= self.ports.len() || body > at || more.is_some() && body == at {
            let why = "a run of rows that begins or goes on with a value that is not there";
            return Err(self.unit.no(why));
        }
        Ok(Operand::Carry {
            init,
            body,
            cont,
            more,
        })
    }

    /// The first that is the same value on every chip: a port that reads the very same, the port
    /// that one is a copy of, or a node that is the same operator on the same values. A chip's node
    /// names the chip's own copy; that it is no other chip's the check of the text sees, which
    /// looks for the port's own array there.
    fn first(&self, s: Source) -> Source {
        match s {
            Source::Port(i) => {
                if let Some(of) = self.unit.contract.inputs[i].mirror {
                    return Source::Port(of as usize);
                }
                let reads = &self.said.reads;
                let same = |j: &usize| self.ports[*j] == On::Every && reads[*j] == reads[i];
                let copied = self.copies.contains_key(&i);
                let first = (0..i)
                    .find(same)
                    .filter(|j| !copied && !self.copies.contains_key(j));
                Source::Port(first.unwrap_or(i))
            }
            Source::Body(j) => Source::Body(self.same[j]),
        }
    }

    /// The node whose value `node` is, which is the next one and which `on` has.
    fn written(&self, node: &BodyNodeWire, on: On) -> Result<usize, EmitError> {
        let at = self.nodes.len();
        if on != On::Every {
            return Ok(at);
        }
        let everyones =
            |n: &'a BodyNodeWire, at: usize| -> Result<Option<Vec<Source>>, EmitError> {
                let mut all = vec![];
                for a in &n.args {
                    match self.operand(a, at)? {
                        Operand::Is(s) => all.push(self.first(s)),
                        Operand::Carry { .. } => return Ok(None),
                    }
                }
                Ok(Some(all))
            };
        let body: &'a [BodyNodeWire] = &self.unit.contract.body;
        let Some(wanted) = everyones(&body[at], at)? else {
            return Ok(at);
        };
        let op = self.unit.operator(node.op)?;
        for (j, other) in body[..at].iter().enumerate() {
            let alike = self.nodes[j] == On::Every
                && self.same[j] == j
                && self.unit.operator(other.op)? == op
                && other.len == node.len;
            if alike && everyones(other, j)?.as_ref() == Some(&wanted) {
                return Ok(j);
            }
        }
        Ok(at)
    }

    /// An operand as its chip has it.
    fn own(&self, s: Source) -> Own {
        match (self.on(s), s) {
            (On::Every, _) => Own::Everyones(self.first(s)),
            (On::Chip(_), Source::Port(i)) => Own::Port(self.port_at[i]),
            (On::Chip(_), Source::Body(j)) => Own::Node(self.node_at[j]),
        }
    }

    /// Buffer `b` by its place among the arguments of chip `chip`.
    fn own_place(&self, chip: usize, b: BufferIxWire) -> Option<BufferIxWire> {
        let at = self.places[chip].get(&b)?;
        Some(BufferIxWire(u64::from(*at)))
    }

    /// Buffer `b` of a term that no program computes, for chip `chip`: as [`Walk::own_place`], or,
    /// where it is no argument of any chip, by its own number, which is no place. Such a table has
    /// to be the same for all chips.
    fn own_table(&self, chip: usize, b: BufferIxWire) -> Option<BufferIxWire> {
        let given = self.places.iter().any(|p| p.contains_key(&b));
        if given {
            return self.own_place(chip, b);
        }
        Some(BufferIxWire(b.0 | 1 << 63))
    }

    /// An operand of a node of chip `chip` as that has it; `None`: with a table that the chip has
    /// not.
    fn own_operand(&self, chip: usize, o: Operand<'_>) -> Option<Own> {
        Some(match o {
            Operand::Is(s) => self.own(s),
            Operand::Carry {
                init,
                body,
                cont,
                more,
            } => {
                let (mut cont, mut more) = (cont.clone(), more.cloned());
                let last = more.iter_mut().flat_map(|own| &mut own.last.words);
                for (_, w) in cont.words.iter_mut().chain(last) {
                    w.buffer = self.own_table(chip, w.buffer)?;
                }
                // Not their bare places: a value that all chips have has none, and would pass for a
                // chip's first.
                let of = [Source::Port(init), Source::Body(body)].map(|s| self.own(s));
                Own::Carry(Box::new(of), cont, more)
            }
        })
    }

    /// `reads` with the buffers of chip `chip` by their places among its arguments. The tables of a
    /// window that no program is given keep their numbers: they have to be the same for all chips.
    fn placed(&self, chip: usize, reads: &Reads) -> Option<Reads> {
        let own = |b: &mut BufferIxWire| -> Option<()> {
            *b = self.own_place(chip, *b)?;
            Some(())
        };
        let mut reads = reads.clone();
        match &mut reads {
            Reads::Numbers { buffer, at, .. } => {
                own(buffer)?;
                if let Stands::Picked { index, .. } = at {
                    own(&mut index.table)?;
                }
            }
            Reads::Fed { buffer, at, has } => {
                own(buffer)?;
                if let Stands::Picked { index, .. } = at {
                    own(&mut index.table)?;
                }
                own(&mut has.table)?;
            }
            Reads::Pool {
                buffer,
                tables,
                ends,
                ..
            } => {
                for b in [
                    buffer,
                    &mut tables.pages,
                    &mut tables.lens,
                    &mut tables.starts,
                ] {
                    own(b)?;
                }
                if let Ends::OfItsGroup { high, .. } = ends {
                    own(high)?;
                }
            }
            Reads::Scaled(s) => {
                own(&mut s.codes)?;
                own(&mut s.scales)?;
            }
            Reads::Kept(k) => {
                for b in k.arrays_mut() {
                    own(b)?;
                }
                // One that no program is given keeps its number: it has to be the same for all.
                for word in k.words_mut() {
                    if let Some(own) = self.own_place(chip, *word) {
                        *word = own;
                    }
                }
            }
            Reads::PictureRows { buffer } => own(buffer)?,
            Reads::Nothing => {}
            Reads::State { buffer, from } => {
                let From {
                    from, has, starts, ..
                } = from;
                for b in [buffer, from, has, starts] {
                    own(b)?;
                }
            }
        }
        Some(reads)
    }

    /// Of each node its chip. Of one that every chip has and that the plan has more than once, the
    /// chip that uses it: that of a node which reads it, or else the one in whose array it is left.
    /// Each chip works on its own, though all are one value.
    ///
    /// **No two copies are called equal by it** (`xla-equal-copies`). The plan has a node for each
    /// chip, and each chip goes on with the float that it computed for itself. A value that the
    /// plan has once stays chip 0's, and so does the check's refusal of any other chip that reads
    /// it.
    fn users(&self) -> Vec<u64> {
        let body = &self.unit.contract.body;
        let mut times = vec![0_u64; body.len()];
        for first in &self.same {
            times[*first] += 1;
        }
        let own = |on: &On| match on {
            On::Chip(c) => Some(*c),
            On::Every => None,
        };
        let mut chips: Vec<Option<u64>> = self.nodes.iter().map(own).collect();
        // Behind the last layer no node reads the rows any more, and each chip keeps its own.
        let mut left: Vec<Option<u64>> = vec![None; body.len()];
        for o in &self.unit.contract.outputs {
            let (OperandWire::Body(j), Some(cell)) = (&o.source, o.view.cells.first()) else {
                continue;
            };
            let j = *j as usize;
            if let (true, Ok(On::Chip(c))) = (times[self.same[j]] > 1, self.place(cell.buffer)) {
                left[j].get_or_insert(c);
            }
        }
        for b in (0..body.len()).rev() {
            chips[b] = chips[b].or(left[b]);
            let Some(chip) = chips[b] else {
                continue;
            };
            for a in &body[b].args {
                let from = match a {
                    OperandWire::Input(_) => continue,
                    OperandWire::Body(j) => *j as usize,
                    OperandWire::Carry { body, .. } | OperandWire::Extended { body, .. } => {
                        *body as usize
                    }
                };
                if from < b && times[self.same[from]] > 1 {
                    chips[from].get_or_insert(chip);
                }
            }
        }
        chips.into_iter().map(Option::unwrap_or_default).collect()
    }

    /// Whether chip `chip` does by `other` what chip 0 does by `op` with the operands `args`. One
    /// of the words may say the chip's part ([`part_word`]), and so does where its run begins of
    /// what every chip has. A run of a row of its own may begin at any number: the text asks which
    /// ([`Ranks::firsts`]).
    fn same_operator(
        &self,
        chip: u64,
        (op, args): (&RegisteredSpecWire, &[Own]),
        other: &RegisteredSpecWire,
    ) -> bool {
        if let ([Own::Everyones(_)], Some(0)) = (args, self.run_of(op)) {
            return self.run_of(other) == Some(chip) && op.attributes[3] == other.attributes[3];
        }
        if let (RUN_OF, RUN_OF, [lines, all, _, some], [l, a, _, s]) = (
            &op.id[..],
            &other.id[..],
            &op.attributes[..],
            &other.attributes[..],
        ) {
            return (lines, all, some) == (l, a, s);
        }
        let Some((at, step)) = part_word(op) else {
            return op == other;
        };
        let (mine, its) = (&op.attributes[..], &other.attributes[..]);
        other.id == op.id
            && its.len() == mine.len()
            && mine[at] == 0
            && chip.checked_mul(step) == Some(its[at])
            && (mine.iter().zip(its).enumerate()).all(|(k, (one, other))| k == at || one == other)
    }

    /// What the chips store, each with its chip, in the order of the launch's pointers. An array
    /// that lies whole on all chips is a result of each, and takes only a value that each has.
    fn kept(&self) -> Result<Vec<(u64, Kept)>, EmitError> {
        let unit = self.unit;
        let made = self.nodes.len();
        let mut all = vec![];
        for (buffer, stores) in &self.said.stores {
            let on = self.place(*buffer)?;
            let whose = match on {
                On::Chip(chip) => chip..chip + 1,
                On::Every => 0..self.chips,
            };
            for chip in whose {
                let mut stores = stores.clone();
                let mut outputs = vec![];
                let own = |table: &mut BufferIxWire| -> Result<(), EmitError> {
                    let at = self.own_place(chip as usize, *table);
                    *table = at.ok_or_else(|| unit.view(*table)(ELSEWHERE))?;
                    Ok(())
                };
                match &mut stores {
                    Stores::Whole(pieces) | Stores::Part(pieces) => {
                        for p in pieces {
                            outputs.push(std::mem::take(&mut p.output));
                        }
                    }
                    Stores::Pool {
                        keys,
                        values,
                        slots,
                        ..
                    } => {
                        outputs.extend([std::mem::take(keys), std::mem::take(values)]);
                        own(&mut slots.table)?;
                    }
                    Stores::Rows { pieces, to, .. } => {
                        for p in pieces {
                            outputs.push(std::mem::take(&mut p.output));
                        }
                        own(&mut to.slots.table)?;
                    }
                    Stores::State { to, output } => {
                        outputs.push(std::mem::take(output));
                        let To { to, starts, .. } = to;
                        own(to)?;
                        own(starts)?;
                    }
                }
                let mut from = vec![];
                for o in outputs {
                    let s = unit.source(&unit.contract.outputs[o].source, made)?;
                    match self.on(s) {
                        On::Chip(_) if on == On::Every => {
                            return Err(unit.view(*buffer)(
                                "a chip's own value, and the array is every chip's",
                            ));
                        }
                        // An array that no output says, beside a result of the first chip: nobody
                        // reads it, and by the one text the chip gives what it has in the place of
                        // the first chip's value.
                        On::Chip(0) if self.is_beside(*buffer, o) => {}
                        On::Chip(c) if c != chip => {
                            return Err(unit.view(*buffer)("a value of another chip"));
                        }
                        _ => {}
                    }
                    from.push(self.own(s));
                }
                all.push((chip, Kept { stores, from }));
            }
        }
        Ok(all)
    }

    /// Whether `buffer` is written beside output `o` and is not the array that this output says.
    fn is_beside(&self, buffer: BufferIxWire, o: usize) -> bool {
        let own = &self.unit.contract.outputs[o].view.cells;
        own.iter().all(|c| c.buffer != buffer)
    }

    /// The first operand of node `at`, a run that begins at another number on each chip, is no
    /// weight: what reads a weight reads all of it at once, for all rows, and asks no chip.
    fn no_weight(&self, at: usize) -> Result<(), EmitError> {
        let of = self.unit.contract.body[at].args.first();
        let of = of.map(|o| self.unit.source(o, at)).transpose()?;
        let Some(Source::Port(i)) = of else {
            return Ok(());
        };
        match self.said.reads[i] {
            Reads::Numbers {
                at: Stands::Shared { .. },
                ..
            }
            | Reads::Scaled(_) => {
                let why = "a run of a weight that begins at another number on each chip";
                Err(self.unit.no(why))
            }
            _ => Ok(()),
        }
    }

    /// Chip 0's part, after a look at every other chip's.
    fn ranks(mut self) -> Result<Ranks, EmitError> {
        let unit = self.unit;
        let another: Not = "the chips do not all do the same, so no one text is for all";
        let differ = || unit.no(another);
        let chips = self.chips as usize;
        // Its ports, by their arrays' places among its arguments.
        let mut ports = vec![vec![]; chips];
        for (i, on) in self.ports.iter().enumerate() {
            if let On::Chip(c) = on {
                let c = *c as usize;
                ports[c].push(self.placed(c, &self.said.reads[i]).ok_or_else(differ)?);
            }
        }
        // Its nodes: the operator, the operands, the length.
        let mut nodes = vec![vec![]; chips];
        // Where each node of chip 0 stands in the body.
        let mut firsts_at = vec![];
        for (at, (node, on)) in unit.contract.body.iter().zip(&self.nodes).enumerate() {
            if let On::Chip(c) = on {
                let c = *c as usize;
                let mut args = vec![];
                for a in &node.args {
                    let own = self.own_operand(c, self.operand(a, at)?);
                    args.push(own.ok_or_else(differ)?);
                }
                nodes[c].push((unit.operator(node.op)?, args, &node.len));
                firsts_at.extend((c == 0).then_some(at));
            }
        }
        let kept = self.kept()?;
        let kept_by = |c: usize| (kept.iter()).filter(move |k| k.0 == c as u64).map(|k| &k.1);
        for c in 1..chips {
            let same_nodes = nodes[c].len() == nodes[0].len()
                && nodes[0].iter().zip(&nodes[c]).all(|(one, other)| {
                    self.same_operator(c as u64, (one.0, &one.1), other.0)
                        && (&one.1, one.2) == (&other.1, other.2)
                });
            if ports[c] != ports[0] || !same_nodes || !kept_by(c).eq(kept_by(0)) {
                return Err(differ());
            }
        }
        for copies in self.copies.values() {
            let first = self.placed(0, &self.said.reads[copies[0]]);
            let same = |(c, p): (usize, &usize)| self.placed(c, &self.said.reads[*p]) == first;
            if first.is_none() || !copies.iter().enumerate().all(same) {
                return Err(differ());
            }
        }
        // The runs that begin elsewhere on another chip. Where they begin alike the text says it
        // once, in the operator's own words.
        let mut does = std::mem::take(&mut self.does);
        let mut firsts = BTreeMap::new();
        for (k, at) in firsts_at.iter().enumerate() {
            if nodes[0][k].0.id == RUN_OF && does[*at] != Does::CutOfAll {
                // Where a run has no such word its operator refuses it.
                let own = nodes.iter().map(|n| n[k].0.attributes.get(2).copied());
                let own: Vec<u64> = own.collect::<Option<_>>().unwrap_or_default();
                if own.iter().any(|first| *first != own[0]) {
                    self.no_weight(*at)?;
                    does[*at] = Does::OwnRun;
                    firsts.insert(*at, own);
                }
            }
        }
        // Chip 0's nodes name the port itself, and it stands for its copies.
        let port = |i: usize| match (self.copies.get(&i), self.ports[i]) {
            (Some(copies), _) => Some(copies[0]),
            (None, _) if unit.contract.inputs[i].mirror.is_some() => None,
            (None, On::Every | On::Chip(0)) => Some(i),
            (None, On::Chip(_)) => None,
        };
        let users = self.users();
        let twin = |(b, on): (usize, &On)| match on {
            On::Every => (users[b], self.same[b]),
            On::Chip(c) => (*c, firsts_at[self.node_at[b]]),
        };
        let twins = self.nodes.iter().enumerate().map(twin).collect();
        let mine =
            |b: &(BufferIxWire, Stores)| Ok(matches!(self.place(b.0)?, On::Every | On::Chip(0)));
        Ok(Ranks {
            ports: (0..self.ports.len()).map(port).collect(),
            stores: self
                .said
                .stores
                .iter()
                .map(mine)
                .collect::<Result<_, _>>()?,
            nodes: does,
            same: self.same,
            everyones: self.nodes.iter().map(|on| *on == On::Every).collect(),
            twins,
            by_rank: true,
            firsts,
            inputs: self.places.into_iter().next().unwrap_or_default(),
        })
    }
}
