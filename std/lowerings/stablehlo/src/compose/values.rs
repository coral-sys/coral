//! The program of a unit that has been read: its ports as values, its body one node after the
//! other, and what it gives back.
use super::alone::picks_are_chip_0s;
use super::dense::{Columns, Index, Stands};
use super::experts::{GatedSum, RoutedSum};
use super::closing::Closing;
use super::groups::{Choice, Group, Groups};
use super::kept_rows::{Kept, Places, RowPiece};
use super::pool::{Ends, Tables};
use super::ranks::{Does, Ranks};
use super::recurrent::Step;
use super::scaled::Scaled;
use super::unit::{moves_from, Piece, Reads, Said, Source, Stores, Unit};
use super::view::number;
use crate::builder::ModuleBuilder;
use crate::calls::PinnedCalls;
use crate::builder::finished::NotedModule;
use crate::checked::for_some::ForSome;
use crate::checked::note::LoweringNote;
use crate::checked::stepped::seen_call;
use crate::checked::unit::{NodeSeen, SeenAs, ValueSeen, WhoHasWhat};
use crate::checked::routed::{InsideGroup, RoutedCounts, RoutedOperands, RoutedRole};
use crate::emit::dense::scaled_weight;
use crate::emit::experts::{
    choice::{choice_for_all, weights_for_all},
    fused::{gate_for_all, noted_sum, noted_with_the_shared, routed_part, ChipExperts},
    routed::routed_choice_for_all,
};
use crate::emit::exchange;
use crate::emit::latent::positions_of;
use crate::emit::lists::choice_by_scores;
use crate::emit::pages::{self, KeyValuePages, Pictures};
use crate::emit::recurrent::{self, StateTables};
use crate::emit::rows_left;
use crate::emit::shared_out::{ask_alike, Shared};
use crate::emit::coded_rows::{coded, codes_alone, entries_ended, Coded};
use crate::emit::ended_places::ended_places;
use crate::emit::{dense, is_choice, on_this_chip, operator_for, OperatorInput};
use crate::ir::{is_float, Element, Number, Val};
use crate::layout::{as_rows, MeshShape};
use crate::proofs::recurrent_nodes::InStep;
use crate::why::EmitError;
use coral_plan_schema::data::{BodyNodeWire, OperandWire};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::program::{ProgramArrayWire, ProgramGivesWire, ProgramResultWire};
use std::collections::BTreeMap;

mod blocks;
mod entries;
mod for_some;
mod greedy;
mod latent;
mod one_sum;
mod own_rows;
mod search;
mod sent;
mod shared_out;
mod tiled;
mod together;

pub(super) use own_rows::says_places_differ;

/// The operator whose experts are bytes that a pinned kernel reads.
const EXPERTS_OF_BYTES: &str = "coral/rounded-experts-and-product";

/// A module under construction, and what of the unit it has.
pub(super) struct Program<'a> {
    unit: &'a Unit<'a>,
    said: &'a Said,
    /// Whose what is: the text is chip 0's part.
    ranks: Ranks,
    mesh: MeshShape,
    calls: &'a PinnedCalls,
    b: ModuleBuilder,
    /// The value of each port in its array's element; `None` for a view of a pool, which only an
    /// attention reads.
    ports: Vec<Option<OperatorInput>>,
    /// For each port the first that reads the very same: two parts of a merged unit that read one
    /// array have a port each, and the text reads it once.
    first: Vec<usize>,
    /// The same as numbers of the port's format, where the body has read it, by the first such
    /// port.
    numbers: Vec<Option<OperatorInput>>,
    /// What this chip has of each node of the body so far.
    body: Vec<Made>,
    /// Of each of them the note that its operator wrote, by its number.
    noted: Vec<Option<usize>>,
    /// What came to this chip with an earlier node, by the later one whose value it is; of the
    /// score of a shared expert's gate the gate, which is all that is read of it.
    came: BTreeMap<usize, Val>,
    /// The sums over the experts with a gate for all chips.
    gated: Vec<GatedSum>,
    /// The stores of states that a recurrent step has left.
    states: BTreeMap<BufferIxWire, Val>,
    /// The nodes whose value has a row for each entry of a table of rows, and not one for each row
    /// of the step.
    named: BTreeMap<usize, Closing>,
    /// What the check is told of them, each behind those that it is made of.
    some: Vec<ForSome>,
    /// The place there of each node that was told.
    told: BTreeMap<usize, usize>,
    /// The parts of a search that the chip has scored, for the nodes that count their entries.
    scored: Vec<search::Part>,
    /// The pools and the arrays of rows with what the step stores there, once it is stored.
    pools: BTreeMap<BufferIxWire, Val>,
    /// The nodes that add two sums over the chips, for which one sum is made.
    one_sums: one_sum::OneSums,
    /// The nodes inside a routed sum, each with the sum's value and what it is there.
    between: BTreeMap<usize, (Val, InsideGroup)>,
    /// A value of which every chip has all rows, by its number, with the chip's own run of them.
    runs: BTreeMap<u32, Shared>,
    /// Which nodes of the body the chips make by rows that they share out, and which each makes
    /// alike.
    dealt: shared_out::Dealt,
}

/// A pool that an attention asks for, the tables by which it reads, and the store of the step's
/// rows where they belong to it ([`Program::asked_pool`]).
type AskedPool<'a> = (BufferIxWire, &'a Tables, Ends, Option<&'a Stores>);

/// What [`Program::half`] says.
type Half<'a, 'o> = (
    (BufferIxWire, &'a Tables, Ends),
    u64,
    Option<own_rows::OwnRows<'o>>,
);

/// What this chip has of a node of the body. [`Program::made`] is the one way to read it.
#[derive(Clone, Copy, Debug)]
enum Made {
    /// Its value, as numbers.
    Numbers(OperatorInput),
    /// Numbers that were only moved out of an array of integers, by one of [`moves_from`].
    Moved {
        /// The bits that they are.
        bits: OperatorInput,
        /// The format whose bits.
        format: Element,
        /// The same as numbers, where the body has computed on them.
        computed_on: Option<OperatorInput>,
    },
    /// Nothing: another chip has it.
    Elsewhere,
    /// Nothing: it stands inside a group of nodes that one operator computes together.
    InAGroup,
    /// Its own part of a sum over the chips, which is added up further on ([`one_sum`]).
    Part(Val),
}

impl Made {
    /// The value that the node is, and the format of the numbers whose bits it has.
    fn seen(&self) -> Option<(Val, Option<Element>)> {
        match self {
            Made::Numbers(OperatorInput::Rows(v) | OperatorInput::Flat(v)) => Some((*v, None)),
            Made::Moved {
                bits: OperatorInput::Rows(v) | OperatorInput::Flat(v),
                format,
                ..
            } => Some((*v, Some(*format))),
            Made::Elsewhere | Made::InAGroup | Made::Part(_) => None,
        }
    }
}

fn is_integer(e: Element) -> bool {
    !is_float(e) && e != Element::Bool
}

impl<'a> Program<'a> {
    /// The unit's module.
    pub(super) fn of(
        unit: &'a Unit<'a>,
        said: &'a Said,
        mesh: MeshShape,
        calls: &'a PinnedCalls,
    ) -> Result<(NotedModule, WhoHasWhat), EmitError> {
        let ranks = Ranks::of(unit, said, mesh)?;
        let b = ModuleBuilder::new(mesh, said.takes.clone())?;
        let numbers = vec![None; said.reads.len()];
        let first = (0..said.reads.len()).collect();
        let (ports, body) = (vec![], vec![]);
        let groups = Groups::of(unit, said, &ranks);
        let one_sums = one_sum::OneSums::of(unit, &ranks, &groups);
        let gated = |g: &Group| match g {
            Group::Gated(sum) => Some((**sum).clone()),
            _ => None,
        };
        let gated = groups.at.values().filter_map(gated).collect();
        let dealt = shared_out::dealt(unit, (said, &groups), (&ranks, mesh.chips), calls);
        let mut p = Program {
            unit,
            said,
            ranks,
            mesh,
            calls,
            b,
            ports,
            first,
            numbers,
            body,
            noted: vec![],
            came: BTreeMap::new(),
            gated,
            states: BTreeMap::new(),
            named: BTreeMap::new(),
            some: vec![],
            told: BTreeMap::new(),
            scored: vec![],
            pools: BTreeMap::new(),
            one_sums,
            between: BTreeMap::new(),
            runs: BTreeMap::new(),
            dealt,
        };
        let mut read: BTreeMap<BufferIxWire, Vec<usize>> = BTreeMap::new();
        for i in 0..said.reads.len() {
            let own = p.ranks.ports[i].map(|own| &said.reads[own]);
            let port = match own {
                Some(Reads::Numbers { .. }) if groups.ports.contains(&i) => None,
                Some(
                    reads @ (Reads::Numbers { buffer, .. }
                    | Reads::Scaled(Scaled { codes: buffer, .. })),
                ) => {
                    let of = read.entry(*buffer).or_default();
                    let same = |j: &&usize| p.ranks.ports[**j].map(|own| &said.reads[own]) == own;
                    if let Some(j) = of.iter().find(same) {
                        p.first[i] = *j;
                        p.ports[*j]
                    } else {
                        of.push(i);
                        Some(match reads {
                            Reads::Numbers { format, .. } if unit.has_halves(*buffer, *format) => {
                                OperatorInput::Flat(p.input(*buffer)?)
                            }
                            Reads::Numbers { at, .. } => p.port(*buffer, at)?,
                            _ => p.scaled(reads)?,
                        })
                    }
                }
                Some(
                    Reads::Fed { .. }
                    | Reads::Pool { .. }
                    | Reads::Kept(_)
                    | Reads::State { .. }
                    | Reads::PictureRows { .. }
                    | Reads::Nothing,
                )
                | None => None,
            };
            p.ports.push(port);
        }
        for (at, node) in unit.contract.body.iter().enumerate() {
            // The note of a value that came with an earlier node was written there.
            let before = match p.came.contains_key(&at) {
                true => 0,
                false => p.b.notes_made(),
            };
            let made = match (p.ranks.nodes[at], groups.at.get(&at)) {
                (Does::Nothing, _) => Made::Elsewhere,
                _ if groups.inside.contains(&at) => Made::InAGroup,
                (Does::Operator, Some(Group::Recurrent(step))) => Made::Numbers(p.recurrent(step)?),
                (Does::Operator, Some(Group::Routed(sum))) => p.routed(at, sum)?,
                (Does::Operator, Some(Group::Gated(sum))) => Made::Numbers(p.gated(at, sum)?),
                (Does::Operator, Some(Group::Choice(choice))) => {
                    Made::Numbers(p.shared_choice(node, choice)?)
                }
                (Does::Operator, None) if p.one_sums.of_two(at) => Made::Numbers(p.one_sum(node)?),
                (Does::Operator, None) => p.node(node)?,
                (does, _) => p.across(at, does, node)?,
            };
            // A lowering may write more notes than the node's own, in any order.
            let own = made.seen();
            if let (Some((value, _)), true) = (own, p.dealt.alike[at]) {
                ask_alike(&mut p.b, value, before);
            }
            p.noted
                .push(own.and_then(|(value, _)| p.b.note_of(value, before)));
            p.body.push(made);
        }
        let who = p.who(&groups);
        Ok((p.finish()?, who))
    }

    /// Where each node of the body is, on every chip: what the check of the unit looks at.
    fn who(&self, groups: &Groups) -> WhoHasWhat {
        let none = usize::MAX;
        // The logits of a choice that takes the chips' parts are no value of the module.
        let part = |twin: &usize| match self.source(groups.parts.get(twin)?) {
            Ok(Source::Body(j)) => self.body[j].seen(),
            _ => None,
        };
        let seen = |(chip, twin): &(u64, usize)| {
            if let Some(at) = self.seen_for_some(*chip, *twin) {
                return at;
            }
            if let Some((value, place)) = self.between.get(twin) {
                return NodeSeen {
                    chip: *chip,
                    at: ValueSeen {
                        value: *value,
                        bits_of: None,
                        of: SeenAs::InGroup(*place),
                    },
                    note: none,
                };
            }
            if let Some((at, note)) = self.inside_step(groups, *twin) {
                return NodeSeen {
                    chip: *chip,
                    at,
                    note,
                };
            }
            let of_parts = part(twin);
            let own = of_parts.or_else(|| self.body[*twin].seen());
            let (value, bits_of) = own.unwrap_or((Val(u32::MAX), None));
            NodeSeen {
                chip: *chip,
                at: ValueSeen {
                    value,
                    bits_of,
                    of: match of_parts {
                        Some(_) => SeenAs::PartsOfAll,
                        None => SeenAs::Itself,
                    },
                },
                note: self.noted[*twin].unwrap_or(none),
            }
        };
        WhoHasWhat {
            nodes: self.ranks.twins.iter().map(seen).collect(),
            some: self.some.clone(),
        }
    }

    /// Where node `twin` is, if it is one of the three of a recurrent layer that live inside the
    /// call of a pinned kernel, and the note of that call. A layer in plain operations has no such
    /// note, and its nodes are found nowhere.
    fn inside_step(&self, groups: &Groups, twin: usize) -> Option<(ValueSeen, usize)> {
        let (last, Group::Recurrent(_)) = groups.at.range(twin..).next()? else {
            return None;
        };
        let note = self.noted[*last]?;
        let said = self.b.note_at(note)?;
        let LoweringNote::Stepped {
            kept,
            memories,
            read,
            ..
        } = said
        else {
            return None;
        };
        let (part, value) = match last - twin {
            3 => (InStep::Kept, *kept),
            2 => (InStep::Mixed, *read),
            1 => (InStep::Memory, *memories),
            _ => return None,
        };
        let at = ValueSeen {
            value,
            bits_of: None,
            of: SeenAs::InStep(part, seen_call(said)?),
        };
        Some((at, note))
    }

    /// Where an operand of the body or an output comes from: of several nodes that are one value,
    /// the one that is written.
    fn source(&self, o: &OperandWire) -> Result<Source, EmitError> {
        Ok(match self.unit.source(o, self.body.len())? {
            Source::Body(j) => Source::Body(self.ranks.same[j]),
            port => port,
        })
    }

    /// The argument that a buffer is.
    fn input(&self, buffer: BufferIxWire) -> Result<Val, EmitError> {
        let at = self.ranks.inputs.get(&buffer).copied();
        at.map(Val).ok_or_else(|| self.unit.no_array(buffer))
    }

    /// `x`'s bits as another element of its size; `x` itself where it has it.
    fn bits(&mut self, x: Val, element: Element) -> Result<Val, EmitError> {
        if self.b.element(x) == element {
            return Ok(x);
        }
        self.b.bits_as(x, element)
    }

    /// The numbers from `from` on, `n` of them, along `dim`; `x` itself where that is all.
    fn part(&mut self, x: Val, dim: usize, from: u64, n: u64) -> Result<Val, EmitError> {
        if from == 0 && self.b.shape(x)[dim] == n {
            return Ok(x);
        }
        self.b.slice(x, dim, from, from + n)
    }

    /// An array as rows of `width` numbers.
    fn as_rows(&mut self, buffer: BufferIxWire, width: u64) -> Result<Val, EmitError> {
        let unit = self.unit;
        let rows = as_rows(unit.array(buffer)?, width);
        let rows = rows.map_err(unit.view(buffer))?;
        let x = self.input(buffer)?;
        self.b.reshape(x, &[rows, width])
    }

    /// The word of each item, an i32.
    fn index(&mut self, index: Index, rows: u64) -> Result<Val, EmitError> {
        let unit = self.unit;
        let all = unit.total(index.table)?;
        let words = self.as_rows(index.table, index.width.unwrap_or(all))?;
        let words = self.part(words, 0, 0, rows)?;
        let words = self.part(words, 1, index.column, 1)?;
        let words = self.b.reshape(words, &[rows])?;
        self.b.convert(words, Element::I32)
    }

    /// The numbers of a weight that lies as codes with scales.
    fn scaled(&mut self, reads: &Reads) -> Result<OperatorInput, EmitError> {
        let Reads::Scaled(s) = reads else {
            return Err(self.unit.no("a port of codes without scales"));
        };
        let arrays = (self.input(s.codes)?, self.input(s.scales)?);
        let lies = (s.lies.blocks, s.lies.block);
        let weight = scaled_weight(&mut self.b, lies, arrays)?;
        Ok(OperatorInput::Flat(weight))
    }

    /// What a port reads, in the element of its array.
    fn port(&mut self, buffer: BufferIxWire, at: &Stands) -> Result<OperatorInput, EmitError> {
        let unit = self.unit;
        let said = self.said;
        let rows = said.rows;
        match at {
            Stands::Rows(at) => {
                let x = self.as_rows(buffer, at.width)?;
                let x = self.part(x, 0, at.row, rows)?;
                Ok(OperatorInput::Rows(self.part(x, 1, at.first, at.count)?))
            }
            Stands::Picked { columns, index, .. } => {
                let x = self.as_rows(buffer, columns.width)?;
                let index = self.index(*index, rows)?;
                let x = self.b.take_rows(x, index)?;
                let x = self.part(x, 1, columns.first, columns.count)?;
                Ok(OperatorInput::Rows(x))
            }
            Stands::Shared { first, count } => {
                let x = self.input(buffer)?;
                let all = unit.total(buffer)?;
                let x = if (*first, *count) == (0, all) {
                    x
                } else {
                    self.run(x, all, *first, *count)
                        .map_err(|why| unit.view(buffer)(why))??
                };
                Ok(OperatorInput::Flat(x))
            }
        }
    }

    /// `count` of an array's `all` numbers from number `first` on: whole entries of its first
    /// dimension where they are that, else a list.
    fn run(
        &mut self,
        x: Val,
        all: u64,
        first: u64,
        count: u64,
    ) -> Result<Result<Val, EmitError>, &'static str> {
        if first + count > all {
            return Err("numbers behind the array's last");
        }
        let lines = self.b.shape(x)[0];
        let entry = all / lines;
        if first.is_multiple_of(entry) && count.is_multiple_of(entry) {
            return Ok(self.part(x, 0, first / entry, count / entry));
        }
        if count > 0 && first / entry == (first + count - 1) / entry {
            // All of it stands in one entry: that is taken out first, so that no chip lays the
            // whole array out as a list.
            let inner = self.b.shape(x)[1..].to_vec();
            let one = self.part(x, 0, first / entry, 1);
            let one = one.and_then(|x| self.b.reshape(x, &inner));
            return match one {
                Ok(x) => self.run(x, entry, first % entry, count),
                Err(why) => Ok(Err(why)),
            };
        }
        let list = self.b.reshape(x, &[all]);
        Ok(list.and_then(|x| self.part(x, 0, first, count)))
    }

    /// An operand of an operator, as numbers. An array that is kept as integers is cast only behind
    /// the choice of its rows: a cast of a whole one makes a compiler keep it twice.
    fn value(&mut self, o: &OperandWire) -> Result<OperatorInput, EmitError> {
        let unit = self.unit;
        let said = self.said;
        let i = match self.source(o)? {
            Source::Port(i) => i,
            Source::Body(j) => return self.of_body(j),
        };
        let i = self.first[i];
        if let Some(cast) = self.numbers[i] {
            return Ok(cast);
        }
        let kept = self.kept(i)?;
        let Reads::Numbers { format, buffer, .. } = &said.reads[i] else {
            return Ok(kept);
        };
        if unit.has_halves(*buffer, *format) {
            return Err(unit.view(*buffer)(
                "numbers in halves that something other than a look-up reads",
            ));
        }
        let cast = self.as_bits(kept, *format)?;
        self.numbers[i] = Some(cast);
        Ok(cast)
    }

    /// [`Program::bits`] of an operand.
    fn as_bits(&mut self, x: OperatorInput, element: Element) -> Result<OperatorInput, EmitError> {
        Ok(match x {
            OperatorInput::Rows(v) => OperatorInput::Rows(self.bits(v, element)?),
            OperatorInput::Flat(v) => OperatorInput::Flat(self.bits(v, element)?),
        })
    }

    /// Node `j` of the body, which has a value of its own here.
    fn made(&self, j: usize) -> Result<Made, EmitError> {
        match self.body[j] {
            Made::Elsewhere => Err(self.unit.no("a value that another chip has")),
            Made::Part(_) => {
                let why = "one chip's part of a sum that something other than its sum reads";
                Err(self.unit.no(why))
            }
            Made::InAGroup => {
                let why = "a value inside a group of nodes that something else reads";
                Err(self.unit.no(why))
            }
            own => Ok(own),
        }
    }

    /// The value of node `j` of the body, as numbers.
    fn of_body(&mut self, j: usize) -> Result<OperatorInput, EmitError> {
        match self.made(j)? {
            Made::Moved {
                bits,
                format,
                computed_on: None,
            } => {
                let cast = self.as_bits(bits, format)?;
                let computed_on = Some(cast);
                self.body[j] = Made::Moved {
                    bits,
                    format,
                    computed_on,
                };
                Ok(cast)
            }
            Made::Numbers(x)
            | Made::Moved {
                computed_on: Some(x),
                ..
            } => Ok(x),
            Made::Elsewhere | Made::InAGroup | Made::Part(_) => {
                Err(self.unit.no("a value that is not here"))
            }
        }
    }

    /// An operand that stands in integers which are the bits of floats, and the format of those: a
    /// port over such an array, or what was moved out of one.
    fn in_bits(&self, o: &OperandWire) -> Result<Option<(OperatorInput, Element)>, EmitError> {
        match self.source(o)? {
            Source::Port(i) => {
                let Reads::Numbers { format, .. } = &self.said.reads[i] else {
                    return Ok(None);
                };
                let x = self.kept(i)?;
                let (OperatorInput::Rows(v) | OperatorInput::Flat(v)) = x;
                let bits = is_float(*format) && self.b.element(v) != *format;
                Ok(bits.then_some((x, *format)))
            }
            Source::Body(j) => Ok(match self.made(j)? {
                Made::Moved { bits, format, .. } => Some((bits, format)),
                _ => None,
            }),
        }
    }

    /// The operands of a node, and the format of the numbers whose bits they are where they are
    /// that. Operands of an operator that only moves them stand in bits as soon as one of them
    /// does.
    fn operands(
        &mut self,
        id: &str,
        of: &[OperandWire],
    ) -> Result<(Vec<OperatorInput>, Option<Element>), EmitError> {
        let mut kept = vec![];
        let moved = |at: usize| moves_from(id).is_some_and(|from| at >= from);
        for (at, o) in of.iter().enumerate() {
            kept.push(self.in_bits(o)?.filter(|_| moved(at)));
        }
        let first = kept.iter().flatten().next().copied();
        let mut all = vec![];
        for (at, (o, kept)) in of.iter().zip(kept).enumerate() {
            let x = match (kept, first) {
                (Some((x, _)), _) => x,
                (None, Some((as_first, _))) if moved(at) => {
                    let (OperatorInput::Rows(v) | OperatorInput::Flat(v)) = as_first;
                    let element = self.b.element(v);
                    let x = self.value(o)?;
                    self.as_bits(x, element)?
                }
                (None, _) => self.value(o)?,
            };
            all.push(x);
        }
        Ok((all, first.map(|(_, format)| format)))
    }

    /// A port's value in its array's element.
    fn kept(&self, port: usize) -> Result<OperatorInput, EmitError> {
        let other = "a view of a pool, of states or of experts' matrices that something other than their operator reads";
        self.ports[port].ok_or_else(|| self.unit.no(other))
    }

    /// The rows of a table whose numbers lie as pairs of 32-bit words: the rows are taken first,
    /// and of them the low half of each number, which is the number ([`super::formats`]). `None`:
    /// the table does not lie so.
    fn looked_up_in_halves(
        &mut self,
        words: &[u64],
        names: &OperandWire,
        table: &OperandWire,
    ) -> Result<Option<OperatorInput>, EmitError> {
        let unit = self.unit;
        let Source::Port(port) = self.source(table)? else {
            return Ok(None);
        };
        let Reads::Numbers { buffer, format, .. } = &self.said.reads[self.first[port]] else {
            return Ok(None);
        };
        if !unit.has_halves(*buffer, *format) {
            return Ok(None);
        }
        let no = || unit.view(*buffer)("a table in halves of another shape than its look-up has");
        let &[places, entries, width] = words else {
            return Err(no());
        };
        let halves = width.checked_mul(2).ok_or_else(no)?;
        if unit.array(*buffer)?.shape != [entries, halves] {
            return Err(no());
        }
        let OperatorInput::Rows(names) = self.value(names)? else {
            return Err(no());
        };
        let table = self.input(*buffer)?;
        let sizes = [places, entries, width];
        let found = dense::lookup_in_words(&mut self.b, sizes, self.said.rows, (names, table))?;
        Ok(Some(OperatorInput::Rows(found)))
    }

    /// A node of the body.
    fn node(&mut self, node: &BodyNodeWire) -> Result<Made, EmitError> {
        let unit = self.unit;
        let op = unit.operator(node.op)?;
        let (id, words) = (&op.id[..], &op.attributes[..]);
        let len = self.length(node)?;
        let named = self.named_by(node)?;
        if let Some(named) = named {
            return self.for_named(node, (id, words, len), named);
        }
        if let ("coral/lookup", [names, table]) = (id, &node.args[..]) {
            if let Some(value) = self.looked_up_in_halves(words, names, table)? {
                return Ok(Made::Numbers(self.of_length(value, len)?));
            }
        }
        // On a chip alone its part of a text is the whole of it.
        if (id, self.mesh.chips) == ("coral/block-scores", 1) {
            let value = OperatorInput::Rows(self.block_scores(words, &node.args)?);
            return Ok(Made::Numbers(self.of_length(value, len)?));
        }
        if (id, self.mesh.chips) == ("coral/entries-of-part", 1) {
            let value = OperatorInput::Rows(self.entries_of_part(words, &node.args)?);
            return Ok(Made::Numbers(self.of_length(value, len)?));
        }
        if let Some(value) = self.attention_together(id, words, &node.args)? {
            return Ok(Made::Numbers(self.of_length(value, len)?));
        }
        if let "coral/attention" | "coral/attention-scaled" = id {
            let value = self.attention(id, words, &node.args)?;
            return Ok(Made::Numbers(self.of_length(value, len)?));
        }
        if let "coral/attend-blocks" | "coral/attend-taken-blocks" = id {
            let value = self.attend_blocks(id, words, node)?;
            return Ok(Made::Numbers(self.of_length(value, len)?));
        }
        if (id, self.mesh.chips) == (EXPERTS_OF_BYTES, 1) {
            let value = OperatorInput::Rows(self.experts_of_bytes(words, &node.args)?);
            return Ok(Made::Numbers(self.of_length(value, len)?));
        }
        if id == "coral/block-entry" {
            let value = self.block_entry((words, len), node)?;
            return Ok(Made::Numbers(self.of_length(value, len)?));
        }
        if id == "coral/mla-attend-latent" {
            let value = self.attention_over_latents(words, &node.args)?;
            return Ok(Made::Numbers(self.of_length(value, len)?));
        }
        if id == "coral/feed-word" {
            let value = self.feed_word(words, &node.args)?;
            return Ok(Made::Numbers(self.of_length(value, len)?));
        }
        if id == "coral/lookup-or-auxiliary" {
            let value = self.word_or_picture(words, &node.args)?;
            return Ok(Made::Numbers(self.of_length(value, len)?));
        }
        if let ("coral/sample", [logits, settings, _]) = (id, &node.args[..]) {
            if let Some(value) = self.greedy(words, [logits, settings], 1)? {
                return Ok(Made::Numbers(self.of_length(value, len)?));
            }
        }
        if let Some(value) = self.sent(id, words, &node.args)? {
            return Ok(Made::Numbers(self.of_length(value, len)?));
        }
        let (mut args, bits_of) = self.operands(id, &node.args)?;
        if let ("coral/matmul", [_, out, inner, _], [_, weight]) = (id, words, &mut args[..]) {
            self.as_matrix(weight, [*out, *inner])?;
        }
        if let ("coral/grouped-matmul", [groups, out, inner, _], [_, weight]) =
            (id, words, &mut args[..])
        {
            if let Some(all) = groups.checked_mul(*out) {
                self.as_matrix(weight, [all, *inner])?;
            }
        }
        let args = self.terms(id, args)?;
        // What only moves bits is made whole: what computes on them takes its own rows of it.
        let shared = match bits_of {
            None => self.shared_out((id, words), node, &args)?,
            Some(_) => None,
        };
        let value = if let Some(all) = shared {
            self.of_length(all, len)?
        } else if (self.ranks.by_rank, id) == (true, "coral/expert-weights") {
            // Each chip weighs its part of the experts by them before the parts are added up, so
            // all have to have the same bits: the first chip's go with its choice.
            let made = weights_for_all(&mut self.b, words, self.said.rows, &args)?;
            self.of_length(OperatorInput::Rows(made), len)?
        } else if (self.ranks.by_rank, id) == (true, "coral/expert-choice") {
            let made = choice_for_all(&mut self.b, words, self.said.rows, &args)?;
            self.of_length(OperatorInput::Rows(made), len)?
        } else if (self.ranks.by_rank, id) == (true, "coral/routed-choice") {
            let made = routed_choice_for_all(&mut self.b, words, self.said.rows, &args)?;
            self.of_length(OperatorInput::Rows(made), len)?
        } else {
            self.operator((id, words), self.said.rows, len, args)?
        };
        Ok(match bits_of {
            None => Made::Numbers(value),
            Some(format) => Made::Moved {
                bits: value,
                format,
                computed_on: None,
            },
        })
    }

    /// A node over values that the program has for the rows of a table alone: made for these too.
    fn for_named(
        &mut self,
        node: &BodyNodeWire,
        (id, words, len): (&str, &[u64], u64),
        named: Closing,
    ) -> Result<Made, EmitError> {
        let (mut args, bits_of) = self.operands(id, &node.args)?;
        if is_choice(id) || bits_of.is_some() {
            let why = "an operator that is not made for some rows alone";
            return Err(self.unit.no(why));
        }
        let (whole, before) = (args.clone(), self.b.notes_made());
        self.of_named(node, &mut args, named)?;
        let value = self.operator((id, words), named.many, len, args)?;
        self.tell_named((node, &whole), (id, words, len), (named, value, before))?;
        self.named.insert(self.body.len(), named);
        Ok(Made::Numbers(value))
    }

    /// A weight as the matrix that its operator reads, where it stands in an array of another
    /// shape, as a part of one or as a list.
    fn as_matrix(&mut self, weight: &mut OperatorInput, shape: [u64; 2]) -> Result<(), EmitError> {
        if let OperatorInput::Flat(v) = *weight {
            if self.b.shape(v) != shape {
                *weight = OperatorInput::Flat(self.b.reshape(v, &shape)?);
            }
        }
        Ok(())
    }

    /// The value of an operator, `len` numbers an item of so many `rows`.
    fn operator(
        &mut self,
        (id, words): (&str, &[u64]),
        rows: u64,
        len: u64,
        args: Vec<OperatorInput>,
    ) -> Result<OperatorInput, EmitError> {
        let unit = self.unit;
        let unknown = || EmitError::Operator {
            unit: unit.number,
            id: id.into(),
        };
        let shared = |a: &OperatorInput| matches!(a, OperatorInput::Flat(_));
        if is_choice(id) && !args.iter().all(shared) && self.for_the_picks() {
            let made = on_this_chip(&mut self.b, id, words, rows, &args)?;
            return self.of_length(OperatorInput::Rows(made.ok_or_else(unknown)?), len);
        }
        if args.is_empty() || !args.iter().all(shared) {
            let made = operator_for(&mut self.b, self.calls.norms(), id, words, rows, &args)?;
            return self.of_length(OperatorInput::Rows(made.ok_or_else(unknown)?), len);
        }
        // Nothing of it is an item's own: it is computed once, as if for one item.
        let mut once = vec![];
        for a in args {
            let (OperatorInput::Flat(x) | OperatorInput::Rows(x)) = a;
            let all = self.b.shape(x).iter().product();
            once.push(OperatorInput::Rows(self.b.reshape(x, &[1, all])?));
        }
        let x = operator_for(&mut self.b, self.calls.norms(), id, words, 1, &once)?
            .ok_or_else(unknown)?;
        self.of_length(OperatorInput::Rows(x), len)?;
        Ok(OperatorInput::Flat(self.b.reshape(x, &[len])?))
    }

    /// A node to which every chip has given its part, or whose words name the chip's part.
    fn across(&mut self, at: usize, does: Does, node: &BodyNodeWire) -> Result<Made, EmitError> {
        let (unit, chips) = (self.unit, self.mesh.chips);
        let op = unit.operator(node.op)?;
        let words = &op.attributes[..];
        let other = "a part that is no row an item";
        // A join of values that the chips have for the rows of a table alone is one for these rows.
        let named = self.named_by(node)?;
        let for_some = "an operator that is not made for some rows alone";
        if named.is_some() && does != Does::Gather {
            return Err(unit.no(for_some));
        }
        let rows = named.map_or(self.said.rows, |n| n.many);
        let own = |of: OperatorInput| match of {
            OperatorInput::Rows(x) => Ok(x),
            OperatorInput::Flat(_) => Err(unit.no(other)),
        };
        let first = node.args.first().ok_or_else(|| unit.no(other))?;
        // What only moves numbers moves the bits that they are, where they stand in an array of
        // integers.
        let mut bits_of = None;
        let made = match (does, words) {
            (Does::Gather, _) => {
                let x = match self.in_bits(first)? {
                    Some((x, format)) => {
                        bits_of = Some(format);
                        x
                    }
                    None => self.value(first)?,
                };
                let before = self.b.notes_made();
                let x = own(x)?;
                let made = if named.is_none() && exchange::is_long(&self.b, x) {
                    exchange::all_of(&mut self.b, x, chips)?
                } else {
                    dense::parts_in_order(&mut self.b, words, rows, x)?
                };
                if let Some(named) = named {
                    if bits_of.is_some() {
                        return Err(unit.no(for_some));
                    }
                    let long = self.length(node)?;
                    self.tell_joined((&op.id, words, long), (first, named), (made, before))?;
                    self.named.insert(at, named);
                }
                made
            }
            (Does::CutOfAll, [1, _, _, _]) => {
                // Every chip has made the value for itself, or one of them has: the first chip's
                // bits are what all go on with.
                let x = own(self.value(first)?)?;
                let x = exchange::first_chips(&mut self.b, x)?;
                exchange::own_run(&mut self.b, x, chips)?
            }
            (Does::Sum, _) => {
                let x = own(self.value(first)?)?;
                if self.one_sums.waits(self.body.len()) {
                    let [_, _, format] = words else {
                        return Err(unit.no("a sum over the chips with other words than it has"));
                    };
                    let format = dense::format("add", *format)?;
                    return Ok(Made::Part(self.b.convert(x, format)?));
                }
                if self.dealt.nodes[at] {
                    self.sum_shared_out(words, x)?
                } else {
                    dense::sum_over_chips(&mut self.b, words, self.said.rows, x)?
                }
            }
            (Does::Choose, _) => {
                // The chip's own list: the best of all are found by counting with the others.
                let x = own(self.value(first)?)?;
                choice_by_scores(&mut self.b, words, self.said.rows, x)?
            }
            (Does::OwnRows, [places, rows, width, _]) => {
                // Counted from the chip's first row. A number of another chip's rows names none
                // here, and its place is zeros.
                let table = node.args.get(1).ok_or_else(|| unit.no(other))?;
                let table = match self.in_bits(table)? {
                    Some((x, format)) => {
                        bits_of = Some(format);
                        x
                    }
                    None => self.value(table)?,
                };
                let OperatorInput::Flat(table) = table else {
                    return Err(unit.no("a lookup in something other than a table"));
                };
                let x = own(self.value(first)?)?;
                let table = self.b.reshape(table, &[*rows, *width])?;
                let words = [*places, *rows, *width];
                dense::lookup_in_part(&mut self.b, words, self.said.rows, (x, table))?
            }
            (Does::OwnRun, _) => {
                let x = match self.in_bits(first)? {
                    Some((x, format)) => {
                        bits_of = Some(format);
                        x
                    }
                    None => self.value(first)?,
                };
                let firsts = &self.ranks.firsts[&at];
                dense::own_run(&mut self.b, words, self.said.rows, own(x)?, firsts)?
            }
            (Does::OwnPart, _) if op.id == "coral/block-scores" => {
                self.block_scores(words, &node.args)?
            }
            (Does::OwnPart, _) if op.id == "coral/entries-of-part" => {
                self.entries_of_part(words, &node.args)?
            }
            (Does::OwnPart, _) if op.id == EXPERTS_OF_BYTES => {
                self.experts_of_bytes(words, &node.args)?
            }
            // Another such node has no reader.
            (Does::OwnPart, _) => {
                return Err(EmitError::Operator {
                    unit: unit.number,
                    id: op.id.clone(),
                })
            }
            _ => return Err(unit.no("an operator across the chips with other words than it has")),
        };
        let len = self.length(node)?;
        let value = self.of_length(OperatorInput::Rows(made), len)?;
        Ok(match bits_of {
            None => Made::Numbers(value),
            Some(format) => Made::Moved {
                bits: value,
                format,
                computed_on: None,
            },
        })
    }

    /// How long the contract says that a node's value is.
    fn length(&self, node: &BodyNodeWire) -> Result<u64, EmitError> {
        let len = node.len.words.is_empty().then(|| number(&node.len.linear));
        let len = len.flatten().and_then(|n| u64::try_from(n).ok());
        len.ok_or_else(|| self.unit.no("a value of no fixed length"))
    }

    /// `value`, whose rows have to be as long as the contract says.
    fn of_length(&self, value: OperatorInput, len: u64) -> Result<OperatorInput, EmitError> {
        let OperatorInput::Rows(x) = value else {
            return Ok(value);
        };
        if self.b.shape(x).get(1).copied().unwrap_or(0) == len {
            Ok(value)
        } else {
            Err(self
                .unit
                .no("a value of another length than its operator gives"))
        }
    }

    /// The half of a pool that an operand of an attention reads: which pool, by which tables and up
    /// to which position, which half, and the rows of the program's own that follow.
    fn half<'o>(&self, o: &'o OperandWire) -> Result<Half<'a, 'o>, EmitError> {
        let other = "an attention over something other than the keys and the values of one pool";
        let other = || self.unit.no(other);
        let (port, own) = match o {
            OperandWire::Extended {
                init,
                body,
                count,
                own,
            } => {
                self.unit.up_to_reader(own)?;
                (*init as usize, Some((*body, count)))
            }
            _ => match self.unit.source(o, self.body.len())? {
                Source::Port(i) => (i, None),
                Source::Body(_) => return Err(other()),
            },
        };
        let port = self.ranks.ports.get(port).copied().flatten();
        match &self.said.reads[port.ok_or_else(other)?] {
            Reads::Pool {
                buffer,
                half,
                tables,
                ends,
                ..
            } => Ok(((*buffer, tables, *ends), *half, own)),
            Reads::Numbers { .. }
            | Reads::Fed { .. }
            | Reads::State { .. }
            | Reads::Kept(_)
            | Reads::Scaled(_)
            | Reads::PictureRows { .. }
            | Reads::Nothing => Err(other()),
        }
    }

    /// The words of an attention whose members are those that `tables` give a row. Where they are
    /// the last of a window the program has to leave the others out, whether the operator's own
    /// words name that window or none, since a row is given those that it sees and no other.
    fn words_within(
        &self,
        id: &str,
        words: &[u64],
        tables: &Tables,
        ends: Ends,
    ) -> Result<Vec<u64>, EmitError> {
        // The scaled one has the divisor behind the words of the other.
        let long = if id == "coral/attention" { 8 } else { 9 };
        if words.len() != long {
            return Err(self.unit.no("an attention with other words than it has"));
        }
        let mut words = words.to_vec();
        // A window as long as the most that a row sees, its picture with it, leaves out nothing.
        let whole = |size: u64| matches!(ends, Ends::OfItsGroup { span, .. } if span == size);
        if let Some(window) = tables.window.filter(|w| !whole(w.size)) {
            match (words[4], words[5]) {
                (0 | 1, 0) => {}
                (2, size) if size == window.size => {}
                _ => {
                    return Err(self.unit.no(
                        "an attention whose window is another than that of the positions that it is given",
                    ))
                }
            }
            (words[4], words[5]) = (2, window.size);
        }
        Ok(words)
    }

    /// Whether the next node of the body is a choice of which only chip 0's is wanted: it goes to
    /// the picks that lie there and to nothing else.
    fn for_the_picks(&self) -> bool {
        let (unit, said) = (self.unit, self.said);
        let at = self.body.len();
        let is = |o: &OperandWire| matches!(o, OperandWire::Body(j) if *j as usize == at);
        let picks = said.stores.iter().filter(|s| said.picks.contains_key(&s.0));
        let kept: Vec<usize> = picks
            .flat_map(|s| match &s.1 {
                Stores::Whole(p) | Stores::Part(p) => p.iter().map(|p| p.output).collect(),
                _ => vec![],
            })
            .collect();
        let mut outputs = unit.contract.outputs.iter().enumerate();
        let read = unit.contract.body.iter().flat_map(|n| &n.args).any(is);
        !kept.is_empty() && !read && outputs.all(|(i, o)| !is(&o.source) || kept.contains(&i))
    }

    /// The token that each item takes in: the host's, or the last step's pick that lies on the
    /// chips.
    fn feed_word(
        &mut self,
        words: &[u64],
        args: &[OperandWire],
    ) -> Result<OperatorInput, EmitError> {
        let (unit, said) = (self.unit, self.said);
        let other = || unit.no("a token that is not the host's or the last step's pick");
        let [leaf, fed] = args else {
            return Err(other());
        };
        let Source::Port(i) = unit.source(fed, self.body.len())? else {
            return Err(other());
        };
        let own = self.ranks.ports[i].ok_or_else(other)?;
        let Reads::Fed { buffer, at, has } = &said.reads[own] else {
            return Err(other());
        };
        let leaf = self.each(leaf)?;
        let picks = self.port(*buffer, at)?;
        let OperatorInput::Rows(picks) = picks else {
            return Err(unit.no("tokens that are the same for every item"));
        };
        let has = self.index(*has, said.rows)?;
        let made = dense::feed_word(&mut self.b, words, said.rows, (leaf, picks, has))?;
        Ok(OperatorInput::Rows(made))
    }

    /// The first operator of a model that takes pictures: each item's token's row of the table,
    /// scaled, or the row of the kept picture that it stands for, bit by bit as it is. Its rows are
    /// the words behind the vocabulary's last, which is right for one kept picture alone: a buffer
    /// that holds more or less than one is refused. Nothing is proved of the text that comes of it;
    /// that it does what the contract says (`embeds_auxiliary`) is believed.
    fn word_or_picture(
        &mut self,
        words: &[u64],
        args: &[OperandWire],
    ) -> Result<OperatorInput, EmitError> {
        let (unit, said) = (self.unit, self.said);
        let other = || unit.no("a first operator of other words or operands than it has");
        let (&[_, width, _, _, places, _], [word, table, picture]) = (words, args) else {
            return Err(other());
        };
        let Source::Port(i) = unit.source(picture, self.body.len())? else {
            return Err(other());
        };
        let own = self.ranks.ports[i].ok_or_else(other)?;
        let picture = match &said.reads[own] {
            Reads::Nothing => None,
            Reads::PictureRows { buffer } => {
                let array = unit.array(*buffer)?;
                if array.element != Element::U16 || unit.total(*buffer)? != places * width {
                    return Err(unit.view(*buffer)(
                        "kept pictures that are not one, or not whole numbers of 16 bits",
                    ));
                }
                let x = self.input(*buffer)?;
                Some(self.b.reshape(x, &[places, width])?)
            }
            _ => return Err(other()),
        };
        let given = (self.each(word)?, self.for_all(table)?, picture);
        let made = dense::word_or_picture(&mut self.b, words, said.rows, given)?;
        Ok(OperatorInput::Rows(made))
    }

    /// The pool of which `of` are the two runs of each position, the tables that say which
    /// positions a row reads, and the store of the step's rows where the runs go on with them.
    fn asked_pool<'o>(&self, of: [&'o OperandWire; 2]) -> Result<AskedPool<'a>, EmitError> {
        let unit = self.unit;
        let other = "an attention over something other than the keys and the values of one pool";
        let [keys, values] = of;
        let ((over, first, own_keys), (also, second, own_values)) =
            (self.half(keys)?, self.half(values)?);
        if (over, first, second) != (also, 0, 1) {
            return Err(unit.no(other));
        }
        let (pool, tables, ends) = over;
        let stores = match (ends, own_keys, own_values) {
            (Ends::AtItsOwn | Ends::OfItsGroup { .. }, None, None) => None,
            (Ends::BeforeTheStep, Some(keys), Some(values)) => {
                Some(self.stores_own_rows(pool, tables, [keys, values])?)
            }
            _ => {
                return Err(unit.view(pool)(
                    "an attention that has its step's rows twice or not at all",
                ))
            }
        };
        Ok((pool, tables, ends, stores))
    }

    /// That pool as the program has it: where the step's rows belong to it, with them.
    fn over_a_pool(
        &mut self,
        (pool, tables, ends, stores): AskedPool<'_>,
    ) -> Result<KeyValuePages, EmitError> {
        let unit = self.unit;
        let requests = unit.array(tables.lens)?.shape[0];
        let pages = self.input(tables.pages)?;
        let kept = match stores {
            None => self.input(pool)?,
            // The first attention over a pool puts the rows there; the others find them.
            Some(stores) => self.left(pool, stores, unit.array(pool)?)?,
        };
        self.b.never_cast(kept);
        Ok(KeyValuePages {
            pool: kept,
            pages: self.part(pages, 0, 0, requests)?,
            lens: self.input(tables.lens)?,
            starts: self.input(tables.starts)?,
            high: match ends {
                Ends::OfItsGroup { high, rows, .. } => Some(Pictures {
                    high: self.input(high)?,
                    rows,
                }),
                Ends::AtItsOwn | Ends::BeforeTheStep => None,
            },
        })
    }

    /// The attention of a query, a row an item, over the two halves of a pool.
    fn attention(
        &mut self,
        id: &str,
        words: &[u64],
        args: &[OperandWire],
    ) -> Result<OperatorInput, EmitError> {
        let unit = self.unit;
        let other = "an attention over something other than the keys and the values of one pool";
        let other = || unit.no(other);
        let [query, keys, values] = args else {
            return Err(other());
        };
        let asked = self.asked_pool([keys, values])?;
        let OperatorInput::Rows(queries) = self.value(query)? else {
            return Err(other());
        };
        let within = self.words_within(id, words, asked.1, asked.2);
        // Words that do not fit are told below, behind the store.
        if let ((pool, tables, _, Some(stores)), Ok(words)) = (asked, &within) {
            if let Some(made) = self.storing(words, queries, (pool, stores), tables)? {
                return Ok(OperatorInput::Rows(made));
            }
        }
        let over = self.over_a_pool(asked)?;
        // It reads the pool alone, so the pool that comes back is the one that went in.
        let words = within?;
        let (made, _) = pages::attend(&mut self.b, &words, queries, over, self.calls)?;
        Ok(OperatorInput::Rows(made))
    }

    /// The attention over the pool `buffer` and the step's store in it as ONE call, where a kernel
    /// does both and the pool has not been stored yet. The caller has read in the launch's facts
    /// that a row's slot is its place ([`Program::stores_own_rows`]); that each row is a request's,
    /// by which the kernel finds it, and that the lists and lengths by which it makes addresses are
    /// of the pool, is asked here. `None`: nothing was written, and the two go one behind the
    /// other.
    fn storing(
        &mut self,
        words: &[u64],
        queries: Val,
        (buffer, stores): (BufferIxWire, &Stores),
        tables: &Tables,
    ) -> Result<Option<Val>, EmitError> {
        let (unit, rows) = (self.unit, self.said.rows);
        let Stores::Pool {
            keys,
            values,
            slots,
            ..
        } = stores
        else {
            return Ok(None);
        };
        if self.pools.contains_key(&buffer) {
            return Ok(None);
        }
        let array = unit.array(buffer)?;
        let (pool, pages) = (self.input(buffer)?, self.input(tables.pages)?);
        let requests = unit.array(tables.lens)?.shape[0];
        let Some(listed) = self.b.shape(pages).get(1).copied() else {
            return Ok(None);
        };
        let sizes = [requests, listed];
        let call = pages::storing_call(&self.b, words, (rows, pool), sizes, self.calls)?;
        let Some(call) = call else {
            return Ok(None);
        };
        self.has_requests_for_rows(buffer, sizes, tables)?;
        let format = if array.element == Element::U32 {
            Element::F32
        } else {
            Element::Bf16
        };
        let keys = self.output(*keys, format, format)?;
        let values = self.output(*values, format, format)?;
        self.b.never_cast(pool);
        let over = KeyValuePages {
            pool,
            pages: self.part(pages, 0, 0, requests)?,
            lens: self.input(tables.lens)?,
            starts: self.input(tables.starts)?,
            high: None,
        };
        let new = [keys, values, self.input(slots.table)?];
        let (made, left) = pages::attend_and_keep(&mut self.b, call, words, queries, new, over)?;
        self.pools.insert(buffer, left);
        Ok(Some(made))
    }

    /// An operand that each item has its own of.
    fn each(&mut self, o: &OperandWire) -> Result<Val, EmitError> {
        match self.value(o)? {
            OperatorInput::Rows(x) => Ok(x),
            OperatorInput::Flat(_) => Err(self.unit.no("rows that are the same for every item")),
        }
    }

    /// An operand that is the same for all items.
    fn for_all(&mut self, o: &OperandWire) -> Result<Val, EmitError> {
        match self.value(o)? {
            OperatorInput::Flat(x) => Ok(x),
            OperatorInput::Rows(_) => Err(self.unit.no("a weight that each item has its own of")),
        }
    }

    /// A recurrent layer's step: what its rows read of the memory. The two stores that it leaves
    /// wait for the end.
    fn recurrent(&mut self, step: &Step) -> Result<OperatorInput, EmitError> {
        let [write, forget] = &step.gates;
        let [rate, bias] = &step.rates;
        let rows = self.each(&step.rows)?;
        let weight = self.for_all(&step.weight)?;
        let [write, forget] = [self.each(write)?, self.each(forget)?];
        let [rate, bias] = [self.for_all(rate)?, self.for_all(bias)?];
        let [store, memory] = [self.input(step.stores[0])?, self.input(step.stores[1])?];
        let runs = StateTables {
            starts: self.input(step.from.starts)?,
            from: self.input(step.from.from)?,
            to: self.input(step.to)?,
            has: self.input(step.from.has)?,
        };
        let &[channels, taps, _] = &step.conv[..] else {
            return Err(self.unit.no("a recurrent layer without its sizes"));
        };
        let kept = recurrent::taken(&mut self.b, store, runs)?;
        let requests = self.b.shape(kept)[0];
        // A unit of the store may stand there in another shape, with the same bits.
        let kept = recurrent::shaped(&mut self.b, kept, &[requests, taps, channels])?;
        let layer = recurrent::Layer {
            conv: &step.conv,
            delta: &step.delta,
            rows,
            weight,
            gates: [write, forget, rate, bias],
            kept,
            memory,
            runs,
        };
        let (made, [left, memory]) = recurrent::layer(&mut self.b, &layer, self.calls)?;
        let store = recurrent::put(&mut self.b, store, runs, left)?;
        self.states.insert(step.stores[0], store);
        self.states.insert(step.stores[1], memory);
        Ok(OperatorInput::Rows(made))
    }

    /// The sum over the experts that a row takes, of which each chip has a part of the inner width:
    /// node `at`, whose parts are added up over the chips behind the weights.
    fn routed(&mut self, at: usize, sum: &RoutedSum) -> Result<Made, EmitError> {
        let (sizes, of) = self.routed_of(at, sum)?;
        if self.one_sums.waits(at) {
            let experts = ChipExperts {
                gate_up: of.gate_up,
                down: of.down,
            };
            let own = routed_part(&mut self.b, of.x, of.ids, of.weights, experts)?;
            return Ok(Made::Part(own));
        }
        let made = noted_sum(&mut self.b, sizes, of)?;
        self.found_inside(made, (sizes, of), &sum.roles);
        Ok(Made::Numbers(OperatorInput::Rows(made)))
    }

    /// The counts and the values of a routed sum, whose last node is node `at`.
    fn routed_of(
        &mut self,
        at: usize,
        sum: &RoutedSum,
    ) -> Result<(RoutedCounts, RoutedOperands), EmitError> {
        if !self.ranks.everyones[at] {
            let own = "experts whose parts are added up over the chips and then weighed by weights that each chip has a copy of its own of";
            return Err(self.unit.no(own));
        }
        let [x, ids, weights] = [&sum.x, &sum.ids, &sum.weights].map(|o| self.each(o));
        let [x, ids, weights] = [x?, ids?, weights?];
        let [routed, chosen, width, inner, format] = sum.sizes;
        let sizes = RoutedCounts {
            rows: self.said.rows,
            experts: routed,
            chosen,
            width,
            inner,
            format,
        };
        let of = RoutedOperands {
            x,
            ids,
            weights,
            gate_up: self.input(sum.gate_up)?,
            down: self.input(sum.down)?,
        };
        Ok((sizes, of))
    }

    /// Writes down that these nodes stand inside the sum `made`, each as what it is there.
    fn found_inside(
        &mut self,
        made: Val,
        (sizes, of): (RoutedCounts, RoutedOperands),
        roles: &[(usize, RoutedRole)],
    ) {
        for (node, role) in roles {
            let place = InsideGroup {
                role: *role,
                sizes,
                of,
            };
            self.between.insert(*node, (made, place));
        }
    }

    /// The token of each row, from logits of which every chip has a part: the chips share the rows,
    /// or each finds the largest of its part where nobody draws.
    fn shared_choice(
        &mut self,
        node: &BodyNodeWire,
        of: &Choice,
    ) -> Result<OperatorInput, EmitError> {
        let words = &self.unit.operator(node.op)?.attributes[..];
        if let Some(tokens) = self.greedy(words, [&of.part, &of.settings], self.mesh.chips)? {
            return self.of_length(tokens, self.length(node)?);
        }
        let part = self.each(&of.part)?;
        let [settings, position] = [&of.settings, &of.position].map(|o| self.each(o));
        let more = [settings?, position?];
        let rows = self.said.rows;
        let tokens = dense::by_shared_rows(&mut self.b, words, rows, part, more)?;
        self.of_length(OperatorInput::Rows(tokens), self.length(node)?)
    }

    /// [`Program::routed`] with the shared expert, by the gate that came from chip 0.
    fn gated(&mut self, at: usize, sum: &GatedSum) -> Result<OperatorInput, EmitError> {
        let gate = match self.came.remove(&sum.score) {
            Some(gate) => gate,
            None => {
                let (x, share) = self.gate_of(sum)?;
                gate_for_all(&mut self.b, x, share)?
            }
        };
        let share = self.for_all(&sum.share)?;
        let (sizes, of) = self.routed_of(at, &sum.routed)?;
        let (made, by) = noted_with_the_shared(&mut self.b, sizes, of, share, gate)?;
        let beside = |(node, part): &(usize, _)| (*node, RoutedRole::Beside(*part, by));
        let mut roles: Vec<_> = sum.roles.iter().map(beside).collect();
        roles.extend(&sum.routed.roles);
        self.found_inside(made, (sizes, of), &roles);
        Ok(OperatorInput::Rows(made))
    }

    /// The rows and the line of weights that the shared expert's gate is made of.
    fn gate_of(&mut self, sum: &GatedSum) -> Result<(Val, Val), EmitError> {
        Ok((self.each(&sum.routed.x)?, self.for_all(&sum.share)?))
    }

    /// A value that an output stores, a row an item.
    fn a_row_each(&mut self, value: OperatorInput) -> Result<Val, EmitError> {
        let said = self.said;
        match value {
            OperatorInput::Rows(x) => Ok(x),
            OperatorInput::Flat(x) => {
                let all = self.b.shape(x).iter().product();
                let x = self.b.reshape(x, &[all])?;
                self.b.broadcast(x, &[said.rows, all], &[1])
            }
        }
    }

    /// The value of output `at`, a row an item, as numbers of `format` in an array of `element`.
    fn output(&mut self, at: usize, format: Element, element: Element) -> Result<Val, EmitError> {
        let unit = self.unit;
        let said = self.said;
        let source = &unit.contract.outputs[at].source;
        let of_port = match self.source(source)? {
            Source::Port(i) => Some(i),
            Source::Body(_) => None,
        };
        let moved = self.in_bits(source)?.filter(|_| of_port.is_none());
        let value = match (of_port, moved) {
            (Some(i), _) => self.kept(i)?,
            (None, Some((bits, _))) => bits,
            (None, None) => self.value(source)?,
        };
        let x = self.a_row_each(value)?;
        let has = match (of_port.map(|i| &said.reads[i]), moved) {
            (Some(Reads::Numbers { format, .. }), _) => *format,
            (_, Some((_, format))) => format,
            _ => self.b.element(x),
        };
        // A copy of a port keeps its bits, which is what the contract asks of it and what is proved
        // (`proofs/copies.rs`). No served plan has one in another format.
        if of_port.is_some() && has != format {
            return Err(unit.no("a copy of a port into another format"));
        }
        // Integers are the numbers that they are in every format; of the others only the wider one
        // has all of the narrower. What was only moved is stored as the bits that it is.
        let same = has == format || is_integer(has) && is_integer(format);
        let computed = of_port.is_none() && moved.is_none();
        let wider = computed && (has, format) == (Element::Bf16, Element::F32);
        if !same && !wider {
            return Err(unit.no("a value that is stored in a format it was not made in"));
        }
        // A copy stays in the bits that it came in.
        if of_port.is_some() {
            return Ok(x);
        }
        let x = if moved.is_some() {
            x
        } else {
            self.b.convert(x, format)?
        };
        self.bits(x, element)
    }

    /// The new columns of a buffer, in the element of the array that it is left with.
    fn piece(
        &mut self,
        buffer: BufferIxWire,
        p: &Piece,
        element: Element,
    ) -> Result<Val, EmitError> {
        let unit = self.unit;
        let x = self.output(p.output, p.format, element)?;
        if self.b.shape(x)[1] == p.at.count {
            Ok(x)
        } else {
            Err(unit.view(buffer)(
                "a value of another length than its place",
            ))
        }
    }

    /// The rows of an array of which every number is new, by its columns.
    fn whole(
        &mut self,
        buffer: BufferIxWire,
        pieces: &[Piece],
        array: &ProgramArrayWire,
    ) -> Result<Val, EmitError> {
        let unit = self.unit;
        let rows = as_rows(array, pieces[0].at.width);
        rows.map_err(unit.view(buffer))?;
        let element = array.element;
        let mut parts = vec![];
        for p in pieces {
            parts.push(self.piece(buffer, p, element)?);
        }
        let x = match parts[..] {
            [x] => x,
            _ => self.b.concatenate(&parts, 1)?,
        };
        let own = self.mesh.on_chip(0, &[array])?;
        self.b.reshape(x, &own[0].1.shape)
    }

    /// An array of which some columns of some rows are new, and everything else the bits that were
    /// there.
    fn partly(&mut self, buffer: BufferIxWire, pieces: &[Piece]) -> Result<Val, EmitError> {
        let unit = self.unit;
        let said = self.said;
        let Columns { width, row, .. } = pieces[0].at;
        let old = self.as_rows(buffer, width)?;
        let (rows, element) = (said.rows, self.b.element(old));
        let band = self.part(old, 0, row, rows)?;
        let (mut line, mut at) = (vec![], 0);
        for p in pieces {
            if p.at.first > at {
                line.push(self.part(band, 1, at, p.at.first - at)?);
            }
            let x = self.piece(buffer, p, element)?;
            line.push(x);
            at = p.at.first + p.at.count;
        }
        if at < width {
            line.push(self.part(band, 1, at, width - at)?);
        }
        let mut all = vec![];
        if row > 0 {
            all.push(self.part(old, 0, 0, row)?);
        }
        all.push(match line[..] {
            [x] => x,
            _ => self.b.concatenate(&line, 1)?,
        });
        let end = self.b.shape(old)[0];
        if row + rows < end {
            all.push(self.part(old, 0, row + rows, end - row - rows)?);
        }
        let x = match all[..] {
            [x] => x,
            _ => self.b.concatenate(&all, 0)?,
        };
        let shape = unit.array(buffer)?.shape.clone();
        self.b.reshape(x, &shape)
    }

    /// The bytes of the step's rows where `pieces` are rows kept in codes, else `None`. The codes
    /// and their powers of two are two nodes of one row and one rounding. Whether a number of it is
    /// none is asked of that whole row, also of the numbers that a slice in front of the rounding
    /// leaves to another node.
    fn in_codes(
        &mut self,
        buffer: BufferIxWire,
        pieces: &[RowPiece],
    ) -> Result<Option<Coded>, EmitError> {
        let unit = self.unit;
        let no = unit.view(buffer);
        let of = |kind| pieces.iter().find(|p| p.kind == kind).map(|p| p.output);
        let (Some(codes), Some(scales)) = (of(Kept::Codes), of(Kept::Scales)) else {
            return Ok(None);
        };
        let made = unit.contract.body.len();
        let node = |output: usize| match unit.source(&unit.contract.outputs[output].source, made)? {
            Source::Body(at) => Ok(&unit.contract.body[at]),
            Source::Port(_) => Err(no("bytes of a row that the program does not round itself")),
        };
        let (one, other) = (node(codes)?, node(scales)?);
        let (rounds, scaled) = (unit.operator(one.op)?, unit.operator(other.op)?);
        let both = rounds.id == "coral/mx-codes" && scaled.id == "coral/mx-scales";
        if !both || rounds.attributes != scaled.attributes || one.args != other.args {
            return Err(no(
                "codes and powers of two that are not of one rounding of one row",
            ));
        }
        let [rounded] = &one.args[..] else {
            return Err(no("a rounding of more than one row"));
        };
        let whole = match unit.source(rounded, made)? {
            Source::Body(at) => match &unit.contract.body[at] {
                cut if unit.operator(cut.op)?.id == "coral/slice" => cut.args.first(),
                _ => None,
            },
            Source::Port(_) => None,
        };
        let row = self.value(whole.unwrap_or(rounded))?;
        let row = self.a_row_each(row)?;
        let [codes, scales] = [codes, scales].map(|at| &unit.contract.outputs[at].source);
        let codes = self.value(codes)?;
        let codes = self.a_row_each(codes)?;
        let scales = self.value(scales)?;
        let scales = self.a_row_each(scales)?;
        coded(&mut self.b, codes, scales, row).map(Some)
    }

    /// An array of rows with some numbers of each row of the step at the row's slot. It is stored
    /// once, and whoever reads the array behind the step's store has it from here.
    fn rows_kept(
        &mut self,
        buffer: BufferIxWire,
        (pieces, wide): (&[RowPiece], u64),
        to: &Places,
        element: Element,
    ) -> Result<Val, EmitError> {
        if let Some(left) = self.pools.get(&buffer) {
            return Ok(*left);
        }
        let unit = self.unit;
        let bytes = self.in_codes(buffer, pieces)?;
        let mut new = vec![];
        for p in pieces {
            let numbers = match (p.kind, bytes) {
                (Kept::Numbers(format), _) => self.output(p.output, format, element)?,
                (Kept::Codes, Some(made)) => made.codes,
                (Kept::Codes, None) => {
                    let codes = self.value(&unit.contract.outputs[p.output].source)?;
                    let codes = self.a_row_each(codes)?;
                    codes_alone(&mut self.b, codes)?
                }
                (Kept::Scales, Some(made)) => made.scales,
                // It stands behind the others, so there is one.
                (Kept::Filling, _) => {
                    let beside = new.first().map(|p: &rows_left::Piece| p.numbers);
                    let no = || unit.view(buffer)("a row of zeros alone");
                    let beside = beside.ok_or_else(no)?;
                    let (rows, of) = (self.b.shape(beside)[0], self.b.element(beside));
                    self.b.constant(Number::Int(0), of, &[rows, p.count])?
                }
                (_, None) => return Err(unit.view(buffer)("bytes of a row that has no codes")),
            };
            if self.b.shape(numbers)[1] != p.count {
                let other = "a value of another length than its place";
                return Err(unit.view(buffer)(other));
            }
            let first = p.first;
            new.push(rows_left::Piece { first, numbers });
        }
        let places = self.input(to.slots.table)?;
        let places = self.part(places, 0, 0, self.said.rows)?;
        let mut named =
            (pieces.iter()).map(|p| self.named_rows(&unit.contract.outputs[p.output].source));
        let by = named.next().flatten();
        if !named.all(|c| c == by) {
            return Err(unit.view(buffer)(
                "a row of which some parts are made for other rows",
            ));
        }
        let places = match (by, to.block) {
            (None, 1) => places,
            (None, block) => entries_ended(&mut self.b, places, block)?,
            (Some(by), 1) => self.named_places(places, by)?,
            // The same calls in the same order, with a note of what they make.
            (Some(by), block) => {
                let which = self.input(by.which)?;
                ended_places(&mut self.b, places, which, block)?
            }
        };
        let pool = self.input(buffer)?;
        let to = rows_left::Rows {
            pool,
            wide,
            places,
            pieces: &new,
        };
        let left = rows_left::rows_left(&mut self.b, to)?;
        self.pools.insert(buffer, left);
        Ok(left)
    }

    /// What one buffer of chip 0 is left with.
    fn left(
        &mut self,
        buffer: BufferIxWire,
        stores: &Stores,
        array: &ProgramArrayWire,
    ) -> Result<Val, EmitError> {
        let said = self.said;
        let (keys, values, slots, apart) = match stores {
            Stores::Whole(pieces) => return self.whole(buffer, pieces, array),
            Stores::Part(pieces) => return self.partly(buffer, pieces),
            Stores::Rows { pieces, wide, to } => {
                return self.rows_kept(buffer, (pieces, *wide), to, array.element)
            }
            Stores::State { .. } => {
                let none = "a store of states that no step of a recurrent layer makes";
                let left = self.states.get(&buffer).copied();
                return left.ok_or_else(|| self.unit.view(buffer)(none));
            }
            Stores::Pool {
                keys,
                values,
                slots,
                apart,
                ..
            } => (*keys, *values, slots, *apart),
        };
        if let Some(left) = self.pools.get(&buffer) {
            return Ok(*left);
        }
        let kept = array.element;
        let format = if kept == Element::U32 {
            Element::F32
        } else {
            Element::Bf16
        };
        let keys = self.output(keys, format, kept)?;
        let values = self.output(values, format, kept)?;
        let table = self.input(slots.table)?;
        let pool = self.input(buffer)?;
        let once = apart && self.calls.promises_that_places_differ();
        let left = if positions_of(&array.shape).is_some() {
            let slots = self.part(table, 0, 0, said.rows)?;
            self.keep_latents(buffer, stores, pool, slots, [keys, values], once)?
        } else {
            let at = (table, said.rows);
            pages::pool_left(&mut self.b, pool, at, (keys, values), once)?
        };
        self.pools.insert(buffer, left);
        Ok(left)
    }

    /// What the program gives back: on every chip the arrays that lie there, of which chip 0's have
    /// their values here.
    fn finish(mut self) -> Result<NotedModule, EmitError> {
        let (said, unit) = (self.said, self.unit);
        let (mut outputs, mut gives) = (vec![], vec![]);
        for (at, ((buffer, stores), slot)) in said.stores.iter().zip(&said.slots).enumerate() {
            let array = unit.array(*buffer)?.clone();
            let into = match (stores, said.inputs.get(buffer)) {
                (Stores::Whole(_), _) => ProgramResultWire::Fresh(*slot),
                (_, Some(i)) => ProgramResultWire::InPlace(*i),
                (_, None) => return Err(unit.no_array(*buffer)),
            };
            if self.ranks.stores[at] {
                outputs.push(self.left(*buffer, stores, &array)?);
            }
            gives.push(ProgramGivesWire { into, array });
        }
        let picks = said.picks.keys().map(|b| unit.slot(*b));
        let picks: Vec<u32> = picks.collect::<Result<_, _>>()?;
        let made = self.b.finished(outputs, gives)?;
        picks_are_chip_0s(made.module(), &picks).map_err(|why| unit.no(why))?;
        Ok(made)
    }
}
