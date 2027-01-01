//! A unit's contract, read against the arrays of its buffers: what each port reads, what each
//! output stores, and what the program is therefore given and gives back.
use super::dense::{below_all, only_where, stands, stored, Columns, Index, Stands, AT_THE_FIRST_BYTE};
use super::facts::unsaid;
use super::kept_rows::{self, Kept, Places as RowPlaces, RowPiece, RowSizes};
use super::formats::{format_of, format_read, has_one_row_each, has_words, holds, is_its_low_half};
use super::places::{Places, Unplaced};
use super::pool::{self, Ends, SeenRun, Sizes, Slots, Tables, Window};
use super::ranges::most_said;
use super::recurrent;
use super::closing::{self, Closing};
use super::grouped::{self, RowGroups};
use super::kept::{self, By, Holds, KeptRun};
use super::scaled::{self, Scaled};
use super::values::says_places_differ;
use super::view::{number, seen, Not};
use crate::builder::count;
use crate::emit::is_choice;
use crate::emit::latent::positions_of;
use crate::ir::{is_float, Element};
use crate::layout::{as_rows, BufferArrays};
use crate::why::EmitError;
use coral_plan_schema::data::{
    ArgWire, AssertWire, CellWire, DeploymentWire, LinearWire, OpKindWire, RegisteredSpecWire,
    OperandWire, OutputWire, OwnItemsWire, PolicyWire, PortWire, ViewWire, WordWire,
};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::program::{ProgramArrayWire, ProgramPlaceWire, ProgramTakesWire};
use std::collections::{BTreeMap, BTreeSet};

/// The arrays that lie in the place of chip 0's picks on the other chips, by the chip.
pub(super) type Elsewhere = BTreeMap<u32, BufferIxWire>;

/// The operators that move numbers and compute none, each with the first operand whose numbers it
/// moves: a lookup's operand 0 names rows. They work on the bits as an array keeps them, since a
/// chip turns a float that is a denormal into 0.
const MOVES: [(&str, usize); 5] = [
    ("coral/slice", 0),
    ("coral/repeat-slice", 0),
    ("coral/concat", 0),
    ("coral/lookup", 1),
    ("coral/lookup-rows", 1),
];

/// From which operand on operator `id` moves numbers; `None`: it computes some.
pub(super) fn moves_from(id: &str) -> Option<usize> {
    let found = MOVES.iter().find(|m| m.0 == id);
    found.map(|m| m.1)
}

/// What a port reads.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) enum Reads {
    /// Numbers of a format, item by item.
    Numbers {
        /// The buffer.
        buffer: BufferIxWire,
        /// What its bits are read as.
        format: Element,
        /// Which of them each item reads.
        at: Stands,
    },
    /// The pick of an earlier step, one integer, for the items that take their token from there.
    Fed {
        /// The picks.
        buffer: BufferIxWire,
        /// Which of them each item reads: the one that a word of its names.
        at: Stands,
        /// The word that says whether the item reads one: 1, or 0.
        has: Index,
    },
    /// The keys (`half` 0) or the values (1) of a row's request, in a pool.
    Pool {
        /// The pool.
        buffer: BufferIxWire,
        /// Which half.
        half: u64,
        /// Which numbers of a position that is.
        run: SeenRun,
        /// The tables that say which positions.
        tables: Tables,
        /// Up to which one.
        ends: Ends,
    },
    /// A weight whose numbers are codes with scales, which every item reads whole.
    Scaled(Scaled),
    /// A run of numbers of the rows that a row's request has kept.
    Kept(Box<KeptRun>),
    /// The state that a row's request starts from, in a store.
    State {
        /// The store.
        buffer: BufferIxWire,
        /// The tables that say which state.
        from: recurrent::From,
    },
    /// The rows of a kept picture, which the first operator alone reads. Of the port its buffer and
    /// its format are looked at, and **not which places of the buffer it names**: that an item with
    /// the word `vocab + k` reads row `k` of the picture is what the contract says
    /// (`embeds_auxiliary`), and that the text does so is believed.
    PictureRows {
        /// The picture.
        buffer: BufferIxWire,
    },
    /// Nothing: no item has a member. So a step without a picture gives its first operator none.
    Nothing,
}

/// Some columns of a buffer that the unit stores.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Piece {
    /// Which.
    pub at: Columns,
    /// The format of their numbers.
    pub format: Element,
    /// The output of the contract that they are.
    pub output: usize,
}

/// What the unit does to one buffer.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) enum Stores {
    /// Every number of it is new: these columns side by side are its rows.
    Whole(Vec<Piece>),
    /// These columns of its rows are new, in ascending order, and the rest stays.
    Part(Vec<Piece>),
    /// Each row's key and value go to the row's slot of the pool.
    Pool {
        /// The output that is the keys.
        keys: usize,
        /// The one that is the values.
        values: usize,
        /// The slots.
        slots: Slots,
        /// Whether the launch asks what makes the places of all rows differ.
        apart: bool,
        /// Which numbers of a position the keys are, and which the values.
        runs: [SeenRun; 2],
    },
    /// These numbers of each row, side by side and in ascending order, go to the row's slot of an
    /// array of rows, and the rest stays. No two live rows have one slot.
    Rows {
        /// The numbers.
        pieces: Vec<RowPiece>,
        /// How many numbers a position has.
        wide: u64,
        /// Where they go.
        to: RowPlaces,
    },
    /// The state that each request's last row leaves goes to the request's unit of the store.
    State {
        /// The tables that say where.
        to: recurrent::To,
        /// The output that is the state behind a row.
        output: usize,
    },
}

/// The columns of a buffer that a unit stores, or its half of a pool or a state, by the output's
/// number.
enum Stored {
    Columns(Piece),
    Pool(u64, Slots, usize),
    Rows(RowPiece, u64, RowPlaces),
    State(recurrent::To, usize),
}

/// A contract with the arrays of its buffers.
pub(super) struct Unit<'a> {
    /// Its number in the plan.
    pub number: u64,
    /// What its contract says, in which each array is a buffer.
    pub contract: Unplaced,
    /// What its operators and formats are.
    pub policy: &'a PolicyWire,
    /// Of each operator whether the model computes by it or chooses.
    kinds: &'a [OpKindWire],
    arrays: Places<'a>,
    /// The first pointer to each buffer.
    slots: BTreeMap<BufferIxWire, u32>,
}

/// [`stored`] in an array that begins its buffer, also where the step has one item at the most,
/// `alone`: then its numbers are the array's one row. The text stores them whether the item is live
/// or not. The contract of the encoder's last product (`picture_projections_kept`) names that place
/// as written for every number of live items, so what it says of other bytes holds. The proved
/// [`stored`] refuses such an output, and nothing is proved of this one.
fn stored_of_one(
    v: &ViewWire,
    items: &LinearWire,
    total: u64,
    alone: bool,
) -> Result<Columns, Not> {
    match stands(v, items, AT_THE_FIRST_BYTE)? {
        Stands::Shared { first, count } if alone => Ok(Columns {
            width: total,
            row: 0,
            first,
            count,
        }),
        _ => stored(v, items, total, AT_THE_FIRST_BYTE),
    }
}

impl<'a> Unit<'a> {
    /// Unit `number` of a plan.
    pub(super) fn of(
        deployment: &'a DeploymentWire,
        plan: u64,
        number: u64,
        given: &'a BufferArrays,
    ) -> Result<Self, EmitError> {
        let p = deployment.plans.get(plan as usize);
        let p = p.ok_or(EmitError::NoSuch("plan", plan))?;
        let unit = p.units.get(number as usize);
        let at = unit.ok_or(EmitError::NoSuch("unit", number))?.contract.0;
        let contract = deployment.contracts.get(at as usize);
        let contract = contract.ok_or(EmitError::NoSuch("contract", at))?;
        let no = |why| Err(EmitError::Unit { unit: number, why });
        let [event] = &contract.events[..] else {
            return no("it is not one event");
        };
        let [launch] = &event.launches[..] else {
            return no("it is not one launch");
        };
        if launch.comm.is_some() || launch.peer.is_some() {
            return no("its launch is a copy or a collective call");
        }
        // Such a fact is none about whole numbers, so a list with one holds nowhere (the core's
        // `ints_hold`), and what is proved of a launch (`launched`) would be said of no launch.
        if (event.int_pre.iter()).any(|f| matches!(f, AssertWire::Stores { .. })) {
            return no("its launch asks for a stored value as a fact");
        }
        // A program knows a format by its type, and a view by its row in the table.
        if !has_one_row_each(&deployment.policy.codecs) {
            return no("two rows of the table of codecs are of one format");
        }
        let arrays = Places::of(given);
        let mut slots = BTreeMap::new();
        for (slot, arg) in (0u32..).zip(&launch.args) {
            match arg {
                ArgWire::Ptr { buffer, offset } => {
                    let at = self::number(&offset.linear).filter(|_| offset.words.is_empty());
                    let own = at.and_then(|at| arrays.pointer(*buffer, at));
                    let Some(own) = own else {
                        return no("a pointer that is not to an array's first byte");
                    };
                    slots.entry(own).or_insert(slot);
                }
                ArgWire::Scalar { value, .. } => {
                    if !value.words.is_empty() || self::number(&value.linear).is_none() {
                        return no("a scalar argument that is not the same in every step");
                    }
                }
                ArgWire::Null => {}
            }
        }
        let unit = Unit {
            number,
            contract: arrays.said(contract, event, &p.frame.params),
            policy: &deployment.policy,
            kinds: &deployment.reference_graph.kinds,
            arrays,
            slots,
        };
        if !contract.items.words.is_empty() {
            return no("the number of its items stands in a table");
        }
        Ok(unit)
    }

    /// How many items it has.
    pub(super) fn items(&self) -> &LinearWire {
        &self.contract.items.linear
    }

    /// The array of a buffer: whole on every chip, or on one of them. The graph cuts a plan over
    /// the chips, so a part of an array is an array of its own, and one that is cut inside a
    /// program is refused here, for every reader.
    pub(super) fn array(&self, buffer: BufferIxWire) -> Result<&'a ProgramArrayWire, EmitError> {
        let array = self.arrays.array(buffer);
        let array = array.ok_or_else(|| self.no_array(buffer))?;
        if matches!(array.place, ProgramPlaceWire::Cut { .. }) {
            return Err(self.cut_inside(buffer));
        }
        Ok(array)
    }

    /// The refusal of an array of which each chip has a part.
    pub(super) fn cut_inside(&self, buffer: BufferIxWire) -> EmitError {
        self.view(buffer)("an array that is cut over the chips inside a program")
    }

    /// The arrays of a pool of latents, of which `buffer` is the first: one a chip where its pages
    /// are dealt to the chips, else itself alone.
    pub(super) fn pool_arrays(&self, buffer: BufferIxWire) -> Vec<BufferIxWire> {
        let latents = |b| {
            self.array(b)
                .is_ok_and(|a| positions_of(&a.shape).is_some())
        };
        let dealt = self.arrays.dealt(buffer).filter(|_| latents(buffer));
        dealt.unwrap_or_else(|| vec![buffer])
    }

    /// The refusal of a buffer for which no array is given.
    pub(super) fn no_array(&self, buffer: BufferIxWire) -> EmitError {
        EmitError::NoArray(self.arrays.in_plan(buffer))
    }

    /// How many numbers a buffer's array has.
    pub(super) fn total(&self, buffer: BufferIxWire) -> Result<u64, EmitError> {
        let total = count(&self.array(buffer)?.shape);
        total.ok_or_else(|| self.view(buffer)("more elements than 64 bits count"))
    }

    /// The plan's number of the buffer that an array lies in.
    pub(super) fn whose(&self, buffer: BufferIxWire) -> u64 {
        self.arrays.in_plan(buffer)
    }

    /// A refusal over a buffer.
    pub(super) fn view(&self, buffer: BufferIxWire) -> impl Fn(Not) -> EmitError {
        let unit = self.number;
        let buffer = self.arrays.in_plan(buffer);
        move |why| EmitError::View { unit, buffer, why }
    }

    /// A refusal over the unit.
    pub(super) fn no(&self, why: Not) -> EmitError {
        EmitError::Unit {
            unit: self.number,
            why,
        }
    }

    /// The rows of the step that an operand goes on with are those up to its own, each of them: the
    /// program that is laid down makes no other.
    pub(super) fn up_to_reader(&self, own: &OwnItemsWire) -> Result<(), EmitError> {
        if *own == OwnItemsWire::up_to_reader() {
            Ok(())
        } else {
            Err(self
                .no("an operand that goes on with other rows of the step than all up to its own"))
        }
    }

    /// The most that a sum of parameters is in any step, by what the contract asks of a launch.
    pub(super) fn most(&self, l: &LinearWire) -> Option<u64> {
        most_said(&self.contract.relies_on, l).and_then(|n| u64::try_from(n).ok())
    }

    /// The buffer that a view is in.
    fn buffer_of(&self, view: &ViewWire) -> Result<BufferIxWire, EmitError> {
        let cell = view.cells.first();
        Ok(cell.ok_or_else(|| self.no("a view of no cell"))?.buffer)
    }

    /// The format of a stored view's numbers, which its array holds.
    fn format(&self, view: &ViewWire, buffer: BufferIxWire) -> Result<Element, EmitError> {
        self.format_by(view, buffer, format_of)
    }

    /// The format of a view's numbers by what `of` makes of its codec.
    fn format_by(
        &self,
        view: &ViewWire,
        buffer: BufferIxWire,
        of: fn(&Vec<RegisteredSpecWire>, u64) -> Option<Element>,
    ) -> Result<Element, EmitError> {
        let codecs = &self.policy.codecs;
        if view.codec >= codecs.len() as u64 {
            return Err(EmitError::NoSuch("codec", view.codec));
        }
        let format = of(codecs, view.codec);
        let format = format.ok_or_else(|| self.view(buffer)("a format that no array has"))?;
        let array = self.array(buffer)?.element;
        let width = view.cells.iter().all(|c| c.width == array.bytes());
        if holds(array, format) && width {
            Ok(format)
        } else {
            Err(self.view(buffer)(
                "the array's elements are of another format",
            ))
        }
    }

    /// Whether numbers of 64 bits lie in `buffer` as pairs of 32-bit words, the low one first. A
    /// chip has no integers of 64 bits: of an array of them a compiler makes two whole ones.
    pub(super) fn has_halves(&self, buffer: BufferIxWire, format: Element) -> bool {
        format == Element::I64
            && matches!(self.array(buffer), Ok(array) if array.element == Element::I32)
    }

    /// Which numbers port `port` reads of an array of pairs of 32-bit words: all of them, each item
    /// the same. `None`: its array is none, or its numbers are more than their low halves.
    fn in_halves(
        &self,
        port: &PortWire,
        buffer: BufferIxWire,
    ) -> Result<Option<Stands>, EmitError> {
        let wide = port.view.cells.iter().all(|c| c.width == 8);
        if !wide
            || !self.has_halves(buffer, Element::I64)
            || !is_its_low_half(&self.policy.codecs, port.view.codec)
        {
            return Ok(None);
        }
        let no = self.view(buffer);
        let one = port.members.words.is_empty() && number(&port.members.linear) == Some(1);
        if !port.zero.is_empty() || port.pin.is_some() || !one {
            return Err(no("a table in halves that not every item reads whole"));
        }
        let at = stands(&port.view, self.items(), AT_THE_FIRST_BYTE).map_err(&no)?;
        let total = self.total(buffer)?;
        let whole = matches!(&at, Stands::Shared { first: 0, count } if count.checked_mul(2) == Some(total));
        if whole {
            Ok(Some(at))
        } else {
            Err(no("a table in halves that not every item reads whole"))
        }
    }

    /// The table that a program is given for the words `word`, of which the launch says that each
    /// is that table's where it is a token. Where one picture is kept the two are the same for a
    /// picture's rows too, by the contract's facts (`embeds_auxiliary`), and the first operator
    /// asks that it is one (`word_or_picture`). **The condition of the fact is not looked at
    /// here**, nor who reads the words: of an operator that read them for a picture's row with two
    /// pictures kept, the text would be wrong. Nothing is proved of this step.
    ///
    /// All tables that a program is not given have one buffer, so a word goes by its byte too: the
    /// table that is given, and the first byte in it.
    fn given_for(&self, word: &CellWire) -> Option<(BufferIxWire, i64)> {
        let word = (word.buffer, word.offset.linear.constant);
        let at = |w: &WordWire| (w.buffer, w.index.constant * w.kind.width() as i64);
        let mut found = self.contract.relies_on.iter().filter_map(|f| match f {
            AssertWire::AllHold { conclusion, .. } => match &conclusion.words[..] {
                [(a, one), (b, two)] if a + b == 0 && conclusion.linear.constant == 0 => {
                    let other = match (at(one) == word, at(two) == word) {
                        (true, false) => at(two),
                        (false, true) => at(one),
                        _ => return None,
                    };
                    self.slots.get(&other.0).map(|_| other)
                }
                _ => None,
            },
            _ => None,
        });
        found.next()
    }

    /// What port `port` reads.
    pub(super) fn port(&self, port: &PortWire) -> Result<Reads, EmitError> {
        let empty = port.view.bounds.get(1).and_then(number) == Some(0);
        if empty && port.members.words.is_empty() && number(&port.members.linear) == Some(0) {
            return Ok(Reads::Nothing);
        }
        let buffer = self.buffer_of(&port.view)?;
        if !self.slots.contains_key(&buffer) {
            let word = port.view.cells.first();
            if let Some((given, first)) = word.and_then(|w| self.given_for(w)) {
                let mut same = port.clone();
                for c in &mut same.view.cells {
                    (c.buffer, c.offset.linear.constant) = (given, first);
                }
                return self.port(&same);
            }
        }
        // The rows of a picture that an item reads if a word says so, and no table is given for
        // that word: the program tells them by the item's own word. A pinned port is of a store,
        // and may count what a row reads there by one word that no program is given.
        if let ([(1, has)], None) = (&port.members.words[..], &port.pin) {
            if !self.slots.contains_key(&has.buffer) {
                self.format(&port.view, buffer)?;
                return Ok(Reads::PictureRows { buffer });
            }
        }
        let no = self.view(buffer);
        let codec = self.policy.codecs.get(port.view.codec as usize);
        if let Some(codec) = codec.filter(|c| scaled::has_scales(c)) {
            return Ok(Reads::Scaled(self.scaled(port, codec)?));
        }
        // A state of a request is pinned too, and lies in an array of as many dimensions.
        let kept = codec.and_then(|c| Holds::of(&c.id));
        let kept = kept.filter(|_| port.pin.is_some() && port.view.rank == kept::RANK);
        if let (Some(holds), [_, _] | [_, _, _]) = (kept, &self.array(buffer)?.shape[..]) {
            return Ok(Reads::Kept(Box::new(self.kept(port, buffer, holds)?)));
        }
        if let Some(at) = self.in_halves(port, buffer)? {
            let format = Element::I64;
            return Ok(Reads::Numbers { buffer, format, at });
        }
        let format = self.format_by(&port.view, buffer, format_read)?;
        if !port.zero.is_empty() {
            return Err(no("a port with zeros in place of numbers"));
        }
        if port.pin.is_some() && port.view.rank == recurrent::RANK {
            let from = recurrent::reads(port, self.items(), self.states(buffer)?);
            let from = from.map_err(&no)?;
            let tables = [from.from, from.from, from.has, from.starts];
            self.requests_hold(tables, &from.requests)?;
            return Ok(Reads::State { buffer, from });
        }
        if port.pin.is_some() {
            let array = self.array(buffer)?;
            let sizes = Sizes::of(&array.shape, array.element.bytes(), &port.view).map_err(&no)?;
            let listed = |table| self.listed(table);
            let (half, mut tables, mut ends) =
                pool::reads(port, self.items(), sizes, listed).map_err(&no)?;
            if let Ends::OfItsGroup { rows, .. } = &mut ends {
                let facts = &self.contract.relies_on;
                let size = pool::window_said(port, tables.starts, facts);
                let size = size.ok_or_else(|| {
                    no("nothing says how far before its own position a row alone sees")
                })?;
                tables.window = tables.window.map(|w| Window { size, ..w });
                let word = |sign| {
                    let mut words = port.members.words.iter();
                    words.find(|w| w.0 == sign).map(|w| &w.1)
                };
                let words = word(1).zip(word(-1));
                let said = words.and_then(|(end, low)| pool::group_said([end, low], facts));
                *rows = said.ok_or_else(|| no("nothing says how many rows a picture has"))?;
            }
            self.tables_hold(&tables, sizes.positions)?;
            return Ok(Reads::Pool {
                buffer,
                half,
                run: self.run(buffer, &port.view)?,
                tables,
                ends,
            });
        }
        // Of a port that not every item reads, the view of those that do.
        let (has, view) = if port.members.words.is_empty() {
            (None, None)
        } else {
            let mut view = seen(&port.view).map_err(&no)?;
            let has = only_where(&mut view, &port.members).map_err(&no)?;
            below_all(&mut view, self.total(buffer)?).map_err(&no)?;
            (Some(has), Some(view.into_view(port.view.codec)))
        };
        if has.is_none() && number(&port.members.linear) != Some(1) {
            return Err(no("more than one member an item"));
        }
        let at = stands(
            view.as_ref().unwrap_or(&port.view),
            self.items(),
            AT_THE_FIRST_BYTE,
        );
        let at = at.map_err(&no)?;
        if let Stands::Picked { index, below, .. } = &at {
            if !has_words(self.array(index.table)?.element, index.kind) {
                return Err(self.view(index.table)("the array has no such index words"));
            }
            let rows = as_rows(self.array(buffer)?, self.width_of(&at));
            if self.most(below) > Some(rows.map_err(&no)?) || self.most(below).is_none() {
                return Err(no("an index word may name a row that the array has not"));
            }
        }
        let Some(has) = has else {
            return Ok(Reads::Numbers { buffer, format, at });
        };
        if !has_words(self.array(has.table)?.element, has.kind) {
            return Err(self.view(has.table)("the array has no such index words"));
        }
        let one = matches!(&at, Stands::Picked { columns, .. } if columns.count == 1);
        if !one || format != Element::I64 {
            return Err(no(
                "a port that only some items read, and no pick of an earlier step",
            ));
        }
        Ok(Reads::Fed { buffer, at, has })
    }

    /// The weight of codes with scales that port `port` reads.
    fn scaled(&self, port: &PortWire, codec: &RegisteredSpecWire) -> Result<Scaled, EmitError> {
        let [codes, scales] = &port.view.cells[..] else {
            return Err(self.no("a view of codes with scales that has not two cells"));
        };
        let (codes, scales) = (codes.buffer, scales.buffer);
        let no = self.view(codes);
        let one = port.members.words.is_empty() && number(&port.members.linear) == Some(1);
        if !port.zero.is_empty() || port.pin.is_some() || !one {
            return Err(no("a weight of codes that not every item reads whole"));
        }
        let arrays = (self.array(codes)?, self.array(scales)?);
        let lies = scaled::reads(&port.view, self.items(), codec, arrays).map_err(&no)?;
        Ok(Scaled {
            codes,
            scales,
            lies,
        })
    }

    /// How many pages a request's row of the table `table` has.
    fn listed(&self, table: BufferIxWire) -> Result<u64, Not> {
        match self.array(table).map(|a| &a.shape[..]) {
            Ok([_, listed]) => Ok(*listed),
            _ => Err("the table of pages is not [requests, pages]"),
        }
    }

    /// The tables of closed blocks are i32 arrays, for one number of requests and, where the launch
    /// gives how many blocks are closed, for every row.
    fn closed_hold(
        &self,
        ([pages, starts], requests): ([BufferIxWire; 2], &LinearWire),
        closed: Option<BufferIxWire>,
        positions: u64,
    ) -> Result<(), EmitError> {
        let given = closed.filter(|c| self.slots.contains_key(c));
        for table in [pages, starts].into_iter().chain(given) {
            if self.array(table)?.element != Element::I32 {
                return Err(self.view(table)("the array has no such index words"));
            }
        }
        let shape = |of| self.array(of).map(|a| &a.shape[..]);
        let fits = match (shape(pages)?, shape(starts)?) {
            ([held, listed], [starts]) => {
                *starts >= 1
                    && *held >= starts - 1
                    && self.most(requests).is_some_and(|n| n < *starts)
                    && listed.checked_mul(positions).is_some()
            }
            _ => false,
        };
        let rows = match given {
            None => true,
            Some(closed) => match shape(closed)? {
                [rows] => self.most(self.items()).is_some_and(|n| n <= *rows),
                _ => false,
            },
        };
        if fits && rows {
            Ok(())
        } else {
            Err(self.view(starts)(
                "the tables of closed blocks are not for the step's requests and rows",
            ))
        }
    }

    /// Of the operands that go on from the entries that a request had before the step, the tables
    /// of how many it has at the row, as far as the launch gives them.
    fn closed_behind(&self, reads: &[Reads]) -> Result<Vec<BufferIxWire>, EmitError> {
        let mut all = vec![];
        for o in self.contract.body.iter().flat_map(|n| &n.args) {
            let OperandWire::Extended { init, count, .. } = o else {
                continue;
            };
            let Some(Reads::Kept(k)) = reads.get(*init as usize) else {
                continue;
            };
            let (By::Before(b), [(1, closed)]) = (&k.by, &count.words[..]) else {
                continue;
            };
            if self.slots.contains_key(&closed.buffer) && !all.contains(&closed.buffer) {
                let tables = ([b.pages, b.starts], &b.requests);
                self.closed_hold(tables, Some(closed.buffer), k.run.positions)?;
                all.push(closed.buffer);
            }
        }
        Ok(all)
    }

    /// A port that reads a part of the kept rows.
    fn kept(
        &self,
        port: &PortWire,
        buffer: BufferIxWire,
        holds: Holds,
    ) -> Result<KeptRun, EmitError> {
        let no = self.view(buffer);
        if !port.zero.is_empty() {
            return Err(no("a port with zeros in place of numbers"));
        }
        let array = self.array(buffer)?;
        let listed = |table| self.listed(table);
        let run = kept::reads(port, self.items(), (buffer, array), holds, listed);
        let run = run.map_err(&no)?;
        match &run.by {
            By::Window(tables, _) => self.tables_hold(tables, run.run.positions)?,
            By::Closed(c) => {
                let tables = ([c.pages, c.starts], &c.requests);
                self.closed_hold(tables, Some(c.closed), run.run.positions)?;
            }
            By::Before(b) => {
                let tables = ([b.pages, b.starts], &b.requests);
                self.closed_hold(tables, None, run.run.positions)?;
            }
        }
        Ok(run)
    }

    /// The groups in which the step's rows read the rows that their requests have kept, if a port
    /// reads such and the launch has tables of groups.
    fn grouped(&self, reads: &[Reads], rows: u64) -> Result<Option<RowGroups>, EmitError> {
        let kept = reads.iter().find_map(|r| match r {
            Reads::Kept(k) => match &k.by {
                By::Window(tables, _) => Some((k.buffer, tables)),
                By::Closed(_) | By::Before(_) => None,
            },
            _ => None,
        });
        let Some((buffer, tables)) = kept else {
            return Ok(None);
        };
        let facts = &self.contract.relies_on;
        let long = |table| match self.array(table).map(|a| &a.shape[..]) {
            Ok([n]) => Some(*n),
            _ => None,
        };
        let found = grouped::of(facts, tables, self.items(), long);
        let Some(g) = found.map_err(self.view(buffer))? else {
            return Ok(None);
        };
        let sizes = [
            (g.group_start, g.groups),
            (g.single, g.singles),
            (g.seat, rows),
        ];
        for (table, many) in sizes {
            let array = self.array(table)?;
            if array.element != Element::I32 || long(table).is_none_or(|n| n < many) {
                return Err(self.view(table)("the array has no such index words"));
            }
        }
        if long(g.group_start) != Some(g.groups) || long(g.single) != Some(g.singles) {
            return Err(self.view(g.seat)(
                "tables of groups that are longer than their law",
            ));
        }
        Ok(Some(g))
    }

    /// The run of a pool's positions that `view` sees.
    fn run(&self, pool: BufferIxWire, view: &ViewWire) -> Result<SeenRun, EmitError> {
        let run = pool::run_of(view, self.array(pool)?.element.bytes());
        run.ok_or_else(|| self.view(pool)("no run of numbers of a position"))
    }

    /// The launch says what a window's text rests on, for each set of tables by which a port reads
    /// through one. The ports of all layers and chips go by a few.
    fn windows_hold(&self, reads: &[Reads]) -> Result<(), EmitError> {
        let mut held: Vec<(&Tables, u64)> = vec![];
        for (port, r) in self.contract.inputs.iter().zip(reads) {
            let (buffer, tables, positions) = match r {
                // Its rows see their group, and what the launch says of that is asked elsewhere.
                Reads::Pool {
                    ends: Ends::OfItsGroup { .. },
                    ..
                } => continue,
                Reads::Pool { buffer, tables, .. } => {
                    let array = self.array(*buffer)?;
                    let sizes = Sizes::of(&array.shape, array.element.bytes(), &port.view);
                    let sizes = sizes.map_err(self.view(*buffer))?;
                    (buffer, tables, sizes.positions)
                }
                Reads::Kept(k) => match &k.by {
                    By::Window(tables, _) => (&k.buffer, tables, k.run.positions),
                    By::Closed(_) | By::Before(_) => continue,
                },
                _ => continue,
            };
            let Some(window) = &tables.window else {
                continue;
            };
            let no = self.view(*buffer);
            let one = (tables, positions);
            if held.contains(&one) {
                continue;
            }
            let wanted = pool::slid_facts(tables, window, self.items(), positions);
            let wanted = wanted.map_err(&no)?;
            if let Some(why) = unsaid(&self.contract.relies_on, wanted).map_err(&no)? {
                return Err(no(why));
            }
            held.push(one);
        }
        Ok(())
    }

    /// The rows that end a block, of each node that makes a block's entry of the rows that a port
    /// reads, where the launch has a table of them.
    fn closing(&self, reads: &[Reads], rows: u64) -> Result<BTreeMap<usize, Closing>, EmitError> {
        let mut all = BTreeMap::new();
        for (at, node) in self.contract.body.iter().enumerate() {
            let op = self.operator(node.op)?;
            let ("coral/block-entry", [block, ..]) = (&op.id[..], &op.attributes[..]) else {
                continue;
            };
            let port = match node.args.first() {
                Some(OperandWire::Input(p) | OperandWire::Extended { init: p, .. }) => *p as usize,
                _ => continue,
            };
            let Some(Reads::Kept(k)) = reads.get(port) else {
                continue;
            };
            let By::Window(tables, _) = &k.by else {
                continue;
            };
            let facts = &self.contract.relies_on;
            let found = closing::of(facts, tables, self.items(), [*block, rows]);
            let Some(found) = found.map_err(self.view(k.buffer))? else {
                continue;
            };
            let array = self.array(found.which)?;
            let is_whole = array.place == ProgramPlaceWire::Whole;
            if array.element != Element::I32 || array.shape != [found.many] || !is_whole {
                return Err(self.view(found.which)("the array has no such index words"));
            }
            all.insert(at, found);
        }
        Ok(all)
    }

    /// The sizes of a store of states, which is kept as integers.
    fn states(&self, buffer: BufferIxWire) -> Result<recurrent::Sizes, EmitError> {
        let array = self.array(buffer)?;
        if is_float(array.element) {
            return Err(self.view(buffer)("states that are kept as floats"));
        }
        let sizes = recurrent::Sizes::of(&array.shape, array.element.bytes());
        sizes.map_err(self.view(buffer))
    }

    /// The tables of a recurrent step, `from`, `to`, `has` and `starts`, are i32 arrays for one
    /// number of requests.
    fn requests_hold(&self, all: [BufferIxWire; 4], live: &LinearWire) -> Result<(), EmitError> {
        let mut shapes = [&[][..]; 4];
        for (table, shape) in all.into_iter().zip(&mut shapes) {
            let array = self.array(table)?;
            if array.element != Element::I32 {
                return Err(self.view(table)("the array has no such index words"));
            }
            *shape = &array.shape;
        }
        if recurrent::of_one_step(shapes, self.most(live)) {
            Ok(())
        } else {
            Err(self.view(all[3])(
                "the tables of a step are not for one number of requests",
            ))
        }
    }

    /// The words of node `at`'s operator.
    pub(super) fn words(&self, at: usize) -> Option<&[u64]> {
        let node = self.contract.body.get(at)?;
        Some(&self.policy.ops.get(node.op as usize)?.attributes)
    }

    /// The numbers of a row of the array that `at` reads.
    fn width_of(&self, at: &Stands) -> u64 {
        match at {
            Stands::Rows(c) | Stands::Picked { columns: c, .. } => c.width,
            Stands::Shared { count, .. } => *count,
        }
    }

    /// The tables of an attention are i32 arrays for as many requests as the lengths.
    fn tables_hold(&self, t: &Tables, positions: u64) -> Result<(), EmitError> {
        for table in [t.pages, t.lens, t.starts] {
            if self.array(table)?.element != Element::I32 {
                return Err(self.view(table)("the array has no such index words"));
            }
        }
        let shape = |of| self.array(of).map(|a| &a.shape[..]);
        let fits = match (shape(t.pages)?, shape(t.lens)?, shape(t.starts)?) {
            ([held, listed], [lens], [starts]) => {
                held >= lens
                    && *starts == lens + 1
                    && self.most(&t.requests).is_some_and(|n| n <= *lens)
                    && listed.checked_mul(positions).is_some()
            }
            _ => false,
        };
        if fits {
            Ok(())
        } else {
            Err(self.view(t.starts)(
                "the tables of a step are not for one number of requests",
            ))
        }
    }

    /// What output `at` stores.
    fn output(&self, at: usize, o: &OutputWire) -> Result<(BufferIxWire, Stored), EmitError> {
        let buffer = self.buffer_of(&o.view)?;
        let no = self.view(buffer);
        let array = self.array(buffer)?;
        if let Some(kind) = self.in_bytes(&o.view, buffer)? {
            let (piece, wide, to) = self.row_piece(&o.view, o, kind, at)?;
            return Ok((buffer, Stored::Rows(piece, wide, to)));
        }
        let format = self.format(&o.view, buffer)?;
        let bytes = array.element.bytes();
        let of_rows = RowSizes::of(&array.shape, bytes).is_some() && !o.live.is_empty();
        let blocks = kept_rows::has_blocks(&o.view, &o.live);
        if of_rows && (blocks || o.pin.is_none() && array.shape.len() == 3) {
            let kind = Kept::Numbers(format);
            let (piece, wide, to) = self.row_piece(&o.view, o, kind, at)?;
            return Ok((buffer, Stored::Rows(piece, wide, to)));
        }
        if o.pin.is_some() {
            let z = self.states(buffer)?;
            let to = recurrent::stores(o, self.items(), z).map_err(&no)?;
            self.requests_hold([to.to, to.to, to.to, to.starts], &to.requests)?;
            // The launch says that it writes the very same units.
            let own = recurrent::written(&o.view, z, &to).map_err(&no)?;
            let says = |w: &ViewWire| seen(w).as_ref() == Ok(&own);
            if !self.contract.writes.iter().any(says) {
                return Err(no("the launch does not say that it writes there"));
            }
            let held = self.array(to.to)?.shape[0];
            let facts = &self.contract.relies_on;
            if let Some(why) = recurrent::unsaid(facts, &to, held, self.items()) {
                return Err(self.view(to.to)(why));
            }
            return Ok((buffer, Stored::State(to, at)));
        }
        if o.live.is_empty() {
            let total = self.total(buffer)?;
            let alone = self.most(self.items()) == Some(1);
            let place = stored_of_one(&o.view, self.items(), total, alone);
            let piece = Piece {
                at: place.map_err(&no)?,
                format,
                output: at,
            };
            return Ok((buffer, Stored::Columns(piece)));
        }
        let sizes = Sizes::of(&array.shape, bytes, &o.view).map_err(&no)?;
        let found = pool::stores(&o.view, &o.live, self.items(), sizes);
        let (half, slots) = found.map_err(&no)?;
        let parts = self.pool_arrays(buffer).len() as u64;
        let pages = sizes.pages.checked_mul(parts);
        let pages = pages.ok_or_else(|| no("a pool of more than 64 bits"))?;
        self.says_it_writes(&o.view, &slots, pages)?;
        Ok((buffer, Stored::Pool(half, slots, at)))
    }

    /// What the bytes of a view are, if it is of an array of rows of bytes and its format is one
    /// that a row is kept in.
    fn in_bytes(&self, view: &ViewWire, buffer: BufferIxWire) -> Result<Option<Kept>, EmitError> {
        let array = self.array(buffer)?;
        let codec = self.policy.codecs.get(view.codec as usize);
        let rows = RowSizes::of(&array.shape, 1).filter(|_| array.element == Element::U8);
        let bytes = view.cells.iter().all(|c| c.width == 1);
        Ok(rows
            .filter(|_| bytes)
            .and_then(|_| Kept::in_bytes(&codec?.id)))
    }

    /// The numbers of each row that `view` stores at the row's slot of an array of rows, how many a
    /// position has, and where they go. It is live as output `o` is, and pinned so.
    fn row_piece(
        &self,
        view: &ViewWire,
        o: &OutputWire,
        kind: Kept,
        output: usize,
    ) -> Result<(RowPiece, u64, RowPlaces), EmitError> {
        let buffer = self.buffer_of(view)?;
        let no = self.view(buffer);
        let array = self.array(buffer)?;
        let sizes = RowSizes::of(&array.shape, array.element.bytes());
        let z = sizes.ok_or_else(|| no("the array has no pages of rows"))?;
        let live = (&o.live[..], o.pin.as_ref());
        let found = kept_rows::stores(view, live, self.items(), z).map_err(&no)?;
        self.says_it_writes(view, &found.to.slots, z.pages)?;
        let piece = RowPiece {
            first: found.first,
            count: found.count,
            kind,
            output,
        };
        Ok((piece, found.wide, found.to))
    }

    /// The slots are words of their table and name pages that the array has, and the launch says
    /// that it writes what `view` stores by them.
    fn says_it_writes(&self, view: &ViewWire, slots: &Slots, pages: u64) -> Result<(), EmitError> {
        let no = self.view(self.buffer_of(view)?);
        if !has_words(self.array(slots.table)?.element, slots.kind) {
            return Err(self.view(slots.table)("the array has no such index words"));
        }
        if self.most(&slots.pages).is_none_or(|n| n > pages) {
            return Err(no("a slot may name a page that the pool has not"));
        }
        // The launch says that it writes the very same places.
        let own = seen(view);
        if !self.contract.writes.iter().any(|w| seen(w) == own) {
            return Err(no("the launch does not say that it writes there"));
        }
        Ok(())
    }

    /// How many rows an array of `width` numbers a row has from row `from` on.
    fn rows_from(&self, buffer: BufferIxWire, width: u64, from: u64) -> Result<u64, EmitError> {
        let rows = as_rows(self.array(buffer)?, width);
        let rows = rows.map_err(self.view(buffer))?;
        let left = rows.checked_sub(from).filter(|n| *n > 0);
        left.ok_or_else(|| self.view(buffer)("a row behind the last one"))
    }

    /// How many rows the program works on: as many as every array has that gives or takes one an
    /// item.
    fn rows(&self, reads: &[Reads], stored: &[(BufferIxWire, Stored)]) -> Result<u64, EmitError> {
        let mut rows = vec![];
        for r in reads {
            match r {
                Reads::Numbers { buffer, at, .. } => match at {
                    Stands::Rows(c) => rows.push(self.rows_from(*buffer, c.width, c.row)?),
                    Stands::Picked { index, .. } => {
                        if let Some(width) = index.width {
                            rows.push(self.rows_from(index.table, width, 0)?);
                        }
                    }
                    Stands::Shared { .. } => {}
                },
                Reads::Fed { at, has, .. } => {
                    let index = match at {
                        Stands::Picked { index, .. } => Some(index),
                        _ => None,
                    };
                    for index in index.into_iter().chain([has]) {
                        let width = index.width.unwrap_or(1);
                        rows.push(self.rows_from(index.table, width, 0)?);
                    }
                }
                Reads::Pool { .. }
                | Reads::State { .. }
                | Reads::Scaled(_)
                | Reads::Kept(_)
                | Reads::PictureRows { .. }
                | Reads::Nothing => {}
            }
        }
        for (buffer, s) in stored {
            match s {
                Stored::Columns(p) => {
                    rows.push(self.rows_from(*buffer, p.at.width, p.at.row)?);
                }
                Stored::Pool(_, slots, _) | Stored::Rows(_, _, RowPlaces { slots, .. }) => {
                    rows.push(self.rows_from(slots.table, 1, 0)?);
                }
                Stored::State(..) => {}
            }
        }
        let rows = rows.into_iter().min().unwrap_or(1);
        match self.most(self.items()) {
            Some(n) if n <= rows => Ok(rows),
            Some(_) => Err(self.no("a step may have more items than the arrays have rows")),
            None => Err(self.no("the contract does not say how many items a step may have")),
        }
    }

    /// The columns that the launch says it writes of a buffer, each with how many rows; `None` for
    /// as many as a step has live. Every number that it names is one of the array: a launch that
    /// names more than the array has would leave the rest as it was.
    fn written(&self, buffer: BufferIxWire) -> Result<Vec<(Columns, Option<u64>)>, EmitError> {
        let no = self.view(buffer);
        let total = self.total(buffer)?;
        let own = |w: &&ViewWire| w.cells.first().is_some_and(|c| c.buffer == buffer);
        let mut all = vec![];
        for w in self.contract.writes.iter().filter(own) {
            let form = seen(w).map_err(&no)?;
            let rows = form.bounds.first();
            let rows = rows.ok_or_else(|| no("a view of no item"))?;
            let at = stored(w, rows, total, AT_THE_FIRST_BYTE).map_err(&no)?;
            let there = self.rows_from(buffer, at.width, at.row)?;
            if self.most(rows).is_none_or(|n| n > there) {
                return Err(no(
                    "the launch says that it writes behind the array's last row",
                ));
            }
            let fixed = number(rows).and_then(|n| u64::try_from(n).ok());
            all.push((at, fixed));
        }
        Ok(all)
    }

    /// What the unit does to each buffer that it stores into, in the order of the launch's
    /// pointers.
    fn stores(
        &self,
        stored: Vec<(BufferIxWire, Stored)>,
        rows: u64,
    ) -> Result<Vec<(BufferIxWire, Stores)>, EmitError> {
        let mut all: BTreeMap<u32, (BufferIxWire, Vec<Stored>)> = BTreeMap::new();
        for (buffer, s) in stored {
            let slot = self.slot(buffer)?;
            all.entry(slot).or_insert((buffer, vec![])).1.push(s);
        }
        let mut stores: BTreeMap<u32, (BufferIxWire, Stores)> = BTreeMap::new();
        for (buffer, of) in all.into_values() {
            let into = self.stores_into(buffer, of, rows)?;
            // Of a pool that is dealt to the chips each has its own part, and stores into that.
            for part in self.pool_arrays(buffer) {
                stores.insert(self.slot(part)?, (part, into.clone()));
            }
        }
        Ok(stores.into_values().collect())
    }

    fn stores_into(
        &self,
        buffer: BufferIxWire,
        of: Vec<Stored>,
        rows: u64,
    ) -> Result<Stores, EmitError> {
        let no = self.view(buffer);
        let mut pieces: Vec<Piece> = vec![];
        let mut halves: [Option<(Slots, usize)>; 2] = [None, None];
        if let [Stored::State(to, output)] = &of[..] {
            let (to, output) = (to.clone(), *output);
            return Ok(Stores::State { to, output });
        }
        if let [Stored::Rows(_, wide, to), ..] = &of[..] {
            return self.rows_into(buffer, (*wide, to), &of, rows);
        }
        for s in of {
            match s {
                Stored::Columns(p) => pieces.push(p),
                Stored::State(..) => {
                    return Err(no("two stores into one store of states"));
                }
                Stored::Rows(..) => {
                    return Err(no("a store of rows beside one of another kind"));
                }
                Stored::Pool(half, slots, at) => {
                    let half = &mut halves[half as usize];
                    if half.replace((slots, at)).is_some() {
                        return Err(no("two stores of one half of the pool"));
                    }
                }
            }
        }
        match (halves, pieces.is_empty()) {
            ([None, None], _) => self.columns(buffer, pieces, rows),
            ([Some((slots, keys)), Some((other, values))], true) if slots == other => {
                if !self.none_past(&slots, rows) {
                    return Err(no(
                        "nothing says that a row past the live ones stores nothing",
                    ));
                }
                let apart = says_places_differ(&self.contract.relies_on, self.items(), &slots);
                let run = |at: usize| self.run(buffer, &self.contract.outputs[at].view);
                Ok(Stores::Pool {
                    keys,
                    values,
                    slots,
                    apart,
                    runs: [run(keys)?, run(values)?],
                })
            }
            _ => Err(no("no store of each row's key and value at one slot")),
        }
    }

    /// What fills a row's place up: the one run that the launch says it writes at the row's slot
    /// and that is none of its outputs. Behind codes and their powers of two it is bytes, and
    /// behind numbers it goes up to the place's end.
    fn filling_of(
        &self,
        buffer: BufferIxWire,
        to: &RowPlaces,
        pieces: &[RowPiece],
    ) -> Result<Option<RowPiece>, EmitError> {
        let no = self.view(buffer);
        let outputs = &self.contract.outputs;
        let own = |w: &&ViewWire| w.cells.first().is_some_and(|c| c.buffer == buffer);
        let is_output = |w: &&ViewWire| {
            let form = seen(w);
            (pieces.iter()).any(|p| seen(&outputs[p.output].view) == form)
        };
        let beside: Vec<&ViewWire> = (self.contract.writes.iter().filter(own))
            .filter(|w| !is_output(w))
            .collect();
        let of = |kind| pieces.iter().filter(move |p| p.kind == kind);
        let codes: Vec<&RowPiece> = of(Kept::Codes).collect();
        match (&codes[..], of(Kept::Scales).count(), &beside[..]) {
            ([] | [_], 0, []) | ([_], 1, []) => Ok(None),
            ([], 0, [filling]) if !pieces.is_empty() => {
                let first = pieces[0].output;
                let (piece, wide, by) =
                    self.row_piece(filling, &outputs[first], Kept::Filling, first)?;
                if by == *to && piece.first + piece.count == wide {
                    Ok(Some(piece))
                } else {
                    Err(no(
                        "the launch writes numbers of a row that no output is, and not to its end",
                    ))
                }
            }
            ([], 0, _) => Err(no("the launch writes numbers of a row that no output is")),
            ([codes], 1, [filling]) => {
                let o = &outputs[codes.output];
                let (piece, _, by) = self.row_piece(filling, o, Kept::Filling, codes.output)?;
                if by == *to && self.in_bytes(filling, buffer)?.is_some() {
                    Ok(Some(piece))
                } else {
                    Err(no("bytes to fill a place up that is not the row's"))
                }
            }
            ([_], 1, _) => Err(no(
                "rows kept in codes with more bytes than fill a place up",
            )),
            _ => Err(no(
                "codes without their powers of two, or powers without codes",
            )),
        }
    }

    /// The numbers of each row that the outputs `of` store at the row's slot, of `wide` that a
    /// position has.
    fn rows_into(
        &self,
        buffer: BufferIxWire,
        (wide, to): (u64, &RowPlaces),
        of: &[Stored],
        rows: u64,
    ) -> Result<Stores, EmitError> {
        let no = self.view(buffer);
        let mut pieces = vec![];
        for s in of {
            match s {
                Stored::Rows(piece, _, other) if other == to => pieces.push(*piece),
                _ => return Err(no("not all of a row's numbers go to one slot")),
            }
        }
        pieces.extend(self.filling_of(buffer, to, &pieces)?);
        pieces.sort_by_key(|p| p.first);
        if (pieces.windows(2)).any(|w| w[0].first + w[0].count != w[1].first) {
            return Err(no("a row's numbers that do not lie side by side"));
        }
        if !self.none_past(&to.slots, rows) {
            return Err(no(
                "nothing says that a row past the live ones stores nothing",
            ));
        }
        if !says_places_differ(&self.contract.relies_on, self.items(), &to.slots) {
            return Err(no("nothing says that no two rows have one slot"));
        }
        let to = to.clone();
        Ok(Stores::Rows { pieces, wide, to })
    }

    /// Whether the launch may rely on it that rows past the live ones have no slot.
    fn none_past(&self, slots: &Slots, rows: u64) -> bool {
        self.contract.relies_on.iter().any(|f| match f {
            AssertWire::AllHold {
                bounds,
                guards,
                conclusion,
                ..
            } => {
                guards.is_empty() && pool::none_past(bounds, conclusion, slots, self.items(), rows)
            }
            _ => false,
        })
    }

    fn columns(
        &self,
        buffer: BufferIxWire,
        mut pieces: Vec<Piece>,
        rows: u64,
    ) -> Result<Stores, EmitError> {
        let no = self.view(buffer);
        pieces.sort_by_key(|p| p.at.first);
        let written = self.written(buffer)?;
        let first = pieces[0].at;
        for p in &pieces {
            if (p.at.width, p.at.row) != (first.width, first.row) {
                return Err(no("two outputs see its rows in two ways"));
            }
            let named = |(w, n): &(Columns, Option<u64>)| {
                w.width == p.at.width
                    && w.row <= p.at.row
                    && n.is_some_and(|n| w.row + n >= p.at.row + rows)
                    && w.first <= p.at.first
                    && w.first + w.count >= p.at.first + p.at.count
            };
            if !written.iter().any(named) {
                return Err(no("the launch does not say that it writes all its rows there, also those past the live ones"));
            }
        }
        let ends = |p: &Piece| p.at.first + p.at.count;
        if pieces.windows(2).any(|w| ends(&w[0]) > w[1].at.first) {
            return Err(no("two outputs store into one place"));
        }
        let stored: u64 = pieces.iter().map(|p| p.at.count).sum();
        let all = self.rows_from(buffer, first.width, 0)?;
        // A store of kept values goes in for good and comes back in its place, also where every
        // number of it is new.
        let kept = self.contract.kept.contains(&buffer);
        if stored == first.width && all == rows && !kept {
            Ok(Stores::Whole(pieces))
        } else {
            Ok(Stores::Part(pieces))
        }
    }

    /// The first pointer to a buffer.
    pub(super) fn slot(&self, buffer: BufferIxWire) -> Result<u32, EmitError> {
        let slot = self.slots.get(&buffer).copied();
        slot.ok_or_else(|| self.view(buffer)("the launch has no pointer to it"))
    }

    /// All of it.
    pub(super) fn read(&self) -> Result<Said, EmitError> {
        let reads = self.contract.inputs.iter().map(|p| self.port(p));
        let reads: Vec<Reads> = reads.collect::<Result<_, _>>()?;
        self.windows_hold(&reads)?;
        let outputs = self.contract.outputs.iter().enumerate();
        let stored: Vec<_> = outputs
            .map(|(at, o)| self.output(at, o))
            .collect::<Result<_, _>>()?;
        self.copies_are_of_bits(&reads, &stored)?;
        let rows = self.rows(&reads, &stored)?;
        let mut stores = self.stores(stored, rows)?;
        let grouped = self.grouped(&reads, rows)?;
        let closing = self.closing(&reads, rows)?;
        self.beside(&reads, &mut stores, rows)?;
        let picks = self.picks(&reads, &mut stores, rows)?;
        self.keeps_its_facts(&stores, rows)?;
        // What the program reads, and what it writes a part of.
        let mut used: BTreeMap<u32, (BufferIxWire, bool)> = BTreeMap::new();
        let mut take = |buffer, for_good| -> Result<(), EmitError> {
            let slot = self.slot(buffer)?;
            used.entry(slot).or_insert((buffer, false)).1 |= for_good;
            Ok(())
        };
        for r in &reads {
            match r {
                Reads::Numbers { buffer, at, .. } => {
                    take(*buffer, false)?;
                    if let Stands::Picked { index, .. } = at {
                        take(index.table, false)?;
                    }
                }
                Reads::Fed { buffer, at, has } => {
                    take(*buffer, false)?;
                    if let Stands::Picked { index, .. } = at {
                        take(index.table, false)?;
                    }
                    take(has.table, false)?;
                }
                Reads::Pool {
                    buffer,
                    tables,
                    ends,
                    ..
                } => {
                    for b in self.pool_arrays(*buffer) {
                        take(b, false)?;
                    }
                    for b in [tables.pages, tables.lens, tables.starts] {
                        take(b, false)?;
                    }
                    if let Ends::OfItsGroup { high, .. } = ends {
                        take(*high, false)?;
                    }
                }
                Reads::PictureRows { buffer } => take(*buffer, false)?,
                Reads::Nothing => {}
                Reads::State { buffer, from } => {
                    for b in [*buffer, from.from, from.has, from.starts] {
                        take(b, false)?;
                    }
                }
                Reads::Kept(k) => {
                    for b in k.arrays() {
                        take(b, false)?;
                    }
                    if let By::Closed(c) = &k.by {
                        if self.slots.contains_key(&c.closed) {
                            take(c.closed, false)?;
                        }
                    }
                }
                Reads::Scaled(s) => {
                    take(s.codes, false)?;
                    take(s.scales, false)?;
                }
            }
        }
        for b in grouped
            .iter()
            .flat_map(|g| [g.group_start, g.single, g.seat])
            .chain(closing.values().map(|c| c.which))
            .chain(self.closed_behind(&reads)?)
        {
            take(b, false)?;
        }
        for (buffer, s) in &stores {
            match s {
                Stores::Whole(_) => {}
                Stores::Part(_) => take(*buffer, true)?,
                Stores::Pool { slots, .. }
                | Stores::Rows {
                    to: RowPlaces { slots, .. },
                    ..
                } => {
                    take(*buffer, true)?;
                    take(slots.table, false)?;
                }
                Stores::State { to, .. } => {
                    take(*buffer, true)?;
                    take(to.to, false)?;
                    take(to.starts, false)?;
                }
            }
        }
        // Every chip runs the same text, so each has an array where chip 0 has its picks.
        for (own, others) in &picks {
            let own = used.get(&self.slot(*own)?).map(|u| u.1);
            for (buffer, donated) in others.values().zip(own.into_iter().cycle()) {
                used.insert(self.slot(*buffer)?, (*buffer, donated));
            }
        }
        let mut takes = vec![];
        let mut inputs = BTreeMap::new();
        for (slot, (buffer, donated)) in used {
            inputs.insert(buffer, takes.len() as u32);
            takes.push(ProgramTakesWire {
                slot,
                array: self.array(buffer)?.clone(),
                donated,
            });
        }
        let into = |s: &(BufferIxWire, Stores)| self.slot(s.0);
        let slots = stores.iter().map(into).collect::<Result<_, _>>()?;
        Ok(Said {
            rows,
            reads,
            grouped,
            closing,
            stores,
            slots,
            takes,
            inputs,
            picks,
        })
    }

    /// **A result that the plan has on chip 0 alone.** Every chip runs the same text and gives as
    /// many arrays, so the launch writes one more like it on each other chip, which no output says
    /// and nobody reads. Each of those is given the chip's own value of the same output. The picks,
    /// which come back in their place, are told by [`Unit::picks`].
    fn beside(
        &self,
        reads: &[Reads],
        stores: &mut Vec<(BufferIxWire, Stores)>,
        rows: u64,
    ) -> Result<(), EmitError> {
        let named = self.named(reads, stores);
        let place = |b: &BufferIxWire| match self.array(*b).map(|a| a.place) {
            Ok(ProgramPlaceWire::OnChip(chip)) if chip != 0 => Some(chip),
            _ => None,
        };
        let others: BTreeSet<u32> = self.slots.keys().filter_map(place).collect();
        let mut all = BTreeMap::new();
        for (own, s) in stores.iter() {
            let (Stores::Whole(pieces), first) = (s, self.array(*own)?) else {
                continue;
            };
            if first.place != ProgramPlaceWire::OnChip(0) || first.element == Element::I64 {
                continue;
            }
            let mut beside = BTreeMap::new();
            for other in self.slots.keys().filter(|b| !named.contains(b)) {
                let array = self.array(*other)?;
                let alike = array.element == first.element && array.shape == first.shape;
                let (Some(chip), true) = (place(other), alike) else {
                    continue;
                };
                if beside.insert(chip, *other).is_some() {
                    return Err(self.view(*other)(
                        "a second array on one chip beside a result of chip 0",
                    ));
                }
            }
            // Not one on each: then the chips do not all do the same, which is refused as that.
            if !beside.keys().eq(&others) {
                continue;
            }
            for other in beside.into_values() {
                let stored = self.columns(other, pieces.clone(), rows)?;
                all.insert(other, stored);
            }
        }
        stores.extend(all);
        Ok(())
    }

    /// **The picks that lie on chip 0 alone**: an array of one integer a pick there, which a step's
    /// rows take their tokens from, which a sampler leaves, or both. The launch points to one more
    /// like it on each other chip, which no port reads and no output says. So the plan keeps the
    /// picks once, and every chip has as many arrays. What the others hold means nothing.
    ///
    /// Such an array goes in for good and comes back in its place, also where every number of it is
    /// new: the step before may not be over yet, and its result is this one's argument.
    fn picks(
        &self,
        reads: &[Reads],
        stores: &mut Vec<(BufferIxWire, Stores)>,
        rows: u64,
    ) -> Result<BTreeMap<BufferIxWire, Elsewhere>, EmitError> {
        let named = self.named(reads, stores);
        let fed = reads.iter().filter_map(|r| match r {
            Reads::Fed { buffer, .. } => Some(*buffer),
            _ => None,
        });
        let left = stores.iter().filter_map(|(b, s)| match s {
            Stores::Whole(p) | Stores::Part(p) if p.len() == 1 => Some(*b),
            _ => None,
        });
        let own: BTreeSet<BufferIxWire> = fed.chain(left).collect();
        let mut picks = BTreeMap::new();
        for buffer in own {
            let own = self.array(buffer)?;
            if own.place != ProgramPlaceWire::OnChip(0) || own.element != Element::I64 {
                continue;
            }
            let mut others = Elsewhere::new();
            for other in self.slots.keys().filter(|b| !named.contains(b)) {
                let array = self.array(*other)?;
                let ProgramPlaceWire::OnChip(chip) = array.place else {
                    continue;
                };
                let alike = array.element == own.element && array.shape == own.shape;
                if chip != 0 && alike && others.insert(chip, *other).is_some() {
                    return Err(self.view(*other)(
                        "a second array on one chip in the place of chip 0's picks",
                    ));
                }
            }
            if !others.is_empty() {
                picks.insert(buffer, others);
            }
        }
        for (own, others) in &picks {
            let Some(at) = stores.iter().position(|s| s.0 == *own) else {
                continue;
            };
            let (Stores::Whole(pieces) | Stores::Part(pieces)) = stores[at].1.clone() else {
                return Err(self.view(*own)("picks that are stored as something else"));
            };
            for other in others.values() {
                // The launch says that it writes there too.
                self.columns(*other, pieces.clone(), rows)?;
                stores.push((*other, Stores::Part(pieces.clone())));
            }
            stores[at].1 = Stores::Part(pieces);
        }
        let mut by_slot = vec![];
        for s in stores.drain(..) {
            by_slot.push((self.slot(s.0)?, s));
        }
        by_slot.sort_by_key(|s| s.0);
        stores.extend(by_slot.into_iter().map(|s| s.1));
        Ok(picks)
    }

    /// The arrays that a port or an output names, or a table of theirs.
    fn named(&self, reads: &[Reads], stores: &[(BufferIxWire, Stores)]) -> BTreeSet<BufferIxWire> {
        let mut all: BTreeSet<BufferIxWire> = stores.iter().map(|s| s.0).collect();
        for r in reads {
            match r {
                Reads::Numbers { buffer, .. }
                | Reads::Fed { buffer, .. }
                | Reads::PictureRows { buffer } => {
                    all.insert(*buffer);
                }
                Reads::Nothing => {}
                Reads::Pool {
                    buffer,
                    tables,
                    ends,
                    ..
                } => {
                    all.extend([*buffer, tables.pages, tables.lens, tables.starts]);
                    if let Ends::OfItsGroup { high, .. } = ends {
                        all.insert(*high);
                    }
                }
                Reads::State { buffer, from } => {
                    all.extend([*buffer, from.from, from.has, from.starts]);
                }
                Reads::Scaled(s) => all.extend([s.codes, s.scales]),
                Reads::Kept(k) => {
                    all.extend(k.arrays());
                    if let By::Closed(c) = &k.by {
                        all.insert(c.closed);
                    }
                }
            }
        }
        all
    }

    /// The ports whose numbers `o` has and nothing else, moved or as they are; `None` where
    /// something is computed. `made` nodes of the body stand before it.
    fn only_moved(&self, o: &OperandWire, made: usize) -> Option<Vec<u64>> {
        match o {
            OperandWire::Input(i) => Some(vec![*i]),
            OperandWire::Body(j) if (*j as usize) < made => {
                let at = *j as usize;
                let node = self.contract.body.get(at)?;
                let id = &self.policy.ops.get(node.op as usize)?.id;
                // A lookup is none here: a plan for one chip may have the embedding's table as
                // floats.
                if moves_from(id) != Some(0) {
                    return None;
                }
                let all: Option<Vec<_>> =
                    (node.args.iter()).map(|a| self.only_moved(a, at)).collect();
                Some(all?.concat())
            }
            _ => None,
        }
    }

    /// Every copy of floats, an output that has the numbers of ports and nothing computed, is
    /// between arrays of integers.
    fn copies_are_of_bits(
        &self,
        reads: &[Reads],
        stored: &[(BufferIxWire, Stored)],
    ) -> Result<(), EmitError> {
        for (o, (to, _)) in self.contract.outputs.iter().zip(stored) {
            let from = self.only_moved(&o.source, self.contract.body.len());
            let from = from.into_iter().flatten();
            let from = from.filter_map(|i| match reads.get(i as usize)? {
                Reads::Numbers { buffer, .. }
                | Reads::Fed { buffer, .. }
                | Reads::Pool { buffer, .. }
                | Reads::State { buffer, .. }
                | Reads::PictureRows { buffer }
                | Reads::Scaled(Scaled { codes: buffer, .. }) => Some(*buffer),
                Reads::Kept(k) => Some(k.buffer),
                Reads::Nothing => None,
            });
            let mut touched: Vec<BufferIxWire> = from.collect();
            if !touched.is_empty() {
                touched.push(*to);
            }
            for buffer in touched {
                if is_float(self.array(buffer)?.element) {
                    return Err(self.view(buffer)(
                        "a copy of an array of floats, whose bits a chip may change",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Operator `op` of the body, held to the model's graph: one that the graph says chooses has
    /// its result from one chip alone.
    pub(super) fn operator(&self, op: u64) -> Result<&'a RegisteredSpecWire, EmitError> {
        let spec = self.policy.ops.get(op as usize);
        let spec = spec.ok_or(EmitError::NoSuch("operator", op))?;
        let kind = self.kinds.get(op as usize);
        let chooses =
            kind.ok_or(EmitError::NoSuch("operator's kind", op))? == &OpKindWire::Discrete;
        if chooses && !is_choice(&spec.id) {
            return Err(EmitError::Operator {
                unit: self.number,
                id: spec.id.clone(),
            });
        }
        Ok(spec)
    }

    /// The value that an operand of the body or an output names among the ports, if it does.
    pub(super) fn source(&self, o: &OperandWire, made: usize) -> Result<Source, EmitError> {
        match o {
            OperandWire::Input(i) if (*i as usize) < self.contract.inputs.len() => {
                Ok(Source::Port(*i as usize))
            }
            OperandWire::Body(j) if (*j as usize) < made => Ok(Source::Body(*j as usize)),
            OperandWire::Carry { .. } => {
                Err(self.no("an item that goes on from the value of the item before"))
            }
            OperandWire::Extended { .. } => Err(self.no(
                "an operand of a port's members and, after them, values that the program itself makes for the items up to its own, outside an attention",
            )),
            _ => Err(self.no("an operand that is not there yet")),
        }
    }
}

/// Where an operand's value comes from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Source {
    /// This port.
    Port(usize),
    /// This node of the body.
    Body(usize),
}

/// A unit, read.
pub(super) struct Said {
    /// How many rows the program works on.
    pub rows: u64,
    /// What each port reads.
    pub reads: Vec<Reads>,
    /// The groups in which its rows read what their requests have kept, where the launch lays them.
    pub grouped: Option<RowGroups>,
    /// Of each node that makes something of a block of positions, the table of the rows that end
    /// one, where the launch names them.
    pub closing: BTreeMap<usize, Closing>,
    /// What it does to each buffer that it stores into.
    pub stores: Vec<(BufferIxWire, Stores)>,
    /// The launch's pointer to each of them.
    pub slots: Vec<u32>,
    /// The program's arguments.
    pub takes: Vec<ProgramTakesWire>,
    /// Which argument a buffer is.
    pub inputs: BTreeMap<BufferIxWire, u32>,
    /// The picks that chip 0 alone has, each with what the other chips have in its place.
    pub picks: BTreeMap<BufferIxWire, Elsewhere>,
}
