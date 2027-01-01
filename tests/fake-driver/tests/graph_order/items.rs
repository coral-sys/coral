//! **What each item of a unit reads and gives, and by which whole numbers it goes** (`watched.rs`
//! asks about them): worked out from the contract's views at the step's own numbers and tables. No
//! GPU is named here, so tests/engine_items.rs asks it of a contract made up for it.
use crate::engine::memory::FILLS;
use crate::engine::ranges::{both, joined, joined_strips, lies, without, Lies, Span, Strip};
use crate::engine::seen::{self, Blind};
use crate::engine::unit::{
    After, bound_words, DOES_NOT_HOLD, EXTENDED, point_of, word_buffers, At, Items as Kind, Unit,
};
use crate::fills::Stored;
use crate::watched::{Beside, Idle, Items, Place, FACT, MOVES, NOT_KNOWN, NO_ITEMS, OTHER_TABLE};
use coral_oracle::oracle::attention::rows_see_each_other;
use coral_oracle::views::{self, never_has_a_member, same_for_every_item, view_runs, view_strips};
use coral_plan_ir::data::{
    kind_width, AffineData, ContractData, LinearData, OperandData, OutputData, PinData, VarData,
    ViewData, WordData,
};
use coral_plan_ir::ids::BufferIx;
use coral_plan_analysis::args::{affine_at, linear_at};
use coral_plan_analysis::frame_sizes::frame_sizes;
use coral_oracle::questions::{PortSide, IndexWordUse, IndexWords};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

type R<T> = Result<T, String>;

/// Why a contract cannot be asked: which words an item goes by is not known then.
pub const MOVES_ALONG: &str = "an index word that moves along a run of points";

pub fn us(x: u64) -> usize {
    usize::try_from(x).unwrap_or(usize::MAX)
}

/// Bytes `from..to` of buffer `buffer` by their address.
pub fn span(at: &At<'_>, buffer: BufferIx, from: u64, to: u64) -> R<Span> {
    let base = at
        .args
        .base
        .get(us(buffer.0))
        .filter(|b| b.offset > 0)
        .ok_or("bytes in no buffer")?;
    let gpu = us(base
        .device
        .checked_sub(at.first_row)
        .ok_or("bytes on no GPU")?);
    Ok(Span {
        gpu,
        at: base.offset + from,
        bytes: to - from,
    })
}

/// The points of view `v`, a strip of them at a time, each with its item. All of a strip go by the
/// same one of each word of `named`: a row has a strip for each page of its keys, and not one for
/// each key.
fn strips(at: &At<'_>, v: &ViewData, named: &[Named<'_>]) -> R<Vec<(usize, views::Strip)>> {
    let words = named
        .iter()
        .flat_map(|n| &n.words)
        .flat_map(|w| coordinates(&w.index));
    let hold: BTreeSet<usize> = words.map(us).chain([0]).collect();
    let hold: Vec<usize> = hold.into_iter().collect();
    let of = |s: views::Strip| {
        Ok((
            s.at.x
                .first()
                .and_then(|i| usize::try_from(*i).ok())
                .ok_or("a point of no item")?,
            s,
        ))
    };
    view_strips(&at.d.plans[at.plan].frame, v, at.args, at.mem, &hold)?
        .into_iter()
        .map(of)
        .collect()
}

/// The buffers whose words say whether or where some item of `c` has a point or a result: another
/// item's word there may move this one's.
pub fn deciding(c: &ContractData) -> BTreeSet<u64> {
    let pins = c
        .inputs
        .iter()
        .filter_map(|p| p.pin.as_ref())
        .chain(c.outputs.iter().filter_map(|o| o.pin.as_ref()));
    let ports = c
        .inputs
        .iter()
        .flat_map(|p| p.view.guards.iter().chain(&p.zero).chain([&p.members]));
    let outputs = c.outputs.iter().flat_map(|o| {
        o.view.guards.iter().chain(&o.live).chain(
            o.view
                .cells
                .iter()
                .chain(&o.view.write_units)
                .map(|x| &x.offset),
        )
    });
    let all = pins.flat_map(|p| &p.guards).chain(ports).chain(outputs);
    all.flat_map(|a| &a.words).map(|w| w.1.buffer.0).collect()
}

/// The coordinates of a point that `l` goes by.
fn coordinates(l: &LinearData) -> impl Iterator<Item = u64> + '_ {
    let terms = l
        .terms
        .iter()
        .filter(|t| t.0 != 0)
        .filter_map(|t| match t.1 {
            VarData::Dim(d) => Some(d),
            VarData::ItemDiv(_) | VarData::ItemMod(_) => Some(0),
            VarData::Param(_) => None,
        });
    terms.chain(l.stride_terms.iter().map(|t| t.0))
}

/// The index words that a point of a view goes by. A run of points moves along a coordinate that no
/// guard and no index word of the view reads (`view_runs`), so all of a run go by the words of its
/// first.
struct Named<'c> {
    of: PortSide,
    kind: IndexWordUse,
    words: Vec<&'c WordData>,
    /// One of them goes by a coordinate that a run may move along: it stands in a guard that is not
    /// the view's own.
    along: bool,
}

impl<'c> Named<'c> {
    fn of(
        of: PortSide,
        kind: IndexWordUse,
        v: &ViewData,
        all: impl Iterator<Item = &'c AffineData>,
    ) -> Named<'c> {
        let words: Vec<&WordData> = all.flat_map(|a| &a.words).map(|w| &w.1).collect();
        let own = v
            .guards
            .iter()
            .chain(v.cells.iter().map(|x| &x.offset))
            .flat_map(|a| &a.words);
        let guards = v.guards.iter().map(|g| &g.linear);
        let fixed: BTreeSet<u64> = own
            .map(|w| &w.1.index)
            .chain(guards)
            .flat_map(coordinates)
            .chain([0])
            .collect();
        let along = words
            .iter()
            .flat_map(|w| coordinates(&w.index))
            .any(|d| !fixed.contains(&d));
        Named {
            of,
            kind,
            words,
            along,
        }
    }

    /// Those that say whether a point is there: the guards of the view and of its pin, and `more`.
    fn guards(
        of: PortSide,
        v: &'c ViewData,
        pin: Option<&'c PinData>,
        more: &'c [AffineData],
    ) -> Named<'c> {
        Named::of(
            of,
            IndexWordUse::Guard,
            v,
            v.guards
                .iter()
                .chain(pin.into_iter().flat_map(|p| &p.guards))
                .chain(more),
        )
    }

    /// Each word at the `n` points of a run that begins at `x`, with its place in the contract.
    ///
    /// # Errors
    /// A word that is another one along the run ([`MOVES_ALONG`]): none is told then, and the
    /// contract is not asked.
    fn at(
        &self,
        at: &At<'_>,
        (x, n): (&[i64], usize),
        each: &mut dyn FnMut(IndexWords, BufferIx, Span),
    ) -> R<()> {
        if self.along && n > 1 {
            return Err(format!("{:?}: {MOVES_ALONG}", self.of));
        }
        for (word, w) in self.words.iter().enumerate() {
            let (i, width) = (linear_at(at.args, x, &w.index), kind_width(&w.kind));
            let from = i
                .and_then(|i| u64::try_from(i).ok())
                .ok_or("an index word without a place")?
                * width;
            each(
                IndexWords {
                    of: self.of,
                    kind: self.kind,
                    word,
                },
                w.buffer,
                span(at, w.buffer, from, from + width)?,
            );
        }
        Ok(())
    }
}

/// The words of a unit's items as they are found.
struct Words {
    /// By item: each word, with its place.
    all: Vec<Vec<(Span, Place)>>,
    /// The words that an item has so far of a kind: many of its points go by one.
    had: Vec<BTreeMap<IndexWords, BTreeSet<Span>>>,
    /// The words that an earlier unit made, each with the items that go by it. No run changes them:
    /// a launch may form an address from one, and its facts cannot be asked here.
    made: BTreeSet<(Span, usize)>,
    // The words of the buffers of [`deciding`] that some item goes by.
    placing: Vec<Span>,
}

impl Words {
    fn add(&mut self, item: usize, of: IndexWords, x: Span) {
        let had = self.had[item].entry(of).or_default();
        if had.insert(x) {
            self.all[item].push((x, (of, had.len() - 1)));
        }
    }
}

/// **The operator that gives a gated delta rule's result at a row**: the row's own output, and no
/// state. A kernel multiplies the rows of a run a block at a time, those after a row with the
/// weight 0 (`delta_rule_sm90.py`, `chunk_o.py`).
const READ_OF_DELTA: &str = "coral/gated-delta-read";
/// The operators that give a row's numbers from its own numbers alone, by name: behind them the
/// result of [`READ_OF_DELTA`] is still a row's own output. One that is not named here may take
/// another row's.
const ROW_BY_ROW: [&str; 2] = ["coral/rms-norm", "coral/gated-silu"];
/// The rows of such a block. The first one of a run begins at the run's first row.
const DELTA_BLOCK: usize = 64;

/// Whether body node `n` of `c` is the read of a delta rule, or is made from one by operators of
/// [`ROW_BY_ROW`] and from no other operator's result. `id_of` names a node's operator.
fn reads_delta<'a>(c: &ContractData, id_of: &impl Fn(u64) -> Option<&'a str>, n: u64) -> bool {
    let Some(id) = id_of(n) else {
        return false;
    };
    let from = || {
        let args = c.body.get(us(n)).into_iter().flat_map(|b| &b.args);
        args.filter_map(|a| match a {
            OperandData::Body(m) => Some(*m),
            _ => None,
        })
    };
    // A node takes what stands before it, so this ends.
    let of_one = |m: u64| m < n && reads_delta(c, id_of, m);
    id == READ_OF_DELTA || ROW_BY_ROW.contains(&id) && from().next().is_some() && from().all(of_one)
}

/// By item the end of its block of [`DELTA_BLOCK`] in its chain where `may` says that the rows
/// after it in the block may spoil it, else the item after it. `on` says which items go on from the
/// one before them.
pub fn blocks_of(on: &[bool], may: &[bool]) -> Vec<usize> {
    let (mut out, mut first) = (Vec::with_capacity(on.len()), 0);
    for i in 0..on.len() {
        if !on[i] {
            first = i;
        }
        let after = (i + 1..on.len())
            .take_while(|j| on[*j] && (j - first) % DELTA_BLOCK != 0)
            .count();
        out.push(i + 1 + if may[i] { after } else { 0 });
    }
    out
}

std::thread_local! {
    /// How often [`items_of`] worked in this thread.
    pub static WORKED_OUT: Cell<usize> = const { Cell::new(0) };
}

/// The items of unit `u` at `at`, a step whose requests have the rows `rows`; `weights` are the
/// bytes of the weights, joined.
pub fn items_of(at: &At<'_>, rows: &[Range<i64>], weights: &[Span], u: &Unit) -> R<Items> {
    WORKED_OUT.set(WORKED_OUT.get() + 1);
    let (c, n) = (
        u.contract(),
        usize::try_from(u.items).map_err(|_| "a count of items below 0")?,
    );
    let (deciding, mut bound) = (deciding(c), bound_words(c));
    bound.extend(u.left_out(at));
    // A word that no upload holds was made by an earlier unit. One that only chooses what is read,
    // as a picked expert, is changed like any other, if the facts at the entry hold with it.
    let up = |x: &Span| {
        at.uploads
            .iter()
            .any(|u| u.gpu == x.gpu && u.at <= x.at && x.end() <= u.end())
    };
    let made = |b: BufferIx, x: &Span| bound.contains(&b.0) && !up(x);
    let empty = || vec![vec![]; n];
    let mut words = Words {
        all: empty(),
        had: vec![BTreeMap::new(); n],
        made: BTreeSet::new(),
        placing: vec![],
    };
    let goes_by = |words: &mut Words, item: usize, of: IndexWords, b: BufferIx, x: Span| {
        if deciding.contains(&b.0) {
            words.placing.push(x);
        }
        if made(b, &x) {
            words.made.insert((x, item));
        } else {
            words.add(item, of, x);
        }
    };
    // No run changes a weight, and a row of routed experts reads millions of pieces of them: they
    // are kept whole, once, and not by item.
    let weight = |x: &Span| lies(x, weights);
    let mut of_all = weights.to_vec();
    let (mut reads, mut gives) = (vec![vec![]; n], vec![vec![]; n]);
    let (mut numbers, mut left) = (
        BTreeMap::<Stored, Vec<Strip>>::new(),
        BTreeMap::<String, Vec<Span>>::new(),
    );
    for (p, port) in c.inputs.iter().enumerate() {
        let side = PortSide::Input(p);
        let places = Named::of(
            side,
            IndexWordUse::Index,
            &port.view,
            port.view.cells.iter().map(|x| &x.offset),
        );
        let named = [
            places,
            Named::guards(side, &port.view, port.pin.as_ref(), &port.zero),
        ];
        if never_has_a_member(port) {
            continue;
        }
        if same_for_every_item(port) {
            of_all.extend(u.input(p));
            // Its bytes are known, so its points are asked for their words alone. A weight has
            // none, an expert's has millions of points, and each run with other words comes here
            // again.
            if named.iter().all(|of| of.words.is_empty()) {
                continue;
            }
            for run in view_runs(
                &at.d.plans[at.plan].frame,
                &port.view,
                at.args,
                at.mem,
                true,
            )? {
                for of in &named {
                    of.at(at, (&run.at.x, run.n), &mut |_, _, x| of_all.push(x))?;
                }
            }
            continue;
        }
        let codec = u
            .format(&port.view)
            .map_or("no codec", |row| row.id.as_str());
        // By cell: the bytes of each item, no weights.
        let mut cells = vec![vec![]; port.view.cells.len()];
        // The pieces that are told one by one, and the same of the results.
        let mut taken = 0u64;
        for (item, strip) in strips(at, &port.view, &named)? {
            if item >= n {
                return Err("an item past the last".into());
            }
            for (cell, (x, by)) in strip.cells.iter().enumerate() {
                let buffer = x.buffer;
                let (x, times) = (span(at, buffer, x.start, x.end)?, strip.times as u64);
                let of = Strip::of(x, *by, times);
                let stored = Stored::of(codec, cell);
                match weight(&of.whole()) {
                    Lies::Inside => continue,
                    Lies::Outside if stored.is_some() => {
                        cells[cell].push((item, of));
                        continue;
                    }
                    _ => {}
                }
                taken = taken.saturating_add(times);
                views::apart(taken)?;
                for x in (0..times).map(|k| Span {
                    at: x.at.wrapping_add_signed(by * k as i64),
                    ..x
                }) {
                    if weight(&x) == Lies::Inside {
                        continue;
                    }
                    cells[cell].push((item, x.into()));
                    if stored.is_some() {
                        continue;
                    }
                    if made(buffer, &x) {
                        left.entry(codec.to_string()).or_default().push(x);
                        continue;
                    }
                    // The first cells of the run's points lie side by side, any other cell alone.
                    let one = x.bytes / if cell == 0 { strip.n.max(1) as u64 } else { 1 };
                    let of = IndexWords {
                        of: side,
                        kind: IndexWordUse::Cell,
                        word: cell,
                    };
                    for from in (x.at..x.end()).step_by(us(one.max(1))) {
                        goes_by(
                            &mut words,
                            item,
                            of,
                            buffer,
                            Span {
                                at: from,
                                bytes: one,
                                ..x
                            },
                        );
                    }
                }
            }
            for of in &named {
                of.at(at, (&strip.at.x, strip.n), &mut |of, b, x| {
                    goes_by(&mut words, item, of, b, x)
                })?;
            }
        }
        for (cell, all) in cells.into_iter().enumerate() {
            if let Some(stored) = Stored::of(codec, cell) {
                numbers
                    .entry(stored)
                    .or_default()
                    .extend(all.iter().map(|x| x.1));
            }
            all.into_iter().for_each(|(item, x)| reads[item].push(x));
        }
    }
    // The items that give the result of a delta rule, also behind a norm and a gate, and nothing
    // else, as a state.
    let id_of = |n: u64| {
        c.body
            .get(us(n))
            .and_then(|b| at.d.policy.ops.get(us(b.op)))
            .map(|r| r.id.as_str())
    };
    let of_delta =
        |o: &OutputData| matches!(o.source, OperandData::Body(n) if reads_delta(c, &id_of, n));
    let mut reads_alone = vec![c.outputs.iter().any(of_delta); n];
    for (k, o) in c.outputs.iter().enumerate() {
        let (side, codec) = (
            PortSide::Output(k),
            u.format(&o.view).map_or("no codec", |row| row.id.as_str()),
        );
        let places = o
            .view
            .cells
            .iter()
            .chain(&o.view.write_units)
            .map(|x| &x.offset);
        let named = [
            Named::of(side, IndexWordUse::Index, &o.view, places),
            Named::guards(side, &o.view, o.pin.as_ref(), &o.live),
        ];
        let mut taken = 0u64;
        for (item, strip) in strips(at, &o.view, &named)? {
            let mine = gives.get_mut(item).ok_or("an item past the last")?;
            if reads_alone[item] && !of_delta(o) {
                // A point of the view that is not live is no result. What has no value here counts
                // as one.
                let x = point_of(at, o.pin.as_ref(), item)?;
                reads_alone[item] = o
                    .live
                    .iter()
                    .any(|g| affine_at(at.mem, at.args, &x, g).is_some_and(|v| v < 0));
            }
            taken = taken.saturating_add(strip.times as u64);
            views::apart(taken)?;
            for k in 0..strip.times as i64 {
                for (cell, (x, by)) in strip.cells.iter().enumerate() {
                    let first = span(at, x.buffer, x.start, x.end)?;
                    mine.push((
                        Span {
                            at: first.at.wrapping_add_signed(by * k),
                            ..first
                        },
                        Stored::of(codec, cell),
                    ));
                }
            }
            for of in &named {
                of.at(at, (&strip.at.x, strip.n), &mut |of, b, x| {
                    goes_by(&mut words, item, of, b, x)
                })?;
            }
        }
    }
    // A word that every item goes by is no other item's.
    let mut by = BTreeMap::<Span, usize>::new();
    words
        .made
        .iter()
        .for_each(|x| *by.entry(x.0).or_default() += 1);
    let (all, some): (Vec<_>, Vec<_>) = by.into_iter().partition(|x| x.1 == n);
    of_all.extend(all.into_iter().map(|x| x.0));
    if !some.is_empty() {
        left.insert(
            "index words".into(),
            some.into_iter().map(|x| x.0).collect(),
        );
    }
    let mut on = vec![false; n];
    for arg in c.body.iter().flat_map(|b| &b.args) {
        let (init, cont) = match arg {
            OperandData::Input(_) | OperandData::Body(_) => continue,
            OperandData::Carry { init, cont, .. } => (init, cont),
            OperandData::Extended { .. } => return Err(EXTENDED.into()),
        };
        let pin = c.inputs.get(us(*init)).and_then(|p| p.pin.as_ref());
        for (i, on) in on.iter_mut().enumerate().skip(1) {
            let goes = affine_at(at.mem, at.args, &point_of(at, pin, i)?, cont);
            *on |= goes.ok_or_else(|| format!("item {i}: whether it goes on has no value"))? >= 0;
        }
    }
    let until = if reads_alone.contains(&true) {
        blocks_of(&on, &reads_alone)
    } else {
        vec![]
    };
    let together =
        u.items_are == Kind::Rows && u.operators().iter().any(|o| rows_see_each_other(&o.id));
    let request = together
        .then(|| {
            (0..n)
                .map(|i| {
                    rows.iter()
                        .position(|r| i64::try_from(i).is_ok_and(|i| r.contains(&i)))
                        .ok_or("a row of no request")
                })
                .collect()
        })
        .transpose()?;
    let numbers = numbers
        .into_iter()
        .map(|(stored, x)| Ok((stored, joined_strips(x)?)))
        .collect::<R<_>>()?;
    for x in &mut words.all {
        x.sort_unstable();
        x.dedup();
    }
    let (placing, words) = (joined(words.placing), words.all);
    let of_all = joined(of_all);
    Ok(Items {
        reads,
        gives,
        request,
        on,
        until,
        numbers,
        words,
        placing,
        of_all,
        left,
        ..Items::default()
    })
}

/// **A unit that a check asks with other words than its step's**, with what the step's own words
/// gave: its items, and the tables that no launch of it went by in the runs of this very check.
#[derive(Clone, Copy)]
pub struct Asked<'a> {
    pub u: &'a Unit,
    pub items: &'a Items,
    /// Every word that some item goes by, joined.
    pub words: &'a [Span],
    pub blind: &'a Blind,
    /// The words that the items were worked out from, if that can be said ([`At::after_items`]).
    pub after: Option<&'a After>,
    /// The rows of the step's requests, and the bytes of the weights, joined.
    pub rows: &'a [Range<i64>],
    pub weights: &'a [Span],
}

impl Asked<'_> {
    /// **The unit under the words of `at`, of which `changed` are others than the step's**, if it
    /// may be asked with them: every entry fact over the step's uploads holds but those that tie a
    /// changed word to a table of `blind` and say nothing else ([`Unit::but_for`]). That is so of
    /// the words that an item goes by alone: laid beside a watched item they are another one's, and
    /// no launch could tell. A word that no view names may be a watched item's own, such as the
    /// number of a block within its request. A right kernel goes by it, and its facts are all that
    /// holds it.
    ///
    /// # Errors
    /// Why not, by its kind, and in the words of whoever refused: [`FACT`]; [`NOT_KNOWN`], which is
    /// no fact; [`OTHER_TABLE`], since nobody asked what a launch does with a table that it is not
    /// given by the step's own words.
    ///
    /// `over` as in [`Unit::facts_hold`].
    pub fn takes(
        &self,
        at: &At<'_>,
        changed: &[Span],
        over: Option<&[Span]>,
    ) -> Result<Unit, (&'static str, String)> {
        let unit = Unit::but_for(
            at,
            self.u.unit,
            self.u.calls.clone(),
            self.blind,
            &self.of_items(changed),
            over,
        );
        let unit = unit.map_err(|why| {
            (
                if why.contains(DOES_NOT_HOLD) {
                    FACT
                } else {
                    NOT_KNOWN
                },
                why,
            )
        })?;
        let known = self.blind.within(&unit.not_given(at));
        known.then_some(unit).ok_or_else(|| {
            (
                OTHER_TABLE,
                "it is not among those of the step's own words".to_string(),
            )
        })
    }

    /// Those of `changed` that some item goes by.
    fn of_items(&self, changed: &[Span]) -> Vec<Span> {
        // They stand in order and none lies over another.
        let goes_by = |x: &&Span| {
            let first = self
                .words
                .partition_point(|w| (w.gpu, w.end()) <= (x.gpu, x.at));
            self.words
                .get(first)
                .is_some_and(|w| w.gpu == x.gpu && w.at < x.end())
        };
        changed.iter().filter(goes_by).copied().collect()
    }

    /// Of `changed` those that some item goes by, one for each table of the step that has any:
    /// which tables have one is all that a fact is let go for.
    pub fn by_table(&self, at: &At<'_>, changed: impl IntoIterator<Item = Span>) -> Vec<Span> {
        let mut had: Vec<(Option<usize>, Span)> = vec![];
        for x in self.of_items(&changed.into_iter().collect::<Vec<_>>()) {
            let table = at.members.iter().position(|m| seen::lies(&x, &[*m]));
            if !had.iter().any(|h| h.0 == table) {
                had.push((table, x));
            }
        }
        had.into_iter().map(|h| h.1).collect()
    }

    /// Whether every fact holds that [`Asked::takes`] asks before it works out what the unit reads.
    pub fn facts_hold(&self, at: &At<'_>, changed: &[Span], over: Option<&[Span]>) -> bool {
        let of_items = self.of_items(changed);
        Unit::facts_hold(at, self.u.unit, self.blind, &of_items, over).is_ok()
    }

    /// [`Asked::facts_hold`] where every fact that it asks held before the bytes `over` were
    /// others. `of_items`: of all words that are others than the step's those that some item goes
    /// by. A fact that is not asked for one of them now was asked for none before. One of them in
    /// each table says as much as all ([`Asked::by_table`]).
    pub fn facts_hold_with(&self, at: &At<'_>, of_items: &[Span], over: &[Span]) -> bool {
        Unit::facts_hold(at, self.u.unit, self.blind, of_items, Some(over)).is_ok()
    }

    /// Whether `unit` is the step's own in all that its items are worked out from beside the words.
    /// What it reads as a whole is not asked: an item's reads are walked, and another item's page
    /// moves that list.
    fn same_unit(&self, at: &At<'_>, unit: &Unit) -> bool {
        unit.items == self.u.items && unit.left_out(at) == self.u.left_out(at)
    }

    /// **Whether no item of `reading` goes by a word that is another one now**, and no such word
    /// says where a result lies, whether a point is there or whether an item goes on: then those
    /// items read what they read and every item gives what it gave, whatever the others read now.
    /// Such are most questions beside a long text, where a word is changed that the watched rows
    /// have not, and the rows of that text go by some hundred thousand.
    ///
    /// `false` too where that cannot be said from here: a word that an earlier unit made, and one
    /// in a table that no launch goes by, which no item is said to go by.
    fn untouched(&self, at: &At<'_>, after: &After, reading: &[bool]) -> bool {
        let c = self.u.contract();
        let goes_on = c.body.iter().flat_map(|b| &b.args).filter_map(|a| match a {
            OperandData::Carry { cont: term, .. } | OperandData::Extended { count: term, .. } => {
                Some(term)
            }
            _ => None,
        });
        let mut bound = deciding(c);
        bound.extend(goes_on.flat_map(|a| &a.words).map(|w| w.1.buffer.0));
        let mut changed = vec![];
        for (b, from, bytes) in after.iter().filter(|x| !at.stands(x.0, x.1, &x.2)) {
            if bound.contains(b) {
                return false;
            }
            for (at_byte, was) in (*from..).step_by(4).zip(bytes.chunks(4)) {
                if at.stands(*b, at_byte, was) {
                    continue;
                }
                let Ok(x) = span(at, BufferIx(*b), at_byte, at_byte + was.len() as u64) else {
                    return false;
                };
                let up = at
                    .uploads
                    .iter()
                    .any(|u| u.gpu == x.gpu && u.at <= x.at && x.end() <= u.end());
                if self.blind.has(&x) || !up {
                    return false;
                }
                changed.push(x);
            }
        }
        // The words of an item stand in order and none lies over another.
        let has = |words: &[(Span, Place)], x: &Span| {
            let first = words.partition_point(|w| (w.0.gpu, w.0.end()) <= (x.gpu, x.at));
            words
                .get(first)
                .is_some_and(|w| w.0.gpu == x.gpu && w.0.at < x.end())
        };
        let watched = self.items.words.iter().zip(reading).filter(|x| *x.1);
        !watched
            .flat_map(|(words, _)| changed.iter().map(move |x| (words, x)))
            .any(|(words, x)| has(words, x))
    }

    /// Whether every item gives under those words what it gave, and those of `reading` go by the
    /// bytes that they went by.
    ///
    /// # Errors
    /// [`MOVES`] where they do not, [`NO_ITEMS`] where the unit takes no such words or the contract
    /// does not say what its items read then.
    pub fn keeps(&self, at: &At<'_>, unit: &Unit, reading: &[bool]) -> Result<(), &'static str> {
        // The same words, and the same of the unit: the items would be worked out as they are. A
        // table's entries that no item goes by are changed run after run, and the strips of 320
        // rows' chats are some millions.
        let stand = |b: &After| at.stand(b) || self.untouched(at, b, reading);
        if self.after.is_some_and(stand) && self.same_unit(at, unit) {
            return Ok(());
        }
        let is = items_of(at, self.rows, self.weights, unit)
            .map_err(|_| NO_ITEMS)?
            .of_seen_tables(self.blind);
        let was = self.items;
        let same = |i: usize| {
            let reads = [&is.reads[i], &was.reads[i]];
            reads[0].len() == reads[1].len()
                && reads[0].iter().zip(reads[1]).all(|(a, b)| a.same(b))
                && is.on[i] == was.on[i]
                && is.words[i] == was.words[i]
                && is.request.as_ref().map(|r| r[i]) == was.request.as_ref().map(|r| r[i])
        };
        let keeps = is.gives == was.gives && (0..reading.len()).all(|i| !reading[i] || same(i));
        keeps.then_some(()).ok_or(MOVES)
    }
}

impl Items {
    /// **By the words alone that a launch goes by** ([`Blind`]). Where the contract's launches get
    /// no pointer into a table and no word of it, and a run with other words there gave the same,
    /// what stands there is for its facts and its views alone: no kernel does another thing with
    /// another word, so none lets another request in by it, and there is nothing to change. Such
    /// tables count as everybody's, whole.
    #[must_use]
    pub fn of_seen_tables(mut self, blind: &Blind) -> Items {
        let unseen = joined(blind.tables().to_vec());
        self.words
            .iter_mut()
            .for_each(|w| w.retain(|(x, _)| both(&[*x], &unseen).is_empty()));
        self.of_all = joined([self.of_all, unseen].concat());
        self
    }

    /// **With the bytes `nobodys` that the launches may read and these items do not**: the entries
    /// of tables, and what is no table's, with the junk that may stand there. In the pool, whose
    /// spans are `pool`, that junk is a number: a kernel may read a row there and give it the
    /// weight 0.
    ///
    /// # Errors
    /// A frame without sizes.
    pub fn with_idle(mut self, at: &At<'_>, u: &Unit, nobodys: &[Span], pool: &[Span]) -> R<Items> {
        let sizes = frame_sizes(&at.d.plans[at.plan].frame, &at.args.ints)
            .map_err(|e| format!("no sizes: {e:?}"))?;
        // A buffer that is on the host, or that the setting leaves out, has no bytes on a GPU.
        let whole = |b: u64| {
            let (lo, hi) = *sizes.spans.get(us(b))?;
            span(at, BufferIx(b), 0, u64::try_from(hi - lo).ok()?).ok()
        };
        // What every item goes by, and what nobody may change.
        let known = self
            .words
            .iter()
            .flatten()
            .map(|x| x.0)
            .chain(self.left.values().flatten().copied());
        let nobodys = without(
            nobodys,
            &joined(known.chain(self.of_all.iter().copied()).collect()),
        );
        let tables: Vec<Span> = word_buffers(u.contract())
            .into_iter()
            .filter_map(whole)
            .collect();
        let nameless = without(&nobodys, &joined([&tables[..], &u.made_or_own].concat()));
        // A fact over one of them makes its buffer a table here; it is none that an item goes by.
        self.schedule = both(&nobodys, &joined(u.for_launches.clone()));
        let [none, zero, large] = FILLS;
        let of = |all: Vec<Span>, junk: [u8; 2]| all.into_iter().map(move |x| (x, junk));
        self.nameless = of(without(&nameless, pool), [none, large])
            .chain(of(both(&nameless, pool), [large, zero]))
            .collect();
        for table in tables {
            let inside =
                |x: &Span| x.gpu == table.gpu && table.at <= x.at && x.end() <= table.end();
            let of: Vec<Vec<Span>> = self
                .words
                .iter()
                .map(|w| w.iter().map(|x| x.0).filter(inside).collect())
                .collect();
            let mut words = self.words.iter().flatten().filter(|x| inside(&x.0));
            let Some((width, name)) = words.next().map(|x| (x.0.bytes, x.1 .0)) else {
                continue;
            };
            // Words of two widths in one buffer: nobody knows then where an entry begins, and these
            // stay open.
            if of.iter().flatten().any(|x| x.bytes != width) {
                continue;
            }
            let fits =
                |x: &Span| (x.at - table.at).is_multiple_of(width) && x.bytes.is_multiple_of(width);
            let entries: Vec<Span> = both(&nobodys, &[table]).into_iter().filter(fits).collect();
            if !entries.is_empty() {
                self.idle.push(Idle {
                    name,
                    width,
                    entries,
                    of,
                });
            }
        }
        // What the step uploaded and is left: in no entry, as the bytes up to the next table's
        // first one, or in a table of which no item has a word of one known width.
        let taken = self
            .idle
            .iter()
            .flat_map(|t| &t.entries)
            .chain(self.nameless.iter().map(|x| &x.0));
        let rest = both(
            &without(&nobodys, &joined(taken.copied().collect())),
            &joined(at.uploads.to_vec()),
        );
        for member in at.members {
            let entries: Vec<Span> = both(&rest, &[*member])
                .into_iter()
                .filter(|x| x.bytes.is_multiple_of(4))
                .collect();
            let live = self
                .words
                .iter()
                .flatten()
                .map(|x| x.0)
                .filter(|x| both(&[*x], &[*member]) == [*x]);
            let live = joined(live.collect());
            if !entries.is_empty() {
                self.beside.push(Beside { entries, live });
            }
        }
        Ok(self)
    }
}
