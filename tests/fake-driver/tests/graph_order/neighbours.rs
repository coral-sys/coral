//! **The neighbours' check on the open server** (`watched.rs`): the runs of a unit of a real step
//! on its GPUs. What its items read and give is worked out in `items.rs`.
use crate::engine::memory_on;
use crate::engine::own::Filled;
use crate::engine::planted;
use crate::engine::ranges::{joined, laid_in, without, Span};
use crate::engine::unit::{calls_on, works_in_place, word_buffers, At, Unit};
use crate::engine::{Bytes, Edit, Engine, Held, Ran, Setting};
use crate::fills::Stored;
use crate::items::{deciding, items_of, span, us, Asked, MOVES_ALONG};
use crate::qualify::decide::Answer;
use crate::watched::{self, laid, Piece};
use coral_oracle::views::same_for_every_item;
use coral_plan_ir::data::{kind_width, ArgData, LaunchData, VarData};
use coral_plan_analysis::args::DeviceAddr;
use coral_plan_analysis::byte_memory::ByteMemory;
use coral_plan_analysis::frame_sizes::frame_sizes;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

type R<T> = Result<T, String>;

/// How many pieces lie over the tables of [`Taken`] before they are written into them: whoever
/// reads a word looks through all.
const OVER: usize = 32;

/// **Words with which the facts hold**, and the step's tables with them there. The next ones are
/// asked over these, without another copy of all tables.
struct Taken {
    words: Vec<Piece>,
    /// Those of `words` that an item goes by, one for each table.
    of_items: Vec<Span>,
    /// The tables, each whole.
    tables: Vec<Piece>,
    /// The same bytes for whoever asks, and how many pieces lie over the tables there.
    mem: ByteMemory,
    over: usize,
}

impl Taken {
    /// What stands at `x`; `None` where no one table has all of it.
    fn at(&self, x: &Span) -> Option<Piece> {
        let has = |t: &&Piece| t.0.gpu == x.gpu && t.0.at <= x.at && x.end() <= t.0.end();
        let (at, bytes) = self.tables.iter().find(has)?;
        let from = usize::try_from(x.at - at.at).ok()?;
        let n = usize::try_from(x.bytes).ok()?;
        Some((*x, bytes.get(from..from + n)?.to_vec()))
    }

    /// `all` over what is there, for whoever asks. `first`: the row of the first GPU.
    fn lay(&mut self, all: &[Piece], first: u64) {
        for (at, bytes) in all {
            let place = DeviceAddr {
                device: first + at.gpu as u64,
                offset: at.at,
            };
            self.mem.replace(place, bytes.clone());
        }
        self.over += all.len();
    }
}

/// The unit on its GPUs, as the check runs it.
struct ServerUnit<'e, 'a, 'f> {
    e: &'e mut Engine<'a, 'f>,
    s: &'e Setting,
    u: &'e Unit,
    /// The pointer to move in each launch that has one, and which of them is moved.
    edits: Vec<Moved>,
    moved: usize,
    /// It with its items by the step's own words, and what no launch of it went by.
    asked: Asked<'e>,
    /// The words that earlier units made for it.
    made: Vec<Bytes>,
    /// Whether a refusal that is no fact was told.
    told: Cell<bool>,
    /// The words of the last question of [`watched::Unit::takes`] that was answered yes, and the
    /// unit under them: whether the items keep what they read is asked of the same words next.
    last: RefCell<Option<(Vec<Piece>, Unit)>>,
    /// The step's own words, for the questions of [`watched::Unit::facts_with`] beside nothing, and
    /// the words that it was found last to hold with beside others.
    taken: [RefCell<Option<Taken>>; 2],
    /// What the check filled since the last run, where it wrote nothing over it.
    filled: Filled,
    /// How often each question was asked, and the seconds that it took: the facts alone, the unit
    /// under other words, its items under them, the runs, the bytes that are put and read, and what
    /// a run may change.
    took: [Cell<(usize, f64)>; 6],
    /// When the log last had them.
    said: Cell<Instant>,
}

impl ServerUnit<'_, '_, '_> {
    fn since(&self, what: usize, start: Instant) {
        let (n, s) = self.took[what].get();
        self.took[what].set((n + 1, s + start.elapsed().as_secs_f64()));
        // A check of minutes says where it stands.
        if self.said.get().elapsed().as_secs() >= 60 {
            self.said.set(Instant::now());
            crate::say(&format!(
                "NEIGHBOURS: unit {}: so far {}",
                self.u.unit,
                self.times()
            ));
        }
    }

    /// How often each question was asked, and its seconds.
    fn times(&self) -> String {
        let what = [
            "its facts alone",
            "the unit under other words",
            "its items under them",
            "its runs",
            "its bytes put or read",
            "what may be changed",
        ];
        let one = |(what, x): (&str, &Cell<(usize, f64)>)| {
            format!("{what} {} times in {:.1} s", x.get().0, x.get().1)
        };
        what.into_iter()
            .zip(&self.took)
            .map(one)
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// The step's tables with `words` over them, as far as they lie in an upload.
    fn tables_with(&self, words: &[Piece]) -> Vec<Bytes> {
        let mut tables = self.e.tables(self.s);
        // Later pieces lie over earlier ones. A word in no upload is asked with those that earlier
        // units made.
        tables.extend(
            words
                .iter()
                .filter(|x| self.is_uploaded(&x.0))
                .map(|(at, bytes)| Bytes {
                    at: *at,
                    bytes: bytes.clone(),
                }),
        );
        tables
    }

    /// **Whether the facts of `unit` over words that no upload of the step holds are true with
    /// `words` where they say**: those that earlier units made, as they stand, but for the changed
    /// ones among them. Where no kernel runs there are none.
    fn late_facts(&self, words: &[Piece], unit: &Unit) -> bool {
        self.late_facts_over(self.tables_with(words), words, unit)
    }

    /// [`On::late_facts`], over the uploads `tables`.
    fn late_facts_over(&self, mut tables: Vec<Bytes>, words: &[Piece], unit: &Unit) -> bool {
        if unit.late.is_empty() || !crate::gpu::KERNELS_RUN {
            return true;
        }
        tables.extend(self.made.iter().cloned());
        tables.extend(
            words
                .iter()
                .filter(|x| !self.is_uploaded(&x.0))
                .map(|(at, bytes)| Bytes {
                    at: *at,
                    bytes: bytes.clone(),
                }),
        );
        unit.ask(&At {
            mem: &self.e.words_in(&tables),
            ..self.e.at(self.s)
        })
        .is_ok()
    }

    fn is_uploaded(&self, x: &Span) -> bool {
        self.e
            .at(self.s)
            .uploads
            .iter()
            .any(|u| u.gpu == x.gpu && u.at <= x.at && x.end() <= u.end())
    }
}

/// A moved pointer. Of a table's, on each GPU: the buffer, and the bytes with their place that the
/// pointer finds there.
type Moved = (Edit, Vec<(Span, Bytes)>);

impl watched::Unit for ServerUnit<'_, '_, '_> {
    fn put(&mut self, x: &[Piece]) -> R<()> {
        let start = Instant::now();
        self.filled.written(x.iter().map(|x| x.0));
        let put = self.e.put(
            &x.iter()
                .map(|(at, bytes)| Bytes {
                    at: *at,
                    bytes: bytes.clone(),
                })
                .collect::<Vec<_>>(),
        );
        self.since(4, start);
        put
    }

    fn get(&mut self, x: &[Span]) -> R<Vec<Piece>> {
        let start = Instant::now();
        let got = self.e.get(x)?;
        self.since(4, start);
        Ok(got.into_iter().map(|b| (b.at, b.bytes)).collect())
    }

    fn fill(&mut self, x: &[Span], byte: u8) -> R<()> {
        let start = Instant::now();
        self.filled = Filled::default();
        let filled = self.e.fill_all(x, byte);
        self.since(4, start);
        filled?;
        self.filled = Filled {
            at: x.to_vec(),
            byte,
        };
        Ok(())
    }

    fn worked_since(&self, start: Instant) {
        self.since(5, start);
    }

    fn run(&mut self, moved: bool) -> R<Ran> {
        let start = Instant::now();
        let edits: Vec<Edit> = self
            .edits
            .get(self.moved)
            .filter(|_| moved)
            .map(|x| x.0)
            .into_iter()
            .collect();
        // The run writes there, so nobody knows it after.
        let filled = std::mem::take(&mut self.filled);
        let ran = self.e.run_over(self.s, self.u, &edits, filled);
        self.since(3, start);
        ran
    }

    fn moves(&self) -> bool {
        !self.edits.is_empty()
    }

    fn moved_by(&self) -> isize {
        match self.edits.get(self.moved).map(|x| x.0) {
            Some(Edit::Pointer { by, .. }) if by < 0 => -1,
            _ => 1,
        }
    }

    fn launches(&self) -> Vec<usize> {
        self.edits.iter().map(|x| x.0.launch()).collect()
    }

    fn plant_in(&mut self, launch: usize) {
        self.moved = self
            .edits
            .iter()
            .position(|x| x.0.launch() == launch)
            .unwrap_or(self.edits.len());
    }

    fn writes(&self) -> Option<Vec<Span>> {
        Some(self.u.classes.may_write.clone())
    }

    fn takes(&self, words: &[Piece], moved: bool) -> R<Result<(), &'static str>> {
        let start = Instant::now();
        let found = self
            .edits
            .get(self.moved)
            .filter(|_| moved)
            .into_iter()
            .flat_map(|x| &x.1);
        let mut tables = self.tables_with(words);
        tables.extend(found.clone().map(|(of, x)| Bytes {
            at: *of,
            bytes: laid(&x.at, &x.bytes, words),
        }));
        // Another request's count need not fit its length, which no launch goes by: every other
        // fact has to hold.
        let changed: Vec<Span> = words.iter().map(|x| x.0).collect();
        // What the moved pointer finds lies in the step's tables too.
        let over: Vec<Span> = found.map(|x| x.0).chain(changed.iter().copied()).collect();
        let mem = self.e.words_in(&tables);
        let unit = self.asked.takes(
            &At {
                mem: &mem,
                ..self.e.at(self.s)
            },
            &changed,
            Some(&over),
        );
        self.since(1, start);
        let unit = match unit {
            Ok(unit) => unit,
            Err((kind, why)) => {
                // Once a unit, in full: the account has the kind alone.
                if kind != watched::FACT && !self.told.replace(true) {
                    crate::say(&format!("NEIGHBOURS: unit {}: {kind}: {why}", self.u.unit));
                }
                return Ok(Err(kind));
            }
        };
        let holds = self.late_facts_over(tables, words, &unit);
        // With words that earlier units made the views are walked over those too, which is another
        // question.
        let same =
            holds && !moved && self.made.is_empty() && words.iter().all(|x| self.is_uploaded(&x.0));
        *self.last.borrow_mut() = same.then(|| (words.to_vec(), unit));
        Ok(holds.then_some(()).ok_or(watched::FACT))
    }

    fn note(&self, text: &str) {
        crate::say(&format!(
            "NEIGHBOURS: unit {}: {text}; so far {}",
            self.u.unit,
            self.times()
        ));
    }

    fn facts(&self, words: &[Piece]) -> R<bool> {
        let start = Instant::now();
        let changed: Vec<Span> = words.iter().map(|x| x.0).collect();
        let mem = self.e.words_in(&self.tables_with(words));
        let hold = self.asked.facts_hold(
            &At {
                mem: &mem,
                ..self.e.at(self.s)
            },
            &changed,
            Some(&changed),
        );
        let hold = hold && self.late_facts(words, self.u);
        self.since(0, start);
        Ok(hold)
    }

    fn facts_with(&self, taken: &[Piece], more: &[Piece]) -> R<bool> {
        // Facts over words that earlier units made are asked over a memory of their own.
        if !self.u.late.is_empty() && crate::gpu::KERNELS_RUN {
            return self.facts(&[taken, more].concat());
        }
        let start = Instant::now();
        let at = self.e.at(self.s);
        // A word that is refused beside those that are taken is asked alone too, so both are kept.
        let alone = taken.is_empty();
        let mut known = self.taken[usize::from(!alone)].borrow_mut();
        let mut now = match known.take().filter(|x| x.words == taken) {
            Some(now) => now,
            None => {
                let all = self.tables_with(taken).into_iter().map(|b| (b.at, b.bytes));
                Taken {
                    words: taken.to_vec(),
                    of_items: self.asked.by_table(&at, taken.iter().map(|x| x.0)),
                    tables: laid_in(all),
                    mem: ByteMemory::empty(),
                    // Written below.
                    over: usize::MAX,
                }
            }
        };
        if now.over > OVER {
            now.mem = ByteMemory::empty();
            now.lay(&now.tables.clone(), at.first_row);
            now.over = 0;
        }
        let there: Vec<&Piece> = more.iter().filter(|x| self.is_uploaded(&x.0)).collect();
        let Some(was) = there
            .iter()
            .map(|x| now.at(&x.0))
            .collect::<Option<Vec<_>>>()
        else {
            return self.facts(&[taken, more].concat());
        };
        let new: Vec<Piece> = there.into_iter().cloned().collect();
        now.lay(&new, at.first_row);
        let over: Vec<Span> = more.iter().map(|x| x.0).collect();
        let of_items = self
            .asked
            .by_table(&at, now.of_items.iter().chain(&over).copied());
        let hold = self.asked.facts_hold_with(
            &At {
                mem: &now.mem,
                ..at
            },
            &of_items,
            &over,
        );
        if hold && !alone {
            now.tables = laid_in(std::mem::take(&mut now.tables).into_iter().chain(new));
            now.words.extend(more.iter().cloned());
            now.of_items = of_items;
        } else {
            now.lay(&was, at.first_row);
        }
        *known = Some(now);
        drop(known);
        self.since(0, start);
        Ok(hold)
    }

    fn keeps(&self, words: &[Piece], reading: &[bool]) -> Result<(), &'static str> {
        let start = Instant::now();
        let changed = words.iter().map(|(at, bytes)| Bytes {
            at: *at,
            bytes: bytes.clone(),
        });
        // A later one lies over an earlier one: a changed word may be one that an earlier unit
        // made.
        let made = self.made.iter().cloned();
        let tables: Vec<Bytes> = made.chain(self.e.tables(self.s)).chain(changed).collect();
        let mem = self.e.words_in(&tables);
        let changed: Vec<Span> = words.iter().map(|x| x.0).collect();
        let at = At {
            mem: &mem,
            ..self.e.at(self.s)
        };
        let last = self.last.borrow();
        let keeps = match last.as_ref().filter(|x| x.0 == words) {
            Some((_, unit)) => self.asked.keeps(&at, unit, reading),
            None => {
                let unit = self
                    .asked
                    .takes(&at, &changed, Some(&changed))
                    .map_err(|_| watched::NO_ITEMS);
                unit.and_then(|unit| self.asked.keeps(&at, &unit, reading))
            }
        };
        self.since(2, start);
        keeps
    }
}

/// Of a launch's slot on one GPU: whether it is a table's, the row's bytes, and the buffer's.
type OnGpu = (bool, i64, Span);

/// **Of each launch of the unit that has one, a pointer to rows of an input, moved by one of
/// them**, and the launches whose pointers cannot be moved safely: one row on, or one back where
/// there is no room after the buffer. No launch may leave what the server holds by it. So it is a
/// pointer to numbers in the step's storage, which the runner puts back; else one to a table that
/// the step uploaded and that places no result, where the rows would still find legal words: the
/// table as the unit would see it keeps every fact at the entry. One that shares a fact with a word
/// of the unit's own is not taken: that fact is asked of the table where it lies, and the launch
/// would go by another. An edit moves the slot on every GPU that launches the unit, so all of this
/// holds on each.
///
/// None is moved of a launch that works in place ([`works_in_place`]): no run would show it.
///
/// # Errors
/// The GPU's, and launches that are not the graph's calls.
fn one_row_on(e: &mut Engine<'_, '_>, s: &Setting, u: &Unit) -> R<(Vec<Moved>, BTreeSet<usize>)> {
    let c = u.contract();
    let (placing, index, beside_own) = (deciding(c), word_buffers(c), u.beside_own(None));
    let mut slots: BTreeMap<(usize, usize), Vec<OnGpu>> = BTreeMap::new();
    let mut in_place = BTreeSet::<usize>::new();
    let at = e.at(s);
    let Ok(sizes) = frame_sizes(&at.d.plans[at.plan].frame, &at.args.ints) else {
        return Ok(Default::default());
    };
    for (gpu, (from, to)) in u.calls.iter().enumerate() {
        let calls = calls_on(c, at.first_row + gpu as u64);
        in_place.extend(
            (0..)
                .zip(&calls)
                .filter(|(_, (event, l))| works_in_place(&c.events[*event], l))
                .map(|x| x.0),
        );
        let here: Vec<&LaunchData> = calls.into_iter().map(|x| x.1).collect();
        if here.len() != to - from {
            return Err(format!(
                "unit {}: {} launches on GPU {gpu}, and {} calls",
                u.unit,
                here.len(),
                to - from
            ));
        }
        for (launch, l) in here.into_iter().enumerate().filter(|x| x.1.comm.is_none()) {
            for (slot, arg) in l.args.iter().enumerate() {
                let ArgData::Ptr { buffer, .. } = arg else {
                    continue;
                };
                let row = c
                    .inputs
                    .iter()
                    .filter(|p| !same_for_every_item(p))
                    .find_map(|p| {
                        let codec = u.format(&p.view).map_or("", |row| row.id.as_str());
                        p.view.cells.iter().enumerate().find_map(|(cell, x)| {
                            let number =
                                Stored::of(codec, cell).is_some() && !index.contains(&buffer.0);
                            let is_own = number && x.buffer == *buffer && x.offset.words.is_empty();
                            let own = is_own.then_some((false, &x.offset.linear, 1));
                            let still =
                                placing.contains(&buffer.0) || beside_own.contains(&buffer.0);
                            let word = x
                                .offset
                                .words
                                .iter()
                                .find(|w| w.1.buffer == *buffer && !still);
                            let (table, line, width) =
                                own.or(word.map(|w| (true, &w.1.index, kind_width(&w.1.kind))))?;
                            let step = line
                                .terms
                                .iter()
                                .find(|t| matches!(t.1, VarData::Dim(0)) && t.0 > 0)?
                                .0;
                            Some((table, step.checked_mul(i64::try_from(width).ok()?)?))
                        })
                    });
                let (Some((table, by)), Some(&(lo, hi))) = (row, sizes.spans.get(us(buffer.0)))
                else {
                    continue;
                };
                let Ok(whole) = u64::try_from(hi - lo) else {
                    continue;
                };
                slots.entry((launch, slot)).or_default().push((
                    table,
                    by,
                    span(&at, *buffer, 0, whole)?,
                ));
            }
        }
    }
    let gpus = u.calls.iter().filter(|c| c.0 < c.1).count();
    let alike = |x: &[(bool, i64, Span)]| {
        x.len() == gpus && x.iter().all(|y| (y.0, y.1) == (x[0].0, x[0].1))
    };
    let all = slots.into_iter().filter(|x| alike(&x.1));
    let mut all: Vec<(bool, usize, usize, i64, Vec<Span>)> = all
        .map(|((launch, slot), x)| {
            (
                x[0].0,
                launch,
                slot,
                x[0].1,
                x.into_iter().map(|y| y.2).collect(),
            )
        })
        .collect();
    all.sort_unstable();
    let storage = joined(
        e.held(s)
            .into_iter()
            .filter(|h| h.0 == Held::Storage)
            .map(|h| h.2)
            .collect(),
    );
    let uploads = joined(at.uploads.to_vec());
    let (mut out, mut left) = (
        Vec::<Moved>::new(),
        all.iter().map(|x| x.1).collect::<BTreeSet<_>>(),
    );
    for (table, launch, slot, by, of) in all {
        for by in [by, -by] {
            if !left.contains(&launch) || in_place.contains(&launch) {
                break;
            }
            let there: Option<Vec<Span>> = of
                .iter()
                .map(|x| {
                    Some(Span {
                        at: x.at.checked_add_signed(by)?,
                        ..*x
                    })
                })
                .collect();
            let Some(there) = there else { continue };
            let held = if table { &uploads } else { &storage };
            if !without(&joined([&of[..], &there[..]].concat()), held).is_empty() {
                continue;
            }
            let mut found = vec![];
            if table {
                found = of.iter().copied().zip(e.get(&there)?).collect();
                let as_found = found.iter().map(|(of, x): &(Span, Bytes)| Bytes {
                    at: *of,
                    bytes: x.bytes.clone(),
                });
                let tables: Vec<Bytes> = e.tables(s).into_iter().chain(as_found).collect();
                if e.unit_under(s, u.unit, &tables).is_err() {
                    continue;
                }
            }
            left.remove(&launch);
            out.push((Edit::Pointer { launch, slot, by }, found));
        }
    }
    out.sort_by_key(|x| x.0.launch());
    Ok((out, left))
}

/// **The check on unit `u` at the step of `s`**, from its inputs as they stand. Every byte that it
/// changed is put back. `near` is what other units of the step may write in the memory that
/// outlives it.
///
/// # Errors
/// The run is broken: a view, or the GPU.
pub fn ask(e: &mut Engine<'_, '_>, s: &Setting, u: &Unit, near: &[Span]) -> R<Answer> {
    // A contract that states no value names no row, so none has a neighbour.
    if u.items == 1 || u.alone {
        return Ok(Answer::OneItem);
    }
    let what: Vec<&str> = u.operators().iter().map(|o| o.id.as_str()).collect();
    let tell = |text: String| crate::say(&format!("NEIGHBOURS: unit {} {what:?}: {text}", u.unit));
    tell(format!("begins, {} items", u.items));
    let weights = joined(
        e.held(s)
            .into_iter()
            .filter(|h| h.0 == Held::Weight)
            .map(|h| h.2)
            .collect(),
    );
    let items = match items_of(&e.at(s), &s.rows, &weights, u) {
        // This contract alone is not asked; any other error ends the run.
        Err(why) if why.ends_with(MOVES_ALONG) => return Ok(Answer::NotAsked(why)),
        items => items?,
    };
    // Asked here again, with the kernels that stand now. Where a launch goes by one, the memory
    // check tells the fault, and nothing is left out.
    let (blind, odd) = memory_on::gone_by(&mut memory_on::On { e: &mut *e, s, u }, near)?;
    let items = items.of_seen_tables(&blind);
    let left_out = blind.tables().iter().map(|x| x.bytes).sum::<u64>();
    tell(format!(
        "{left_out} bytes of tables that no launch of it goes by{}",
        odd.map_or(String::new(), |x| format!(": {x}"))
    ));
    tell(format!(
        "its items are known, {} strips read",
        items.reads.iter().map(Vec::len).sum::<usize>()
    ));
    let inputs = (0..u.contract().inputs.len()).flat_map(|p| u.input(p));
    // The index words' tables, and what its events read and no port names, such as an error word or
    // the rows after the step's own: `with_idle` sorts them for the runs of their own.
    let nobodys = [&u.tables[..], &u.classes.kept, &u.classes.unnamed].concat();
    let words: Vec<Span> = items.words.iter().flatten().map(|x| x.0).collect();
    let made = items.left.values().flatten();
    let read = joined(
        inputs
            .chain(&nobodys)
            .chain(&words)
            .chain(made)
            .chain(&items.of_all)
            .copied()
            .collect(),
    );
    let read = without(&read, &weights);
    let nobodys = without(&without(&joined(nobodys), &joined(words)), &weights);
    let free = without(&joined(u.classes.may_write.clone()), &read);
    let pool = joined(
        e.held(s)
            .into_iter()
            .filter(|h| h.0 == Held::Pool)
            .map(|h| h.2)
            .collect(),
    );
    let items = items.with_idle(&e.at(s), u, &nobodys, &pool)?;
    let entries = items
        .idle
        .iter()
        .flat_map(|t| &t.entries)
        .map(|x| x.bytes)
        .sum::<u64>();
    let nameless = items.nameless.iter().map(|x| x.0.bytes).sum::<u64>();
    let beside = items
        .beside
        .iter()
        .flat_map(|t| &t.entries)
        .map(|x| x.bytes)
        .sum::<u64>();
    tell(format!(
        "{entries} bytes of its tables that no item goes by, {beside} bytes there in no entry, {nameless} bytes that no port names"
    ));
    // With no pointer to move the check gives each row the next one's words, or lays a wrong result
    // by hand.
    let still = planted::unmoved();
    let (edits, fixed) = if still {
        (vec![], BTreeSet::new())
    } else {
        one_row_on(e, s, u)?
    };
    tell(format!(
        "the pointers to move are {:?}",
        edits.iter().map(|x| x.0).collect::<Vec<_>>()
    ));
    let some = !edits.is_empty();
    let words = joined(items.words.iter().flatten().map(|x| x.0).collect());
    let after = e.at(s).after_items(u.contract(), u.items);
    match &after {
        Some(b) => tell(format!(
            "its items go by {} bytes of words",
            b.iter().map(|x| x.2.len()).sum::<usize>()
        )),
        None => tell(
            "nobody can say by which words its items go: they are worked out for each question"
                .into(),
        ),
    }
    let (words, after) = (&words[..], after.as_ref());
    let asked = Asked {
        u,
        items: &items,
        words,
        blind: &blind,
        after,
        rows: &s.rows,
        weights: &weights,
    };
    let made = e.get(&u.made)?;
    let (told, last, took) = (
        Cell::new(false),
        RefCell::new(None),
        [const { Cell::new((0, 0.0)) }; 6],
    );
    let start = Instant::now();
    let mut on = ServerUnit {
        e,
        s,
        u,
        edits,
        moved: 0,
        asked,
        made,
        told,
        last,
        taken: Default::default(),
        filled: Filled::default(),
        took,
        said: Cell::new(start),
    };
    let mut answer = watched::ask(&mut on, &items, &read, &nobodys, &free);
    if let Ok(Answer::Asked(found)) = &mut answer {
        let fixed = fixed
            .iter()
            .filter(|_| some)
            .map(|l| watched::one_row_on_in(*l));
        found
            .open
            .extend(fixed.map(|x| format!("{x}: it has none that can be moved safely")));
        if still {
            found
                .open
                .push("a pointer moved: none was, by --plants unmoved".into());
        }
    }
    tell(format!(
        "asked in {:.1} s: {}",
        start.elapsed().as_secs_f64(),
        on.times()
    ));
    answer
}
