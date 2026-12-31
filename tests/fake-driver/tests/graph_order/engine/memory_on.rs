//! **The memory check on the open server** ([`super::memory`]): one unit of a real step's plan, on
//! the GPU, as the check wants it; and a pass over a step.
use crate::qualify::decide::EXIT_FACT;
use super::memory::{
    self, Controls, ask_near, left_out, marks, changed_in_place, masked, plants, Answer, InPlace,
    Shown, Spoilt,
};
use super::elsewhere::{elsewhere, Elsewhere, There};
use super::notes::{self, NONE_DUE, NOTES, PLANTED};
use super::notes_on::of_unit;
use super::pointers::{self, moved, Pointers};
use super::planted;
use super::pointers_on::told;
use super::ranges::{both, bytes, joined, without, Span};
use super::seen::{self, Blind};
use super::unit::{falling, words_in_fact, Unit, BROKEN_BYTES};
use super::words::{self, chosen, others};
use super::words_on::WithTables;
use super::{Bytes, Edit, Engine, Held, How, LastPage, Ran, Request, Setting, OWN_WORDS, R};
use crate::drive::{on, GREEDY};
use crate::fills::Stored;
use crate::{gpu, say};
use coral_oracle::judge::stored::number_of;
use coral_oracle::judge::stored::Elem;
use coral_plan_ir::data::{AssertData, ViewData};
use coral_plan_analysis::args::DeviceAddr;
use coral_plan_analysis::byte_memory::ByteMemory;
use coral_oracle::questions::{JUNK, WORD_OF_LAST_PAGE};
use coral_tester_facts::int_facts::ints_ok;
use std::collections::{BTreeMap, BTreeSet};

/// Unit `u` of the setting `s`.
pub struct On<'x, 'a, 'f> {
    pub e: &'x mut Engine<'a, 'f>,
    pub s: &'x Setting,
    pub u: &'x Unit,
}

impl On<'_, '_, '_> {
    /// What kernels and operators it has, for the lines of the result.
    fn operators(&self) -> Vec<&str> {
        self.u.operators().iter().map(|o| o.id.as_str()).collect()
    }
}

impl memory::Unit for On<'_, '_, '_> {
    fn name(&self) -> String {
        format!("unit {} {:?}", self.u.unit, self.operators())
    }

    /// Launches count from the unit's first on each GPU, and an edit is made on each.
    fn launches(&self) -> usize {
        self.u.calls.iter().map(|c| c.1 - c.0).max().unwrap_or(0)
    }

    fn held(&self) -> Vec<(memory::Held, String, Span)> {
        let kind = |k: Held| match k {
            Held::Storage => memory::Held::Storage,
            Held::Pool | Held::Values => memory::Held::Pool,
            Held::Table | Held::Weight => memory::Held::Still,
        };
        self.e
            .held(self.s)
            .into_iter()
            .map(|(k, name, at)| (kind(k), name, at))
            .collect()
    }

    fn inputs(&self) -> Vec<Span> {
        joined([self.u.read(), self.u.tables.clone()].concat())
    }

    fn outputs(&self) -> Vec<Span> {
        self.u.results()
    }

    fn claims_each_byte(&self) -> bool {
        !self.u.alone
    }

    fn may_write(&self) -> Vec<Span> {
        self.u.classes.may_write.clone()
    }

    /// With no value stated nothing is read that is not an input here.
    fn unnamed(&self) -> Vec<Span> {
        if self.u.alone {
            vec![]
        } else {
            self.u.classes.unnamed.clone()
        }
    }

    fn own_pages(&self) -> R<Vec<Span>> {
        if both(&self.inputs(), &pool(self)).is_empty() {
            return Ok(vec![]);
        }
        self.e.pages(self.s)
    }

    fn uploaded(&self) -> Vec<Span> {
        self.e.members(self.s).into_iter().map(|x| x.1).collect()
    }

    fn get_each(&mut self, x: &[Span], f: &mut dyn FnMut(Span, &[u8]) -> R<()>) -> R<()> {
        self.e.get_each(x, &mut |at, piece| f(*at, piece))
    }

    fn get_all(&mut self, x: &[Span]) -> R<Vec<(Span, Vec<u8>)>> {
        let pieces = self.e.pieces(x)?;
        let all = self.e.get(&pieces)?;
        Ok(all.into_iter().map(|b| (b.at, b.bytes)).collect())
    }

    fn marked(&mut self, x: &[Span]) -> R<Vec<(Span, u64)>> {
        self.e.marks_of(x)
    }

    fn odd_ones(&mut self, x: &[Span], odd: &memory::Odd<'_>) -> R<Vec<(usize, u64)>> {
        let all = self.e.blocks_of(x, &|at, block| {
            let places = odd(at, block)?.into_iter();
            Ok(places
                .map(|k| (at.gpu, at.at + k as u64))
                .collect::<Vec<_>>())
        })?;
        Ok(all.into_iter().flat_map(|x| x.1).flatten().collect())
    }

    fn put(&mut self, gpu: usize, at: u64, bytes: &[u8]) -> R<()> {
        // A word of a table, before the launches that go by it.
        if bytes.len() <= 8 {
            let has = |s: &Span| s.gpu == gpu && s.at <= at && at < s.end();
            if let Some((name, s)) = self.e.members(self.s).into_iter().find(|m| has(&m.1)) {
                let (unit, from) = (self.u.unit, at - s.at);
                say(&format!(
                    "MEMORY unit {unit}: the check writes {bytes:x?} at byte {from} of {name}, GPU {gpu}"
                ));
            }
        }
        self.e.put(&[Bytes {
            at: Span {
                gpu,
                at,
                bytes: bytes.len() as u64,
            },
            bytes: bytes.to_vec(),
        }])
    }

    fn put_all(&mut self, x: &[(Span, Vec<u8>)]) -> R<()> {
        self.e
            .put_these(&x.iter().map(|(at, b)| (*at, &b[..])).collect::<Vec<_>>())
    }

    fn fill(&mut self, x: &[Span], byte: u8) -> R<()> {
        self.e.fill_all(x, byte)
    }

    fn fill_local(&mut self, byte: u8) -> R<bool> {
        if gpu::KERNELS_RUN {
            let gpus = self
                .e
                .f
                .gpus
                .iter()
                .map(|g| on(g, |b| Ok(b.probe_dev().ordinal())));
            let kept = crate::card::fill_local(byte, &gpus.collect::<R<Vec<i32>>>()?)?;
            // The first launch would find this fill, a later one what the launch before it left: so
            // each gets one of its own.
            self.e.fill_before_each(byte);
            Ok(kept)
        } else {
            Ok(false)
        }
    }

    fn run(&mut self, edit: Option<memory::Edit>) -> R<Ran> {
        let edit = edit.map(|e| match e {
            memory::Edit::Leave { launch } => Edit::Leave { launch },
            memory::Edit::Pointer { launch, slot, by } => Edit::Pointer { launch, slot, by },
        });
        self.e.run(self.s, self.u, How::Launches, edit.as_slice())
    }
}

impl memory::ByteAccess for Engine<'_, '_> {
    fn marked(&mut self, x: &[Span]) -> R<Vec<(Span, u64)>> {
        self.marks_of(x)
    }

    fn one(&mut self, at: Span) -> R<u8> {
        self.get(&[at])?
            .first()
            .and_then(|b| b.bytes.first().copied())
            .ok_or_else(|| format!("no byte at {at:?}"))
    }

    fn set_one(&mut self, at: Span, x: u8) -> R<()> {
        self.put(&[Bytes { at, bytes: vec![x] }])
    }
}

impl Elsewhere for On<'_, '_, '_> {
    fn buffers(&self) -> R<Vec<Span>> {
        let all = self
            .pointers()?
            .into_iter()
            .flat_map(|slot| slot.on)
            .map(|on| on.buffer)
            .collect();
        Ok(both(&joined(all), &joined(self.s.storage.clone())))
    }

    fn index(&self) -> Vec<Span> {
        self.u.made_or_own.clone()
    }

    fn spare(&self) -> R<Vec<Span>> {
        // The free pages of the pool: whatever stands there is an earlier owner's, and it is put
        // back.
        let own = [
            self.e.pages(self.s)?,
            memory::Unit::inputs(self),
            self.u.classes.may_write.clone(),
        ];
        let more = [self.u.classes.unnamed.clone(), self.u.classes.kept.clone()];
        let taken = joined([own.concat(), more.concat()].concat());
        let pools = self
            .e
            .held(self.s)
            .into_iter()
            .filter(|h| h.0 == Held::Pool);
        Ok(pools.flat_map(|h| without(&[h.2], &taken)).collect())
    }

    fn run_moved(&mut self, to: &[(Span, i64)]) -> R<()> {
        self.e.run_moved(self.s, self.u, to)
    }
}

/// The pool of pages, and the store of states.
fn pool(on: &On<'_, '_, '_>) -> Vec<Span> {
    joined(
        on.e.held(on.s)
            .into_iter()
            .filter(|h| h.0 == Held::Pool)
            .map(|h| h.2)
            .collect(),
    )
}

/// How the numbers of `v` are stored; none for a format that is not known here.
pub(super) fn stored(u: &Unit, v: &ViewData) -> Option<Elem> {
    u.format(v)
        .and_then(|f| number_of(&f.id, &f.attributes).ok())
}

/// How many bytes `x` lays.
fn bytes_of(x: &words::Laid) -> u64 {
    x.iter().map(|x| x.0.bytes).sum()
}

/// Rows for bad numbers: the cell where a number is stored in several, and the format, none for
/// bytes that take any, with the bytes.
type CellRows = (Option<usize>, (Option<Elem>, Vec<Span>));

/// Whether one bad number can be put over cells of format `x`. Of codes with scales a cell holds
/// the one or the other, and each has its own ([`memory::by_cell`]).
pub(super) fn floating(x: Elem) -> bool {
    x.is_floating() && x != Elem::Scaled
}

/// The bytes that each live item of each output finds as its input and writes over, with the item's
/// number.
fn in_place(on: &On<'_, '_, '_>) -> R<Vec<(i64, Vec<Span>)>> {
    let inputs = joined(
        (0..on.u.contract().inputs.len())
            .flat_map(|p| on.u.input(p))
            .copied()
            .collect(),
    );
    let at = on.e.at(on.s);
    let mut all: BTreeMap<(usize, i64), Vec<Span>> = BTreeMap::new();
    for (o, output) in on.u.contract().outputs.iter().enumerate() {
        for (item, _, span) in at.cells(&output.view)? {
            all.entry((o, item)).or_default().push(span);
        }
    }
    let all = all
        .into_iter()
        .map(|((_, item), x)| (item, both(&joined(x), &inputs)));
    Ok(all.filter(|x| !x.1.is_empty()).collect())
}

/// **Each entry fact that the step has at its edge nowhere, with a row's own whole number that has
/// it there laid by hand**, as the last of all experts, which a step's choice may name for no row:
/// the unit is asked with it all that a step that has it is asked ([`memory::beside_numbers`]). By
/// the fact's name, the number and what came of it. A fact over the words that lead to rows is none
/// of these: the numbers after such a word are asked in the steps that have it. Where the values
/// check has a row beside the number, that says what the results are. Without kernels nobody asks
/// anything: which numbers a card would lay is said.
fn at_edges_by_hand(
    on: &mut On<'_, '_, '_>,
    near: &[Span],
    blind: &Blind,
) -> R<BTreeMap<String, (i64, memory::ByHand)>> {
    let (s, u) = (on.s, on.u);
    let whole = |p: &usize| stored(u, &u.contract().inputs[*p].view).is_some_and(Elem::is_integer);
    let ports = (0..u.contract().inputs.len())
        .filter(whole)
        .flat_map(|p| u.input(p))
        .copied();
    let values = without(&joined(ports.collect()), &u.classes.may_write);
    if values.is_empty() {
        return Ok(BTreeMap::new());
    }
    let found = WithTables::new(&mut *on.e, s, u)?.at_edges(blind, &values);
    let laid = found
        .into_iter()
        .filter_map(|(fact, word)| Some((fact, word?)));
    if !gpu::KERNELS_RUN {
        let laid: Vec<_> = laid.map(|(fact, x)| (fact, x.1)).collect();
        say(&format!(
            "MEMORY unit {}: numbers that a card's run lays by hand: {laid:?}",
            u.unit
        ));
        return Ok(BTreeMap::new());
    }
    let items: Vec<Vec<Span>> = in_place(on)?.into_iter().map(|x| x.1).collect();
    let mut out = BTreeMap::new();
    for (fact, (at, number, bytes)) in laid {
        out.insert(
            fact,
            (
                number,
                memory::beside_numbers(on, near, &items, &[(at, bytes)])?,
            ),
        );
    }
    Ok(out)
}

/// **Other numbers of the items `left`**, each with the bytes that it writes over: of an item the
/// words of its inputs of whole numbers, as a row's position, that the step uploads and no launch
/// writes, with what they are to hold ([`words::another_each`]). Each is chosen with the ones
/// before it laid, so the launches may be given all of them together. An item without such a word,
/// as a row of a sum over two cards, gets ones in its other inputs ([`memory::beside_own`]). None
/// where an item has neither.
fn other_numbers(on: &mut On<'_, '_, '_>, left: &[(i64, &[Span])]) -> R<Option<words::Laid>> {
    let (s, u) = (on.s, on.u);
    let sent = without(&joined(s.uploads.clone()), &u.classes.may_write);
    let weights = joined(
        on.e.held(s)
            .into_iter()
            .filter(|h| h.0 == Held::Weight)
            .map(|h| h.2)
            .collect(),
    );
    // One item may be left on both cards.
    let mut own: BTreeMap<i64, Vec<Span>> = BTreeMap::new();
    left.iter()
        .for_each(|(item, of)| own.entry(*item).or_default().extend_from_slice(of));
    let mut of: BTreeMap<i64, BTreeSet<Span>> = BTreeMap::new();
    let mut parts: BTreeMap<i64, Vec<(Span, Vec<u8>)>> = BTreeMap::new();
    for port in &u.contract().inputs {
        let Some(x) = stored(u, &port.view).filter(|x| x.is_integer() || floating(*x)) else {
            continue;
        };
        let bytes = x.bytes() as u64;
        for (item, _, run) in
            on.e.at(s)
                .cells(&port.view)?
                .into_iter()
                .filter(|x| own.contains_key(&x.0))
        {
            if x.is_integer() {
                let words =
                    (run.at..run.end())
                        .step_by(x.bytes())
                        .map(|at| Span { at, bytes, ..run });
                of.entry(item)
                    .or_default()
                    .extend(words.filter(|w| both(&[*w], &sent) == [*w]));
            } else {
                let live = without(&[run], &weights);
                parts
                    .entry(item)
                    .or_default()
                    .extend(live.into_iter().map(|s| (s, x.encode(1.0))));
            }
        }
    }
    let (with, without_a_word): (Vec<i64>, Vec<i64>) = own
        .keys()
        .partition(|item| of.get(item).is_some_and(|words| !words.is_empty()));
    let words: Vec<Vec<Span>> = with
        .iter()
        .map(|item| of[item].iter().copied().collect())
        .collect();
    let Some(mut laid) = words::another_each(&mut WithTables::new(&mut *on.e, s, u)?, &words)?
    else {
        return Ok(None);
    };
    for item in without_a_word {
        let ones = memory::beside_own(parts.get(&item).map_or(&[], Vec::as_slice), &own[&item]);
        if ones.is_empty() {
            return Ok(None);
        }
        laid.extend(ones);
    }
    Ok(Some(laid))
}

/// **A unit's own bad rows**: every live number of its floating inputs, but for the weights, is NaN
/// and then infinity. It is a fault if it then writes elsewhere, or if an exit fact of its contract
/// does not hold any more: such a fact gives a sampler's pick its range, and the next step looks
/// the embedding up by the pick. A fact that does not hold after good rows either is not asked, and
/// told. On the fake no kernel gives a result, so no fact is asked there. `near` is as in
/// [`check`].
fn bad_rows(on: &mut On<'_, '_, '_>, near: &[Span], said: &mut Said) -> R<()> {
    let weights = joined(
        on.e.held(on.s)
            .into_iter()
            .filter(|h| h.0 == Held::Weight)
            .map(|h| h.2)
            .collect(),
    );
    let u = on.u;
    // By the format of its numbers, none for bytes that take any; and the cell where a number is
    // stored in several.
    let mut rows: Vec<CellRows> = vec![];
    // Codes with scales, those of them that lie in `among`: a code and the scale of its block, each
    // no number by itself.
    let coded = |on: &On<'_, '_, '_>, v: &ViewData, among: &[Span]| -> R<Vec<CellRows>> {
        let cells: Vec<(usize, Span)> =
            on.e.at(on.s)
                .cells(v)?
                .into_iter()
                .map(|(_, cell, x)| (cell, x))
                .collect();
        let id = u.format(v).map_or("", |f| f.id.as_str());
        let form = |cell| match Stored::of(id, cell)? {
            Stored::Bf16 => Some((cell, Elem::Bf16)),
            Stored::F32 => Some((cell, Elem::F32)),
            Stored::Fp8E4m3 => Some((cell, Elem::E4m3)),
        };
        let all = memory::by_cell(&cells, &form).map_err(|why| format!("bad rows: {why}"))?;
        Ok(all
            .into_iter()
            .map(|((cell, x), of)| (Some(cell), (Some(x), both(&of, among))))
            .collect())
    };
    for (p, port) in u.contract().inputs.iter().enumerate() {
        let own = without(&joined(u.input(p).to_vec()), &weights);
        match stored(u, &port.view) {
            _ if own.is_empty() => {}
            Some(x) if x.is_integer() => {}
            Some(x) if floating(x) => rows.push((None, (Some(x), own))),
            Some(Elem::Scaled) => rows.extend(coded(on, &port.view, &own)?),
            _ => said.open.push(format!(
                "bad rows in input {p}: no bad number is known of its format {:?}",
                u.format(&port.view).map(|f| &f.id)
            )),
        }
    }
    if u.alone {
        // Nobody says what its inputs hold: all that its events read, but for the weights, what a
        // launch of it wrote and the index words, those made on the GPU too. A whole number there
        // is in no fact, so no launch goes by it, and it takes any bytes too.
        let own = without(
            &u.read(),
            &joined([weights.clone(), u.tables.clone(), u.made_or_own.clone()].concat()),
        );
        let at = on.e.at(on.s);
        // Two views may read the same bytes: the first one's format counts, or the second's numbers
        // would be taken for a write.
        let mut taken = vec![];
        for v in u.contract().events.iter().flat_map(|e| &e.reads) {
            let read = joined(at.runs(v, false)?.into_iter().map(|r| r.1).collect());
            let new = without(&both(&read, &own), &taken);
            taken = joined([taken, new.clone()].concat());
            if stored(u, v) == Some(Elem::Scaled) {
                rows.extend(coded(on, v, &new)?);
                continue;
            }
            let whole = |x: &Elem| new.iter().all(|s| s.bytes.is_multiple_of(x.bytes() as u64));
            rows.push((
                None,
                (stored(u, v).filter(|x| floating(*x)).filter(whole), new),
            ));
        }
    }
    if rows.iter().all(|x| x.1 .1.is_empty()) && !u.alone {
        // No row of it can be bad, as of a lookup by a token: there is no question.
        return Ok(());
    }
    let facts: Vec<(usize, &AssertData)> = u
        .contract()
        .events
        .iter()
        .enumerate()
        .flat_map(|(e, x)| x.int_post.iter().map(move |f| (e, f)))
        .collect();
    // The facts that do not hold, by their numbers among `facts`, each with the reason.
    let broken = |on: &mut On<'_, '_, '_>| -> R<Vec<(usize, String)>> {
        if facts.is_empty() || !gpu::KERNELS_RUN {
            return Ok(vec![]);
        }
        let known = joined(
            [
                on.s.uploads.clone(),
                u.made.clone(),
                u.classes.may_write.clone(),
            ]
            .concat(),
        );
        let (args, first) = (&on.s.args, on.e.first_row);
        let mut mem = ByteMemory::empty();
        for x in on.e.get(&known)? {
            mem.replace(
                DeviceAddr {
                    device: first + x.at.gpu as u64,
                    offset: x.at.at,
                },
                x.bytes,
            );
        }
        let why = |(k, (e, f)): (usize, &(usize, &AssertData))| {
            let odd = ints_ok(std::slice::from_ref(*f), &mem, args).err()?;
            Some((k, format!("exit fact {k} of event {e}: {odd:?}")))
        };
        Ok(facts.iter().enumerate().filter_map(why).collect())
    };
    let mut before = vec![];
    let mut behind = Spoilt::new(on)?;
    let odd = behind.run(near, &[], &mut |on| {
        before = broken(on)?;
        Ok(())
    })?;
    said.faults.extend(odd.iter().map(|f| {
        format!(
            "behind its own rows: {:?}, {} bytes in {} from {:x} on",
            f.fault, f.bytes, f.range, f.at
        )
    }));
    // The outputs of whole numbers, by which a later unit or step may look something up.
    let is_whole = |v: &ViewData| stored(u, v).is_some_and(Elem::is_integer);
    for (o, x) in u
        .contract()
        .outputs
        .iter()
        .enumerate()
        .filter(|(_, o)| stored(u, &o.view).is_none())
    {
        said.open.push(format!(
            "the range of output {o}: its format {:?} is not known",
            u.format(&x.view).map(|f| &f.id)
        ));
    }
    // By output, with the bytes of a number.
    let width = |v: &ViewData| stored(u, v).map_or(1, Elem::bytes);
    let whole = u.contract().outputs.iter().enumerate();
    let mut each: Vec<(Vec<Span>, usize)> = whole
        .filter(|(_, o)| is_whole(&o.view))
        .map(|(o, x)| (u.output(o).to_vec(), width(&x.view)))
        .collect();
    let runs_of = |on: &On<'_, '_, '_>, v: &ViewData| -> R<Vec<Span>> {
        let runs = on.e.at(on.s).runs(v, false)?;
        Ok(joined(runs.into_iter().map(|r| r.1).collect()))
    };
    if u.alone {
        for v in u.contract().events.iter().flat_map(|e| &e.writes) {
            if is_whole(v) {
                each.push((runs_of(behind.unit(), v)?, width(v)));
            }
        }
    }
    // With values too: a fact about whole numbers that no output has, such as a counter that the
    // last launch sets back for the next layer.
    let mut named = BTreeSet::new();
    facts.iter().for_each(|(_, f)| words_in_fact(f, &mut named));
    let beside = |v: &&ViewData| {
        !u.alone && is_whole(v) && v.cells.iter().any(|x| named.contains(&x.buffer.0))
    };
    let beside: Vec<&ViewData> = u
        .contract()
        .events
        .iter()
        .flat_map(|e| &e.writes)
        .filter(beside)
        .collect();
    let counted: BTreeSet<u64> = beside
        .iter()
        .flat_map(|v| &v.cells)
        .map(|x| x.buffer.0)
        .collect();
    for v in beside {
        each.push((runs_of(behind.unit(), v)?, width(v)));
    }
    each.retain(|x| !x.0.is_empty());
    let whole = joined(each.iter().flat_map(|x| x.0.clone()).collect());
    if !before.is_empty() {
        said.open.push(format!(
            "exit facts behind bad rows: they do not hold behind good ones: {before:?}"
        ));
    } else if facts.is_empty() && (whole.is_empty() || u.alone) {
        // Without values: a word that a later unit looks something up by is an entry fact there,
        // and the plan check asks who left it so. No fact here, and nobody does.
    } else if !whole.is_empty() && facts.is_empty() {
        said.open.push(
            "the range of its whole numbers behind bad rows: the contract has no exit fact"
                .to_string(),
        );
    } else if whole.is_empty() {
        said.open.push(
            "exit facts broken by hand: the contract states some, and no whole number that it writes".to_string(),
        );
    } else if !whole.is_empty() && gpu::KERNELS_RUN {
        // Without values the facts are all that is said of its numbers: each has to be asked, but
        // for one about words that no launch of the unit writes. The same for a number that no
        // output has.
        let writes: BTreeSet<u64> = u
            .contract()
            .events
            .iter()
            .flat_map(|e| &e.writes)
            .flat_map(|v| &v.cells)
            .map(|x| x.buffer.0)
            .collect();
        let own = |f: &AssertData| {
            let mut of = BTreeSet::new();
            words_in_fact(f, &mut of);
            !of.is_disjoint(if u.alone { &writes } else { &counted })
        };
        // The control: its whole numbers, broken in each of the ways of [`BROKEN_BYTES`], and all
        // of them falling.
        let same = BROKEN_BYTES.map(|byte| move |_: u64| byte);
        let mut ways: Vec<&dyn Fn(u64) -> u8> = same.iter().map(|x| x as _).collect();
        ways.push(&falling);
        let of_its_own = facts.iter().enumerate().filter(|(_, (_, f))| own(f));
        let of_its_own: BTreeSet<usize> = of_its_own.map(|x| x.0).collect();
        // Where none is about those numbers, one of the others is enough.
        let (enough, asked) = if of_its_own.is_empty() {
            (facts.len() - 1, (0..facts.len()).collect())
        } else {
            (0, of_its_own)
        };
        let unseen = memory::hold_still(&mut behind, &each, &ways, asked, &mut |on| {
            Ok(broken(on)?.into_iter().map(|x| x.0).collect())
        })?;
        if unseen.len() > enough {
            said.missed.push(format!(
                "{EXIT_FACT}: {unseen:?} of {} still hold",
                facts.len()
            ));
        } else {
            said.caught.push(EXIT_FACT.to_string());
        }
    }
    // The last is no number that anything has a reason to expect: about -2.1e-26, as an f32 and as
    // a bf16.
    let junk = u.alone.then_some(("junk", f32::from_bits(0x94d0_49bb)));
    for (what, x) in [("NaN", f32::NAN), ("infinity", f32::INFINITY)]
        .into_iter()
        .chain(junk)
    {
        // Bytes that take anything get the number's highest one. FP8 has no infinity: such rows
        // stay good there, and are not counted.
        let number =
            |e: &Option<Elem>| e.map_or(x.to_le_bytes()[3..].to_vec(), |e| e.encode(x.into()));
        let has = |e: &Option<Elem>| !x.is_infinite() || e.is_none_or(Elem::has_infinity);
        let bad = rows.iter().filter(|r| has(&r.1 .0));
        let bad = bad
            .flat_map(|(cell, (e, x))| x.iter().map(move |s| (*cell, (*s, number(e)))))
            .collect();
        let mut runs = memory::one_cell_a_run(bad);
        // A unit that has nothing to spoil is run once all the same.
        runs.extend(runs.is_empty().then(|| (None, vec![])));
        for (cell, bad) in runs {
            let what = cell.map_or(what.to_string(), |n| {
                format!(
                    "{what} in {}",
                    ["the codes", "the scales"].get(n).unwrap_or(&"a cell")
                )
            });
            let mut after = vec![];
            let odd = behind.run(near, &bad, &mut |on| {
                after = broken(on)?;
                Ok(())
            })?;
            said.compared += bad.iter().map(|b| b.0.bytes).sum::<u64>();
            said.faults.extend(odd.iter().map(|f| {
                format!(
                    "behind rows of {what}: {:?}, {} bytes in {} from {:x} on",
                    f.fault, f.bytes, f.range, f.at
                )
            }));
            let after = after.into_iter().filter(|_| before.is_empty());
            said.faults
                .extend(after.map(|x| format!("behind rows of {what}: {}", x.1)));
        }
    }
    behind.end()
}

/// What a unit is, for asking each kind once: its operators, launches, kernels and sizes. The
/// layers of a model have the same, and a contract of their own each. Two units with the same
/// operators and sizes may launch other kernels, and one of them may be the broken one.
fn kind(u: &Unit) -> String {
    let c = u.contract();
    let sizes = |n: usize, of: &dyn Fn(usize) -> u64| (0..n).map(of).collect::<Vec<u64>>();
    let (ins, outs) = (
        sizes(c.inputs.len(), &|p| bytes(u.input(p))),
        sizes(c.outputs.len(), &|o| bytes(u.output(o))),
    );
    let ops: Vec<_> = u
        .operators()
        .iter()
        .map(|o| (o.id.clone(), o.attributes.clone()))
        .collect();
    let launches: Vec<usize> = u.calls.iter().map(|c| c.1 - c.0).collect();
    let kernels: Vec<&[u8]> = c
        .events
        .iter()
        .flat_map(|e| &e.launches)
        .map(|l| l.digest.as_slice())
        .collect();
    format!(
        "{ops:?} {launches:?} {kernels:?} {} {ins:?} {outs:?} {}",
        u.items,
        bytes(&u.classes.may_write)
    )
}

/// **One step's units, each kind once** (`ENGINE=memory`): the three questions of memory, the
/// launches that nothing shows, and a NaN after weight 0. A kind is told by operators, launches,
/// kernels and sizes: the layers of a model have the same. Red where a question found something. On
/// the fake no kernel runs: there every output has to be told as unwritten and nothing as stray.
///
/// # Errors
/// A step or a unit that cannot be asked, and what was found.
pub fn look(e: &mut Engine<'_, '_>, prompts: [Vec<u32>; 2]) -> R<()> {
    let rows = prompts.iter().map(Vec::len).sum();
    let ask = |tokens| Request {
        tokens,
        before: 0,
        settings: GREEDY,
        stays: false,
        beside: vec![],
        part: None,
        drafts: false,
    };
    let s = e.step(&prompts.map(ask), rows)?;
    // Buffers of a plan share storage, so what an early unit reads is gone after the step: the
    // step's uploads go up again, and each unit runs once in its turn.
    e.again(&s)?;
    let mut units = e
        .units(&s)
        .into_iter()
        .map(|n| e.unit(&s, n))
        .collect::<R<Vec<Unit>>>()?;
    if std::env::var_os("ALONE").is_some() {
        // A trial of the rule for contracts without a value on units whose results are judged
        // elsewhere: a right kernel that is told here is one that the rule does not fit.
        units.iter_mut().for_each(|u| u.alone = true);
        say("MEMORY: a TRIAL: each unit is asked as if its contract stated no value");
    }
    // What outlives the step, but for what some unit of it may write: compared once around all of
    // them. That rest is held against each unit.
    let far = joined(
        e.held(&s)
            .into_iter()
            .filter(|h| h.0 != Held::Storage)
            .map(|h| h.2)
            .collect(),
    );
    let near = both(
        &joined(
            units
                .iter()
                .flat_map(|u| u.classes.may_write.clone())
                .collect(),
        ),
        &far,
    );
    let far = without(&far, &near);
    let first = units.first().ok_or("a plan without a unit")?;
    let was = marks(&mut On { e, s: &s, u: first }, &far)?;
    let (mut kinds, mut red, mut asked) = (BTreeSet::new(), vec![], 0);
    for u in &units {
        // In its turn, before its first launch: a word that an earlier unit made may not break a
        // fact.
        e.ask(&s, u)?;
        if kinds.insert(kind(u)) {
            let (name, start) = (
                memory::Unit::name(&On {
                    e: &mut *e,
                    s: &s,
                    u,
                }),
                std::time::Instant::now(),
            );
            let said = check(e, &s, u, &near);
            say(&format!(
                "MEMORY {name}: {said:?}, {:.1} s",
                start.elapsed().as_secs_f64()
            ));
            asked += usize::from(said.is_ok());
            if !said.is_ok_and(|x| x.compared > 0 && x.faults.is_empty() && x.missed.is_empty()) {
                red.push(u.unit);
            }
        }
        e.pass(&s, u)?;
    }
    let is = marks(&mut On { e, s: &s, u: first }, &far)?;
    let odd: Vec<Span> = was
        .iter()
        .zip(&is)
        .filter(|(a, b)| a != b)
        .map(|(a, _)| a.0)
        .collect();
    say(&format!(
        "MEMORY: {} bytes that no unit of the step may write, compared around all of them; pieces that changed: {odd:x?}",
        bytes(&far)
    ));
    if !odd.is_empty() {
        red.push(usize::MAX);
    }
    e.leave(s)?;
    say(&format!(
        "MEMORY: {asked} of {} kinds of units asked at {rows} rows; red: {red:?}",
        kinds.len()
    ));
    if red.is_empty() && asked > 0 {
        Ok(())
    } else {
        Err(format!("memory: {red:?}"))
    }
}

/// **What the memory check says of one unit**: how many bytes it compared, what the unit did wrong,
/// and which of the faults planted at this very unit were caught and which not. A check that misses
/// one is blind there, and its yes is worth nothing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Said {
    pub compared: u64,
    pub faults: Vec<String>,
    pub caught: Vec<String>,
    pub missed: Vec<String>,
    /// What this unit was not asked: the question and, after `": "`, why. No yes covers it. A
    /// question has the same name in every run, since `qualify` closes it by that name: a line of
    /// [`Said::caught`] that begins with it, from this check in another run or from another check
    /// in the same one. A question that does not arise for the unit is not here.
    pub open: Vec<String>,
}

/// [`pointers::unnamed`] of the pointer `slot`, and the plan's names of its buffer. `compared`: the
/// memory check looked at what lies around it.
fn unnamed(
    on: &On<'_, '_, '_>,
    slot: &pointers::Slot,
    compared: bool,
) -> (String, BTreeSet<String>) {
    let (u, all) = (on.u, on.e.buffers(on.s));
    let names = all
        .iter()
        .filter(|n| slot.on.iter().any(|o| o.buffer == n.1))
        .map(|n| n.0.clone())
        .collect();
    let had = |x: &[Span]| slot.on.iter().any(|o| !both(&[o.buffer], x).is_empty());
    let stored = slot.on.iter().all(|o| all.iter().any(|n| n.1 == o.buffer));
    let reader = slot.on.iter().find_map(|o| on.e.reader(on.s, u, o.number));
    (
        pointers::unnamed(
            stored && compared,
            had(&u.classes.kept),
            had(&u.classes.unnamed),
            reader,
        ),
        names,
    )
}

/// A changed word: its line, the border whose number it took ([`words::Chosen::cut`]), and the kept
/// rows that only its own value leads to.
type Way<'k> = (String, Option<u64>, &'k [Span]);

/// **Whether some of the changed words `ways` led the launches away from the last page of a pool**:
/// the line of one that did, else that of a question that stays open and that another run of the
/// contract may close. For each border that the page lies after ([`words::BORDERS`]) it is asked
/// once more, of a word that took the number which a kernel with so few bits would take.
fn changed_there(last: &LastPage, ways: &[Way<'_>]) -> Vec<Result<String, String>> {
    let past = |b: &u64| last.page.is_some_and(|p| p.at - last.from >= *b);
    let ask = |border: Option<u64>| {
        let low = border.map_or(String::new(), |b| {
            format!(", taken {} GiB too low", b >> 30)
        });
        let line = |what: &str| format!("{WORD_OF_LAST_PAGE}{low}, {}: {what}", last.pool);
        let Some(page) = last.page.filter(|_| last.reached) else {
            return Err(line("no row of this step lies there"));
        };
        let way = ways
            .iter()
            .find(|w| (border.is_none() || w.1 == border) && !both(w.2, &[page]).is_empty());
        way.map(|w| line(&w.0))
            .ok_or_else(|| line("no word that leads there was changed and seen"))
    };
    [None]
        .into_iter()
        .chain(words::BORDERS.into_iter().filter(past).map(Some))
        .map(ask)
        .collect()
}

/// The question whether a launch goes by a table that its contract does not give it.
pub const NOT_GIVEN: &str = "the tables that no launch is given";

/// **The tables of the step that no launch of the unit goes by**, for the check that asks: it runs
/// the unit for that ([`memory::blind_to`]), with the kernels that stand now. With what was odd, or
/// `None`. A fact over a word of the unit's own may be over one of them too, and then a run stops:
/// nothing is left out for it. On a GPU without kernels nobody can ask, and it is taken for
/// granted, so that a dry walk shows what a card would leave open.
///
/// # Errors
/// A call that failed: the run is broken.
pub fn gone_by(on: &mut On<'_, '_, '_>, near: &[Span]) -> R<(Blind, Option<String>)> {
    let (known, unit) = (can_be_asked(on), on.u.unit);
    let tables: Vec<Span> = known.iter().map(|x| x.0).collect();
    let found = Blind::by_run(&tables, || {
        if gpu::KERNELS_RUN {
            memory::blind_to(on, near, &known)
        } else {
            Ok(None)
        }
    });
    match found {
        Err(why) if why.contains(OWN_WORDS) => {
            say(&format!(
                "MEMORY unit {unit}: {NOT_GIVEN} were not asked: {why}"
            ));
            Ok((Blind::none(), None))
        }
        found => found,
    }
}

/// The tables of the step that no launch of the unit is given, each with the bytes of one of its
/// words.
fn can_be_asked(on: &On<'_, '_, '_>) -> Vec<(Span, usize)> {
    let (at, unit) = (on.e.at(on.s), on.u.unit);
    // One whose words are of a width that no fact names, or two name differently, cannot be asked:
    // it is not left out.
    let (known, others): (Vec<_>, Vec<_>) =
        on.u.not_given(&at)
            .into_iter()
            .map(|x| (x, seen::width(&at, &x)))
            .partition(|x| matches!(x.1, Some(4 | 8)));
    if !others.is_empty() {
        let names = on.e.members(on.s);
        let of = |x: &Span| {
            names
                .iter()
                .find(|n| n.1 == *x)
                .map_or("no name", |n| n.0.as_str())
        };
        let others: Vec<&str> = others.iter().map(|x| of(&x.0)).collect();
        say(&format!(
            "MEMORY unit {unit}: {NOT_GIVEN}, but not left out, as nobody says how wide a word is: {others:?}"
        ));
    }
    known
        .into_iter()
        .filter_map(|(x, width)| Some((x, width?)))
        .collect()
}

/// Says which question is asked next. A kernel's fault ends the program at some later copy, so
/// without this line nobody knows which run it was.
fn next(u: &Unit, what: &str) {
    say(&format!("MEMORY unit {}: next: {what}", u.unit));
}

/// **Asks unit `u` at the setting `s`, whose inputs are in place, and puts its memory back.**
/// `near` is what other units of the step may write in the memory that outlives it. The faults are
/// planted on a unit that is clean, and where kernels run.
///
/// # Errors
/// A unit that cannot be asked, such as one whose outputs have no byte at this step.
pub fn check(e: &mut Engine<'_, '_>, s: &Setting, u: &Unit, near: &[Span]) -> R<Said> {
    let mut on = On { e, s, u };
    let answer = ask_near(&mut on, near)?;
    let fault = |f: &memory::Found| {
        format!(
            "{:?}: {} bytes in {} from {:x} on, GPU {}",
            f.fault, f.bytes, f.range, f.at, f.gpu
        )
    };
    let mut said = Said {
        compared: answer.beside + answer.kept + answer.outputs - answer.in_place,
        ..Said::default()
    };
    if !expected(&answer, u.alone) {
        said.faults = answer.found.iter().map(fault).collect();
        said.faults.extend(
            answer
                .is_clean()
                .then(|| "no kernel ran, and an output is not told as unwritten".to_string()),
        );
    }
    let collectives = on.e.collectives(on.s, on.u)?;
    if answer.local && collectives > 0 {
        crate::say(&format!(
            "MEMORY unit {}: no fill stood before its {collectives} collectives",
            on.u.unit
        ));
    }
    if !answer.local {
        said.open.push(
            "local memory: nothing fills it before a launch, so a kernel that reads what is left there is not seen"
                .to_string(),
        );
    }
    if answer.in_place > 0 && !u.alone {
        said.open.push(format!(
            "outputs in place: {} bytes start as an input, so a row left alone there is the oracle's to see",
            answer.in_place
        ));
    }
    // After a request that ends at a page's end lie other layers' cells, and none that an earlier
    // owner left in its own place.
    let full = s
        .clients
        .iter()
        .all(|c| c.place.is_multiple_of(on.e.f.cells));
    let junk = (!both(&memory::Unit::inputs(&on), &pool(&on)).is_empty())
        .then_some(answer.own_pages > 0 && !full);
    if junk == Some(false) {
        said.open.push(format!(
            "{JUNK}: no request of this step ends inside a page"
        ));
    }
    if !said.faults.is_empty() {
        said.open
            .push("everything behind the first question: a fault was found".to_string());
        return Ok(said);
    }
    if junk == Some(true) {
        // It closes the question for a step that has no such bytes, and is no planted fault: the
        // judge knows the name.
        said.caught.push(format!(
            "{JUNK}: {} bytes held it, and nothing else came out",
            answer.own_pages
        ));
    }
    let noted = of_unit(&mut on)?;
    if !noted.is_empty() {
        let unseen: Vec<String> = noted
            .iter()
            .filter_map(|x| Some(format!("{}: {}", x.name, x.planted().err()?)))
            .collect();
        if unseen.is_empty() {
            said.caught.push(PLANTED.to_string());
        } else {
            said.missed.push(format!("{PLANTED}: {unseen:?}"));
        }
        if gpu::KERNELS_RUN {
            next(u, "what a launch notes");
            let found = notes::ask(&mut on, &noted)?;
            if !found.faults.is_empty() {
                said.faults.extend(found.faults);
            } else if noted.iter().all(notes::Notes::is_due) {
                said.caught.push(notes::right(found.stored));
            } else {
                said.open.push(NONE_DUE.to_string());
            }
        } else {
            let of: Vec<_> = noted.iter().map(|x| (&x.name, x.is_due())).collect();
            say(&format!("MEMORY unit {}: {NOTES}: {of:?}", u.unit));
        }
    }
    if !gpu::KERNELS_RUN {
        // Nothing writes there, so what is odd in the run with other words is this check's own
        // doing.
        let known = can_be_asked(&on);
        if let Some(odd) = memory::blind_to(&mut on, near, &known)? {
            return Err(format!(
                "unit {}: {NOT_GIVEN}: with other words there {odd}, and nothing was launched",
                u.unit
            ));
        }
    }
    next(u, "other words in the tables that no launch is given");
    let (blind, odd) = gone_by(&mut on, near)?;
    if let Some(odd) = odd {
        let known = can_be_asked(&on);
        let by = memory::by_which(&mut on, near, &known)?.map(|(x, what)| {
            let names = on.e.members(on.s);
            format!(
                "{} at {x:x?}, {what}",
                names
                    .iter()
                    .find(|n| n.1 == x)
                    .map_or("no name", |n| n.0.as_str())
            )
        });
        let by = by.unwrap_or_else(str::to_string);
        said.faults.push(format!(
            "{NOT_GIVEN}: with other words there {odd}, so a launch goes by one: {by}"
        ));
    } else if !blind.tables().is_empty() {
        said.caught.push(format!(
            "{NOT_GIVEN}: {} bytes held other words, and nothing else came out",
            bytes(blind.tables())
        ));
    }
    // They are asked at no edge, in no step, and the contract's log says which.
    let unseen = u.unseen(&on.e.at(s), &blind);
    if !unseen.is_empty() {
        said.caught.push(format!(
            "no launch is given a word of these entry facts: {}",
            unseen.join(", ")
        ));
    }
    next(u, "numbers at the edge of an entry fact, laid by hand");
    let by_hand = at_edges_by_hand(&mut on, near, &blind)?;
    for (fact, edge) in on.e.edges(s, u, &blind)? {
        // As a question by its name: a step that has it there closes it for every other one of the
        // contract.
        let nowhere = "and no point of this step has it there";
        let by_hand = by_hand
            .get(&fact)
            .map(|(number, by)| (format!("with the number {number} laid by hand"), by));
        let (line, of) = match by_hand {
            _ if edge => ("and one less would break it".to_string(), &mut said.caught),
            None => (nowhere.to_string(), &mut said.open),
            Some((with, memory::ByHand::Right)) => (
                format!(
                    "{with}: every result is written, nothing else, and none follows what lies beside"
                ),
                &mut said.caught,
            ),
            Some((with, memory::ByHand::Unseen(why))) => {
                (format!("{nowhere}; {with} {why}"), &mut said.open)
            }
            Some((with, memory::ByHand::Wrong(what))) => {
                (format!("{with}: {what}"), &mut said.faults)
            }
        };
        of.push(format!("{fact}, {line}"));
    }
    let place = "its buffers at another address";
    next(u, place);
    match elsewhere(&mut on)? {
        There::Same { bytes, by } => said.caught.push(format!(
            "{place}: moved by {by:?} bytes, it gives the same {bytes} bytes"
        )),
        There::NoRoom => said.open.push(format!(
            "{place}: neither the step's storage nor the free pages of the pool have room for them"
        )),
        There::Other(x) => said
            .faults
            .push(format!("{place}: another result at {x:x?}")),
        There::Wrote(x) => said.faults.push(format!(
            "{place}: it wrote at {x:x?}, where no launch may then"
        )),
    }
    next(u, "rows of bad numbers");
    bad_rows(&mut on, near, &mut said)?;
    let mut tables = WithTables::new(&mut *on.e, s, u)?;
    let last = tables.last_pages();
    if !gpu::KERNELS_RUN {
        next(u, "which words have another legal value");
        // None is launched. No launch writes here, so the controls have to refuse the unit, but for
        // outputs that start as an input.
        let all = chosen(&mut tables)?;
        let kept = words::kept(&tables, &all)?;
        let ways = all
            .iter()
            .zip(&kept)
            .map(|(w, k)| (format!("word {} of {}", w.place, w.table), w.cut, &k[..]));
        let ways: Vec<Way<'_>> = ways.collect();
        let ends: Vec<_> = last
            .iter()
            .flat_map(|page| changed_there(page, &ways))
            .collect();
        // By word, how many bytes of kept rows are laid in how many sets.
        let laid = words::laid(&mut tables, &all)?
            .into_iter()
            .map(|sets| (sets.len(), sets.first().map_or(0, bytes_of)));
        let words: Vec<_> = all
            .into_iter()
            .zip(laid)
            .map(|(w, x)| (w.table, w.place, w.live, w.other.map(|o| o.value), x))
            .collect();
        match Controls::new(&mut on).err() {
            Some(why) if why.ends_with(memory::FOLLOW) => {}
            None if answer.in_place == answer.outputs => {}
            None => {
                return Err(
                    "no kernel ran, and the controls took the unit for one that runs".to_string(),
                );
            }
            Some(why) => return Err(why),
        }
        // Whether a card's run would find another number for an item that a launch rightly leaves
        // as it was: of the first that starts as an input, and of the last.
        let of = in_place(&on)?;
        if let (Some(first), Some(last)) = (of.first(), of.last()) {
            let found = [first, last].map(|x| other_numbers(&mut on, &[(x.0, &x.1[..])]));
            let [first, last] = found.map(|x| x.map(|x| x.map(|x| x.len())));
            let n = of.len();
            say(&format!(
                "MEMORY unit {}: {n} items in place; other numbers: {:?}, {:?}",
                u.unit, first?, last?
            ));
        }
        // What a card's run will leave open of the pointers that it can neither move nor see:
        // whether a row allows it goes by these words. A table's words are asked by themselves.
        let open: BTreeSet<_> = on
            .pointers()?
            .iter()
            .filter(|x| !x.named && !x.table)
            .map(|x| unnamed(&on, x, true))
            .collect();
        say(&format!(
            "MEMORY unit {}: words {words:?}; {}; {open:?}; {ends:?}",
            u.unit,
            told(&on)?
        ));
        return Ok(said);
    }
    let words = joined(
        words::Tables::tables(&tables)
            .into_iter()
            .flat_map(|t| t.words)
            .collect(),
    );
    next(u, "other words that the entry facts allow, one by one");
    let of_tables = others(&mut tables)?;
    let seen = of_tables
        .iter()
        .filter(|w| matches!(w.said, words::Said::Seen(_)));
    let ways = seen.map(|w| {
        (
            format!("word {} of {}: {:?}", w.place, w.table, w.said),
            w.cut,
            &w.kept[..],
        )
    });
    let ways: Vec<Way<'_>> = ways.collect();
    for line in last.iter().flat_map(|page| changed_there(page, &ways)) {
        match line {
            Ok(line) => said.caught.push(line),
            Err(line) => said.open.push(line),
        }
    }
    let none = planted::none();
    if none {
        said.open
            .push("NO CONTROL RAN: no pointer moved, no launch left out, no byte planted, by --plants none".into());
    }
    let still = planted::unmoved();
    if still && !none {
        said.open
            .push("a pointer moved: none was, by --plants unmoved".into());
    }
    if !still {
        next(u, "each pointer moved alone");
    }
    for (slot, seen) in &if still { vec![] } else { moved(&mut on)?.0 } {
        let line = format!(
            "launch {} with the pointer in slot {} moved: {seen:?}",
            slot.launch, slot.slot
        );
        match seen {
            pointers::Said::Seen(_)
            | pointers::Said::SeenOverOthers(_)
            | pointers::Said::ByFact(_) => said.caught.push(line),
            pointers::Said::Stopped(_) => said.open.push(line),
            pointers::Said::Blind(None) => said.missed.push(line),
            // The other slot with this address was asked, and its line stands.
            pointers::Said::Blind(Some(pointers::Why::SameAddress { .. })) => {}
            // A table's words are asked by themselves, where there are any.
            pointers::Said::NotMoved(pointers::Not::Words)
                if slot
                    .on
                    .iter()
                    .all(|o| !both(&[o.buffer], &words).is_empty()) => {}
            // As a workspace or the error word, which the plan's own names of the buffer tell. That
            // what is written there is no fault is a byte planted in it: `Plant::Unclaimed`.
            pointers::Said::Blind(Some(pointers::Why::Unnamed)) => {
                let (what, names) = unnamed(&on, slot, said.compared > 0);
                said.open
                    .push(format!("a pointer to {what}: {names:?}, {line}"));
            }
            pointers::Said::NotMoved(_) => said.open.push(line),
        }
    }
    for words::Told {
        table,
        place,
        said: seen,
        ..
    } in of_tables
    {
        let line = format!("word {place} of {table}: {seen:?}");
        match seen {
            words::Said::Seen(_) => said.caught.push(line),
            words::Said::Blind(_) => said.missed.push(line),
            // The facts admit no other value, or none of those tried may be launched; or no port
            // says which words the live rows go by.
            words::Said::FixedByFacts
            | words::Said::NoCandidateFound(_)
            | words::Said::Unread(_)
            | words::Said::Stopped(_) => said.open.push(line),
        }
    }
    next(u, "what no input names");
    match masked(&mut on) {
        Err(why) => said.faults.push(why),
        Ok(None) => {}
        Ok(Some(x)) => {
            crate::say(&format!(
                "MEMORY unit {}: {} bytes of the pool that no input names, {} of them only read: {:?} bytes of the results are other ones where NaN, infinity stand there",
                on.u.unit, x.cells, x.read, x.changed
            ));
            said.faults.extend(x.fault());
        }
    }
    let (of, items): (Vec<i64>, Vec<Vec<Span>>) = in_place(&on)?.into_iter().unzip();
    if !items.is_empty() {
        let mut others = |on: &mut On<'_, '_, '_>, left: &[usize]| {
            other_numbers(
                on,
                &left
                    .iter()
                    .map(|i| (of[*i], &items[*i][..]))
                    .collect::<Vec<_>>(),
            )
        };
        next(u, "the outputs in place");
        match changed_in_place(&mut on, &items, &mut others)? {
            InPlace::Left(left, again) => {
                let (n, left) = (items.len(), memory::in_ranges(&left));
                said.faults.push(format!(
                    "items {left} of {n} written in place are left as they were; {again}"
                ));
            }
            // By its name this closes the open question of the outputs in place. Whether a number
            // is right the values say.
            InPlace::Changed { by_number, told } => {
                let with = match by_number {
                    0 => String::new(),
                    n => format!(", {n} of them with other numbers of their own"),
                };
                let line = format!(
                    "outputs in place: every one of {} items changed what stood there{with}, and one put back by hand was told",
                    items.len()
                );
                if told {
                    &mut said.caught
                } else {
                    &mut said.missed
                }
                .push(line);
            }
        }
    }
    if !none && !blind.tables().is_empty() {
        let known = can_be_asked(&on);
        next(u, "a byte planted over the words laid in such a table");
        let right = memory::tells_a_write_over(&mut on, near, &known)?;
        let line = format!("a byte planted: over the words laid in {NOT_GIVEN}");
        if right {
            &mut said.caught
        } else {
            &mut said.missed
        }
        .push(line);
    }
    if none {
        return Ok(said);
    }
    next(u, "bytes planted after a run");
    for (plant, right) in plants(&mut on)? {
        if right {
            &mut said.caught
        } else {
            &mut said.missed
        }
        .push(format!("a byte planted: {plant:?}"));
    }
    next(u, "each launch left out");
    for (launch, shown) in left_out(&mut on)?.into_iter().enumerate() {
        let name = format!("launch {launch} left out");
        match shown {
            Shown::Result => said.caught.push(name),
            Shown::Fact(why) => said.caught.push(format!(
                "{name}: the launches that ran leave a word that breaks an entry fact, {why}"
            )),
            Shown::Stopped(why) => said
                .open
                .push(format!("{name}: the launches behind it did not run: {why}")),
            Shown::Nothing => said.missed.push(name),
        }
    }
    Ok(said)
}

/// Nothing found; on a GPU without kernels, that nobody wrote an output, and no more.
fn expected(a: &Answer, alone: bool) -> bool {
    let unwritten: u64 = a
        .found
        .iter()
        .filter(|f| f.fault == memory::Fault::Unwritten)
        .map(|f| f.bytes)
        .sum();
    if gpu::KERNELS_RUN {
        a.is_clean()
    } else {
        a.found.iter().all(|f| f.fault == memory::Fault::Unwritten)
            && (alone || unwritten == a.outputs - a.in_place)
    }
}
