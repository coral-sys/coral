//! **The memory check (`graph_order/engine/memory.rs`), on host memory**: a right unit is clean,
//! and a unit with one thing wrong is found, each by its own question. No GPU and no kernel is
//! here; the check runs on a card through the engine part.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test: it fails loudly"
)]

#[path = "graph_order/engine/memory.rs"]
#[allow(dead_code, reason = "its controls are tested in engine_pointers.rs")]
mod memory;
#[path = "graph_order/engine/own.rs"]
#[allow(
    dead_code,
    reason = "how a graph is sent is tested in qualify_graph.rs"
)]
mod own;
#[path = "graph_order/engine/ranges.rs"]
#[allow(
    dead_code,
    reason = "the sorting of a unit's bytes is tested in engine_ranges.rs"
)]
mod ranges;
#[path = "graph_order/engine/turns.rs"]
mod turns;

use memory::{
    mark, Marked, ByteAccess, ask, ask_near, ask_near_with, asked, beside_numbers, counts,
    left_out, beside_own, in_ranges, masked, plants, Again, unchanged, changed_in_place, ByHand,
    Edit, Fault, Held, InPlace, OtherNumbers, Plant, Shown, Unit, R, marks_in, hold_still, Found,
    Spoilt,
};
use own::{Ran, OWN_WORDS};
use ranges::{blocks_in, Span, BLOCK};

/// Rows of the plan, and those that are live.
const ROWS: u64 = 6;
const LIVE: u64 = 4;
/// Where things lie: the step's buffers, the pool of pages, the weights and a table. Between them
/// is nothing that the server holds.
const X: u64 = 0x1000;
const SCRATCH: u64 = 0x1040;
const Y: u64 = 0x1080;
const ERROR: u64 = 0x10c0;
const OTHER: u64 = 0x10e0;
const POOL: u64 = 0x4000;
/// The bytes of the page there: after the cells of its rows it holds what an earlier owner left.
const PAGE: u64 = 0x40;
/// The row of a new request, which has no page there yet: an earlier owner's numbers stand in it.
const NEW: u64 = 0x4080;
/// The page of the step's own request in another layer: read by nobody here.
const LAYER: u64 = 0x4100;
const WEIGHT: u64 = 0x8000;
const TABLE: u64 = 0x9000;
/// The second half of it, which the launches are not given: a row's number.
const NOT_GIVEN: u64 = TABLE + 0x20;
/// There a unit that turns has a word a row, the row's position.
const POSITIONS: u64 = NOT_GIVEN;
const END: u64 = 0x9040;

/// What a unit does wrong.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Wrong {
    Nothing,
    /// The other card of a sum writes no result.
    OtherCardLeft,
    /// The first launch writes one row after its buffer's rows.
    RowAfterBuffer,
    /// A number in a page of the step's own request, of another layer.
    OtherLayer,
    /// A number in the cells after the last row, which the unit reads.
    CellAfterLast,
    /// One bit of the weight.
    WeightBit,
    /// The last row's result is not written.
    LastRowLeft,
    /// The first row's result is not written in the run that is so many on, counted down here.
    FirstRowLeftInRun(u8),
    /// Another result in every run, by how many there were.
    EachTimeAnother(u8),
    /// A result with a number of scratch in it that no launch wrote, times 0.
    ZeroTimesStale,
    /// The larger of a result and such a number: a NaN is passed over.
    LargerThanStale,
    /// A result that is another one where such a number is above 1.
    IfStale,
    /// The second launch reads local memory first: a result with what the check filled it with,
    /// where it did so before that launch too.
    Local,
    /// A result with a cell in it that no row of the request wrote, times 0: what the page's
    /// earlier owner left.
    ZeroTimesOldPage,
    /// Where an input is no number, a write into another request's buffer.
    StrayOnNan,
    /// Where an input is no number, a write into a page of another layer.
    OtherLayerOnNan,
    /// Its input is codes with scales, eight codes and after them a scale for each four: where a
    /// code is no number, a write into another request's buffer.
    StrayOnBadCode,
    /// The same where a scale is none.
    StrayOnBadScale,
    /// A result with a number by a word of the table that no launch is given: it lies after the one
    /// that they get.
    UngivenTableWord,
    /// The same by the word that another request has there.
    NeighboursTableWord,
    /// The same through a word of its own table, which says where to look.
    TableThroughTable,
    /// Where that word is 1, a write into another request's buffer.
    StrayByOtherTable,
    /// Where it is 1, no result is written.
    IdleByOtherTable,
    /// Where it is 1, a result with a number of scratch in it that no launch wrote, times 0.
    StaleByOtherTable,
    /// A result with the difference of two words there.
    TableDifference,
    /// Another result where a word there is 2 or more.
    TwoOrMore,
    /// The same by a table of the step's storage that the contract does not name.
    TwoOrMoreInStorage,
    /// Where an input is no number and a word of the table that the contract does not name is 0 or
    /// more, a write after its scratch.
    StrayOnNanByTheTable,
    /// Another result where the upper half of a word of 8 bytes there is not 0.
    UpperHalf,
    /// Where a code is no number and every scale is one.
    StrayOnBadCodeAlone,
    /// Where a scale is no number and every code is one.
    StrayOnBadScaleAlone,
    /// The first of the cells after weight 0 counts as 0 where it is no number, and changes the
    /// result.
    MaskedAsZero,
    /// They count as nothing where they are no number, as in a maximum, and change the result where
    /// they are infinite.
    MaskedMaximum,
    /// None of them is loaded, which is no fault.
    MaskedNotLoaded,
    /// The same, and a result with what stood in its own row before, times 0.
    ZeroTimesOldRow,
}

/// Two launches over host memory: `scratch[i] = x[i] * w`, and
/// `y[i] = scratch[i] + page[i] + 0 * page[behind]`. The second one also adds to the error word, as
/// the kernels do.
struct Host {
    bytes: Vec<u8>,
    local: f32,
    /// What the check fills local memory with before each launch of the next run.
    each: Option<u8>,
    wrong: Wrong,
    /// The page that the result is added to is written in place, as a cache is: the output lies
    /// there.
    in_place: bool,
    /// The result goes to [`NEW`], a row of the pool that no input names.
    new_row: bool,
    /// The result is written over the other addend too, as by the other card of a sum over two.
    both: bool,
    /// The result is the page's row and the row's position ([`POSITIONS`]) more, in place: at
    /// position 0 rightly what stood there.
    turns: bool,
    /// A write from here on fails, as one of a GPU that takes no bytes any more.
    refuses: Option<u64>,
    /// Its contract states no value: what it reads is an input, and all that it may write a result.
    alone: bool,
    /// Its launches do nothing.
    still: bool,
    /// Where one byte alone was written.
    ones: Vec<u64>,
    /// The second launch goes by what the first left as by index words: a fact says that each is a
    /// number from 0 up to this one.
    fact: Option<f32>,
    /// The other buffer is a table that the step uploads, and the contract does not name it.
    tables: bool,
    /// Its comparison passes this byte over, once.
    passes_over: Option<u64>,
}

fn span(at: u64, bytes: u64) -> Span {
    Span { gpu: 0, at, bytes }
}

/// One run behind other words by itself ([`Spoilt`]).
fn after_bad_inputs<U: Unit>(
    u: &mut U,
    near: &[Span],
    bad: &[(Span, Vec<u8>)],
    then: &mut dyn FnMut(&mut U) -> R<()>,
) -> R<Vec<Found>> {
    let mut runs = Spoilt::new(u)?;
    let found = runs.run(near, bad, then)?;
    runs.end()?;
    Ok(found)
}

fn to_usize(x: u64) -> usize {
    usize::try_from(x).unwrap_or(usize::MAX)
}

impl Host {
    fn new(wrong: Wrong) -> Host {
        let bytes = vec![0; to_usize(END - X)];
        let mut h = Host {
            bytes,
            local: 7.0,
            each: None,
            wrong,
            in_place: false,
            new_row: false,
            both: false,
            turns: false,
            refuses: None,
            alone: false,
            still: false,
            ones: vec![],
            fact: None,
            tables: false,
            passes_over: None,
        };
        for i in 0..ROWS {
            h.set(X + 4 * i, 1.0 + i as f32);
            h.set(POOL + 4 * i, 0.5 * i as f32);
        }
        h.set(WEIGHT, 3.0);
        h.set(LAYER, 11.0);
        h.set_word(TABLE, 0x20);
        h.set_word(NOT_GIVEN, 2);
        h
    }

    fn host_offset(host_offset: u64) -> usize {
        to_usize(host_offset - X)
    }

    fn get(&self, at: u64) -> f32 {
        f32::from_le_bytes(self.bytes[Self::host_offset(at)..][..4].try_into().unwrap())
    }

    fn set(&mut self, at: u64, x: f32) {
        self.bytes[Self::host_offset(at)..][..4].copy_from_slice(&x.to_le_bytes());
    }

    fn word(&self, at: u64) -> u64 {
        u32::from_le_bytes(self.bytes[Self::host_offset(at)..][..4].try_into().unwrap()).into()
    }

    fn set_word(&mut self, at: u64, x: u32) {
        self.bytes[Self::host_offset(at)..][..4].copy_from_slice(&x.to_le_bytes());
    }

    /// Where the results go.
    fn to(&self) -> u64 {
        match (self.in_place, self.new_row) {
            (true, _) => POOL,
            (_, true) => NEW,
            _ => Y,
        }
    }

    fn first(&mut self, by: u64) {
        let rows = LIVE + u64::from(self.wrong == Wrong::RowAfterBuffer) * (ROWS - LIVE + 10);
        for i in (0..rows).filter(|i| *i < LIVE || *i == ROWS + 9) {
            let x = self.get(X + 4 * i.min(LIVE - 1));
            self.set(SCRATCH + by + 4 * i, x * self.get(WEIGHT));
        }
        // It uses local memory in its right way, and leaves the same there in every run.
        self.local = 3.0;
    }

    /// One launch as the engine makes it: after a fill, where the check asked for one before each.
    fn launched(&mut self, each: Option<u8>, launch: &dyn Fn(&mut Host)) -> R<()> {
        turns::one_at_a_time(vec![vec![()]], |()| false, each, &mut |turn| {
            match turn {
                turns::Turned::Fill { byte, .. } => self.local = f32::from_le_bytes([byte; 4]),
                turns::Turned::Call { .. } => launch(self),
                turns::Turned::Wait { .. } => {}
            }
            Ok(())
        })
    }

    fn second(&mut self) {
        if let Wrong::EachTimeAnother(runs) = &mut self.wrong {
            *runs = runs.wrapping_add(1);
        }
        let mut first_left = false;
        if let Wrong::FirstRowLeftInRun(runs) = &mut self.wrong {
            *runs = runs.wrapping_sub(1);
            first_left = *runs == 0;
        }
        let after = 0.0 * self.get(POOL + 4 * LIVE);
        let stale = self.get(SCRATCH + 4 * (ROWS - 1));
        let idle = self.wrong == Wrong::IdleByOtherTable && self.word(NOT_GIVEN) == 1;
        for i in (0..LIVE).filter(|_| !idle) {
            let mut y = self.get(SCRATCH + 4 * i) + self.get(POOL + 4 * i) + after;
            match self.wrong {
                Wrong::ZeroTimesStale => y += 0.0 * stale,
                Wrong::StaleByOtherTable if self.word(NOT_GIVEN) == 1 => y += 0.0 * stale,
                Wrong::LargerThanStale => y = y.max(stale),
                Wrong::IfStale if stale > 1.0 => y += 1.0,
                Wrong::Local => y += 0.0 * self.local,
                Wrong::ZeroTimesOldPage => y += 0.0 * self.get(POOL + PAGE - 4),
                Wrong::MaskedAsZero if after.is_nan() => y = 1.0,
                Wrong::MaskedMaximum | Wrong::MaskedNotLoaded | Wrong::ZeroTimesOldRow => {
                    y = self.get(SCRATCH + 4 * i) + self.get(POOL + 4 * i);
                    if self.wrong == Wrong::MaskedMaximum && self.get(POOL + 4 * LIVE).is_infinite()
                    {
                        y = f32::INFINITY;
                    }
                    if self.wrong == Wrong::ZeroTimesOldRow {
                        y += 0.0 * self.get(self.to() + 4 * i);
                    }
                }
                Wrong::UngivenTableWord => y += self.get(X + 4 * self.word(NOT_GIVEN)),
                Wrong::NeighboursTableWord => y += self.get(X + 4 * self.word(NOT_GIVEN + 4)),
                Wrong::TableDifference => {
                    y += self.word(NOT_GIVEN + 4) as f32 - self.word(NOT_GIVEN) as f32
                }
                Wrong::TwoOrMore if self.word(NOT_GIVEN) >= 2 => y += 1.0,
                Wrong::EachTimeAnother(runs) => y += f32::from(runs),
                Wrong::TwoOrMoreInStorage if (2..1 << 31).contains(&self.word(OTHER)) => y += 1.0,
                Wrong::UpperHalf if self.word(NOT_GIVEN + 4) != 0 => y += 1.0,
                Wrong::TableThroughTable => {
                    y += self.get(X + 4 * self.word(TABLE + self.word(TABLE)))
                }
                _ => {}
            }
            if self.turns {
                y = self.get(POOL + 4 * i) + self.word(POSITIONS + 4 * i) as f32;
            }
            if (i + 1 < LIVE || self.wrong != Wrong::LastRowLeft) && !(first_left && i == 0) {
                self.set(self.to() + 4 * i, y);
            }
            if self.both && self.wrong != Wrong::OtherCardLeft {
                self.set(X + 4 * i, y);
            }
        }
        self.bytes[Self::host_offset(ERROR)] = self.bytes[Self::host_offset(ERROR)].wrapping_add(1);
        let code = self.bytes[Self::host_offset(X)..Self::host_offset(X + 8)]
            .iter()
            .any(|b| b & 0x7f == 0x7f);
        let scale = self.get(X + 8).is_nan() || self.get(X + 12).is_nan();
        match self.wrong {
            Wrong::OtherLayer => self.set(LAYER, 1.0),
            Wrong::CellAfterLast => self.set(POOL + 4 * LIVE, 9.0),
            Wrong::StrayOnNan if self.get(X).is_nan() => self.set(OTHER + 4, 2.0),
            Wrong::StrayOnNanByTheTable if self.get(X).is_nan() && self.word(OTHER) < 1 << 31 => {
                self.set(SCRATCH + 4 * ROWS, 2.0);
            }
            Wrong::OtherLayerOnNan if self.get(X).is_nan() => self.set(LAYER, 1.0),
            Wrong::StrayOnBadCode if code => self.set(OTHER + 4, 2.0),
            Wrong::StrayOnBadScale if scale => self.set(OTHER + 4, 2.0),
            Wrong::StrayOnBadCodeAlone if code && !scale => self.set(OTHER + 4, 2.0),
            Wrong::StrayOnBadScaleAlone if scale && !code => self.set(OTHER + 4, 2.0),
            Wrong::StrayByOtherTable if self.word(NOT_GIVEN) == 1 => self.set(OTHER + 4, 2.0),
            Wrong::WeightBit => self.bytes[Self::host_offset(WEIGHT + 8)] ^= 1,
            _ => {}
        }
        self.local = 1.0;
    }
}

impl Unit for Host {
    fn name(&self) -> String {
        format!("{:?}", self.wrong)
    }

    fn claims_each_byte(&self) -> bool {
        !self.alone
    }

    fn launches(&self) -> usize {
        2
    }

    fn held(&self) -> Vec<(Held, String, Span)> {
        let one = |kind, name: &str, at, bytes| (kind, name.to_string(), span(at, bytes));
        vec![
            one(Held::Storage, "x", X, 4 * ROWS),
            one(Held::Storage, "scratch", SCRATCH, 4 * ROWS),
            one(
                Held::Storage,
                "gap",
                SCRATCH + 4 * ROWS,
                Y - SCRATCH - 4 * ROWS,
            ),
            one(Held::Storage, "y", Y, 4 * ROWS),
            one(Held::Storage, "error", ERROR, 4),
            one(Held::Storage, "other", OTHER, 0x20),
            one(Held::Pool, "pages", POOL, 0x200),
            one(Held::Still, "weight", WEIGHT, 0x40),
            one(Held::Still, "table", TABLE, 0x40),
        ]
    }

    fn inputs(&self) -> Vec<Span> {
        let named = vec![span(X, 4 * LIVE), span(POOL, 4 * LIVE), span(WEIGHT, 4)];
        // The second launch reads the cells after the last row, and adds to the error word.
        let read = if self.alone {
            vec![span(POOL + 4 * LIVE, 4 * (ROWS - LIVE)), span(ERROR, 4)]
        } else {
            vec![]
        };
        [named, read].concat()
    }

    fn outputs(&self) -> Vec<Span> {
        let mut own = vec![span(self.to(), 4 * LIVE)];
        own.extend(self.both.then(|| span(X, 4 * LIVE)));
        if self.alone {
            [own, vec![span(SCRATCH, 4 * ROWS), span(ERROR, 4)]].concat()
        } else {
            own
        }
    }

    fn may_write(&self) -> Vec<Span> {
        [
            self.outputs(),
            vec![span(SCRATCH, 4 * ROWS), span(ERROR, 4)],
        ]
        .concat()
    }

    fn unnamed(&self) -> Vec<Span> {
        if self.alone {
            vec![]
        } else {
            vec![span(POOL + 4 * LIVE, 4 * (ROWS - LIVE))]
        }
    }

    fn own_pages(&self) -> R<Vec<Span>> {
        Ok(vec![span(POOL, PAGE)])
    }
    fn uploaded(&self) -> Vec<Span> {
        self.tables.then(|| span(OTHER, 0x20)).into_iter().collect()
    }

    fn get_each(&mut self, x: &[Span], f: &mut dyn FnMut(Span, &[u8]) -> R<()>) -> R<()> {
        for s in x {
            for at in (s.at..s.at + s.bytes).step_by(24) {
                let n = 24.min(s.at + s.bytes - at);
                f(
                    span(at, n),
                    &self.bytes[Self::host_offset(at)..][..to_usize(n)],
                )?;
            }
        }
        Ok(())
    }

    /// By several threads, as a GPU's bytes are.
    fn odd_ones(&mut self, x: &[Span], odd: &memory::Odd<'_>) -> R<Vec<(usize, u64)>> {
        let left_out = |s: &&Span| Some(s.at) != self.passes_over;
        let x: Vec<Span> = x.iter().filter(left_out).copied().collect();
        let places: Vec<(usize, usize)> = x
            .iter()
            .map(|s| (Self::host_offset(s.at), to_usize(s.bytes)))
            .collect();
        let read = |at: usize, to: &mut [u8]| {
            to.copy_from_slice(&self.bytes[at..at + to.len()]);
            Ok(())
        };
        let all = blocks_in(&places, 3, &read, &|k, from, bytes| {
            let at = x[k].at + from as u64;
            let odd = odd(span(at, bytes.len() as u64), bytes)?;
            Ok(odd
                .into_iter()
                .map(|i| (0, at + i as u64))
                .collect::<Vec<_>>())
        })?;
        Ok(all.into_iter().flatten().flatten().collect())
    }

    fn put(&mut self, _: usize, at: u64, bytes: &[u8]) -> R<()> {
        if self.refuses == Some(at) {
            return Err("it takes no bytes".into());
        }
        self.ones.extend((bytes.len() == 1).then_some(at));
        self.bytes[Self::host_offset(at)..][..bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    fn fill(&mut self, x: &[Span], byte: u8) -> R<()> {
        for s in x {
            self.bytes[Self::host_offset(s.at)..][..to_usize(s.bytes)].fill(byte);
        }
        Ok(())
    }

    fn fill_local(&mut self, byte: u8) -> R<bool> {
        self.local = f32::from_le_bytes([byte; 4]);
        self.each = Some(byte);
        Ok(true)
    }

    fn run(&mut self, edit: Option<Edit>) -> R<Ran> {
        let each = self.each.take();
        if self.still {
            return Ok(Ran::Whole);
        }
        let left = |launch| edit == Some(Edit::Leave { launch });
        if !left(0) {
            let by = if let Some(Edit::Pointer {
                launch: 0,
                slot: 1,
                by,
            }) = edit
            {
                by.cast_unsigned()
            } else {
                0
            };
            self.launched(each, &|u| u.first(by))?;
        }
        let holds =
            |most: f32| (0..LIVE).all(|i| (0.0..=most).contains(&self.get(SCRATCH + 4 * i)));
        if self.fact.is_some_and(|most| !holds(most)) {
            return Ok(Ran::Stopped("a word is out of its range".into()));
        }
        if !left(1) {
            self.launched(each, &Host::second)?;
        }
        Ok(Ran::Whole)
    }
}

/// Two or four bytes of a fill are one number: the first is none in any format, the others are
/// finite in each.
#[test]
fn the_large_fill_is_a_number_in_every_format() {
    let [nan, zero, large] = memory::FILLS;
    for (byte, finite) in [(nan, false), (zero, true), (large, true)] {
        let two = u16::from_le_bytes([byte; 2]);
        assert_eq!(
            f32::from_le_bytes([byte; 4]).is_finite(),
            finite,
            "f32 and {byte:#x}"
        );
        assert_eq!(two & 0x7f80 != 0x7f80, finite, "bf16 and {byte:#x}");
        assert_eq!(two & 0x7c00 != 0x7c00, finite, "f16 and {byte:#x}");
        assert_eq!(byte & 0x7f != 0x7f, finite, "FP8 (E4M3) and {byte:#x}");
    }
}

/// The right unit is clean, each question had bytes to ask, and its memory is as it was. The error
/// word, which every run changes, is not told.
#[test]
fn a_right_unit_is_clean_and_its_memory_is_put_back() {
    for in_place in [false, true] {
        let mut u = Host {
            in_place,
            ..Host::new(Wrong::Nothing)
        };
        let before = u.bytes.clone();
        let a = ask(&mut u).unwrap();
        assert!(a.is_clean(), "{a:?}");
        assert!(
            a.beside > 0
                && a.kept > 0
                && a.unnamed == 8
                && a.local
                && a.own_pages == PAGE - 4 * LIVE,
            "{a:?}"
        );
        assert_eq!((a.outputs, a.in_place), (16, if in_place { 16 } else { 0 }));
        assert!(u.bytes == before);
        assert_eq!(left_out(&mut u), Ok(vec![Shown::Result; 2]));
        // One byte changed after the unit is told at its place, and one that nobody claims is not.
        // In place, no output byte takes a fill.
        let of = if in_place {
            vec![Plant::Beside, Plant::Unclaimed]
        } else {
            vec![
                Plant::Beside,
                Plant::Unwritten,
                Plant::Follows,
                Plant::Unclaimed,
            ]
        };
        assert_eq!(
            plants(&mut u),
            Ok(of.into_iter().map(|p| (p, true)).collect())
        );
        assert!(
            [SCRATCH + 4 * ROWS - 1, ERROR + 3]
                .iter()
                .all(|x| u.ones.contains(x)),
            "scratch and the error word"
        );
        // Its results become NaN, as 0 times NaN and 0 times infinity are.
        assert!(masked(&mut u).unwrap().unwrap().fault().is_some());
        assert!(u.bytes == before);
    }
}

/// Each planted fault is found by its question, at its place.
#[test]
fn a_unit_with_one_thing_wrong_is_found_by_its_question() {
    use Wrong::*;
    let last = Y + 4 * (LIVE - 1);
    for (wrong, fault, range, at) in [
        (
            RowAfterBuffer,
            Fault::Stray,
            "gap",
            SCRATCH + 4 * (ROWS + 9),
        ),
        (OtherLayer, Fault::Stray, "pages", LAYER),
        (CellAfterLast, Fault::Stray, "pages", POOL + 4 * LIVE),
        (WeightBit, Fault::Stray, "weight", WEIGHT + 4),
        (LastRowLeft, Fault::Unwritten, "outputs", last),
        (ZeroTimesStale, Fault::Follows, "outputs", Y),
        (LargerThanStale, Fault::Follows, "outputs", Y),
        (IfStale, Fault::Follows, "outputs", Y),
        (Local, Fault::Follows, "outputs", Y),
        (ZeroTimesOldPage, Fault::Follows, "outputs", Y),
    ] {
        let a = ask(&mut Host::new(wrong)).unwrap();
        assert_eq!(
            counts(&a).keys().collect::<Vec<_>>(),
            [&fault],
            "{wrong:?}: {a:?}"
        );
        let first = &a.found[0];
        // A byte of a number may be the same by chance, and a piece is named by its first byte.
        assert!(
            first.range == range && first.at.abs_diff(at) < 24,
            "{wrong:?}: {a:?}, wanted {range} at {at:x}"
        );
    }
}

/// **Before each launch of a kernel stands a fill, after the end of the one before; before a
/// collective's halves none, and in a run that asks for none nowhere.** Two GPUs, a collective
/// between.
#[test]
fn a_fill_stands_before_each_launch_and_before_no_collective() {
    use turns::Turned::{Call, Fill, Wait};
    let all = || vec![vec!["a0", "a1", "half", "a2"], vec!["b0", "half", "b1"]];
    let order = |local| {
        let mut done = vec![];
        turns::one_at_a_time(all(), |c| *c == "half", local, &mut |t| {
            done.push(match t {
                Fill { gpu, byte } => format!("fill {gpu} {byte:x}"),
                Call { gpu, call } => format!("{call} on {gpu}"),
                Wait { gpu, .. } => format!("end {gpu}"),
            });
            Ok(())
        })
        .unwrap();
        done
    };
    let with = order(Some(0x7b));
    let each = |gpu: usize, call: &str| {
        [
            format!("fill {gpu} 7b"),
            format!("{call} on {gpu}"),
            format!("end {gpu}"),
        ]
    };
    let halves = ["half on 0", "half on 1", "end 0", "end 1"].map(String::from);
    let want = [each(0, "a0"), each(0, "a1"), each(1, "b0")].concat();
    let want = [
        want,
        halves.to_vec(),
        each(0, "a2").to_vec(),
        each(1, "b1").to_vec(),
    ]
    .concat();
    assert_eq!(with, want);
    let without: Vec<String> = want
        .into_iter()
        .filter(|x| !x.starts_with("fill"))
        .collect();
    assert_eq!(order(None), without);
    let alone = turns::one_at_a_time(
        vec![vec!["half"], vec!["b0"]],
        |c| *c == "half",
        None,
        &mut |_| Ok(()),
    );
    assert_eq!(
        alone,
        Err("a collective without its other half".to_string())
    );
}

/// A pass that compares the far memory by itself asks a unit of the near one alone: a write into
/// another layer's page is seen there, one into the weight is not looked at.
#[test]
fn a_unit_asked_of_the_near_memory_says_how_much_it_looked_at() {
    let near = [span(LAYER, 4)];
    let a = ask_near(&mut Host::new(Wrong::OtherLayer), &near).unwrap();
    assert!(
        a.kept == 4 && a.found.len() == 1 && a.found[0].at == LAYER,
        "{a:?}"
    );
    let a = ask_near(&mut Host::new(Wrong::WeightBit), &near).unwrap();
    assert!(a.kept == 4 && a.is_clean(), "{a:?}");
}

/// A cache row that is left alone holds its input: this check says that it does not look there, and
/// finds nothing.
#[test]
fn a_row_left_alone_in_place_is_said_to_be_unasked() {
    let a = ask(&mut Host {
        in_place: true,
        ..Host::new(Wrong::LastRowLeft)
    })
    .unwrap();
    assert!(a.is_clean() && a.in_place == a.outputs, "{a:?}");
}

/// Each row written in place has to change: one that is left alone is told by its number, and so is
/// one put back by hand after a right run.
#[test]
fn a_row_in_place_that_does_not_change_is_told() {
    let rows: Vec<Vec<Span>> = (0..LIVE).map(|i| vec![span(POOL + 4 * i, 4)]).collect();
    let host = |wrong| Host {
        in_place: true,
        ..Host::new(wrong)
    };
    let mut u = host(Wrong::Nothing);
    let before = u.bytes.clone();
    assert_eq!(unchanged(&mut u, &rows, &[], None), Ok(vec![]));
    assert_eq!(unchanged(&mut u, &rows, &[], Some(1)), Ok(vec![1]));
    assert!(u.bytes == before);
    let last = to_usize(LIVE) - 1;
    assert_eq!(
        unchanged(&mut host(Wrong::LastRowLeft), &rows, &[], None),
        Ok(vec![last])
    );
}

/// **A row turned in place by its position is rightly left as it was at position 0**, and with
/// another position there it has to change. A row that nobody writes is left with that too, and one
/// without another position stays told: so does each that has none of its own.
#[test]
fn a_row_turned_by_nothing_is_asked_with_another_position() {
    let rows: Vec<Vec<Span>> = (0..LIVE).map(|i| vec![span(POOL + 4 * i, 4)]).collect();
    let host = |wrong, positions: [u32; 4]| {
        let mut u = Host {
            in_place: true,
            turns: true,
            ..Host::new(wrong)
        };
        (0..)
            .zip(positions)
            .for_each(|(i, p)| u.set_word(POSITIONS + 4 * i, p));
        u
    };
    let further = |by: u32| {
        move |u: &mut Host, left: &[usize]| {
            let word = |i: &usize| {
                let at = POSITIONS + 4 * *i as u64;
                (
                    span(at, 4),
                    (u32::try_from(u.word(at)).unwrap() + by)
                        .to_le_bytes()
                        .to_vec(),
                )
            };
            Ok(Some(left.iter().map(word).collect()))
        }
    };
    let asked = |mut u: Host, others: OtherNumbers<'_, Host>| {
        let before = u.bytes.clone();
        let found = changed_in_place(&mut u, &rows, others);
        assert!(u.bytes == before, "it left other bytes");
        found
    };
    let changed = |by_number| {
        Ok(InPlace::Changed {
            by_number,
            told: true,
        })
    };
    // Those that the first run left, and of them those that the second left too.
    let left =
        |x: &[usize], again: &[usize]| Ok(InPlace::Left(x.to_vec(), Again::Left(again.to_vec())));
    assert_eq!(
        asked(host(Wrong::Nothing, [0, 5, 0, 7]), &mut further(1)),
        changed(2)
    );
    // The last row, which the control puts back, is itself at position 0.
    assert_eq!(
        asked(host(Wrong::Nothing, [3, 5, 6, 0]), &mut further(16)),
        changed(1)
    );
    // Where every row changes by its own number no other one is asked for.
    let mut none = |_: &mut Host, _: &[usize]| -> R<_> { panic!("nothing was left") };
    assert_eq!(
        asked(host(Wrong::Nothing, [3, 5, 6, 7]), &mut none),
        changed(0)
    );
    // The row that nobody writes, at a position of its own and at 0; beside one that is rightly
    // left.
    assert_eq!(
        asked(host(Wrong::LastRowLeft, [3, 5, 6, 7]), &mut further(1)),
        left(&[3], &[3])
    );
    assert_eq!(
        asked(host(Wrong::LastRowLeft, [0, 5, 6, 0]), &mut further(1)),
        left(&[0, 3], &[3])
    );
    // No other number is found, or it is the same one.
    let none_found = Ok(InPlace::Left(vec![0], Again::NoOtherNumbers));
    assert_eq!(
        asked(host(Wrong::Nothing, [0, 5, 6, 7]), &mut |_, _| Ok(None)),
        none_found
    );
    assert_eq!(
        asked(host(Wrong::Nothing, [0, 5, 6, 7]), &mut further(0)),
        left(&[0], &[0])
    );
    assert_eq!(
        asked(host(Wrong::Nothing, [0, 5, 6, 7]), &mut |_, _| Err(
            "why".into()
        )),
        Err("why".into())
    );
    // The row that was left changes, and with the same words another one does not: that one changed
    // in the first run, so each is written in one of the two.
    let mut to_another = |_: &mut Host, _: &[usize]| {
        let word = |row: u64, position: u32| {
            (
                span(POSITIONS + 4 * row, 4),
                position.to_le_bytes().to_vec(),
            )
        };
        Ok(Some(vec![word(0, 1), word(1, 0)]))
    };
    assert_eq!(
        asked(host(Wrong::Nothing, [0, 5, 6, 7]), &mut to_another),
        changed(1)
    );
    // But the last row, which nobody writes, is left in both.
    assert_eq!(
        asked(host(Wrong::LastRowLeft, [0, 5, 6, 7]), &mut to_another),
        left(&[0, 3], &[3])
    );
    // What the line says of it.
    let says = |x: Again| x.to_string();
    assert_eq!(
        says(Again::NoOtherNumbers),
        "no other numbers were found to ask them with"
    );
    assert_eq!(
        says(Again::Left(vec![0, 1, 2, 9])),
        "with other numbers 4 of them still are: 0 to 2, 9"
    );
    assert_eq!(in_ranges(&[]), "");
    // The control's own run is the second one here, and leaves a row that nobody put back: the
    // control told more than what it was given, so it shows nothing.
    let untold = Ok(InPlace::Changed {
        by_number: 0,
        told: false,
    });
    let mut none = |_: &mut Host, _: &[usize]| -> R<_> { panic!("nothing was left") };
    assert_eq!(
        changed_in_place(
            &mut host(Wrong::FirstRowLeftInRun(2), [3, 5, 6, 7]),
            &rows,
            &mut none
        ),
        untold
    );
    // The first of two words is laid and the second is not taken: the first one's own is back.
    let two = Host {
        refuses: Some(POSITIONS + 4),
        ..host(Wrong::Nothing, [0, 0, 6, 7])
    };
    assert_eq!(asked(two, &mut further(1)), Err("it takes no bytes".into()));
}

/// **A sum over two cards writes over both addends**: the ones that ask for a row on one card lie
/// then in a row that the other card writes, and that one has to change from the ones and not from
/// what stood there before them. As a word's row on two cards that have half of the table each: the
/// card that holds it gets nothing from the other one. **Planted**: the other card writes no
/// result; and one that leaves its row as the ones have it is told by them.
#[test]
fn ones_beside_a_row_may_lie_in_the_other_cards_row() {
    let live = to_usize(LIVE);
    // First the rows on the one card, then the same rows on the other.
    let rows: Vec<Vec<Span>> = [POOL, X]
        .iter()
        .flat_map(|at| (0..LIVE).map(move |i| vec![span(at + 4 * i, 4)]))
        .collect();
    let one = 1f32.to_le_bytes().to_vec();
    // Row 0 is nothing on the one card, and row 3 on the other.
    let host = |wrong| {
        let mut u = Host {
            in_place: true,
            both: true,
            ..Host::new(wrong)
        };
        u.set(WEIGHT, 1.0);
        u.set(X + 4 * (LIVE - 1), 0.0);
        u
    };
    let mut others = |_: &mut Host, left: &[usize]| {
        let of = |i: &usize| {
            let parts = [X, POOL].map(|at| (span(at + 4 * (i % live) as u64, 4), one.clone()));
            beside_own(&parts, &rows[*i])
        };
        Ok(Some(left.iter().flat_map(of).collect::<Vec<_>>()))
    };
    // By the step's own numbers: the row of the one card that gets nothing, and that of the other.
    assert_eq!(
        unchanged(&mut host(Wrong::Nothing), &rows, &[], None),
        Ok(vec![live - 1, live])
    );
    let mut u = host(Wrong::Nothing);
    let before = u.bytes.clone();
    assert_eq!(
        changed_in_place(&mut u, &rows, &mut others),
        Ok(InPlace::Changed {
            by_number: 2,
            told: true
        })
    );
    assert!(u.bytes == before, "it left other bytes");
    let found = changed_in_place(&mut host(Wrong::OtherCardLeft), &rows, &mut others);
    let of_the_other = Again::Left((live..2 * live).collect());
    assert_eq!(
        found,
        Ok(InPlace::Left(
            (live - 1..2 * live).collect(),
            of_the_other.clone()
        ))
    );
    // A word whose numbers are all small: beside a one they are nothing, so the row under the ones
    // stays 1. It changed in the first run, where it had nothing of its own, and that is enough.
    for row in [1, LIVE - 1] {
        let mut u = host(Wrong::Nothing);
        u.set(X + 4 * (LIVE - 1), 4.0);
        u.set(X + 4 * row, 1e-9);
        u.set(POOL + 4 * row, 0.0);
        let on_the_other = live + to_usize(row);
        assert_eq!(
            unchanged(&mut u, &rows, &[], None),
            Ok(vec![live, on_the_other])
        );
        let ones: Vec<_> = [0, row]
            .map(|i| (span(POOL + 4 * i, 4), one.clone()))
            .into();
        assert_eq!(
            unchanged(&mut u, &rows, &ones, None),
            Ok(vec![to_usize(row)])
        );
        let found = changed_in_place(&mut u, &rows, &mut others);
        assert_eq!(
            found,
            Ok(InPlace::Changed {
                by_number: 2,
                told: true
            }),
            "row {row}"
        );
        u.wrong = Wrong::OtherCardLeft;
        let left = InPlace::Left((live..2 * live).collect(), of_the_other.clone());
        assert_eq!(changed_in_place(&mut u, &rows, &mut others), Ok(left));
    }
    // The ones lie in the other card's row 3, which it leaves: that is no change.
    let ones = [(span(X + 4 * (LIVE - 1), 4), one.clone())];
    assert_eq!(
        unchanged(&mut host(Wrong::OtherCardLeft), &rows, &ones, None),
        Ok((live..2 * live).collect())
    );
}

/// **A row in place that is added to nothing is rightly left as it was**, as a word's row on the
/// card that holds it where the other card's half of the table has none: it is asked with ones in
/// its other addend, and has to change. A row that nobody writes is left with them too. Its own
/// bytes get no ones: with them it would look changed.
#[test]
fn a_row_added_to_nothing_is_asked_with_ones_beside_it() {
    let rows: Vec<Vec<Span>> = (0..LIVE).map(|i| vec![span(POOL + 4 * i, 4)]).collect();
    let one = 1f32.to_le_bytes().to_vec();
    let host = |wrong, nothing: &[u64]| {
        let mut u = Host {
            in_place: true,
            ..Host::new(wrong)
        };
        nothing.iter().for_each(|i| u.set(X + 4 * i, 0.0));
        u
    };
    // An item is made of its row of `x` and of what stood in the page.
    let parts = |i: usize| [X, POOL].map(|at| (span(at + 4 * i as u64, 4), one.clone()));
    let mut others = |_: &mut Host, left: &[usize]| {
        Ok(Some(
            left.iter()
                .flat_map(|i| beside_own(&parts(*i), &rows[*i]))
                .collect::<Vec<_>>(),
        ))
    };
    let mut asked = |mut u: Host| {
        let before = u.bytes.clone();
        let found = changed_in_place(&mut u, &rows, &mut others);
        assert!(u.bytes == before, "it left other bytes");
        found
    };
    assert_eq!(
        asked(host(Wrong::Nothing, &[0, 3])),
        Ok(InPlace::Changed {
            by_number: 2,
            told: true
        })
    );
    let last = to_usize(LIVE) - 1;
    assert_eq!(
        asked(host(Wrong::LastRowLeft, &[0])),
        Ok(InPlace::Left(vec![0, last], Again::Left(vec![last])))
    );
    assert_eq!(
        asked(host(Wrong::LastRowLeft, &[])),
        Ok(InPlace::Left(vec![last], Again::Left(vec![last])))
    );
    // Planted: a sum that leaves out the other addend, here by a weight of nothing. With ones there
    // each row is still what it was.
    let mut u = host(Wrong::Nothing, &[]);
    u.set(WEIGHT, 0.0);
    let all: Vec<usize> = (0..to_usize(LIVE)).collect();
    assert_eq!(asked(u), Ok(InPlace::Left(all.clone(), Again::Left(all))));
    // The ones go beside the row's own bytes alone, also where a part lies half over them, and
    // nothing is left of a row without another part.
    assert_eq!(
        beside_own(&parts(1), &rows[1]),
        [(span(X + 4, 4), one.clone())]
    );
    assert_eq!(
        beside_own(&[(span(POOL, 8), one.clone())], &rows[1]),
        [(span(POOL, 4), one.clone())]
    );
    assert_eq!(beside_own(&[(span(POOL + 4, 4), one)], &rows[1]), []);
}

/// **A kernel that goes wrong beside one number of a row alone is told where that number is laid by
/// hand**, by each question of a real step, and in no step that has it nowhere: it writes
/// elsewhere, ends early, or takes what lies beside its inputs into its own result. So a fact's
/// edge is asked, such as the last of all experts. The number goes back, and a right unit passes
/// beside it.
#[test]
fn what_a_kernel_does_beside_one_number_is_told_where_it_is_laid() {
    let laid = |mut u: Host, number: u32, items: &[Vec<Span>]| {
        let before = u.bytes.clone();
        let words = [(span(NOT_GIVEN, 4), number.to_le_bytes().to_vec())];
        let found = ask_near_with(&mut u, &[], &words).unwrap().found;
        assert!(u.bytes == before, "{:?}: it left other bytes", u.wrong);
        let said = beside_numbers(&mut u, &[], items, &words).unwrap();
        assert!(u.bytes == before, "{:?}: it left other bytes", u.wrong);
        (
            found.iter().map(|f| (f.fault, f.at)).collect::<Vec<_>>(),
            said,
        )
    };
    let right = || (vec![], ByHand::Right);
    for (wrong, found) in [
        (Wrong::StrayByOtherTable, (Fault::Stray, OTHER + 4)),
        (Wrong::IdleByOtherTable, (Fault::Unwritten, Y)),
        (Wrong::StaleByOtherTable, (Fault::Follows, Y)),
    ] {
        // The step's own number there is 2: with it nobody sees the fault.
        assert!(ask(&mut Host::new(wrong)).unwrap().is_clean(), "{wrong:?}");
        assert_eq!(laid(Host::new(wrong), 2, &[]), right(), "{wrong:?}");
        let (all, said) = laid(Host::new(wrong), 1, &[]);
        assert_eq!(all, [found], "{wrong:?}");
        assert!(
            matches!(&said, ByHand::Wrong(x) if x.starts_with(&format!("{:?}: ", found.0))),
            "{said:?}"
        );
    }
    assert_eq!(laid(Host::new(Wrong::Nothing), 1, &[]), right());
    // Written in place no fill shows that a kernel ended early: each row has to change, and one
    // that does not leaves the question open.
    let rows: Vec<Vec<Span>> = (0..LIVE).map(|i| vec![span(POOL + 4 * i, 4)]).collect();
    let host = |wrong| Host {
        in_place: true,
        ..Host::new(wrong)
    };
    let unseen = |x: &(Vec<_>, ByHand)| x.0.is_empty() && matches!(x.1, ByHand::Unseen(_));
    assert_eq!(laid(host(Wrong::Nothing), 1, &rows), right());
    assert!(unseen(&laid(host(Wrong::IdleByOtherTable), 1, &rows)));
    assert!(
        unseen(&laid(host(Wrong::Nothing), 1, &[])),
        "nobody says which rows those are"
    );
    // Nor does one whose contract claims no result.
    assert!(matches!(
        laid(
            Host {
                alone: true,
                ..Host::new(Wrong::Nothing)
            },
            1,
            &[]
        )
        .1,
        ByHand::Unseen(_)
    ));
    // A number of an input in the step's storage, which a run fills around: beside one that is none
    // a write into another layer's page is told where somebody looks there.
    let input = |mut u: Host, x: f32, near: &[Span]| {
        let mut before = u.bytes.clone();
        let said =
            beside_numbers(&mut u, near, &[], &[(span(X, 4), x.to_le_bytes().to_vec())]).unwrap();
        // What a wrong kernel writes over in memory that no run fills is told, and stays.
        let layer = to_usize(LAYER - X)..to_usize(LAYER - X) + 4;
        if matches!(said, ByHand::Wrong(_)) {
            assert_ne!(u.bytes[layer.clone()], before[layer.clone()]);
            before[layer.clone()].copy_from_slice(&u.bytes[layer]);
        }
        assert!(u.bytes == before, "{:?}: it left other bytes", u.wrong);
        said
    };
    let near = [span(LAYER, 4)];
    assert_eq!(input(Host::new(Wrong::Nothing), 5.0, &near), ByHand::Right);
    assert_eq!(
        input(Host::new(Wrong::OtherLayerOnNan), 5.0, &near),
        ByHand::Right
    );
    let far = input(Host::new(Wrong::OtherLayerOnNan), f32::NAN, &near);
    assert!(
        matches!(&far, ByHand::Wrong(x) if x.starts_with("Stray: ") && x.contains("pages")),
        "{far:?}"
    );
    // The word that the first launch makes of the number is past what the second one may be given:
    // it is not made, and the log says why.
    let bound = || Host {
        fact: Some(50.0),
        ..Host::new(Wrong::Nothing)
    };
    assert_eq!(input(bound(), 5.0, &[]), ByHand::Right);
    let stopped = input(bound(), 100.0, &[]);
    assert!(
        matches!(&stopped, ByHand::Unseen(why) if why.contains("out of its range")),
        "{stopped:?}"
    );
    // A number that is not taken: the unit's own is back.
    let mut u = Host {
        refuses: Some(NOT_GIVEN + 4),
        ..Host::new(Wrong::Nothing)
    };
    let before = u.bytes.clone();
    let two = [
        (span(NOT_GIVEN, 4), vec![1; 4]),
        (span(NOT_GIVEN + 4, 4), vec![1; 4]),
    ];
    assert!(ask_near_with(&mut u, &[], &two).is_err());
    u.refuses = None;
    assert!(u.bytes[to_usize(NOT_GIVEN - X)..][..4] == before[to_usize(NOT_GIVEN - X)..][..4]);
}

/// The controls: a pointer that is moved is seen, and so is each launch that is left out; a launch
/// that nothing reads is told.
#[test]
fn the_controls_are_seen() {
    let mut u = Host::new(Wrong::Nothing);
    for edit in [
        Edit::Pointer {
            launch: 0,
            slot: 1,
            by: 8,
        },
        Edit::Leave { launch: 0 },
        Edit::Leave { launch: 1 },
    ] {
        let a = asked(&mut u, Some(edit)).unwrap();
        assert!(!a.is_clean(), "{edit:?}");
    }
    /// The second launch alone gives the result, and the first one's is read by nobody.
    struct Idle(Host);
    impl Unit for Idle {
        fn name(&self) -> String {
            "idle".into()
        }
        fn claims_each_byte(&self) -> bool {
            true
        }
        fn launches(&self) -> usize {
            2
        }
        fn held(&self) -> Vec<(Held, String, Span)> {
            self.0.held()
        }
        fn inputs(&self) -> Vec<Span> {
            self.0.inputs()
        }
        fn outputs(&self) -> Vec<Span> {
            self.0.outputs()
        }
        fn may_write(&self) -> Vec<Span> {
            self.0.may_write()
        }
        fn unnamed(&self) -> Vec<Span> {
            self.0.unnamed()
        }
        fn own_pages(&self) -> R<Vec<Span>> {
            self.0.own_pages()
        }
        fn uploaded(&self) -> Vec<Span> {
            self.0.uploaded()
        }
        fn get_each(&mut self, x: &[Span], f: &mut dyn FnMut(Span, &[u8]) -> R<()>) -> R<()> {
            self.0.get_each(x, f)
        }
        fn put(&mut self, gpu: usize, at: u64, bytes: &[u8]) -> R<()> {
            self.0.put(gpu, at, bytes)
        }
        fn fill(&mut self, x: &[Span], byte: u8) -> R<()> {
            self.0.fill(x, byte)
        }
        fn fill_local(&mut self, _: u8) -> R<bool> {
            Ok(false)
        }
        fn run(&mut self, edit: Option<Edit>) -> R<Ran> {
            if edit != Some(Edit::Leave { launch: 1 }) {
                self.0.first(0);
                self.0.second();
            }
            Ok(Ran::Whole)
        }
    }
    let mut idle = Idle(Host::new(Wrong::Nothing));
    assert_eq!(left_out(&mut idle), Ok(vec![Shown::Nothing, Shown::Result]));
    assert!(
        !ask(&mut idle).unwrap().local,
        "nothing filled local memory, and the answer says so"
    );
}

/// A unit whose own inputs are no numbers may give anything, and may write nowhere else. The plain
/// question does not show the fault: its inputs are numbers.
#[test]
fn a_write_that_only_a_bad_input_causes_is_found() {
    let nan = f32::NAN.to_le_bytes().to_vec();
    for (wrong, found) in [(Wrong::Nothing, false), (Wrong::StrayOnNan, true)] {
        let mut u = Host::new(wrong);
        let (before, mut spoilt) = (u.bytes.clone(), false);
        assert!(ask(&mut u).unwrap().is_clean(), "{wrong:?}");
        let odd = after_bad_inputs(&mut u, &[], &[(span(X, 4 * LIVE), nan.clone())], &mut |u| {
            spoilt = u.get(Y).is_nan();
            Ok(())
        });
        let odd = odd.unwrap();
        assert!(spoilt, "the input reached the result");
        assert_eq!(
            odd.first().map(|f| (f.fault, f.range.as_str(), f.at)),
            found.then_some((Fault::Stray, "other", OTHER + 4))
        );
        assert!(u.bytes == before);
    }
    assert!(after_bad_inputs(
        &mut Host::new(Wrong::Nothing),
        &[],
        &[(span(X, 3), nan)],
        &mut |_| Ok(())
    )
    .is_err());
}

/// **A run in a series is what it is alone**: it finds the same and leaves the same bytes, whatever
/// the run before it left in what the step holds, in the inputs too; and at the end all is put
/// back.
#[test]
fn a_run_in_a_series_starts_from_the_same_bytes_as_alone() {
    let bad = |x: f32| vec![(span(X, 4 * LIVE), x.to_le_bytes().to_vec())];
    let page = vec![(span(POOL, 4 * LIVE), f32::NAN.to_le_bytes().to_vec())];
    let all = [
        vec![],
        bad(f32::NAN),
        vec![],
        page,
        bad(f32::INFINITY),
        // What one run lays, and so does not hold still, the next one has to.
        vec![(span(OTHER, 0x20), 3_u32.to_le_bytes().to_vec())],
        bad(f32::NAN),
    ];
    let near = [span(LAYER, 4)];
    for (wrong, odd) in [
        (Wrong::Nothing, 0),
        (Wrong::StrayOnNan, 2),
        (Wrong::OtherLayerOnNan, 1),
        (Wrong::ZeroTimesOldRow, 0),
    ] {
        for (in_place, new_row, both) in [
            (false, false, false),
            (true, false, false),
            (false, true, false),
            (false, false, true),
        ] {
            let what = format!("{wrong:?}, {in_place}, {new_row}, {both}");
            let new = || Host {
                in_place,
                new_row,
                both,
                ..Host::new(wrong)
            };
            let mut left = vec![];
            let mut look = |u: &mut Host| {
                left.push(u.bytes.clone());
                let own = [span(X, 4 * ROWS), span(OTHER, 0x20)];
                for s in own.into_iter().chain(u.may_write()) {
                    u.fill(&[s], 0x5a)?;
                }
                Ok(())
            };
            let mut u = new();
            let mut one = |bad: &Vec<_>| after_bad_inputs(&mut u, &near, bad, &mut look).unwrap();
            let alone: Vec<_> = all.iter().map(&mut one).collect();
            let mut v = new();
            let mut runs = Spoilt::new(&mut v).unwrap();
            let mut next = |bad: &Vec<_>| runs.run(&near, bad, &mut look).unwrap();
            let in_series: Vec<_> = all.iter().map(&mut next).collect();
            runs.end().unwrap();
            assert_eq!(in_series, alone, "{what}");
            let found = alone.iter().filter(|x| !x.is_empty()).count();
            // The sum over two writes the page's bad rows over the input too.
            let odd = odd + usize::from(both && wrong == Wrong::StrayOnNan);
            assert_eq!(found, odd, "{what}: {alone:?}");
            let (by_itself, after_others) = left.split_at(all.len());
            for (k, (x, y)) in by_itself.iter().zip(after_others).enumerate() {
                assert!(x == y, "{what}: run {k} left other bytes than alone");
            }
            assert!(u.bytes == v.bytes, "{what}: put back otherwise");
            if wrong != Wrong::OtherLayerOnNan {
                assert!(v.bytes == new().bytes, "{what}: its memory is put back");
            }
        }
    }
}

/// **Bytes compared a block at a time give each odd place**, as one by one, at each length around a
/// block's end; the bytes that they are held against may go on behind the last one.
#[test]
fn a_block_that_differs_gives_each_of_its_odd_places() {
    let right = unlike(3 * 4_096 + 100);
    for n in [0, 1, 4_095, 4_096, 4_097, 8_192, 3 * 4_096 + 100] {
        for odd in [
            vec![],
            vec![0],
            vec![4_095, 4_096],
            vec![4_097, 8_191, 8_192, 12_387],
        ] {
            let odd: Vec<usize> = odd.into_iter().filter(|k| *k < n).collect();
            let mut is = right[..n].to_vec();
            odd.iter().for_each(|k| is[*k] ^= 0x10);
            assert_eq!(memory::unlike(&is, |k| &right[k..]), odd, "{n}");
        }
    }
}

/// **A fact that holds for nothing where all outputs are broken at once is broken by one of them
/// alone**: of a number that it says only beside a right one, and of a count that is one short. One
/// that nothing breaks is told, and the memory goes back.
#[test]
fn an_output_is_broken_beside_right_ones_too() {
    let mut u = Host::new(Wrong::Nothing);
    let (view, seen) = (Y, Y + 4);
    let (mut right, before) = ([0; 2], u.bytes.clone());
    after_bad_inputs(&mut u, &[], &[], &mut |u| {
        right = [u.word(view), u.word(seen)];
        Ok(())
    })
    .unwrap();
    let mut broken = |u: &mut Host| {
        let now = [u.word(view), u.word(seen)];
        let holds = [
            now[1] == right[1],
            now[1] != right[1] || now[0] == right[0],
            now[1] != right[1].wrapping_sub(1),
            true,
        ];
        Ok((0..4).filter(|k| !holds[*k]).collect())
    };
    let ways: [&dyn Fn(u64) -> u8; 2] = [&|_| 0xff, &|_| 0x7f];
    let mut left = |each: &[(Vec<Span>, usize)]| {
        let facts = (0..4).collect();
        let mut runs = Spoilt::new(&mut u).unwrap();
        let left = hold_still(&mut runs, each, &ways, facts, &mut broken).unwrap();
        runs.end().unwrap();
        assert!(u.bytes == before);
        left.into_iter().collect::<Vec<_>>()
    };
    let part = |at| (vec![span(at, 4)], 4);
    assert_eq!(left(&[part(view), part(seen)]), [3]);
    // As one output nobody breaks one number beside the other.
    assert_eq!(left(&[(vec![span(view, 8)], 4)]), [1, 3]);
    assert_eq!(left(&[]), [0, 1, 2, 3]);
}

/// **A launch that goes by a table which it is not given is told**: one that reads past the end of
/// its own, or another request's word there, one that is led there by a word of its own, one that
/// takes the difference of two words, one that asks whether a word is 2 or more, and one that
/// writes elsewhere for it; whatever stood in that table. Each of them is right in every other
/// question here. An honest unit gives the same, and all goes back.
#[test]
fn a_table_that_no_launch_is_given_is_asked_for() {
    let odd = |wrong: Wrong, own: [u32; 8], width: usize| {
        let mut u = Host::new(wrong);
        own.iter()
            .zip(0u64..)
            .for_each(|(x, i)| u.set_word(NOT_GIVEN + 4 * i, *x));
        let before = u.bytes.clone();
        let odd = memory::blind_to(&mut u, &[], &[(span(NOT_GIVEN, 0x20), width)]).unwrap();
        let back = |from: u64, to: u64| {
            u.bytes[Host::host_offset(from)..Host::host_offset(to)]
                == before[Host::host_offset(from)..Host::host_offset(to)]
        };
        assert!(back(X, OTHER) && back(TABLE, END), "{wrong:?}, {own:?}");
        odd.map(|x| {
            if x.starts_with("it writes in other") {
                "a write"
            } else {
                "another result"
            }
        })
    };
    let some = [1, 1, 5, 1, 1, 1, 1, 1];
    for own in [[0; 8], [1; 8], [2; 8], some] {
        assert_eq!(odd(Wrong::Nothing, own, 4), None, "{own:?}");
        for wrong in [
            Wrong::UngivenTableWord,
            Wrong::NeighboursTableWord,
            Wrong::TableThroughTable,
            Wrong::TableDifference,
        ] {
            assert_eq!(
                odd(wrong, own, 4),
                Some("another result"),
                "{wrong:?}, {own:?}"
            );
        }
        assert_eq!(
            odd(Wrong::StrayByOtherTable, own, 4),
            Some("a write"),
            "{own:?}"
        );
    }
    // By a number of the table itself: 0 and 1 would not show it.
    assert_eq!(odd(Wrong::TwoOrMore, some, 4), Some("another result"));
    // Words of 8 bytes, one of them a row that is none: its upper half comes to another place.
    // Where none is below 0 no run lays one, which could lead a kernel out of its memory.
    let less = u32::MAX;
    assert_eq!(
        odd(Wrong::UpperHalf, [3, 0, less, less, 1, 0, 2, 0], 8),
        Some("another result")
    );
    assert_eq!(odd(Wrong::UpperHalf, [3, 0, 7, 0, 1, 0, 2, 0], 8), None);
    // A table whose words have no known width is not taken.
    for width in [0, 2, 16] {
        assert!(memory::blind_to(
            &mut Host::new(Wrong::Nothing),
            &[],
            &[(span(NOT_GIVEN, 0x20), width)]
        )
        .is_err());
    }
}

/// **Which words of such a table a unit goes by is told**, and a write over the laid words too.
#[test]
fn the_table_that_a_unit_goes_by_is_told_by_name() {
    let tables = [(span(NOT_GIVEN, 0x20), 4), (span(OTHER, 0x20), 4)];
    // Down to 8 bytes.
    let mut u = Host::new(Wrong::TwoOrMoreInStorage);
    u.set_word(OTHER, 3);
    let what = "bytes 0 to 8 of it, [0, 0, 0, 0, 0, 0, 0, 0] in place of [3, 0, 0, 0, 0, 0, 0, 0]"
        .to_string();
    assert_eq!(
        memory::by_which(&mut u, &[], &tables),
        Ok(Ok((span(OTHER, 0x20), what)))
    );
    let none = |wrong| memory::by_which(&mut Host::new(wrong), &[], &tables);
    assert_eq!(none(Wrong::Nothing), Ok(Err("no table alone shows it")));
    assert_eq!(
        none(Wrong::EachTimeAnother(0)),
        Ok(Err("the same words give another result each time"))
    );
    // The control of the same: a byte changed there after the launches is told, among the step's
    // free bytes and in memory that no run fills. Where a launch may write it is none, and the
    // control says so.
    for (table, told) in [
        (span(OTHER, 0x20), true),
        (span(NOT_GIVEN, 0x20), true),
        (span(SCRATCH, 4 * ROWS), false),
    ] {
        let mut u = Host::new(Wrong::Nothing);
        let before = u.bytes.clone();
        assert_eq!(
            memory::tells_a_write_over(&mut u, &[], &[(table, 4)]),
            Ok(told),
            "{table:x?}"
        );
        assert!(u.bytes == before, "its memory is put back");
    }
}

/// **Codes with scales get a bad number each, the code its own and the scale its own, and each in a
/// run of its own**: a unit that writes elsewhere after a bad code is told, one that does so after
/// a bad scale too, and a right one passes. A unit that goes wrong only where a code is bad beside
/// good scales, or a scale beside good codes, is not seen where both are laid at once, and is told
/// by the run of its kind.
#[test]
fn a_bad_code_and_a_bad_scale_are_each_asked() {
    let (code, scale) = (vec![0x7f], f32::NAN.to_le_bytes().to_vec());
    let form = |cell: usize| {
        [code.clone(), scale.clone()]
            .get(cell)
            .map(|x| (cell, x.clone()))
    };
    // As a view gives them: block by block, its codes and then its scale.
    let cells = [
        (0, span(X, 4)),
        (1, span(X + 8, 4)),
        (0, span(X + 4, 4)),
        (1, span(X + 12, 4)),
    ];
    let all = memory::by_cell(&cells, &form).unwrap();
    assert_eq!(
        all,
        [
            ((0, code.clone()), vec![span(X, 8)]),
            ((1, scale.clone()), vec![span(X + 8, 8)])
        ]
    );
    assert!(
        memory::by_cell(&[(2, span(X, 4))], &form).is_err(),
        "a cell of no known form is told"
    );
    let bad = all
        .iter()
        .flat_map(|((cell, x), of)| of.iter().map(|s| (Some(*cell), (*s, x.clone()))))
        .collect();
    let runs = memory::one_cell_a_run(bad);
    assert_eq!(
        runs.iter().map(|r| (r.0, r.1.len())).collect::<Vec<_>>(),
        [(Some(0), 1), (Some(1), 1)]
    );
    // What has no such cell is laid together, and apart from these.
    assert_eq!(
        memory::one_cell_a_run(vec![(None, 1), (Some(0), 2), (None, 3)]),
        [(None, vec![1, 3]), (Some(0), vec![2])]
    );
    let told = |wrong: Wrong, bad: &[(Span, Vec<u8>)]| {
        let mut u = Host::new(wrong);
        assert!(
            ask(&mut u).unwrap().is_clean(),
            "{wrong:?} is right beside good rows"
        );
        let found = after_bad_inputs(&mut u, &[], bad, &mut |_| Ok(())).unwrap();
        found.first().map(|f| (f.fault, f.at)) == Some((Fault::Stray, OTHER + 4))
    };
    let at_once = [&runs[0].1[..], &runs[1].1].concat();
    for (wrong, codes, scales, together) in [
        (Wrong::Nothing, false, false, false),
        (Wrong::StrayOnBadCode, true, false, true),
        (Wrong::StrayOnBadScale, false, true, true),
        (Wrong::StrayOnBadCodeAlone, true, false, false),
        (Wrong::StrayOnBadScaleAlone, false, true, false),
    ] {
        let found = (
            told(wrong, &runs[0].1),
            told(wrong, &runs[1].1),
            told(wrong, &at_once),
        );
        assert_eq!(found, (codes, scales, together), "{wrong:?}");
    }
}

/// **A table that the contract does not name lies among the bytes that each run fills**: the words
/// that are laid there are not what the run filled, and no launch wrote them. A right unit goes by
/// none; one that writes over the laid words is told, and so is one that goes by a word there which
/// only the table's own ones have, as a row's number above 1.
#[test]
fn the_words_laid_in_a_table_that_no_contract_names_are_no_stray_write() {
    let tables = [(span(NOT_GIVEN, 0x20), 4), (span(OTHER, 0x20), 4)];
    for (wrong, odd) in [
        (Wrong::Nothing, None),
        (
            Wrong::StrayByOtherTable,
            Some(format!("it writes in other at {:x}", OTHER + 4)),
        ),
        (
            Wrong::TwoOrMoreInStorage,
            Some(format!("another result in {:x?}", span(Y, 4 * LIVE))),
        ),
    ] {
        let mut u = Host::new(wrong);
        u.set_word(OTHER, 3);
        let before = u.bytes.clone();
        assert_eq!(memory::blind_to(&mut u, &[], &tables), Ok(odd), "{wrong:?}");
        assert!(u.bytes == before, "{wrong:?}: its memory is put back");
    }
}

/// **After a bad input the step's tables hold their own words**, also one that the contract does
/// not name: a unit that looks there only when a number is none, and then goes by a word from 0 up,
/// writes where it may not. With the run's fill there, below 0 in each word, it would do nothing of
/// it. Its own words are held to stay as they are.
#[test]
fn after_a_bad_input_a_table_that_nobody_names_has_its_own_words() {
    let bad = [(span(X, 4 * LIVE), f32::NAN.to_le_bytes().to_vec())];
    let found = |wrong, tables| {
        let mut u = Host {
            tables,
            ..Host::new(wrong)
        };
        u.set_word(OTHER, 3);
        let before = u.bytes.clone();
        assert!(
            after_bad_inputs(&mut u, &[], &[], &mut |_| Ok(()))
                .unwrap()
                .is_empty(),
            "{wrong:?}: behind good rows"
        );
        let found = after_bad_inputs(&mut u, &[], &bad, &mut |_| Ok(())).unwrap();
        assert!(u.bytes == before, "{wrong:?}: its memory is put back");
        found
            .iter()
            .map(|f| (f.fault, f.range.clone()))
            .collect::<Vec<_>>()
    };
    let stray = |range: &str| vec![(Fault::Stray, range.to_string())];
    assert_eq!(found(Wrong::Nothing, true), []);
    assert_eq!(found(Wrong::StrayOnNanByTheTable, true), stray("gap"));
    assert_eq!(
        found(Wrong::StrayOnNanByTheTable, false),
        [],
        "with the fill there nobody would see it"
    );
    // One that writes into the table itself.
    assert_eq!(found(Wrong::StrayOnNan, true), stray("other"));
}

/// The same into memory that outlives the step, which another unit of the step may write: a
/// comparison around all units leaves it out, so it is held here or nowhere.
#[test]
fn a_write_into_another_layers_page_after_a_bad_input_is_found() {
    let bad = [(span(X, 4 * LIVE), f32::NAN.to_le_bytes().to_vec())];
    let near = [span(LAYER, 4)];
    let ask_with = |wrong, near: &[Span]| {
        let mut u = Host::new(wrong);
        assert!(
            ask(&mut u).unwrap().is_clean(),
            "{wrong:?}: with numbers it does nothing of it"
        );
        after_bad_inputs(&mut u, near, &bad, &mut |_| Ok(())).unwrap()
    };
    assert_eq!(ask_with(Wrong::Nothing, &near), []);
    let found = ask_with(Wrong::OtherLayerOnNan, &near);
    let found: Vec<_> = found
        .iter()
        .map(|f| (f.fault, f.range.as_str(), f.at))
        .collect();
    assert_eq!(found, [(Fault::Stray, "pages", LAYER)]);
    assert_eq!(
        ask_with(Wrong::OtherLayerOnNan, &[]),
        [],
        "nobody looked at it, and that is why it is given"
    );
}

/// A bad input that lies in that memory itself, as a cell of a page does, is held against what it
/// was filled with, and is no write.
#[test]
fn a_bad_input_in_a_page_is_no_write_there() {
    let mut u = Host::new(Wrong::Nothing);
    let bad = [(span(POOL, 4 * LIVE), f32::NAN.to_le_bytes().to_vec())];
    let before = u.bytes.clone();
    assert_eq!(
        after_bad_inputs(&mut u, &[span(POOL, 0x200)], &bad, &mut |_| Ok(())),
        Ok(vec![])
    );
    assert!(u.bytes == before);
}

/// **What stands in the pool and no input names may not reach a result**: a kernel that multiplies
/// it by 0 is told by a NaN, one that takes a maximum by an infinity alone, one that makes another
/// finite number of it by its bits, and one that does not load it has no fault. Such cells are
/// those behind a request's rows and those of the row that a result goes to: a new request's state
/// is written where another one's stood.
#[test]
fn a_row_that_no_input_names_reaches_no_result() {
    for (wrong, new_row, seen) in [
        (Wrong::Nothing, false, [true, true]),
        (Wrong::MaskedMaximum, false, [false, true]),
        (Wrong::MaskedAsZero, false, [true, true]),
        (Wrong::MaskedNotLoaded, false, [false, false]),
        (Wrong::MaskedNotLoaded, true, [false, false]),
        (Wrong::ZeroTimesOldRow, true, [true, true]),
    ] {
        let mut u = Host {
            new_row,
            ..Host::new(wrong)
        };
        let before = u.bytes.clone();
        let found = masked(&mut u).unwrap().unwrap();
        let cells = 4 * (ROWS - LIVE) + if new_row { 4 * LIVE } else { 0 };
        assert_eq!(found.cells, cells, "{wrong:?}: the cells that are asked");
        assert_eq!(
            found.read,
            4 * (ROWS - LIVE),
            "{wrong:?}: those that are only read"
        );
        assert_eq!(found.changed.map(|n| n > 0), seen, "{wrong:?}: {found:?}");
        assert!(u.bytes == before, "{wrong:?}: the memory is put back");
        assert!(
            ask(&mut u).unwrap().is_clean(),
            "{wrong:?}: the finite fills do not show it"
        );
        assert_eq!(found.fault().is_some(), seen != [false, false], "{wrong:?}");
        if let Some(why) = found.fault() {
            assert!(
                why.contains("no input names reaches the results"),
                "{wrong:?}: {why}"
            );
        }
    }
}

/// A row in place is an input: a request that has a state keeps it, and a unit that reads it is
/// right.
#[test]
fn a_row_that_an_input_names_is_no_such_cell() {
    let mut u = Host {
        in_place: true,
        ..Host::new(Wrong::ZeroTimesOldRow)
    };
    let found = masked(&mut u).unwrap().unwrap();
    assert_eq!((found.cells, found.fault()), (4 * (ROWS - LIVE), None));
}

/// **A contract that states no value**: each byte that the unit writes has to be the same over all
/// fills of what its events do not read, and one that it leaves alone is no fault. The controls
/// hold for it as for any other, and one whose launches do nothing has none.
#[test]
fn a_unit_without_a_value_is_asked_for_its_memory_alone() {
    let alone = |wrong| Host {
        alone: true,
        ..Host::new(wrong)
    };
    let mut u = alone(Wrong::Nothing);
    let before = u.bytes.clone();
    let a = ask(&mut u).unwrap();
    // Its results, its scratch and the error word, which starts as an input.
    assert!(a.is_clean() && a.beside > 0 && a.kept > 0, "{a:?}");
    assert_eq!((a.outputs, a.in_place), (4 * LIVE + 4 * ROWS + 4, 4));
    assert_eq!(left_out(&mut u), Ok(vec![Shown::Result; 2]));
    assert_eq!(
        plants(&mut u),
        Ok(vec![(Plant::Beside, true), (Plant::Follows, true)])
    );
    assert!(u.bytes == before);
    for edit in [
        Edit::Pointer {
            launch: 0,
            slot: 1,
            by: 8,
        },
        Edit::Leave { launch: 1 },
    ] {
        assert_eq!(
            memory::Controls::new(&mut u).unwrap().shows(edit, &[]),
            Ok(Shown::Result),
            "{edit:?}"
        );
    }
    for (wrong, fault, range) in [
        (Wrong::RowAfterBuffer, Fault::Stray, "gap"),
        (Wrong::OtherLayer, Fault::Stray, "pages"),
        (Wrong::WeightBit, Fault::Stray, "weight"),
        (Wrong::ZeroTimesStale, Fault::Follows, "outputs"),
        (Wrong::LargerThanStale, Fault::Follows, "outputs"),
        (Wrong::Local, Fault::Follows, "outputs"),
    ] {
        let a = ask(&mut alone(wrong)).unwrap();
        assert!(
            a.found
                .iter()
                .any(|f| (f.fault, f.range.as_str()) == (fault, range)),
            "{wrong:?}: {a:?}"
        );
    }
    // The contract does not say that a row is written. With values the same unit is refused.
    assert!(ask(&mut alone(Wrong::LastRowLeft)).unwrap().is_clean());
    assert!(!ask(&mut Host::new(Wrong::LastRowLeft)).unwrap().is_clean());
    let mut still = Host {
        still: true,
        ..alone(Wrong::Nothing)
    };
    assert!(ask(&mut still).unwrap().is_clean());
    assert!(memory::Controls::new(&mut still)
        .err()
        .is_some_and(|why| why.ends_with(memory::FOLLOW)));
}

/// **A launch that was not made is no launch that was seen** ([`Shown`]). Without the first launch
/// the words that the second goes by are the fill, and break their fact: that is told of the first
/// one, by the fact, and no output is looked at. Where the unit has no such fact both launches run,
/// and the outputs show it.
#[test]
fn a_launch_after_a_broken_word_says_nothing() {
    let why = || Shown::Fact("a word is out of its range".into());
    let mut u = Host {
        fact: Some(100.0),
        ..Host::new(Wrong::Nothing)
    };
    let before = u.bytes.clone();
    assert!(
        ask(&mut u).unwrap().is_clean(),
        "the right one runs to its end"
    );
    assert_eq!(left_out(&mut u), Ok(vec![why(), Shown::Result]));
    assert!(u.bytes == before);
    assert_eq!(
        left_out(&mut Host::new(Wrong::Nothing)),
        Ok(vec![Shown::Result; 2])
    );
    // A table's word that is another one may stand in the fact itself: the stop is not its launch's
    // doing. Here the weight.
    let mut controls = memory::Controls::new(&mut u).unwrap();
    let weight = |x: f32| [(0, WEIGHT, x.to_le_bytes().to_vec())];
    assert_eq!(
        controls.shows_words(&weight(1e9), &[]),
        Ok(Shown::Stopped("a word is out of its range".into()))
    );
    assert_eq!(controls.shows_words(&weight(4.0), &[]), Ok(Shown::Result));
    controls.end().unwrap();
    assert!(u.bytes == before);
}

/// One of the memory's questions, for its error alone.
type Ask<'a> = &'a dyn Fn(&mut Host) -> R<()>;

/// **A check that a broken word stops puts its state back**, whichever of its runs it was: what it
/// filled, the bad inputs in a page with it. The error says what stopped it, so that nobody takes
/// it for an answer.
#[test]
fn a_check_that_broke_off_puts_its_memory_back() {
    let broken = |fact| Host {
        fact: Some(fact),
        ..Host::new(Wrong::Nothing)
    };
    let nan = [
        (span(POOL, 4 * LIVE), 1e9_f32.to_le_bytes().to_vec()),
        (span(X, 4 * LIVE), f32::NAN.to_le_bytes().to_vec()),
    ];
    let checks: [(&str, Ask<'_>); 7] = [
        ("ask", &|u| ask(u).map(drop)),
        ("ask_near", &|u| ask_near(u, &[span(LAYER, 4)]).map(drop)),
        ("left_out", &|u| left_out(u).map(drop)),
        ("plants", &|u| plants(u).map(drop)),
        ("masked", &|u| masked(u).map(drop)),
        ("unchanged", &|u| {
            unchanged(
                u,
                &[vec![span(Y, 4)]],
                &[(span(TABLE, 4), vec![9; 4])],
                None,
            )
            .map(drop)
        }),
        ("after_bad_inputs", &|u| {
            after_bad_inputs(u, &[], &nan, &mut |_| Ok(())).map(drop)
        }),
    ];
    for (name, check) in checks {
        // The step's own words break the fact; and those after the bad inputs alone.
        for fact in if name == "after_bad_inputs" {
            [0.5, 100.0]
        } else {
            [0.5, 0.5]
        } {
            let mut u = broken(fact);
            let before = u.bytes.clone();
            let why = check(&mut u).expect_err(name);
            assert!(why.starts_with(OWN_WORDS), "{name}: {why}");
            assert!(u.bytes == before, "{name} left other bytes");
        }
    }
}

/// **A latent attention over pages**, a row of each of two requests: the first sees nine places and
/// the second eight, and each request's page has room for nine. What lies behind the second one's
/// window belongs to nobody.
struct Latent {
    bytes: Vec<u8>,
    /// Whether each row takes the first request's length, the longest.
    longest: bool,
    /// Whether the contract lets the kernel read each page whole.
    whole: bool,
}

/// The places that each request sees.
const SEEN: [u64; 2] = [9, 8];
/// The attention's heads, a head's numbers without position and with it, a latent's, a value's.
const HEADS: u64 = 2;
const NOPE: u64 = 4;
const ROPE: u64 = 2;
const WIDTH: u64 = 8;
const VALUE: u64 = 4;
/// The numbers of 32 bits of a row, of the weight, of a request's page and of a result, and where
/// each begins, one after the other.
const SIZES: [u64; 4] = [
    HEADS * (NOPE + ROPE),
    HEADS * (NOPE + VALUE) * WIDTH,
    SEEN[0] * (WIDTH + ROPE),
    HEADS * VALUE,
];
const FROM: [u64; 4] = [
    X,
    X + 8 * SIZES[0],
    X + 8 * SIZES[0] + 4 * SIZES[1],
    X + 8 * SIZES[0] + 4 * SIZES[1] + 8 * SIZES[2],
];

impl Latent {
    fn new(longest: bool) -> Latent {
        let numbers = (FROM[3] - X) / 4 + 2 * SIZES[3];
        let x = |i: u64| ((i * 53 % 97) as f32 - 48.0) / 64.0;
        Latent {
            bytes: (0..numbers).flat_map(|i| x(i).to_le_bytes()).collect(),
            longest,
            whole: false,
        }
    }

    /// `n` numbers of part `part` of request `item`, from number `from` on.
    fn read(&self, part: usize, item: u64, from: u64, n: u64) -> Vec<f64> {
        let at = to_usize(FROM[part] - X + 4 * (item * SIZES[part] + from));
        let one = |b: &[u8]| f64::from(f32::from_le_bytes(b.try_into().unwrap()));
        self.bytes[at..at + to_usize(4 * n)]
            .chunks_exact(4)
            .map(one)
            .collect()
    }

    /// The result of request `item` for one head: the values of its places by the shares that their
    /// scores give them.
    fn result(&self, item: u64, head: u64) -> Vec<f64> {
        let places = SEEN[if self.longest { 0 } else { to_usize(item) }];
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let query = self.read(0, item, head * (NOPE + ROPE), NOPE + ROPE);
        let made = |row: u64, latent: &[f64]| {
            dot(
                &self.read(1, 0, (head * (NOPE + VALUE) + row) * WIDTH, WIDTH),
                latent,
            )
        };
        // A page has its latents first and after them its keys with position.
        let latents: Vec<Vec<f64>> = (0..places)
            .map(|j| self.read(2, item, j * WIDTH, WIDTH))
            .collect();
        let score = |(j, latent): (u64, &Vec<f64>)| {
            let key: Vec<f64> = (0..NOPE).map(|r| made(r, latent)).collect();
            let with = self.read(2, item, SEEN[0] * WIDTH + j * ROPE, ROPE);
            (dot(&query[..to_usize(NOPE)], &key) + dot(&query[to_usize(NOPE)..], &with)).exp()
        };
        let shares: Vec<f64> = (0..).zip(&latents).map(score).collect();
        let all: f64 = shares.iter().sum();
        let value = |v: u64| {
            latents
                .iter()
                .zip(&shares)
                .map(|(c, s)| s * made(NOPE + v, c))
                .sum::<f64>()
                / all
        };
        (0..VALUE).map(value).collect()
    }

    /// The bytes that the two requests see: of latents and of keys.
    fn windows() -> Vec<Span> {
        let page = |item: u64| FROM[2] + 4 * item * SIZES[2];
        let of = |item: u64| {
            let n = SEEN[to_usize(item)];
            [
                span(page(item), 4 * n * WIDTH),
                span(page(item) + 4 * SEEN[0] * WIDTH, 4 * n * ROPE),
            ]
        };
        (0..2).flat_map(of).collect()
    }
}

impl Unit for Latent {
    fn name(&self) -> String {
        "a latent attention".into()
    }

    fn claims_each_byte(&self) -> bool {
        true
    }

    fn launches(&self) -> usize {
        1
    }

    fn held(&self) -> Vec<(Held, String, Span)> {
        let one =
            |kind, name: &str, at, numbers: u64| (kind, name.to_string(), span(at, 4 * numbers));
        vec![
            one(Held::Storage, "queries", FROM[0], 2 * SIZES[0]),
            one(Held::Still, "weight", FROM[1], SIZES[1]),
            one(Held::Pool, "pages", FROM[2], 2 * SIZES[2]),
            one(Held::Storage, "results", FROM[3], 2 * SIZES[3]),
        ]
    }

    fn inputs(&self) -> Vec<Span> {
        [
            vec![span(FROM[0], 8 * SIZES[0]), span(FROM[1], 4 * SIZES[1])],
            Latent::windows(),
        ]
        .concat()
    }

    fn outputs(&self) -> Vec<Span> {
        vec![span(FROM[3], 8 * SIZES[3])]
    }

    fn may_write(&self) -> Vec<Span> {
        self.outputs()
    }

    fn unnamed(&self) -> Vec<Span> {
        // The one place behind the second request's window: its latent, and its key.
        let page = FROM[2] + 4 * SIZES[2];
        let of = |from: u64, n: u64| span(page + 4 * (from + SEEN[1] * n), 4 * n);
        if self.whole {
            vec![of(0, WIDTH), of(SEEN[0] * WIDTH, ROPE)]
        } else {
            vec![]
        }
    }

    fn own_pages(&self) -> R<Vec<Span>> {
        Ok(vec![span(FROM[2], 8 * SIZES[2])])
    }

    fn uploaded(&self) -> Vec<Span> {
        vec![]
    }

    fn get_each(&mut self, x: &[Span], f: &mut dyn FnMut(Span, &[u8]) -> R<()>) -> R<()> {
        x.iter()
            .try_for_each(|s| f(*s, &self.bytes[to_usize(s.at - X)..][..to_usize(s.bytes)]))
    }

    fn put(&mut self, _: usize, at: u64, bytes: &[u8]) -> R<()> {
        self.bytes[to_usize(at - X)..][..bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    fn fill(&mut self, x: &[Span], byte: u8) -> R<()> {
        x.iter()
            .for_each(|s| self.bytes[to_usize(s.at - X)..][..to_usize(s.bytes)].fill(byte));
        Ok(())
    }

    fn fill_local(&mut self, _: u8) -> R<bool> {
        Ok(false)
    }

    fn run(&mut self, _: Option<Edit>) -> R<Ran> {
        for (item, head) in (0..2).flat_map(|item| (0..HEADS).map(move |head| (item, head))) {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "a number as the kernel stores it"
            )]
            let result: Vec<u8> = self
                .result(item, head)
                .iter()
                .flat_map(|x| (*x as f32).to_le_bytes())
                .collect();
            self.put(0, FROM[3] + 4 * (item * SIZES[3] + head * VALUE), &result)?;
        }
        Ok(Ran::Whole)
    }
}

/// **A kernel that reads one place behind a request's window is told here**, whatever stands there
/// and however little it weighs. The values check does not see it where that place is an ordinary
/// one: of 129 it moves a result by less than the rule allows. So too where the contract lets the
/// kernel read each page whole: the place is counted, and it must not matter.
#[test]
fn a_place_behind_a_requests_window_is_told_however_little_it_weighs() {
    for whole in [false, true] {
        let mut right = Latent {
            whole,
            ..Latent::new(false)
        };
        let before = right.bytes.clone();
        let a = ask(&mut right).unwrap();
        assert!(
            a.is_clean() && a.own_pages == 4 * (WIDTH + ROPE),
            "{whole}: {a:?}"
        );
        assert!(right.bytes == before);
        let a = ask(&mut Latent {
            whole,
            ..Latent::new(true)
        })
        .unwrap();
        assert_eq!(
            counts(&a).keys().collect::<Vec<_>>(),
            [&Fault::Follows],
            "{whole}: {a:?}"
        );
        let shorter = FROM[3] + 4 * SIZES[3];
        assert!(
            a.found
                .iter()
                .all(|f| f.range == "outputs" && f.at >= shorter),
            "the shorter request's alone: {a:?}"
        );
    }
}

/// Memory in pieces of 24 bytes, as [`Host`] cuts it. `blind`: the piece at this address is read as
/// it was at the start, whatever stands there now. `reads`: how many bytes were read for marks.
struct Plain {
    bytes: Vec<u8>,
    blind: Option<(u64, u64)>,
    reads: u64,
}

impl ByteAccess for Plain {
    fn marked(&mut self, x: &[Span]) -> R<Vec<(Span, u64)>> {
        let mut out = vec![];
        for s in x {
            for at in (s.at..s.end()).step_by(24) {
                let piece = span(at, 24.min(s.end() - at));
                self.reads += piece.bytes;
                let now = mark(&self.bytes[to_usize(at)..to_usize(piece.end())]);
                out.push((piece, self.blind.filter(|b| b.0 == at).map_or(now, |b| b.1)));
            }
        }
        Ok(out)
    }

    fn one(&mut self, at: Span) -> R<u8> {
        Ok(self.bytes[to_usize(at.at)])
    }

    fn set_one(&mut self, at: Span, x: u8) -> R<()> {
        self.bytes[to_usize(at.at)] = x;
        Ok(())
    }
}

/// **A write into the weights in the middle one of three steps is told after the last one**, at
/// whichever byte it is, and its piece is named; so is one into weights that a later step's plan
/// names first, from then on. Without such a write nothing is told, and all bytes stand as before:
/// the one changed by hand is put back. The pool is watched around each step by itself.
#[test]
fn a_write_into_the_weights_is_told_after_the_last_step() {
    let (first, more) = (
        [span(0, 100), span(130, 50)],
        [span(130, 50), span(200, 30)],
    );
    let new = || Plain {
        bytes: (0..240)
            .map(|x| u8::try_from(x * 7 % 251).unwrap())
            .collect(),
        blind: None,
        reads: 0,
    };
    let run = |write: Option<(usize, usize)>| {
        let mut m = new();
        let (mut weights, mut around) = (Marked::default(), vec![]);
        for step in 0..3 {
            weights
                .watch(&mut m, if step == 0 { &first } else { &more })
                .expect("watched");
            let mut pool = Marked::default();
            pool.watch(&mut m, &[span(100, 30)]).expect("watched");
            if let Some((_, at)) = write.filter(|w| w.0 == step) {
                m.bytes[at] ^= 0x10;
            }
            around.push(pool.changed(&mut m).expect("looked at"));
        }
        let odd = weights.changed(&mut m).expect("looked at");
        assert_eq!(
            weights.spans(),
            [span(0, 100), span(130, 50), span(200, 30)]
        );
        let mut whole = new().bytes;
        write.iter().for_each(|w| whole[w.1] ^= 0x10);
        assert!(m.bytes == whole, "the byte changed by hand is not put back");
        (odd, around)
    };
    assert_eq!(run(None), (vec![], vec![vec![]; 3]));
    for at in (0..100).chain(130..180).chain(200..230) {
        let (odd, around) = run(Some((1, at)));
        assert!(
            matches!(odd[..], [x] if (x.at..x.end()).contains(&u64::try_from(at).unwrap())),
            "{at}: {odd:?}"
        );
        assert_eq!(around, vec![vec![]; 3], "{at}: the pool did not change");
    }
    // The pool's own, in the step that did it and in no other.
    for (step, at) in [(0, 100), (1, 129), (2, 110)] {
        let (odd, around) = run(Some((step, at)));
        assert!(
            odd.is_empty()
                && around
                    .iter()
                    .enumerate()
                    .all(|(k, x)| x.len() == usize::from(k == step)),
            "{at}"
        );
    }
    // Weights are read once, however many steps name them.
    let mut m = new();
    let mut weights = Marked::default();
    (0..9).for_each(|_| weights.watch(&mut m, &first).expect("watched"));
    assert_eq!(m.reads, 150);
}

/// **A comparison that cannot see a change ends the run**: the byte changed by hand, in the last
/// piece, has to show. One with nothing to look at says nothing either.
#[test]
fn a_comparison_that_sees_nothing_is_no_answer() {
    let mut m = Plain {
        bytes: vec![3; 96],
        blind: None,
        reads: 0,
    };
    let mut weights = Marked::default();
    assert!(weights.changed(&mut m).is_err(), "nothing is watched");
    weights.watch(&mut m, &[span(0, 90)]).expect("watched");
    assert_eq!(weights.changed(&mut m), Ok(vec![]));
    m.blind = Some((72, mark(&[3; 18])));
    let why = weights.changed(&mut m).expect_err("a blind comparison");
    assert!(why.contains("was not seen"), "{why}");
    assert_eq!(m.bytes, vec![3; 96], "and the byte is put back");
}

/// A memory whose pieces have three blocks and a rest, each marked by several threads as a GPU's
/// are.
struct InBlocks(Vec<u8>);

const PIECE_OF_BLOCKS: usize = 3 * BLOCK + 5;

impl ByteAccess for InBlocks {
    fn marked(&mut self, x: &[Span]) -> R<Vec<(Span, u64)>> {
        let cut = |s: &Span| {
            let end = s.end();
            (s.at..end)
                .step_by(PIECE_OF_BLOCKS)
                .map(move |at| span(at, (PIECE_OF_BLOCKS as u64).min(end - at)))
        };
        let pieces: Vec<Span> = x.iter().flat_map(cut).collect();
        let read = |at: usize, to: &mut [u8]| {
            to.copy_from_slice(&self.0[at..at + to.len()]);
            Ok(())
        };
        let at: Vec<(usize, usize)> = pieces
            .iter()
            .map(|x| (to_usize(x.at), to_usize(x.bytes)))
            .collect();
        let marks = marks_in(&at, 3, &read)?;
        Ok(pieces.into_iter().zip(marks).collect())
    }

    fn one(&mut self, at: Span) -> R<u8> {
        Ok(self.0[to_usize(at.at)])
    }

    fn set_one(&mut self, at: Span, x: u8) -> R<()> {
        self.0[to_usize(at.at)] = x;
        Ok(())
    }
}

/// Bytes of which no two blocks are alike.
fn unlike(n: usize) -> Vec<u8> {
    (0..n as u64)
        .map(|x| (x.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as u8)
        .collect()
}

/// **However many threads mark the pieces, each gets the mark that it has as a whole**, at each
/// length around the edges of a block, wherever a piece begins, and also where it has no byte.
#[test]
fn marks_by_several_threads_are_the_marks_of_the_pieces() {
    let bytes = unlike(4 * BLOCK + 100);
    let read = |at: usize, to: &mut [u8]| {
        to.copy_from_slice(&bytes[at..at + to.len()]);
        Ok(())
    };
    let lengths = [
        0,
        1,
        7,
        64,
        BLOCK - 1,
        BLOCK,
        BLOCK + 1,
        2 * BLOCK,
        3 * BLOCK + 5,
    ];
    let pieces: Vec<(usize, usize)> = lengths
        .iter()
        .enumerate()
        .map(|(k, n)| (k * 11, *n))
        .collect();
    let whole: Vec<u64> = pieces
        .iter()
        .map(|(at, n)| mark(&bytes[*at..at + n]))
        .collect();
    for threads in [1, 2, 3, 16] {
        assert_eq!(
            marks_in(&pieces, threads, &read),
            Ok(whole.clone()),
            "{threads} threads"
        );
    }
    assert_eq!(marks_in(&[], 4, &read), Ok(vec![]));
    let some = |at: usize, to: &mut [u8]| {
        if at < 2 * BLOCK {
            read(at, to)
        } else {
            Err("no such byte".to_string())
        }
    };
    assert_eq!(
        marks_in(&[(0, 4 * BLOCK)], 2, &some),
        Err("no such byte".into()),
        "a block that cannot be read"
    );
}

/// **A change in a piece of several blocks is told by the piece that it is in**, and by no other:
/// of its first byte, of its last one, on both sides of a block's edge, and where two blocks change
/// places.
#[test]
fn a_change_in_any_block_of_a_piece_is_told_by_its_place() {
    let new = || InBlocks(unlike(3 * PIECE_OF_BLOCKS));
    let all = [span(0, 3 * PIECE_OF_BLOCKS as u64)];
    let odd = |change: &dyn Fn(&mut [u8])| {
        let (mut m, mut watched) = (new(), Marked::default());
        watched.watch(&mut m, &all).expect("watched");
        change(&mut m.0);
        watched
            .changed(&mut m)
            .expect("looked at")
            .iter()
            .map(|x| to_usize(x.at) / PIECE_OF_BLOCKS)
            .collect::<Vec<_>>()
    };
    assert_eq!(odd(&|_| ()), [0; 0]);
    for piece in 0..3 {
        let from = piece * PIECE_OF_BLOCKS;
        for at in [
            0,
            BLOCK - 1,
            BLOCK,
            3 * BLOCK - 1,
            3 * BLOCK,
            PIECE_OF_BLOCKS - 1,
        ] {
            assert_eq!(
                odd(&|x| x[from + at] ^= 1),
                [piece],
                "byte {at} of piece {piece}"
            );
        }
        for (a, b) in [(0, 1), (1, 2), (0, 2)] {
            let exchange = |x: &mut [u8]| {
                (0..BLOCK).for_each(|k| x.swap(from + a * BLOCK + k, from + b * BLOCK + k))
            };
            assert_eq!(
                odd(&exchange),
                [piece],
                "blocks {a} and {b} of piece {piece}"
            );
        }
    }
}

/// **Runs that differ at a byte say so, whichever of them it is**, at each place around the ends of
/// the blocks that are compared at once.
#[test]
fn a_byte_in_which_two_runs_differ_is_told_at_its_place() {
    let one = unlike(2 * 4_096 + 10);
    assert_eq!(memory::differ(&one, &[&one, &one]).count(), 0);
    let places = [0, 4_095, 4_096, 8_191, 8_192, one.len() - 1];
    for (n, k) in places.into_iter().enumerate() {
        let (mut a, mut b) = (one.clone(), one.clone());
        [&mut a, &mut b][n % 2][k] ^= 1;
        assert!(memory::differ(&one, &[&a, &b]).eq([k]), "byte {k}");
    }
    let (mut a, mut b) = (one.clone(), one.clone());
    (a[4_096], b[4_095], b[4_096]) = (!a[4_096], !b[4_095], !b[4_096]);
    assert!(memory::differ(&one, &[&a, &b]).eq([4_095, 4_096]));
}

/// **A comparison that passes bytes over is no answer**, whatever it found in the others: of the
/// bytes that hold a fill, and of an input.
#[test]
fn a_comparison_that_passes_bytes_over_ends_the_check() {
    for at in [OTHER, X] {
        let mut u = Host::new(Wrong::Nothing);
        u.passes_over = Some(at);
        let before = u.bytes.clone();
        let why = ask(&mut u).expect_err("some bytes were passed over");
        assert!(
            why.contains("compared other bytes than were asked for"),
            "{at:x}: {why}"
        );
        assert!(u.bytes == before, "its memory is put back");
    }
}

/// **A block of an input is held against what stood there before the first run, though that lies in
/// several pieces**: a byte changed on each side of their border is told at its place, and one that
/// was never read is an error.
#[test]
fn bytes_that_were_read_in_pieces_are_held_against_all_of_them() {
    let is = unlike(3 * 4_096 + 50);
    let border = 4_096 + 7;
    let mut before = vec![
        (span(1_000, border as u64), is[..border].to_vec()),
        (
            span(1_000 + border as u64, (is.len() - border) as u64),
            is[border..].to_vec(),
        ),
    ];
    let whole = span(1_000, is.len() as u64);
    assert_eq!(memory::other_than(&before, whole, &is), Ok(vec![]));
    for k in [0, 4_095, border - 1, border, 2 * 4_096, is.len() - 1] {
        let mut other = is.clone();
        other[k] ^= 1;
        assert_eq!(memory::other_than(&before, whole, &other), Ok(vec![k]));
        let (from, n) = (k.saturating_sub(9), 10.min(is.len() - k.saturating_sub(9)));
        assert_eq!(
            memory::other_than(
                &before,
                span(1_000 + from as u64, n as u64),
                &other[from..from + n]
            ),
            Ok(vec![k - from]),
            "a block inside, and one over the border"
        );
    }
    before[1].0.at += 1;
    let why =
        memory::other_than(&before, whole, &is).expect_err("a byte between them was not read");
    assert!(why.contains("was not read before the first run"), "{why}");
}

/// **An input filled with a number of any width is held against it to its last byte**: a kernel
/// that writes one byte of it is found, wherever the number begins there.
#[test]
fn a_byte_written_into_a_bad_input_is_found() {
    for (width, k) in [(1, 0), (2, 5), (4, 15), (8, 9), (16, 15)] {
        let bad: Vec<u8> = (1..=width).collect();
        let clean = after_bad_inputs(
            &mut Host::new(Wrong::Nothing),
            &[],
            &[(span(X, 4 * LIVE), bad.clone())],
            &mut |_| Ok(()),
        );
        assert_eq!(clean, Ok(vec![]), "{width} bytes");
        let mut u = Host::new(Wrong::Nothing);
        let mut runs = Spoilt::new(&mut u).unwrap();
        let found = runs
            .run_with(
                &[],
                &[(span(X, 4 * LIVE), bad)],
                Some((0, X + k)),
                &mut |_| Ok(()),
            )
            .unwrap();
        runs.end().unwrap();
        assert_eq!(found.len(), 1, "{width} bytes: {found:?}");
        assert_eq!((found[0].at, found[0].bytes), (X + k, 1));
    }
}
