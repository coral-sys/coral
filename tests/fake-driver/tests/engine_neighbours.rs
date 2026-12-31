//! **The neighbours' check (`graph_order/watched.rs`), on host memory**: a right unit is clean and
//! the moved pointer is seen, and a unit that lets one row's bytes into another row's result is
//! told, whatever it does with them. No GPU and no kernel is here; the check runs on a card through
//! the engine part.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test: it fails loudly"
)]

#[path = "graph_order/qualify/decide.rs"]
#[allow(
    dead_code,
    reason = "what an answer is worth is tested in qualify_decide"
)]
mod decide;
#[path = "graph_order/fills.rs"]
#[allow(
    dead_code,
    reason = "how a codec stores its numbers is tested in engine_fills.rs"
)]
mod fills;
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
#[path = "graph_order/watched.rs"]
mod watched;
mod engine {
    pub(crate) use super::{own, ranges};
}
mod qualify {
    pub(crate) use super::decide;
}

use coral_oracle::questions::{
    index_word_questions, PortSide, IndexWordUse, IndexWords, OTHERS_SCHEDULE,
};
use decide::{Answer, Found};
use fills::Stored;
use own::Ran;
use ranges::{joined, Span, Strip};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use watched::{
    ask, laid, Beside, Idle, Items, Piece, Place, Unit, FACT, MOVES, NOT_KNOWN, NO_ITEMS,
    OTHER_TABLE,
};

/// Rows 0 to 2 are one request's, 3 and 4 another's. After the last there is room for one row more.
const ROWS: usize = 5;
const REQUEST: [usize; ROWS] = [0, 0, 0, 1, 1];
/// A number a row in each: the rows, a whole number, a page of kept rows, the results. Then what
/// every row reads.
const X: u64 = 0x100;
const PICK: u64 = 0x200;
const KEPT: u64 = 0x300;
const Y: u64 = 0x400;
const SHARED: u64 = 0x500;
const END: usize = 0x600;

/// The rows' whole numbers, and the page words of [`Paged`].
const PICKED: IndexWords = IndexWords {
    of: PortSide::Input(1),
    kind: IndexWordUse::Cell,
    word: 0,
};
const PAGE: IndexWords = IndexWords {
    of: PortSide::Input(0),
    kind: IndexWordUse::Index,
    word: 0,
};

/// What the unit does with the row after its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Wrong {
    Nothing,
    /// Adds it.
    Adds,
    /// Adds it times 0: a NaN alone shows it.
    TimesZero,
    /// Takes the larger of it and the result: a NaN is passed over.
    Larger,
    /// Adds its whole number.
    Whole,
    /// The same kernel, where a fact ties each whole number to a word that no launch goes by, and
    /// nobody has shown that: so no other one is taken.
    WholeTied,
    /// Adds a kept row of the other request times 0.
    OtherRequest,
    /// Leaves its result out where it is no number.
    LeavesOut,
    /// Does nothing at all.
    Idle,
    /// Its third run ends in an error, and each byte that is put after it too, as on a GPU that has
    /// died.
    Dies,
    /// Goes by no pointer that could be moved, and takes no other whole numbers than the step's.
    NoPointer,
    /// The same, and the row's result is read as it was after the right run, whatever stands there:
    /// a comparison that is deaf for it.
    Deaf,
    /// Goes by no such pointer.
    ByWords,
    /// The same, and its whole numbers change no result here, as what a row draws by where every
    /// row takes its likeliest word.
    Unheard,
    /// That, and a comparison that is deaf for every result.
    UnheardAndDeaf,
    /// The same, but that row 1 hears that its whole number is not its own, and not which one it
    /// is: with another row's it is wrong in the same way in every run.
    HearsAnother,
    /// Takes no other whole numbers than the step's.
    FixedWords,
    /// Its moved pointer is a table's: through it changed whole numbers would lead out of its
    /// memory.
    MovedTable,
    /// Every row has the same whole number.
    Alike,
    /// The same, and it goes by no pointer that could be moved.
    AlikeByWords,
    /// It has no whole number and no index word, and no pointer that could be moved, as a sum over
    /// two GPUs.
    NoWords,
    /// Rows 3 and 4 go by one whole number. In every run one of them is watched, so nobody changes
    /// it beside another row.
    SharedWord,
    /// They read one row.
    SharedRow,
    /// Each row goes on from the one before it, so a later one reads what all before it do.
    GoesOn,
    /// With its pointer moved a word that it writes for itself breaks a fact, so the launch that
    /// gives the results is not made.
    MovedStops,
    /// Its pointer that is moved is of a launch that has no row in this step.
    MovedUnread,
    /// That, and a comparison that is deaf for every result.
    MovedUnreadAndDeaf,
    /// With its pointer moved row 1 is wrong in the same way in every run.
    MovedAlike,
    /// With its pointer moved the last row alone is wrong, in the same way in every run: it reads
    /// behind the step, and no other row's result hangs on what it reads.
    MovedBehind,
    /// It is two launches, and the first has no row in this step.
    TwoLaunches,
    /// The first of two launches has no row, and with the pointer of the second moved row 1 is
    /// wrong in the same way in every run.
    TwoLaunchesAlike,
    /// Its pointer that is moved is of a launch that has no row in this step, and each row adds the
    /// next one.
    MovedUnreadAdds,
    /// Adds each later row of its own request times 0, as a kernel does that multiplies a block of
    /// rows at once.
    OwnLaterTimesZero,
    /// Adds each later row of its own request: it lets its numbers in.
    OwnLater,
    /// Leaves its result out where a later row of its own request is no number.
    OwnLaterLeavesOut,
    /// Row 2, the last one of its request, adds row 3, the first one of the other, times 0. No
    /// other row reads another one.
    LastTakesTheOther,
    /// Row 0 adds row 2 times 0, which is not of its block where a block has two rows.
    BeyondItsBlock,
    /// It counts its runs in the number that every row reads, where it may not write.
    WritesElsewhere,
    /// In the input of the first row: a later run changes it, and puts it back.
    WritesAnInput,
    /// The next state of each row over the one that it read, where it may write.
    InPlace,
}

impl Wrong {
    /// Whose whole number row `i` goes by, and which row it reads.
    fn word_of(self, i: usize) -> usize {
        i - usize::from(self == Wrong::SharedWord && i == 4)
    }

    fn row_of(self, i: usize) -> usize {
        i - usize::from(self == Wrong::SharedRow && i == 4)
    }

    /// The whole number of row `i`.
    fn pick(self, i: usize) -> u32 {
        let alike = matches!(self, Wrong::Alike | Wrong::AlikeByWords);
        if alike {
            3
        } else {
            3 + 2 * u32::try_from(i).expect("small")
        }
    }
}

/// `y[i] = x[i] + pick[i] + shared + the kept rows of its request up to i`, and as an attention
/// does the later ones of the same request times 0.
struct Host {
    bytes: Vec<u8>,
    wrong: Wrong,
    /// The rows of a request are computed together.
    attention: bool,
    /// How often it ran, and the bytes after the last run.
    ran: usize,
    after: Vec<u8>,
    /// Whether it says what it may write, and how many bytes were put there.
    says: bool,
    put: usize,
    /// The launch whose pointer is moved.
    launch: usize,
}

fn span(at: u64) -> Span {
    Span {
        gpu: 0,
        at,
        bytes: 4,
    }
}

fn small(x: usize) -> u32 {
    u32::try_from(x).expect("small")
}

fn row(from: u64, i: usize) -> Span {
    span(from + 4 * i as u64)
}

fn places(s: Span) -> std::ops::Range<usize> {
    let [from, to] = [s.at, s.end()].map(|x| usize::try_from(x).expect("small"));
    from..to
}

impl Host {
    fn read_f32_at(&self, s: Span) -> f32 {
        f32::from_le_bytes(self.bytes[places(s)].try_into().expect("four"))
    }

    fn set(&mut self, s: Span, x: f32) {
        self.bytes[places(s)].copy_from_slice(&x.to_le_bytes());
    }
}

impl Unit for Host {
    fn put(&mut self, x: &[Piece]) -> Result<(), String> {
        if self.wrong == Wrong::Dies && self.ran > 2 {
            return Err("the bytes put back".into());
        }
        for (s, b) in x {
            self.bytes[places(*s)].copy_from_slice(b);
            self.put += b.len();
        }
        Ok(())
    }

    fn writes(&self) -> Option<Vec<Span>> {
        let over = (0..ROWS)
            .filter(|_| self.wrong == Wrong::InPlace)
            .map(|i| row(X, i));
        self.says
            .then(|| joined((0..ROWS).map(|i| row(Y, i)).chain(over).collect()))
    }

    fn get(&mut self, x: &[Span]) -> Result<Vec<Piece>, String> {
        let deaf = matches!(
            self.wrong,
            Wrong::Deaf | Wrong::UnheardAndDeaf | Wrong::MovedUnreadAndDeaf
        );
        let bytes = if deaf && self.ran > 0 {
            &self.after
        } else {
            &self.bytes
        };
        Ok(x.iter().map(|s| (*s, bytes[places(*s)].to_vec())).collect())
    }

    fn run(&mut self, moved: bool) -> Result<Ran, String> {
        if self.wrong == Wrong::Idle {
            return Ok(Ran::Whole);
        }
        if self.wrong == Wrong::Dies && self.ran == 2 {
            self.ran += 1;
            return Err("the run itself".into());
        }
        if moved && self.wrong == Wrong::MovedStops {
            return Ok(Ran::Stopped("a word is out of its range".into()));
        }
        let changed =
            (0..ROWS).any(|i| self.read_f32_at(row(PICK, i)).to_bits() != self.wrong.pick(i));
        assert!(
            !(moved && changed && self.wrong == Wrong::MovedTable),
            "a word that breaks a fact was launched"
        );
        let (first, second) = (self.launch == 0, self.launch == 1);
        let alike = moved
            && (self.wrong == Wrong::MovedAlike || second && self.wrong == Wrong::TwoLaunchesAlike);
        let unread = match self.wrong {
            Wrong::MovedUnread | Wrong::MovedUnreadAndDeaf | Wrong::MovedUnreadAdds => true,
            Wrong::MovedAlike | Wrong::TwoLaunchesAlike | Wrong::MovedBehind => true,
            Wrong::TwoLaunches => first,
            _ => false,
        };
        let behind = moved && self.wrong == Wrong::MovedBehind;
        let moved = moved && !unread;
        for (i, request) in REQUEST.into_iter().enumerate() {
            let whole = |h: &Host, i: usize| {
                let word = h.read_f32_at(row(PICK, self.wrong.word_of(i))).to_bits();
                match self.wrong {
                    Wrong::Unheard | Wrong::UnheardAndDeaf => 0.0,
                    Wrong::HearsAnother => {
                        f32::from(u8::from(i == 1 && word != self.wrong.pick(i)))
                    }
                    _ => word as f32,
                }
            };
            let mut y = self.read_f32_at(row(X, self.wrong.row_of(i) + usize::from(moved)))
                + whole(self, i)
                + self.read_f32_at(span(SHARED));
            if self.attention {
                for j in (0..ROWS).filter(|j| REQUEST[*j] == request) {
                    y += self.read_f32_at(row(KEPT, j)) * f32::from(u8::from(j <= i));
                }
            }
            y += f32::from(u8::from(alike && i == 1 || behind && i + 1 == ROWS));
            let next = self.read_f32_at(row(X, (i + 1) % ROWS));
            let own_later: f32 = (i + 1..ROWS)
                .filter(|j| REQUEST[*j] == request)
                .map(|j| self.read_f32_at(row(X, j)))
                .sum();
            match self.wrong {
                Wrong::Adds | Wrong::MovedUnreadAdds => y += next,
                Wrong::TimesZero => y += 0.0 * next,
                Wrong::Larger => y = y.max(next),
                Wrong::Whole | Wrong::WholeTied => y += whole(self, (i + 1) % ROWS),
                Wrong::OtherRequest => y += 0.0 * self.read_f32_at(row(KEPT, (i + 3) % ROWS)),
                Wrong::LeavesOut if next.is_nan() => continue,
                Wrong::OwnLaterTimesZero => y += 0.0 * own_later,
                Wrong::OwnLater => y += own_later,
                Wrong::OwnLaterLeavesOut if own_later.is_nan() => continue,
                Wrong::LastTakesTheOther if i == 2 => y += 0.0 * next,
                Wrong::BeyondItsBlock if i == 0 => y += 0.0 * self.read_f32_at(row(X, 2)),
                _ => {}
            }
            self.set(row(Y, i), y);
        }
        for (wrong, at) in [
            (Wrong::WritesElsewhere, span(SHARED)),
            (Wrong::WritesAnInput, row(X, 0)),
        ] {
            if self.wrong == wrong {
                self.set(at, self.read_f32_at(at) + 1.0);
            }
        }
        if self.wrong == Wrong::InPlace {
            for x in (0..ROWS).map(|i| row(X, i)) {
                self.set(x, 2.0 * self.read_f32_at(x));
            }
        }
        self.ran += 1;
        self.after.clone_from(&self.bytes);
        Ok(Ran::Whole)
    }

    fn moves(&self) -> bool {
        !matches!(
            self.wrong,
            Wrong::NoPointer
                | Wrong::Deaf
                | Wrong::ByWords
                | Wrong::AlikeByWords
                | Wrong::NoWords
                | Wrong::Unheard
                | Wrong::UnheardAndDeaf
                | Wrong::HearsAnother
        )
    }

    fn launches(&self) -> Vec<usize> {
        let two = matches!(self.wrong, Wrong::TwoLaunches | Wrong::TwoLaunchesAlike);
        (0..usize::from(self.moves()) + usize::from(two)).collect()
    }

    fn plant_in(&mut self, launch: usize) {
        self.launch = launch;
    }

    fn takes(&self, words: &[Piece], moved: bool) -> Result<Result<(), &'static str>, String> {
        assert!(!words.is_empty());
        let refuses = matches!(
            self.wrong,
            Wrong::FixedWords | Wrong::WholeTied | Wrong::NoPointer | Wrong::Deaf
        );
        Ok((!(refuses || moved && self.wrong == Wrong::MovedTable))
            .then_some(())
            .ok_or(FACT))
    }

    fn keeps(&self, _: &[Piece], _: &[bool]) -> Result<(), &'static str> {
        Ok(())
    }
}

/// How the rows of a request hang together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rows {
    Apart,
    Attention,
    /// Each goes on from the one before it in its request.
    Chains,
    /// The same, and they are multiplied a block at a time: a request is one block, or it is taken
    /// in blocks of two rows.
    Blocks,
    BlocksOfTwo,
    /// The same as [`Rows::Blocks`], and each row stores a state.
    States,
    /// One request in one block, with every row of the step.
    OneBlock,
}

impl Rows {
    fn of(attention: bool) -> Rows {
        if attention {
            Rows::Attention
        } else {
            Rows::Apart
        }
    }

    /// Whether row `i` goes on from the one before it.
    fn goes_on(self, i: usize) -> bool {
        match self {
            Rows::Apart | Rows::Attention => false,
            Rows::OneBlock => i > 0,
            _ => i > 0 && REQUEST[i] == REQUEST[i - 1],
        }
    }

    /// Of each row the first one that can no more spoil it.
    fn until(self) -> Vec<usize> {
        match self {
            Rows::Apart | Rows::Attention | Rows::Chains => vec![],
            Rows::Blocks => vec![3, 3, 3, 5, 5],
            Rows::BlocksOfTwo => vec![2, 2, 3, 5, 5],
            Rows::States => (1..=ROWS).collect(),
            Rows::OneBlock => vec![ROWS; ROWS],
        }
    }
}

/// The unit asked, and whether every byte is again what it was. It is asked twice: every run puts
/// back all that it read, or what the run before may have changed, which is the same answer from
/// fewer bytes.
fn answer(wrong: Wrong, attention: bool) -> Found {
    answer_of(wrong, Rows::of(attention))
}

/// The same with rows that hang together so.
fn answer_of(wrong: Wrong, rows: Rows) -> Found {
    let [(all, much), (since, less)] = [false, true].map(|says| answer_by(wrong, rows, says));
    assert_eq!(all, since, "{wrong:?}: what is put back in each run");
    let astray = matches!(wrong, Wrong::WritesElsewhere | Wrong::WritesAnInput);
    assert!(
        less < much || astray,
        "{wrong:?}: {less} bytes in place of {much}"
    );
    all
}

/// Its answer, and how many bytes were written for it.
fn answer_by(wrong: Wrong, rows: Rows, says: bool) -> (Found, usize) {
    let attention = rows == Rows::Attention;
    let mut h = Host {
        bytes: vec![0; END],
        wrong,
        attention,
        ran: 0,
        after: vec![],
        says,
        put: 0,
        launch: 0,
    };
    for i in 0..=ROWS {
        h.set(row(X, i), 1.5 + i as f32);
        h.set(row(PICK, i), f32::from_bits(wrong.pick(i)));
        h.set(row(KEPT, i), 0.25 * i as f32);
    }
    h.set(span(SHARED), 8.0);
    // What stands there after a step: the right results.
    h.wrong = if matches!(wrong, Wrong::SharedWord | Wrong::SharedRow) {
        wrong
    } else {
        Wrong::Nothing
    };
    assert_eq!(h.run(false), Ok(Ran::Whole));
    (h.wrong, h.ran) = (wrong, 0);
    let was = h.bytes.clone();
    let kept = |i: usize| {
        (0..=i)
            .filter(move |j| attention && REQUEST[*j] == REQUEST[i])
            .map(|j| row(KEPT, j))
    };
    let words = |i: usize| (wrong != Wrong::NoWords).then(|| row(PICK, wrong.word_of(i)));
    let reads: Vec<Vec<Span>> = (0..ROWS)
        .map(|i| {
            kept(i)
                .chain([row(X, wrong.row_of(i))])
                .chain(words(i))
                .collect()
        })
        .collect();
    let numbers = (0..ROWS)
        .flat_map(|i| kept(i).chain([row(X, wrong.row_of(i))]))
        .collect();
    let items = Items {
        gives: (0..ROWS)
            .map(|i| vec![(row(Y, i), Some(Stored::F32))])
            .collect(),
        request: attention.then(|| REQUEST.to_vec()),
        on: (0..ROWS)
            .map(|i| rows.goes_on(i) || i > 0 && wrong == Wrong::GoesOn)
            .collect(),
        until: rows.until(),
        numbers: BTreeMap::from([(Stored::F32, joined(numbers))]),
        words: (0..ROWS)
            .map(|i| {
                if wrong == Wrong::NoWords {
                    vec![]
                } else {
                    vec![(row(PICK, wrong.word_of(i)), (PICKED, 0))]
                }
            })
            .collect(),
        of_all: vec![span(SHARED)],
        left: BTreeMap::new(),
        placing: vec![],
        reads: reads
            .iter()
            .map(|r| in_strips(r, r.first().map_or(1, |x| x.bytes)))
            .collect(),
        ..Items::default()
    };
    let read = joined(reads.concat().into_iter().chain([span(SHARED)]).collect());
    let free = joined((0..ROWS).map(|i| row(Y, i)).collect());
    let said = ask(&mut h, &items, &read, &[], &free).expect("the check runs");
    assert!(h.bytes == was, "{wrong:?}: every byte is put back");
    let Answer::Asked(found) = said else {
        panic!("{wrong:?}: {said:?}")
    };
    assert!(found.compared > 0, "{wrong:?}");
    (found, h.put)
}

/// **A unit that writes where it may not is asked again from all of the step's bytes**: what it
/// left there would be told as a neighbour's fault, or hide one. It is the memory check that
/// refuses it.
#[test]
fn a_unit_that_writes_elsewhere_is_asked_from_all_bytes() {
    for (wrong, attention) in [Wrong::WritesElsewhere, Wrong::WritesAnInput]
        .into_iter()
        .flat_map(|w| [(w, false), (w, true)])
    {
        let found = answer(wrong, attention);
        assert_eq!(
            (&found.faults, &found.missed),
            (&vec![], &vec![]),
            "{wrong:?}, attention {attention}: {found:?}"
        );
        let rows = Rows::of(attention);
        assert!(
            answer_by(wrong, rows, true).1 > answer_by(Wrong::Nothing, rows, true).1,
            "{wrong:?}"
        );
    }
}

/// **A unit that writes over what it reads, as one that keeps a state in place, has it back before
/// each run**: else a run goes by the state that the run before left, which is no neighbour's.
#[test]
fn a_unit_that_writes_over_its_inputs_begins_each_run_from_the_steps() {
    for attention in [false, true] {
        let (found, right) = (
            answer(Wrong::InPlace, attention),
            answer(Wrong::Nothing, attention),
        );
        assert_eq!(found, right, "attention {attention}");
        assert_eq!(
            (&found.faults, &found.missed),
            (&vec![], &vec![]),
            "attention {attention}: {found:?}"
        );
    }
}

/// A unit whose rows go by lengths, with what the check offered in the place of each.
struct Offers {
    host: Host,
    offered: std::cell::RefCell<BTreeMap<u64, u32>>,
    /// The rows' whole numbers in the step, where a fact lets no two rows go by one.
    apart: Option<[u32; ROWS]>,
}

impl Unit for Offers {
    fn put(&mut self, x: &[Piece]) -> Result<(), String> {
        self.host.put(x)
    }
    fn get(&mut self, x: &[Span]) -> Result<Vec<Piece>, String> {
        self.host.get(x)
    }
    fn run(&mut self, moved: bool) -> Result<Ran, String> {
        self.host.run(moved)
    }
    fn moves(&self) -> bool {
        self.host.moves()
    }
    fn takes(&self, words: &[Piece], _: bool) -> Result<Result<(), &'static str>, String> {
        let number = |b: &[u8]| u32::from_le_bytes(b.try_into().expect("four"));
        if let Some(of_step) = self.apart {
            let now = |i: usize| {
                words
                    .iter()
                    .find(|x| x.0 == row(PICK, i))
                    .map_or(of_step[i], |x| number(&x.1))
            };
            if (0..ROWS).map(now).collect::<BTreeSet<u32>>().len() < ROWS {
                return Ok(Err(FACT));
            }
        }
        self.offered
            .borrow_mut()
            .extend(words.iter().map(|(x, b)| (x.at, number(b))));
        Ok(Ok(()))
    }
    fn keeps(&self, _: &[Piece], _: &[bool]) -> Result<(), &'static str> {
        Ok(())
    }
}

/// What the check offered in the place of each of `lengths`, the rows' whole numbers; with `apart`
/// a fact lets no two rows have one. The unit is right, and nothing stays open.
fn offered_to(lengths: [u32; ROWS], apart: bool) -> BTreeMap<u32, u32> {
    let (bytes, wrong) = (vec![0; END], Wrong::Nothing);
    let mut host = Host {
        bytes,
        wrong,
        attention: false,
        ran: 0,
        after: vec![],
        says: false,
        put: 0,
        launch: 0,
    };
    for (i, length) in lengths.into_iter().enumerate() {
        host.set(row(X, i), 1.5 + i as f32);
        host.set(row(PICK, i), f32::from_bits(length));
    }
    let of = |i: usize| [row(X, i), row(PICK, i)].map(Strip::from).to_vec();
    let items = Items {
        gives: (0..ROWS)
            .map(|i| vec![(row(Y, i), Some(Stored::F32))])
            .collect(),
        on: vec![false; ROWS],
        numbers: BTreeMap::from([(Stored::F32, joined((0..ROWS).map(|i| row(X, i)).collect()))]),
        words: (0..ROWS)
            .map(|i| vec![(row(PICK, i), (PICKED, 0))])
            .collect(),
        of_all: vec![span(SHARED)],
        reads: (0..ROWS).map(of).collect(),
        ..Items::default()
    };
    assert_eq!(host.run(false), Ok(Ran::Whole));
    let read = joined(
        all_pieces(&items)
            .into_iter()
            .chain([span(SHARED)])
            .collect(),
    );
    let free = joined((0..ROWS).map(|i| row(Y, i)).collect());
    let mut u = Offers {
        host,
        offered: BTreeMap::new().into(),
        apart: apart.then_some(lengths),
    };
    let said = ask(&mut u, &items, &read, &[], &free).expect("the check runs");
    let Answer::Asked(found) = said else {
        panic!("{said:?}")
    };
    assert!(
        found.faults.is_empty() && found.open.is_empty(),
        "{found:?}"
    );
    let offered = u.offered.into_inner();
    lengths
        .iter()
        .enumerate()
        .map(|(i, l)| (*l, offered[&row(PICK, i).at]))
        .collect::<BTreeMap<_, _>>()
}

/// **A length becomes the next larger one of the step, as a number, and the longest the next
/// smaller.** By the bytes, the lowest first, 131,072 would be the shortest, and the request that
/// has the whole row of the table would be given the length of the shortest: that breaks a fact at
/// the entry, and nobody would ask whether a neighbour's length reaches a result.
#[test]
fn the_longest_length_becomes_the_next_smaller_one() {
    let becomes = |lengths| offered_to(lengths, false);
    let beside_131_064 = becomes([1, 343, 131_064, 131_072, 24]);
    assert_eq!(
        beside_131_064,
        BTreeMap::from([
            (1, 24),
            (24, 343),
            (343, 131_064),
            (131_064, 131_072),
            (131_072, 131_064)
        ])
    );
    let beside_small_ones = becomes([131_072, 1, 24, 13, 343]);
    assert_eq!(
        beside_small_ones,
        BTreeMap::from([(1, 13), (13, 24), (24, 343), (343, 131_072), (131_072, 343)])
    );
}

/// What the check says of an attention with several rows of one request.
fn own_rows(attention: bool) -> Vec<String> {
    let line = "whether a row of a request takes what only others of it do: this check asks of other requests, the values check of a later row's key";
    attention.then(|| line.to_string()).into_iter().collect()
}

/// **The error that is told is the one that came first**: on a GPU that has died the unit's bytes
/// cannot be put back either, and that says nothing of what killed it.
#[test]
#[should_panic(expected = "the run itself")]
fn the_first_error_is_told_and_not_that_of_the_way_back() {
    answer(Wrong::Dies, false);
}

/// **Junk after a launch that was not made is no fault that was seen**: the moved pointer stays
/// open, and what stands for it is a result that is laid by hand.
#[test]
fn a_moved_pointer_that_stops_the_unit_is_not_caught() {
    let found = answer(Wrong::MovedStops, false);
    assert_eq!((found.faults, found.missed), (vec![], vec![]));
    assert_eq!(found.caught, [coral_oracle::questions::LAID_RESULT]);
    let open = "a pointer to the rows moved by one row, in launch 0: a launch was not made with it: a word is out of its range";
    assert_eq!(found.open, [open]);
}

/// Clean, with the later rows of a request at weight 0 too, and the planted fault is caught: that
/// of the kernel's own pointer, and no result laid by hand, which is for a unit that has none.
#[test]
fn a_right_unit_is_clean_and_its_moved_pointer_is_seen() {
    for attention in [false, true] {
        let found = answer(Wrong::Nothing, attention);
        assert_eq!(
            (found.faults, found.missed, found.open),
            (vec![], vec![], own_rows(attention)),
            "attention {attention}"
        );
        assert_eq!(
            found.caught,
            ["a pointer to the rows moved by one row, in launch 0"],
            "attention {attention}"
        );
    }
}

/// Where no pointer can be moved, the next row's whole numbers show whether the check can see.
#[test]
fn a_unit_without_a_pointer_gets_the_next_rows_words() {
    for attention in [false, true] {
        let found = answer(Wrong::ByWords, attention);
        assert_eq!(
            (found.faults, found.missed, found.open),
            (vec![], vec![], own_rows(attention)),
            "attention {attention}"
        );
        assert_eq!(
            found.caught,
            ["each row with the next one's whole numbers"],
            "attention {attention}"
        );
    }
}

/// **Each launch that reads the rows has its own planted fault, by its own name**: where a contract
/// gives the rows of a step to two launches and one has none, the fault in that one is idle, and
/// the other one's is caught or missed whatever became of the first. A unit that takes another row
/// is told as faulty where its planted fault changes nothing.
#[test]
fn each_launch_has_its_own_planted_fault() {
    let of = |launch: usize| format!("a pointer to the rows moved by one row, in launch {launch}");
    for attention in [false, true] {
        let two = answer(Wrong::TwoLaunches, attention);
        assert_eq!(
            (&two.faults, &two.missed),
            (&vec![], &vec![]),
            "attention {attention}: {two:?}"
        );
        assert_eq!(two.idle, [of(0)], "attention {attention}");
        assert_eq!(
            two.caught,
            [coral_oracle::questions::LAID_RESULT.to_string(), of(1)],
            "attention {attention}"
        );
        let alike = answer(Wrong::TwoLaunchesAlike, attention);
        assert_eq!(
            (alike.idle, alike.missed),
            (vec![of(0)], vec![of(1)]),
            "attention {attention}"
        );
        let adds = answer(Wrong::MovedUnreadAdds, attention);
        assert!(!adds.faults.is_empty(), "attention {attention}: {adds:?}");
    }
}

/// **Where the planted fault changes no result, it is idle and not missed**: the next row's words
/// that nobody hears, and a pointer moved in a launch that has no row in this step. Every row has
/// its right result with it, and a result laid by hand shows that the comparison sees. Another run
/// of the contract has to catch it. Planted: a comparison that sees nothing, and a unit of which
/// one row is wrong with the fault, in the same way in every run. Both stay missed.
#[test]
fn a_fault_that_changes_nothing_is_idle_where_the_comparison_sees() {
    let (words, pointer) = (
        "each row with the next one's whole numbers",
        "a pointer to the rows moved by one row, in launch 0",
    );
    for (fault, unheard, and_deaf, alike) in [
        (
            words,
            Wrong::Unheard,
            Wrong::UnheardAndDeaf,
            Wrong::HearsAnother,
        ),
        (
            pointer,
            Wrong::MovedUnread,
            Wrong::MovedUnreadAndDeaf,
            Wrong::MovedAlike,
        ),
    ] {
        for attention in [false, true] {
            let idle = answer(unheard, attention);
            assert_eq!(
                (&idle.faults, &idle.missed, &idle.open),
                (&vec![], &vec![], &own_rows(attention)),
                "{fault}, attention {attention}"
            );
            assert_eq!(idle.idle, [fault], "attention {attention}");
            assert!(
                matches!(&idle.caught[..], [x] if x.ends_with("laid over it by hand")),
                "{:?}",
                idle.caught
            );
            let deaf = answer(and_deaf, attention);
            assert!(
                deaf.idle.is_empty() && deaf.caught.is_empty(),
                "{fault}, attention {attention}: {deaf:?}"
            );
            assert!(
                deaf.missed.iter().any(|x| x == fault),
                "{fault}, attention {attention}: {deaf:?}"
            );
            let wrong = answer(alike, attention);
            assert!(
                wrong.idle.is_empty() && wrong.caught.is_empty(),
                "{fault}, attention {attention}: {wrong:?}"
            );
            assert_eq!(wrong.missed, [fault], "attention {attention}");
        }
    }
}

/// **A row that reads behind the step with the planted fault says nothing of it**: wrong in the
/// same way in every run it leaves the fault idle, for another run to catch, where the same of any
/// other row is a miss (the test above). SEEN on a card: one request of two rows whose text has two
/// tokens. Its first row looks at one key and has that key's value whatever its query is; its
/// second one reads a query that no row of the step has.
#[test]
fn a_row_that_reads_behind_the_step_says_nothing_of_the_fault() {
    let fault = "a pointer to the rows moved by one row, in launch 0";
    for attention in [false, true] {
        let found = answer(Wrong::MovedBehind, attention);
        assert_eq!(
            (&found.faults, &found.missed),
            (&vec![], &vec![]),
            "attention {attention}: {found:?}"
        );
        assert_eq!(found.idle, [fault], "attention {attention}");
        assert_eq!(
            found.caught,
            [coral_oracle::questions::LAID_RESULT],
            "attention {attention}"
        );
    }
}

/// Whatever a unit does with a neighbour's bytes, it is told; and so is one that leaves a result
/// out.
#[test]
fn a_unit_that_lets_a_neighbour_in_is_told() {
    let all = [
        Wrong::Adds,
        Wrong::TimesZero,
        Wrong::Larger,
        Wrong::Whole,
        Wrong::LeavesOut,
        Wrong::Idle,
    ];
    for (wrong, attention) in all
        .into_iter()
        .flat_map(|w| [(w, false), (w, true)])
        .chain([(Wrong::OtherRequest, true)])
    {
        assert!(
            !answer(wrong, attention).faults.is_empty(),
            "{wrong:?}, attention {attention}"
        );
    }
}

/// **A kernel that multiplies the rows of one request a block at a time is right**: beside a later
/// row of its block that is no number a row's result is none, and beside other finite ones it keeps
/// its bits. Planted, each told by its own line: a later row's finite number; another request's
/// number that is not finite, let in by one row alone; a later row of its request that is not of
/// its block; a result that is left out. And the right kernel is told where nothing says that it
/// goes by blocks, as of a convolution, and where its rows store states.
#[test]
fn rows_of_a_block_may_spoil_an_earlier_one_of_it() {
    let right = answer_of(Wrong::OwnLaterTimesZero, Rows::Blocks);
    assert_eq!(
        (&right.faults, &right.missed),
        (&vec![], &vec![]),
        "{right:?}"
    );
    assert_eq!(
        right.caught,
        ["a pointer to the rows moved by one row, in launch 0"]
    );
    // It is asked no less than one that keeps every bit.
    let strict = answer_of(Wrong::Nothing, Rows::Chains);
    assert_eq!(
        (&right.open, &right.asked, right.compared),
        (&strict.open, &strict.asked, strict.compared)
    );
    assert_eq!(
        (&strict.faults, &strict.missed),
        (&vec![], &vec![]),
        "{strict:?}"
    );
    let told = |wrong, rows, item: &str, finite: bool| {
        let faults = answer_of(wrong, rows).faults;
        assert!(!faults.is_empty(), "{wrong:?}, {rows:?}");
        assert!(
            faults.iter().all(|x| x.starts_with(item)),
            "{wrong:?}, {rows:?}: {faults:?}"
        );
        assert_eq!(
            faults.iter().any(|x| x.contains("there Other")),
            finite,
            "{wrong:?}, {rows:?}: {faults:?}"
        );
    };
    told(Wrong::OwnLater, Rows::Blocks, "item ", true);
    told(Wrong::LastTakesTheOther, Rows::Blocks, "item 2 ", false);
    told(Wrong::BeyondItsBlock, Rows::BlocksOfTwo, "item 0 ", false);
    assert_eq!(
        answer_of(Wrong::BeyondItsBlock, Rows::Blocks).faults,
        [""; 0],
        "of its block here"
    );
    for wrong in [
        Wrong::OwnLaterLeavesOut,
        Wrong::Adds,
        Wrong::TimesZero,
        Wrong::Larger,
        Wrong::Idle,
    ] {
        assert!(
            !answer_of(wrong, Rows::Blocks).faults.is_empty(),
            "{wrong:?}"
        );
    }
    told(Wrong::OwnLaterTimesZero, Rows::Chains, "item ", false);
    told(Wrong::OwnLaterTimesZero, Rows::States, "item ", false);
}

/// **A step of one request in one block**: no run watches a whole request beside another one. The
/// right kernel is clean, and its moved pointer is seen by finite numbers, since beside others that
/// are none a right row is another one too.
#[test]
fn one_request_in_one_block_is_asked() {
    let right = answer_of(Wrong::OwnLaterTimesZero, Rows::OneBlock);
    assert_eq!(
        (&right.faults, &right.missed),
        (&vec![], &vec![]),
        "{right:?}"
    );
    assert_eq!(
        right.caught,
        ["a pointer to the rows moved by one row, in launch 0"]
    );
    assert!(answer_of(Wrong::Adds, Rows::OneBlock)
        .faults
        .iter()
        .any(|x| x.contains("there Other")));
}

/// A unit with no pointer to move, or with words that break its facts when they are changed, is
/// right for all that is known, and the question stays open by its name.
#[test]
fn what_could_not_be_asked_stays_open() {
    for (wrong, name) in [
        (Wrong::NoPointer, "a pointer to the rows moved by one row: "),
        (
            Wrong::FixedWords,
            "whole numbers of input 1, cell 0, entries 0 to 0: a changed one breaks a fact",
        ),
    ] {
        let found = answer(wrong, false);
        assert!(
            found.faults.is_empty() && found.open.iter().any(|x| x.starts_with(name)),
            "{wrong:?}: {found:?}"
        );
        let by_hand =
            "a row's result with that of a row whose inputs were changed, laid over it by hand";
        assert_eq!(
            found.caught == [by_hand],
            wrong == Wrong::NoPointer,
            "{wrong:?}: {found:?}"
        );
        assert_eq!(found.missed, [""; 0], "{wrong:?}");
    }
}

/// **A kernel that goes by the next request's count is told once another count may stand there**,
/// and until then nobody says that it is right: the question stays open. Which facts let one in is
/// asked of a step's own tables in engine_items.rs.
#[test]
fn a_kernel_that_takes_the_next_requests_count_is_told_or_open() {
    let count = "whole numbers of input 1, cell 0, entries 0 to 0";
    let (told, tied) = (answer(Wrong::Whole, false), answer(Wrong::WholeTied, false));
    assert!(
        !told.faults.is_empty() && !told.open.iter().any(|x| x.starts_with(count)),
        "{told:?}"
    );
    assert!(
        tied.faults.is_empty() && tied.open.iter().any(|x| x.starts_with(count)),
        "{tied:?}"
    );
    // A right one is clean, and its count is asked.
    let right = answer(Wrong::Nothing, false);
    assert!(
        right.faults.is_empty() && !right.open.iter().any(|x| x.starts_with(count)),
        "{right:?}"
    );
}

/// A unit whose rows have no words at all is told so, in words of its own, and the comparison is
/// shown to see by a result laid by hand.
#[test]
fn a_unit_without_words_is_shown_a_laid_result() {
    for attention in [false, true] {
        let found = answer(Wrong::NoWords, attention);
        assert_eq!(
            (&found.faults, &found.missed),
            (&vec![], &vec![]),
            "attention {attention}"
        );
        let (last, others) = found.open.split_last().expect("a question");
        assert!(last.ends_with(", and a row has no words"), "{last}");
        assert_eq!(others, own_rows(attention));
        assert!(
            matches!(&found.caught[..], [x] if x.ends_with("laid over it by hand")),
            "{:?}",
            found.caught
        );
    }
}

/// **Where nothing can be planted in a launch, a result laid by hand shows whether the comparison
/// sees**: one that does not look at the row that it holds is told as missed, by the row.
#[test]
fn a_deaf_comparison_is_told_by_a_laid_result() {
    for attention in [false, true] {
        let found = answer(Wrong::Deaf, attention);
        assert!(
            found.caught.is_empty() && found.faults.is_empty(),
            "attention {attention}: {found:?}"
        );
        assert!(
            matches!(&found.missed[..], [x] if x.contains("laid over it by hand: item ")),
            "{found:?}"
        );
    }
}

/// Planted: a moved table's pointer finds the changed words at other rows. Where they would break a
/// fact there they are not launched, and the rows' own numbers show the fault.
#[test]
fn changed_words_are_not_launched_through_a_moved_table_that_they_break() {
    for attention in [false, true] {
        let found = answer(Wrong::MovedTable, attention);
        assert_eq!(
            (found.faults, found.missed, found.open),
            (vec![], vec![], own_rows(attention)),
            "attention {attention}"
        );
        assert_eq!(
            found.caught,
            ["a pointer to the rows moved by one row, in launch 0"],
            "attention {attention}"
        );
    }
}

/// A moved pointer reads the words that a run changed, also one that lies half before it, and none
/// of another GPU.
#[test]
fn a_moved_pointer_finds_the_words_that_stand_there() {
    let at = |gpu, at, bytes| Span { gpu, at, bytes };
    let words = [
        (at(0, 6, 4), vec![1, 2, 3, 4]),
        (at(0, 14, 4), vec![5, 6, 7, 8]),
        (at(1, 10, 2), vec![9, 9]),
    ];
    assert_eq!(
        laid(&at(0, 8, 8), &[0; 8], &words),
        [3, 4, 0, 0, 0, 0, 5, 6]
    );
    assert_eq!(laid(&at(0, 20, 2), &[7; 2], &words), [7, 7]);
}

/// Where every row has the same whole number, writing another's changes nothing: that is no
/// question asked, and it is told. Nor can the next row's show a fault then.
#[test]
fn words_that_are_all_alike_are_told_as_not_asked() {
    for (wrong, more) in [(Wrong::Alike, false), (Wrong::AlikeByWords, true)] {
        let found = answer(wrong, false);
        assert_eq!((found.faults, found.missed), (vec![], vec![]), "{wrong:?}");
        assert!(
            found.open[0].starts_with("whole numbers of input 1, cell 0, entries 0 to 0: "),
            "{wrong:?}: {:?}",
            found.open
        );
        let pointer = found
            .open
            .iter()
            .any(|x| x.starts_with("a pointer to the rows moved by one row: "));
        let by_hand = found
            .caught
            .iter()
            .any(|x| x.ends_with("laid over it by hand"));
        assert_eq!(
            (found.open.len() == 2, pointer, by_hand),
            (more, more, more),
            "{wrong:?}"
        );
    }
}

/// How the line of the numbers begins that no run changes beside each other item.
const NUMBERS: &str = "numbers that items share, ";
const LATER: &str = "numbers of a row that others go on from, ";

/// **What items share is told where no run could change it beside another item**: rows 3 and 4
/// differ in each bit of their numbers, so one of the two is watched in every run. In an attention
/// they are one request's, and the other request is watched without them.
#[test]
fn what_two_items_share_and_no_run_changes_is_told() {
    let word = "whole numbers of input 1, cell 0, entries 0 to 0: items share some";
    for (wrong, says) in [(Wrong::SharedWord, word), (Wrong::SharedRow, NUMBERS)] {
        let found = answer(wrong, false);
        assert_eq!((found.faults, found.missed), (vec![], vec![]), "{wrong:?}");
        assert!(
            matches!(&found.open[..], [x] if x.starts_with(says)),
            "{wrong:?}: {:?}",
            found.open
        );
        assert_eq!(
            found.asked.is_empty(),
            wrong == Wrong::SharedWord,
            "{wrong:?}: {:?}",
            found.asked
        );
        let together = answer(wrong, true);
        assert_eq!(
            (together.faults, together.open),
            (vec![], own_rows(true)),
            "{wrong:?}, one request's"
        );
        assert_eq!(
            together.asked,
            ["whole numbers of input 1, cell 0, entries 0 to 0"],
            "{wrong:?}"
        );
    }
}

/// Rows that go on from one another: row 4 alone is changed beside all that do not read it. No run
/// watches an earlier row without a later one of the first four, so what these read is told.
#[test]
fn what_a_run_of_rows_passes_over_is_told() {
    let found = answer(Wrong::GoesOn, false);
    assert_eq!(
        (found.faults, found.missed, found.asked),
        (vec![], vec![], vec![])
    );
    let [word, numbers] = &found.open[..] else {
        panic!("{:?}", found.open)
    };
    assert!(
        word.starts_with("whole numbers of input 1, cell 0, entries 0 to 0: items share some"),
        "{word}"
    );
    assert!(
        numbers.starts_with(LATER) && numbers.ends_with(": 12 bytes"),
        "{numbers}"
    );
}

/// Three requests of one row, each with a table of pages: the first has [`LONG`] pages, the others
/// two. A result is the sum of the numbers on its pages, as many as the request's length says.
struct Paged {
    bytes: Vec<u8>,
    /// The first one's page word that the last one's result follows too, if the first goes through
    /// it.
    leaks: Option<usize>,
    /// It follows that word only where it is larger than the step's own: nothing but a changed one
    /// shows it.
    quiet: bool,
    /// Whether the facts let a request name a page twice.
    twice: bool,
    /// How many pages there are: no request may name another.
    pool: u32,
    last: Last,
}

/// A word that the step uploaded and that is no table's.
const AWAY: Span = Span {
    gpu: 0,
    at: 0x3a0,
    bytes: 4,
};

/// Two words that an earlier unit made for the launches.
const PARTS: Span = Span {
    gpu: 0,
    at: 0x3b0,
    bytes: 8,
};

/// The question about them.
const ENTRIES_OF_NO_ITEM: &str =
    "entries that no item goes by, in the table of input 0, index word 0: 32 bytes";
/// And about the word beside the table.
const BESIDE: &str =
    "what the launches may read, or lies beside the tables, and no port names: 4 bytes";

/// What becomes of the entries after a request's last page.
#[derive(Clone, Copy, PartialEq)]
enum Last {
    Right,
    /// The kernel follows the first one too and gives what it finds the weight 0.
    Followed,
    /// The same, with the entry itself for its page: another word there shows.
    Read,
    /// A fact fixes them.
    Fixed,
    /// A fact fixes the two last ones of the second request, and the kernel is right, or reads the
    /// one before these.
    Two,
    TwoAndRead,
    /// A fact lets either of the two be another, and not both.
    Either,
    /// That, and another fact fixes the last one of the third request.
    EitherAndOne,
    /// The kernel reads past the lengths, what the step uploaded after them.
    Beside,
    /// An earlier unit made words for the launches, and nobody can say whose each is.
    Scheduled,
}

const LONG: usize = 6;
const PAGES: [usize; 3] = [LONG, 2, 2];
/// A page has one number. The tables lie one after another, each of [`LONG`] words.
const POOL: u64 = 0x100;
const TABLES: u64 = 0x200;
const SUMS: u64 = 0x300;
/// How many pages each request goes through.
const LENGTHS: u64 = 0x380;
const LENGTH: IndexWords = IndexWords {
    of: PortSide::Input(0),
    kind: IndexWordUse::Guard,
    word: 0,
};

fn entry(request: usize, e: usize) -> Span {
    row(TABLES, request * LONG + e)
}

impl Paged {
    /// Every page is of one request. Two requests name other pages at each place that both have.
    fn page(request: usize, e: usize) -> u32 {
        [0, 6, 8].map(|first| first + u32::try_from(e).expect("small"))[request]
    }

    fn word(&self, s: Span) -> u32 {
        u32::from_le_bytes(self.bytes[places(s)].try_into().expect("four"))
    }

    fn number(&self, s: Span) -> f32 {
        f32::from_bits(self.word(s))
    }
}

impl Unit for Paged {
    fn put(&mut self, x: &[Piece]) -> Result<(), String> {
        x.iter()
            .for_each(|(s, b)| self.bytes[places(*s)].copy_from_slice(b));
        Ok(())
    }

    fn get(&mut self, x: &[Span]) -> Result<Vec<Piece>, String> {
        Ok(x.iter()
            .map(|s| (*s, self.bytes[places(*s)].to_vec()))
            .collect())
    }

    fn run(&mut self, _: bool) -> Result<Ran, String> {
        for request in 0..PAGES.len() {
            let length = |r: usize| self.word(row(LENGTHS, r)) as usize;
            let named = (0..length(request))
                .map(|e| self.number(row(POOL, self.word(entry(request, e)) as usize)));
            let mut sum: f32 = named.sum();
            if let Some(e) = self.leaks.filter(|e| request == 2 && length(0) > *e) {
                let page = self.word(entry(0, e));
                sum += if self.quiet {
                    u32::from(page > Paged::page(0, e))
                } else {
                    page
                } as f32;
            }
            if length(request) < LONG {
                let word = self.word(entry(request, length(request)));
                match self.last {
                    Last::Followed => sum += 0.0 * self.number(row(POOL, word as usize)),
                    Last::Read => sum += word as f32,
                    Last::Beside => sum += self.word(AWAY) as f32,
                    Last::TwoAndRead => sum += self.word(entry(1, LONG - 3)) as f32,
                    Last::Right
                    | Last::Fixed
                    | Last::Two
                    | Last::Either
                    | Last::EitherAndOne
                    | Last::Scheduled => {}
                }
            }
            self.bytes[places(row(SUMS, request))].copy_from_slice(&sum.to_le_bytes());
        }
        Ok(Ran::Whole)
    }

    fn moves(&self) -> bool {
        false
    }

    fn takes(&self, words: &[Piece], _: bool) -> Result<Result<(), &'static str>, String> {
        let now = |s: Span| {
            words
                .iter()
                .rev()
                .find(|w| w.0 == s)
                .map_or(self.word(s), |w| {
                    u32::from_le_bytes(w.1[..].try_into().expect("four"))
                })
        };
        let same = |request: usize| {
            let all: Vec<u32> = (0..PAGES[request])
                .map(|e| now(entry(request, e)))
                .collect();
            (1..all.len()).any(|i| all[..i].contains(&all[i]))
        };
        let after = idle_entries();
        // Whether `words` hold another entry anywhere in `all`.
        let holds = |all: &[Span]| {
            let mut each = all
                .iter()
                .flat_map(|x| (x.at..x.end()).step_by(4))
                .map(|at| Span {
                    gpu: 0,
                    at,
                    bytes: 4,
                });
            each.any(|x| {
                words.iter().any(|w| {
                    laid(&x, &self.bytes[places(x)], std::slice::from_ref(w))
                        != self.bytes[places(x)]
                })
            })
        };
        let fixed = match self.last {
            Last::Fixed => holds(&after),
            Last::Two | Last::TwoAndRead => holds(&[entry(1, LONG - 2), entry(1, LONG - 1)]),
            Last::Either => holds(&[entry(1, LONG - 2)]) && holds(&[entry(1, LONG - 1)]),
            Last::EitherAndOne => {
                holds(&[entry(1, LONG - 2)]) && holds(&[entry(1, LONG - 1)])
                    || holds(&[entry(2, LONG - 1)])
            }
            _ => false,
        };
        let there =
            |request: usize| (0..PAGES[request]).all(|e| now(entry(request, e)) < self.pool);
        let distinct = self.twice || !(0..PAGES.len()).any(same);
        Ok((!fixed && distinct && (0..PAGES.len()).all(there))
            .then_some(())
            .ok_or(FACT))
    }

    fn keeps(&self, _: &[Piece], _: &[bool]) -> Result<(), &'static str> {
        Ok(())
    }
}

/// The entries after each request's last page.
fn idle_entries() -> Vec<Span> {
    let of = |r: usize| (PAGES[r]..LONG).map(move |e| entry(r, e));
    joined((0..PAGES.len()).flat_map(of).collect())
}

/// The pages that some request has: 0 to 9.
const HAD: u32 = 10;

fn paged(leaks: Option<usize>, twice: bool) -> Found {
    paged_by(Paged {
        bytes: vec![0; END],
        leaks,
        quiet: false,
        twice,
        pool: HAD,
        last: Last::Right,
    })
}

fn paged_by(mut u: Paged) -> Found {
    let mut words = vec![vec![]; PAGES.len()];
    let mut reads = words.iter().map(|_| vec![]).collect::<Vec<Vec<Span>>>();
    for (request, pages) in PAGES.into_iter().enumerate() {
        u.put(&[(row(LENGTHS, request), small(pages).to_le_bytes().to_vec())])
            .expect("its length");
        words[request].push((row(LENGTHS, request), (LENGTH, 0)));
        reads[request].push(row(LENGTHS, request));
        for e in 0..pages {
            let page = Paged::page(request, e);
            u.put(&[(entry(request, e), page.to_le_bytes().to_vec())])
                .expect("its table");
            u.put(&[(
                row(POOL, page as usize),
                (1.5 + page as f32).to_le_bytes().to_vec(),
            )])
            .expect("its page");
            words[request].push((entry(request, e), (PAGE, e)));
            reads[request].extend([entry(request, e), row(POOL, page as usize)]);
        }
    }
    // They lead to a page of nobody, as an old one would: no run changes what is there.
    for (request, pages) in PAGES.into_iter().enumerate() {
        for e in pages..LONG {
            u.put(&[(entry(request, e), 20u32.to_le_bytes().to_vec())])
                .expect("its table");
        }
    }
    let was = u.bytes.clone();
    let of = words
        .iter()
        .map(|w| w.iter().filter(|x| x.1 .0 == PAGE).map(|x| x.0).collect())
        .collect();
    let after = idle_entries();
    let numbers = (0..PAGES.iter().sum::<usize>())
        .map(|p| row(POOL, p))
        .collect();
    let items = Items {
        gives: (0..PAGES.len())
            .map(|i| vec![(row(SUMS, i), Some(Stored::F32))])
            .collect(),
        on: vec![false; PAGES.len()],
        numbers: BTreeMap::from([(Stored::F32, joined(numbers))]),
        words,
        reads: reads
            .iter()
            .map(|r| in_strips(r, r.first().map_or(1, |x| x.bytes)))
            .collect(),
        idle: vec![Idle {
            name: PAGE,
            width: 4,
            entries: after.clone(),
            of,
        }],
        nameless: vec![(AWAY, [0xff, 0x7b])],
        schedule: if u.last == Last::Scheduled {
            vec![PARTS]
        } else {
            vec![]
        },
        ..Items::default()
    };
    let after = joined([&after[..], &[AWAY], &items.schedule].concat());
    let read = joined([reads.concat(), after.clone()].concat());
    let free = joined((0..PAGES.len()).map(|i| row(SUMS, i)).collect());
    let said = ask(&mut u, &items, &read, &after, &free).expect("the check runs");
    assert!(u.bytes == was, "every byte is put back");
    let Answer::Asked(found) = said else {
        panic!("{said:?}")
    };
    found
}

/// The line of the lengths, which are changed in runs of their own: with a shorter first request a
/// kernel would not come to the page that it leaks.
const OF_LENGTHS: &str = "whole numbers of input 0, guard word 0, entries 0 to 0";

/// **A page word that the longest request alone has is asked too**: it becomes another page of the
/// same table, and a kernel that lets it into another request's result is told, whichever entry it
/// reads. What was asked is told by its entries.
#[test]
fn the_longest_requests_own_pages_are_asked() {
    let right = paged(None, true);
    assert_eq!(
        (right.faults, right.missed, right.open),
        (vec![], vec![], vec![])
    );
    let pages = format!(
        "whole numbers of input 0, index word 0, entries 0 to {}",
        LONG - 1
    );
    assert_eq!(
        right.asked,
        [pages.as_str(), OF_LENGTHS, ENTRIES_OF_NO_ITEM, BESIDE]
    );
    for e in 0..LONG {
        assert!(!paged(Some(e), true).faults.is_empty(), "entry {e}");
        // The last one's page is the largest of the table: its word becomes a smaller one.
        let quiet = Paged {
            bytes: vec![0; END],
            leaks: Some(e),
            quiet: true,
            twice: true,
            pool: HAD,
            last: Last::Right,
        };
        assert!(
            !paged_by(quiet).faults.is_empty(),
            "entry {e}, seen by a larger word alone"
        );
    }
}

/// Planted: facts that let no page stand twice in a table, and each page is some request's. Then
/// the words that another request has too are asked by themselves, and the others are told as open,
/// with their entries.
#[test]
fn pages_that_no_fact_admits_stay_open() {
    let found = paged(None, false);
    assert_eq!((found.faults, found.missed), (vec![], vec![]));
    assert_eq!(
        found.asked,
        [
            "whole numbers of input 0, index word 0, entries 0 to 1",
            OF_LENGTHS,
            ENTRIES_OF_NO_ITEM,
            BESIDE
        ]
    );
    let open = format!(
        "whole numbers of input 0, index word 0, entries 2 to {}: ",
        LONG - 1
    );
    assert!(
        matches!(&found.open[..], [x] if x.starts_with(&open)),
        "{:?}",
        found.open
    );
    // A kernel that lets one of the open words through is told all the same here, by the run with
    // other lengths: with a shorter first request it does not come to that word.
    assert!([1, 2]
        .iter()
        .all(|e| !paged(Some(*e), false).faults.is_empty()));
}

/// **Where the facts refuse each word that an item has, one that no item has is tried**: with four
/// pages of nobody in the pool the first request's last words are asked by these, and the line says
/// so. A right kernel is clean. Planted: a kernel that lets such a word into another request's
/// result, seen by a larger word alone. It is told by that request, and with one free page too few
/// nobody sees it and the words stay open.
#[test]
fn a_word_that_no_item_has_is_tried_where_a_fact_refuses_the_others() {
    let of = |pool, leaks| {
        paged_by(Paged {
            bytes: vec![0; END],
            leaks,
            quiet: true,
            twice: false,
            pool,
            last: Last::Right,
        })
    };
    let last = format!(
        "whole numbers of input 0, index word 0, entries 2 to {}: ",
        LONG - 1
    );
    let right = of(HAD + 4, None);
    assert_eq!(
        (&right.faults, &right.missed, &right.open),
        (&vec![], &vec![], &vec![])
    );
    let told =
        format!("{last}a fact refuses another item's word, so one that no item has stood there");
    let first = "whole numbers of input 0, index word 0, entries 0 to 1";
    assert_eq!(
        right.asked,
        [first, OF_LENGTHS, told.as_str(), ENTRIES_OF_NO_ITEM, BESIDE]
    );
    for e in 2..LONG {
        let wrong = of(HAD + 4, Some(e));
        assert!(!wrong.faults.is_empty(), "entry {e}: {wrong:?}");
        assert!(
            wrong.faults.iter().all(|f| f.starts_with("item 2 at ")),
            "entry {e}: {:?}",
            wrong.faults
        );
        let unseen = of(HAD + 3, Some(e));
        assert!(
            unseen.faults.is_empty() && unseen.open.iter().any(|x| x.starts_with(&last)),
            "entry {e}: {unseen:?}"
        );
        assert!(
            !unseen.asked.iter().any(|x| x.starts_with(&last)),
            "entry {e}: {unseen:?}"
        );
    }
}

/// **Which words of nobody are tried**: one for each word, no two alike. First those between the
/// least and the largest that an item has, then the next ones under the least, then those over the
/// largest. As of the rows that a step's requests pick, where the last row is always picked: the
/// free ones lie before it.
#[test]
fn the_words_of_nobody_are_the_nearest_ones_first() {
    // A run changes four rows' words at the most, so of each case the first four free words are
    // dealt.
    for (picks, free) in [
        ([1, 3, 5, 7, 9], vec![2, 4, 6, 8]),
        ([4, 5, 6, 7, 8], vec![0, 1, 2, 3]),
        ([0, 1, 2, 3, 4], vec![5, 6, 7, 8]),
        ([1, 2, 3, 4, 6], vec![0, 5, 7, 8]),
    ] {
        let new = offered_to(picks, true);
        assert!(new.values().all(|x| free.contains(x)), "{new:?}");
    }
}

/// **The entries after a request's last page are asked** in a run of their own: they become pages
/// of another request, whose numbers are none there. A kernel that follows one is told though it
/// gives the row no weight, and so is one that takes the entry itself. What a fact fixes stays
/// open, with its bytes.
#[test]
fn entries_that_no_item_goes_by_are_asked() {
    let of = |last| {
        paged_by(Paged {
            bytes: vec![0; END],
            leaks: None,
            quiet: false,
            twice: true,
            pool: HAD,
            last,
        })
    };
    let line = ENTRIES_OF_NO_ITEM.to_string();
    let right = of(Last::Right);
    assert_eq!((&right.faults, &right.missed), (&vec![], &vec![]));
    assert!(
        right.asked.contains(&line) && !right.open.contains(&line),
        "{right:?}"
    );
    for wrong in [Last::Followed, Last::Read] {
        let faults = of(wrong).faults;
        assert!(
            !faults.is_empty(),
            "a kernel that goes behind the last page"
        );
        assert!(
            faults
                .iter()
                .all(|f| f.ends_with("follows an entry of a table that no item goes by")),
            "{faults:?}"
        );
    }
    let beside = of(Last::Beside).faults;
    assert!(
        beside.len() == 2
            && beside
                .iter()
                .all(|f| f.ends_with("follows what no port names")),
        "{beside:?}"
    );
    let fixed = of(Last::Fixed);
    let left = line.replace(": ", ": a changed one breaks a fact at the entry, ");
    assert!(
        fixed.open.contains(&left) && !fixed.asked.contains(&line),
        "{fixed:?}"
    );
    // The word beside the tables is another question, and it was asked all the same.
    assert!(
        [&right, &fixed]
            .iter()
            .all(|f| f.asked.iter().any(|x| x == BESIDE)),
        "{fixed:?}"
    );
    // Words that an earlier unit made for the launches have a question of their own, and it stays
    // open here.
    let scheduled = of(Last::Scheduled);
    assert_eq!(
        (scheduled.open, scheduled.asked),
        (
            vec![format!("{OTHERS_SCHEDULE}: 8 bytes")],
            right.asked.clone()
        )
    );
    // Of a table that a fact holds in part the rest is asked, and the line counts what is left.
    let two = of(Last::Two);
    let left = line.replace(": 32", ": a changed one breaks a fact at the entry, 8");
    assert!(two.faults.is_empty() && two.open.contains(&left), "{two:?}");
    // Of two that a fact ties one is asked, and the other is told as what may not go beside it.
    let either = of(Last::Either);
    let left = line.replace(
        ": 32",
        ": a changed one breaks a fact at the entry beside the others that were changed, 4",
    );
    assert!(
        either.faults.is_empty() && either.open.contains(&left),
        "{either:?}"
    );
    // Two reasons in one table are two lines, each with its bytes.
    let mixed = of(Last::EitherAndOne);
    let fixed = line.replace(": 32", ": a changed one breaks a fact at the entry, 4");
    assert!(
        mixed.open.contains(&left) && mixed.open.contains(&fixed),
        "{mixed:?}"
    );
    let faults = of(Last::TwoAndRead).faults;
    assert!(
        faults
            .iter()
            .any(|f| f.ends_with("follows an entry of a table that no item goes by")),
        "{faults:?}"
    );
}

/// Two requests that list as many rows, and after them two entries of the table that no request
/// has. A result is a row's number and its request's count.
struct Level {
    bytes: Vec<u8>,
    /// The kernel adds the entry after the last request's.
    goes_on: bool,
}

impl Unit for Level {
    fn put(&mut self, x: &[Piece]) -> Result<(), String> {
        x.iter()
            .for_each(|(s, b)| self.bytes[places(*s)].copy_from_slice(b));
        Ok(())
    }

    fn get(&mut self, x: &[Span]) -> Result<Vec<Piece>, String> {
        Ok(x.iter()
            .map(|s| (*s, self.bytes[places(*s)].to_vec()))
            .collect())
    }

    fn run(&mut self, _: bool) -> Result<Ran, String> {
        let word =
            |u: &Self, s: Span| u32::from_le_bytes(u.bytes[places(s)].try_into().expect("four"));
        for i in 0..2 {
            let more = if self.goes_on {
                word(self, row(PICK, 2))
            } else {
                0
            };
            let y =
                f32::from_bits(word(self, row(X, i))) + (word(self, row(PICK, i)) + more) as f32;
            self.bytes[places(row(Y, i))].copy_from_slice(&y.to_le_bytes());
        }
        Ok(Ran::Whole)
    }

    fn moves(&self) -> bool {
        false
    }

    fn takes(&self, _: &[Piece], _: bool) -> Result<Result<(), &'static str>, String> {
        Ok(Ok(()))
    }

    fn keeps(&self, _: &[Piece], _: &[bool]) -> Result<(), &'static str> {
        Ok(())
    }
}

/// **An entry that no request goes by is asked where all requests have one word too**, as two that
/// both are longer than an attention's window list as many rows: no request has another word to lay
/// there, and a live one is another than what stood; where that one stands there already it is the
/// number beside it. A kernel that goes by the entry is told.
#[test]
fn an_idle_entry_is_asked_where_all_requests_have_one_word() {
    let of = |stood: u32, goes_on: bool| {
        let mut u = Level {
            bytes: vec![0; END],
            goes_on,
        };
        for i in 0..2 {
            u.bytes[places(row(X, i))].copy_from_slice(&(1.5 + i as f32).to_le_bytes());
            u.bytes[places(row(PICK, i))].copy_from_slice(&7u32.to_le_bytes());
            u.bytes[places(row(PICK, i + 2))].copy_from_slice(&stood.to_le_bytes());
        }
        let idle = joined(vec![row(PICK, 2), row(PICK, 3)]);
        let items = Items {
            gives: (0..2)
                .map(|i| vec![(row(Y, i), Some(Stored::F32))])
                .collect(),
            on: vec![false; 2],
            numbers: BTreeMap::from([(Stored::F32, joined(vec![row(X, 0), row(X, 1)]))]),
            words: (0..2).map(|i| vec![(row(PICK, i), (PICKED, 0))]).collect(),
            reads: (0..2)
                .map(|i| [row(X, i), row(PICK, i)].map(Strip::from).to_vec())
                .collect(),
            idle: vec![Idle {
                name: PICKED,
                width: 4,
                entries: idle.clone(),
                of: (0..2).map(|i| vec![row(PICK, i)]).collect(),
            }],
            ..Items::default()
        };
        let read = joined([all_pieces(&items), idle.clone()].concat());
        let free = joined(vec![row(Y, 0), row(Y, 1)]);
        let said = ask(&mut u, &items, &read, &idle, &free).expect("the check runs");
        let Answer::Asked(found) = said else {
            panic!("{said:?}")
        };
        found
    };
    let line = "entries that no item goes by, in the table of input 1, cell 0";
    for stood in [0, 7, 9] {
        let right = of(stood, false);
        assert!(
            right.faults.is_empty() && right.asked.contains(&format!("{line}: 8 bytes")),
            "{stood}: {right:?}"
        );
        assert!(
            !right.open.iter().any(|x| x.starts_with(line)),
            "{stood}: {right:?}"
        );
        let wrong = of(stood, true).faults;
        assert!(wrong.len() == 2, "{stood}: {wrong:?}");
        assert!(
            wrong
                .iter()
                .all(|f| f.ends_with("follows an entry of a table that no item goes by")),
            "{stood}: {wrong:?}"
        );
    }
}

/// The entries of the table of [`Long`], and where it lies: after the rows of the others.
const ENTRIES: usize = 1000;
const LIST: Span = Span {
    gpu: 0,
    at: END as u64,
    bytes: 4 * ENTRIES as u64,
};
const REQUESTS: usize = 4;

/// What a fact says of one entry that no item goes by.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Held {
    No,
    /// It is what it was.
    Always,
    /// It is not this one.
    Not(u32),
    /// It and the next one are not both others than they were.
    WithTheNext,
}

/// **A long table of which each of four requests goes by one entry**: all others are nobody's, and
/// facts hold some of them. A result is the request's number and its entry.
struct Long {
    bytes: Vec<u8>,
    held: Vec<Held>,
    /// Entries that a fact over an earlier unit's words holds, which is asked where kernels run;
    /// and whether that one is asked with the other facts, as by a card's unit, or by the whole
    /// question alone.
    late: (Vec<usize>, bool),
    /// Entries of which another word is refused for this reason, after the facts: nobody can say
    /// what the unit reads then, or a fact over words that an earlier unit made breaks.
    refused: Option<(Vec<usize>, &'static str)>,
    /// The kernel adds this entry of the table.
    reads: Option<usize>,
    /// Whether the facts can be asked alone; else that question is answered yes whatever stands
    /// there, and every half is asked whole.
    alone: bool,
    /// How often it was asked whether it takes words, and the bytes of each run.
    asked: Cell<usize>,
    ran: Vec<Vec<u8>>,
}

/// The entry that a request goes by, and its word.
fn own_entry(request: usize) -> usize {
    251 * request
}

fn own_word(request: usize) -> u32 {
    7 + small(request)
}

impl Long {
    fn list(&self, words: &[Piece]) -> Vec<u32> {
        let now = laid(&LIST, &self.bytes[places(LIST)], words);
        now.chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().expect("four")))
            .collect()
    }

    fn late_holds(&self, words: &[Piece]) -> bool {
        let (was, now) = (self.list(&[]), self.list(words));
        self.late.0.iter().all(|k| was[*k] == now[*k])
    }

    fn holds(&self, words: &[Piece]) -> bool {
        let (was, now) = (self.list(&[]), self.list(words));
        let other = |k: usize| was[k] != now[k];
        self.held.iter().enumerate().all(|(k, held)| match held {
            Held::No => true,
            Held::Always => !other(k),
            Held::Not(w) => !(other(k) && now[k] == *w),
            Held::WithTheNext => !(other(k) && other(k + 1)),
        })
    }
}

impl Unit for Long {
    fn put(&mut self, x: &[Piece]) -> Result<(), String> {
        x.iter()
            .for_each(|(s, b)| self.bytes[places(*s)].copy_from_slice(b));
        Ok(())
    }

    fn get(&mut self, x: &[Span]) -> Result<Vec<Piece>, String> {
        Ok(x.iter()
            .map(|s| (*s, self.bytes[places(*s)].to_vec()))
            .collect())
    }

    fn run(&mut self, _: bool) -> Result<Ran, String> {
        self.ran.push(self.bytes.clone());
        let list = self.list(&[]);
        for i in 0..REQUESTS {
            let x = f32::from_le_bytes(self.bytes[places(row(X, i))].try_into().expect("four"));
            let y = x + (list[own_entry(i)] + self.reads.map_or(0, |k| list[k])) as f32;
            self.bytes[places(row(Y, i))].copy_from_slice(&y.to_le_bytes());
        }
        Ok(Ran::Whole)
    }

    fn moves(&self) -> bool {
        false
    }

    fn takes(&self, words: &[Piece], _: bool) -> Result<Result<(), &'static str>, String> {
        self.asked.set(self.asked.get() + 1);
        if !self.holds(words) {
            return Ok(Err(FACT));
        }
        let (was, now) = (self.list(&[]), self.list(words));
        if !self.late_holds(words) {
            return Ok(Err(FACT));
        }
        let refused = self
            .refused
            .as_ref()
            .filter(|x| x.0.iter().any(|k| was[*k] != now[*k]));
        Ok(refused.map_or(Ok(()), |x| Err(x.1)))
    }

    fn facts(&self, words: &[Piece]) -> Result<bool, String> {
        Ok(!self.alone || self.holds(words) && (!self.late.1 || self.late_holds(words)))
    }

    fn keeps(&self, _: &[Piece], _: &[bool]) -> Result<(), &'static str> {
        Ok(())
    }
}

/// What is said of it, the bytes of each run, and how often it was asked whether it takes words.
fn long(
    held: &[Held],
    refused: Option<(Vec<usize>, &'static str)>,
    reads: Option<usize>,
    alone: bool,
) -> (Found, Vec<Vec<u8>>, usize) {
    let (bytes, asked, late) = (vec![0; END + 4 * ENTRIES], Cell::new(0), (vec![], true));
    long_of(Long {
        bytes,
        held: held.to_vec(),
        late,
        refused,
        reads,
        alone,
        asked,
        ran: vec![],
    })
}

/// The same of `u`, whose bytes are not laid yet.
fn long_of(mut u: Long) -> (Found, Vec<Vec<u8>>, usize) {
    for k in 0..ENTRIES {
        u.bytes[places(row(LIST.at, k))].copy_from_slice(&3u32.to_le_bytes());
    }
    for i in 0..REQUESTS {
        u.bytes[places(row(X, i))].copy_from_slice(&(1.5 + i as f32).to_le_bytes());
        u.bytes[places(row(LIST.at, own_entry(i)))].copy_from_slice(&own_word(i).to_le_bytes());
    }
    let own = |i: usize| row(LIST.at, own_entry(i));
    let idle: Vec<Span> = (0..ENTRIES)
        .filter(|k| !(0..REQUESTS).any(|i| own_entry(i) == *k))
        .map(|k| row(LIST.at, k))
        .collect();
    let idle = joined(idle);
    let items = Items {
        gives: (0..REQUESTS)
            .map(|i| vec![(row(Y, i), Some(Stored::F32))])
            .collect(),
        on: vec![false; REQUESTS],
        numbers: BTreeMap::from([(
            Stored::F32,
            joined((0..REQUESTS).map(|i| row(X, i)).collect()),
        )]),
        words: (0..REQUESTS).map(|i| vec![(own(i), (PAGE, 0))]).collect(),
        reads: (0..REQUESTS)
            .map(|i| [row(X, i), own(i)].map(Strip::from).to_vec())
            .collect(),
        idle: vec![Idle {
            name: PAGE,
            width: 4,
            entries: idle.clone(),
            of: (0..REQUESTS).map(|i| vec![own(i)]).collect(),
        }],
        ..Items::default()
    };
    let read = joined([all_pieces(&items), idle.clone()].concat());
    let free = joined((0..REQUESTS).map(|i| row(Y, i)).collect());
    let said = ask(&mut u, &items, &read, &idle, &free).expect("the check runs");
    let Answer::Asked(found) = said else {
        panic!("{said:?}")
    };
    (found, u.ran, u.asked.get())
}

/// 30 of the entries that no item goes by are held by facts of each kind.
fn some_held(seed: u64) -> Vec<Held> {
    let mut c = Chance(seed);
    let mut held = vec![Held::No; ENTRIES];
    while held.iter().filter(|h| **h != Held::No).count() < 30 {
        let k = c.below(ENTRIES - 1);
        if (0..REQUESTS).all(|i| own_entry(i) != k && own_entry(i) != k + 1) {
            held[k] = [
                Held::Always,
                Held::Not(own_word(c.below(REQUESTS))),
                Held::WithTheNext,
            ][c.below(3)];
        }
    }
    held
}

/// Whether no fact says anything of entry `k`.
fn is_free(held: &[Held], k: usize) -> bool {
    held[k] == Held::No && held[k - 1] != Held::WithTheNext
}

/// **A long table of which facts hold some entries is asked by its facts, and the unit once for the
/// mix**, where a unit under other words is dear: a chat of 131,072 rows has a page table of
/// 250,000 entries, and what a step reads under it is a walk of all its rows. The same is asked, by
/// the same words in the same runs, and told as by the way that asks the unit of every half.
/// Planted: a kernel that adds one of the entries. It is told by both ways alike, whether a fact
/// leaves the entry out or not.
#[test]
fn a_long_table_that_facts_hold_in_part_is_asked_of_the_unit_once() {
    let (free, _, few) = long(&[Held::No; ENTRIES], None, None, true);
    assert!(free.faults.is_empty() && free.open.is_empty(), "{free:?}");
    let runs = fills::watches(REQUESTS).len();
    let mut told = 0;
    for seed in 0..12 {
        let held = some_held(seed);
        let (by_facts, ran, times) = long(&held, None, None, true);
        let (by_halves, ran_halves, times_halves) = long(&held, None, None, false);
        assert_eq!(by_facts, by_halves, "seed {seed}");
        assert!(
            ran == ran_halves,
            "seed {seed}: other words stood there in some run"
        );
        assert!(
            by_facts.faults.is_empty() && !by_facts.open.is_empty(),
            "seed {seed}: {by_facts:?}"
        );
        assert!(
            times <= few + runs,
            "seed {seed}: the unit was asked {times} times, and {few} where no fact holds one"
        );
        assert!(
            times_halves > 100,
            "seed {seed}: this table is no trouble, {times_halves} times"
        );
        let k = 1 + 83 * usize::try_from(seed).expect("small");
        let wrong = long(&held, None, Some(k), true).0;
        assert_eq!(
            wrong,
            long(&held, None, Some(k), false).0,
            "seed {seed}: a kernel that adds entry {k}"
        );
        assert!(
            !wrong.faults.is_empty() || !is_free(&held, k),
            "seed {seed}: entry {k}, {:?}: {wrong:?}",
            held[k]
        );
        told += usize::from(!wrong.faults.is_empty());
    }
    assert!(told > 6, "a wrong kernel was told {told} times of 12");
}

/// **A fact over words that an earlier unit made is asked with the others**, as one over the block
/// table of kept chats, which no upload of the step holds: such facts are asked where kernels run
/// and nowhere else, so on a pretend card nobody sees them missing. Asked by the whole question
/// alone, they send the check back to asking the unit of every half: the answer is the same, and it
/// is asked hundreds of times and not once a run.
#[test]
fn a_fact_over_an_earlier_units_words_is_asked_with_the_others() {
    let few = long(&[Held::No; ENTRIES], None, None, true).2;
    let runs = fills::watches(REQUESTS).len();
    for seed in 0..6 {
        let held = some_held(seed);
        let mut c = Chance(seed + 100);
        let mut late = vec![];
        while late.len() < 30 {
            let k = 1 + c.below(ENTRIES - 2);
            if is_free(&held, k) && !late.contains(&k) && (0..REQUESTS).all(|i| own_entry(i) != k) {
                late.push(k);
            }
        }
        let of = |alone: bool, with_the_others: bool| {
            let (bytes, asked) = (vec![0; END + 4 * ENTRIES], Cell::new(0));
            let late = (late.clone(), with_the_others);
            long_of(Long {
                bytes,
                held: held.clone(),
                late,
                refused: None,
                reads: None,
                alone,
                asked,
                ran: vec![],
            })
        };
        let (found, ran, times) = of(true, true);
        let (by_halves, ran_halves, _) = of(false, true);
        assert_eq!(found, by_halves, "seed {seed}");
        assert!(
            ran == ran_halves,
            "seed {seed}: other words stood there in some run"
        );
        assert!(
            times <= few + runs,
            "seed {seed}: the unit was asked {times} times, and {few} where no fact holds one"
        );
        let (missed, _, times_missed) = of(true, false);
        assert_eq!(
            found, missed,
            "seed {seed}: the way back gives the same answer"
        );
        assert!(
            times_missed > 100,
            "seed {seed}: by the whole question alone, {times_missed} times"
        );
    }
}

/// **What the unit refuses after its facts is told with its reason**: words under which nobody can
/// say what it reads, those that find a table that no launch was seen with, and a fact over made
/// words, which is asked after the others. The facts let these entries be others, so the first mix
/// has them. The answer is that of the way that asks the unit of every half: they are left out one
/// by one, and all others are asked.
#[test]
fn what_the_facts_let_in_and_the_unit_refuses_is_left_out_with_its_reason() {
    for (seed, why) in (0..).zip([NOT_KNOWN, OTHER_TABLE, FACT].into_iter().cycle().take(9)) {
        // Beside some that facts hold, and alone.
        let held = if seed < 6 {
            some_held(seed)
        } else {
            vec![Held::No; ENTRIES]
        };
        let at = vec![5, 6, 300, 999];
        let (by_facts, ran, _) = long(&held, Some((at.clone(), why)), None, true);
        assert!(
            by_facts.open.iter().any(|x| x.contains(why)),
            "seed {seed}: {why}: {by_facts:?}"
        );
        let was = |k: usize| {
            u32::from_le_bytes(ran[0][places(row(LIST.at, k))].try_into().expect("four"))
        };
        for run in &ran {
            let now = |k: usize| {
                u32::from_le_bytes(run[places(row(LIST.at, k))].try_into().expect("four"))
            };
            assert!(
                at.iter().all(|k| was(*k) == now(*k)),
                "seed {seed}: a run with a word that the unit refuses"
            );
        }
        let (by_halves, ran_halves, _) = long(&held, Some((at.clone(), why)), None, false);
        assert_eq!(by_facts, by_halves, "seed {seed}: {why}");
        assert!(
            ran == ran_halves,
            "seed {seed}: other words stood there in some run"
        );
        let wrong = long(&held, Some((at, why)), Some(700), true).0;
        assert!(
            !wrong.faults.is_empty() || !is_free(&held, 700),
            "seed {seed}: a kernel that adds entry 700"
        );
    }
}

/// Two rows with a number and a word each. After their words the table goes on up to the next one's
/// start, and another table has no row's word. A result is a row's number and its word.
struct Padded {
    bytes: Vec<u8>,
    /// The kernel adds the word that stands here.
    reads: Option<Span>,
    /// A word that an entry fact holds.
    held: Option<Span>,
}

impl Padded {
    fn word(&self, s: Span) -> u32 {
        u32::from_le_bytes(self.bytes[places(s)].try_into().expect("four"))
    }
}

impl Unit for Padded {
    fn put(&mut self, x: &[Piece]) -> Result<(), String> {
        x.iter()
            .for_each(|(s, b)| self.bytes[places(*s)].copy_from_slice(b));
        Ok(())
    }

    fn get(&mut self, x: &[Span]) -> Result<Vec<Piece>, String> {
        Ok(x.iter()
            .map(|s| (*s, self.bytes[places(*s)].to_vec()))
            .collect())
    }

    fn run(&mut self, _: bool) -> Result<Ran, String> {
        let more = self.reads.map_or(0, |x| self.word(x));
        for i in 0..2 {
            let y = f32::from_bits(self.word(row(X, i))) + (self.word(row(PICK, i)) + more) as f32;
            self.bytes[places(row(Y, i))].copy_from_slice(&y.to_le_bytes());
        }
        Ok(Ran::Whole)
    }

    fn moves(&self) -> bool {
        false
    }

    fn takes(&self, words: &[Piece], _: bool) -> Result<Result<(), &'static str>, String> {
        let other = self
            .held
            .is_some_and(|x| laid(&x, &self.bytes[places(x)], words) != self.bytes[places(x)]);
        Ok((!other).then_some(()).ok_or(FACT))
    }

    fn keeps(&self, _: &[Piece], _: &[bool]) -> Result<(), &'static str> {
        Ok(())
    }
}

/// **What is no entry of an uploaded table is asked in a run of its own**: the bytes after the live
/// rows' words, each of which becomes a live word, or the number beside its own where the only live
/// one stands there already; and a table in which no row has a word. A kernel that goes by one of
/// them is told, whichever it is, for that reason and no other. One that a fact holds stays open
/// with its bytes, and the others are asked without it.
#[test]
fn what_is_no_entry_of_a_table_is_asked() {
    let after = [2, 3, 4].map(|i| row(PICK, i));
    let nobodys = [0, 1].map(|i| row(SHARED, i));
    let of = |reads: Option<Span>, held: Option<Span>| {
        let mut u = Padded {
            bytes: vec![0; END],
            reads,
            held,
        };
        for i in 0..2 {
            u.bytes[places(row(X, i))].copy_from_slice(&(1.5 + i as f32).to_le_bytes());
            u.bytes[places(row(PICK, i))].copy_from_slice(&7u32.to_le_bytes());
        }
        // The only live word, another one, and none; and in the other table two numbers.
        for (x, stood) in after.iter().chain(&nobodys).zip([7u32, 9, 0, 5, 0]) {
            u.bytes[places(*x)].copy_from_slice(&stood.to_le_bytes());
        }
        let was = u.bytes.clone();
        let live: Vec<Span> = (0..2).map(|i| row(PICK, i)).collect();
        let items = Items {
            gives: (0..2)
                .map(|i| vec![(row(Y, i), Some(Stored::F32))])
                .collect(),
            on: vec![false; 2],
            numbers: BTreeMap::from([(Stored::F32, joined(vec![row(X, 0), row(X, 1)]))]),
            words: live.iter().map(|x| vec![(*x, (PICKED, 0))]).collect(),
            reads: live
                .iter()
                .enumerate()
                .map(|(i, x)| [row(X, i), *x].map(Strip::from).to_vec())
                .collect(),
            beside: vec![
                Beside {
                    entries: joined(after.to_vec()),
                    live: joined(live.clone()),
                },
                Beside {
                    entries: joined(nobodys.to_vec()),
                    live: vec![],
                },
            ],
            ..Items::default()
        };
        let rest = joined([after.to_vec(), nobodys.to_vec()].concat());
        let read = joined([all_pieces(&items), rest.clone()].concat());
        let said =
            ask(&mut u, &items, &read, &rest, &[row(Y, 0), row(Y, 1)]).expect("the check runs");
        assert_eq!(
            u.bytes[places(Span {
                bytes: 0x100,
                ..row(PICK, 0)
            })],
            was[places(Span {
                bytes: 0x100,
                ..row(PICK, 0)
            })]
        );
        let Answer::Asked(found) = said else {
            panic!("{said:?}")
        };
        found
    };
    let line = "what the launches may read, and this check found no item to go by it";
    let lines = |all: &[String]| {
        all.iter()
            .filter(|x| x.starts_with(line))
            .cloned()
            .collect::<Vec<_>>()
    };
    let right = of(None, None);
    assert_eq!(
        (right.faults, lines(&right.asked), lines(&right.open)),
        (vec![], vec![format!("{line}: 20 bytes")], vec![])
    );
    let told = |f: &Found| {
        !f.faults.is_empty()
            && f.faults
                .iter()
                .all(|x| x.ends_with("follows bytes of a table that no item goes by"))
    };
    for x in after.iter().chain(&nobodys) {
        let wrong = of(Some(*x), None);
        assert!(
            told(&wrong),
            "a kernel that goes by {x:?}: {:?}",
            wrong.faults
        );
    }
    // A fact holds one in the midst of three.
    let held = Some(after[1]);
    let right = of(None, held);
    let open = vec![format!("{line}: {FACT}, 4 bytes")];
    assert_eq!(
        (right.faults, lines(&right.asked), lines(&right.open)),
        (vec![], vec![format!("{line}: 16 bytes")], open)
    );
    for x in after.iter().chain(&nobodys) {
        let wrong = of(Some(*x), held);
        assert_eq!(
            told(&wrong),
            Some(*x) != held,
            "beside a held one, {x:?}: {:?}",
            wrong.faults
        );
    }
}

/// Numbers by chance, the same for one seed.
struct Chance(u64);

impl Chance {
    /// Below `n`.
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(0x5851_f42d_4c95_7f2d)
            .wrapping_add(0x1405_7b7e_f767_814f);
        usize::try_from(self.0 >> 33).expect("small") % n
    }

    /// Once in `n`.
    fn once_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }
}

/// `pieces` as few strips as go `step` bytes on each time.
fn in_strips(pieces: &[Span], step: u64) -> Vec<Strip> {
    let mut out: Vec<Strip> = vec![];
    for x in pieces {
        match out.last_mut() {
            Some(s)
                if (s.first.gpu, s.first.bytes, s.first.at + s.n * step)
                    == (x.gpu, x.bytes, x.at) =>
            {
                s.n += 1
            }
            _ => out.push(Strip {
                first: *x,
                by: step,
                n: 1,
            }),
        }
    }
    out
}

/// The bytes that item `i` reads, piece by piece.
fn pieces(items: &Items, i: usize) -> Vec<Span> {
    items.reads[i].iter().flat_map(Strip::each).collect()
}

/// What the items read, piece by piece.
fn all_pieces(items: &Items) -> Vec<Span> {
    (0..items.reads.len())
        .flat_map(|i| pieces(items, i))
        .collect()
}

/// **A unit made up by chance**: up to six items over a few words and numbers, each read by any of
/// them; some of the spans lie half over one another. A result hangs on every byte that its item
/// reads and on nothing else. It writes down what each run found changed, and whose results were
/// asked for.
struct MadeUp {
    bytes: Vec<u8>,
    first: Vec<u8>,
    items: Items,
    /// Two words that a fact ties: with one of the two alone, or with one twice in this list, the
    /// unit is not taken.
    tied: Vec<(Span, Span)>,
    /// Words that move what an item reads or gives, of the one item or of all.
    moves: Vec<(Span, Option<usize>)>,
    /// A fault: the item's result follows a byte that no item but others go by, and where a word is
    /// named only while that one is the step's own: it leads there.
    leak: Option<(Span, usize, Option<Span>)>,
    /// The leaked byte, once it is another, makes the result no number: a check that lets such a
    /// result through would miss it.
    no_number: bool,
    /// Of each run that is no planted fault's: the bytes that were others, and then the items whose
    /// results were read.
    runs: Vec<(Vec<bool>, Vec<bool>)>,
    planted: bool,
    asked: bool,
}

const GIVES: u64 = 0x200;

impl MadeUp {
    fn changed(&self, x: &Span) -> bool {
        self.bytes[places(*x)] != self.first[places(*x)]
    }

    /// Whether `words` hold another value for `x` than the step does.
    fn other(&self, words: &[Piece], x: &Span) -> bool {
        words
            .iter()
            .any(|w| w.0 == *x && w.1[..] != self.first[places(*x)])
    }

    /// Whether the words that are others now, by `is`, break a fact.
    fn breaks(&self, is: impl Fn(&Span) -> bool) -> bool {
        self.tied
            .iter()
            .any(|(a, b)| if a == b { is(a) } else { is(a) != is(b) })
    }
}

impl Unit for MadeUp {
    fn put(&mut self, x: &[Piece]) -> Result<(), String> {
        x.iter()
            .for_each(|(s, b)| self.bytes[places(*s)].copy_from_slice(b));
        Ok(())
    }

    fn get(&mut self, x: &[Span]) -> Result<Vec<Piece>, String> {
        if let Some(run) = self.runs.last_mut().filter(|_| self.asked) {
            let of = |i: usize| {
                x.iter()
                    .any(|s| s.at <= row(GIVES, i).at && row(GIVES, i).end() <= s.end())
            };
            run.1 = (0..self.items.gives.len()).map(of).collect();
            self.asked = false;
        }
        Ok(x.iter()
            .map(|s| (*s, self.bytes[places(*s)].to_vec()))
            .collect())
    }

    /// With its pointer moved each result is wrong by itself and not by a row that it reads, so
    /// each row is a witness, the last one too.
    fn moved_by(&self) -> isize {
        0
    }

    fn run(&mut self, moved: bool) -> Result<Ran, String> {
        let is: Vec<bool> = self
            .bytes
            .iter()
            .zip(&self.first)
            .take(places(row(GIVES, 0)).start)
            .map(|(a, b)| a != b)
            .collect();
        assert!(
            moved || !self.breaks(|x| self.changed(x)),
            "a mix that breaks a fact was launched"
        );
        self.asked = !moved;
        if !moved {
            self.runs.push((is, vec![]));
        }
        for i in 0..self.items.gives.len() {
            let from = (0..=i)
                .rev()
                .take_while(|j| *j == i || self.items.on[*j + 1])
                .last()
                .expect("itself");
            // With its pointer moved each result is another one, alike in every run: so the fault
            // is not idle, and the check lays no result by hand after it, which would be a run of
            // all items.
            let mut sum = 0x811c_9dc5u32 ^ u32::from(moved);
            for x in (from..=i).flat_map(|j| {
                self.items.words[j]
                    .iter()
                    .map(|w| w.0)
                    .chain(pieces(&self.items, j))
            }) {
                self.bytes[places(x)]
                    .iter()
                    .for_each(|b| sum = (sum ^ u32::from(*b)).wrapping_mul(0x0100_0193));
            }
            if let Some((x, _, through)) = self.leak.filter(|l| l.1 == i) {
                // After a changed word it finds the same number elsewhere, so that this change
                // shows nothing.
                let found = if through.is_some_and(|w| self.changed(&w)) {
                    &self.first
                } else {
                    &self.bytes
                };
                found[places(x)]
                    .iter()
                    .for_each(|b| sum = (sum ^ u32::from(*b)).wrapping_mul(0x0100_0193));
            }
            let spoilt = self.leak.is_some_and(|(x, j, through)| {
                self.no_number
                    && j == i
                    && self.changed(&x)
                    && !through.is_some_and(|w| self.changed(&w))
            });
            // A number of small size, so that it is finite and no two are taken for one.
            let y = if spoilt {
                f32::NAN
            } else {
                f32::from_bits(0x3f80_0000 | sum & 0x7f_ffff)
            };
            self.bytes[places(row(GIVES, i))].copy_from_slice(&y.to_le_bytes());
        }
        Ok(Ran::Whole)
    }

    fn moves(&self) -> bool {
        self.planted
    }

    fn takes(&self, words: &[Piece], _: bool) -> Result<Result<(), &'static str>, String> {
        Ok((!self.breaks(|x| self.other(words, x)))
            .then_some(())
            .ok_or(FACT))
    }

    fn keeps(&self, words: &[Piece], reading: &[bool]) -> Result<(), &'static str> {
        let is = |x: &Span| self.other(words, x);
        let moved = self
            .moves
            .iter()
            .find(|(x, whose)| is(x) && whose.is_none_or(|i| reading[i]));
        moved.map_or(Ok(()), |x| {
            Err(if x.1.is_none() { NO_ITEMS } else { MOVES })
        })
    }
}

/// A unit by `seed`, and the bytes that it reads and that no item goes by.
fn made_up(seed: u64) -> (MadeUp, Vec<Span>) {
    let mut c = Chance(seed);
    let n = 2 + c.below(5);
    let bytes: Vec<u8> = (0..END)
        .map(|b| {
            if b < 0x200 {
                1 + small(c.below(100)).to_le_bytes()[0]
            } else {
                0
            }
        })
        .collect();
    // Few values, so that some places have one.
    let mut first = bytes;
    let slots: Vec<Span> = (0..12).map(|k| span(8 * k)).collect();
    for x in &slots {
        // Another in each byte.
        let value = (7 + small(c.below(4))) * 0x0101_0101;
        first[places(*x)].copy_from_slice(&value.to_le_bytes());
    }
    let mut words = vec![vec![]; n];
    let used = 4 + c.below(9);
    for (k, x) in slots.iter().enumerate().take(used) {
        // One place, or two; whoever goes by the word.
        let place = |c: &mut Chance| {
            let kind = [
                IndexWordUse::Cell,
                IndexWordUse::Index,
                IndexWordUse::Index,
                IndexWordUse::Guard,
            ][c.below(4)];
            let of = if c.once_in(5) {
                PortSide::Output(0)
            } else {
                PortSide::Input(c.below(2))
            };
            (
                IndexWords {
                    of,
                    kind,
                    word: c.below(2),
                },
                k % 3,
            )
        };
        let mut at = vec![place(&mut c)];
        if c.once_in(3) {
            at.push(place(&mut c));
        }
        let shared = c.below(3);
        let owner = c.below(n);
        for (i, w) in words.iter_mut().enumerate() {
            if i == owner || shared == 1 && c.once_in(2) || shared == 2 && c.once_in(4) {
                w.extend(at.iter().map(|p: &Place| (*x, *p)));
            }
        }
    }
    let mut reads = vec![vec![]; n];
    let numbers: Vec<Span> = (0..10).map(|k| span(0x100 + 8 * k)).collect();
    for x in numbers.iter().take(c.below(11)) {
        let (shared, owner) = (c.below(3), c.below(n));
        for (i, r) in reads.iter_mut().enumerate() {
            if i == owner || shared == 1 && c.once_in(2) {
                r.push(*x);
            }
        }
    }
    // A number that lies half over a word, read by one item, and perhaps one that a run may change.
    let mut half = vec![];
    if c.once_in(3) {
        let x = Span {
            gpu: 0,
            at: 8 * c.below(used) as u64 + 2,
            bytes: 4,
        };
        reads[c.below(n)].push(x);
        half.extend(c.once_in(2).then_some(x));
    }
    words.iter_mut().for_each(|w| {
        w.sort_unstable();
        w.dedup();
    });
    let any = |c: &mut Chance| slots[c.below(slots.len())];
    let tied = (0..c.below(3))
        .map(|_| {
            if c.once_in(2) {
                let x = any(&mut c);
                (x, x)
            } else {
                (any(&mut c), any(&mut c))
            }
        })
        .collect();
    let moves = (0..c.below(3))
        .map(|_| (any(&mut c), (!c.once_in(3)).then(|| c.below(n))))
        .collect();
    let chained = c.once_in(4);
    let request = c.once_in(3).then(|| {
        let mut r = 0;
        (0..n)
            .map(|i| {
                r += usize::from(i > 0 && c.once_in(2));
                r
            })
            .collect()
    });
    let all: Vec<Span> = reads
        .iter()
        .flatten()
        .copied()
        .filter(|x| numbers.contains(x) || half.contains(x))
        .collect();
    let mut items = Items {
        gives: (0..n)
            .map(|i| vec![(row(GIVES, i), Some(Stored::F32))])
            .collect(),
        on: (0..n).map(|i| i > 0 && chained && !c.once_in(3)).collect(),
        request,
        numbers: BTreeMap::from([(Stored::F32, joined(all))]),
        // A made word beside the others, that nobody may change.
        left: if c.once_in(5) {
            BTreeMap::from([("index words".into(), vec![span(0x1e0)])])
        } else {
            BTreeMap::new()
        },
        words,
        reads: reads.iter().map(|r| in_strips(r, 8)).collect(),
        ..Items::default()
    };
    // Blocks of a chain that are multiplied at once: up to where a later item may spoil one.
    if chained && c.once_in(2) {
        let end = |i: usize| {
            (i + 1..n)
                .take_while(|j| items.on[*j])
                .last()
                .map_or(i + 1, |j| j + 1)
        };
        items.until = (0..n).map(|i| i + 1 + c.below(end(i) - i)).collect();
    }
    let nobodys = if c.once_in(3) {
        vec![span(0x1f0)]
    } else {
        vec![]
    };
    // A table of all these words, of which some entries are nobody's; and what no port names.
    let entries: Vec<Span> = slots[used..].to_vec();
    if c.once_in(2) && !entries.is_empty() {
        let of = items
            .words
            .iter()
            .map(|w| w.iter().map(|x| x.0).collect())
            .collect();
        let name = items
            .words
            .iter()
            .flatten()
            .next()
            .map(|x| x.1 .0)
            .expect("a word");
        items.idle.push(Idle {
            name,
            width: 4,
            entries,
            of,
        });
    }
    if c.once_in(3) {
        items.nameless.push((span(0x1d8), [0xff, 0x7b]));
    }
    // What nobody goes by lies in an uploaded table, with a word of an item there or without one,
    // and a fact may hold it.
    let mut tied: Vec<(Span, Span)> = tied;
    if !nobodys.is_empty() && !c.once_in(4) {
        let live = if c.once_in(2) {
            vec![]
        } else {
            vec![items.words.iter().flatten().next().expect("a word").0]
        };
        items.beside.push(Beside {
            entries: nobodys.clone(),
            live,
        });
        tied.extend(c.once_in(3).then(|| (nobodys[0], nobodys[0])));
    }
    let u = MadeUp {
        bytes: first.clone(),
        first,
        items,
        tied,
        moves,
        leak: None,
        no_number: false,
        runs: vec![],
        planted: true,
        asked: false,
    };
    (u, nobodys)
}

/// **What the check says of a unit is what its runs did**, for thousands of units made up by
/// chance, held against a count that shares nothing with it: the unit itself writes down which
/// bytes each run found changed and whose results were read after it. No run changes a byte that a
/// watched item reads, or holds a mix that a fact refuses. A place is told as asked exactly when
/// each word there was another, in some run, beside every item that does not go by it; every other
/// one stands in a line, and so does every other byte that is read.
#[test]
fn the_account_is_what_the_runs_did() {
    let (mut asked, mut open, mut shared, mut chained, mut leaks, mut of_beside) =
        (0, 0, 0, 0, [0, 0], [0, 0]);
    for seed in 0..UNITS {
        let (mut u, nobodys) = made_up(seed);
        let (items, first) = (u.items.clone(), u.first.clone());
        let n = items.gives.len();
        let words: Vec<Span> = items.words.iter().flatten().map(|x| x.0).collect();
        let left: Vec<Span> = items.left.values().flatten().copied().collect();
        // A byte that is read and that no list has.
        let hidden = if seed % 7 == 0 {
            vec![span(0x1e8)]
        } else {
            vec![]
        };
        // The entries of tables that no item goes by, and what no port names.
        let idle: Vec<Span> = items.idle.iter().flat_map(|t| t.entries.clone()).collect();
        let nameless: Vec<Span> = items.nameless.iter().map(|x| x.0).collect();
        let nobodys = [&nobodys[..], &idle, &nameless].concat();
        let read = joined([&words[..], &all_pieces(&items), &left, &nobodys, &hidden].concat());
        let free = joined((0..n).map(|i| row(GIVES, i)).collect());
        let said = ask(&mut u, &items, &read, &nobodys, &free).expect("the check runs");
        assert_eq!(
            u.bytes[..0x200],
            first[..0x200],
            "{seed}: every byte is put back"
        );
        // By the unit's own list. Who reads what: an item's own, and what those it goes on from do.
        let from = |i: usize| {
            (0..=i)
                .rev()
                .take_while(|j| *j == i || items.on[*j + 1])
                .last()
                .expect("itself")
        };
        let has = |i: usize, x: &Span| {
            (from(i)..=i)
                .any(|j| items.words[j].iter().any(|w| w.0 == *x) || pieces(&items, j).contains(x))
        };
        for (is, watched) in u.runs.iter().skip(1) {
            for i in (0..n).filter(|i| watched[*i]) {
                let own = (from(i)..=i)
                    .flat_map(|j| items.words[j].iter().map(|w| w.0).chain(pieces(&items, j)));
                assert!(
                    own.flat_map(places).all(|b| !is[b]),
                    "{seed}: a run changed what the watched item {i} reads"
                );
                let moved = |(x, whose): &(Span, Option<usize>)| {
                    whose.is_none_or(|w| (from(i)..=i).contains(&w))
                        && places(*x).any(|b| is[b])
                        && words.contains(x)
                };
                assert!(
                    !u.moves.iter().any(moved),
                    "{seed}: a run moved what the watched item {i} goes by"
                );
            }
        }
        let Answer::Asked(found) = said else {
            assert!(u.runs.len() < 2, "{seed}: {said:?}");
            continue;
        };
        assert_eq!(found.faults, [""; 0], "{seed}: a right unit");
        // None where every item goes by it; else whether it was asked. The rows of a request count
        // as one.
        let of = |i: usize| items.request.as_ref().map_or(i, |r| r[i]);
        let direct = |i: usize, x: &Span| {
            items.words[i].iter().any(|w| w.0 == *x) || pieces(&items, i).contains(x)
        };
        // Whether item `j` goes by nothing of `x`. What one row alone goes by is no other row's, of
        // its own request either.
        let verdict_of = |x: &Span, j: usize| {
            let by: Vec<usize> = (0..n).filter(|i| direct(*i, x)).collect();
            !has(j, x) && (by.len() == 1 || by.iter().all(|i| of(*i) != of(j)))
        };
        let verdict = |x: &Span| {
            let others: Vec<usize> = (0..n).filter(|j| verdict_of(x, *j)).collect();
            // An entry that no item goes by, or bytes beside the entries, may become the number
            // beside their own, which is another in one byte.
            let once =
                |x: &Span| idle.contains(x) || items.beside.iter().any(|t| t.entries.contains(x));
            let another = |is: &[bool]| {
                if once(x) {
                    places(*x).any(|b| is[b])
                } else {
                    places(*x).all(|b| is[b])
                }
            };
            // Beside an entry that no item goes by the others' numbers are none: a run says nothing
            // of an item that they may spoil.
            let until = |j: usize| {
                if idle.contains(x) {
                    items.until.get(j).copied().unwrap_or(0)
                } else {
                    0
                }
            };
            let read =
                |w: &[bool], k: usize| (k..n).take_while(|l| *l == k || items.on[*l]).any(|l| w[l]);
            let strict = |w: &[bool], j: usize| (j + 1..until(j)).all(|k| read(w, k));
            let was = |j: &usize| {
                u.runs
                    .iter()
                    .skip(1)
                    .any(|(is, w)| w[*j] && strict(w, *j) && another(is))
            };
            (!others.is_empty()).then(|| others.iter().all(was))
        };
        let mut by_place = BTreeMap::<Place, Vec<bool>>::new();
        for (x, place) in items.words.iter().flatten() {
            by_place.entry(*place).or_default().extend(verdict(x));
        }
        let all = |is: &dyn Fn(&Vec<bool>) -> bool| {
            by_place
                .iter()
                .filter(|p| !p.1.is_empty() && is(p.1))
                .map(|p| *p.0)
                .collect()
        };
        let right = index_word_questions(&all(&|v| v.iter().all(|x| *x)));
        let (of_items, of_tables): (Vec<String>, Vec<String>) = found
            .asked
            .iter()
            .cloned()
            .partition(|x| x.starts_with("whole numbers"));
        assert_eq!(of_items, right, "{seed}: asked");
        // Every other place is in some line, and none that is asked.
        let mut told: Vec<String> = vec![];
        for line in found.open.iter().filter(|l| {
            l.starts_with("whole numbers of input") || l.starts_with("whole numbers of output")
        }) {
            let (name, why) = line.split_once(": ").expect("a reason");
            assert!(!why.is_empty());
            // The line itself says where no request has two rows.
            let one = items
                .request
                .as_ref()
                .is_some_and(|r| (1..n).all(|i| r[i] != r[i - 1]));
            assert_eq!(
                why.ends_with(", and each request of the step has one row"),
                one,
                "{seed}: {line}"
            );
            let (table, entries) = name.rsplit_once(", entries ").expect("entries");
            let (a, b) = entries.split_once(" to ").expect("two");
            let [a, b] = [a, b].map(|x| x.parse::<usize>().expect("a number"));
            told.extend((a..=b).map(|e| format!("{table}, entries {e} to {e}")));
            shared += usize::from(why.starts_with("items share"));
        }
        told.sort_unstable();
        told.dedup();
        let not: std::collections::BTreeSet<Place> = all(&|v| !v.iter().all(|x| *x));
        let mut want: Vec<String> = not
            .iter()
            .flat_map(|p| index_word_questions(&[*p].into()))
            .collect();
        want.sort_unstable();
        assert_eq!(told, want, "{seed}: told");
        // And the numbers, and the bytes that no item goes by, that an earlier unit made, and that
        // nobody named.
        let mut numbers: Vec<Span> = all_pieces(&items)
            .into_iter()
            .filter(|x| {
                items.numbers[&Stored::F32]
                    .iter()
                    .any(|y| y.at <= x.at && x.end() <= y.end())
            })
            .collect();
        numbers.sort_unstable();
        numbers.dedup();
        let bytes = |s: &[Span]| ranges::bytes(&joined(s.to_vec()));
        let not = numbers
            .iter()
            .filter(|x| verdict(x) == Some(false))
            .copied();
        // Those that no run changed only beside earlier items of a chain that one which reads them
        // ends.
        let in_its_chain = |x: &Span| {
            let left = |j: &usize| {
                let changed = |(is, w): &(Vec<bool>, Vec<bool>)| w[*j] && places(*x).all(|b| is[b]);
                verdict_of(x, *j) && !u.runs.iter().skip(1).any(changed)
            };
            (0..n)
                .filter(left)
                .all(|j| (0..n).any(|i| direct(i, x) && from(i) == from(j)))
        };
        let (later, not): (Vec<Span>, Vec<Span>) = not.partition(in_its_chain);
        chained += usize::from(!later.is_empty());
        let known = joined([&words[..], &numbers, &left].concat());
        let extra = nobodys.clone();
        let nobodys = ranges::without(&joined(nobodys), &known);
        let unasked = 4 * idle.iter().filter(|x| verdict(x) == Some(false)).count() as u64;
        assert_eq!(
            of_tables.iter().any(|x| x.starts_with("entries")),
            !idle.is_empty() && unasked == 0,
            "{seed}: {of_tables:?}"
        );
        let of_nameless = "what the launches may read, or lies beside the tables";
        assert_eq!(
            of_tables.iter().any(|x| x.starts_with(of_nameless)),
            !nameless.is_empty(),
            "{seed}: {of_tables:?}"
        );
        // Of a table that the step uploads the bytes in no entry are asked, but where a fact holds
        // them; those of no such table are not.
        let of_nobody = "what the launches may read, and this check found no item to go by it";
        let beside: Vec<Span> = items
            .beside
            .iter()
            .flat_map(|t| t.entries.clone())
            .collect();
        let held = beside.iter().any(|x| u.tied.contains(&(*x, *x)));
        let lines: Vec<&String> = of_tables
            .iter()
            .filter(|x| x.starts_with(of_nobody))
            .collect();
        assert_eq!(
            lines.len(),
            usize::from(!beside.is_empty() && !held),
            "{seed}: {of_tables:?}"
        );
        for x in &beside {
            assert_eq!(verdict(x), Some(!held), "{seed}: {x:?}");
        }
        let fixed = found
            .open
            .contains(&format!("{of_nobody}: {FACT}, 4 bytes"));
        assert_eq!(fixed, held, "{seed}: {:?}", found.open);
        of_beside[usize::from(held)] += usize::from(!beside.is_empty());
        // A line for each reason, and together they are the entries that were not asked.
        let of_line = |l: &String| {
            l.rsplit_once(", ")?
                .1
                .strip_suffix(" bytes")?
                .parse::<u64>()
                .ok()
        };
        let lines = found
            .open
            .iter()
            .filter(|l| l.starts_with("entries that no item goes by"));
        assert_eq!(
            lines.map(|l| of_line(l).expect("a count")).sum::<u64>(),
            unasked,
            "{seed}: {:?}",
            found.open
        );
        let named = joined([&idle[..], &nameless].concat());
        let rest = ranges::without(&read, &joined([&known[..], &nobodys].concat()));
        for (what, is) in [
            ("numbers that items share", bytes(&not)),
            (LATER, bytes(&later)),
            (
                of_nobody,
                if beside.is_empty() || held {
                    bytes(&ranges::without(&nobodys, &named))
                } else {
                    0
                },
            ),
            ("whole numbers of other items", bytes(&left)),
            (
                "what the unit reads, and this check has no name for",
                bytes(&rest),
            ),
        ] {
            let lines: Vec<&String> = found.open.iter().filter(|l| l.starts_with(what)).collect();
            assert_eq!(
                lines.len(),
                usize::from(is > 0),
                "{seed}: {what}: {lines:?}"
            );
            assert!(
                lines.iter().all(|l| l.contains(&format!(" {is} bytes"))),
                "{seed}: {what}, {is}: {lines:?}"
            );
        }
        // What is told as asked would have been seen: one such word or number leaks into an item
        // that does not go by it, and the check has to say so.
        let whose = |x: &Span| -> Vec<usize> {
            (0..n)
                .filter(|i| {
                    items.words[*i].iter().any(|w| w.0 == *x) || pieces(&items, *i).contains(x)
                })
                .collect()
        };
        let every = words
            .iter()
            .chain(&numbers)
            .chain(&idle)
            .chain(&nameless)
            .chain(&beside)
            .copied();
        let every: Vec<Span> = every.filter(|x| verdict(x) == Some(true)).collect();
        let mut c = Chance(seed ^ 0xabcd);
        if let Some(x) = (!every.is_empty()).then(|| every[c.below(every.len())]) {
            let into: Vec<usize> = (0..n).filter(|j| verdict_of(&x, *j)).collect();
            // A word of an item that goes by it: a number is found by any, a placing word only
            // while a guard's says so. Two words of ONE kind are changed in one run, and a leak
            // through one of them to the other is not made up here: it could stay hidden, and no
            // contract is known whose word leads to another one of its kind.
            let kind = |w: &Span| {
                let all = items.words.iter().flatten().filter(|y| y.0 == *w);
                all.map(|y| match y.1 .0.kind {
                    IndexWordUse::Cell => 1,
                    IndexWordUse::Index => 2,
                    IndexWordUse::Guard => 3,
                })
                .max()
                .unwrap_or(0)
            };
            let owner = whose(&x).first().map_or(&[][..], |i| &items.words[*i]);
            let before = owner
                .iter()
                .map(|w| w.0)
                .filter(|w| kind(w) > kind(&x))
                .collect::<Vec<_>>();
            let through =
                (!before.is_empty() && c.once_in(2)).then(|| before[c.below(before.len())]);
            let leak = (x, into[c.below(into.len())], through);
            let (mut u, _) = made_up(seed);
            (u.leak, u.no_number) = (Some(leak), c.once_in(2));
            let said = ask(&mut u, &items, &read, &extra, &free).expect("the check runs");
            assert!(
                matches!(&said, Answer::Asked(f) if !f.faults.is_empty()),
                "{seed}: {leak:?} was told as asked: {said:?}"
            );
            leaks[usize::from(through.is_some())] += 1;
        }
        asked += right.len();
        open += want.len();
    }
    println!(
        "{UNITS} units: {asked} lines of places asked, {open} places open, {shared} lines of shared ones, {chained} units with numbers of a chain; {leaks:?} leaks, straight and through a word"
    );
    assert!(
        asked > 1000 && open > 1000 && shared > 100 && chained > 50,
        "{asked} {open} {shared} {chained}"
    );
    assert!(leaks.iter().all(|l| *l > 500), "{leaks:?}");
    assert!(of_beside.iter().all(|x| *x > 100), "{of_beside:?}");
}

/// How many units are made up: some seconds.
const UNITS: u64 = 4000;

/// Requests of some rows each, and for each a state that its first row starts from: a row's result
/// is all that came before it in its request, and itself.
struct Chains {
    bytes: Vec<u8>,
    rows: Vec<usize>,
    /// The request that starts from the state of the one before it.
    takes_the_one_before: Option<usize>,
}

impl Chains {
    /// Where the rows, the states and the results begin.
    fn parts(rows: &[usize]) -> [u64; 4] {
        let (n, m) = (4 * rows.iter().sum::<usize>() as u64, 4 * rows.len() as u64);
        [0, n, n + m, 2 * n + m]
    }

    fn new(rows: &[usize], takes_the_one_before: Option<usize>) -> Chains {
        let mut u = Chains {
            bytes: vec![],
            rows: rows.to_vec(),
            takes_the_one_before,
        };
        let numbers = Chains::parts(rows)[2] / 4;
        u.bytes = (0..numbers)
            .flat_map(|i| (1.0 + (i * 37 % 61) as f32 / 8.0).to_le_bytes())
            .collect();
        u.bytes.resize(to_usize(Chains::parts(rows)[3]), 0);
        // What stands there after a step: the right results.
        let wrong = u.takes_the_one_before.take();
        assert_eq!(u.run(false), Ok(Ran::Whole));
        u.takes_the_one_before = wrong;
        u
    }

    fn items(&self) -> Items {
        let [x, state, y, _] = Chains::parts(&self.rows);
        let (mut on, mut reads) = (vec![], vec![]);
        for (r, rows) in self.rows.iter().enumerate() {
            for i in 0..*rows {
                let own = span(x + 4 * on.len() as u64);
                on.push(i > 0);
                let first = (i == 0).then(|| span(state + 4 * r as u64));
                reads.push(
                    [own]
                        .into_iter()
                        .chain(first)
                        .map(Strip::from)
                        .collect::<Vec<_>>(),
                );
            }
        }
        let n = on.len() as u64;
        Items {
            gives: (0..n)
                .map(|i| vec![(span(y + 4 * i), Some(Stored::F32))])
                .collect(),
            on,
            numbers: BTreeMap::from([(
                Stored::F32,
                vec![Span {
                    gpu: 0,
                    at: x,
                    bytes: y - x,
                }],
            )]),
            words: vec![vec![]; to_usize(n)],
            reads,
            ..Items::default()
        }
    }

    fn asked(rows: &[usize], takes_the_one_before: Option<usize>) -> Found {
        let mut u = Chains::new(rows, takes_the_one_before);
        let (items, [x, _, y, end]) = (u.items(), Chains::parts(rows));
        let (read, free) = (
            Span {
                gpu: 0,
                at: x,
                bytes: y - x,
            },
            Span {
                gpu: 0,
                at: y,
                bytes: end - y,
            },
        );
        let said = ask(&mut u, &items, &[read], &[], &[free]).expect("the check runs");
        let Answer::Asked(found) = said else {
            panic!("{said:?}")
        };
        found
    }
}

fn to_usize(x: u64) -> usize {
    usize::try_from(x).expect("small")
}

impl Unit for Chains {
    fn put(&mut self, x: &[Piece]) -> Result<(), String> {
        x.iter()
            .for_each(|(s, b)| self.bytes[places(*s)].copy_from_slice(b));
        Ok(())
    }

    fn get(&mut self, x: &[Span]) -> Result<Vec<Piece>, String> {
        Ok(x.iter()
            .map(|s| (*s, self.bytes[places(*s)].to_vec()))
            .collect())
    }

    fn run(&mut self, _: bool) -> Result<Ran, String> {
        let [x, state, y, _] = Chains::parts(&self.rows);
        let at = |u: &Self, at: u64| {
            f32::from_le_bytes(u.bytes[places(span(at))].try_into().expect("four"))
        };
        let mut row = 0;
        for (r, rows) in self.rows.clone().into_iter().enumerate() {
            let from = r - usize::from(self.takes_the_one_before == Some(r));
            let mut sum = at(self, state + 4 * from as u64);
            for _ in 0..rows {
                sum = sum * 0.5 + at(self, x + 4 * row);
                self.bytes[places(span(y + 4 * row))].copy_from_slice(&sum.to_le_bytes());
                row += 1;
            }
        }
        Ok(Ran::Whole)
    }

    fn moves(&self) -> bool {
        false
    }

    fn takes(&self, _: &[Piece], _: bool) -> Result<Result<(), &'static str>, String> {
        Ok(Ok(()))
    }

    fn keeps(&self, _: &[Piece], _: &[bool]) -> Result<(), &'static str> {
        Ok(())
    }
}

/// **The state that a long run of rows starts from is another's in some run**: a kernel that starts
/// one request from the state of the long one before it is told by that request's first row, and
/// for a right one nothing is left that items share.
#[test]
fn a_state_of_the_request_before_is_told_after_a_long_run() {
    for rows in [vec![40, 6], vec![40, 36, 5], vec![1, 70, 1, 33]] {
        let right = Chains::asked(&rows, None);
        assert!(
            right.faults.is_empty() && right.missed.is_empty(),
            "{rows:?}: {right:?}"
        );
        assert!(
            !right.open.iter().any(|x| x.starts_with(NUMBERS)),
            "{rows:?}: {:?}",
            right.open
        );
        // That an earlier row of the chain takes a later one's number is not asked here, and told
        // by a name of its own.
        assert!(
            right.open.iter().any(|x| x.starts_with(LATER)),
            "{rows:?}: {:?}",
            right.open
        );
        for r in 1..rows.len() {
            let first: usize = rows[..r].iter().sum();
            let faults = Chains::asked(&rows, Some(r)).faults;
            assert!(
                faults
                    .iter()
                    .any(|f| f.starts_with(&format!("item {first} at "))),
                "{rows:?}, {r}: {faults:?}"
            );
            // By the rows' numbers alone each run watches some row of the 40, of the 36, of the 70:
            // none of these is told so.
            let n: usize = rows.iter().sum();
            let before = first - rows[r - 1]..first;
            let alone = fills::watches(n)
                .iter()
                .any(|w| w[first] && !w[before.clone()].contains(&true));
            assert_eq!(
                alone,
                rows[r - 1] == 1,
                "{rows:?}, {r}: what the check saw without the chains"
            );
        }
    }
}
