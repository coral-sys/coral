//! **The question of the notes by processor, on host memory**: a launch that notes as FlashInfer's
//! rule for a prompt does is clean, whatever processors its blocks run on, and one with a single
//! wrong note is told by it, though its results are right. No GPU and no kernel is here; the check
//! runs on a card through the engine part.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test: it fails loudly"
)]

#[path = "graph_order/home.rs"]
#[allow(
    dead_code,
    reason = "the comparison of a round is tested in graph_home.rs"
)]
mod home;
#[path = "graph_order/engine/memory.rs"]
#[allow(
    dead_code,
    reason = "its other questions are tested in engine_memory.rs"
)]
mod memory;
#[path = "graph_order/engine/notes.rs"]
mod notes;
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

use home::MAP;
use memory::{ask as ask_memory, Edit, Held, Unit, R};
use notes::{ask, right, Notes, NONE_DUE, NOTES, PLANTED};
use coral_oracle::questions::question;
use own::Ran;
use ranges::Span;

/// The processors of the made-up GPU, and those that a run's blocks meet.
const PROCESSORS: usize = 6;
const X: usize = 0;
const Y: usize = 64;
const MAPS: usize = 256;
const LOADS: usize = MAPS + PROCESSORS * MAP;
const END: usize = LOADS + 2 * PROCESSORS * MAP;
/// The addresses that the launch is given: of the outputs, the keys and the values.
const GIVEN: [u64; 3] = [0x7000_1000, 0x7000_2000, 0x7000_3000];
/// The runs' ends: the second ends inside a block of 64 rows.
const ENDS: [u32; 2] = [64, 164];

/// What the launch does wrong with its notes. Its results are right in each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Wrong {
    Nothing,
    /// The last run's length reaches to the end of its block: the outputs of rows that no request
    /// has are written too.
    ToTheBlocksEnd,
    /// No length is stored: the launch's own map has the rows of the whole step there.
    NoLength,
    /// The keys' map has the values' address.
    OtherKind,
    /// A word between the address and the length.
    Word,
    /// The first half of what a kernel stores, and no more.
    Half,
    /// A byte after what a kernel stores.
    After,
    /// All maps of a run have another word than those of the run before: each run by itself looks
    /// right.
    EachRun,
    /// The values' maps are not stored in one run.
    NotOnce,
}

struct Host {
    bytes: Vec<u8>,
    wrong: Wrong,
    ends: Vec<u32>,
    runs: usize,
}

fn span(at: usize, bytes: usize) -> Span {
    Span {
        gpu: 0,
        at: at as u64,
        bytes: bytes as u64,
    }
}

fn to_usize(x: u64) -> usize {
    usize::try_from(x).unwrap()
}

impl Host {
    fn new(wrong: Wrong) -> Host {
        Host {
            bytes: (0..=250).cycle().take(END).collect(),
            wrong,
            ends: ENDS.to_vec(),
            runs: 0,
        }
    }

    fn notes(&self) -> Vec<Notes> {
        let one = |name: &str, at, bytes, own: &[u64]| Notes {
            name: name.into(),
            at: span(at, bytes),
            own: own.iter().map(|x| vec![*x]).collect(),
            from: 0,
            ends: self.ends.clone(),
        };
        vec![
            one("maps", MAPS, LOADS - MAPS, &GIVEN[..1]),
            one("load_maps", LOADS, END - LOADS, &GIVEN[1..]),
        ]
    }

    /// The maps that a block on the processor `on` stores for the run that ends at `end`.
    fn note(&mut self, on: usize, end: u32) {
        let last = Some(&end) == self.ends.last();
        for (kind, at) in [
            MAPS + on * MAP,
            LOADS + 2 * on * MAP,
            LOADS + (2 * on + 1) * MAP,
        ]
        .into_iter()
        .enumerate()
        {
            let mut map = [0x10; 64];
            map[8] = u8::try_from(kind).unwrap();
            map[..8].copy_from_slice(&GIVEN[kind].to_le_bytes());
            map[36..40].copy_from_slice(&(end - 1).to_le_bytes());
            match self.wrong {
                Wrong::ToTheBlocksEnd if last && kind == 0 => {
                    map[36..40].copy_from_slice(&(end.next_multiple_of(64) - 1).to_le_bytes());
                }
                Wrong::NoLength if kind == 0 => map[36..40].copy_from_slice(&4095u32.to_le_bytes()),
                Wrong::OtherKind if kind == 1 => map[..8].copy_from_slice(&GIVEN[2].to_le_bytes()),
                // On one processor of two: a word that all maps have is taken for the launch's own.
                Wrong::Word if kind == 1 && on.is_multiple_of(2) => map[20] ^= 1,
                Wrong::EachRun => map[20] = u8::try_from(self.runs).unwrap(),
                Wrong::NotOnce if kind == 2 && self.runs == 2 => continue,
                _ => {}
            }
            let stored = if self.wrong == Wrong::Half && kind == 0 {
                32
            } else {
                64
            };
            self.bytes[at..at + stored].copy_from_slice(&map[..stored]);
            if self.wrong == Wrong::After && kind == 2 {
                self.bytes[at + 100] ^= 1;
            }
        }
    }
}

impl Unit for Host {
    fn name(&self) -> String {
        format!("{:?}", self.wrong)
    }
    fn claims_each_byte(&self) -> bool {
        true
    }
    fn launches(&self) -> usize {
        1
    }
    fn held(&self) -> Vec<(Held, String, Span)> {
        vec![(Held::Storage, "storage".into(), span(X, END))]
    }
    fn inputs(&self) -> Vec<Span> {
        vec![span(X, 64)]
    }
    fn outputs(&self) -> Vec<Span> {
        vec![span(Y, 64)]
    }
    fn may_write(&self) -> Vec<Span> {
        vec![span(Y, 64), span(MAPS, END - MAPS)]
    }
    fn unnamed(&self) -> Vec<Span> {
        vec![]
    }
    fn own_pages(&self) -> R<Vec<Span>> {
        Ok(vec![])
    }
    fn uploaded(&self) -> Vec<Span> {
        vec![]
    }
    /// In pieces, as a GPU gives them.
    fn get_each(&mut self, x: &[Span], f: &mut dyn FnMut(Span, &[u8]) -> R<()>) -> R<()> {
        for s in x {
            for at in (to_usize(s.at)..to_usize(s.end())).step_by(100) {
                let n = 100.min(to_usize(s.end()) - at);
                f(span(at, n), &self.bytes[at..at + n])?;
            }
        }
        Ok(())
    }
    fn put(&mut self, _: usize, at: u64, bytes: &[u8]) -> R<()> {
        self.bytes[to_usize(at)..][..bytes.len()].copy_from_slice(bytes);
        Ok(())
    }
    fn fill(&mut self, x: &[Span], byte: u8) -> R<()> {
        x.iter()
            .for_each(|s| self.bytes[to_usize(s.at)..to_usize(s.end())].fill(byte));
        Ok(())
    }
    fn fill_local(&mut self, _: u8) -> R<bool> {
        Ok(true)
    }
    fn run(&mut self, _: Option<Edit>) -> R<Ran> {
        self.runs += 1;
        self.bytes.copy_within(X..X + 64, Y);
        // Three heads' last blocks, on other processors in each run.
        let end = *self.ends.last().unwrap();
        (1..4).for_each(|head| self.note((2 * self.runs + head) % PROCESSORS, end));
        Ok(Ran::Whole)
    }
}

/// **A right launch is clean, and its memory is put back**; the planted faults of the rule are
/// told.
#[test]
fn a_launch_that_notes_as_it_should_is_clean() {
    let mut u = Host::new(Wrong::Nothing);
    let (before, all) = (u.bytes.clone(), u.notes());
    let found = ask(&mut u, &all).expect("asked");
    assert_eq!(found.faults, [""; 0]);
    assert!(found.stored >= 3 * 3 * 2, "{found:?}");
    assert_eq!(u.runs, 3);
    assert!(u.bytes == before, "the memory is put back");
    for x in &all {
        assert!(x.is_due());
        x.planted().expect("each planted fault is told");
    }
}

/// **The length after the last run's end is planted in every step**, also where all runs fill their
/// blocks, and where the step's rows are whole blocks though the last run's are not.
#[test]
fn a_length_too_far_is_planted_whatever_the_ends() {
    for ends in [
        vec![30],
        vec![64],
        vec![64, 192],
        vec![30, 512],
        vec![32, 64],
    ] {
        let u = Host {
            ends,
            ..Host::new(Wrong::Nothing)
        };
        u.notes()
            .iter()
            .for_each(|x| x.planted().expect("each planted fault is told"));
    }
}

/// **Only a step whose maps were looked at answers for one that stores none**: the line of the
/// planted faults has another name than the open question.
#[test]
fn a_planted_note_closes_no_open_question() {
    assert_eq!(question(NONE_DUE), question(&right(18)));
    assert_eq!(question(NONE_DUE), NOTES);
    assert_ne!(question(NONE_DUE), question(PLANTED));
}

/// **Each wrong note is told by its place and by nothing else**: the other questions of the memory
/// check find the unit clean.
#[test]
fn each_wrong_note_is_told_though_the_results_are_right() {
    let own = "is neither as it was nor the launch's";
    for (wrong, buffer, what, times) in [
        (Wrong::ToTheBlocksEnd, "maps", "byte 36 of", 3),
        (Wrong::NoLength, "maps", "byte 36 of", 3),
        (Wrong::OtherKind, "load_maps", "byte 0 of", 3),
        (Wrong::Word, "load_maps", own, 3),
        (Wrong::Half, "maps", own, 3),
        (Wrong::After, "load_maps", "byte 100 of", 3),
        (
            Wrong::EachRun,
            "",
            "is another one than behind the first fill",
            6,
        ),
        (
            Wrong::NotOnce,
            "load_maps",
            "no map of kind 1, and a run ends inside a block",
            1,
        ),
    ] {
        let mut u = Host::new(wrong);
        let all = u.notes();
        let found = ask(&mut u, &all).expect("asked").faults;
        assert_eq!(found.len(), times, "{wrong:?}: {found:#?}");
        for f in &found {
            assert!(
                f.starts_with(&format!("{NOTES}: {buffer}")) && f.contains(what),
                "{wrong:?}: {f}"
            );
        }
        assert!(
            ask_memory(&mut Host::new(wrong)).expect("asked").is_clean(),
            "{wrong:?}: only the notes tell it"
        );
    }
}

/// **Where no run ends inside a block none is due**: a launch that stores one all the same is told.
#[test]
fn a_note_that_no_run_needs_is_told() {
    let mut u = Host {
        ends: vec![64, 192],
        ..Host::new(Wrong::Nothing)
    };
    let all = u.notes();
    assert!(!all[0].is_due());
    let found = ask(&mut u, &all).expect("asked").faults;
    assert_eq!(found.len(), 3 * 3, "{found:#?}");
    assert!(found
        .iter()
        .all(|f| f.contains("and no run ends inside a block")));
}

/// **An input is no place for notes**: nothing fills it before a run, so what stands there says
/// nothing.
#[test]
fn a_buffer_that_takes_no_fill_is_refused() {
    let mut u = Host::new(Wrong::Nothing);
    let mut all = u.notes();
    all[0].at = span(X, MAP);
    assert!(ask(&mut u, &all)
        .unwrap_err()
        .contains("takes no fill before a run"));
}
