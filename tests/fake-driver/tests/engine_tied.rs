//! **A port whose word goes with another table's** (`graph_order/engine/tied.rs`, and the values'
//! check over such a unit), as in the first operator of a model whose requests have auxiliary
//! inputs: a row's word says which row of a table or of an auxiliary input it is, and the kernel is
//! given another word, `at[t] = word[t] + 4 * unit[t]`, by which it counts through all kept values.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout,
    clippy::unwrap_used,
    reason = "tests"
)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "lengths and words of a pretend card, some thousand at most"
)]
#![allow(dead_code, reason = "the check's files are taken in whole")]
#[path = "graph_order/engine/coded.rs"]
mod coded;
#[path = "graph_order/engine/largest.rs"]
mod largest;
#[path = "graph_order/engine/ranges.rs"]
mod ranges;
#[path = "graph_order/engine/tied.rs"]
mod tied;
#[path = "graph_order/engine/values.rs"]
mod values;

use coral_oracle::fused::UnitStep;
use coral_oracle::judge::stored::Elem;
use coral_oracle::oracle::OpArg::Input;
use coral_plan_ir::data::{
    AffineData, ArgData, AssertData, CellData, ContractData, EventData, FamilyData, LaunchData,
    LinearData, PinData, PortData, VarData, ViewData, WordData,
};
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_spec::model::value::WordKindData;
use largest::largest;
use ranges::Span;
use tied::{by_facts_alone, meet, place, reach, rules, tied_somehow, Rule, Says, Step};
use values::tape::{Player, Recorder};
use values::{check, Out, Port, Said, Shape, Stop, Tie, Tied, Unit};

type R<T> = Result<T, String>;

// The words of the vocabulary and the kept values.
const VOCAB: usize = 64;
const UNITS: usize = 3;
/// The number that a word's row is scaled by.
const SCALE: (u64, u64) = (3, 2);

/// What the kernel or the check does wrong.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Wrong {
    Nothing,
    /// The check is not told that `at` goes with the word.
    NotTied,
    /// It is told, and what it writes there is one off.
    OneOff,
    /// The kernel takes the rows of the first kept value, whichever is the row's own.
    FirstUnit,
    /// It does so from the store's last place on, and is right on every place before it.
    FromTheLastPlace,
    /// Between the first [`ENDS`] rows and the last ones two rows beside each other take each
    /// other's word.
    TheNeighboursWord,
}

/// **The sizes of a unit**, whose live rows are two words, then `each` rows of one value, then as
/// many of another, beside them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Sizes {
    /// The numbers of a row.
    width: usize,
    /// The rows of a value.
    places: usize,
    /// Those of them that are live, of each value.
    each: usize,
    /// On which places of the store the two values are.
    on: [usize; 2],
}

/// How many rows at each end of a step the wrong kernel of [`Wrong::TheNeighboursWord`] has right:
/// more than the ends at which the step's own words are asked in any case.
const ENDS: usize = 8;

/// A few rows: each value has fewer live ones than the made rows are. A row is long enough for 64
/// of them to hold every pattern of 16 bits: with 8 numbers a row that takes 8,192 rows, a few in
/// each run.
const FEW: Sizes = Sizes {
    width: 1024,
    places: 4,
    each: 3,
    on: [2, 1],
};

/// **Two whole values of rows as long as a model's**: 16 made rows bring numbers, 3 by their place
/// and 13 with every pattern of 16 bits, and each value has 32 live ones. All rows of a value read
/// the same memory, so the numbers that stand there are those of one made row, and only at the
/// border between the two values does the next row have others.
const WHOLE: Sizes = Sizes {
    width: 5376,
    places: 32,
    each: 32,
    on: [2, 1],
};

impl Sizes {
    /// The live rows.
    fn rows(self) -> usize {
        2 + 2 * self.each
    }

    /// The value that a row reads.
    fn unit_of(self, row: usize) -> Option<usize> {
        self.on.get(row.checked_sub(2)? / self.each).copied()
    }

    // Where each table begins: `at`, the table, the kept values, the results, and the end. The
    // words stand first.
    fn table_offset(self) -> usize {
        4 * self.rows()
    }

    fn table(self) -> usize {
        2 * self.table_offset()
    }

    fn kept(self) -> usize {
        self.table() + 2 * VOCAB * self.width
    }

    fn out(self) -> usize {
        self.kept() + 2 * UNITS * self.places * self.width
    }

    fn end(self) -> usize {
        self.out() + 2 * self.rows() * self.width
    }
}

struct Host {
    bytes: Vec<u8>,
    wrong: Wrong,
    is: Sizes,
}

fn span(at: usize, bytes: usize) -> Span {
    Span {
        gpu: 0,
        at: at as u64,
        bytes: bytes as u64,
    }
}

impl Host {
    fn new(wrong: Wrong, is: Sizes) -> Host {
        let mut h = Host {
            bytes: vec![0; is.end()],
            wrong,
            is,
        };
        for t in 0..is.rows() {
            let word = is.unit_of(t).map_or(7 * t + 1, |_| VOCAB + t % is.places);
            h.set_word(t, word as i32);
            h.set_word(
                is.rows() + t,
                (word + is.places * is.unit_of(t).unwrap_or(0)) as i32,
            );
        }
        for i in 0..(is.out() - is.table()) / 2 {
            let x = Elem::Bf16.encode(((i * 37 + 11) % 101) as f64 - 50.0);
            h.bytes[is.table() + 2 * i..][..2].copy_from_slice(&x);
        }
        h
    }

    fn word(&self, i: usize) -> i32 {
        i32::from_le_bytes(self.bytes[4 * i..][..4].try_into().unwrap())
    }

    fn set_word(&mut self, i: usize, x: i32) {
        self.bytes[4 * i..][..4].copy_from_slice(&x.to_le_bytes());
    }
}

impl Unit for Host {
    fn shape(&self) -> R<Shape> {
        let is = self.is;
        let words = [
            VOCAB,
            is.width,
            SCALE.0 as usize,
            SCALE.1 as usize,
            is.places,
            0,
        ]
        .map(|w| w as u64)
        .to_vec();
        let steps = vec![UnitStep {
            id: "coral/lookup-or-auxiliary".into(),
            words,
            args: vec![Input(0), Input(1), Input(2)],
        }];
        let port = |elem, shared, places| Port {
            elem,
            shared,
            still: false,
            places: values::places::own(places),
            largest: None,
        };
        let value = 2 * is.places * is.width;
        let kept = |t: usize| {
            is.unit_of(t)
                .map_or(vec![], |u| vec![span(is.kept() + u * value, value)])
        };
        let ports = vec![
            // What the facts say of it without their guards is the vocabulary's bound.
            Port {
                largest: Some(VOCAB as u64 - 1),
                ..port(
                    Elem::I32,
                    false,
                    (0..is.rows()).map(|t| vec![span(4 * t, 4)]).collect(),
                )
            },
            port(
                Elem::Bf16,
                true,
                vec![vec![span(is.table(), is.kept() - is.table())]],
            ),
            port(Elem::Bf16, false, (0..is.rows()).map(kept).collect()),
        ];
        let row = |t| vec![span(is.out() + 2 * is.width * t, 2 * is.width)];
        let outputs = vec![Out {
            of: coral_oracle::oracle::OpArg::Body(0),
            elem: Elem::Bf16,
            places: (0..is.rows()).map(row).collect(),
        }];
        Ok(Shape {
            steps,
            ports,
            outputs,
            items: is.rows(),
            requests: vec![],
            carried: None,
            absent: vec![],
            target: String::new(),
        })
    }

    fn tied(&self) -> R<Vec<Tied>> {
        let is = self.is;
        let of = |t: usize| Tie {
            other: span(is.table_offset() + 4 * t, 4),
            elem: Elem::I32,
            above: i64::from(self.word(is.rows() + t) - self.word(t))
                + i64::from(self.wrong == Wrong::OneOff),
            range: is.unit_of(t).map_or((0, VOCAB as i64 - 1), |_| {
                (VOCAB as i64, (VOCAB + is.places) as i64 - 1)
            }),
        };
        Ok(if self.wrong == Wrong::NotTied {
            vec![]
        } else {
            vec![Tied {
                port: 0,
                items: (0..is.rows()).map(of).collect(),
            }]
        })
    }

    fn check_facts(&mut self) -> R<()> {
        let is = self.is;
        let holds = |t: usize| {
            self.word(is.rows() + t)
                == self.word(t) + (is.places * is.unit_of(t).unwrap_or(0)) as i32
        };
        (0..is.rows())
            .find(|t| !holds(*t))
            .map_or(Ok(()), |t| Err(format!("a fact is broken at row {t}")))
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        Ok(of
            .iter()
            .map(|s| self.bytes[s.at as usize..s.end() as usize].to_vec())
            .collect())
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        self.bytes[at.at as usize..at.end() as usize].copy_from_slice(bytes);
        Ok(())
    }

    /// The kernel goes by `at` alone.
    fn run(&mut self) -> R<()> {
        let is = self.is;
        for t in 0..is.rows() {
            let inside = (ENDS..is.rows() - ENDS).contains(&t);
            let from = if self.wrong == Wrong::TheNeighboursWord && inside {
                t ^ 1
            } else {
                t
            };
            let at = usize::try_from(self.word(is.rows() + from)).expect("no negative word");
            let kept = at.checked_sub(VOCAB);
            let first = |k: usize| match self.wrong {
                Wrong::FirstUnit => true,
                Wrong::FromTheLastPlace => k / is.places == UNITS - 1,
                _ => false,
            };
            let kept = kept.map(|k| if first(k) { k % is.places } else { k });
            let from = kept.map_or(is.table() + 2 * is.width * at, |k| {
                is.kept() + 2 * is.width * k
            });
            for i in 0..is.width {
                let mut x: [u8; 2] = self.bytes[from + 2 * i..][..2].try_into().unwrap();
                if kept.is_none() {
                    let y = f64::from(f32::from_bits(u32::from(u16::from_le_bytes(x)) << 16));
                    x.copy_from_slice(&Elem::Bf16.encode(y * SCALE.0 as f64 / SCALE.1 as f64));
                }
                self.bytes[is.out() + 2 * (is.width * t + i)..][..2].copy_from_slice(&x);
            }
        }
        Ok(())
    }

    fn kernels_run(&self) -> bool {
        true
    }
}

fn asked(wrong: Wrong) -> (Result<Said, Stop>, bool) {
    asked_of(wrong, FEW)
}

fn asked_of(wrong: Wrong, is: Sizes) -> (Result<Said, Stop>, bool) {
    let mut h = Host::new(wrong, is);
    h.run().unwrap();
    let before = h.bytes.clone();
    let said = check(&mut h);
    println!("{is:?}, {wrong:?}: {said:?}");
    (said, h.bytes == before)
}

/// **Every mistake is seen at both sizes**, and the right kernel passes: with two whole values the
/// next value's rows show at the border alone, so both rows there have to bring numbers of their
/// own.
#[test]
fn a_right_kernel_that_goes_by_the_other_word_passes() {
    for is in [FEW, WHOLE] {
        all_is_seen(is);
    }
}

fn all_is_seen(is: Sizes) {
    let (said, back) = asked_of(Wrong::Nothing, is);
    let said = said.expect("it is asked");
    assert!(
        said.faults.is_empty() && said.missed.is_empty() && said.open.is_empty(),
        "{is:?}: {said:?}"
    );
    assert!(
        back && said.compared > 0,
        "{is:?}: all stands again as it was"
    );
    for name in [
        "auxiliary-row-from-the-table",
        "auxiliary-row-one-bit-off",
        "auxiliary-small-numbers-to-zero",
        "auxiliary-row-beside-it",
        "next-items-auxiliary-rows",
        "next-table-row",
        "scale-left-out",
        "scale-twice",
    ] {
        assert!(
            said.caught.iter().any(|c| c.contains(name)),
            "{is:?}, {name}: {:?}",
            said.caught
        );
    }
}

/// Planted. Without the tie the word is written alone: the right kernel is told faulty, and the
/// rows of a value are left out by the vocabulary's bound.
#[test]
fn without_the_tie_a_right_kernel_is_told_faulty() {
    let (said, back) = asked(Wrong::NotTied);
    let said = said.expect("it is asked");
    assert!(back && !said.faults.is_empty(), "{said:?}");
    assert!(
        said.open.iter().any(|o| o.contains("is not in 0 to 63")),
        "{:?}",
        said.open
    );
}

/// Planted. A tie that says another number breaks the fact, and then nothing is judged.
#[test]
fn over_a_broken_fact_nothing_is_judged() {
    let (said, back) = asked(Wrong::OneOff);
    assert!(
        back && matches!(&said, Err(Stop::NotAsked(why)) if why.contains("a fact is broken at row")),
        "{said:?}"
    );
}

/// **Judged later, from the file of the card's step, the unit gives the same answer**: the file has
/// what goes with each word, and what each question about the facts was answered. Planted: over a
/// broken fact the judge has no answer either.
#[test]
fn the_judge_of_a_file_knows_the_tie() {
    for wrong in [Wrong::Nothing, Wrong::FirstUnit, Wrong::OneOff] {
        let at = std::env::temp_dir().join(format!("coral-tied-{}-{wrong:?}", std::process::id()));
        let (now, _) = asked(wrong);
        let mut h = Host::new(wrong, FEW);
        h.run().unwrap();
        let shape = h.shape().unwrap();
        let mut card = Recorder::new(&mut h, &shape, &at, "a unit").expect("a file");
        // Nothing is judged there, a broken fact as little as a wrong kernel: the file has it, and
        // who reads the file says so.
        let card_said = check(&mut card);
        let written = card.finish().expect("written");
        let mut file = Player::open(&at, &written.digest, "a unit").expect("its own file");
        let later = check(&mut file);
        file.finish()
            .expect("every call of the file was asked, and no other");
        std::fs::remove_file(&at).unwrap();
        assert_eq!(card_said, Err(Stop::Later), "{wrong:?}");
        assert_eq!(now.is_ok(), wrong != Wrong::OneOff, "{wrong:?}: {now:?}");
        match (now, later) {
            (Ok(now), Ok(later)) => {
                assert_eq!(
                    (now.faults, now.caught, now.missed),
                    (later.faults, later.caught, later.missed),
                    "{wrong:?}"
                );
            }
            (Err(now), Err(later)) => assert_eq!(now, later, "{wrong:?}"),
            other => panic!("{wrong:?}: {other:?}"),
        }
    }
}

#[test]
fn a_kernel_that_reads_another_values_rows_is_refused() {
    for is in [FEW, WHOLE] {
        let (said, _) = asked_of(Wrong::FirstUnit, is);
        assert!(!said.expect("it is asked").faults.is_empty(), "{is:?}");
    }
}

/// **A kernel that is wrong on the store's last place alone is seen where some rows of the step
/// have that place, and nowhere else**: with both values on lower places its results are right, and
/// no made row can show it, since a made row keeps the place that its item has. So the tester gives
/// the second half of each value's rows the last place itself (`On::other_places` in
/// `values_on.rs`), as the unit has it here.
#[test]
fn a_kernel_that_is_wrong_on_the_last_place_is_seen_there_alone() {
    let on = |on| {
        asked_of(Wrong::FromTheLastPlace, Sizes { on, ..FEW })
            .0
            .expect("it is asked")
    };
    let low = on([1, 0]);
    assert!(low.faults.is_empty(), "no row has the last place: {low:?}");
    for with_the_last in [[1, UNITS - 1], [0, UNITS - 1], [UNITS - 1, 0]] {
        assert!(!on(with_the_last).faults.is_empty(), "{with_the_last:?}");
    }
    let right = asked_of(
        Wrong::Nothing,
        Sizes {
            on: [1, UNITS - 1],
            ..FEW
        },
    )
    .0
    .expect("it is asked");
    assert!(
        right.faults.is_empty() && right.missed.is_empty() && right.open.is_empty(),
        "{right:?}"
    );
}

/// **A kernel that takes a neighbour's word in the middle of a value is seen**, though it is right
/// at both ends of the step: all rows of a value hold one made row together, so in no launch of
/// made rows do two beside each other have words of their own, and the step's own words have to be
/// asked at each of them.
#[test]
fn a_kernel_that_takes_the_neighbours_word_is_seen_in_the_middle_too() {
    let from = std::time::Instant::now();
    let said = asked_of(Wrong::TheNeighboursWord, WHOLE)
        .0
        .expect("it is asked");
    println!("{WHOLE:?}: checked in {} ms", from.elapsed().as_millis());
    assert!(!said.faults.is_empty(), "{said:?}");
}

// ---------------------------------------------------------------- The rules, from facts

/// The buffers of the row's word, of the one that goes with it, and of the row's unit and whether
/// it has one.
const WORD: u64 = 10;
const WITH: u64 = 11;
const UNIT: u64 = 12;
const HAS: u64 = 13;

fn word(b: u64) -> WordData {
    let index = LinearData {
        constant: 0,
        terms: vec![(1, VarData::Dim(0))],
        stride_terms: vec![],
    };
    WordData {
        buffer: BufferIx(b),
        index,
        kind: WordKindData::I32,
    }
}

fn sum(constant: i64, words: &[(i64, u64)]) -> AffineData {
    let linear = LinearData {
        constant,
        terms: vec![],
        stride_terms: vec![],
    };
    AffineData {
        linear,
        words: words.iter().map(|(k, b)| (*k, word(*b))).collect(),
    }
}

fn fact(guards: Vec<AffineData>, conclusion: AffineData) -> AssertData {
    let bounds = vec![LinearData {
        constant: 8,
        terms: vec![],
        stride_terms: vec![],
    }];
    AssertData::AllHold {
        rank: 1,
        bounds,
        guards,
        conclusion,
    }
}

/// The facts of the contract: `has[t]` says whether the row reads a value, and each side has an
/// equation of its own.
fn contract() -> Vec<AssertData> {
    let (reads, not) = (|| vec![sum(-1, &[(1, HAS)])], || vec![sum(0, &[(-1, HAS)])]);
    vec![
        fact(vec![], sum(0, &[(1, WORD)])),
        fact(vec![], sum(67, &[(-1, WORD)])),
        fact(not(), sum(63, &[(-1, WORD)])),
        fact(not(), sum(0, &[(1, WITH), (-1, WORD)])),
        fact(not(), sum(0, &[(1, WORD), (-1, WITH)])),
        fact(reads(), sum(-64, &[(1, WORD)])),
        fact(reads(), sum(0, &[(1, WITH), (-1, WORD), (-4, UNIT)])),
        fact(reads(), sum(0, &[(4, UNIT), (1, WORD), (-1, WITH)])),
        fact(vec![], sum(2, &[(-1, UNIT)])),
    ]
}

#[test]
fn both_sides_of_the_contract_are_read() {
    let all = contract();
    let rules = rules(&all.iter().collect::<Vec<_>>(), &word(WORD)).expect("a form that is known");
    let with = rules
        .iter()
        .filter(|r| matches!(&r.says, Says::With { other, .. } if other.buffer.0 == WITH && r.guards.len() == 1));
    assert_eq!(with.count(), 4, "each equation is two facts");
    let bounds = |guards: usize| {
        rules
            .iter()
            .filter(|r| !matches!(r.says, Says::With { .. }) && r.guards.len() == guards)
            .count()
    };
    assert_eq!((bounds(0), bounds(1)), (2, 2));
}

/// **The place of the value that a row reads, and how far the tied word goes with it.** Without its
/// bound on both sides, or where it stands in a guard or in another form, nobody gives a row
/// another place.
#[test]
fn the_place_that_goes_with_the_other_word_is_read() {
    let all = |change: &dyn Fn(&mut Vec<AssertData>)| {
        let mut all = contract();
        all.push(fact(vec![], sum(0, &[(1, UNIT)])));
        change(&mut all);
        place(&all.iter().collect::<Vec<_>>(), &word(UNIT), &word(WITH))
            .map(|p| (p.word.buffer.0, p.least, p.most, p.by))
    };
    assert_eq!(all(&|_| {}), Ok((UNIT, 0, 2, 4)));
    assert!(all(&|all| drop(all.pop()))
        .expect_err("no least one")
        .contains("no facts bound the place"));
    assert!(
        all(&|all| all.push(fact(vec![sum(0, &[(1, UNIT)])], sum(0, &[(1, WORD)])))).is_err(),
        "in a guard"
    );
    assert!(
        all(&|all| all.push(fact(vec![], sum(0, &[(1, WORD), (-1, UNIT)])))).is_err(),
        "beside another word"
    );
    assert!(
        all(&|all| all.push(fact(vec![], sum(0, &[(1, WITH), (-1, WORD), (-3, UNIT)])))).is_err(),
        "two factors"
    );
}

/// Of a word that no fact names beside another one nothing is said here: its bounds are read
/// elsewhere, as they were.
#[test]
fn bounds_alone_are_no_tie() {
    let all = [
        fact(vec![], sum(0, &[(1, WORD)])),
        fact(vec![sum(0, &[(1, HAS)])], sum(63, &[(-1, WORD)])),
    ];
    assert!(rules(&all.iter().collect::<Vec<_>>(), &word(WORD))
        .expect("no tie")
        .is_empty());
}

#[test]
fn a_tie_of_another_form_is_told() {
    let refused = |change: &dyn Fn(&mut Vec<AssertData>)| {
        let mut all = contract();
        change(&mut all);
        rules(&all.iter().collect::<Vec<_>>(), &word(WORD))
            .expect_err("nobody knows what goes with it")
    };
    // One way round alone: no more than that it is larger.
    assert!(refused(&|all| drop(all.remove(7))).contains("more than an equation"));
    // The other way round holds under another guard.
    assert!(
        refused(&|all| all[4] = fact(vec![], sum(0, &[(1, WORD), (-1, WITH)])))
            .contains("more than an equation")
    );
    assert!(
        refused(&|all| all.push(fact(vec![sum(-3, &[(1, WORD)])], sum(0, &[(1, UNIT)]))))
            .contains("only where it is some number")
    );
    let two = [
        sum(0, &[(1, WITH), (-1, WORD), (1, UNIT)]),
        sum(0, &[(-1, WITH), (1, WORD), (-1, UNIT)]),
    ];
    assert!(
        refused(&|all| all.extend(two.clone().map(|c| fact(vec![], c)))).contains("several tables")
    );
    assert!(refused(&|all| all.push(fact(vec![], sum(9, &[(-2, WORD)])))).contains("another form"));
}

// ---------------------------------------------------------------- The same with all tables in one
// buffer

/// The one buffer that the step uploads, and the rows of each table in it.
const ONE: u64 = 30;
const TABLE_ROWS: i64 = 8;

/// How the four tables lie after each other: by a number, or by the step's own count of rows.
#[derive(Clone, Copy, PartialEq, Debug)]
enum After {
    ANumber,
    TheStepsRows,
}

/// The word of table `b` for the row, in the one buffer.
fn in_one(b: u64, after: After) -> WordData {
    let k = i64::try_from(b - WORD).unwrap();
    let mut index = LinearData {
        constant: 0,
        terms: vec![(1, VarData::Dim(0))],
        stride_terms: vec![],
    };
    match after {
        After::ANumber => index.constant = k * TABLE_ROWS,
        After::TheStepsRows if k > 0 => index.terms.push((k, VarData::Param(ParamIx(0)))),
        After::TheStepsRows => {}
    }
    WordData {
        buffer: BufferIx(ONE),
        index,
        kind: WordKindData::I32,
    }
}

fn affine_in_one(a: &AffineData, after: After) -> AffineData {
    let words = a
        .words
        .iter()
        .map(|(k, w)| (*k, in_one(w.buffer.0, after)))
        .collect();
    AffineData {
        linear: a.linear.clone(),
        words,
    }
}

fn fact_in_one(f: &AssertData, after: After) -> AssertData {
    let AssertData::AllHold {
        rank,
        bounds,
        guards,
        conclusion,
    } = f
    else {
        panic!("the facts here have one form")
    };
    AssertData::AllHold {
        rank: *rank,
        bounds: bounds.clone(),
        guards: guards.iter().map(|g| affine_in_one(g, after)).collect(),
        conclusion: affine_in_one(conclusion, after),
    }
}

/// **Four tables in one buffer are four tables**: the step uploads them after each other, and the
/// facts say of each word there what they say of it in a buffer of its own.
#[test]
fn tables_in_one_buffer_have_the_rules_of_their_own() {
    let mut all = contract();
    all.push(fact(vec![], sum(0, &[(1, UNIT)])));
    let apart = rules(&all.iter().collect::<Vec<_>>(), &word(WORD)).expect("a form that is known");
    for after in [After::ANumber, After::TheStepsRows] {
        let one: Vec<AssertData> = all.iter().map(|f| fact_in_one(f, after)).collect();
        let one: Vec<&AssertData> = one.iter().collect();
        let as_in_one = |r: &Rule| Rule {
            guards: r.guards.iter().map(|g| affine_in_one(g, after)).collect(),
            says: match &r.says {
                Says::With { own, other } => Says::With {
                    own: in_one(own.buffer.0, after),
                    other: in_one(other.buffer.0, after),
                },
                other => other.clone(),
            },
        };
        let found = rules(&one, &in_one(WORD, after)).expect("the same form");
        assert!(
            found.iter().any(|r| matches!(r.says, Says::With { .. })),
            "{after:?}: a tie"
        );
        let right: Vec<Rule> = apart.iter().map(as_in_one).collect();
        assert_eq!(format!("{found:?}"), format!("{right:?}"), "{after:?}");
        let place = place(&one, &in_one(UNIT, after), &in_one(WITH, after))
            .expect("its bounds and what goes with it");
        assert_eq!((place.least, place.most, place.by), (0, 2, 4), "{after:?}");
        assert_eq!(
            tied::word(&place.word),
            tied::word(&in_one(UNIT, after)),
            "{after:?}: the place's own word"
        );
        // Whether a row has a value is no place, though its word stands in the same buffer.
        assert!(
            tied::place(&one, &in_one(HAS, after), &in_one(WITH, after)).is_err(),
            "{after:?}"
        );
    }
}

/// **Two tables lie apart where no word of the one has a byte of the other**: side by side they do.
/// Planted: one that begins a row too early, one of wider words, and one of which nobody knows
/// where it begins.
#[test]
fn tables_that_share_a_byte_are_told() {
    let index = |constant: i64, terms: &[(i64, u64)]| LinearData {
        constant,
        terms: terms.iter().map(|(k, d)| (*k, VarData::Dim(*d))).collect(),
        stride_terms: vec![],
    };
    let rows = |p: u64| (p == 0).then_some(TABLE_ROWS);
    let of = |buffer: u64, index: &LinearData, width: i64| {
        reach(buffer, index, width, &[TABLE_ROWS, 3], &rows)
    };
    let first = of(ONE, &index(0, &[(1, 0)]), 4);
    assert!(
        !meet(&first, &of(ONE, &index(TABLE_ROWS, &[(1, 0)]), 4)),
        "side by side"
    );
    assert!(
        !meet(&first, &of(WORD, &index(0, &[(1, 0)]), 4)),
        "another buffer"
    );
    for after in [After::ANumber, After::TheStepsRows] {
        let all = [WORD, WITH, UNIT, HAS].map(|b| of(ONE, &in_one(b, after).index, 4));
        for (i, a) in all.iter().enumerate() {
            for (j, b) in all.iter().enumerate() {
                assert_eq!(meet(a, b), i == j, "{after:?}: tables {i} and {j}");
            }
        }
    }
    assert!(
        meet(&first, &of(ONE, &index(TABLE_ROWS - 1, &[(1, 0)]), 4)),
        "a row too early"
    );
    // Words of 8 bytes: the first four have the bytes of the eight of 4.
    assert!(
        meet(
            &of(ONE, &index(0, &[(1, 0)]), 8),
            &of(ONE, &index(TABLE_ROWS, &[(1, 0)]), 4)
        ),
        "wider words"
    );
    // Backwards along its second coordinate: from the last row of the table before it.
    assert!(
        meet(
            &first,
            &of(ONE, &index(TABLE_ROWS + 1, &[(1, 0), (-1, 1)]), 4)
        ),
        "a step back"
    );
    assert!(
        !meet(
            &first,
            &of(ONE, &index(TABLE_ROWS + 2, &[(1, 0), (-1, 1)]), 4)
        ),
        "a step back, and room for it"
    );
    // The step has no second number: the table may begin anywhere in its buffer, and in no other
    // one.
    let mut unknown = index(0, &[(1, 0)]);
    unknown.terms.push((1, VarData::Param(ParamIx(1))));
    assert!(
        meet(&first, &of(ONE, &unknown, 4)) && !meet(&first, &of(WORD, &unknown, 4)),
        "nobody knows where"
    );
}

/// Which word stands for table `b`.
type Lay<'a> = &'a dyn Fn(u64) -> WordData;

/// The contract of the operator, its tables laid by `lay`: the row's word, and the rows of the
/// value that it reads, which a view finds by the row's place and where the row has one. The facts
/// name all four.
fn operator(lay: Lay<'_>) -> ContractData {
    let sum = |constant: i64, words: &[(i64, u64)]| AffineData {
        words: words.iter().map(|(k, b)| (*k, lay(*b))).collect(),
        ..sum(constant, &[])
    };
    let view = |guards, cell: CellData| ViewData {
        rank: 1,
        bounds: vec![line(TABLE_ROWS, &[])],
        guards,
        cells: vec![cell],
        write_units: vec![],
        codec: 0,
        lane: line(0, &[]),
    };
    let port = |view| PortData {
        view,
        members: AffineData {
            linear: line(1, &[]),
            words: vec![],
        },
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let rows = CellData {
        buffer: BufferIx(ONE + 1),
        offset: sum(0, &[(4096, UNIT)]),
        width: 4096,
    };
    let inputs = vec![
        port(view(vec![], cell_of(&lay(WORD)))),
        port(view(vec![sum(-1, &[(1, HAS)])], rows)),
    ];
    let facts = contract().into_iter().map(|f| {
        let AssertData::AllHold {
            rank,
            bounds,
            guards,
            conclusion,
        } = f
        else {
            panic!("the facts have one form")
        };
        let laid = |a: &AffineData| {
            sum(
                a.linear.constant,
                &a.words
                    .iter()
                    .map(|w| (w.0, w.1.buffer.0))
                    .collect::<Vec<_>>(),
            )
        };
        AssertData::AllHold {
            rank,
            bounds,
            guards: guards.iter().map(laid).collect(),
            conclusion: laid(&conclusion),
        }
    });
    // The launch is given the table of the other words, and no word itself.
    let given = ArgData::Ptr {
        buffer: lay(WITH).buffer,
        offset: AffineData {
            linear: line(0, &[]),
            words: vec![],
        },
    };
    let launch = LaunchData {
        kernel: 0,
        rank: 0,
        device: 0,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer: None,
        args: vec![given],
        comm: None,
    };
    let event = EventData {
        launches: vec![launch],
        preds: vec![],
        reads: inputs.iter().map(|p| p.view.clone()).collect(),
        writes: vec![],
        int_pre: facts.collect(),
        int_post: vec![],
    };
    let items = AffineData {
        linear: line(TABLE_ROWS, &[]),
        words: vec![],
    };
    ContractData {
        events: vec![event],
        items,
        inputs,
        body: vec![],
        outputs: vec![],
    }
}

fn line(constant: i64, terms: &[(i64, u64)]) -> LinearData {
    LinearData {
        constant,
        terms: terms.iter().map(|(k, d)| (*k, VarData::Dim(*d))).collect(),
        stride_terms: vec![],
    }
}

/// The cell in which the word `w` lies, whose place is in bytes.
fn cell_of(w: &WordData) -> CellData {
    let index = LinearData {
        constant: 4 * w.index.constant,
        terms: w
            .index
            .terms
            .iter()
            .map(|(k, v)| (4 * k, v.clone()))
            .collect(),
        stride_terms: vec![],
    };
    CellData {
        buffer: w.buffer,
        offset: AffineData {
            linear: index,
            words: vec![],
        },
        width: 4,
    }
}

/// **Which word a made row is written into**: the row's own word, though the place of its value
/// lies in the same buffer and a view goes by that one; and not the place, nor whether there is
/// one. Planted: the row's word laid over one entry of the place; one that a pin or a launch goes
/// by; one whose bytes a fact names in another form; and tables of which nobody knows where they
/// begin. None of these is written.
#[test]
fn the_rows_own_word_is_written_beside_words_that_a_view_goes_by() {
    let rows = |p: u64| (p == 0).then_some(TABLE_ROWS);
    let at = Step {
        items: TABLE_ROWS,
        param: &rows,
    };
    let own = |c: &ContractData| {
        let own = by_facts_alone(&at, c, &c.inputs[0]);
        own.map(|w| (tied::word(&w), tied_somehow(&at, c, &c.inputs[0])))
    };
    let lays: [(&str, Lay<'_>); 3] = [
        ("four buffers", &word),
        ("one buffer, by a number", &|b| in_one(b, After::ANumber)),
        ("one buffer, by the step's rows", &|b| {
            in_one(b, After::TheStepsRows)
        }),
    ];
    for (what, lay) in lays {
        let c = operator(lay);
        assert_eq!(
            own(&c),
            Some((tied::word(&lay(WORD)), None)),
            "{what}: the row's word"
        );
        assert!(
            by_facts_alone(&at, &c, &c.inputs[1]).is_none(),
            "{what}: the value's rows are found by a word"
        );
        // A fact that keeps the places of two other tables apart holds nothing of the row's word,
        // though they lie in its buffer; one that names the word does.
        let family = |b: u64| FamilyData {
            rank: 1,
            bounds: vec![line(TABLE_ROWS, &[])],
            guards: vec![],
            value: AffineData {
                linear: line(0, &[]),
                words: vec![(1, lay(b))],
            },
        };
        for (left, tied) in [(UNIT, false), (WORD, true)] {
            let mut apart = c.clone();
            apart.events[0].int_pre.push(AssertData::Apart {
                left: family(left),
                right: family(HAS),
            });
            let said = own(&apart).map(|x| x.1.is_some());
            assert_eq!(said, Some(tied), "{what}: table {left} apart from {HAS}");
        }
        // The same contract, had it a port over a word that a view goes by.
        for b in [UNIT, HAS] {
            let mut other = c.clone();
            other.inputs[0].view.cells = vec![cell_of(&lay(b))];
            assert_eq!(
                own(&other),
                None,
                "{what}: table {b}, by which a view finds its rows"
            );
        }
        let by_word = || AffineData {
            linear: line(0, &[]),
            words: vec![(1, lay(WORD))],
        };
        let mut pinned = c.clone();
        pinned.inputs[1].pin = Some(PinData {
            guards: vec![by_word()],
            count: line(1, &[]),
        });
        assert_eq!(own(&pinned), None, "{what}: a pin goes by it");
        let mut launched = c.clone();
        launched.events[0].launches[0].grid = vec![by_word()];
        assert_eq!(own(&launched), None, "{what}: a launch goes by it");
        let mut given = c.clone();
        given.events[0].launches[0].args.push(ArgData::Ptr {
            buffer: BufferIx(ONE + 1),
            offset: by_word(),
        });
        assert_eq!(own(&given), None, "{what}: a launch's pointer goes by it");
        // A row's word is held against the one before it.
        let mut before = c.clone();
        let mut next = lay(WORD);
        next.index.constant += 1;
        let growing = AffineData {
            linear: line(0, &[]),
            words: vec![(1, next), (-1, lay(WORD))],
        };
        let bounds = vec![line(TABLE_ROWS - 1, &[])];
        before.events[0].int_pre.push(AssertData::AllHold {
            rank: 1,
            bounds,
            guards: vec![],
            conclusion: growing,
        });
        assert!(
            own(&before).is_some_and(|x| x.1.is_some()),
            "{what}: a fact goes by the next row's word too"
        );
    }
    // The last entry of the row's words is the first of the places.
    let over = |b: u64| match b {
        WORD => WordData {
            index: line(2 * TABLE_ROWS - (TABLE_ROWS - 1), &[(1, 0)]),
            ..in_one(WORD, After::ANumber)
        },
        _ => in_one(b, After::ANumber),
    };
    assert_eq!(
        own(&operator(&over)),
        None,
        "one entry of the place is a row's word too"
    );
    // The step has no such number.
    let lost = Step {
        items: TABLE_ROWS,
        param: &|_| None,
    };
    let c = operator(&|b| in_one(b, After::TheStepsRows));
    assert!(
        by_facts_alone(&lost, &c, &c.inputs[0]).is_none(),
        "nobody knows where the places lie"
    );
}

/// How many experts a row names, in the contract of the next test.
const TOP: i64 = 2;

/// **A port of several numbers an item keeps the bounds that facts say of them in another form**,
/// as the experts that each row names: the port goes by the row and the place in it, the fact by
/// one number through all rows. And as a sampled row's settings, of which facts bound two: the
/// least bound counts for all numbers of the port, which is less than the facts allow and never
/// more. By the bytes, so another table's smaller bound in the same buffer is not the port's.
/// Planted: a table of which nobody knows where it begins, and words of 8 bytes. There nobody knows
/// the largest, whatever another fact says, and no made number is laid.
#[test]
fn a_bound_over_numbers_of_a_port_is_the_ports() {
    let rows = |p: u64| (p == 0).then_some(TABLE_ROWS);
    let at = Step {
        items: TABLE_ROWS,
        param: &rows,
    };
    let numbers = TABLE_ROWS * TOP;
    let bound = |most: i64, n: i64, index: LinearData| {
        let own = WordData {
            buffer: BufferIx(ONE),
            index,
            kind: WordKindData::I32,
        };
        let conclusion = AffineData {
            linear: line(most, &[]),
            words: vec![(-1, own)],
        };
        AssertData::AllHold {
            rank: 1,
            bounds: vec![line(n, &[])],
            guards: vec![],
            conclusion,
        }
    };
    let ids = |k: i64| line(k, &[(1, 0)]);
    let of = |facts: Vec<AssertData>| {
        let mut c = operator(&|b| in_one(b, After::ANumber));
        let view = &mut c.inputs[0].view;
        (view.rank, view.bounds) = (2, vec![line(TABLE_ROWS, &[]), line(TOP, &[])]);
        view.cells[0].offset.linear = line(0, &[(4 * TOP, 0), (4, 1)]);
        c.events[0].int_pre = facts;
        largest(&at, &c, &c.inputs[0])
    };
    let experts = || bound(127, numbers, ids(0));
    // The next table of the buffer has a smaller bound.
    let beside = || bound(3, TABLE_ROWS, ids(numbers));
    assert_eq!(of(vec![experts()]), (Some(127), false));
    assert_eq!(
        of(vec![beside(), experts()]),
        (Some(127), false),
        "another table's bound is not the port's"
    );
    assert_eq!(
        of(vec![experts(), bound(63, numbers, ids(0))]),
        (Some(63), false),
        "the least of two"
    );
    assert_eq!(
        of(vec![beside()]),
        (None, false),
        "no fact speaks of the port"
    );
    let mut by_rows = line(0, &[]);
    by_rows.terms.push((TOP, VarData::Param(ParamIx(0))));
    let AssertData::AllHold {
        rank,
        guards,
        conclusion,
        ..
    } = experts()
    else {
        panic!("the form of a bound")
    };
    let all_rows = AssertData::AllHold {
        rank,
        bounds: vec![by_rows],
        guards,
        conclusion,
    };
    assert_eq!(
        of(vec![all_rows]),
        (Some(127), false),
        "as many as the step's rows have"
    );
    for (what, some) in [
        ("half of the rows", bound(63, numbers / 2, ids(0))),
        (
            "the second number of each row",
            bound(63, TABLE_ROWS, line(1, &[(TOP, 0)])),
        ),
        (
            "a number too late, so the last one is another table's",
            bound(63, numbers, ids(1)),
        ),
    ] {
        assert_eq!(
            of(vec![some.clone()]),
            (Some(63), false),
            "{what}: it counts for all"
        );
        assert_eq!(
            of(vec![some, experts()]),
            (Some(63), false),
            "{what}, beside a larger one of all"
        );
    }
    let mut nobody_knows = ids(0);
    nobody_knows.terms.push((1, VarData::Param(ParamIx(1))));
    let mut wide = bound(63, numbers / 2, ids(0));
    let AssertData::AllHold { conclusion, .. } = &mut wide else {
        panic!("the form of a bound")
    };
    conclusion.words[0].1.kind = WordKindData::I64;
    for (what, lost) in [
        (
            "a table that begins nobody knows where",
            bound(63, 1, nobody_knows),
        ),
        ("wider words", wide),
    ] {
        assert!(of(vec![lost.clone()]).1, "{what}: nobody knows the largest");
        assert!(
            of(vec![lost, experts()]).1,
            "{what}, beside a bound that is known"
        );
    }
}

/// **A port of which a fact speaks in another form than the word's own stays as the step gave it**,
/// and it is said why: nobody knows which numbers may stand there. Each of these reaches a byte of
/// the port, and no view and no launch goes by it. A fact over the next table of the buffer is none
/// of them, nor is the item's own word with its terms in another order, nor a bound of some of the
/// port's numbers, which counts for all.
#[test]
fn a_port_whose_bytes_a_fact_holds_in_another_form_is_not_written() {
    let rows = |p: u64| (p == 0).then_some(TABLE_ROWS);
    let at = Step {
        items: TABLE_ROWS,
        param: &rows,
    };
    let word_of = |index: LinearData, kind| WordData {
        buffer: BufferIx(ONE),
        index,
        kind,
    };
    let of = |index: LinearData| word_of(index, WordKindData::I32);
    let fact = |n: i64, words: Vec<(i64, WordData)>| AssertData::AllHold {
        rank: 1,
        bounds: vec![line(n, &[])],
        guards: vec![],
        conclusion: AffineData {
            linear: line(9, &[]),
            words,
        },
    };
    let said = |f: Vec<AssertData>| {
        let mut c = operator(&|b| in_one(b, After::ANumber));
        c.events[0].int_pre = f;
        assert!(
            by_facts_alone(&at, &c, &c.inputs[0]).is_none(),
            "no fact names the word itself"
        );
        (
            tied_somehow(&at, &c, &c.inputs[0]).is_some(),
            largest(&at, &c, &c.inputs[0]),
        )
    };
    let (own, next) = (|| line(0, &[(1, 0)]), || line(TABLE_ROWS, &[(1, 0)]));
    let far = |k: i64| line(k, &[(1, 0)]);
    let mut nobody_knows = own();
    nobody_knows.terms.push((1, VarData::Param(ParamIx(1))));
    assert_eq!(said(vec![]), (false, (None, false)), "no fact");
    assert_eq!(
        said(vec![fact(TABLE_ROWS, vec![(-1, of(next()))])]),
        (false, (None, false)),
        "the next table's bound"
    );
    for (what, n, word) in [
        (
            "words of 8 bytes over the first half",
            TABLE_ROWS / 2,
            word_of(own(), WordKindData::I64),
        ),
        (
            "words of 8 bytes over all",
            TABLE_ROWS,
            word_of(own(), WordKindData::I64),
        ),
        ("the next row's word", TABLE_ROWS - 1, of(far(1))),
        ("the first row's word", 1, of(line(0, &[]))),
        ("every other row's", TABLE_ROWS / 2, of(line(0, &[(2, 0)]))),
        (
            "a table that begins in the middle",
            TABLE_ROWS,
            of(far(TABLE_ROWS / 2)),
        ),
        (
            "a table that begins nobody knows where",
            TABLE_ROWS,
            of(nobody_knows),
        ),
    ] {
        let bound = fact(n, vec![(-1, word.clone())]);
        // Of words as wide as the port's numbers, whose place is known, a bound counts for all
        // numbers.
        let numbers =
            what.starts_with("the ") || what.starts_with("every") || what.ends_with("middle");
        let right = if numbers {
            (false, (Some(9), false))
        } else {
            (true, (None, true))
        };
        assert_eq!(said(vec![bound]), right, "{what}: a bound");
        let tie = fact(n, vec![(1, word.clone()), (-1, of(far(3 * TABLE_ROWS)))]);
        assert!(said(vec![tie]).0, "{what}: tied to another table");
        let AssertData::AllHold {
            rank,
            bounds,
            conclusion,
            ..
        } = fact(n, vec![(1, of(far(3 * TABLE_ROWS)))])
        else {
            panic!("the form of a fact")
        };
        let guards = vec![AffineData {
            linear: line(0, &[]),
            words: vec![(1, word.clone())],
        }];
        assert!(
            said(vec![AssertData::AllHold {
                rank,
                bounds: bounds.clone(),
                guards,
                conclusion
            }])
            .0,
            "{what}: a guard"
        );
        let value = AffineData {
            linear: line(0, &[]),
            words: vec![(1, word.clone())],
        };
        assert!(
            said(vec![AssertData::Distinct {
                rank,
                bounds: bounds.clone(),
                guards: vec![],
                value: value.clone()
            }])
            .0,
            "{what}: no two alike"
        );
        let family = |value| FamilyData {
            rank,
            bounds: bounds.clone(),
            guards: vec![],
            value,
        };
        let elsewhere = AffineData {
            linear: line(0, &[]),
            words: vec![(1, of(far(3 * TABLE_ROWS)))],
        };
        assert!(
            said(vec![AssertData::Apart {
                left: family(value),
                right: family(elsewhere)
            }])
            .0,
            "{what}: apart"
        );
    }
    // Numbers of 8 bytes, as a row's position, under words of 4: each word is one half of a number,
    // and what bounds it bounds no number.
    let halves = |f: AssertData| {
        let mut c = operator(&|b| in_one(b, After::ANumber));
        c.inputs[0].view.cells = vec![CellData {
            buffer: BufferIx(ONE),
            offset: AffineData {
                linear: line(0, &[(8, 0)]),
                words: vec![],
            },
            width: 8,
        }];
        c.events[0].int_pre = vec![f];
        (
            tied_somehow(&at, &c, &c.inputs[0]).is_some(),
            largest(&at, &c, &c.inputs[0]),
        )
    };
    assert_eq!(
        halves(fact(2 * TABLE_ROWS, vec![(-1, of(own()))])),
        (true, (None, true)),
        "both halves of each"
    );
    assert_eq!(
        halves(fact(TABLE_ROWS, vec![(-1, of(line(0, &[(2, 0)])))])),
        (true, (None, true)),
        "the first halves"
    );
    assert_eq!(
        halves(fact(TABLE_ROWS, vec![(-1, of(far(2 * TABLE_ROWS)))])),
        (false, (None, false)),
        "behind them"
    );
    let whole = fact(
        TABLE_ROWS,
        vec![(-1, word_of(line(0, &[(1, 0)]), WordKindData::I64))],
    );
    assert_eq!(
        halves(whole),
        (false, (Some(9), false)),
        "a word as wide as they are"
    );
    // Two numbers a row: the fact goes through all of them by one coordinate, or by the port's own
    // two.
    let two = |cell: LinearData, f: AssertData| {
        let mut c = operator(&|b| in_one(b, After::ANumber));
        let view = &mut c.inputs[0].view;
        (view.rank, view.bounds) = (2, vec![line(TABLE_ROWS, &[]), line(TOP, &[])]);
        view.cells[0].offset.linear = cell;
        c.events[0].int_pre = vec![f];
        (
            by_facts_alone(&at, &c, &c.inputs[0]).is_some(),
            tied_somehow(&at, &c, &c.inputs[0]).is_some(),
        )
    };
    let cell = || line(0, &[(4 * TOP, 0), (4, 1)]);
    let all = TABLE_ROWS * TOP;
    assert_eq!(
        two(cell(), fact(all, vec![(-1, of(own()))])),
        (false, false),
        "a bound of all numbers"
    );
    assert_eq!(
        two(cell(), fact(all, vec![(-1, of(own())), (1, of(far(all)))])),
        (false, true),
        "a tie of all numbers"
    );
    let by_two = |terms: &[(i64, u64)]| AssertData::AllHold {
        rank: 2,
        bounds: vec![line(TABLE_ROWS, &[]), line(TOP, &[])],
        guards: vec![],
        conclusion: AffineData {
            linear: line(9, &[]),
            words: vec![(-1, of(line(0, terms)))],
        },
    };
    assert_eq!(
        two(cell(), by_two(&[(TOP, 0), (1, 1)])),
        (true, false),
        "the word itself"
    );
    assert_eq!(
        two(cell(), by_two(&[(1, 1), (TOP, 0)])),
        (true, false),
        "the same in another order"
    );
    assert_eq!(
        two(cell(), by_two(&[(1, 0), (TABLE_ROWS, 1)])),
        (false, false),
        "a bound by another way through all of them"
    );
}
