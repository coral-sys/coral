//! The walk of an `AllHold` fact: a bad word is found wherever it lies in the box unless a guard
//! excludes it, and on random small boxes `ints_ok` gives the answer, cause included, of a plain
//! loop over every point of the box.
use coral_plan_analysis::args::*;
use coral_plan_analysis::byte_memory::ByteMemory;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::BufferIx;
use coral_tester_facts::int_facts::{guards_at, ints_ok};
use coral_tester_facts::ints_refusal::{IntsCause, IntsRefusal};
use coral_spec::model::value::WordKindData;

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

/// `k * buffer[index] + linear`, `i32` words.
fn word(k: i64, buffer: u64, index: LinearData, linear: LinearData) -> AffineData {
    AffineData {
        linear,
        words: vec![(
            k,
            WordData {
                buffer: BufferIx(buffer),
                index,
                kind: WordKindData::I32,
            },
        )],
    }
}

/// The `i32` buffers `bufs`, each on its own device; a byte past a buffer's end is not known.
fn memory(bufs: &[&[i32]]) -> (ByteMemory, RealArgs) {
    let (mut m, mut a) = (
        ByteMemory::empty(),
        RealArgs {
            ints: vec![],
            base: vec![],
        },
    );
    for (device, b) in (0..).zip(bufs) {
        let at = DeviceAddr { device, offset: 64 };
        assert!(m.put(at, b.iter().flat_map(|x| x.to_le_bytes()).collect()));
        a.base.push(at);
    }
    (m, a)
}

fn all_hold(bounds: &[i64], guards: Vec<AffineData>, conclusion: AffineData) -> AssertData {
    let bounds: Vec<LinearData> = bounds.iter().map(|&b| lin(b, vec![])).collect();
    AssertData::AllHold {
        rank: bounds.len() as u64,
        bounds,
        guards,
        conclusion,
    }
}

const REQUESTS: usize = 4;
const SLOTS: usize = 16;
const PAGES: i32 = 9;

/// A block table's two facts, `0 <= table[r, s]` and `table[r, s] <= PAGES - 1`, over the slots
/// `s < live[r]`.
fn table_facts() -> [AssertData; 2] {
    let at = || {
        lin(
            0,
            vec![(SLOTS as i64, VarData::Dim(0)), (1, VarData::Dim(1))],
        )
    };
    let live = || {
        word(
            1,
            1,
            lin(0, vec![(1, VarData::Dim(0))]),
            lin(-1, vec![(-1, VarData::Dim(1))]),
        )
    };
    let bounds = [REQUESTS as i64, SLOTS as i64];
    [
        all_hold(&bounds, vec![live()], word(1, 0, at(), lin(0, vec![]))),
        all_hold(
            &bounds,
            vec![live()],
            word(-1, 0, at(), lin(i64::from(PAGES) - 1, vec![])),
        ),
    ]
}

/// The answer for a table of page 1 with `bad` at slot `x`, every request having `live` slots.
fn table_with(x: usize, bad: i32, live: i32) -> Result<(), IntsRefusal> {
    let mut table = [1; REQUESTS * SLOTS];
    table[x] = bad;
    let (m, a) = memory(&[&table, &[live; REQUESTS]]);
    ints_ok(&table_facts(), &m, &a)
}

/// One bad word at the first, a middle and the last point is refused with the fact it breaks; the
/// nearest good words are accepted, and so is a bad word in a slot the guard excludes.
#[test]
fn a_bad_word_is_found_wherever_it_lies() {
    let (all, half) = (SLOTS as i32, SLOTS as i32 / 2);
    let negative = |fact| {
        Err(IntsRefusal {
            fact,
            cause: IntsCause::Negative,
        })
    };
    for x in [
        0,
        1,
        SLOTS - 1,
        SLOTS,
        REQUESTS * SLOTS / 2 + 3,
        REQUESTS * SLOTS - 1,
    ] {
        assert_eq!(table_with(x, -1, all), negative(0), "{x}");
        assert_eq!(table_with(x, PAGES, all), negative(1), "{x}");
        assert_eq!(table_with(x, 0, all), Ok(()), "{x}");
        assert_eq!(table_with(x, PAGES - 1, all), Ok(()), "{x}");
    }
    for r in 0..REQUESTS {
        let first_dead = r * SLOTS + SLOTS / 2;
        assert_eq!(table_with(first_dead, -1, half), Ok(()), "{r}");
        assert_eq!(table_with(first_dead, PAGES, half), Ok(()), "{r}");
        assert_eq!(table_with(first_dead - 1, -1, half), negative(0), "{r}");
        assert_eq!(table_with(first_dead - 1, PAGES, half), negative(1), "{r}");
    }
}

/// Every point of the box, the last coordinate fastest.
fn points(bounds: &[i64]) -> Vec<Vec<i64>> {
    bounds.iter().fold(vec![vec![]], |ps, &b| {
        ps.iter()
            .flat_map(|p| (0..b).map(move |x| [p.as_slice(), &[x]].concat()))
            .collect()
    })
}

/// The answer by definition: every guard has a value at every point; then the first guarded point,
/// in order, where the conclusion has no value or is negative.
fn by_definition(
    m: &ByteMemory,
    a: &RealArgs,
    bounds: &[i64],
    gs: &[AffineData],
    c: &AffineData,
) -> Result<(), IntsCause> {
    let ps = points(bounds);
    let held: Option<Vec<bool>> = ps.iter().map(|p| guards_at(m, a, p, gs)).collect();
    let held = held.ok_or(IntsCause::GuardUndefined)?;
    for (p, _) in ps.iter().zip(held).filter(|(_, h)| *h) {
        match affine_at(m, a, p, c) {
            None => return Err(IntsCause::ValueUndefined),
            Some(v) if v < 0 => return Err(IntsCause::Negative),
            Some(_) => {}
        }
    }
    Ok(())
}

/// A fixed sequence of numbers (xorshift).
struct Numbers(u64);

impl Numbers {
    fn within(&mut self, lo: i64, hi: i64) -> i64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        lo + ((self.0 >> 8) % (hi - lo + 1) as u64) as i64
    }

    fn linear(&mut self, rank: usize, constant: (i64, i64), coef: (i64, i64)) -> LinearData {
        let c = self.within(constant.0, constant.1);
        lin(
            c,
            (0..rank as u64)
                .map(|d| (self.within(coef.0, coef.1), VarData::Dim(d)))
                .collect(),
        )
    }

    /// A linear term, half the time with a word whose index may pass the end of the known words.
    fn affine(&mut self, rank: usize, constant: (i64, i64)) -> AffineData {
        let linear = self.linear(rank, constant, (-2, 2));
        if self.within(0, 1) == 0 {
            return AffineData {
                linear,
                words: vec![],
            };
        }
        let index = self.linear(rank, (0, 2), (0, 2));
        word([-1, 1][self.within(0, 1) as usize], 0, index, linear)
    }
}

/// 40,000 random facts over boxes of up to three coordinates below 5 with up to three guards: the
/// walk's answer is the definition's, and each kind of answer occurs over 500 times.
#[test]
fn random_boxes_agree_with_the_definition() {
    let mut n = Numbers(0x9e37_79b9_7f4a_7c15);
    let mut seen = [0; 4];
    for case in 0..40_000 {
        let table: Vec<i32> = (0..9).map(|_| n.within(-2, 6) as i32).collect();
        let (m, a) = memory(&[&table]);
        let bounds: Vec<i64> = (0..n.within(0, 3))
            .map(|_| n.within(0, 12).min(4))
            .collect();
        let guards: Vec<AffineData> = (0..n.within(0, 3))
            .map(|_| n.affine(bounds.len(), (-1, 6)))
            .collect();
        let c = n.affine(bounds.len(), (0, 9));
        let want = by_definition(&m, &a, &bounds, &guards, &c);
        let got = ints_ok(&[all_hold(&bounds, guards, c)], &m, &a).map_err(|e| e.cause);
        assert_eq!(got, want, "case {case}, box {bounds:?}");
        seen[match got {
            Ok(()) => 0,
            Err(IntsCause::Negative) => 1,
            Err(IntsCause::ValueUndefined) => 2,
            Err(_) => 3,
        }] += 1;
    }
    assert!(seen.iter().all(|&k| k > 500), "{seen:?}");
}
