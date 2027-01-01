//! The attention put together from what each chip has of it, against the operator over the whole
//! pool; and the store of a row on the one chip that has its page. Eight chips, two pages each.
use super::*;
use crate::builder::ModuleBuilder;
use crate::calls::{Generation, PinnedCall};
use crate::cases::{finish, write_case, write_text, OnChips};
use crate::emit::dense::tests::by_meaning::at_the_ends;
use crate::emit::latent::tests::{
    cell, one_head, query, scores_of, weight, words, GAIN, HEADS, LATENT, MADE, NOPE, ROPE, VALUE,
    WIDE,
};
use crate::emit::pages::tests::{anything, bits};
use crate::ir::Module;
use crate::layout::MeshShape;
use crate::tests::near::{
    exact, is_seen, limit, numbers_of, sum, times, NearNumber, BF16, F32_, FUNCTION,
};
use coral_plan_schema::program::{
    ProgramArrayWire, ProgramGivesWire, ProgramPlaceWire, ProgramResultWire, ProgramTakesWire,
};

const CHIPS: usize = 8;
/// Pages a chip, positions a page, and places in a request's list.
const OWN: usize = 2;
const C: usize = 4;
const M: usize = 4;
const ROWS: usize = 12;

/// Four requests; page `p` lies on chip `p / 2`, and page 0, which all lists are filled up with, is
/// nobody's.
/// - Request 0 has all its pages on chip 3, and one row.
/// - Request 1 has one on each of four chips, and three rows.
/// - Request 2 is one row long: its only page is just begun.
/// - Request 3 brings five rows over a page's border, on three chips.
const PAGES: [[usize; M]; 6] = [
    [6, 7, 0, 0],
    [1, 4, 9, 14],
    [10, 0, 0, 0],
    [3, 12, 5, 0],
    [0; M],
    [0; M],
];
const LENS: [i64; 6] = [7, 15, 1, 10, 77, -7];
const STARTS: [usize; 7] = [0, 1, 4, 5, 10, 10, 10];

/// The live rows: each one's request and position.
fn live() -> Vec<(usize, usize)> {
    let of = |r: usize| {
        let own = STARTS[r + 1] - STARTS[r];
        let len = LENS[r] as usize;
        (len - own..len).map(move |j| (r, j))
    };
    (0..4).flat_map(of).collect()
}

/// What a wrong program would do.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fault {
    None,
    /// This chip's largest score is a zero.
    NoMost(usize),
    /// It is minus infinity, as if the chip saw nothing.
    Endless(usize),
    /// Its sum of the weights is.
    NoTotal(usize),
    /// Its values are.
    NoValues(usize),
    /// Two chips have each other's largest score.
    Exchanged(usize, usize),
    /// Every chip's part counts as if it had the largest score of all.
    AsTheLargest,
    /// The positions of this page are counted on two chips.
    OnTwo(usize),
    /// Or on none.
    OnNone(usize),
}

/// One head of row `t` in the order of the program: each chip's three numbers, then the maximum and
/// the sums over the chips.
fn head_in_parts(t: usize, (r, own): (usize, usize), h: usize, fault: Fault) -> Vec<NearNumber> {
    let q = query(t, h);
    let asks = [exact(&q[..NOPE]), exact(&q[NOPE..])];
    let w = weight();
    let w = &w[h * MADE * LATENT..][..MADE * LATENT];
    let mut shares = vec![];
    for chip in 0..=CHIPS {
        // The ninth stands for a second one that counts a page of another.
        let mine = |page: usize| match fault {
            Fault::OnTwo(p) if chip == CHIPS => page == p,
            Fault::OnNone(p) if page == p => false,
            _ => page / OWN == chip,
        };
        let seen: Vec<usize> = (0..=own).filter(|j| mine(PAGES[r][j / C])).collect();
        if seen.is_empty() {
            continue;
        }
        let run = |first: usize, n: usize| -> Vec<Vec<NearNumber>> {
            let one = |j: &usize| -> Vec<f64> {
                let place = PAGES[r][j / C] * C + j % C;
                (first..first + n).map(|e| cell(place, e)).collect()
            };
            seen.iter().map(|j| exact(&one(j))).collect()
        };
        let (latents, keys) = (run(0, LATENT), run(LATENT, ROPE));
        let scores = scores_of([&asks[0], &asks[1]], w, GAIN, &latents, &keys);
        let most = highest(&scores);
        let weights: Vec<NearNumber> = scores.iter().map(|s| power(*s, most)).collect();
        let added = |x: Vec<NearNumber>| sum(&x, &[(x.len(), F32_)]);
        let mixed: Vec<NearNumber> = (0..LATENT)
            .map(|l| {
                added(
                    weights
                        .iter()
                        .zip(&latents)
                        .map(|(w, c)| w.times(c[l]))
                        .collect(),
                )
            })
            .collect();
        let values = times(&exact(&w[NOPE * LATENT..]), &mixed);
        shares.push((chip, most, added(weights), values));
    }
    let most_of = |chip: usize| shares.iter().find(|s| s.0 == chip).map(|s| s.1);
    let zero = NearNumber { v: 0.0, off: 0.0 };
    let largest = highest(&shares.iter().map(|s| s.1).collect::<Vec<_>>());
    let mut both = vec![vec![]; VALUE + 1];
    for (chip, most, total, values) in &shares {
        let most = match fault {
            Fault::NoMost(k) if k == *chip => zero,
            Fault::Endless(k) if k == *chip => NearNumber {
                v: f64::NEG_INFINITY,
                off: 0.0,
            },
            Fault::Exchanged(a, b) if a == *chip => most_of(b).unwrap_or(*most),
            Fault::Exchanged(a, b) if b == *chip => most_of(a).unwrap_or(*most),
            Fault::AsTheLargest => largest,
            _ => *most,
        };
        let factor = power(most, largest);
        let gone = |what: bool, x: NearNumber| if what { zero } else { x };
        for (all, x) in both.iter_mut().zip(values) {
            let x = gone(fault == Fault::NoValues(*chip), *x);
            all.push(x.times(factor).rounded(F32_));
        }
        let total = gone(fault == Fault::NoTotal(*chip), *total);
        both[VALUE].push(total.times(factor).rounded(F32_));
    }
    let added: Vec<NearNumber> = both.iter().map(|x| sum(x, &[(CHIPS, F32_)])).collect();
    let share = at_the_ends(added[VALUE], F32_, |t| 1.0 / t);
    added[..VALUE].iter().map(|x| x.times(share)).collect()
}

/// The largest of `x`, and how far it may be off.
fn highest(x: &[NearNumber]) -> NearNumber {
    let more = |a: NearNumber, b: &NearNumber| NearNumber {
        v: a.v.max(b.v),
        off: a.off.max(b.off),
    };
    x.iter().fold(x[0], more)
}

/// `exp(x - most)`.
fn power(x: NearNumber, most: NearNumber) -> NearNumber {
    if x.v == f64::NEG_INFINITY {
        return NearNumber { v: 0.0, off: 0.0 };
    }
    let less = NearNumber { v: -most.v, ..most };
    at_the_ends(sum(&[x, less], &[(1, F32_)]), FUNCTION, f64::exp)
}

/// All live rows in bf16, head by head.
fn attended(fault: Fault) -> Vec<NearNumber> {
    let of = |(t, at): (usize, (usize, usize))| {
        (0..HEADS).flat_map(move |h| head_in_parts(t, at, h, fault))
    };
    let all = live().into_iter().enumerate().flat_map(of);
    all.map(|x| x.rounded(BF16)).collect()
}

/// The same numbers by the operator over the whole pool, which knows of no chips.
fn uncut() -> Vec<f64> {
    let w = weight();
    let mut out = vec![];
    for (t, (r, own)) in live().into_iter().enumerate() {
        for h in 0..HEADS {
            let q = query(t, h);
            let run = |first: usize, n: usize| -> Vec<Vec<NearNumber>> {
                let one = |j: usize| -> Vec<f64> {
                    let place = PAGES[r][j / C] * C + j % C;
                    (first..first + n).map(|e| cell(place, e)).collect()
                };
                (0..=own).map(|j| exact(&one(j))).collect()
            };
            let asks = [exact(&q[..NOPE]), exact(&q[NOPE..])];
            let own = &w[h * MADE * LATENT..][..MADE * LATENT];
            let made = one_head(&asks, own, GAIN, &run(0, LATENT), &run(LATENT, ROPE));
            out.extend(numbers_of(&made));
        }
    }
    out
}

/// Each chip's part of the pool: `written` places have their latent and key, all else is any bits.
fn pools(written: &[usize]) -> OnChips {
    let number = Element::Bf16;
    let wide = OWN * C * WIDE;
    let mut all: Vec<f64> = (0..CHIPS * wide).map(|i| anything(number, i)).collect();
    for place in written {
        for e in 0..LATENT + ROPE {
            all[place * WIDE + e] = bits(number, cell(*place, e));
        }
    }
    all.chunks(wide).map(<[f64]>::to_vec).collect()
}

fn array(element: Element, shape: &[usize], place: ProgramPlaceWire) -> ProgramArrayWire {
    ProgramArrayWire {
        element,
        shape: shape.iter().map(|n| *n as u64).collect(),
        place,
    }
}

/// A builder whose first values, `pools` of them, are the chip's own parts of so many pools, their
/// positions in pairs, and whose others are `more`, whole on every chip.
fn over_parts(pools: usize, donated: bool, more: &[(Element, Vec<usize>)]) -> ModuleBuilder {
    over_parts_of([OWN, C / 2, 2, WIDE], pools, donated, more)
}

/// The same for parts of another shape.
fn over_parts_of(
    part: [usize; 4],
    pools: usize,
    donated: bool,
    more: &[(Element, Vec<usize>)],
) -> ModuleBuilder {
    let mut arrays: Vec<ProgramArrayWire> = (0..pools * CHIPS)
        .map(|k| {
            let place = ProgramPlaceWire::OnChip((k % CHIPS) as u32);
            array(Element::U16, &part, place)
        })
        .collect();
    let whole = |(e, shape): &(Element, Vec<usize>)| array(*e, shape, ProgramPlaceWire::Whole);
    arrays.extend(more.iter().map(whole));
    let takes = arrays
        .into_iter()
        .enumerate()
        .map(|(i, array)| ProgramTakesWire {
            slot: i as u32,
            array,
            donated: donated && i < pools * CHIPS,
        });
    let mesh = MeshShape {
        chips: CHIPS as u64,
    };
    ModuleBuilder::new(mesh, takes.collect()).expect("arrays that fit the mesh")
}

fn on_all(x: Vec<f64>) -> OnChips {
    vec![x; CHIPS]
}

const ASKS: LatentAsks = LatentAsks {
    stays: Val(1),
    turned: Val(2),
    weight: Val(3),
};

fn attention(calls: &PinnedCalls) -> Module {
    tried(calls).expect("fits")
}

fn tried(calls: &PinnedCalls) -> Result<Module, EmitError> {
    let bf16 = Element::Bf16;
    let ints = Element::I32;
    let mut b = over_parts(
        1,
        false,
        &[
            (bf16, vec![ROWS, HEADS * NOPE]),
            (bf16, vec![ROWS, HEADS * ROPE]),
            (bf16, vec![HEADS * MADE, LATENT]),
            (ints, vec![6, M]),
            (ints, vec![6]),
            (ints, vec![7]),
        ],
    );
    let over = KeyValuePages {
        pool: Val(0),
        pages: Val(4),
        lens: Val(5),
        starts: Val(6),
        high: None,
    };
    let out = attend(&mut b, &words(bf16), ASKS, over, calls)?;
    Ok(finish(b, vec![out]))
}

fn queries() -> [Vec<f64>; 2] {
    let count = live().len();
    let part = |from: usize, to: usize| -> Vec<f64> {
        let one = |i: usize| {
            let (t, h) = (i / HEADS, i % HEADS);
            if t < count {
                query(t, h)[from..to].to_vec()
            } else {
                vec![f64::NAN; to - from]
            }
        };
        (0..ROWS * HEADS).flat_map(one).collect()
    };
    [part(0, NOPE), part(NOPE, NOPE + ROPE)]
}

/// Each place that a request has.
fn written() -> Vec<usize> {
    let of = |r: usize| (0..LENS[r] as usize).map(move |j| PAGES[r][j / C] * C + j % C);
    (0..4).flat_map(of).collect()
}

#[test]
fn the_chips_parts_make_the_attention_of_the_whole() {
    let right = attended(Fault::None);
    let apart = right.iter().zip(uncut()).map(|(a, b)| (a.v - b).abs());
    assert!(apart.fold(0.0, f64::max) < 1e-12, "not the operator's");
    let mut out = numbers_of(&right);
    // The rows past the live ones have queries that are no numbers, and hand on zeros.
    out.resize(ROWS * HEADS * VALUE, 0.0);
    let [stays, turned] = queries();
    let tables = [
        PAGES.concat().iter().map(|p| *p as f64).collect(),
        LENS.iter().map(|n| *n as f64).collect(),
        STARTS.iter().map(|n| *n as f64).collect(),
    ];
    let mut given = vec![pools(&written())];
    given.extend([stays, turned, weight()].map(on_all));
    given.extend(tables.map(on_all));
    let tolerance = limit(&right);
    assert!(tolerance < 1.02 * BF16, "{tolerance}");
    write_case(
        "attend-latent-dealt",
        &attention(&crate::calls::plain()),
        &given,
        &[on_all(out)],
        tolerance,
    );
}

/// Every fault that the putting together can have moves a result by more than ten times what a
/// right one may be off. A maximum over the chips that forgets a chip is none: every chip's factor
/// changes by the same, and it goes out again by the division.
#[test]
fn a_part_of_a_chip_that_is_wrong_is_far_past_the_limit() {
    let right = attended(Fault::None);
    for fault in [
        Fault::NoMost(2),
        Fault::Endless(2),
        Fault::NoTotal(2),
        Fault::NoValues(2),
        Fault::Exchanged(0, 2),
        Fault::AsTheLargest,
        Fault::OnTwo(4),
        Fault::OnNone(4),
    ] {
        is_seen(&format!("{fault:?}"), &right, &attended(fault));
    }
}

/// How many numbers of each row of `x` are not equal to those of `y`: of a value and itself, those
/// that are no number.
fn unlike(b: &mut ModuleBuilder, x: Val, y: Val) -> Val {
    let is = b.compare(Order::Ne, x, y).expect("fits");
    let is = b.convert(is, Element::I32).expect("fits");
    b.reduce(Fold::Add, is, &[1]).expect("fits")
}

/// **A row with a number that is none is sick on every chip, and no other row changes by a bit.**
/// One latent on chip 4 alone is a NaN, which the rows of request 1 see; and row 5, of request 3,
/// has one in its own query. The program attends twice, with those and without, and says itself of
/// each row how many of its numbers are none, and how many are not the healthy ones' bits.
#[test]
fn a_sick_row_is_sick_on_every_chip_and_alone() {
    let (bf16, i32) = (Element::Bf16, Element::I32);
    let stays = (bf16, vec![ROWS, HEADS * NOPE]);
    let given = [
        stays.clone(),
        stays,
        (bf16, vec![ROWS, HEADS * ROPE]),
        (bf16, vec![HEADS * MADE, LATENT]),
        (i32, vec![6, M]),
        (i32, vec![6]),
        (i32, vec![7]),
    ];
    let mut b = over_parts(2, false, &given);
    let mut twice = vec![];
    for of in 0..2 {
        let asks = LatentAsks {
            stays: Val(2 + of),
            turned: Val(4),
            weight: Val(5),
        };
        let over = KeyValuePages {
            pool: Val(of),
            pages: Val(6),
            lens: Val(7),
            starts: Val(8),
            high: None,
        };
        let none = crate::calls::plain();
        twice.push(attend(&mut b, &words(bf16), asks, over, &none).expect("fits"));
    }
    let sick = unlike(&mut b, twice[1], twice[1]);
    let bits = [0, 1].map(|of| b.bits_as(twice[of], Element::U16).expect("fits"));
    let moved = unlike(&mut b, bits[0], bits[1]);
    let module = finish(b, vec![sick, moved]);

    let healthy = pools(&written());
    let mut ill = healthy.clone();
    // Page 9 is the second of chip 4; its third position, a number of its latent.
    ill[4][(C + 2) * WIDE + 1] = f64::from(0x7FC0);
    let [stays, turned] = queries();
    let mut own = stays.clone();
    own[5 * HEADS * NOPE + 1] = f64::NAN;
    let of_all = [stays, own, turned, weight()].map(on_all);
    let tables = [
        PAGES.concat().iter().map(|p| *p as f64).collect(),
        LENS.iter().map(|n| *n as f64).collect(),
        STARTS.iter().map(|n| *n as f64).collect(),
    ];
    let mut given = vec![healthy, ill];
    given.extend(of_all);
    given.extend(tables.map(on_all));
    // Every number of a head that saw the NaN is none. In row 5 that is its first head alone.
    let row = |t: usize| match t {
        1..=3 => (HEADS * VALUE) as f64,
        5 => VALUE as f64,
        _ => 0.0,
    };
    let sick: Vec<f64> = (0..ROWS).map(row).collect();
    let left = [on_all(sick.clone()), on_all(sick)];
    write_case("attend-latent-dealt-sick", &module, &given, &left, 0.0);
}

/// **A chip that sees nothing of a row** may hand on any largest score that is no NaN: the least
/// finite f32, as the program and its kernel do, or minus infinity, and no bit of a row that
/// another chip sees changes. Its sums have to be the number 0: where they are no number the row is
/// none on every chip, and no other row changes. The program puts the same parts together four
/// times and counts itself: with the least f32, with minus infinity, and with one chip's total,
/// then one chip's values, a NaN.
#[test]
fn a_chip_that_sees_nothing_may_say_minus_infinity_but_has_zeros() {
    let (rows, value) = (4, 3);
    let a_head = [rows, HEADS].map(|n| n as u64);
    let shapes = [
        vec![rows, HEADS],
        vec![rows, HEADS],
        vec![rows, HEADS, value],
    ];
    // The largest scores twice, the total twice, the values twice.
    let of = [0, 0, 1, 1, 2, 2];
    let arrays = of.iter().flat_map(|a| {
        let on = |k| array(Element::F32, &shapes[*a], ProgramPlaceWire::OnChip(k));
        (0..CHIPS as u32).map(on).collect::<Vec<_>>()
    });
    let takes = arrays.enumerate().map(|(i, array)| ProgramTakesWire {
        slot: i as u32,
        array,
        donated: false,
    });
    let mesh = MeshShape {
        chips: CHIPS as u64,
    };
    let mut b = ModuleBuilder::new(mesh, takes.collect()).expect("arrays that fit the mesh");
    let mut bits = vec![];
    let mut whole = vec![];
    for [most, total, values] in [[0, 2, 4], [1, 2, 4], [0, 3, 4], [0, 2, 5]] {
        let [most, total, values] = [most, total, values].map(Val);
        let share = super::ChipsPart {
            most,
            total,
            values,
        };
        let made = super::together(&mut b, share).expect("fits");
        let made = b
            .reshape(made, &[a_head[0], (HEADS * value) as u64])
            .expect("fits");
        bits.push(b.bits_as(made, Element::U32).expect("fits"));
        whole.push(made);
    }
    let mut left = vec![];
    for k in 1..4 {
        left.push(unlike(&mut b, bits[0], bits[k]));
        left.push(unlike(&mut b, whole[k], whole[k]));
    }
    let module = finish(b, left);

    // Row 0 is seen by all chips but 2, row 1 by chip 5 alone, row 2 by all, and row 3, none of the
    // step's, by none.
    let sees = |chip: usize, t: usize| match t {
        0 => chip != 2,
        1 => chip == 5,
        t => t == 2,
    };
    let part = |count: usize, empty: f64, one: &dyn Fn(usize) -> f64| -> OnChips {
        let of = |chip: usize| {
            let at = |i: usize| match sees(chip, i / (count * HEADS)) {
                true => one(chip * 31 + i),
                false => empty,
            };
            (0..rows * HEADS * count).map(at).collect()
        };
        (0..CHIPS).map(of).collect()
    };
    let score = |i: usize| (i * 7 % 13) as f64 / 4.0 - 1.0;
    let total = part(1, 0.0, &|i| 1.0 + (i % 5) as f64 / 8.0);
    let values = part(value, 0.0, &|i| (i * 5 % 11) as f64 / 8.0 - 0.5);
    let (mut no_total, mut no_values) = (total.clone(), values.clone());
    no_total[2][..HEADS].fill(f64::NAN);
    no_values[2][0] = f64::NAN;
    let given = [
        part(1, f64::from(f32::MIN), &score),
        part(1, f64::NEG_INFINITY, &score),
        total,
        no_total,
        values,
        no_values,
    ];
    let all = (HEADS * value) as f64;
    // Minus infinity on every chip makes no number: a row of nobody's.
    let nobodys = vec![0.0, 0.0, 0.0, all];
    let first = |n: f64| vec![n, 0.0, 0.0, 0.0];
    let left = [
        nobodys.clone(),
        nobodys,
        first(all),
        first(all),
        first(1.0),
        first(1.0),
    ];
    write_case(
        "attend-latent-dealt-empty",
        &module,
        &given,
        &left.map(on_all),
        0.0,
    );
}

/// The kernel that gives a chip's three parts is taken by its types and the gain. It is told which
/// chip it is on, and the tables go to it as they are.
#[test]
fn a_kernel_for_a_chips_parts_is_taken() {
    let ty = |element, shape: &[usize]| Type {
        element,
        shape: shape.iter().map(|n| *n as u64).collect(),
    };
    let (bf16, f32, i32) = (Element::Bf16, Element::F32, Element::I32);
    let kernel = |role, gain: (u64, u64)| PinnedCall {
        role,
        name: "attend_part".into(),
        generation: Generation::V6e,
        text: String::new(),
        sha256: [0; 32],
        inputs: vec![
            ty(bf16, &[ROWS, HEADS, NOPE + ROPE]),
            ty(bf16, &[HEADS * MADE, LATENT]),
            ty(Element::U16, &[OWN, C / 2, 2, WIDE]),
            ty(i32, &[6, M]),
            ty(i32, &[6]),
            ty(i32, &[7]),
            ty(i32, &[]),
        ],
        outputs: vec![
            ty(f32, &[ROWS, HEADS]),
            ty(f32, &[ROWS, HEADS]),
            ty(f32, &[ROWS, HEADS, VALUE]),
        ],
        constants: vec![("gain".into(), gain.0, gain.1)],
    };
    // A program with a list is refused where none of it fits.
    let taken = |call| match tried(&PinnedCalls::of(Generation::V6e, vec![call])) {
        Ok(m) => m.calls.len(),
        Err(EmitError::NoKernel {
            role: CallRole::AttendLatentPart,
            ..
        }) => 0,
        Err(why) => panic!("{why:?}"),
    };
    assert_eq!(taken(kernel(CallRole::AttendLatentPart, GAIN)), 1);
    assert_eq!(taken(kernel(CallRole::AttendLatentPart, (1, 1))), 0);
    assert_eq!(taken(kernel(CallRole::AttendLatentRead, GAIN)), 0);
}

/// The least f32 less any score up to 2^102 in size is a finite number whose exponential is 0.
#[test]
fn a_chip_without_a_position_has_no_part_and_no_infinity() {
    let least = f32::from_bits(0xFF7F_FFFF);
    assert_eq!(least, f32::MIN);
    for top in [
        0.0,
        1.0,
        -1.0,
        1e10,
        -1e10,
        102_f32.exp2(),
        -(102_f32.exp2()),
    ] {
        let below = least - top;
        assert!(below.is_finite() && below.exp() == 0.0, "{top}: {below}");
    }
    // No minus infinity is in the text but the one that a maximum over the chips begins with.
    let text = crate::cases::shown(&attention(&crate::calls::plain()));
    let begun = text.lines().filter(|l| l.contains("0xFF800000"));
    assert!(begun.clone().count() > 0 && begun.clone().all(|l| l.contains("%i")));
}

/// A row goes to the one chip that has its page, and nothing else changes on any chip.
#[test]
fn a_row_is_stored_on_the_chip_that_has_its_page() {
    // The first and the last place of the pool, two of one pair, one that stores nothing, and one
    // of a chip in the middle.
    let slots: [i64; 6] = [0, 63, -1, 26, 27, 34];
    let rows = slots.len();
    let part = |n: usize| (Element::U16, vec![rows, n]);
    let given = [(Element::I64, vec![rows]), part(LATENT), part(ROPE)];
    let stored = |once| {
        let mut b = over_parts(1, true, &given);
        let left = keep_own(&mut b, Val(0), Val(1), Val(2), Val(3), once).expect("fits");
        let gives = (0..CHIPS).map(|k| ProgramGivesWire {
            into: ProgramResultWire::InPlace(k as u32),
            array: array(
                Element::U16,
                &[OWN, C / 2, 2, WIDE],
                ProgramPlaceWire::OnChip(k as u32),
            ),
        });
        b.finish(vec![left], gives.collect()).expect("in place")
    };
    let new = |seed: usize, n: usize| -> Vec<f64> {
        let one = |i| anything(Element::Bf16, i + 1000 * seed);
        (0..rows * n).map(one).collect()
    };
    let (latents, keys) = (new(1, LATENT), new(2, ROPE));
    let before = pools(&[]);
    let mut after = before.concat();
    for (t, slot) in slots.iter().enumerate().filter(|(_, s)| **s >= 0) {
        let at = *slot as usize * WIDE;
        after[at..at + LATENT].copy_from_slice(&latents[t * LATENT..][..LATENT]);
        after[at + LATENT..at + LATENT + ROPE].copy_from_slice(&keys[t * ROPE..][..ROPE]);
    }
    let after = after.chunks(OWN * C * WIDE).map(<[f64]>::to_vec).collect();
    let numbers = [
        before,
        on_all(slots.iter().map(|s| *s as f64).collect()),
        on_all(latents),
        on_all(keys),
    ];
    let after = [after];
    write_case("keep-latent-dealt", &stored(false), &numbers, &after, 0.0);
    write_case(
        "keep-latent-dealt-once",
        &stored(true),
        &numbers,
        &after,
        0.0,
    );
}

/// Two layers of DeepSeek-V2-Lite's attention at the sizes of a server, by the pinned kernel, the
/// second over what the first gives: for the compiler of the real chips, which has to keep the two
/// exchanges of a layer, each once and of its type, and to make no second pool.
#[test]
fn two_layers_at_a_servers_sizes_have_a_text() {
    let (bf16, i32) = (Element::Bf16, Element::I32);
    let calls = crate::calls::pinned(Generation::V6e);
    let gain = (1_419_538_855_528_081, 1 << 50);
    let words = [1, 16, 128, 64, 512, 128, gain.0, gain.1, 0];
    let of_many = [32, 64, 128, 256, 512, 1024, 2048].map(|rows: usize| (rows, rows.min(256)));
    let of_few = [512, 1024, 2048].map(|rows| (rows, 32));
    for (rows, requests) in of_many.into_iter().chain(of_few) {
        let more = [
            (bf16, vec![rows, 16 * 128]),
            (bf16, vec![rows, 16 * 64]),
            (bf16, vec![16 * 256, 512]),
            (i32, vec![requests, 512]),
            (i32, vec![requests]),
            (i32, vec![requests + 1]),
        ];
        let mut b = over_parts_of([2560, 128, 2, 640], 2, false, &more);
        let over = |pool| KeyValuePages {
            pool: Val(pool),
            pages: Val(5),
            lens: Val(6),
            starts: Val(7),
            high: None,
        };
        let asks = |stays| LatentAsks {
            stays,
            turned: Val(3),
            weight: Val(4),
        };
        let first = attend(&mut b, &words, asks(Val(2)), over(0), &calls).expect("fits");
        let second = attend(&mut b, &words, asks(first), over(1), &calls).expect("fits");
        let module = finish(b, vec![second]);
        assert_eq!(module.calls.len(), 1, "one kernel, called by both layers");
        write_text(
            &format!("exchanges-attend-dealt-r{rows}-q{requests}"),
            &module,
        );
    }
}
