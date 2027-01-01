//! The store and the attention against the operator's meaning, position by position: the weight
//! makes every head's key and value of a latent, then the heads attend.
use super::*;
use crate::calls::{Generation, PinnedCall};
use crate::cases::{write_case, write_text};
use crate::emit::dense::tests::by_meaning::{at_the_ends, weighed};
use crate::emit::pages::tests::{
    anything, array, bits, kept, module, small, written, C, M, P, ROWS, STEP,
};
use crate::tests::near::{
    exact, is_seen, limit, numbers_of, sum, times, NearNumber, BF16, F32_, FUNCTION,
};
use coral_plan_schema::program::ProgramArrayWire;

/// Heads, numbers of a query's two parts, of a latent and of a value, and of a position.
pub(in crate::emit::latent) const HEADS: usize = 2;
pub(in crate::emit::latent) const NOPE: usize = 4;
pub(in crate::emit::latent) const ROPE: usize = 2;
pub(in crate::emit::latent) const LATENT: usize = 5;
pub(in crate::emit::latent) const VALUE: usize = 3;
pub(in crate::emit::latent) const WIDE: usize = 9;
pub(in crate::emit::latent) const MADE: usize = NOPE + VALUE;
/// The square of 5/4 is far from 1, so a gain that is left out is seen.
pub(in crate::emit::latent) const GAIN: (u64, u64) = (5, 4);

/// The words for numbers of this format.
pub(in crate::emit::latent) fn words(number: Element) -> [u64; 9] {
    let n = |x: usize| x as u64;
    let format = u64::from(number == Element::F32);
    let (over, under) = GAIN;
    [
        1,
        n(HEADS),
        n(NOPE),
        n(ROPE),
        n(LATENT),
        n(VALUE),
        over,
        under,
        format,
    ]
}

pub(in crate::emit::latent) fn weight() -> Vec<f64> {
    (0..HEADS * MADE * LATENT)
        .map(|i| small(4, i) / 8.0)
        .collect()
}

/// Number `e` of the position at `place`: its latent, then its key.
pub(in crate::emit::latent) fn cell(place: usize, e: usize) -> f64 {
    small(5, place * WIDE + e)
}

/// Row `t`'s query of head `h`, of which the last [`ROPE`] numbers are turned.
pub(in crate::emit::latent) fn query(t: usize, h: usize) -> Vec<f64> {
    let from = (t * HEADS + h) * (NOPE + ROPE);
    (from..from + NOPE + ROPE).map(|i| small(3, i)).collect()
}

/// What a wrong program would do in place of the right one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fault {
    None,
    /// The key stands before the latent.
    KeyFirst,
    /// A row sees the position behind its own too.
    Later,
    /// A request reads the pages of the next.
    AnothersPages,
    /// The scores are not multiplied by the gain.
    NoGain,
    /// Each head has the weight of the other.
    HeadsExchanged,
}

/// The scores of one head of a row against the `latents` and `keys` that it sees, in f32: the part
/// of the query that does not turn goes through the head's key rows, the first ones of `w`.
pub fn scores_of(
    [stays, turned]: [&Vec<NearNumber>; 2],
    w: &[f64],
    gain: (u64, u64),
    latents: &[Vec<NearNumber>],
    keys: &[Vec<NearNumber>],
) -> Vec<NearNumber> {
    let latent = latents[0].len();
    let for_keys = &w[..stays.len() * latent];
    let by_latent: Vec<f64> = (0..latent)
        .flat_map(|l| for_keys.iter().skip(l).step_by(latent).copied())
        .collect();
    let meets = times(&exact(&by_latent), stays);
    let gain = exact(&[gain.0 as f64 / gain.1 as f64])[0].rounded(F32_);
    let root = ((stays.len() + turned.len()) as f64).sqrt();
    let score = |(c, k): (&Vec<NearNumber>, &Vec<NearNumber>)| {
        let both = [times(&meets, c)[0], times(turned, k)[0]];
        let mut s = sum(&both, &[(1, F32_)]);
        for _ in 0..2 {
            s = s.times(gain).rounded(F32_);
        }
        // The root, a function of the library, and the quotient.
        at_the_ends(s, FUNCTION + F32_, |s| s / root)
    };
    latents.iter().zip(keys).map(score).collect()
}

/// One head of a row, in f32 and in the order in which the program computes: the part of the query
/// that does not turn through the head's key rows in `w`, the scores against the `latents` and
/// `keys` that the row sees, and the weighed latents through the head's value rows.
pub fn one_head(
    [stays, turned]: &[Vec<NearNumber>; 2],
    w: &[f64],
    gain: (u64, u64),
    latents: &[Vec<NearNumber>],
    keys: &[Vec<NearNumber>],
) -> Vec<NearNumber> {
    let scores = scores_of([stays, turned], w, gain, latents, keys);
    let for_values = &w[stays.len() * latents[0].len()..];
    times(&exact(for_values), &weighed(&scores, latents))
}

/// Each live row's result with how far a program in f32 may be from it.
fn attended(fault: Fault) -> Vec<NearNumber> {
    let w = weight();
    let mut out = vec![];
    for (t, (r, own)) in STEP.rows().into_iter().enumerate() {
        let whose = if fault == Fault::AnothersPages {
            (r + 1) % 4
        } else {
            r
        };
        let last = if fault == Fault::Later { own + 1 } else { own };
        let (from, at) = if fault == Fault::KeyFirst {
            (ROPE, 0)
        } else {
            (0, LATENT)
        };
        let run = |first: usize, n: usize| -> Vec<Vec<NearNumber>> {
            let one = |j| -> Vec<f64> {
                let place = STEP.place(whose, j);
                (first..first + n).map(|e| cell(place, e)).collect()
            };
            (0..=last).map(|j| exact(&one(j))).collect()
        };
        let (latents, keys) = (run(from, LATENT), run(at, ROPE));
        for h in 0..HEADS {
            let q = query(t, h);
            let of = if fault == Fault::HeadsExchanged {
                1 - h
            } else {
                h
            };
            let own = &w[of * MADE * LATENT..][..MADE * LATENT];
            let gain = if fault == Fault::NoGain { (1, 1) } else { GAIN };
            let asks = [exact(&q[..NOPE]), exact(&q[NOPE..])];
            out.extend(one_head(&asks, own, gain, &latents, &keys));
        }
    }
    out
}

/// The same numbers in the order of the operator's text: every head's key and value of each latent
/// first.
fn by_the_text() -> Vec<f64> {
    let w = weight();
    let gain = GAIN.0 as f64 / GAIN.1 as f64;
    let mut out = vec![];
    for (t, (r, own)) in STEP.rows().into_iter().enumerate() {
        for h in 0..HEADS {
            let q = query(t, h);
            let made = |j: usize| -> Vec<f64> {
                let place = STEP.place(r, j);
                let one = |a: usize| -> f64 {
                    let line = &w[(h * MADE + a) * LATENT..][..LATENT];
                    (0..LATENT).map(|l| line[l] * cell(place, l)).sum()
                };
                (0..MADE).map(one).collect()
            };
            let all: Vec<Vec<f64>> = (0..=own).map(made).collect();
            let score = |(j, kv): (usize, &Vec<f64>)| -> f64 {
                let place = STEP.place(r, j);
                let still: f64 = (0..NOPE).map(|a| q[a] * kv[a]).sum();
                let turned: f64 = (0..ROPE)
                    .map(|a| q[NOPE + a] * cell(place, LATENT + a))
                    .sum();
                ((still + turned) * gain * gain / ((NOPE + ROPE) as f64).sqrt()).exp()
            };
            let shares: Vec<f64> = all.iter().enumerate().map(score).collect();
            let total: f64 = shares.iter().sum();
            for e in 0..VALUE {
                let of = |(s, kv): (&f64, &Vec<f64>)| s / total * kv[NOPE + e];
                out.push(shares.iter().zip(&all).map(of).sum());
            }
        }
    }
    out
}

/// The pool once `written` places have their latent and key; the others, and all padding, hold
/// anything.
fn pool(number: Element, written: &[usize]) -> Vec<f64> {
    let mut pool: Vec<f64> = (0..P * C * WIDE).map(|i| anything(number, i)).collect();
    for place in written {
        for e in 0..LATENT + ROPE {
            pool[place * WIDE + e] = bits(number, cell(*place, e));
        }
    }
    pool
}

/// The two parts of all rows' queries; those past the live ones are no numbers.
fn queries() -> [Vec<f64>; 2] {
    let live = STEP.rows().len();
    let part = |from: usize, to: usize| -> Vec<f64> {
        let one = |i: usize| {
            let (t, h) = (i / HEADS, i % HEADS);
            if t < live {
                query(t, h)[from..to].to_vec()
            } else {
                vec![f64::NAN; to - from]
            }
        };
        (0..ROWS * HEADS).flat_map(one).collect()
    };
    [part(0, NOPE), part(NOPE, NOPE + ROPE)]
}

/// The arrays of an attention: the pool, the two parts of the queries, the weight and the tables.
fn arrays(number: Element) -> Vec<ProgramArrayWire> {
    let n = |x: usize| x as u64;
    vec![
        array(kept(number), &[n(P), n(C), n(WIDE)]),
        array(number, &[n(ROWS), n(HEADS * NOPE)]),
        array(number, &[n(ROWS), n(HEADS * ROPE)]),
        array(number, &[n(HEADS * MADE), n(LATENT)]),
        array(Element::I32, &[6, n(M)]),
        array(Element::I32, &[6]),
        array(Element::I32, &[7]),
    ]
}

const ASKS: LatentAsks = LatentAsks {
    stays: Val(1),
    turned: Val(2),
    weight: Val(3),
};
const OVER: KeyValuePages = KeyValuePages {
    pool: Val(0),
    pages: Val(4),
    lens: Val(5),
    starts: Val(6),
    high: None,
};

/// What is wanted of all rows, one past the live ones not being asked for, and the case's limit.
fn wanted(number: Element) -> (Vec<f64>, f64) {
    let mut near = attended(Fault::None);
    let text = by_the_text();
    assert_eq!(near.len(), text.len());
    let apart = near.iter().zip(&text).map(|(a, b)| (a.v - b).abs());
    assert!(
        apart.fold(0.0, f64::max) < 1e-12,
        "two readings of the text"
    );
    if number == Element::Bf16 {
        near = near.into_iter().map(|n| n.rounded(BF16)).collect();
    }
    let mut numbers = numbers_of(&near);
    numbers.resize(ROWS * HEADS * VALUE, f64::NAN);
    (numbers, limit(&near))
}

#[test]
fn each_head_attends_over_the_latents_of_its_request() {
    let none = crate::calls::plain();
    for (number, name) in [(Element::Bf16, "bf16"), (Element::F32, "f32")] {
        for (at_once, parts) in [
            (AT_ONCE, ""),
            // Five rows of the twelve at a time.
            ((5 * M * C * WIDE * 4) as u64, "-in-parts"),
        ] {
            let m = module(&arrays(number), false, |b| {
                if at_once == AT_ONCE {
                    return Ok(vec![attend(b, &words(number), ASKS, OVER, &none)?]);
                }
                let (z, w, _) = fits(b, &words(number), ASKS, OVER)?;
                Ok(vec![plain(b, z, w, ASKS, OVER, at_once)?])
            })
            .expect("fits");
            let [stays, turned] = queries();
            let [pages, lens, starts] = STEP.tables();
            let given = [
                pool(number, &written(&STEP)),
                stays,
                turned,
                weight(),
                pages,
                lens,
                starts,
            ];
            let (out, tolerance) = wanted(number);
            // One rounding to bf16 and little else: a limit that shows something.
            assert!(tolerance < 1.01 * BF16, "{tolerance}");
            write_case(
                &format!("attend-latent-{name}{parts}"),
                &m,
                &given.map(|x| vec![x]),
                &[vec![out]],
                tolerance,
            );
        }
    }
}

/// The faults that the cases are there for, on numbers that are all finite, each more than ten
/// times past the limit of the bf16 case.
#[test]
fn a_wrong_attention_is_far_past_the_limit() {
    let round = |x: Vec<NearNumber>| -> Vec<NearNumber> {
        x.into_iter().map(|n| n.rounded(BF16)).collect()
    };
    let right = round(attended(Fault::None));
    for fault in [
        Fault::KeyFirst,
        Fault::Later,
        Fault::AnothersPages,
        Fault::NoGain,
        Fault::HeadsExchanged,
    ] {
        is_seen(&format!("{fault:?}"), &right, &round(attended(fault)));
    }
}

/// Every bit that a row does not store stays, its own position's padding first of all.
#[test]
fn a_kept_latent_changes_its_own_place_and_no_other_bit() {
    // Rows 0 and 4 are the two positions of one pair, the later one first. Two rows store nothing:
    // the last one's number is a place of the pool if its upper half is cut away.
    let far = [13, 0, -1, 39, 12, 5 - (1_i64 << 32)];
    let near = [13, 0, -1, 39, 12, i64::from(i32::MIN)];
    let (bf16, f32) = (Element::Bf16, Element::F32);
    let positions = vec![P as u64, C as u64, WIDE as u64];
    let pairs = vec![P as u64, C as u64 / 2, 2, WIDE as u64];
    let all = [
        ("bf16", bf16, &positions, Element::I64, far, ROPE),
        ("f32", f32, &positions, Element::I32, near, ROPE),
        ("pairs-bf16", bf16, &pairs, Element::I64, far, ROPE),
        ("pairs-f32", f32, &pairs, Element::I32, near, ROPE),
        // A position without padding.
        ("full", bf16, &positions, Element::I32, near, WIDE - LATENT),
        (
            "pairs-full",
            bf16,
            &pairs,
            Element::I32,
            near,
            WIDE - LATENT,
        ),
    ];
    // With the promise that no place comes twice, and without: the same is stored.
    let all = all.into_iter().flat_map(|x| [(x, false), (x, true)]);
    for ((name, number, pool, slot, slots, key), once) in all {
        let rows = slots.len();
        let part = |n: usize| array(kept(number), &[rows as u64, n as u64]);
        let given = [
            array(kept(number), pool),
            array(slot, &[rows as u64]),
            part(LATENT),
            part(key),
        ];
        let m = module(&given, true, |b| {
            Ok(vec![keep(b, Val(0), Val(1), Val(2), Val(3), once)?])
        });
        let before: Vec<f64> = (0..P * C * WIDE).map(|i| anything(number, i)).collect();
        let new = |seed: usize, n: usize| -> Vec<f64> {
            let one = |i| anything(number, i + 1000 * seed);
            (0..rows * n).map(one).collect()
        };
        let (latents, keys) = (new(1, LATENT), new(2, key));
        let mut after = before.clone();
        for (t, slot) in slots.iter().enumerate().filter(|(_, s)| **s >= 0) {
            let at = *slot as usize * WIDE;
            after[at..at + LATENT].copy_from_slice(&latents[t * LATENT..][..LATENT]);
            after[at + LATENT..at + LATENT + key].copy_from_slice(&keys[t * key..][..key]);
        }
        let slots = slots.iter().map(|s| *s as f64).collect();
        write_case(
            &format!("keep-latent-{name}{}", if once { "-once" } else { "" }),
            &m.expect("fits"),
            &[vec![before], vec![slots], vec![latents], vec![keys]],
            &[vec![after]],
            0.0,
        );
    }
}

/// **No pair of positions is put back twice**: of two rows with the two positions of one pair the
/// second yields, whichever comes first in the step, and like a row without a slot it gets a
/// negative number of its own. Else the promise to the compiler would be false.
#[test]
fn a_pair_of_positions_has_one_row_that_puts_it_back() {
    let slots = [13, 0, -1, 39, 12, -1, 20, 21];
    let rows = slots.len() as u64;
    let given = [array(Element::I32, &[rows])];
    let m = module(&given, false, |b| {
        let one = b.constant(Number::Int(1), Element::I32, &[rows])?;
        let both_at = b.binary(BinaryOperation::ShiftRightLogical, Val(0), one)?;
        let pair = halves_of(b, Val(0))?;
        Ok(vec![places_once(b, Val(0), both_at, pair)?])
    });
    write_case(
        "keep-latent-places",
        &m.expect("fits"),
        &[vec![slots.map(f64::from).to_vec()]],
        &[vec![vec![-1.0, 0.0, -3.0, 19.0, 6.0, -6.0, 10.0, -8.0]]],
        0.0,
    );
}

/// [`keep`], and then [`attend`] over the pool that it leaves, as a step does: rows of one request
/// see each other's latents of this step.
#[test]
fn rows_attend_to_the_latents_that_their_own_step_keeps() {
    let number = Element::Bf16;
    let none = crate::calls::plain();
    let mut all = arrays(number);
    let part = |n: usize| array(kept(number), &[ROWS as u64, n as u64]);
    all.extend([
        array(Element::I64, &[ROWS as u64]),
        part(LATENT),
        part(ROPE),
    ]);
    let m = module(&all, true, |b| {
        let pool = keep(b, OVER.pool, Val(7), Val(8), Val(9), true)?;
        let out = attend(
            b,
            &words(number),
            ASKS,
            KeyValuePages { pool, ..OVER },
            &none,
        )?;
        Ok(vec![pool, out])
    })
    .expect("fits");
    let slots: Vec<usize> = (STEP.rows().iter())
        .map(|(r, p)| STEP.place(*r, *p))
        .collect();
    let after = written(&STEP);
    let mut before = after.clone();
    before.retain(|p| !slots.contains(p));
    // Rows past the live ones have numbers, which go nowhere.
    let part = |from: usize, n: usize| -> Vec<f64> {
        let one = |i: usize| match slots.get(i / n) {
            Some(place) => bits(number, cell(*place, from + i % n)),
            None => bits(number, 1.5),
        };
        (0..ROWS * n).map(one).collect()
    };
    let mut told: Vec<f64> = slots.iter().map(|s| *s as f64).collect();
    told.resize(ROWS, -1.0);
    let [stays, turned] = queries();
    let [pages, lens, starts] = STEP.tables();
    let given = [
        pool(number, &before),
        stays,
        turned,
        weight(),
        pages,
        lens,
        starts,
        told,
        part(0, LATENT),
        part(LATENT, ROPE),
    ]
    .map(|x| vec![x]);
    let (pool, (out, tolerance)) = (pool(number, &after), wanted(number));
    let not = |x: &Vec<f64>| vec![vec![f64::NAN; x.len()]];
    let seen = [not(&pool), vec![out.clone()]];
    write_case("keep-and-attend-latent", &m, &given, &seen, tolerance);
    let seen = [vec![pool], not(&out)];
    write_case("keep-and-attend-latent-pool", &m, &given, &seen, 0.0);
}

/// The kernel for these words, by its types and its constants.
fn kernel(constants: &[(&str, u64, u64)]) -> PinnedCall {
    let of = |a: &ProgramArrayWire| Type {
        element: a.element,
        shape: a.shape.clone(),
    };
    let given = arrays(Element::Bf16);
    let n = |x: usize| x as u64;
    let heads = |wide: usize| Type {
        element: Element::Bf16,
        shape: vec![n(ROWS), n(HEADS), n(wide)],
    };
    let mut inputs = vec![heads(NOPE + ROPE), of(&given[3]), of(&given[0])];
    inputs[2].shape = vec![n(P), n(C / 2), 2, n(WIDE)];
    inputs.extend(given[4..].iter().map(of));
    PinnedCall {
        role: CallRole::AttendLatentRead,
        name: "attend_latent".into(),
        generation: Generation::V6e,
        text: String::new(),
        sha256: [0; 32],
        inputs,
        outputs: vec![heads(VALUE)],
        constants: (constants.iter())
            .map(|(name, a, b)| (name.to_string(), *a, *b))
            .collect(),
    }
}

#[test]
fn a_kernel_that_fits_is_taken() {
    let taken = |call: PinnedCall| {
        let calls = PinnedCalls::of(Generation::V6e, vec![call]);
        let m = module(&arrays(Element::Bf16), false, |b| {
            Ok(vec![attend(b, &words(Element::Bf16), ASKS, OVER, &calls)?])
        });
        // A program with a list is refused where none of it fits.
        match m {
            Ok(m) => m.calls.len(),
            Err(EmitError::NoKernel {
                role: CallRole::AttendLatentRead,
                ..
            }) => 0,
            Err(why) => panic!("{why:?}"),
        }
    };
    let own = [("gain", 5, 4)];
    assert_eq!(taken(kernel(&own)), 1);
    assert_eq!(taken(kernel(&[("gain", 10, 8)])), 1);
    // The gain shows in no type: another one, or one that is not said, computes another thing.
    for other in [
        &[("gain", 1, 1)][..],
        &[("gain", 25, 16)],
        &[("gain", 5, 4), ("epsilon", 1, 6)],
        &[],
    ] {
        assert_eq!(taken(kernel(other)), 0, "{other:?}");
    }
    let role = CallRole::AttendPagedRead;
    assert_eq!(
        taken(PinnedCall {
            role,
            ..kernel(&own)
        }),
        0
    );
    let mut as_numbers = kernel(&own);
    as_numbers.inputs[2].element = Element::Bf16;
    assert_eq!(taken(as_numbers), 0);
}

/// The kernel for DeepSeek-V2-Lite on one of eight chips, by the types and the gain that its list
/// in `tools/tpubuild` has, is the one that the operator with the model's words asks for.
#[test]
fn the_models_own_kernel_is_taken() {
    let (ui16, bf16, i32) = (Element::U16, Element::Bf16, Element::I32);
    let gain = (1_419_538_855_528_081, 1 << 50);
    for rows in [32, 512] {
        let ty = |element, shape: &[u64]| Type {
            element,
            shape: shape.to_vec(),
        };
        let call = PinnedCall {
            inputs: vec![
                ty(bf16, &[rows, 2, 192]),
                ty(bf16, &[512, 512]),
                ty(ui16, &[2048, 64, 2, 640]),
                ty(i32, &[32, 64]),
                ty(i32, &[32]),
                ty(i32, &[33]),
            ],
            outputs: vec![ty(bf16, &[rows, 2, 128])],
            ..kernel(&[("gain", gain.0, gain.1)])
        };
        let given = [
            array(ui16, &[2048, 64, 2, 640]),
            array(bf16, &[rows, 256]),
            array(bf16, &[rows, 128]),
            array(bf16, &[512, 512]),
            array(i32, &[32, 64]),
            array(i32, &[32]),
            array(i32, &[33]),
        ];
        let calls = PinnedCalls::of(Generation::V6e, vec![call]);
        let words = [1, 2, 128, 64, 512, 128, gain.0, gain.1, 0];
        let m = module(&given, false, |b| {
            Ok(vec![attend(b, &words, ASKS, OVER, &calls)?])
        });
        let m = m.expect("fits");
        assert_eq!((m.calls.len(), m.outputs.len()), (1, 1));
        // The pool goes in as it lies: laid anew it would be a second one.
        let whole = |s: &&crate::ir::Instruction| s.results[0].shape.first() == Some(&2048);
        assert_eq!(m.steps.iter().filter(whole).count(), 0);
    }
}

#[test]
fn words_and_shapes_that_do_not_fit_are_refused() {
    let none = crate::calls::plain();
    let number = Element::Bf16;
    let refused = |words: &[u64], arrays: &[ProgramArrayWire], why: &str| {
        let m = module(arrays, false, |b| {
            Ok(vec![attend(b, words, ASKS, OVER, &none)?])
        });
        assert!(
            matches!(m, Err(EmitError::Shape { why: w, .. }) if w.contains(why)),
            "{why}: {m:?}"
        );
    };
    for (at, word, why) in [
        (0, 2, "one place"),
        (1, 0, "nothing"),
        (6, 0, "nothing"),
        (6, 1 << 63, "more digits"),
        (7, 0, "nothing"),
        (8, 1, "number format"),
        (4, 8, "no room"),
        (4, 4, "the words'"),
        (1, 3, "the words'"),
        (2, 3, "the words'"),
        (5, 4, "the words'"),
        (1, u64::MAX, "count"),
    ] {
        let mut words = words(number);
        words[at] = word;
        refused(&words, &arrays(number), why);
    }
    for (at, shape, why) in [
        (0, vec![10, 4, 1, 9], "[pages, positions, numbers]"),
        (0, vec![10, 2, 2, 1, 9], "[pages, positions, numbers]"),
        (0, vec![1 << 20, 1 << 11, 9], "an i32"),
        (1, vec![11, 8], "the words'"),
        (3, vec![5, 14], "the words'"),
        (4, vec![5, 3], "the tables"),
        (5, vec![5], "the tables"),
        (6, vec![6], "the tables"),
    ] {
        let mut arrays = arrays(number);
        arrays[at].shape = shape;
        refused(&words(number), &arrays, why);
    }
    let mut floats = arrays(number);
    floats[0].element = Element::Bf16;
    refused(&words(number), &floats, "no ui16");
}

#[test]
fn a_store_that_does_not_fit_is_refused() {
    let ui16 = Element::U16;
    let refused = |pool: &[u64], latent: ProgramArrayWire, key: &[u64], why: &str| {
        let given = [
            array(ui16, pool),
            array(Element::I32, &[6]),
            latent,
            array(ui16, key),
        ];
        let m = module(&given, false, |b| {
            Ok(vec![keep(b, Val(0), Val(1), Val(2), Val(3), true)?])
        });
        assert!(
            matches!(m, Err(EmitError::Shape { at: "keep-latent", why: w }) if w.contains(why)),
            "{why}: {m:?}"
        );
    };
    let latent = |element| array(element, &[6, 5]);
    refused(&[5, 4, 1, 9], latent(ui16), &[6, 2], "is not [pages");
    refused(&[5, 4, 9], latent(Element::Bf16), &[6, 2], "is a float");
    refused(&[5, 4, 9], latent(Element::U32), &[6, 2], "not the pool's");
    refused(&[5, 4, 9], latent(ui16), &[5, 2], "not the pool's");
    refused(&[5, 4, 9], latent(ui16), &[6, 5], "no room");
}

/// The store at the sizes of a server on eight chips, for the compiler of the real ones to say that
/// it copies no pool, and the attention by plain operations.
#[test]
fn the_steps_of_a_server_have_a_text() {
    let (ui16, bf16, i32) = (Element::U16, Element::Bf16, Element::I32);
    let forms = [
        ("rows", vec![2048, 128, 640]),
        ("pairs", vec![2048, 64, 2, 640]),
    ];
    for (rows, (form, pool)) in [32, 512]
        .into_iter()
        .flat_map(|r| forms.clone().map(|f| (r, f)))
    {
        let given = [
            array(ui16, &pool),
            array(i32, &[rows]),
            array(ui16, &[rows, 512]),
            array(ui16, &[rows, 64]),
        ];
        let m = crate::emit::pages::tests::module_on(8, &given, true, |b| {
            Ok(vec![keep(b, Val(0), Val(1), Val(2), Val(3), true)?])
        });
        write_text(
            &format!("size-Keep-latent-{form}-r{rows}"),
            &m.expect("fits"),
        );
        let given = [
            array(ui16, &pool),
            array(bf16, &[rows, 2 * 128]),
            array(bf16, &[rows, 2 * 64]),
            array(bf16, &[2 * 256, 512]),
            array(i32, &[32, 64]),
            array(i32, &[32]),
            array(i32, &[33]),
        ];
        let words = [1, 2, 128, 64, 512, 128, 5, 4, 0];
        let none = crate::calls::plain();
        let m = crate::emit::pages::tests::module_on(8, &given, false, |b| {
            Ok(vec![attend(b, &words, ASKS, OVER, &none)?])
        });
        write_text(
            &format!("size-Attend-latent-{form}-r{rows}"),
            &m.expect("fits"),
        );
    }
}
