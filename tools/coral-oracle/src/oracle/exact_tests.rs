//! Each fast sum against `fsum`, bit for bit; the tests that send a sum to `fsum` hold where they
//! must, and without them the bits would differ.
use super::super::sum::fsum;
use super::*;

/// A pseudo-random word (SplitMix64's finalizer).
fn word(n: u64) -> u64 {
    let z = (n ^ (n >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A value of 53 bits, either sign, its exponent below 0 by up to `spread`.
fn value(n: u64, spread: u64) -> f64 {
    let h = word(n);
    let x = f64::from_bits(1022 << 52 | h >> 12) * 2f64.powi(-((h % (spread + 1)) as i32));
    if h & 0x800 == 0 {
        x
    } else {
        -x
    }
}

#[test]
fn a_grid_holds_every_value() {
    assert_eq!(BitGrid::of(&[0.0, -0.0]), Some(BitGrid { low: 0, high: 0 }));
    assert_eq!(
        BitGrid::of(&[1.0, -6.0, 0.0]),
        Some(BitGrid { low: 0, high: 3 })
    );
    assert_eq!(BitGrid::of(&[0.75]), Some(BitGrid { low: -2, high: 0 }));
    assert_eq!(
        BitGrid::of(&[f64::from_bits(1), 2.0]),
        Some(BitGrid {
            low: -1074,
            high: 2
        })
    );
    assert_eq!(BitGrid::of(&[1.0, f64::NAN]), None);
    assert_eq!(BitGrid::of(&[f64::INFINITY]), None);
}

/// At the most bits a grid may span the plain dot is the exact one; one bit more is refused. The
/// control: four bits past the limit, plain additions do give other bits, so the refusal is needed.
#[test]
fn a_plain_dot_is_exact_up_to_the_grids_limit() {
    // Odd multiples of 1 below 2^bits, both signs in every second row, so that sums reach their
    // most bits in the others.
    let row = |seed: u64, bits: u32| -> Vec<f64> {
        let mut xs: Vec<f64> = (0..32u64)
            .map(|i| word(seed * 64 + i))
            .map(|h| {
                ((h >> (64 - bits)) | 1) as f64
                    * if h & 1 == 0 || seed % 4 < 2 {
                        1.0
                    } else {
                        -1.0
                    }
            })
            .collect();
        (xs[0], xs[1]) = ((1u64 << (bits - 1) | 1) as f64, 1.0);
        xs
    };
    let same = |a: &[f64], b: &[f64]| {
        dot(a, b).to_bits() == fsum(a.iter().zip(b).map(|(x, y)| x * y)).0.to_bits()
    };
    // 32 products: 5 bits for their count.
    let (mut held, mut lost) = (0, 0);
    for seed in 0..200 {
        let a = row(2 * seed, 24);
        for (bits, fits) in [(24, true), (25, false), (28, false)] {
            let b = row(2 * seed + 1, bits);
            let (ga, gb) = (
                BitGrid::of(&a).expect("finite"),
                BitGrid::of(&b).expect("finite"),
            );
            assert_eq!(ga.plain_dot_is_exact(gb, 32), fits, "24 + {bits} + 5 bits");
            if fits {
                assert!(same(&a, &b), "seed {seed}: the plain dot rounds");
                held += 1;
            } else if bits == 28 {
                lost += usize::from(!same(&a, &b));
            }
        }
    }
    assert!(
        held == 200 && lost > 0,
        "{held} held, {lost} lost past the limit"
    );
}

/// A checked sum gives `fsum`'s bits or `None`; it is `None` mostly where the terms cancel. The
/// control: the running sum alone gives other bits.
#[test]
fn a_checked_sum_is_fsums() {
    let (mut given, mut plain_differs) = (0, 0);
    for seed in 0..3000u64 {
        let (n, spread) = (1 + word(seed) % 90, [0, 4, 40, 300][(seed % 4) as usize]);
        let mut xs: Vec<f64> = (0..n).map(|i| value(seed << 8 | i, spread)).collect();
        if seed % 3 == 0 {
            // A sum that cancels down to its small terms.
            let back: Vec<f64> = xs.iter().map(|x| -x).collect();
            xs.extend(back);
            xs.push(value(seed ^ 0xabcd, 60));
        }
        let want = fsum(xs.iter().copied()).0;
        let got = sum(&xs);
        assert!(
            got.is_none_or(|x| x.to_bits() == want.to_bits()),
            "seed {seed}: {got:?}, fsum {want:?}"
        );
        // The same terms as columns of a table: once as they are, doubled by the row's own factor,
        // and zeros.
        let table: Vec<[f64; 6]> = xs.iter().map(|x| [*x, 0.0, 1.0, 3.0, *x, -x]).collect();
        let rows: Vec<&[f64]> = table.iter().map(|r| &r[..]).collect();
        let one = Columns::sums(6, &rows, &vec![2.0; xs.len()], |x, w| x * w);
        for (c, want) in [
            (0, 2.0 * want),
            (4, 2.0 * want),
            (5, -2.0 * want),
            (3, 6.0 * xs.len() as f64),
        ] {
            assert!(
                one.rounded(c).is_none_or(|x| x.to_bits() == want.to_bits()),
                "seed {seed}: column {c}"
            );
        }
        assert_eq!(one.rounded(1), None, "a zero is fsum's");
        given += usize::from(got.is_some());
        plain_differs += usize::from(xs.iter().sum::<f64>().to_bits() != want.to_bits());
    }
    assert!(
        given > 1900 && plain_differs > 1000,
        "{given} given, {plain_differs} where the running sum is not enough"
    );
}

/// Half-way cases, or closer to one than the check can tell, are never given wrongly: a tie, a tie
/// broken by a term far below, on either side. Without the check the last two would be rounded as
/// the tie.
#[test]
fn a_sum_beside_a_half_way_case_is_not_guessed() {
    let (half, tiny) = (2f64.powi(-53), 2f64.powi(-200));
    let next = 1.0 + 2f64.powi(-52);
    for (xs, want) in [
        ([1.0, half, 0.0], 1.0),
        ([1.0, half, tiny], next),
        ([next, half, -tiny], next),
    ] {
        assert_eq!(fsum(xs).0, want);
        assert_eq!(sum(&xs), None, "{xs:?}");
    }
    let unchecked = |xs: [f64; 3]| xs[0] + (xs[1] + xs[2]);
    assert_ne!(unchecked([1.0, half, tiny]), next, "the tie's rounding");
    assert_ne!(unchecked([next, half, -tiny]), next, "the tie's rounding");
}

#[test]
fn sums_past_the_range_or_not_finite_are_left_to_fsum() {
    for xs in [
        [f64::NAN, 1.0],
        [f64::INFINITY, 1.0],
        [f64::MAX, f64::MAX],
        [f64::MAX, -f64::MAX],
        [0.0, -0.0],
    ] {
        assert_eq!(sum(&xs), None, "{xs:?}");
    }
    assert_eq!(sum(&[]), None);
}

/// A dot product held in two numbers is their sum exactly; where two do not hold it the answer is
/// `None`. Both happen, and a corner's one large value beside ones is held.
#[test]
fn a_dot_in_two_numbers_is_exact_or_refused() {
    // Values of 8 bits.
    let row = |seed: u64, spread: u64| -> Vec<f64> {
        let one = |h: u64| (128 + (h >> 57)) as f64 * 2f64.powi((h % (spread + 1)) as i32 - 60);
        (0..37u64)
            .map(|i| word(seed * 64 + i))
            .map(|h| if h & 1 << 40 == 0 { one(h) } else { -one(h) })
            .collect()
    };
    let (mut held, mut refused) = (0, 0);
    for seed in 0..600 {
        let spread = [5, 40, 90, 200][(seed % 4) as usize];
        let (a, b) = (row(2 * seed, spread), row(2 * seed + 1, spread));
        let on = (
            BitGrid::of(&a).expect("finite"),
            BitGrid::of(&b).expect("finite"),
        );
        match dot_in_two(&a, &b, on) {
            None => refused += 1,
            Some((hi, lo)) => {
                let left = a.iter().zip(&b).map(|(x, y)| x * y).chain([-hi, -lo]);
                assert_eq!(fsum(left).0, 0.0, "seed {seed}: something is left");
                held += 1;
            }
        }
    }
    assert!(
        held > 150 && refused > 100,
        "{held} held, {refused} refused"
    );
    let (mut a, mut b) = (vec![1.0; 128], vec![1.0; 128]);
    (a[0], b[0]) = (2f64.powi(42), 1.0625 * 2f64.powi(42));
    let on = (
        BitGrid::of(&a).expect("finite"),
        BitGrid::of(&b).expect("finite"),
    );
    assert!(
        !on.0.plain_dot_is_exact(on.1, 128),
        "too far apart for plain additions"
    );
    assert_eq!(
        dot_in_two(&a, &b, on),
        Some((1.0625 * 2f64.powi(84), 127.0))
    );
}
