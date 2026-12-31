use super::*;

fn exact(values: &[f64]) -> Term<'_> {
    Term {
        values,
        bounds: &[],
    }
}

/// By hand: one head of two pairs, the first turned by a quarter, the second not at all.
#[test]
fn a_quarter_turn_exchanges_a_pair_and_its_sign() {
    let v = pairs(
        &exact(&[3.0, 5.0, 7.0, 11.0]),
        &exact(&[0.0, 1.0]),
        &exact(&[1.0, 0.0]),
        1,
        4,
    )
    .expect("a head");
    assert_eq!(v.values, [-5.0, 3.0, 7.0, 11.0]);
}

/// Every head of a place takes that place's angles.
#[test]
fn a_place_has_angles_of_its_own() {
    let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let v = pairs(&exact(&x), &exact(&[1.0, 0.0]), &exact(&[0.0, 1.0]), 2, 2)
        .expect("two places of two heads");
    assert_eq!(v.values, [1.0, 2.0, 3.0, 4.0, -6.0, 5.0, -8.0, 7.0]);
}

/// The angles of two positions and two frequencies, against this machine's own functions, and a
/// position that is no whole number.
#[test]
fn an_angle_is_a_position_times_a_frequency() {
    let v = angles(&[0.0, 163_839.0], &[1.0, 0.25], Trig::Sin).expect("angles");
    assert_eq!(v.values, [0.0, 0.0, 163_839f64.sin(), 40_959.75f64.sin()]);
    let c = angles(&[2.0], &[0.5], Trig::Cos).expect("one angle");
    assert_eq!(c.values, [1f64.cos()]);
    assert!(angles(&[0.5], &[1.0], Trig::Cos).is_err());
    assert!(angles(&[2.0], &[1.0 / 3.0], Trig::Sin).is_err(), "no f32");
}

/// A bound of an angle reaches the pair that it turns.
#[test]
fn the_angles_bounds_reach_the_result() {
    let bounds = [1e-9, 0.0];
    let cos = Term {
        values: &[1.0, 1.0],
        bounds: &bounds,
    };
    let v = pairs(
        &exact(&[4.0, 2.0, 8.0, 1.0]),
        &cos,
        &exact(&[0.0, 0.0]),
        1,
        4,
    )
    .expect("a head");
    assert!(
        v.bounds[0] >= 4e-9 && v.bounds[1] >= 2e-9 && v.bounds[2] < 1e-14,
        "{:?}",
        v.bounds
    );
}

/// **What a number may be off by reaches both numbers of its pair**, by the cosine in its own and
/// by the sine in the other one, and no other pair: a turn behind a hidden norm reads such numbers.
#[test]
fn the_numbers_bounds_reach_the_result() {
    let x = Term {
        values: &[4.0, 2.0, 8.0, 1.0],
        bounds: &[1e-6, 0.0, 0.0, 0.0],
    };
    let (cos, sin) = ([0.6, 1.0], [0.8, 0.0]);
    let v = pairs(&x, &exact(&cos), &exact(&sin), 1, 4).expect("a head");
    let of = [0.6e-6, 0.8e-6, 0.0, 0.0];
    assert!(
        v.bounds
            .iter()
            .zip(of)
            .all(|(b, of)| (b - of).abs() < 1e-13),
        "{:?}",
        v.bounds
    );
    // The largest that the first number may be moves both by no more than that.
    let moved = pairs(
        &exact(&[4.0 + 1e-6, 2.0, 8.0, 1.0]),
        &exact(&cos),
        &exact(&sin),
        1,
        4,
    )
    .expect("a head");
    let near = |(i, m): (usize, &f64)| (m - v.values[i]).abs() <= v.bounds[i];
    assert!(moved.values.iter().enumerate().all(near));
}
