//! Numbers that are not finite: they come out where they were used, and reach no other request.
use super::*;

/// [`STEP`], but that request 1 has page 0: the page that stands behind the last one in every
/// shorter list, so that others gather it too.
const SICK: Step = Step {
    pages: [
        [3, 1, 0],
        [3, 0, 0],
        [5, 0, 0],
        [2, 8, 6],
        STEP.pages[4],
        STEP.pages[5],
    ],
    ..STEP
};

/// **Nothing of another request, of a place past a request's length or of a row past the live ones
/// reaches a row, whatever it holds.** Request 1's new keys, values and queries, those of the rows
/// past the live ones and every place that no request has are NaN and infinities. Every other row
/// gives the bits that it gives without them, and every other place of the pool is the same.
#[test]
fn no_number_reaches_a_row_that_does_not_see_it() {
    for z in [
        heads(Element::Bf16, 4, 2),
        heads(Element::F32, 4, 1),
        heads(Element::Bf16, 4, 4),
    ] {
        let integer = kept(z.number);
        // A step's arrays with healthy numbers, and once more the pool, the queries, the keys and
        // the values, with the sick ones. All as integers.
        let mut arrays = both(z);
        for i in [1, 6, 7] {
            arrays[i].element = integer;
        }
        arrays.extend([0, 1, 6, 7].map(|i| arrays[i].clone()));
        let none = crate::calls::plain();
        let m = module(&arrays, false, |b| {
            let mut made = vec![];
            for (pool, q, k, v) in [(0, 1, 6, 7), (8, 9, 10, 11)] {
                let q = b.bits_as(Val(q), z.number)?;
                let k = b.bits_as(Val(k), z.number)?;
                let v = b.bits_as(Val(v), z.number)?;
                let over = KeyValuePages {
                    pool: Val(pool),
                    ..OVER
                };
                let (out, pool) = keep_and_attend(b, &z.words(), q, (Val(5), k, v), over, &none)?;
                made.push((b.bits_as(out, integer)?, pool));
            }
            Ok(vec![
                b.binary(BinaryOperation::Xor, made[0].0, made[1].0)?,
                b.binary(BinaryOperation::Xor, made[0].1, made[1].1)?,
            ])
        })
        .expect("fits");

        let rows = SICK.rows();
        let slots: Vec<usize> = rows.iter().map(|(r, p)| SICK.place(*r, *p)).collect();
        let sick = |t: usize| rows.get(t).is_none_or(|(r, _)| *r == 1);
        let all = z.number == Element::F32;
        let never = |i: usize| {
            let high: u32 = [0x7fc1, 0x7f80, 0xff80][i % 3];
            f64::from(if all { high << 16 } else { high })
        };
        // Numbers of `wide` a row, and the same with those of the sick rows gone bad.
        let two = |seed: usize, wide: usize| -> [Vec<f64>; 2] {
            let well = |i| bits(z.number, small(seed, i));
            let ill = |i| if sick(i / wide) { never(i) } else { well(i) };
            [
                (0..ROWS * wide).map(well).collect(),
                (0..ROWS * wide).map(ill).collect(),
            ]
        };
        let [q, sick_q] = two(3, z.heads * DIM);
        let [k, sick_k] = two(11, z.kv_heads * DIM);
        let [v, sick_v] = two(12, z.kv_heads * DIM);
        let mut before = written(&SICK);
        before.retain(|p| !slots.contains(p));
        let pool = z.pool(&before);
        let (all_written, a_place) = (written(&SICK), z.kv_heads * 2 * DIM);
        let nobodys = |i: usize| !all_written.contains(&(i / a_place));
        let mut sick_pool = pool.clone();
        for i in (0..pool.len()).filter(|i| nobodys(*i)) {
            sick_pool[i] = never(i);
        }
        let mut told: Vec<f64> = slots.iter().map(|s| *s as f64).collect();
        told.resize(ROWS, -1.0);
        let [pages, lens, starts] = SICK.tables();
        let given = [
            pool.clone(),
            q,
            pages,
            lens,
            starts,
            told,
            k,
            v,
            sick_pool,
            sick_q,
            sick_k,
            sick_v,
        ]
        .map(|x| vec![x]);
        // No bit differs, but for the sick rows, their places and those of nobody, which are not
        // looked at.
        let same = |own: bool| if own { f64::NAN } else { 0.0 };
        let out = (0..ROWS * z.heads * DIM).map(|i| same(sick(i / (z.heads * DIM))));
        let theirs =
            |i: usize| nobodys(i) || (0..rows.len()).any(|t| sick(t) && slots[t] == i / a_place);
        let left = (0..pool.len()).map(|i| same(theirs(i)));
        let wanted = [vec![out.collect()], vec![left.collect()]];
        write_case(&format!("sick-{}", z.name()), &m, &given, &wanted, 0.0);
    }
}

/// A step with one number changed, for [`not_finite`]: request 3's first new row, its last query
/// head; the second key head at that request's position 4, which was kept before.
struct Changed {
    key: Option<f64>,
    value: Option<f64>,
    query: Option<f64>,
}

/// Case `name`: [`STEP`] with element 2 of a head changed so. The program gives 1 for each number
/// that is not finite and 0 for each other one. `wanted` says it of a live row, a query head and an
/// element; NaN: not looked at. It is told the row's number, whether the changed key and value are
/// seen there, and what the score's changed part is.
fn not_finite(
    name: &str,
    changed: &Changed,
    wanted: impl Fn(usize, usize, usize, bool, f64) -> f64,
) {
    let z = heads(Element::Bf16, 4, 2);
    let m = module(&z.arrays(), false, |b| {
        let none = crate::calls::plain();
        let (out, _) = attend(b, &z.words(), Val(1), OVER, &none)?;
        // Not finite: the eight bits of the exponent are all 1.
        let out = b.bits_as(out, Element::U16)?;
        let ones = b.constant(
            Number::Int(0x7f80),
            Element::U16,
            &[ROWS as u64, (z.heads * DIM) as u64],
        )?;
        let exponent = b.binary(BinaryOperation::And, out, ones)?;
        Ok(vec![b.compare(Order::Eq, exponent, ones)?])
    })
    .expect("fits");
    let (rows, first) = (STEP.rows(), STEP.starts[3] as usize);
    let (mut pool, mut q) = (z.pool(&written(&STEP)), z.queries(ROWS));
    let place = STEP.place(3, 4);
    for (half, x) in [changed.key, changed.value].into_iter().enumerate() {
        if let Some(x) = x {
            pool[z.cell(place, 1, half, 2).1] = f64::from((x as f32).to_bits() >> 16);
        }
    }
    if let Some(x) = changed.query {
        q[(first * z.heads + 3) * DIM + 2] = x;
    }
    let key = changed.key.unwrap_or(z.cell(place, 1, 0, 2).0);
    let want = |i: usize| {
        let (t, h, e) = (i / DIM / z.heads, i / DIM % z.heads, i % DIM);
        let Some(&(r, _)) = rows.get(t) else {
            return f64::NAN;
        };
        let part = f64::from((key * q[(t * z.heads + h) * DIM + 2]) as f32);
        wanted(t, h, e, r == 3 && h / 2 == 1, part)
    };
    let want = (0..ROWS * z.heads * DIM).map(want).collect();
    let [pages, lens, starts] = STEP.tables();
    write_case(
        name,
        &m,
        &[vec![pool], vec![q], vec![pages], vec![lens], vec![starts]],
        &[vec![want]],
        0.0,
    );
}

/// The bad numbers and their names.
const BAD: [(&str, f64); 3] = [
    ("nan", f64::NAN),
    ("infinity", f64::INFINITY),
    ("minus-infinity", f64::NEG_INFINITY),
];

/// A finite key that overflows downwards against a query of 4: their product is minus infinity in
/// f32.
const FAR_DOWN: Changed = Changed {
    key: Some(-1.701_411_834_604_692_3e38),
    value: None,
    query: Some(4.0),
};

const NOTHING: Changed = Changed {
    key: None,
    value: None,
    query: None,
};

/// A row and head that computes with a number that is not finite gives none that is, and no other
/// row or head does. A score of minus infinity is left aside here: see
/// [`a_score_of_minus_infinity_has_the_weight_0`].
#[test]
fn what_is_not_finite_comes_out_where_it_was_used() {
    let flag = |yes: bool| f64::from(u8::from(yes));
    let first = STEP.starts[3] as usize;
    for (bad, x) in BAD {
        let (key, value) = (
            Changed {
                key: Some(x),
                ..NOTHING
            },
            Changed {
                value: Some(x),
                ..NOTHING
            },
        );
        let query = Changed {
            query: Some(x),
            ..NOTHING
        };
        not_finite(
            &format!("not-finite-key-{bad}"),
            &key,
            |_, _, _, seen, part| {
                if seen && part == f64::NEG_INFINITY {
                    f64::NAN
                } else {
                    flag(seen)
                }
            },
        );
        not_finite(
            &format!("not-finite-value-{bad}"),
            &value,
            |_, _, e, seen, _| flag(seen && e == 2),
        );
        not_finite(
            &format!("not-finite-query-{bad}"),
            &query,
            |t, h, _, _, _| flag(t == first && h == 3),
        );
    }
}

/// A seen key whose score is minus infinity has the weight 0, and the row is made of its other
/// positions. Where finite numbers overflow downwards that is right: the exact weight is 0 to all
/// digits that bf16 has. Where the stored key is infinite itself, the row's inputs are at fault,
/// and by them the core counts the row as faulted, whatever comes out here. Every softmax does the
/// same, and it stays in the one request.
#[test]
fn a_score_of_minus_infinity_has_the_weight_0() {
    let finite = |_, _, _, seen: bool, part: f64| {
        if seen && part == f64::NEG_INFINITY {
            0.0
        } else {
            f64::NAN
        }
    };
    for (bad, x) in &BAD[1..] {
        let key = Changed {
            key: Some(*x),
            ..NOTHING
        };
        not_finite(&format!("weight-0-key-{bad}"), &key, finite);
    }
    not_finite("weight-0-overflow", &FAR_DOWN, finite);
}
