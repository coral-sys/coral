//! DeepSeek-V4's attention in the unit that makes the rows it attends to, as the merge writes it:
//! each part of a kept row goes on from what the pools had before the step with the values that the
//! unit rounds and stores ([`super::kept_read`], [`super::kept_rows`]).
use super::super::view::{linear, sum};
use super::by_hand::{dim, Hand, LIVE, REQUESTS};
use super::kept_read::*;
use super::kept_rows::{ask, numbers_at, store};
use super::window::{ofs, slid_slots, words, By, C, LISTED, M, OWN, P, ROWS, STARTS, TABLE, W};
use super::ranks::case_left;
use super::{bf16_bits, numbers};
use crate::ir::Element::{Bf16, F8E4M3Fn, I64, U16, U8};
use crate::why::EmitError;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;

/// The rows that the step makes, and their slots.
const NEW: BufferIxWire = BufferIxWire(8);
pub(super) const SLOTS: BufferIxWire = BufferIxWire(9);
/// How many of the positions that a row reads were there before the step. No program is given it.
pub(super) const HAD: BufferIxWire = BufferIxWire(920);

/// `sign` times how many of row `t`'s positions request `r` had before the step: below 0 where the
/// window begins behind them. The words stand as the plan's rule of a unit's key writes them.
pub(super) fn before(by: &By, sign: i64, (t, r): (u64, u64)) -> Vec<(i64, WordWire)> {
    vec![
        (sign, ofs(by.lens, 0, r)),
        (-sign, ofs(by.starts, 1, r)),
        (sign, ofs(by.starts, 0, r)),
        (-sign, ofs(by.low, 0, t)),
    ]
}

/// What the launch says of [`HAD`]: no less than that, and where it is any no more.
pub(super) fn of_had(by: &By) -> [AssertWire; 2] {
    let had = ofs(HAD, 0, 0);
    let says = |guards, words: Vec<(i64, WordWire)>| AssertWire::AllHold {
        rank: 2,
        bounds: vec![linear(0, &[(1, LIVE)]), linear(0, &[(1, REQUESTS)])],
        guards,
        conclusion: sum(0, &[], &words),
    };
    let (mut least, mut most) = (before(by, -1, (0, 1)), before(by, 1, (0, 1)));
    least.insert(0, (1, had.clone()));
    most.push((-1, had.clone()));
    let mut some = by.own(0, 1);
    some.push(sum(-1, &[], &[(1, had)]));
    [says(by.own(0, 1), least), says(some, most)]
}

/// That the pages from a request's first listed one on fit its row of the table.
pub(super) fn fits(by: &By) -> AssertWire {
    let words = [(-1, ofs(by.lens, 0, 0)), (C as i64, ofs(by.first, 0, 0))];
    AssertWire::AllHold {
        rank: 1,
        bounds: vec![linear(0, &[(1, REQUESTS)])],
        guards: vec![],
        conclusion: sum((C * M) as i64, &[], &words),
    }
}

/// The step: its rows are rounded, stored, and read through a window of `window` positions with
/// what was there. `counted`: the ports count their members by [`HAD`].
pub(super) fn step(window: usize, counted: bool, grouped: bool) -> (Hand, By) {
    let (mut h, by) = attend_through(window);
    let n = |x: usize| x as i64;
    let x = h.array(U16, &[ROWS as u64, WIDTH as u64]);
    assert_eq!((x, h.array(I64, &[ROWS as u64])), (NEW, SLOTS));
    for port in h.contract.inputs.iter_mut().filter(|p| p.pin.is_some()) {
        let old = before(&by, 1, (0, 3));
        port.view.guards[2] = sum(-1, &[(-1, dim(1))], &old);
        port.members = match counted {
            true => sum(0, &[], &[(1, ofs(HAD, 0, 0))]),
            false => sum(0, &[], &old),
        };
    }
    let mut attention = h.contract.body.pop().expect("the attention");
    let row = h.row(x, Bf16, n(WIDTH));
    let cut = |h: &mut Hand, first: usize, count: usize| {
        let words = [1, WIDTH, first, count].map(|n| n as u64);
        h.node("coral/slice", &words, std::slice::from_ref(&row), n(count))
    };
    let stays = [cut(&mut h, 0, CODES)];
    let words = [CODES as u64, GROUP as u64, 8, 22];
    let codes = h.node("coral/mx-codes", &words, &stays, n(CODES));
    let scales = h.node("coral/mx-scales", &words, &stays, n(CODES / GROUP));
    let turned = cut(&mut h, CODES, TURNED);
    let made = [codes, scales, turned];
    for (arg, made) in attention.args[2..].iter_mut().zip(&made) {
        let (OperandWire::Input(init), OperandWire::Body(body)) = (&*arg, made) else {
            panic!("a port and a node");
        };
        *arg = OperandWire::Extended {
            init: *init,
            body: *body,
            count: by.behind(1, 1, (0, 3)),
            own: OwnItemsWire::up_to_reader(),
        };
    }
    h.contract.body.push(attention);
    h.contract.outputs[0].source = OperandWire::Body(h.contract.body.len() as u64 - 1);
    let coded = |format, first, count| {
        numbers_at(
            CODED_POOL,
            SLOTS,
            (n(POSITION), format),
            (n(first), n(count)),
        )
    };
    let rest = numbers_at(TURNED_POOL, SLOTS, (n(TURNED), Bf16), (0, n(TURNED)));
    let views = [
        coded(F8E4M3Fn, 0, CODES),
        coded(U8, CODES, CODES / GROUP),
        rest,
    ];
    for (view, made) in views.into_iter().zip(made) {
        store(&mut h, view, SLOTS, made);
    }
    let filling = coded(U8, CODES + CODES / GROUP, 1);
    h.event().writes.push(filling);
    ask(&mut h, SLOTS, n(C));
    let tables = [by.table, by.lens, by.starts, by.first];
    h.event().int_pre.extend(slid_slots(SLOTS, tables));
    h.event().int_pre.push(fits(&by));
    if counted {
        h.event().int_pre.extend(of_had(&by));
    }
    if grouped {
        let seats = Seats::new(&mut h);
        h.event().int_pre.extend(seats.facts(&by));
    }
    (h, by)
}

/// The step's rows: numbers of four bits that are no smaller than an eighth and below 4, which the
/// rounding leaves as they are.
pub(super) fn made_by(seed: usize) -> Vec<Vec<f64>> {
    let one = |i: usize| {
        let h = (i + 3 + seed * ROWS * WIDTH) * 7_919 % 1_009;
        let size = (8 + h % 8) as f64 / 8.0 * 2f64.powi((h / 8 % 5) as i32 - 3);
        if (h / 40).is_multiple_of(2) {
            size
        } else {
            -size
        }
    };
    (0..ROWS)
        .map(|t| (0..WIDTH).map(|k| one(t * WIDTH + k)).collect())
        .collect()
}

/// The bytes that a row is kept in: its codes, the least powers of two by which 448 is no less than
/// each group, and a byte of 0 that nobody reads.
pub(super) fn bytes(row: &[f64]) -> Vec<f64> {
    let (mut codes, mut scales) = (vec![], vec![]);
    for group in row[..CODES].chunks(GROUP) {
        let most = group.iter().fold(0f64, |m, x| m.max(x.abs()));
        let power = (-22..).find(|p| 448.0 * 2f64.powi(*p) >= most);
        let power = power.expect("a power");
        for x in group {
            let code = (0..=255u8).find(|c| number(*c) * 2f64.powi(power) == *x);
            codes.push(f64::from(code.expect("a number of the format")));
        }
        scales.push(f64::from(power + 127));
    }
    codes.extend(scales);
    codes.push(0.0);
    codes
}

/// What each buffer of [`step`] through a window of `window` positions holds before it and behind
/// it, other numbers by another `seed`. The buffer of the result has it before too.
pub(super) fn numbers_of(window: usize, seed: usize) -> [Vec<Vec<f64>>; 2] {
    let q: Vec<f64> = numbers(ROWS * H * WIDTH, 16 + seed)
        .iter()
        .map(|x| x / 8.0)
        .collect();
    let sink = vec![0.5 + seed as f64 / 8.0, -1.25];
    let (pools, new) = (Pools::of(P * C, seed), made_by(seed));
    let slots = OWN.map(|(r, first, own)| line(r, own, first));
    // Which row of the step has position `p` of request `r`.
    let of_step = |r: usize, p: usize| OWN.iter().position(|o| (o.0, o.2) == (r, p));
    let read = |t: usize| {
        let (r, _, own) = OWN[t];
        ((own + 1).saturating_sub(window)..=own).map(move |p| (r, p))
    };
    let left = |r: usize| OWN.iter().find(|o| o.0 == r).expect("a request").1;
    let rows = |wrong: bool| {
        let (pools, new) = (&pools, &new);
        move |t: usize| -> Vec<Vec<f64>> {
            let at = |(r, p): (usize, usize)| match of_step(r, p) {
                Some(k) if !wrong => new[k].clone(),
                _ => pools.row(line(r, p, left(r)), Reads::Right),
            };
            read(t).map(at).collect()
        }
    };
    let out = attended(&q, &sink, rows(false));
    // What was at their places before the step.
    let wrong = attended(&q, &sink, rows(true));
    let most = (out.iter().zip(&wrong)).fold(0f64, |m, (a, b)| m.max((a - b).abs()));
    assert!(most > 5.0 * LIMIT, "{window}, {seed}: {most}");
    let old: Vec<usize> = (0..ROWS)
        .flat_map(read)
        .filter(|(r, p)| of_step(*r, *p).is_none())
        .map(|(r, p)| line(r, p, left(r)))
        .collect();
    let [coded, turned] = pools.but_for(&old);
    let (mut coded_left, mut turned_left) = (coded.clone(), turned.clone());
    for (row, slot) in new.iter().zip(slots) {
        let kept = bytes(row);
        coded_left[slot * POSITION..][..kept.len()].copy_from_slice(&kept);
        turned_left[slot * TURNED..][..TURNED].copy_from_slice(&bf16_bits(&row[CODES..]));
    }
    let given = vec![
        words(&TABLE),
        words(&LISTED),
        words(&STARTS),
        q,
        sink,
        coded,
        turned,
        out,
        bf16_bits(&new.concat()),
        words(&slots),
    ];
    let mut behind = given.clone();
    behind[CODED_POOL.0 as usize] = coded_left;
    behind[TURNED_POOL.0 as usize] = turned_left;
    [given, behind]
}

/// The tables of the groups, behind the other buffers.
pub(super) fn groups() -> [Vec<f64>; 3] {
    [START.to_vec(), SINGLE.to_vec(), SEAT.to_vec()]
}

/// `behind` with nothing asked of the buffers that `asked` does not name.
pub(super) fn only(behind: &[Vec<f64>], asked: impl Fn(usize) -> bool) -> Vec<Vec<f64>> {
    let one = |(at, x): (usize, &Vec<f64>)| match asked(at) {
        true => x.clone(),
        false => vec![f64::NAN; x.len()],
    };
    behind.iter().enumerate().map(one).collect()
}

/// The buffer of the result.
pub(super) const OUT: usize = 7;

/// The windows that are tried: with as many rows as the window has or fewer, and with more, where
/// the last row reads none from before the step.
pub(super) const WINDOWS: [(&str, usize, bool); 3] = [
    ("window", W, false),
    ("window-counted", W, true),
    ("short-window", 2, true),
];

/// Each row reads the last positions of its request, those of the step as the step made them; each
/// row for itself and in groups.
#[test]
fn a_row_attends_to_the_coded_rows_of_its_own_step() {
    for (name, window, counted) in WINDOWS {
        let [mut given, mut behind] = numbers_of(window, 0);
        for grouped in [false, true] {
            let module = step(window, counted, grouped).0.module();
            let module = module.unwrap_or_else(|why| panic!("{name}, {grouped}: {why:?}"));
            if grouped {
                given.extend(groups());
                behind.extend(groups());
            }
            let name = format!(
                "unit-kept-own-{name}{}",
                if grouped { "-grouped" } else { "" }
            );
            let rows = only(&behind, |b| b == OUT);
            case_left(&name, &module, &given, &rows, LIMIT);
            let pools = only(&behind, |b| b != OUT);
            case_left(&format!("{name}-pools"), &module, &given, &pools, 0.0);
        }
    }
}

/// Why the step is refused that is changed so.
fn refused(counted: bool, change: impl FnOnce(&mut Hand, &By)) -> &'static str {
    let (mut h, by) = step(W, counted, false);
    change(&mut h, &by);
    match h.module() {
        Err(EmitError::View { why, .. } | EmitError::Unit { why, .. }) => why,
        other => panic!("{other:?}"),
    }
}

/// The operands of the attention, which is the last node.
fn operands(h: &mut Hand) -> &mut [OperandWire] {
    let last = h.contract.body.last_mut();
    &mut last.expect("the attention").args[2..]
}

#[test]
fn an_attention_to_other_rows_than_the_stored_ones_is_refused() {
    // One part from before the step alone, and each part of another node than is stored there.
    let why = refused(true, |h, _| operands(h)[2] = OperandWire::Input(4));
    assert!(why.contains("some parts and not the others"), "{why}");
    for part in 0..3 {
        let why = refused(true, |h, _| {
            if let OperandWire::Extended { body, .. } = &mut operands(h)[part] {
                *body = 0;
            }
        });
        assert!(why.contains("other rows of its own step"), "{part}: {why}");
        let why = refused(true, |h, _| {
            if let OperandWire::Extended { count, .. } = &mut operands(h)[part] {
                count.linear.constant += 1;
            }
        });
        assert!(
            why.contains("other rows than its request's"),
            "{part}: {why}"
        );
    }
    // The step's rows are read and nothing says that they are stored.
    let why = refused(true, |h, _| {
        for part in 0..3 {
            operands(h)[part] = OperandWire::Input(2 + part as u64);
        }
    });
    assert!(why.contains("twice or not at all"), "{why}");
}

#[test]
fn a_step_that_says_too_little_of_its_coded_rows_is_refused() {
    let (_, by) = step(W, true, false);
    let tables = [by.table, by.lens, by.starts, by.first];
    let slots = slid_slots(SLOTS, tables);
    let [least, most] = of_had(&by);
    for (fact, why) in [
        (&slots[5], "the place of its position"),
        (&slots[6], "the place of its position"),
        (&slots[4], "had before the step"),
        (&fits(&by), "an entry for each of its pages"),
        (&least, "counts what it reads from before the step"),
        (&most, "counts what it reads from before the step"),
    ] {
        let said = refused(true, |h, _| h.event().int_pre.retain(|f| f != fact));
        assert!(said.contains(why), "{why}: {said}");
    }
    // Without a word that counts them the rows of a long step cannot be told.
    assert!(step(ROWS, false, false).0.module().is_ok());
    let why = format!(
        "{:?}",
        step(ROWS - 1, false, false)
            .0
            .module()
            .expect_err("a refusal")
    );
    assert!(why.contains("more rows than the window"), "{why}");
}
