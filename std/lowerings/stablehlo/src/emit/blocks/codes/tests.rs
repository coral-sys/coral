//! Every code under powers of two from the least to the greatest that a row may have, against the
//! number format's own formula; and a step's entries by the list and by the truths, against the
//! operator's words worked out row by row.
//!
//! An entry that no row reads has turned numbers that are none, and every other one powers that are
//! none too, so that a place taken wrongly spoils the row. One entry that a single row reads is of
//! a row that was none: no other row may show it.
use super::*;
use crate::cases::{builder, finish, given, write_case, write_text};
use crate::emit::{blocks::attend, listed::listed};
use Element::{Bool, Bf16, F32, I32, U16, U32, U8};

/// A small row: 8 codes in groups of 4, two powers, 6 bytes of nobody; 8 turned numbers.
const WIDE: usize = 16;
const CODES: usize = 8;
const GROUP: usize = 4;
const NOBODYS: [f64; 6] = [1.0, 255.0, 7.0, 0.0, 128.0, 1.0];
const SIZES: (u64, u64) = (CODES as u64, GROUP as u64);
/// The least power that a bf16 has with every code, the greatest, and both sides of 32 and 128.
const POWERS: [u8; 8] = [10, 31, 32, 95, 121, 127, 160, 246];

/// The number of a code, by the format's formula; none for the two codes of no number.
fn number(code: u8) -> f64 {
    let (e, m) = (i32::from(code >> 3 & 15), f64::from(code & 7));
    let size = match (e, code & 7) {
        (15, 7) => f64::NAN,
        (0, _) => m * 2f64.powi(-9),
        _ => (8.0 + m) * 2f64.powi(e - 10),
    };
    if code >= 128 {
        -size
    } else {
        size
    }
}

fn power(byte: u8) -> f64 {
    2f64.powi(i32::from(byte) - 127)
}

fn bits(x: f64) -> f64 {
    f64::from(((x as f32).to_bits() >> 16) as u16)
}

/// Each code under each power; and with a power that is none at the one group, at the other and at
/// both: such a row is sick, and its numbers are still numbers, for the power of 1 stands there.
#[test]
fn each_code_becomes_its_number() {
    let (mut bytes, mut turned, mut keys, mut sick) = (vec![], vec![], vec![], vec![]);
    let mut pairs: Vec<[u8; 2]> = (0..POWERS.len())
        .map(|i| [POWERS[i], POWERS[(i + 3) % POWERS.len()]])
        .collect();
    pairs.extend([[255, 121], [127, 255], [255, 255]]);
    for powers in pairs {
        for row in 0..256 / CODES {
            let codes: Vec<u8> = (0..CODES).map(|i| (row * CODES + i) as u8).collect();
            bytes.extend(codes.iter().chain(&powers).map(|x| f64::from(*x)));
            bytes.extend(NOBODYS);
            sick.push(f64::from(u8::from(powers.contains(&255))));
            let there = powers.map(|p| if p == 255 { 127 } else { p });
            let of_code = |(i, c): (usize, &u8)| number(*c) * power(there[i / GROUP]);
            keys.extend(codes.iter().enumerate().map(of_code));
            for i in 0..WIDE - CODES {
                let x = (i as f64 - 3.5) * (row as f64 + 1.0) / 32.0;
                turned.push(bits(x));
                keys.push(x);
            }
        }
    }
    let rows = sick.len() as u64;
    let inputs = [
        given(U8, &[2, rows / 2, WIDE as u64], bytes),
        given(U16, &[2, rows / 2, (WIDE - CODES) as u64], turned),
    ];
    let mut b = builder(1, &inputs);
    let (k, m) = window_rows(&mut b, Val(0), Val(1), SIZES).expect("rows that fit");
    assert!(b.element(k) == Bf16 && b.element(m) == Bool);
    let module = finish(b, vec![k, m]);
    let given: Vec<_> = inputs.iter().map(|g| vec![g.numbers.clone()]).collect();
    write_case(
        "codes-each-by-chip",
        &module,
        &given,
        &[vec![keys], vec![sick]],
        0.0,
    );
}

/// Each byte that names a power a bf16 has.
#[test]
fn each_byte_becomes_its_power() {
    let bytes: Vec<u8> = (1..255).collect();
    let numbers = |of: &dyn Fn(u8) -> f64| -> Vec<f64> { bytes.iter().map(|n| of(*n)).collect() };
    let inputs = [given(U8, &[2, 127], numbers(&f64::from))];
    let mut b = builder(1, &inputs);
    let made = powers_of(&mut b, Val(0)).expect("bytes");
    let module = finish(b, vec![made]);
    let given = [vec![inputs[0].numbers.clone()]];
    write_case(
        "codes-powers",
        &module,
        &given,
        &[vec![numbers(&power)]],
        0.0,
    );
}

const HEADS: usize = 2;
const PAGE: usize = 32;
const POOL: usize = 6;
/// The pages of two requests; the second has given one page alone.
const LISTS: [[i32; 3]; 2] = [[4, 0, 3], [2, -1, -1]];
const MOST: usize = 6;
/// Rows a group.
const MANY: usize = 3;
/// As in the attention's own tests: one rounding of the powers and one of the result.
const LIMIT: f64 = 1.0 / 256.0;

/// What each row takes, by the entries' order in its request: as many as there is room for, one,
/// some over all three pages; none, some, and those of a row that does not count.
const TAKES: [&[usize]; 6] = [
    &[0, 31, 32, 63, 64, 95],
    &[95],
    &[5, 40, 41, 70],
    &[],
    &[0, 9, 31],
    &[1, 2, 3],
];
const COUNTS: [bool; 6] = [true, true, true, true, true, false];

/// Where entry `j` of the request of row `t` lies in the pool.
fn line(t: usize, j: usize) -> usize {
    LISTS[t / MANY][j / PAGE] as usize * PAGE + j % PAGE
}

struct Pool {
    bytes: Vec<f64>,
    turned: Vec<f64>,
    numbers: Vec<f64>,
}

/// The row that reads the entry of a row that was none, and which of its request's it is.
const SICK: (usize, usize) = (2, 40);

/// Entries with codes of middling size; those that nobody reads are spoilt, and so is the sick one,
/// with one power that is none and the other as it comes.
///
/// `endless`: that one is stored as a row of numbers, and a turn has left an infinity in it.
fn pool(endless: bool) -> Pool {
    let mut read: Vec<usize> = vec![];
    for t in (0..TAKES.len()).filter(|t| COUNTS[*t]) {
        read.extend(TAKES[t].iter().map(|j| line(t, *j)));
    }
    let mut p = Pool {
        bytes: vec![],
        turned: vec![],
        numbers: vec![],
    };
    for at in 0..POOL * PAGE {
        let is_sick = at == line(SICK.0, SICK.1);
        let is_read = read.contains(&at) && !is_sick;
        // Half of those that nobody reads have powers: the others alone would keep them out.
        let powers = match (is_sick, is_read || at % 2 == 1) {
            (true, _) if !endless => [126, 255],
            (true, _) | (_, true) => [126, 128],
            _ => [255, 255],
        };
        for i in 0..CODES {
            let code = ((at * 37 + i * 101) % 40 + 40 + (at + i) % 2 * 128) as u8;
            p.bytes.push(f64::from(code));
            let x = number(code) * power(powers[i / GROUP]);
            p.numbers.push(if is_sick { f64::NAN } else { x });
        }
        p.bytes.extend(powers.map(f64::from));
        p.bytes.extend(NOBODYS);
        for i in 0..WIDE - CODES {
            let x = ((at * 13 + i * 29) % 65) as f64 / 32.0 - 1.0;
            let none = if is_sick && endless { 32640.0 } else { 32704.0 };
            p.turned.push(if is_read { bits(x) } else { none });
            p.numbers.push(x);
        }
    }
    p
}

/// Each row's result by the operator's words; none of a row that does not count.
fn wanted(query: &[f64], sink: &[f64], pool: &Pool) -> Vec<f64> {
    let mut out = vec![];
    for t in 0..TAKES.len() {
        for head in 0..HEADS {
            let q = &query[(t * HEADS + head) * WIDE..][..WIDE];
            let (mut whole, mut sum) = (sink[head].exp(), [0.0; WIDE]);
            for j in TAKES[t] {
                let x = &pool.numbers[line(t, *j) * WIDE..][..WIDE];
                let dot: f64 = q.iter().zip(x).map(|(a, b)| a * b).sum();
                let power = (dot / (WIDE as f64).sqrt()).exp();
                whole += power;
                sum.iter_mut().zip(x).for_each(|(s, e)| *s += power * e);
            }
            out.extend(sum.map(|s| if COUNTS[t] { s / whole } else { f64::NAN }));
        }
    }
    out
}

#[test]
fn the_taken_entries_are_read_by_list_and_by_truths() {
    entries_are_read("codes-taken", false);
}

/// The rows of the other request do not see that an entry is endless by its turn. Of its own
/// request nothing is asked.
#[test]
fn an_endless_entry_does_not_leave_its_request() {
    entries_are_read("codes-taken-endless", true);
}

fn entries_are_read(name: &str, endless: bool) {
    let pool = pool(endless);
    let rows = TAKES.len();
    let query = crate::emit::dense::tests::numbers(rows * HEADS * WIDE, 53);
    let query: Vec<f64> = query.iter().map(|x| x / 8.0).collect();
    let sink = vec![0.5, -1.25];
    let mut wanted = wanted(&query, &sink, &pool);
    // Which results are no numbers: those of the row that reads the sick entry, and no others.
    let mut none: Vec<f64> = (0..rows * HEADS * WIDE)
        .map(|at| match at / (HEADS * WIDE) {
            t if !COUNTS[t] => f64::NAN,
            t => f64::from(u8::from(t == SICK.0)),
        })
        .collect();
    let mut words = vec![];
    for takes in TAKES {
        let mut own = [0_u32; 3];
        takes.iter().for_each(|j| own[j / PAGE] |= 1 << (j % PAGE));
        words.extend(own.map(f64::from));
    }
    let lists = |t: usize| LISTS[t].map(f64::from);
    let alone: Vec<f64> = (0..rows).flat_map(|t| lists(t / MANY)).collect();
    let together: Vec<f64> = (0..rows / MANY).flat_map(lists).collect();
    let counts: Vec<f64> = COUNTS.iter().map(|c| f64::from(u8::from(*c))).collect();
    let (r, w, p) = (rows as u64, WIDE as u64, POOL as u64);
    let page = PAGE as u64;
    let groups = r / MANY as u64;
    let inputs = [
        given(U8, &[p, page, w], pool.bytes.clone()),
        given(U16, &[p, page, w - CODES as u64], pool.turned.clone()),
        given(I32, &[r, 3], alone),
        given(I32, &[groups, 3], together),
        given(U32, &[r, 3], words),
        given(Bool, &[r], counts),
        given(Bf16, &[r, HEADS as u64, w], query),
        given(F32, &[HEADS as u64], sink),
    ];
    let mut b = builder(1, &inputs);
    let of = Entries {
        coded: Val(0),
        turned: Val(1),
        page,
        wide: w,
        codes: SIZES.0,
        group: SIZES.1,
    };
    let mut both = || -> Result<Vec<Val>, EmitError> {
        let at = listed(&mut b, Val(4), MOST as u64)?;
        let counts = b.reshape(Val(5), &[r, 1])?;
        let one = taken(&mut b, of, Val(2), (at, counts))?;
        let query = b.reshape(Val(6), &[r, 1, HEADS as u64, w])?;
        let first = attend(&mut b, query, Val(7), &[one])?;

        let many = [groups, MANY as u64];
        let words = b.reshape(Val(4), &[groups, MANY as u64, 3])?;
        let counts = b.reshape(Val(5), &many)?;
        let all = by_truths(&mut b, of, Val(3), (words, counts))?;
        let query = b.reshape(Val(6), &[groups, MANY as u64, HEADS as u64, w])?;
        let second = attend(&mut b, query, Val(7), &[all])?;
        let mut made = vec![first, second];
        for x in [first, second] {
            let bits = b.bits_as(x, U16)?;
            made.push(b.is_none(bits)?);
        }
        Ok(made)
    };
    let made = both().expect("shapes that fit");
    let module = finish(b, made);
    let inputs: Vec<_> = inputs.into_iter().map(|g| vec![g.numbers]).collect();
    if endless {
        for x in [&mut wanted, &mut none] {
            x[..MANY * HEADS * WIDE].fill(f64::NAN);
        }
    }
    let both = [&wanted, &wanted, &none, &none].map(|x| vec![x.clone()]);
    write_case(name, &module, &inputs, &both, LIMIT);
}

/// The published sizes, for the compiler of the real chips: 32 rows alone with 512 entries each out
/// of 192 pages, by one list and four rows at a time, so that their pages lie in the fast memory;
/// and a text of 192 pages for 256 rows.
#[test]
fn the_entries_at_the_published_sizes() {
    let empty = |element, shape: &[u64]| given(element, shape, vec![]);
    let of = Entries {
        coded: Val(0),
        turned: Val(1),
        page: 32,
        wide: 512,
        codes: 448,
        group: 64,
    };
    for (name, groups, rows) in [("alone", 32, 1), ("together", 1, 256)] {
        let inputs = [
            empty(U8, &[7200, 32, 512]),
            empty(U16, &[7200, 16, 128]),
            empty(I32, &[groups, 192]),
            empty(U32, &[groups * rows, 192]),
            empty(Bool, &[groups, rows]),
            empty(Bf16, &[groups, rows, 8, 512]),
            empty(F32, &[8]),
        ];
        let mut b = builder(1, &inputs);
        let mut made = || -> Result<Val, EmitError> {
            if rows > 1 {
                let words = b.reshape(Val(3), &[groups, rows, 192])?;
                let piece = by_truths(&mut b, of, Val(2), (words, Val(4)))?;
                return attend(&mut b, Val(5), Val(6), &[piece]);
            }
            let at = listed(&mut b, Val(3), 512)?;
            let mut parts = vec![];
            for from in (0..groups).step_by(4) {
                let mut cut = |x| b.slice(x, 0, from, from + 4);
                let (pages, at, asks, query) = (cut(Val(2))?, cut(at)?, cut(Val(4))?, cut(Val(5))?);
                let piece = taken(&mut b, of, pages, (at, asks))?;
                parts.push(attend(&mut b, query, Val(6), &[piece])?);
            }
            b.concatenate(&parts, 0)
        };
        let made = made().expect("a text");
        write_text(&format!("size-codes-{name}"), &finish(b, vec![made]));
    }
}

type Shapes = (&'static [u64], &'static [u64], (u64, u64));

#[test]
fn rows_that_do_not_fit_are_refused() {
    let shapes: [Shapes; 6] = [
        // Fewer turned numbers than bytes behind the codes, no whole groups, more groups than
        // bytes.
        (&[1, 4, 16], &[1, 4, 7], (8, 4)),
        (&[1, 4, 16], &[1, 4, 8], (8, 3)),
        (&[1, 4, 16], &[1, 4, 7], (9, 1)),
        (&[1, 4, 16], &[1, 3, 8], (8, 4)),
        (&[4, 16], &[4, 8], (8, 4)),
        (&[1, 4, 16], &[1, 4, 8], (8, 0)),
    ];
    for (coded, turned, sizes) in shapes {
        let mut b = builder(1, &[given(U8, coded, []), given(U16, turned, [])]);
        let made = window_rows(&mut b, Val(0), Val(1), sizes);
        assert!(made.is_err(), "{coded:?} {turned:?} {sizes:?}");
    }
}
