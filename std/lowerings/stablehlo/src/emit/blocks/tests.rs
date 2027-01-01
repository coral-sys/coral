//! The attention over blocks on numbers, against the operator's own words worked out here in f64,
//! row by row and place by place.
//!
//! The limit is one part in 256: the exponentials are rounded to bf16 once before the last product
//! and the result once, each by at most one part in 512 of numbers that are 1 at the most.
use super::groups::{alone, back, in_groups, SeatLists};
use super::{attend, BlockPiece};
use crate::ir::BinaryOperation;
use crate::cases::{builder, finish, given, shown, write_case, Given};
use crate::ir::{Element, Module, Val};
use crate::why::EmitError;

const HEADS: usize = 2;
const WIDTH: usize = 8;
const LIMIT: f64 = 1.0 / 256.0;

/// Places that are read by the rows of each group.
struct Places {
    /// How many a group has.
    many: usize,
    /// `[M, K, WIDTH]`.
    keys: Vec<f64>,
    /// `[M, B, K]`.
    sees: Vec<bool>,
    /// `[M, K]`: the place is there and has no number.
    marked: Option<Vec<bool>>,
}

/// `n` numbers of size 1 at the most that a bf16 has exactly.
fn numbers(n: usize, seed: u64) -> Vec<f64> {
    let sixteenths = crate::emit::dense::tests::numbers(n, seed);
    sixteenths.iter().map(|x| x / 8.0).collect()
}

/// The places of a window of `many`, oldest first: row `r` of the step has the last `held[r]`, and
/// where nothing is `other` stands.
fn window(many: usize, held: &[usize], other: f64, seed: u64) -> Places {
    let mut keys = numbers(held.len() * many * WIDTH, seed);
    let sees: Vec<bool> = (held.iter())
        .flat_map(|h| (0..many).map(move |k| k + h >= many))
        .collect();
    for (place, seen) in sees.iter().enumerate() {
        if !seen {
            keys[place * WIDTH..(place + 1) * WIDTH].fill(other);
        }
    }
    Places {
        many,
        keys,
        sees,
        marked: None,
    }
}

struct Case {
    groups: usize,
    rows: usize,
    query: Vec<f64>,
    sink: Vec<f64>,
    pieces: Vec<Places>,
}

impl Case {
    fn new(groups: usize, rows: usize, pieces: Vec<Places>) -> Self {
        Self {
            groups,
            rows,
            query: numbers(groups * rows * HEADS * WIDTH, 7),
            sink: vec![0.5, -1.25],
            pieces,
        }
    }

    /// What the operator says: of each row and head the rows that it reads, each by the exponential
    /// of its product with the query over the root of the width, over the sum of these exponentials
    /// and that of the sink. `None` for a row that reads a marked place.
    fn wanted(&self) -> Vec<Option<f64>> {
        let mut out = vec![];
        for row in 0..self.groups * self.rows {
            let group = row / self.rows;
            let read: Vec<(&Places, usize)> = (self.pieces.iter())
                .flat_map(|p| (0..p.many).map(move |k| (p, k)))
                .filter(|(p, k)| p.sees[row * p.many + k])
                .collect();
            let sick = (read.iter())
                .any(|(p, k)| p.marked.as_ref().is_some_and(|m| m[group * p.many + k]));
            for head in 0..HEADS {
                let q = &self.query[(row * HEADS + head) * WIDTH..][..WIDTH];
                let (mut whole, mut sum) = (self.sink[head].exp(), [0.0; WIDTH]);
                for (p, k) in &read {
                    let x = &p.keys[(group * p.many + k) * WIDTH..][..WIDTH];
                    let dot: f64 = q.iter().zip(x).map(|(a, b)| a * b).sum();
                    let power = (dot / (WIDTH as f64).sqrt()).exp();
                    whole += power;
                    sum.iter_mut().zip(x).for_each(|(s, e)| *s += power * e);
                }
                out.extend(sum.iter().map(|s| (!sick).then_some(s / whole)));
            }
        }
        out
    }

    fn arrays(&self) -> Vec<Given> {
        let [m, r, h, d] = [self.groups, self.rows, HEADS, WIDTH].map(|n| n as u64);
        let mut all = vec![
            given(Element::Bf16, &[m, r, h, d], self.query.clone()),
            given(Element::F32, &[h], self.sink.clone()),
        ];
        let truth = |of: &[bool]| -> Vec<f64> { of.iter().map(|x| f64::from(*x)).collect() };
        for p in &self.pieces {
            let k = p.many as u64;
            let no = vec![false; self.groups * p.many];
            all.push(given(Element::Bf16, &[m, k, d], p.keys.clone()));
            all.push(given(Element::Bool, &[m, r, k], truth(&p.sees)));
            all.push(given(
                Element::Bool,
                &[m, k],
                truth(p.marked.as_ref().unwrap_or(&no)),
            ));
        }
        all
    }

    /// The module, whose results are the rows and which of their numbers are none.
    fn module(&self) -> Result<Module, EmitError> {
        let mut b = builder(1, &self.arrays());
        let pieces: Vec<BlockPiece> = (self.pieces.iter().zip(0u32..))
            .map(|(p, at)| BlockPiece {
                keys: Val(2 + 3 * at),
                sees: Val(3 + 3 * at),
                marked: p.marked.as_ref().map(|_| Val(4 + 3 * at)),
            })
            .collect();
        let made = attend(&mut b, Val(0), Val(1), &pieces)?;
        let bits = b.bits_as(made, Element::U16)?;
        let none = b.is_none(bits)?;
        Ok(finish(b, vec![made, none]))
    }

    fn check(&self, name: &str) {
        let module = self
            .module()
            .unwrap_or_else(|why| panic!("{name}: {why:?}"));
        let given: Vec<_> = (self.arrays().into_iter())
            .map(|g| vec![g.numbers])
            .collect();
        let wanted = self.wanted();
        let rows = wanted.iter().map(|x| x.unwrap_or(f64::NAN)).collect();
        let none = wanted.iter().map(|x| f64::from(x.is_none())).collect();
        write_case(
            &format!("blocks-{name}"),
            &module,
            &given,
            &[vec![rows], vec![none]],
            LIMIT,
        );
    }
}

/// Each row reads for itself. The first rows of a request have fewer places, and where none is
/// there stands what would spoil any sum: no number, an infinity, or another request's row.
#[test]
fn a_place_that_is_not_there_does_nothing() {
    for (name, other) in [
        ("no-number", f64::NAN),
        ("infinity", f64::INFINITY),
        ("another-row", 0.75),
    ] {
        let held = [6, 1, 3, 6, 2];
        let case = Case::new(5, 1, vec![window(6, &held, other, 11)]);
        case.check(&format!("window-{name}"));
    }
}

/// Rows of a group read the same places, each three of them. Place 0 lies in the same page before
/// the window of every row, and has no number.
#[test]
fn rows_of_a_group_read_the_same_places() {
    let (groups, rows, many) = (2, 4, 7);
    let mut keys = numbers(groups * many * WIDTH, 13);
    keys[..WIDTH].fill(f64::NAN);
    keys[many * WIDTH..(many + 1) * WIDTH].fill(f64::NAN);
    let sees = (0..groups * rows * many)
        .map(|at| (at / many % rows, at % many))
        .map(|(row, place)| (row + 1..=row + 3).contains(&place))
        .collect();
    let places = Places {
        many,
        keys,
        sees,
        marked: None,
    };
    Case::new(groups, rows, vec![places]).check("group");
}

/// The window and two pieces of entries. The largest score comes late, some rows see no entry, and
/// one sees nothing at all.
#[test]
fn pieces_add_up() {
    let mut near = window(4, &[4, 0, 2], f64::NAN, 17);
    near.sees[4 + 3] = false;
    let mut far = window(3, &[3, 0, 1], f64::NAN, 19);
    let last = window(2, &[0, 0, 2], f64::NAN, 23);
    let mut case = Case::new(3, 1, vec![]);
    let towards_the_query: Vec<f64> = case.query[..WIDTH].iter().map(|x| x.signum()).collect();
    far.keys[..WIDTH].copy_from_slice(&towards_the_query);
    case.pieces = vec![near, far, last];
    case.check("pieces");
}

/// A row that reads a marked place gets no number, and the rows beside it in the group get theirs.
/// The last place is marked too, and nobody reads it.
#[test]
fn a_marked_place_spoils_its_readers_alone() {
    let (rows, many) = (4, 7);
    let mut keys = numbers(many * WIDTH, 29);
    keys[2 * WIDTH..3 * WIDTH].fill(f64::NAN);
    keys[6 * WIDTH..].fill(f64::NAN);
    let sees = (0..rows * many)
        .map(|at| at % many <= at / many + 1)
        .collect();
    let first = Places {
        many,
        keys,
        sees,
        marked: Some(vec![false, false, true, false, false, false, true]),
    };
    let sees = (0..rows * many).map(|at| at / many == 0).collect();
    let second = Places {
        many,
        keys: numbers(many * WIDTH, 31),
        sees,
        marked: Some(vec![false; many]),
    };
    Case::new(1, rows, vec![first, second]).check("marked");
}

/// A step of 12 rows: five of one request, which are a group of four and one of one, a request with
/// one row, three rows of another, one more single row, and two dead ones. One group and one single
/// place are not used. Each request has five places, and row `n` of it reads those from its own
/// number on. Every live row gets what it would get by itself.
#[test]
fn rows_go_into_groups_and_back() {
    let (many, places, rows, groups) = (4, 5, 12, 4);
    let request = [0, 0, 0, 0, 0, 1, 2, 2, 2, 3];
    let number = [0, 1, 2, 3, 4, 0, 0, 1, 2, 0];
    let start = [0, 4, 6, -1];
    let single = [5, 9, -1];
    let seat = [0, 0, 0, 0, 1, 4, 2, 2, 2, 5, -1, -1];
    let kept = numbers(4 * places * WIDTH, 37);
    let of_request = |r: usize| kept[r * places * WIDTH..(r + 1) * places * WIDTH].to_vec();
    let mut by_row = Case::new(request.len(), 1, vec![]);
    by_row.query = numbers(rows * HEADS * WIDTH, 41);
    by_row.pieces = vec![Places {
        many: places,
        keys: request.iter().flat_map(|r| of_request(*r)).collect(),
        sees: (number.iter())
            .flat_map(|n| (0..places).map(move |k| k >= *n))
            .collect(),
        marked: None,
    }];
    let mut wanted: Vec<f64> = by_row
        .wanted()
        .into_iter()
        .map(|x| x.expect("a number"))
        .collect();
    wanted.resize(rows * HEADS * WIDTH, f64::NAN);
    // What each group and each single row finds: the places of the request of its first row, and
    // for each row of the step, whichever stands there, which of them it reads.
    let first_of = |start: &[i32]| -> Vec<f64> {
        (start.iter())
            .flat_map(|t| of_request(request[(*t).max(0) as usize]))
            .collect()
    };
    // Of what nobody who counts there reads nothing is known: the places before the one row of the
    // second group, and all that unused places find.
    let (mut in_groups_keys, mut alone_keys) = (first_of(&start), first_of(&single));
    in_groups_keys[places * WIDTH..(places + 4) * WIDTH].fill(f64::NAN);
    in_groups_keys[3 * places * WIDTH..].fill(f64::NAN);
    alone_keys[2 * places * WIDTH..].fill(f64::NAN);
    let reads: Vec<f64> = (0..rows)
        .flat_map(|t| (0..places).map(move |k| f64::from(k >= *number.get(t).unwrap_or(&0))))
        .collect();
    let table = |of: &[i32]| -> Vec<f64> { of.iter().map(|x| f64::from(*x)).collect() };
    let [r, h, d, k] = [rows, HEADS, WIDTH, places].map(|n| n as u64);
    let inputs = [
        given(Element::Bf16, &[r, h, d], by_row.query.clone()),
        given(Element::F32, &[h], by_row.sink.clone()),
        given(Element::I32, &[groups], table(&start)),
        given(Element::I32, &[3], table(&single)),
        given(Element::I32, &[r], table(&seat)),
        given(Element::Bool, &[r, k], reads),
        given(Element::Bf16, &[groups, k, d], in_groups_keys),
        given(Element::Bf16, &[3, k, d], alone_keys),
    ];
    let mut b = builder(1, &inputs);
    let tables = SeatLists {
        group_start: Val(2),
        alone: Val(3),
        seat: Val(4),
    };
    let mut made = || -> Result<Val, EmitError> {
        let mut of = vec![];
        for (at, keys) in [
            (in_groups(&mut b, tables, r, many)?, Val(6)),
            (alone(&mut b, tables, r)?, Val(7)),
        ] {
            let query = b.take_rows(Val(0), at.row)?;
            let reads = b.take_rows(Val(5), at.row)?;
            let wide = b.shape(reads).to_vec();
            let counts = b.broadcast(at.counts, &wide, &[0, 1])?;
            let sees = b.binary(BinaryOperation::And, reads, counts)?;
            let piece = BlockPiece {
                keys,
                sees,
                marked: None,
            };
            of.push(attend(&mut b, query, Val(1), &[piece])?);
        }
        back(&mut b, tables, of[0], of[1], many)
    };
    let made = made().expect("groups");
    let module = finish(b, vec![made]);
    let given: Vec<_> = inputs.into_iter().map(|g| vec![g.numbers]).collect();
    write_case("blocks-step", &module, &given, &[vec![wanted]], LIMIT);
}

/// Shapes that do not fit are refused.
#[test]
fn what_does_not_fit_is_refused() {
    let case = || Case::new(5, 1, vec![window(6, &[6, 1, 3, 6, 2], 0.0, 11)]);
    assert!(shown(&case().module().expect("fits")).contains("stablehlo.dot_general"));
    let mut other = case();
    other.sink.push(0.0);
    let mut b = builder(
        1,
        &[
            other.arrays()[0].clone(),
            given(Element::F32, &[3], other.sink),
        ],
    );
    let refused = attend(&mut b, Val(0), Val(1), &[]);
    assert!(
        matches!(refused, Err(EmitError::Shape { .. })),
        "{refused:?}"
    );
}
