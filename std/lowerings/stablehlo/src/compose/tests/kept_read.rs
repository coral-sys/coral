//! DeepSeek-V4's attention over the last rows that a request has kept, by the contract's view of
//! them (`attend_window` of the TPU's V4 parts): codes and scales in one pool, the turned
//! numbers in another with two positions a line, both read through a window whose old pages have
//! left. The tables and the step are those of [`super::window`].
use super::super::view::{linear, sum, word};
use super::by_hand::{dim, Hand, LIVE, PLAIN_CODES, REQUESTS};
use super::window::{ofs, words, By, C, LISTED, M, OWN, P, ROWS, STARTS, TABLE, W};
use super::stores::split;
use super::{bf16_bits, case, numbers};
use crate::ir::Element::{self, Bf16, F8E4M3Fn, F32, I32, U16, U32, U8};
use crate::why::EmitError;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;

/// Query heads, codes a row, codes a scale, turned numbers, and bytes of a coded row: the codes,
/// two scales, and two of nobody.
pub(super) const H: usize = 2;
pub(super) const CODES: usize = 8;
pub(super) const GROUP: usize = 4;
pub(super) const TURNED: usize = 4;
pub(super) const POSITION: usize = 12;
pub(super) const WIDTH: usize = CODES + TURNED;
/// The buffers behind the three tables.
pub(super) const CODED_POOL: BufferIxWire = BufferIxWire(5);
pub(super) const TURNED_POOL: BufferIxWire = BufferIxWire(6);
/// The powers are rounded to bf16 and so is the result, of numbers of size 4 at the most.
pub(super) const LIMIT: f64 = 1.0 / 64.0;

/// The port of `count` numbers from byte `first` on of each position of `position` bytes.
pub(super) fn run(
    by: &By,
    (pool, format): (BufferIxWire, Element),
    [position, first, count]: [usize; 3],
) -> PortWire {
    let (c, m) = (C as i64, M as i64);
    let bytes = format.bytes() as i64;
    let begun = by.own(0, 3);
    // `t`, `j`, the number, `r`, `p`, `i`.
    let mut guards = begun.clone();
    let mut room = by.behind(1, 0, (0, 3));
    room.linear.terms.push((-1, dim(1)));
    guards.push(room);
    for s in [1, -1] {
        let terms = [(s, dim(1)), (-s * c, dim(4)), (-s, dim(5))];
        let words = [(s, ofs(by.low, 0, 0)), (-s * c, ofs(by.first, 0, 3))];
        guards.push(sum(0, &terms, &words));
    }
    let listed = [(1, ofs(by.listed, 0, 3))];
    guards.push(sum(-1, &[(-c, dim(4)), (-1, dim(5))], &listed));
    let bounds = vec![
        linear(0, &[(1, LIVE)]),
        linear(by.window as i64, &[]),
        linear(count as i64, &[]),
        linear(0, &[(1, REQUESTS)]),
        linear(m, &[]),
        linear(c, &[]),
    ];
    let place = [(position as i64, dim(5)), (bytes, dim(2))];
    let page = word(by.table, WordKindWire::I32, 0, &[(m, dim(3)), (1, dim(4))]);
    let offset = sum(first as i64, &place, &[(position as i64 * c, page)]);
    let mut view = Hand::view(pool, format, bounds, guards, offset);
    if format == F8E4M3Fn {
        view.codec = PLAIN_CODES;
    }
    PortWire {
        view,
        members: by.behind(1, 1, (0, 3)),
        zero: vec![],
        mirror: None,
        pin: Some(PinWire {
            guards: begun,
            count: linear(0, &[(1, REQUESTS)]),
        }),
    }
}

pub(super) const RUNS: [((BufferIxWire, Element), [usize; 3]); 3] = [
    ((CODED_POOL, F8E4M3Fn), [POSITION, 0, CODES]),
    ((CODED_POOL, U8), [POSITION, CODES, CODES / GROUP]),
    ((TURNED_POOL, Bf16), [2 * TURNED, 0, TURNED]),
];

fn attend() -> (Hand, By) {
    attend_through(W)
}

/// The same through a window of so many positions.
pub(super) fn attend_through(window: usize) -> (Hand, By) {
    let mut h = Hand::new(ROWS as i64, 0);
    let by = By {
        window,
        ..By::new(&mut h)
    };
    let n = |x: usize| x as u64;
    let q = h.array(Bf16, &[n(ROWS), n(H * WIDTH)]);
    let sink = h.array(F32, &[n(H)]);
    let coded = h.array(U8, &[n(P), n(C), n(POSITION)]);
    let turned = h.array(U16, &[n(P), n(C / 2), n(2 * TURNED)]);
    assert_eq!((coded, turned), (CODED_POOL, TURNED_POOL));
    let out = h.array(Bf16, &[n(ROWS), n(H * WIDTH)]);
    let mut args = vec![
        h.row(q, Bf16, (H * WIDTH) as i64),
        h.shared(sink, F32, 0, H as i64),
    ];
    for (of, laid) in RUNS {
        args.push(OperandWire::Input(h.contract.inputs.len() as u64));
        h.contract.inputs.push(run(&by, of, laid));
    }
    let words = [n(H), n(WIDTH), n(TURNED), n(GROUP), n(window), 0, 0, 0];
    let made = h.node("coral/attend-blocks", &words, &args, (H * WIDTH) as i64);
    h.store(out, Bf16, (H * WIDTH) as i64, made);
    h.event().int_pre.extend(by.facts());
    (h, by)
}

/// What a wrong reading would do.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Reads {
    Right,
    Wider,
    Narrower,
    /// As if no page had left.
    FirstForgotten,
    /// Each scale for the other half of the codes.
    ScalesExchanged,
}

/// Where position `p` of request `r` lies in a pool, `first` pages of the request having left.
pub(super) fn line(r: usize, p: usize, first: usize) -> usize {
    TABLE[r * M + p / C - first] * C + p % C
}

/// The positions that row `t` reads, as lines of the pools.
pub(super) fn seen(t: usize, reads: Reads) -> Vec<usize> {
    let (r, first, own) = OWN[t];
    let window = match reads {
        Reads::Wider => W + 1,
        Reads::Narrower => W - 1,
        _ => W,
    };
    let first = if reads == Reads::FirstForgotten {
        0
    } else {
        first
    };
    ((own + 1).saturating_sub(window)..=own)
        .filter(|p| p / C >= first && p / C - first < M)
        .map(|p| line(r, p, first))
        .collect()
}

/// The number of a code by the table of the format.
pub(super) fn number(code: u8) -> f64 {
    let (e, m) = (i32::from(code >> 3 & 15), f64::from(code & 7));
    let size = if e == 0 {
        m / 512.0
    } else {
        (8.0 + m) * 2f64.powi(e - 10)
    };
    if code >> 7 == 1 {
        -size
    } else {
        size
    }
}

pub(super) struct Pools {
    coded: Vec<u8>,
    turned: Vec<f64>,
}

impl Pools {
    /// Codes of every size up to 4 with scales of 1/4, 1/2 and 1, no two rows the same.
    pub(super) fn new() -> Self {
        Pools::of(P * C, 0)
    }

    /// The same of so many rows, others by another `seed`.
    pub(super) fn of(rows: usize, seed: usize) -> Self {
        let mut coded = vec![];
        for at in 0..rows {
            for k in 0..CODES {
                let h = (at * CODES + k + 1 + seed) * 2_654_435 % 997;
                coded.push((h % 72) as u8 | ((h / 72 % 2) as u8) << 7);
            }
            coded.extend([125 + (at % 3) as u8, 125 + (at / 3 % 3) as u8]);
            coded.extend([0xff; POSITION - CODES - CODES / GROUP]);
        }
        let turned = numbers(rows * TURNED, 5 + seed);
        Pools {
            coded,
            turned: turned.iter().map(|x| x / 8.0).collect(),
        }
    }

    /// The numbers of the row at `line`.
    pub(super) fn row(&self, line: usize, reads: Reads) -> Vec<f64> {
        let own = &self.coded[line * POSITION..][..POSITION];
        let scale = |k: usize| {
            let group = match reads {
                Reads::ScalesExchanged => 1 - k / GROUP,
                _ => k / GROUP,
            };
            2f64.powi(i32::from(own[CODES + group]) - 127)
        };
        let codes = (0..CODES).map(|k| number(own[k]) * scale(k));
        let turned = &self.turned[line * TURNED..][..TURNED];
        codes.chain(turned.iter().copied()).collect()
    }

    /// What each row gets from its window alone.
    fn attended(&self, q: &[f64], sink: &[f64], reads: Reads) -> Vec<f64> {
        attended(q, sink, |t| {
            seen(t, reads).iter().map(|l| self.row(*l, reads)).collect()
        })
    }

    /// The arrays, in which every position that no row reads has codes, powers and numbers that are
    /// none.
    pub(super) fn given(&self) -> [Vec<f64>; 2] {
        let read: Vec<usize> = (0..ROWS).flat_map(|t| seen(t, Reads::Right)).collect();
        self.but_for(&read)
    }

    /// The same where the rows at `read` are the ones that are read.
    pub(super) fn but_for(&self, read: &[usize]) -> [Vec<f64>; 2] {
        let (mut coded, mut turned) = (self.coded.clone(), bf16_bits(&self.turned));
        for line in (0..self.coded.len() / POSITION).filter(|l| !read.contains(l)) {
            coded[line * POSITION..][..POSITION].fill(0xff);
            turned[line * TURNED..][..TURNED].fill(f64::from(0x7fc0));
        }
        [coded.into_iter().map(f64::from).collect(), turned]
    }
}

/// What each row gets, by the operator's words, of the rows that it reads.
pub(super) fn attended(q: &[f64], sink: &[f64], rows: impl Fn(usize) -> Vec<Vec<f64>>) -> Vec<f64> {
    let mut out = vec![];
    for t in 0..ROWS {
        let rows = rows(t);
        for h in 0..H {
            let q = &q[(t * H + h) * WIDTH..][..WIDTH];
            let score = |x: &Vec<f64>| {
                let dot: f64 = q.iter().zip(x).map(|(a, b)| a * b).sum();
                (dot / (WIDTH as f64).sqrt()).exp()
            };
            let powers: Vec<f64> = rows.iter().map(score).collect();
            let whole = sink[h].exp() + powers.iter().sum::<f64>();
            for d in 0..WIDTH {
                let of = |(p, x): (&f64, &Vec<f64>)| p * x[d];
                out.push(powers.iter().zip(&rows).map(of).sum::<f64>() / whole);
            }
        }
    }
    out
}

/// The tables of a step's groups: two groups of two rows, two single places. Rows 0 and 1 are the
/// first group and row 2 the second; row 3, the one of its request, sits alone.
#[derive(Clone, Copy)]
pub(super) struct Seats {
    group_start: BufferIxWire,
    single: BufferIxWire,
    seat: BufferIxWire,
    front: BufferIxWire,
}
pub(super) const START: [f64; 2] = [0.0, 2.0];
pub(super) const SINGLE: [f64; 2] = [3.0, -1.0];
pub(super) const SEAT: [f64; ROWS] = [0.0, 0.0, 1.0, 2.0];

impl Seats {
    pub(super) fn new(h: &mut Hand) -> Self {
        Seats {
            group_start: h.array(I32, &[2]),
            single: h.array(I32, &[2]),
            seat: h.array(I32, &[ROWS as u64]),
            front: BufferIxWire(910),
        }
    }

    /// The three that a program is given: the first rows, the single ones, and the seats.
    pub(super) fn tables(&self) -> [BufferIxWire; 3] {
        [self.group_start, self.single, self.seat]
    }

    /// The facts of `grouped_rows` that speak of live rows, in the order in which it has them.
    pub(super) fn facts(&self, by: &By) -> Vec<AssertWire> {
        let live = linear(0, &[(1, LIVE)]);
        let (seat, front) = (ofs(self.seat, 0, 0), ofs(self.front, 0, 0));
        let hold =
            |bounds: Vec<LinearWire>, guards: Vec<AffineWire>, conclusion| AssertWire::AllHold {
                rank: bounds.len() as u64,
                bounds,
                guards,
                conclusion,
            };
        let mut all = vec![
            hold(
                vec![linear(ROWS as i64, &[])],
                vec![],
                sum(3, &[], &[(-1, seat.clone())]),
            ),
            hold(
                vec![live.clone()],
                vec![],
                sum(0, &[], &[(1, seat.clone())]),
            ),
        ];
        for (table, from, many) in [(self.group_start, 0, 2), (self.single, 2, 1)] {
            let first = ofs(table, 0, 1);
            let sits = [1, -1].map(|s| sum(-s * from, &[(-s, dim(1))], &[(s, seat.clone())]));
            for says in [
                sum(0, &[], &[(1, first.clone())]),
                sum(0, &[(1, dim(0))], &[(-1, first.clone())]),
                sum(many - 1, &[(-1, dim(0))], &[(1, first.clone())]),
                sum(0, &[], &[(-1, first.clone()), (1, front.clone())]),
                sum(0, &[], &[(1, first.clone()), (-1, front.clone())]),
            ] {
                all.push(hold(
                    vec![live.clone(), linear(2, &[])],
                    sits.to_vec(),
                    says,
                ));
            }
        }
        let begins = [(-1, ofs(by.starts, 0, 1)), (1, front)];
        all.push(hold(
            vec![live, linear(0, &[(1, REQUESTS)])],
            by.own(0, 1),
            sum(0, &[], &begins),
        ));
        all
    }
}

fn attend_in_groups() -> (Hand, By, Seats) {
    let (mut h, by) = attend();
    let seats = Seats::new(&mut h);
    h.event().int_pre.extend(seats.facts(&by));
    (h, by, seats)
}

#[test]
fn a_row_attends_over_its_kept_rows() {
    let module = attend().0.module().expect("an attention");
    let grouped = attend_in_groups().0.module().expect("groups");
    // The three tables that the program reads, queries, sinks and the two pools; and where each row
    // sits, but not the first row of each row's group.
    assert_eq!((module.inputs.len(), grouped.inputs.len()), (7, 10));
    let q: Vec<f64> = numbers(ROWS * H * WIDTH, 16)
        .iter()
        .map(|x| x / 8.0)
        .collect();
    let sink = vec![0.5, -1.25];
    let pools = Pools::new();
    let out = pools.attended(&q, &sink, Reads::Right);
    for reads in [
        Reads::Wider,
        Reads::Narrower,
        Reads::FirstForgotten,
        Reads::ScalesExchanged,
    ] {
        let wrong = pools.attended(&q, &sink, reads);
        let most = (out.iter().zip(&wrong)).fold(0f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(most > 5.0 * LIMIT, "{reads:?}: {most}");
    }
    let [coded, turned] = pools.given();
    let mut inputs = vec![
        words(&TABLE),
        words(&LISTED),
        words(&STARTS),
        q,
        sink,
        coded,
        turned,
    ];
    case(
        "unit-kept-rows",
        &module,
        &inputs,
        std::slice::from_ref(&out),
        LIMIT,
    );
    inputs.extend([START.to_vec(), SINGLE.to_vec(), SEAT.to_vec()]);
    case("unit-kept-rows-grouped", &grouped, &inputs, &[out], LIMIT);
}

/// Each fact that the text of a step in groups rests on: without it the unit is refused, or, where
/// the tables are not known without it, each row reads for itself.
#[test]
fn a_step_in_groups_asks_for_the_whole_law() {
    let (whole, by, seats) = attend_in_groups();
    let own = by.facts().len();
    let known = seats.facts(&by).len();
    for left_out in 0..known {
        let mut h = whole.clone();
        h.event().int_pre.remove(own + left_out);
        match h.module() {
            Err(EmitError::View { why, .. }) => {
                assert!(
                    ["nothing says", "tables of groups", "single rows"]
                        .iter()
                        .any(|w| why.contains(w)),
                    "{left_out}: {why}"
                );
            }
            other => panic!("{left_out}: {other:?}"),
        }
    }
    // A group whose first row is said to be of another request's.
    let mut h = whole.clone();
    let other = By {
        starts: BufferIxWire(951),
        ..by
    };
    let last = h.event().int_pre.len() - 1;
    h.event().int_pre[last] = seats.facts(&other).pop().expect("a fact");
    let why = format!("{:?}", h.module().expect_err("a refusal"));
    assert!(why.contains("of one request"), "{why}");
}

/// Planted: the list of arrays lacks the table of each row's group's first row, as a server's list
/// may that forgets a line. The facts name it then somewhere in a block of the step's words. Each
/// row could read for itself, right and slowly; the text is refused.
#[test]
fn groups_without_one_of_their_tables_are_refused() {
    let (mut h, _, seats) = attend_in_groups();
    for fact in &mut h.event().int_pre {
        let AssertWire::AllHold {
            guards, conclusion, ..
        } = fact
        else {
            continue;
        };
        let words = guards.iter_mut().chain([conclusion]);
        for (_, w) in words.flat_map(|a| &mut a.words) {
            if w.buffer == seats.front {
                w.index.constant += 1_808;
            }
        }
    }
    let why = format!("{:?}", h.module().expect_err("a refusal"));
    assert!(why.contains("lacks a table of theirs"), "{why}");
}

/// Chips that share the work of a step whose stores are each chip's own.
pub(super) const CHIPS: usize = 8;
/// Chips that choose together, a row of the step for each, and how many entries a row takes at the
/// most.
const CHOOSING: usize = 4;
const TAKEN: usize = 5;

/// The entries of a step's closed blocks: how many a page, the pages of each request, how many are
/// closed at each row, and those that each row has taken, where it does not read all.
pub(super) struct Entries {
    each: usize,
    pages: usize,
    pub table: Vec<usize>,
    closed: [usize; ROWS],
    pub taken: Option<[Vec<usize>; ROWS]>,
    pub pools: Pools,
}

impl Entries {
    /// The entries of requests 0 and 1 on `listed` pages each; the third row of the table is no
    /// request of the step.
    pub(super) fn new(each: usize, listed: usize, closed: [usize; ROWS]) -> Self {
        let pages = 2 * listed + 1;
        // No two pages of a request in their order.
        let page = |r: usize, p: usize| (r + 2 * p + 1) % pages;
        let own = |r: usize| (0..listed).map(move |p| page(r, p));
        let table = (0..2).flat_map(own).chain(vec![0; listed]).collect();
        Entries {
            each,
            pages,
            table,
            closed,
            taken: None,
            pools: Pools::of(pages * each, 41),
        }
    }

    fn listed(&self) -> usize {
        self.table.len() / 3
    }

    /// The lines of the entries that row `t` reads.
    pub(super) fn read(&self, t: usize) -> Vec<usize> {
        let r = OWN[t].0;
        let line =
            |j: &usize| self.table[r * self.listed() + j / self.each] * self.each + j % self.each;
        match &self.taken {
            None => (0..self.closed[t]).map(|j| line(&j)).collect(),
            Some(taken) => taken[t].iter().map(line).collect(),
        }
    }

    /// The unit that reads them beside its window. `flat`: pools of one entry a page, without a
    /// dimension for the entries.
    fn attend(&self, grouped: bool, flat: bool) -> Hand {
        let (mut h, _) = self.beside_the_window(grouped, flat);
        if self.taken.is_some() {
            assert_eq!((self.listed(), self.each), (CHOOSING, 32));
            // Each chip has the scores of 32 entries and how many of them are there.
            let scores = |h: &mut Hand, chip: usize| {
                let b = h.array(F32, &[ROWS as u64, 33]);
                h.on_chip(b.0 as usize, chip);
                h.row(b, F32, 33)
            };
            let given = |h: &mut Hand| (0..CHOOSING).map(|chip| scores(h, chip)).collect();
            self.choose(&mut h, [CHOOSING, TAKEN, 32, 32], given);
        }
        h
    }

    /// The attention over the window and the entries, with the tables of these: the requests'
    /// pages, how many are closed at each row, and the requests' first rows.
    pub(super) fn beside_the_window(&self, grouped: bool, flat: bool) -> (Hand, [BufferIxWire; 3]) {
        let mut h = if grouped {
            attend_in_groups().0
        } else {
            attend().0
        };
        let n = |x: usize| x as u64;
        let shape = |wide: usize| match flat {
            true => vec![n(self.pages), n(wide)],
            false => vec![n(self.pages), n(self.each), n(wide)],
        };
        let coded = h.array(U8, &shape(POSITION));
        let turned = h.array(U16, &shape(TURNED));
        let table = h.array(I32, &[3, n(self.listed())]);
        let closed = h.array(I32, &[n(ROWS)]);
        let starts = BufferIxWire(2);
        for ((_, format), laid) in RUNS {
            let pool = if format == Bf16 { turned } else { coded };
            let port = self.run((pool, format), laid, [table, closed, starts]);
            let at = h.contract.inputs.len() as u64;
            h.contract.inputs.push(port);
            h.contract.body[0].args.push(OperandWire::Input(at));
        }
        h.ops[0].attributes[5] = 4;
        (h, [table, closed, starts])
    }

    /// The choice of all chips in front of the attention, which reads what it has taken. `of` are
    /// the choice's words and `lists` gives each chip's scores.
    pub(super) fn choose(
        &self,
        h: &mut Hand,
        of: [usize; 4],
        lists: impl FnOnce(&mut Hand) -> Vec<OperandWire>,
    ) {
        let n = |x: usize| x as u64;
        let mut attention = h.contract.body.remove(0);
        let lists = lists(h);
        let listed = self.listed();
        let choice = h.node("coral/choice-by-scores", &of.map(n), &lists, listed as i64);
        *h.kinds.last_mut().expect("the choice") = OpKindWire::Discrete;
        attention.args.push(choice);
        let attended = OperandWire::Body(n(h.contract.body.len()));
        h.contract.body.push(attention);
        h.contract.outputs[0].source = attended.clone();
        h.ops[0].id = "coral/attend-taken-blocks".into();
        h.ops[0].attributes[6] = n(listed);
        // Each chip has the result in an array of its own.
        h.on_chip(7, 0);
        for chip in 1..of[0] {
            let shape = h.arrays.arrays[7].array.shape.clone();
            let out = h.array(Bf16, &shape);
            h.on_chip(out.0 as usize, chip);
            h.store(out, Bf16, shape[1] as i64, attended.clone());
        }
    }

    /// The scores of each chip's part, by which each row takes what it has to, and behind them how
    /// many entries of the part are there.
    fn scores(&self) -> Vec<Vec<f64>> {
        let taken = self.taken.as_ref().expect("entries that are taken");
        let part = |chip: usize| {
            let row = |t: usize| {
                let there = self.closed[t].saturating_sub(32 * chip).min(32);
                let one = move |j: usize| match (j < there, taken[t].contains(&(32 * chip + j))) {
                    (false, _) => 0.0,
                    (true, true) => 2.0 + j as f64 / 64.0,
                    (true, false) => -1.0 - j as f64 / 64.0,
                };
                (0..32).map(one).chain([there as f64])
            };
            (0..ROWS).flat_map(row).collect()
        };
        (0..CHOOSING).map(part).collect()
    }

    /// The port of a run of numbers of the first `closed[t]` entries.
    fn run(
        &self,
        pool: (BufferIxWire, Element),
        laid: [usize; 3],
        tables: [BufferIxWire; 3],
    ) -> PortWire {
        entries_port((self.each, self.listed()), pool, laid, tables)
    }
}

/// The port of a run of numbers of the first `closed[t]` entries of each row's request, `each` on a
/// page and `listed` pages a request. The run is of `count` numbers from byte `first` of a position
/// of so many bytes.
pub(super) fn entries_port(
    (each, listed): (usize, usize),
    (pool, format): (BufferIxWire, Element),
    [position, first, count]: [usize; 3],
    [table, closed, starts]: [BufferIxWire; 3],
) -> PortWire {
    let (e, l) = (each as i64, listed as i64);
    let begun = vec![
        sum(0, &[(1, dim(0))], &[(-1, ofs(starts, 0, 3))]),
        sum(-1, &[(-1, dim(0))], &[(1, ofs(starts, 1, 3))]),
    ];
    let count_of = ofs(closed, 0, 0);
    let mut guards = begun.clone();
    guards.push(sum(-1, &[(-1, dim(1))], &[(1, count_of.clone())]));
    guards.extend(split(1, e, 4, 5));
    let bounds = vec![
        linear(0, &[(1, LIVE)]),
        linear(e * l, &[]),
        linear(count as i64, &[]),
        linear(0, &[(1, REQUESTS)]),
        linear(l, &[]),
        linear(e, &[]),
    ];
    let place = [(position as i64, dim(5)), (format.bytes() as i64, dim(2))];
    let page = word(table, WordKindWire::I32, 0, &[(l, dim(3)), (1, dim(4))]);
    let offset = sum(first as i64, &place, &[(position as i64 * e, page)]);
    let mut view = Hand::view(pool, format, bounds, guards, offset);
    if format == F8E4M3Fn {
        view.codec = PLAIN_CODES;
    }
    PortWire {
        view,
        members: sum(0, &[], &[(1, count_of)]),
        zero: vec![],
        mirror: None,
        pin: Some(PinWire {
            guards: begun,
            count: linear(0, &[(1, REQUESTS)]),
        }),
    }
}

/// The window and entries beside it, by every row for itself and in groups: all that are closed,
/// two a page and one a page, and those that the rows have taken out of pages of 32.
#[test]
fn a_row_attends_over_its_window_and_entries() {
    let mut taken = Entries::new(32, CHOOSING, [40, 41, 41, 3]);
    // Row 3 has fewer than are taken, and gets all.
    taken.taken = Some([
        vec![0, 5, 31, 32, 39],
        vec![40, 1, 7, 8, 30],
        vec![1, 33, 34, 0, 2],
        vec![0, 1, 2],
    ]);
    let cases = [
        ("closed", Entries::new(2, 3, [5, 6, 6, 1]), false),
        ("closed-flat", Entries::new(1, 6, [5, 6, 6, 1]), true),
        ("taken", taken, false),
    ];
    let q: Vec<f64> = numbers(ROWS * H * WIDTH, 16)
        .iter()
        .map(|x| x / 8.0)
        .collect();
    let sink = vec![0.5, -1.25];
    let pools = Pools::new();
    for (name, entries, flat) in cases {
        let rows = |t: usize| -> Vec<Vec<f64>> {
            let near = seen(t, Reads::Right);
            let near = near.iter().map(|l| pools.row(*l, Reads::Right));
            let far = entries.read(t);
            let far = far.iter().map(|l| entries.pools.row(*l, Reads::Right));
            near.chain(far).collect()
        };
        let out = attended(&q, &sink, rows);
        // The window alone, and each row with another one's entries.
        let near = pools.attended(&q, &sink, Reads::Right);
        let others = attended(&q, &sink, |t| {
            let near = seen(t, Reads::Right);
            let near = near.iter().map(|l| pools.row(*l, Reads::Right));
            let far = entries.read((t + 1) % ROWS);
            let far = far.iter().map(|l| entries.pools.row(*l, Reads::Right));
            near.chain(far).collect()
        });
        for (what, wrong) in [("no entries", near), ("another row's", others)] {
            let most = (out.iter().zip(&wrong)).fold(0f64, |m, (a, b)| m.max((a - b).abs()));
            assert!(most > 5.0 * LIMIT, "{name}, {what}: {most}");
        }
        let read: Vec<usize> = (0..ROWS).flat_map(|t| entries.read(t)).collect();
        for grouped in [false, true] {
            let chips = if entries.taken.is_some() { CHOOSING } else { 1 };
            let module = entries.attend(grouped, flat).on(chips as u64);
            let module = module.unwrap_or_else(|why| panic!("{name}, {grouped}: {why:?}"));
            let [coded, turned] = pools.given();
            // By the buffers, of which the eighth is the result.
            let mut all = vec![
                words(&TABLE),
                words(&LISTED),
                words(&STARTS),
                q.clone(),
                sink.clone(),
                coded,
                turned,
                out.clone(),
            ];
            if grouped {
                all.extend([START.to_vec(), SINGLE.to_vec(), SEAT.to_vec()]);
            }
            all.extend(entries.pools.but_for(&read));
            all.extend([words(&entries.table), words(&entries.closed)]);
            if entries.taken.is_some() {
                all.extend(entries.scores());
                all.extend(vec![out.clone(); CHOOSING - 1]);
            }
            let name = format!("unit-kept-{name}{}", if grouped { "-grouped" } else { "" });
            super::ranks::case(&name, &module, &all, LIMIT);
        }
    }
}

/// Taken entries whose choice is not in the unit: nothing says how many a row has, or that they are
/// of closed blocks.
#[test]
fn taken_entries_without_their_choice_are_refused() {
    let mut entries = Entries::new(32, CHOOSING, [40, 41, 41, 3]);
    entries.taken = Some([vec![0], vec![1], vec![2], vec![0]]);
    let mut h = entries.attend(false, false);
    assert!(h.on(CHOOSING as u64).is_ok());
    let words = h.array(U32, &[ROWS as u64, CHOOSING as u64]);
    let words = h.row(words, U32, CHOOSING as i64);
    *h.contract.body[1].args.last_mut().expect("the choice") = words;
    let why = format!("{:?}", h.on(CHOOSING as u64).expect_err("a refusal"));
    assert!(why.contains("no choice beside them"), "{why}");
}

/// Why a unit is refused that is written otherwise than the text reads it.
fn refused(change: impl FnOnce(&mut Hand, &By)) -> String {
    let (mut h, by) = attend();
    change(&mut h, &by);
    match h.module() {
        Err(EmitError::View { why, .. } | EmitError::Unit { why, .. }) => why.to_owned(),
        other => panic!("{other:?}"),
    }
}

#[test]
fn other_kept_rows_are_refused() {
    let own = |by: &By, at: usize| run(by, RUNS[at].0, RUNS[at].1);
    // The scales one byte on.
    let why = refused(|h, by| h.contract.inputs[3] = run(by, RUNS[1].0, [POSITION, 9, 2]));
    assert!(why.contains("lie otherwise"), "{why}");
    let why = refused(|h, by| h.contract.inputs[2] = run(by, RUNS[0].0, [POSITION, 8, 8]));
    assert!(why.contains("not inside a position"), "{why}");
    // Codes that are read as numbers of bf16, and one part by another request's words.
    let why = refused(|h, by| h.contract.inputs[4] = run(by, (CODED_POOL, Bf16), RUNS[2].1));
    assert!(why.contains("another format"), "{why}");
    let why = refused(|h, by| {
        let low = BufferIxWire(950);
        let other = By { low, ..*by };
        h.contract.inputs[4] = own(&other, 2);
        h.event().int_pre.extend(other.facts());
    });
    assert!(why.contains("the same tables"), "{why}");
    let why = refused(|h, _| h.ops[0].attributes[4] += 1);
    assert!(why.contains("window is another"), "{why}");
    let why = refused(|h, _| h.ops[0].attributes[5] = 4);
    assert!(why.contains("other words or operands"), "{why}");
    let why = refused(|h, _| h.contract.body[0].args.swap(2, 3));
    assert!(why.contains("other parts of a kept row"), "{why}");
    // The launch says nothing of what the window's text rests on.
    let why = refused(|h, _| h.event().int_pre.truncate(5));
    assert!(why.contains("nothing says"), "{why}");
}
