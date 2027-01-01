//! Attention through a window over a pool whose old pages have left, by the contract's view of it,
//! and the store into such a pool. The view and the facts are written here as
//! `attention::attend_slid` and `kept::slid_slots` of the kernel parts say them.
use super::super::view::{linear, sum, word};
use super::by_hand::{dim, plain, Hand, LIVE, PAGES, REQUESTS};
use super::rows::ONCE;
use super::stores::{keep, kept_step, split, Order};
use super::{bf16_bits, case, numbers, row};
use crate::ir::Element::{Bf16, I32, U16};
use crate::why::EmitError;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::program::ProgramResultWire;

/// Pages, positions a page, key heads, numbers a head, query heads, pages of a request's row, and
/// the window. A request's row has room for a window and a step.
pub(super) const P: usize = 4;
pub(super) const C: usize = 4;
pub(super) const G: usize = 2;
pub(super) const D: usize = 3;
pub(super) const H: usize = 4;
pub(super) const M: usize = 3;
pub(super) const W: usize = 5;
pub(super) const ROWS: usize = 4;
/// The number whose root divides the scores.
pub(super) const DIVISOR: u64 = 168;

/// The tables of a step. The last three are given to no program: no array and no pointer is theirs.
#[derive(Clone, Copy)]
pub(super) struct By {
    pub table: BufferIxWire,
    pub listed: BufferIxWire,
    pub starts: BufferIxWire,
    pub lens: BufferIxWire,
    pub first: BufferIxWire,
    pub low: BufferIxWire,
    /// How many positions a row sees.
    pub window: usize,
}

pub(super) fn ofs(table: BufferIxWire, more: i64, at: u64) -> WordWire {
    word(table, WordKindWire::I32, more, &[(1, dim(at))])
}

impl By {
    /// Tables of their own for the program, and the three that it does not get.
    pub(super) fn new(h: &mut Hand) -> Self {
        By {
            table: h.array(I32, &[3, M as u64]),
            listed: h.array(I32, &[2]),
            starts: h.array(I32, &[3]),
            lens: BufferIxWire(900),
            first: BufferIxWire(901),
            low: BufferIxWire(902),
            window: W,
        }
    }

    /// Row `t` is one of request `r`'s.
    pub(super) fn own(&self, t: u64, r: u64) -> Vec<AffineWire> {
        vec![
            sum(0, &[(1, dim(t))], &[(-1, ofs(self.starts, 0, r))]),
            sum(-1, &[(-1, dim(t))], &[(1, ofs(self.starts, 1, r))]),
        ]
    }

    /// `last(t, r) - low[t]`, times `sign`, and `more`.
    pub(super) fn behind(&self, sign: i64, more: i64, (t, r): (u64, u64)) -> AffineWire {
        let words = [
            (sign, ofs(self.lens, 0, r)),
            (-sign, ofs(self.starts, 1, r)),
            (-sign, ofs(self.low, 0, t)),
        ];
        sum(more, &[(sign, dim(t))], &words)
    }

    /// The port of half `half` of a pool of `heads` key heads.
    pub(super) fn port(
        &self,
        pool: BufferIxWire,
        heads: usize,
        half: i64,
        by_head: bool,
    ) -> PortWire {
        let (c, g, d, m) = (C as i64, heads as i64, D as i64, M as i64);
        let begun = self.own(0, 3);
        // `t`, `j`, the number, `r`, `p`, `i`.
        let mut guards = begun.clone();
        let mut room = self.behind(1, 0, (0, 3));
        room.linear.terms.push((-1, dim(1)));
        guards.push(room);
        for s in [1, -1] {
            let terms = [(s, dim(1)), (-s * c, dim(4)), (-s, dim(5))];
            let words = [(s, ofs(self.low, 0, 0)), (-s * c, ofs(self.first, 0, 3))];
            guards.push(sum(0, &terms, &words));
        }
        let listed = [(1, ofs(self.listed, 0, 3))];
        guards.push(sum(-1, &[(-c, dim(4)), (-1, dim(5))], &listed));
        let mut bounds = vec![
            linear(0, &[(1, LIVE)]),
            linear(self.window as i64, &[]),
            linear(g * d, &[]),
            linear(0, &[(1, REQUESTS)]),
            linear(m, &[]),
            linear(c, &[]),
        ];
        let position = 4 * g * d;
        let mut place = vec![(position, dim(5))];
        if by_head {
            bounds.extend([linear(g, &[]), linear(d, &[])]);
            guards.extend(split(2, d, 6, 7));
            place.extend([(2 * d, dim(6)), (2, dim(7))]);
        } else {
            place.push((2, dim(2)));
        }
        let entry = [(m, dim(3)), (1, dim(4))];
        let page = word(self.table, WordKindWire::I32, 0, &entry);
        let offset = sum(half * 2 * g * d, &place, &[(position * c, page)]);
        PortWire {
            view: Hand::view(pool, Bf16, bounds, guards, offset),
            members: self.behind(1, 1, (0, 3)),
            zero: vec![],
            mirror: None,
            pin: Some(PinWire {
                guards: begun,
                count: linear(0, &[(1, REQUESTS)]),
            }),
        }
    }

    /// What the launch asks of its tables, in the order in which the contract says it: of the
    /// requests that `first` is no less than 0 and that `listed` is what `lens` has behind the
    /// first pages, from below and from above; of the rows that none reads a page that has left,
    /// that it reads `W` positions at the most, and all of them where it does not begin at 0.
    pub(super) fn facts(&self) -> [AssertWire; 6] {
        let (c, w) = (C as i64, self.window as i64);
        let of_requests = |conclusion| AssertWire::AllHold {
            rank: 1,
            bounds: vec![linear(0, &[(1, REQUESTS)])],
            guards: vec![],
            conclusion,
        };
        let of_rows = |guards, conclusion| AssertWire::AllHold {
            rank: 2,
            bounds: vec![linear(0, &[(1, LIVE)]), linear(0, &[(1, REQUESTS)])],
            guards,
            conclusion,
        };
        let listed = |s: i64| {
            let words = [
                (s, ofs(self.listed, 0, 0)),
                (-s, ofs(self.lens, 0, 0)),
                (s * c, ofs(self.first, 0, 0)),
            ];
            of_requests(sum(0, &[], &words))
        };
        let low = ofs(self.low, 0, 0);
        let mut begins = self.own(0, 1);
        begins.push(sum(-1, &[], &[(1, low.clone())]));
        let on_a_page = [(1, low), (-c, ofs(self.first, 0, 1))];
        [
            of_requests(sum(0, &[], &[(1, ofs(self.first, 0, 0))])),
            listed(1),
            listed(-1),
            of_rows(self.own(0, 1), sum(0, &[], &on_a_page)),
            of_rows(self.own(0, 1), self.behind(-1, w - 1, (0, 1))),
            of_rows(begins, self.behind(1, 1 - w, (0, 1))),
        ]
    }
}

/// The attention over one pool of `heads` key heads, a row an item, by these tables.
fn attend_in(
    h: &mut Hand,
    (q, pool): (BufferIxWire, BufferIxWire),
    by: &By,
    by_head: bool,
) -> OperandWire {
    let mut args = vec![h.row(q, Bf16, (H * D) as i64)];
    for half in 0..2 {
        args.push(OperandWire::Input(h.contract.inputs.len() as u64));
        h.contract.inputs.push(by.port(pool, G, half, by_head));
    }
    let n = |x: usize| x as u64;
    let words = [1, n(H), n(G), n(D), 2, n(W), 0, 0, DIVISOR];
    h.node("coral/attention-scaled", &words, &args, (H * D) as i64)
}

/// The step of 4 rows and up to 2 requests, over buffers 3, the queries, and 4, the pool.
fn attend(by_head: bool) -> (Hand, By) {
    let mut h = Hand::new(ROWS as i64, 0);
    let by = By::new(&mut h);
    let n = |x: usize| x as u64;
    let q = h.array(Bf16, &[n(ROWS), n(H * D)]);
    let pool = h.array(U16, &[n(P), n(C), 2, n(G), n(D)]);
    let out = h.array(Bf16, &[n(ROWS), n(H * D)]);
    let made = attend_in(&mut h, (q, pool), &by, by_head);
    h.store(out, Bf16, (H * D) as i64, made);
    h.event().int_pre.extend(by.facts());
    (h, by)
}

/// Request 0 has 14 positions, of which rows 0 to 2 are the last, and its first page has left; so
/// row 0 begins at position 7, the last of its page 1. Request 1 has 3 positions, the last of them
/// row 3, and all of its pages. The third row of the table is no request of the step.
pub(super) const TABLE: [usize; 3 * M] = [3, 1, 2, 0, 3, 3, 1, 1, 1];
pub(super) const LISTED: [usize; 2] = [10, 3];
pub(super) const STARTS: [usize; 3] = [0, 3, 4];
/// Each row's request, how many of its pages have left, and its own position.
pub(super) const OWN: [(usize, usize, usize); ROWS] =
    [(0, 1, 11), (0, 1, 12), (0, 1, 13), (1, 0, 2)];

/// A reading of a window that may be wrong: how wide it is, whether the pages that have left count,
/// the divisor, and the key head of each query head.
#[derive(Clone, Copy)]
pub(super) struct Reading {
    window: usize,
    left_count: bool,
    divisor: u64,
    exchanged: bool,
}

pub(super) const RIGHT: Reading = Reading {
    window: W,
    left_count: true,
    divisor: DIVISOR,
    exchanged: false,
};

/// What each row gets, by the meaning: the values of its request's last positions, weighed by the
/// softmax of the scores.
pub(super) fn attended(q: &[f64], pool: &[f64], read: Reading) -> Vec<f64> {
    let mut out = vec![];
    for (t, (r, first, own)) in OWN.into_iter().enumerate() {
        for (h, q) in row(q, H * D, t).chunks(D).enumerate() {
            let g = h * G / H;
            let g = if read.exchanged { 1 - g } else { g };
            let at = |j: usize, half: usize| {
                let page = if read.left_count {
                    j / C - first
                } else {
                    j / C
                };
                let position = TABLE[r * M + page] * C + j % C;
                &pool[(position * 2 * G + half * G + g) * D..][..D]
            };
            let seen: Vec<usize> = ((own + 1).saturating_sub(read.window)..=own).collect();
            let root = (read.divisor as f64).sqrt();
            let score = |j: &usize| at(*j, 0).iter().zip(q).map(|(k, q)| k * q).sum::<f64>();
            let scores: Vec<f64> = seen.iter().map(|j| (score(j) / root).exp()).collect();
            let all: f64 = scores.iter().sum();
            for d in 0..D {
                let of = |(w, j): (&f64, &usize)| w * at(*j, 1)[d];
                out.push(scores.iter().zip(&seen).map(of).sum::<f64>() / all);
            }
        }
    }
    out
}

pub(super) fn eighths(n: usize, seed: usize) -> Vec<f64> {
    numbers(n, seed).iter().map(|v| v / 8.0).collect()
}

pub(super) fn words(x: &[usize]) -> Vec<f64> {
    x.iter().map(|v| *v as f64).collect()
}

/// How far a row may be off: its values are at most 9 / 8, its weights sum to 1 and are rounded to
/// bf16, and so is the result, which is compared with the larger of 1 and its size. What the first
/// rounding moved is rounded too, and all else is in f32: `ONCE` has room for that.
pub(super) const LIMIT: f64 = 9.0 / 8.0 / 256.0 + ONCE;

/// Whether some number of `wrong` is ten limits from its number of `right`.
pub(super) fn is_seen(name: &str, right: &[f64], wrong: &[f64]) {
    let off = right.iter().zip(wrong);
    let off = off.map(|(a, b)| (a - b).abs() / a.abs().max(1.0));
    let most = off.fold(0.0, f64::max);
    assert!(most > 10.0 * LIMIT, "{name}: {most}");
}

#[test]
fn a_row_attends_through_its_window() {
    let modules = [false, true].map(|by_head| attend(by_head).0.module().expect("an attention"));
    assert_eq!(
        modules[0].text(),
        modules[1].text(),
        "one program, written in two ways"
    );
    // The program is given what stands on the listed pages, and none of the other tables.
    assert_eq!(modules[0].inputs.len(), 5);
    let q = eighths(ROWS * H * D, 16);
    let pool = eighths(P * C * 2 * G * D, 17);
    let out = attended(&q, &pool, RIGHT);
    let faults = [
        (
            "wider",
            Reading {
                window: W + 1,
                ..RIGHT
            },
        ),
        (
            "narrower",
            Reading {
                window: W - 1,
                ..RIGHT
            },
        ),
        (
            "first left out",
            Reading {
                left_count: false,
                ..RIGHT
            },
        ),
        (
            "divisor",
            Reading {
                divisor: D as u64,
                ..RIGHT
            },
        ),
        (
            "heads",
            Reading {
                exchanged: true,
                ..RIGHT
            },
        ),
    ];
    for (name, read) in faults {
        is_seen(name, &out, &attended(&q, &pool, read));
    }
    let inputs = [
        words(&TABLE),
        words(&LISTED),
        words(&STARTS),
        q,
        bf16_bits(&pool),
    ];
    case("unit-window", &modules[0], &inputs, &[out], LIMIT);
}

/// Eight chips, each with queries and a pool of its own and all by the same tables: one text, in
/// which nothing goes from chip to chip.
#[test]
fn each_chip_attends_through_the_window_over_its_own_pool() {
    let chips = 8;
    let (h, _) = on_ranks(chips, |by, _| *by);
    let module = h.on(chips as u64).expect("one text");
    assert_eq!((module.inputs.len(), module.outputs.len()), (5, 1));
    let text = String::from_utf8(module.text()).expect("a text");
    for join in ["all_gather", "all_reduce", "all_to_all"] {
        assert!(!text.contains(join), "{join}");
    }
    let mut given = vec![words(&TABLE), words(&LISTED), words(&STARTS)];
    let mut left = vec![];
    for chip in 0..chips {
        let q = eighths(ROWS * H * D, 20 + chip);
        let pool = eighths(P * C * 2 * G * D, 40 + chip);
        left.push(attended(&q, &pool, RIGHT));
        given.extend([q, bf16_bits(&pool)]);
    }
    is_seen("another chip's", &left[0], &left[1]);
    given.extend(left);
    super::ranks::case("ranks-window", &module, &given, LIMIT);
}

/// The step of `chips` chips. Chip `c` goes by the tables `tables(common, c)`.
fn on_ranks(chips: usize, tables: impl Fn(&By, usize) -> By) -> (Hand, By) {
    let mut h = Hand::new(ROWS as i64, 0);
    let by = By::new(&mut h);
    let n = |x: usize| x as u64;
    let own = |h: &mut Hand, element, shape: &[u64], chip| {
        let b = h.array(element, shape);
        h.on_chip(b.0 as usize, chip);
        b
    };
    let mut made = vec![];
    for chip in 0..chips {
        let q = own(&mut h, Bf16, &[n(ROWS), n(H * D)], chip);
        let pool = own(&mut h, U16, &[n(P), n(C), 2, n(G), n(D)], chip);
        let its = tables(&by, chip);
        made.push(attend_in(&mut h, (q, pool), &its, false));
        for fact in its.facts() {
            if !h.event().int_pre.contains(&fact) {
                h.event().int_pre.push(fact);
            }
        }
    }
    for (chip, made) in made.into_iter().enumerate() {
        let out = own(&mut h, Bf16, &[n(ROWS), n(H * D)], chip);
        h.store(out, Bf16, (H * D) as i64, made);
    }
    (h, by)
}

/// A chip whose rows begin elsewhere than the others': the program is the same, since it is given
/// none of those tables, and what it means is not.
#[test]
fn a_chip_whose_window_begins_by_a_table_of_its_own_is_refused() {
    let another = |chip: usize| {
        let (h, _) = on_ranks(8, |by, c| By {
            low: BufferIxWire(if c == chip { 950 } else { by.low.0 }),
            ..*by
        });
        h.on(8)
    };
    assert!(another(99).is_ok());
    let why = format!("{:?}", another(3).expect_err("a refusal"));
    assert!(why.contains("do not all do the same"), "{why}");
}

/// Why the pool, buffer 4, is refused.
fn refused(change: impl FnOnce(&mut Hand, &By)) -> &'static str {
    let (mut h, by) = attend(false);
    change(&mut h, &by);
    match h.module() {
        Err(EmitError::View { buffer: 4, why, .. }) => why,
        other => panic!("{other:?}"),
    }
}

/// The guards of a row's keys and values, in the order of [`By::port`].
fn guards(h: &mut Hand, change: impl Fn(&mut Vec<AffineWire>)) {
    for port in &mut h.contract.inputs[1..] {
        change(&mut port.view.guards);
    }
}

#[test]
fn another_view_through_a_window_is_refused() {
    let no_view = |what: &str, change: &dyn Fn(&mut Hand, &By)| {
        let said = refused(change);
        assert!(said.contains("no view"), "{what}: {said}");
    };
    no_view("without the first page, from above", &|h, _| {
        guards(h, |g| g[3].words.truncate(1))
    });
    no_view("without the first page, from below", &|h, _| {
        guards(h, |g| g[4].words.truncate(1))
    });
    no_view("without the first page", &|h, _| {
        guards(h, |g| g[3..5].iter_mut().for_each(|g| g.words.truncate(1)))
    });
    no_view("another table's page from below", &|h, _| {
        guards(h, |g| g[4].words[1].1.buffer = BufferIxWire(903))
    });
    no_view("a page more has left", &|h, _| {
        guards(h, |g| g[3].linear.constant = C as i64)
    });
    no_view("a position later", &|h, _| {
        guards(h, |g| {
            g[3].linear.constant = 1;
            g[4].linear.constant = -1;
        })
    });
    no_view("a page that is not listed", &|h, _| {
        guards(h, |g| drop(g.remove(5)))
    });
    no_view("one position behind the listed ones", &|h, _| {
        guards(h, |g| g[5].linear.constant = 0)
    });
    no_view("a row's later positions", &|h, _| {
        guards(h, |g| drop(g.remove(2)))
    });
    for more in [0, 2] {
        no_view("a member more or fewer", &|h, _| {
            for port in &mut h.contract.inputs[1..] {
                port.members.linear.constant = more;
            }
        });
    }
    no_view("the first position of the next row", &|h, by| {
        for port in &mut h.contract.inputs[1..] {
            for g in port.view.guards.iter_mut().chain([&mut port.members]) {
                for (_, w) in g.words.iter_mut().filter(|w| w.1.buffer == by.low) {
                    w.index.constant = 1;
                }
            }
        }
    });
}

/// Without one of its facts the rows that the program lets a row see need not be those that the
/// contract gives it. Each is taken away, and each is moved by one on either side.
#[test]
fn a_window_of_which_the_launch_says_too_little_is_refused() {
    let (counts, left, more, whole) = (
        "behind a request's first pages",
        "no page that has left",
        "no more than its window",
        "a whole window",
    );
    for (at, why) in [counts, counts, counts, left, more, whole]
        .into_iter()
        .enumerate()
    {
        let said = refused(|h, by| h.event().int_pre.retain(|f| *f != by.facts()[at]));
        assert!(said.contains(why), "{at}: {said}");
        for by_one in [1, -1] {
            let said = refused(|h, by| {
                let own = &by.facts()[at];
                let mut all = h.event().int_pre.iter_mut();
                if let Some(AssertWire::AllHold { conclusion, .. }) = all.find(|f| *f == own) {
                    conclusion.linear.constant += by_one;
                }
            });
            assert!(said.contains(why), "{at}, {by_one}: {said}");
        }
    }
    // The last is asked of the rows that do not begin at 0 alone, and of those of a request: a
    // launch that says it of fewer says too little.
    let said = refused(|h, by| {
        let own = &by.facts()[5];
        let mut all = h.event().int_pre.iter_mut();
        if let Some(AssertWire::AllHold { guards, .. }) = all.find(|f| *f == own) {
            guards.push(plain(-1, &[(1, dim(0))]));
        }
    });
    assert!(said.contains(whole), "{said}");
}

/// The view, the facts and the operator each name the window. A view that is one wider or narrower
/// than the facts, and an operator with another window than the view, are refused; one whose words
/// name none is the same text, since a row is given those that it sees and no other.
#[test]
fn a_window_that_is_one_wider_or_narrower_is_refused() {
    for (window, why) in [(W + 1, "no more than its window"), (W - 1, "no more than")] {
        let said = refused(|h, _| {
            for port in &mut h.contract.inputs[1..] {
                port.view.bounds[1] = linear(window as i64, &[]);
            }
        });
        assert!(said.contains(why), "{window}: {said}");
    }
    let named = |mask: u64, window: usize| {
        let (mut h, _) = attend(false);
        (h.ops[0].attributes[4], h.ops[0].attributes[5]) = (mask, window as u64);
        h.module()
    };
    let right = named(2, W).expect("an attention").text();
    for mask in [0, 1] {
        assert_eq!(named(mask, 0).expect("an attention").text(), right);
    }
    for (mask, window) in [(2, W + 1), (2, W - 1), (2, 0), (1, W)] {
        let why = format!("{:?}", named(mask, window).expect_err("a refusal"));
        assert!(
            why.contains("whose window is another"),
            "{mask} {window}: {why}"
        );
    }
}

/// The words of the one operator under the name of the other, keys and values by two tables of
/// first positions, and rows of the program's own behind a window.
#[test]
fn an_attention_that_is_not_told_apart_is_refused() {
    let refused = |change: &dyn Fn(&mut Hand, &By)| {
        let (mut h, by) = attend(false);
        change(&mut h, &by);
        format!("{:?}", h.module().expect_err("a refusal"))
    };
    let why = refused(&|h, _| h.ops[0].id = "coral/attention".into());
    assert!(why.contains("other words than it has"), "{why}");
    let why = refused(&|h, _| h.ops[0].attributes.truncate(8));
    assert!(why.contains("other words than it has"), "{why}");
    let why = refused(&|h, by| {
        let low = BufferIxWire(950);
        let other = By { low, ..*by };
        h.contract.inputs[2] = other.port(BufferIxWire(4), G, 1, false);
        h.event().int_pre.extend(other.facts());
    });
    assert!(why.contains("keys and the values of one pool"), "{why}");
    // The whole step of a layer with a window: its form is not laid down yet.
    let why = refused(&|h, by| {
        h.contract.body.insert(0, h.contract.body[0].clone());
        h.contract.outputs[0].source = OperandWire::Body(1);
        for (init, a) in (1..).zip(&mut h.contract.body[1].args[1..]) {
            let count = by.behind(1, 1, (0, 3));
            *a = OperandWire::Extended {
                init,
                body: 0,
                count,
                own: OwnItemsWire::up_to_reader(),
            };
        }
    });
    assert!(why.contains("twice or not at all"), "{why}");
    let why = refused(&|h, by| {
        // The positions from before the step, by the word of the row's first one.
        for port in &mut h.contract.inputs[1..] {
            let first = (1, ofs(by.starts, 0, 3));
            port.members.words.push(first);
            port.members.linear = linear(0, &[]);
        }
    });
    assert!(why.contains("no view"), "{why}");
}

/// The facts of a store whose old pages have left, as `slid_slots` says them, but for that of the
/// rows past the live ones, which [`keep`] has. The tables are those of pages, all lengths, starts
/// and first pages.
pub(super) fn slid_slots(
    slots: BufferIxWire,
    [table, lens, starts, first]: [BufferIxWire; 4],
) -> Vec<AssertWire> {
    let (c, m) = (C as i64, M as i64);
    let slot = word(slots, WordKindWire::I64, 0, &[(1, dim(0))]);
    let there = sum(0, &[], &[(1, slot.clone())]);
    let before = |r: u64| {
        [
            (1, ofs(lens, 0, r)),
            (-1, ofs(starts, 1, r)),
            (1, ofs(starts, 0, r)),
        ]
    };
    let page = |r: u64, p: u64| {
        let at = [(m, dim(r)), (1, dim(p))];
        word(table, WordKindWire::I32, 0, &at)
    };
    let live = linear(0, &[(1, LIVE)]);
    let requests = linear(0, &[(1, REQUESTS)]);
    let own = FamilyWire {
        rank: 1,
        bounds: vec![live.clone()],
        guards: vec![there.clone()],
        value: there.clone(),
    };
    let old = [&before(0)[..], &[(-c, ofs(first, 0, 0))]].concat();
    let of_requests = |conclusion| AssertWire::AllHold {
        rank: 1,
        bounds: vec![requests.clone()],
        guards: vec![],
        conclusion,
    };
    let place = |s: i64| {
        let words = [
            (-s, ofs(lens, 0, 1)),
            (s, ofs(starts, 1, 1)),
            (s * c, ofs(first, 0, 1)),
        ];
        sum(0, &[(s * c, dim(2)), (s, dim(3)), (-s, dim(0))], &words)
    };
    let is = |s: i64| AssertWire::AllHold {
        rank: 4,
        bounds: vec![
            live.clone(),
            requests.clone(),
            linear(m, &[]),
            linear(c, &[]),
        ],
        guards: vec![
            sum(0, &[(1, dim(0))], &[(-1, ofs(starts, 0, 1))]),
            sum(-1, &[(-1, dim(0))], &[(1, ofs(starts, 1, 1))]),
            place(1),
            place(-1),
        ],
        conclusion: sum(
            0,
            &[(-s, dim(3))],
            &[(s, slot.clone()), (-s * c, page(1, 2))],
        ),
    };
    vec![
        AssertWire::AllHold {
            rank: 1,
            bounds: vec![live.clone()],
            guards: vec![there.clone()],
            conclusion: sum(-1, &[(c, PAGES)], &[(-1, slot.clone())]),
        },
        AssertWire::Distinct {
            rank: 1,
            bounds: vec![live.clone()],
            guards: vec![there.clone()],
            value: there.clone(),
        },
        of_requests(sum(0, &[], &[(1, ofs(first, 0, 0))])),
        of_requests(sum(0, &[], &old)),
        AssertWire::Apart {
            left: own,
            right: FamilyWire {
                rank: 3,
                bounds: vec![requests.clone(), linear(m, &[]), linear(c, &[])],
                guards: vec![sum(-1, &[(-c, dim(1)), (-1, dim(2))], &old)],
                value: sum(0, &[(1, dim(2))], &[(c, page(0, 1))]),
            },
        },
        is(1),
        is(-1),
    ]
}

/// **A store does not know which pages have left**: it goes by its slots alone, so its view and its
/// text are those of a pool that keeps every page. What the launch says of the slots names tables
/// that no program is given, and a row past the live ones is still said to store nothing.
#[test]
fn a_store_into_a_pool_whose_old_pages_have_left_is_the_same_text() {
    let slots = BufferIxWire(3);
    let slid = || {
        let mut h = keep(Order::Runs);
        let tables = [910, 911, 912, 913].map(BufferIxWire);
        h.event().int_pre.extend(slid_slots(slots, tables));
        h
    };
    let module = slid().module().expect("a store");
    assert_eq!(
        module.text(),
        keep(Order::Runs).module().expect("a store").text()
    );
    assert_eq!(module.gives[0].into, ProgramResultWire::InPlace(2));
    let (inputs, new) = kept_step();
    case("unit-keep-slid", &module, &inputs, &[new], 0.0);
    // Its own facts alone do not say it: the one of the rows past the live ones is needed.
    let mut h = slid();
    h.event().int_pre.remove(0);
    let why = format!("{:?}", h.module().expect_err("a refusal"));
    assert!(why.contains("past the live ones stores nothing"), "{why}");
}
