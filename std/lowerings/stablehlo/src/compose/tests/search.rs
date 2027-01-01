//! The search of an index from its nodes: each chip scores its part of each text's entries, and one
//! choice is made of all, against a plain sort of all entries of a text.
use super::by_hand::Hand;
use super::kept_read::entries_port;
use super::ranks::case;
use super::window::{words, OWN, ROWS, STARTS};
use crate::cases::{builder, finish, given, write_case, OnChips};
use crate::ir::Element::{self, Bf16, F8E4M3Fn, F32, I32, U32, U8};
use crate::ir::{BinaryOperation, Val};
use crate::why::EmitError;
use coral_plan_schema::data::{OpKindWire, OperandWire};
use coral_plan_schema::ids::BufferIxWire;

const CHIPS: usize = 2;
const HEADS: usize = 2;
const WIDTH: usize = 4;
pub(super) const RUN: usize = 32;
/// Pages of a request's list, and the entries of a text that one chip has at the most.
pub(super) const LISTED: usize = 4;
const PLACES: usize = LISTED / CHIPS * RUN;
const PAGES: usize = 2 * LISTED + 1;
const TAKEN: usize = 20;

/// How many entries are closed at each row: more than are taken, fewer, none, and all.
fn closed() -> [usize; ROWS] {
    let mut all = [LISTED * RUN; ROWS];
    all[0] = 70;
    all[1] = 3;
    all[2] = 0;
    all
}

/// Whole numbers from 0 to `below`, which hang on their place.
fn drawn(n: usize, below: u64, seed: u64) -> Vec<u64> {
    let mut state = seed;
    let next = |_| {
        state = (state.wrapping_mul(6_364_136_223_846_793_005)).wrapping_add(1_442_695_040_888_963);
        (state >> 33) % below
    };
    (0..n).map(next).collect()
}

/// What the unit is given.
pub(super) struct Given {
    /// How many entries are closed at each row.
    pub closed: [usize; ROWS],
    /// `[PAGES, RUN, WIDTH]`: bytes of FP8, and the numbers that they are.
    codes: Vec<u64>,
    /// `[PAGES, RUN]`.
    scales: Vec<f64>,
    /// `[3, LISTED]`: the third is no request of the step.
    pub table: Vec<usize>,
    query: Vec<f64>,
    weights: Vec<f64>,
}

impl Given {
    pub(super) fn new(closed: [usize; ROWS]) -> Self {
        // Of a size from 1/8 to 1.75, either sign.
        let codes = drawn(PAGES * RUN * WIDTH, 32, 3);
        let codes = codes.iter().map(|c| (c / 16) << 7 | (32 + (c % 16) * 2));
        let page = |r: usize, p: usize| (r + 2 * p + 1) % PAGES;
        let table = (0..2).flat_map(|r| (0..LISTED).map(move |p| page(r, p)));
        let eighths = |n: usize, seed: u64| -> Vec<f64> {
            let all = drawn(n, 33, seed);
            all.iter().map(|x| (*x as f64 - 16.0) / 8.0).collect()
        };
        // Of the row that reads a whole text both heads count for what they find: with weights
        // below 0 alone every score would be 0 or less, and the lower part's first places the best.
        let mut weights = eighths(ROWS * HEADS, 11);
        weights[(ROWS - 1) * HEADS..].copy_from_slice(&[1.5, 0.75]);
        Given {
            closed,
            codes: codes.collect(),
            scales: (drawn(PAGES * RUN, 4, 5).iter())
                .map(|e| 2f64.powi(*e as i32 - 2))
                .collect(),
            table: table.chain(vec![0; LISTED]).collect(),
            query: eighths(ROWS * HEADS * WIDTH, 7),
            weights,
        }
    }

    /// The score of entry `e` of the text of row `t`.
    fn score(&self, t: usize, e: usize) -> f64 {
        let line = self.table[OWN[t].0 * LISTED + e / RUN] * RUN + e % RUN;
        let number = |el: usize| {
            let c = self.codes[line * WIDTH + el];
            let (sign, power, digits) = (c >> 7, (c >> 3) & 15, c & 7);
            let size = (8.0 + digits as f64) * 2f64.powi(power as i32 - 10);
            self.scales[line] * if sign == 1 { -size } else { size }
        };
        let head = |h: usize| {
            let at = (t * HEADS + h) * WIDTH;
            let dot: f64 = (0..WIDTH).map(|el| self.query[at + el] * number(el)).sum();
            dot.max(0.0) * self.weights[t * HEADS + h]
        };
        (0..HEADS).map(head).sum()
    }

    /// Which entries row `t` takes: the best, of equal ones the lower part's and in a part the
    /// lower place's.
    pub(super) fn best(&self, t: usize) -> Vec<usize> {
        let mut all: Vec<usize> = (0..self.closed[t]).collect();
        let part = |e: &usize| (e / RUN % CHIPS, *e);
        all.sort_by(|a, b| {
            let by_score = self.score(t, *b).partial_cmp(&self.score(t, *a));
            by_score.expect("numbers").then(part(a).cmp(&part(b)))
        });
        all.truncate(TAKEN);
        all
    }

    /// The same of all rows, 32 entries in a word.
    fn taken(&self) -> Vec<f64> {
        let row = |t: usize| {
            let mut words = vec![0.0; LISTED];
            for e in self.best(t) {
                words[e / RUN] += 2f64.powi((e % RUN) as i32);
            }
            words
        };
        (0..ROWS).flat_map(row).collect()
    }

    /// Each chip's own copy of what it searches, in the order of [`scores`]'s buffers.
    pub(super) fn of_the_chips(&self, scales_lie_in: Element) -> Vec<Vec<f64>> {
        let lies = |s: &f64| match scales_lie_in {
            U32 => f64::from((*s as f32).to_bits()),
            _ => *s,
        };
        let scales: Vec<f64> = self.scales.iter().map(lies).collect();
        let whole = |x: &[u64]| -> Vec<f64> { x.iter().map(|n| *n as f64).collect() };
        let mut all = vec![];
        for _ in 0..CHIPS {
            all.extend([self.query.clone(), self.weights.clone()]);
            all.extend([whole(&self.codes), scales.clone()]);
        }
        all
    }

    /// The arrays in the order of [`search`]'s buffers.
    fn arrays(&self, scales_lie_in: Element) -> Vec<Vec<f64>> {
        let mut all = vec![words(&self.table), words(&self.closed), words(&STARTS)];
        all.extend(self.of_the_chips(scales_lie_in));
        all.extend(vec![self.taken(); CHIPS]);
        all
    }
}

/// Each chip's scores by its own copy of everything, `tables` being the requests' pages, how many
/// entries are closed at each row and the requests' first rows. The scales are numbers of f32, in
/// an array of these or of their bits. How many entries a part has stands behind its scores, by a
/// node of its own and a join of the two. `planted` changes a chip's ports in front of its scores.
pub(super) fn scores(
    h: &mut Hand,
    tables: [BufferIxWire; 3],
    scales_lie_in: Element,
    planted: impl Fn(usize, &mut [BufferIxWire; 3], &mut Vec<u64>),
) -> Vec<OperandWire> {
    let n = |x: usize| x as u64;
    let (mut lists, mut scales_of) = (vec![], vec![]);
    for chip in 0..CHIPS {
        let own = |h: &mut Hand, element, shape: &[u64]| {
            let b = h.array(element, shape);
            h.on_chip(b.0 as usize, chip);
            b
        };
        let query = own(h, Bf16, &[n(ROWS), n(HEADS * WIDTH)]);
        let weights = own(h, Bf16, &[n(ROWS), n(HEADS)]);
        let codes = own(h, U8, &[n(PAGES), n(RUN), n(WIDTH)]);
        let scales = own(h, scales_lie_in, &[n(PAGES), n(RUN)]);
        let mut tables = tables;
        let mut of = [HEADS, WIDTH, 4, WIDTH, RUN, CHIPS, chip, PLACES]
            .map(n)
            .to_vec();
        planted(chip, &mut tables, &mut of);
        let mut args = vec![
            h.row(query, Bf16, (HEADS * WIDTH) as i64),
            h.row(weights, Bf16, HEADS as i64),
        ];
        for (pool, laid) in [
            ((codes, F8E4M3Fn), [WIDTH, 0, WIDTH]),
            ((scales, F32), [4, 0, 1]),
        ] {
            let port = entries_port((RUN, LISTED), pool, laid, tables);
            args.push(OperandWire::Input(h.contract.inputs.len() as u64));
            h.contract.inputs.push(port);
        }
        lists.push(h.node("coral/block-scores", &of, &args, PLACES as i64));
        scales_of.extend(args.pop());
    }
    for (chip, (list, scales)) in lists.iter_mut().zip(scales_of).enumerate() {
        let of = [RUN, CHIPS, chip, PLACES].map(n);
        let many = h.node(COUNT, &of, &[scales], 1);
        let both = [list.clone(), many];
        *list = h.node("coral/concat", &[1, n(PLACES), 1], &both, PLACES as i64 + 1);
    }
    lists
}

/// The operator that counts the entries of a part.
const COUNT: &str = "coral/entries-of-part";

/// The words of the choice behind them.
pub(super) const CHOICE: [usize; 4] = [CHIPS, TAKEN, RUN, PLACES];

/// The scores and the choice, which every chip stores.
fn search(
    scales_lie_in: Element,
    planted: impl Fn(usize, &mut [BufferIxWire; 3], &mut Vec<u64>),
) -> Result<crate::ir::Module, EmitError> {
    searched(scales_lie_in, planted).on(CHIPS as u64)
}

/// The unit of it.
fn searched(
    scales_lie_in: Element,
    planted: impl Fn(usize, &mut [BufferIxWire; 3], &mut Vec<u64>),
) -> Hand {
    let mut h = Hand::new(ROWS as i64, 0);
    let n = |x: usize| x as u64;
    let table = h.array(I32, &[3, n(LISTED)]);
    let ends = h.array(I32, &[n(ROWS)]);
    let starts = h.array(I32, &[n(STARTS.len())]);
    let lists = scores(&mut h, [table, ends, starts], scales_lie_in, planted);
    let of = CHOICE.map(n);
    let truths = h.node("coral/choice-by-scores", &of, &lists, LISTED as i64);
    *h.kinds.last_mut().expect("the choice") = OpKindWire::Discrete;
    for chip in 0..CHIPS {
        let b = h.array(U32, &[n(ROWS), n(LISTED)]);
        h.on_chip(b.0 as usize, chip);
        h.store(b, U32, LISTED as i64, truths.clone());
    }
    h
}

/// Planted: a count of something other than the entries that its scores are of.
#[test]
fn a_count_that_is_not_of_its_scores_is_refused() {
    let why = |change: &dyn Fn(&mut Hand)| {
        let mut h = searched(F32, |_, _, _| ());
        change(&mut h);
        format!("{:?}", h.on(CHIPS as u64).expect_err("a refusal"))
    };
    // The nodes: the scores of both chips, then a count and its join for each, then the choice.
    let of_the_counts = |h: &mut Hand, change: &dyn Fn(usize, &mut Vec<u64>)| {
        let counts = h.ops.iter_mut().filter(|o| o.id == COUNT);
        for (chip, op) in counts.enumerate() {
            change(chip, &mut op.attributes);
        }
    };
    let another = "do not all do the same";
    // The other part, by chip 1 alone and by both.
    assert!(why(&|h| of_the_counts(h, &|_, of| of[2] = 0)).contains(another));
    assert!(why(&|h| of_the_counts(h, &|chip, of| of[2] = 1 - chip as u64)).contains(another));
    // Pages of other runs, another number of parts or of places.
    let without = "without the scores of that part";
    for word in [0, 1, 3] {
        let said = why(&|h| of_the_counts(h, &|_, of| of[word] += 1));
        assert!(said.contains(without), "{word}: {said}");
    }
    // By the codes, of which nobody has counted the entries.
    let said = why(&|h| {
        for chip in 0..CHIPS {
            let codes = h.contract.body[chip].args[2].clone();
            h.contract.body[CHIPS + 2 * chip].args = vec![codes];
        }
    });
    assert!(said.contains(without), "{said}");
    // The choice over the nodes from this one on, one a chip.
    let lists_at = |first: usize| -> Vec<OperandWire> {
        let node = |chip: usize| OperandWire::Body((first + chip) as u64);
        (0..CHIPS).map(node).collect()
    };
    // Each chip's scores beside the count of the other's.
    let said = why(&|h| {
        // Both counts stand before both joins.
        h.contract.body.swap(CHIPS + 1, CHIPS + 2);
        for chip in 0..CHIPS {
            let other = if chip == 0 { CHIPS + 1 } else { CHIPS };
            h.contract.body[CHIPS + 2 + chip].args[1] = OperandWire::Body(other as u64);
        }
        let last = h.contract.body.len() - 1;
        h.contract.body[last].args = lists_at(CHIPS + 2);
    });
    assert!(said.contains("the values of several chips"), "{said}");
    // The scores alone, without a count behind them.
    let said = why(&|h| {
        let last = h.contract.body.len() - 1;
        h.contract.body[last].args = lists_at(0);
    });
    assert!(said.contains("one number more"), "{said}");
}

/// **The whole search from a contract's nodes**: every chip has the entries that the best of all
/// chips' scores name. And the numbers tell a wrong text: another row's entries, or a part left
/// out, would take others.
#[test]
fn each_chip_scores_its_part_and_all_choose() {
    let given = Given::new(closed());
    let taken = given.taken();
    let of_others = |t: usize| taken[t * LISTED..(t + 1) * LISTED].to_vec();
    assert_ne!(of_others(0), of_others(ROWS - 1));
    // Entries of both parts are among those of a full text.
    let last = of_others(ROWS - 1);
    assert!((0..CHIPS).all(|chip| last[chip] + last[chip + CHIPS] > 0.0));
    for (name, lie_in) in [("nodes", F32), ("nodes-by-bits", U32)] {
        let module = search(lie_in, |_, _, _| ()).expect("one text");
        let name = format!("search-from-its-{name}");
        case(&name, &module, &given.arrays(lie_in), 0.0);
    }
}

/// What is changed for a chip: its tables of entries and its words.
type Planted = dyn Fn(usize, &mut [BufferIxWire; 3], &mut Vec<u64>);

#[test]
fn a_search_that_its_text_does_not_say_is_refused() {
    let why = |planted: &Planted| format!("{:?}", search(F32, planted).expect_err("a refusal"));
    let another = "do not all do the same";
    // The parts exchanged, and one chip's queries of another shape.
    assert!(why(&|chip, _, of| of[6] = 1 - chip as u64).contains(another));
    assert!(why(&|chip, _, of| of[0] += chip as u64).contains(another));
    // Fewer places than the lists have, for both chips.
    assert!(why(&|_, _, of| of[7] = 32).contains("another length"));
    // Runs of other pages than the index has.
    assert!(why(&|_, _, of| of[4] = 16).contains("lie otherwise"));
}

/// Eight rows of one request, at positions 4 to 11: one block of 4 was closed before the step, and
/// the rows of positions 7 and 11 close two more.
const FIRST: usize = 4;
const STEP: usize = 8;

/// The entries that each row may read, 32 in a word, **by its position alone**: entry `e` is made
/// of positions `4 e` to `4 e + 3`, and a row reads those whose last position is its own or before
/// it.
fn may_read(more: usize) -> Vec<f64> {
    let of_row = |t: usize| {
        let position = FIRST + t;
        let all = (0..LISTED * RUN).filter(|e| 4 * e + 3 <= position + 4 * more);
        let mut words = vec![0.0; LISTED];
        for e in all {
            words[e / RUN] += 2f64.powi((e % RUN) as i32);
        }
        words
    };
    (0..STEP).flat_map(of_row).collect()
}

/// How many entries are closed at each of these rows by the host's table, `more` too many.
fn closed_in_step(more: usize) -> Vec<f64> {
    (0..STEP)
        .map(|t| ((FIRST + t + 1) / 4 + more) as f64)
        .collect()
}

/// The case of the step's search with this table, and the words that it has to give. With `less`
/// the text takes so many from each chip's count of its part, a fault planted in the text.
fn case_of_step(name: &str, ends: Vec<f64>, less: Option<OnChips>, wanted: Vec<f64>) {
    use crate::emit::lists::{choice_by_scores, entries_of_part};
    use crate::emit::search::{scored, SearchAsked, SearchIndex};
    let drawn = Given::new(closed());
    let whole = |x: &[u64]| -> Vec<f64> { x.iter().map(|n| *n as f64).collect() };
    let [n, r, h, w] = [PAGES, STEP, HEADS, WIDTH].map(|x| x as u64);
    let query = drawn.query.repeat(STEP)[..STEP * HEADS * WIDTH].to_vec();
    let weights = drawn.weights.repeat(STEP)[..STEP * HEADS].to_vec();
    let mut arrays = vec![
        given(U8, &[n, RUN as u64, w], whole(&drawn.codes)),
        given(F32, &[n, RUN as u64], drawn.scales.clone()),
        given(I32, &[1, LISTED as u64], words(&drawn.table[..LISTED])),
        given(Bf16, &[r, h, w], query),
        given(F32, &[r, h], weights),
        given(I32, &[r], vec![0.0; STEP]),
        given(I32, &[r], ends),
    ];
    let taken_off = Val(arrays.len() as u32);
    arrays.extend(less.as_ref().map(|_| given(F32, &[r, 1], [])));
    let mut b = builder(CHIPS as u64, &arrays);
    let index = SearchIndex {
        codes: Val(0),
        scales: Val(1),
        lists: Val(2),
        parts: CHIPS as u64,
    };
    let asked = SearchAsked {
        query: Val(3),
        weights: Val(4),
        text: Val(5),
        closed: Val(6),
    };
    let part = scored(&mut b, index, asked, r).expect("the scores");
    let mut many = entries_of_part(&mut b, part.seen).expect("the count");
    if less.is_some() {
        let fewer = b.binary(BinaryOperation::Subtract, many, taken_off);
        many = fewer.expect("the fault");
    }
    let list = b.concatenate(&[part.score, many], 1);
    let of = [CHIPS, TAKEN, RUN, PLACES].map(|x| x as u64);
    let truths = choice_by_scores(&mut b, &of, r, list.expect("the list")).expect("the choice");
    let module = finish(b, vec![truths]);
    let on_all = |x: Vec<f64>| vec![x; CHIPS];
    arrays.truncate(taken_off.0 as usize);
    let mut inputs: Vec<_> = arrays.into_iter().map(|g| on_all(g.numbers)).collect();
    inputs.extend(less);
    let name = format!("search-rows-of-a-step-{name}");
    write_case(&name, &module, &inputs, &[on_all(wanted)], 0.0);
}

/// **What bounds the entries of a row is the search's own table of closed blocks, and nothing else
/// has to**: fewer are closed here than a row takes, so each row takes just those that it may read,
/// and the attention behind it opens those alone. A row does not see a block that a later row of
/// the same step closes. Planted: one block too many in the table, and every row takes an entry
/// whose block is not closed for it.
#[test]
fn a_row_takes_no_entry_that_is_not_closed_for_it() {
    case_of_step("closed", closed_in_step(0), None, may_read(0));
    case_of_step("closed-one-too-many", closed_in_step(1), None, may_read(1));
    // 1, 1, 1, 2, 2, 2, 2 and 3 entries; with one too many every row has another word.
    let (right, planted) = (may_read(0), may_read(1));
    let first = |all: &[f64]| -> Vec<f64> { all.iter().step_by(LISTED).copied().collect() };
    assert_eq!(first(&right), [1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0, 7.0]);
    assert!(first(&right)
        .iter()
        .zip(first(&planted))
        .all(|(x, y)| *x != y));
}

/// **Planted in the text: a part that says too little of how many entries it has.** One less for
/// one row, and that row leaves out the entry that it may read last, and no other row changes; 0
/// for every part, and no row takes any. The scores are right in both.
#[test]
fn a_count_that_is_too_low_leaves_entries_out() {
    const ROW: usize = 3;
    // All entries of these rows lie on a text's first page, which is part 0's.
    let all = closed_in_step(0);
    assert!(all.iter().all(|n| *n < RUN as f64));
    let right = may_read(0);
    let mut one_less = vec![0.0; STEP];
    one_less[ROW] = 1.0;
    let mut without = right.clone();
    without[ROW * LISTED] = 1.0;
    assert_eq!(right[ROW * LISTED], 3.0);
    for (name, less, wanted) in [
        ("counted-one-less", one_less, without),
        ("counted-none", all.clone(), vec![0.0; STEP * LISTED]),
    ] {
        let of_the_chips = vec![less, vec![0.0; STEP]];
        case_of_step(name, all.clone(), Some(of_the_chips), wanted);
    }
}
