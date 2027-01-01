//! An attention through a window in the unit that makes the rows it attends to: the keys and values
//! of a step go into a pool whose old pages have left, and its queries attend over what stands on
//! the listed pages and these rows.
use super::super::view::{linear, sum, word};
use super::by_hand::{dim, Hand, LIVE, REQUESTS};
use super::ranks::case_left;
use super::stores::{store_pairs, Order};
use super::window::*;
use super::{bf16_bits, case, row};
use crate::calls::{CallRole, Generation, PinnedCall};
use crate::ir::Element::{Bf16, I32, I64, U16};
use crate::ir::{Module, Type};
use crate::why::EmitError;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;

/// Numbers of a key row.
const KV: usize = G * D;
/// The buffer of the slots of [`step`], and that of its first pool.
const SLOTS: BufferIxWire = BufferIxWire(3);
const POOL: BufferIxWire = BufferIxWire(7);

/// The port over the positions of a row's window from before the step:
/// `lens[r] - starts[r + 1] + starts[r] - low[t]` of them.
fn old(by: &By, pool: BufferIxWire, half: i64) -> PortWire {
    let mut old = by.port(pool, G, half, false);
    let mut members = by.behind(1, 0, (0, 3));
    members.linear = linear(0, &[]);
    members.words.push((1, ofs(by.starts, 0, 3)));
    let mut there = members.clone();
    there.linear = linear(-1, &[(-1, dim(1))]);
    old.view.guards[2] = there;
    old.members = members;
    old
}

/// That the pages from a request's first listed one on fit its row of the table.
fn fits(by: &By) -> AssertWire {
    let words = [(-1, ofs(by.lens, 0, 0)), (C as i64, ofs(by.first, 0, 0))];
    AssertWire::AllHold {
        rank: 1,
        bounds: vec![linear(0, &[(1, REQUESTS)])],
        guards: vec![],
        conclusion: sum((C * M) as i64, &[], &words),
    }
}

/// What the store says of its slots, by these tables.
fn of_slots(by: &By) -> Vec<AssertWire> {
    slid_slots(SLOTS, [by.table, by.lens, by.starts, by.first])
}

/// The nodes and the ports of one chip: twice each key row and each value row are stored, and the
/// queries attend over them too. Its buffers are the queries, the keys, the values, the pool and
/// the result.
fn add_step(h: &mut Hand, by: &By) {
    let n = |x: usize| x as u64;
    let q = h.array(Bf16, &[n(ROWS), n(H * D)]);
    let k = h.array(U16, &[n(ROWS), n(KV)]);
    let v = h.array(U16, &[n(ROWS), n(KV)]);
    let pool = h.array(U16, &[n(P), n(C), 2, n(G), n(D)]);
    let out = h.array(Bf16, &[n(ROWS), n(H * D)]);
    let query = h.row(q, Bf16, (H * D) as i64);
    let twice = [k, v].map(|x| {
        let x = h.row(x, Bf16, KV as i64);
        h.node("coral/add", &[n(KV), 2, 0], &[x.clone(), x], KV as i64)
    });
    let mut args = vec![query];
    for (half, made) in (0..).zip(&twice) {
        let OperandWire::Body(body) = made else {
            panic!("a node")
        };
        h.contract.inputs.push(old(by, pool, half));
        args.push(OperandWire::Extended {
            init: h.contract.inputs.len() as u64 - 1,
            body: *body,
            count: by.behind(1, 1, (0, 3)),
            own: OwnItemsWire::up_to_reader(),
        });
    }
    let words = [1, n(H), n(G), n(D), 2, n(by.window), 0, 0, DIVISOR];
    let made = h.node("coral/attention-scaled", &words, &args, (H * D) as i64);
    h.store(out, Bf16, (H * D) as i64, made);
    store_pairs(h, pool, SLOTS, twice, Order::Runs);
}

/// The step over `chips` chips, each with rows and a pool of its own; on one they are nobody's own.
/// Chip `c` goes by the tables `tables(common, c)`.
fn step_by(chips: usize, tables: impl Fn(By, usize) -> By) -> (Hand, By) {
    let mut h = Hand::new(ROWS as i64, 0);
    let by = By::new(&mut h);
    assert_eq!(h.array(I64, &[ROWS as u64]), SLOTS);
    for chip in 0..chips {
        let first = h.arrays.arrays.len();
        let its = tables(by, chip);
        add_step(&mut h, &its);
        if chips > 1 {
            (first..h.arrays.arrays.len()).for_each(|at| h.on_chip(at, chip));
        }
        for fact in its.facts().into_iter().chain(of_slots(&its)) {
            if !h.event().int_pre.contains(&fact) {
                h.event().int_pre.push(fact);
            }
        }
    }
    h.event().int_pre.push(fits(&by));
    (h, by)
}

fn step(chips: usize) -> (Hand, By) {
    step_by(chips, |by, _| by)
}

/// A pool place of request `r`'s position `j`, of whose pages the first `first` have left.
fn place(r: usize, first: usize, j: usize) -> usize {
    TABLE[r * M + j / C - first] * C + j % C
}

/// What one chip is given, and what it leaves: its result and its pool. Every place of the pool
/// that no row sees from before the step is a NaN: the places of the step's own rows, of the
/// positions before each window, and of nobody.
fn numbers_of(seed: usize) -> ([Vec<f64>; 4], [Vec<f64>; 2]) {
    let q = eighths(ROWS * H * D, seed);
    let (k, v) = (eighths(ROWS * KV, seed + 5), eighths(ROWS * KV, seed + 6));
    let a_place = 2 * KV;
    let slots = OWN.map(|(r, first, own)| place(r, first, own));
    // Request 0 had 11 positions, and its first row begins at 7; request 1 had 2.
    let had: Vec<usize> = (7..11)
        .map(|j| place(0, 1, j))
        .chain((0..2).map(|j| place(1, 0, j)))
        .collect();
    let mut before = eighths(P * C * a_place, seed + 1);
    for (i, x) in before.iter_mut().enumerate() {
        if !had.contains(&(i / a_place)) {
            *x = f64::NAN;
        }
    }
    let mut after = before.clone();
    for (t, slot) in slots.into_iter().enumerate() {
        for e in 0..KV {
            after[slot * a_place + e] = row(&k, KV, t)[e] * 2.0;
            after[slot * a_place + KV + e] = row(&v, KV, t)[e] * 2.0;
        }
    }
    let out = attended(&q, &after, RIGHT);
    assert!(out.iter().all(|x| x.is_finite()));
    let given = [q, bf16_bits(&k), bf16_bits(&v), bf16_bits(&before)];
    (given, [out, bf16_bits(&after)])
}

fn told() -> [Vec<f64>; 4] {
    let slots = OWN.map(|(r, first, own)| place(r, first, own));
    [words(&TABLE), words(&LISTED), words(&STARTS), words(&slots)]
}

/// The values that are stored are twice those of [`LIMIT`], which is how far a row may be off: at
/// most 9 / 4.
const OFF: f64 = LIMIT + 9.0 / 8.0 / 256.0;

#[test]
fn rows_attend_through_a_window_to_the_rows_of_their_own_step() {
    let module = step(1).0.module().expect("a step");
    let (given, [out, kept]) = numbers_of(16);
    let inputs = [&told()[..], &given].concat();
    let not = |x: &[f64]| vec![f64::NAN; x.len()];
    // In the order of the launch's pointers.
    let seen = [not(&kept), out.clone()];
    case("unit-window-own-rows", &module, &inputs, &seen, OFF);
    let seen = [kept, not(&out)];
    case("unit-window-own-rows-pool", &module, &inputs, &seen, 0.0);
}

/// Eight chips with rows and pools of their own, by tables that all have: one text without a word
/// from chip to chip.
#[test]
fn each_chip_attends_to_its_own_rows_through_the_window() {
    let chips = 8;
    let module = step(chips).0.on(chips as u64).expect("one text");
    let text = String::from_utf8(module.text()).expect("a text");
    for join in ["all_gather", "all_reduce", "all_to_all"] {
        assert!(!text.contains(join), "{join}");
    }
    assert_eq!((module.inputs.len(), module.outputs.len()), (8, 2));
    let not = |x: &[f64]| vec![f64::NAN; x.len()];
    let mut numbers = told().to_vec();
    let (mut rows, mut pools) = (numbers.clone(), numbers.clone());
    for chip in 0..chips {
        let ([q, k, v, before], [out, kept]) = numbers_of(20 + chip);
        // The queries, the keys, the values, the pool and the result.
        for (all, pool, out) in [
            (&mut numbers, before, not(&out)),
            (&mut rows, not(&kept), out.clone()),
            (&mut pools, kept.clone(), not(&out)),
        ] {
            all.extend([q.clone(), k.clone(), v.clone(), pool, out]);
        }
    }
    let name = "ranks-window-own-rows";
    case_left(name, &module, &numbers, &rows, OFF);
    let name = "ranks-window-own-rows-pool";
    case_left(name, &module, &numbers, &pools, 0.0);
}

/// Why the first chip's pool is refused.
fn refused(change: impl FnOnce(&mut Hand, &By)) -> &'static str {
    let (mut h, by) = step(1);
    change(&mut h, &by);
    match h.module() {
        Err(EmitError::View { buffer, why, .. }) if buffer == POOL.0 => why,
        other => panic!("{other:?}"),
    }
}

/// Changes the one fact that is `own`.
fn change(h: &mut Hand, own: &AssertWire, by: impl Fn(&mut AssertWire)) {
    let mut all = h.event().int_pre.iter_mut().filter(|f| *f == own);
    by(all.next().expect("the fact"));
    assert!(all.next().is_none());
}

/// The sum of a fact that a planted fault moves, and its words.
fn sums(f: &mut AssertWire) -> Vec<&mut AffineWire> {
    match f {
        AssertWire::Stores { .. } => vec![],
        AssertWire::AllHold {
            guards, conclusion, ..
        } => guards.iter_mut().chain([conclusion]).collect(),
        AssertWire::Distinct { guards, value, .. } => guards.iter_mut().chain([value]).collect(),
        AssertWire::Apart { right, .. } => right.guards.iter_mut().collect(),
    }
}

/// The facts that the store has to rest on: each is asked for, each speaks of the listed pages, and
/// each by the attention's own table of first pages.
#[test]
fn a_store_of_which_the_launch_says_too_little_is_refused() {
    let own = "the place of its position";
    let (one, before) = ("no two rows have one slot", "had before the step");
    let entry = "an entry for each of its pages";
    let (_, by) = step(1);
    let slots = of_slots(&by);
    // By their places in `slid_slots`: the bound of a slot and the two of `first` are asked by
    // nobody here.
    let facts = [
        (&slots[5], own),
        (&slots[6], own),
        (&slots[1], one),
        (&slots[4], before),
        (&fits(&by), entry),
    ];
    for (fact, why) in facts {
        let said = refused(|h, _| h.event().int_pre.retain(|f| f != fact));
        assert!(said.contains(why), "{why}: {said}");
        if why == one {
            continue;
        }
        for more in [1, -1] {
            let said = refused(|h, _| {
                change(h, fact, |f| {
                    let mut sums = sums(f);
                    sums.last_mut().expect("a sum").linear.constant += more;
                });
            });
            assert!(said.contains(why), "{why}, {more}: {said}");
        }
        // The first pages of another table, and none.
        let said = refused(|h, by| {
            change(h, fact, |f| {
                let words = sums(f).into_iter().flat_map(|s| &mut s.words);
                let firsts = words.filter(|w| w.1.buffer == by.first);
                assert_ne!(firsts.map(|w| w.1.buffer.0 = 950).count(), 0);
            });
        });
        assert!(said.contains(why), "{why}, another first: {said}");
        let said = refused(|h, by| {
            change(h, fact, |f| {
                let gone = |s: &mut AffineWire| s.words.retain(|w| w.1.buffer != by.first);
                sums(f).into_iter().for_each(gone);
            });
        });
        assert!(said.contains(why), "{why}, no first: {said}");
    }
    // What the attention rests on is asked for here too: that of each row, whatever its place.
    let said = refused(|h, by| h.event().int_pre.retain(|f| *f != by.facts()[3]));
    assert!(said.contains("no page that has left"), "{said}");
}

/// The operand: the members from before the step and how many there are with the step's own.
#[test]
fn an_operand_that_begins_elsewhere_is_refused() {
    let count = |change: &dyn Fn(&mut AffineWire, &By)| {
        refused(|h, by| {
            for a in &mut h.contract.body[2].args[1..] {
                if let OperandWire::Extended { count, .. } = a {
                    change(count, by);
                }
            }
        })
    };
    let other = "other rows than its request's up to its own";
    for more in [1, -1] {
        let said = count(&|c, _| c.linear.constant += more);
        assert!(said.contains(other), "{more}: {said}");
    }
    let said = count(&|c, by| c.words.retain(|w| w.1.buffer != by.low));
    assert!(said.contains(other), "without low: {said}");
    let said = count(&|c, by| {
        let low = c.words.iter_mut().find(|w| w.1.buffer == by.low);
        low.expect("a word").1.index.constant = 1;
    });
    assert!(said.contains(other), "low of the next row: {said}");
    // The listed positions where all are meant.
    let said = count(&|c, by| {
        let lens = c.words.iter_mut().find(|w| w.1.buffer == by.lens);
        lens.expect("a word").1.buffer = by.listed;
    });
    assert!(said.contains(other), "listed: {said}");

    let port = |change: &dyn Fn(&mut AffineWire, &By)| {
        refused(|h, by| {
            for port in h.contract.inputs.iter_mut().filter(|p| p.pin.is_some()) {
                change(&mut port.members, by);
                change(&mut port.view.guards[2], by);
            }
        })
    };
    for more in [1, -1] {
        let said = port(&|a, _| a.linear.constant += more);
        assert!(said.contains("no view"), "{more}: {said}");
    }
    let said = port(&|a, by| a.words.retain(|w| w.1.buffer != by.low));
    assert!(said.contains("no view"), "without low: {said}");
    let said = port(&|a, by| a.words.push((1, ofs(by.starts, 0, 3))));
    assert!(said.contains("no view"), "the rows twice: {said}");
}

/// A row past the window's length into its request's rows of the step would begin behind the first
/// of them. As many rows as the window has are not too many.
#[test]
fn a_step_of_more_rows_than_the_window_is_refused() {
    let by_window = |window: usize| {
        let (h, _) = step_by(1, |by, _| By { window, ..by });
        h.module()
    };
    assert!(by_window(ROWS).is_ok());
    let why = format!("{:?}", by_window(ROWS - 1).expect_err("a refusal"));
    assert!(why.contains("more rows than the window"), "{why}");
}

/// A chip whose rows begin by a table of its own, all of whose facts the launch says: no program is
/// given it, so nothing but the comparison of the chips can tell.
#[test]
fn a_chip_with_first_positions_of_its_own_is_refused() {
    let another = |chip: usize| {
        let low = |by: By, c| if c == chip { BufferIxWire(950) } else { by.low };
        let (h, _) = step_by(8, |by, c| By {
            low: low(by, c),
            ..by
        });
        h.on(8)
    };
    assert!(another(99).is_ok());
    for chip in [0, 5] {
        let why = format!("{:?}", another(chip).expect_err("a refusal"));
        assert!(why.contains("do not all do the same"), "{chip}: {why}");
    }
}

/// The kernel that stores the rows of [`step`] too and attends through its window.
fn stores_too() -> PinnedCall {
    let of = |element, shape: &[usize]| Type {
        element,
        shape: shape.iter().map(|n| *n as u64).collect(),
    };
    let (row, new) = (of(Bf16, &[ROWS, H, D]), of(Bf16, &[ROWS, G, D]));
    let pool = of(U16, &[P, C, 2, G, D]);
    let tables = [of(I32, &[2, M]), of(I32, &[2]), of(I32, &[3])];
    let given = [row.clone(), new.clone(), new, pool.clone()];
    PinnedCall {
        role: CallRole::AttendPaged,
        generation: Generation::V6e,
        name: "attend_paged".into(),
        text: String::new(),
        sha256: [0; 32],
        inputs: [&given[..], &tables].concat(),
        outputs: vec![row, pool],
        constants: vec![
            ("score_scale_squared".into(), 1, DIVISOR),
            ("window".into(), W as u64, 1),
            ("keys_before_values".into(), 1, 1),
        ],
    }
}

/// What the attention's contract says of the first rows (`rows_by_request` of the kernel parts),
/// as far as it is read: they begin at 0, rise, and are the number of live rows behind the last
/// live request, from below, and at the end of the table, from above.
fn rows_of_requests(by: &By) -> [AssertWire; 5] {
    let start =
        |constant, terms: &[(i64, VarWire)]| word(by.starts, WordKindWire::I32, constant, terms);
    let says = |rank, bounds, conclusion| AssertWire::AllHold {
        rank,
        bounds,
        guards: vec![],
        conclusion,
    };
    let is = |sign: i64, first: WordWire, live: i64| {
        says(0, vec![], sum(0, &[(-sign * live, LIVE)], &[(sign, first)]))
    };
    let rises = [(1, ofs(by.starts, 1, 0)), (-1, ofs(by.starts, 0, 0))];
    [
        is(1, start(0, &[]), 0),
        is(-1, start(0, &[]), 0),
        is(1, start(0, &[(1, REQUESTS)]), 1),
        is(-1, start(2, &[]), 1),
        says(1, vec![linear(2, &[])], sum(0, &[], &rises)),
    ]
}

/// What the attention's contract says of the lists and of the listed lengths: each entry is a page
/// of the pool, and each length is one that a list has places for.
fn lists_fit(by: &By) -> [AssertWire; 4] {
    let says = |n: usize, constant: usize, sign: i64, of: WordWire| AssertWire::AllHold {
        rank: 1,
        bounds: vec![linear(n as i64, &[])],
        guards: vec![],
        conclusion: sum(constant as i64, &[], &[(sign, of)]),
    };
    let (entry, listed) = (ofs(by.table, 0, 0), ofs(by.listed, 0, 0));
    [
        says(3 * M, 0, 1, entry.clone()),
        says(3 * M, P - 1, -1, entry),
        says(2, 0, 1, listed.clone()),
        says(2, C * M, -1, listed),
    ]
}

/// **One call stores the step's rows and attends through the window**, where the launch says that
/// the live rows are those of the live requests and that each request lists their places. Without
/// the kernel nobody asks for it; with it each fact is, and those of the store as ever.
#[test]
fn one_call_stores_and_attends_through_the_window() {
    let with = |facts: Vec<AssertWire>, more: &dyn Fn(&mut Hand, &By)| {
        let (mut h, by) = step(1);
        h.event().int_pre.extend(facts);
        h.event().int_pre.extend(lists_fit(&by));
        more(&mut h, &by);
        h.with_kernels(1, vec![stores_too()])
    };
    let (h, by) = step(1);
    let shown = |m: Module| String::from_utf8(m.text()).expect("a text");
    assert!(shown(h.module().expect("a step")).contains("stablehlo.scatter"));
    let all = rows_of_requests(&by).to_vec();
    let one = with(all.clone(), &|_, _| {}).expect("a step");
    assert_eq!(one.calls, [stores_too()]);
    let one = shown(one);
    assert!(!one.contains("stablehlo.scatter"), "{one}");

    let refused = |facts, more: &dyn Fn(&mut Hand, &By), why: &str, what: &str| {
        let said = format!("{:?}", with(facts, more).map(shown).expect_err(what));
        assert!(said.contains(why), "{what}: {said}");
    };
    let why = "nothing says that every live row is one of a live request";
    for at in 0..all.len() {
        let mut gone = all.clone();
        gone.remove(at);
        refused(gone, &|_, _| {}, why, &format!("{at}: gone"));
        for by in [1, -1] {
            let mut off = all.clone();
            if let AssertWire::AllHold { conclusion, .. } = &mut off[at] {
                conclusion.linear.constant += by;
            }
            refused(off, &|_, _| {}, why, &format!("{at}: {by} off"));
        }
    }
    // The first rows of another table.
    let mut other = all.clone();
    for w in other.iter_mut().flat_map(sums).flat_map(|s| &mut s.words) {
        w.1.buffer = by.lens;
    }
    refused(other, &|_, _| {}, why, "another table");
    // A list with an entry that is no page, and a length that no list has places for.
    for (at, fact) in lists_fit(&by).into_iter().enumerate() {
        let why = if at < 2 {
            "nothing says that every page that a request lists"
        } else {
            "nothing says that a request's length fits its list"
        };
        let gone = |h: &mut Hand, _: &By| h.event().int_pre.retain(|f| *f != fact);
        refused(all.clone(), &gone, why, &format!("the lists, {at}: gone"));
    }
    // A page has left on which the step stores: gone, one position off, and by another `first`.
    let lists = &of_slots(&by)[3];
    let why = "nothing says that a request's length fits its list and is no less than its rows of the step";
    let gone = |h: &mut Hand, _: &By| h.event().int_pre.retain(|f| f != lists);
    refused(all.clone(), &gone, why, "the listed places");
    for more in [1, -1] {
        let off = |h: &mut Hand, _: &By| {
            change(h, lists, |f| {
                sums(f)[0].linear.constant += more;
            });
        };
        refused(all.clone(), &off, why, "the listed places, off");
    }
    let first = |h: &mut Hand, by: &By| {
        change(h, lists, |f| {
            let words = sums(f).into_iter().flat_map(|s| &mut s.words);
            let firsts = words.filter(|w| w.1.buffer == by.first);
            assert_ne!(firsts.map(|w| w.1.buffer.0 = 950).count(), 0);
        });
    };
    refused(
        all.clone(),
        &first,
        why,
        "the listed places by another first",
    );
    // The store's own facts by another `first` than the attention's: refused with the kernel too.
    let own = &of_slots(&by)[5];
    let first = |h: &mut Hand, by: &By| {
        change(h, own, |f| {
            let words = sums(f).into_iter().flat_map(|s| &mut s.words);
            words
                .filter(|w| w.1.buffer == by.first)
                .for_each(|w| w.1.buffer.0 = 950);
        });
    };
    refused(
        all,
        &first,
        "the place of its position",
        "a slot by another first",
    );
}
