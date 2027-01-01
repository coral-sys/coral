//! DeepSeek-V4's attention over entries of blocks of which its own step makes some
//! ([`super::kept_read`], [`super::kept_own_rows`]): the port has those of the blocks that were
//! closed before the step, and the operand goes on with the values of the rows that end a block.
use super::super::view::{linear, sum, word};
use super::block_entries::{slot_is_place, EACH, LONG};
use super::by_hand::{dim, Hand, LIVE, PLAIN_CODES, REQUESTS};
use super::kept_own_rows::{bytes, groups, made_by, only, OUT};
use super::kept_read::*;
use super::kept_rows::{ask, entry_at};
use super::ranks::case_left;
use super::window::{ofs, words, By, C, LISTED, OWN, P, ROWS, STARTS, TABLE, W};
use super::{bf16_bits, numbers};
use crate::ir::Element::{self, Bf16, F8E4M3Fn, F32, I32, I64, U16, U32, U8};
use crate::why::EmitError;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;

const BLOCK: usize = 2;
/// Pages of the entries' store.
const PAGES: usize = 4;
/// The entries' codes and turned numbers, their table of pages, how many a row reads, the rows of
/// the step, and their slots.
const CODED: BufferIxWire = BufferIxWire(8);
const REST: BufferIxWire = BufferIxWire(9);
const LISTS: BufferIxWire = BufferIxWire(10);
const COUNTS: BufferIxWire = BufferIxWire(11);
const NEW: BufferIxWire = BufferIxWire(12);
const SLOTS: BufferIxWire = BufferIxWire(13);
/// How many entries a request had before the step. No program is given it.
const BEFORE: BufferIxWire = BufferIxWire(940);

/// The parts of an entry: the array, its format, and where they lie in it.
const PARTS: [(BufferIxWire, Element, [usize; 3]); 3] = [
    (CODED, F8E4M3Fn, [POSITION, 0, CODES]),
    (CODED, U8, [POSITION, CODES, CODES / GROUP]),
    (REST, Bf16, [TURNED, 0, TURNED]),
];

/// `sign` times the positions that request `r` had before the step.
fn old(by: &By, sign: i64, r: u64) -> Vec<(i64, WordWire)> {
    vec![
        (sign, ofs(by.lens, 0, r)),
        (-sign, ofs(by.starts, 1, r)),
        (sign, ofs(by.starts, 0, r)),
    ]
}

/// The port over one part of the entries from before the step.
fn port(
    by: &By,
    (pool, format, [position, first, count]): (BufferIxWire, Element, [usize; 3]),
) -> PortWire {
    let n = |x: usize| x as i64;
    let begun = by.own(0, 3);
    let mut guards = begun.clone();
    let block = n(BLOCK);
    guards.push(sum(-block, &[(-block, dim(1))], &old(by, 1, 3)));
    guards.extend(super::stores::split(1, n(EACH), 4, 5));
    let requests = || linear(0, &[(1, REQUESTS)]);
    let bounds = vec![
        linear(0, &[(1, LIVE)]),
        linear(n(EACH * LONG), &[]),
        linear(n(count), &[]),
        requests(),
        linear(n(LONG), &[]),
        linear(n(EACH), &[]),
    ];
    let bytes = n(position) * format.bytes() as i64;
    let entry = [(n(LONG), dim(3)), (1, dim(4))];
    let page = word(LISTS, WordKindWire::I32, 0, &entry);
    let place = [(bytes, dim(5)), (format.bytes() as i64, dim(2))];
    let offset = sum(
        n(first) * format.bytes() as i64,
        &place,
        &[(bytes * n(EACH), page)],
    );
    let mut view = Hand::view(pool, format, bounds, guards, offset);
    if format == F8E4M3Fn {
        view.codec = PLAIN_CODES;
    }
    PortWire {
        view,
        members: sum(0, &[], &[(1, ofs(BEFORE, 0, 3))]),
        zero: vec![],
        mirror: None,
        pin: Some(PinWire {
            guards: begun,
            count: requests(),
        }),
    }
}

/// How many blocks were closed before the step and are at a row, from below and from above.
fn counts(by: &By) -> Vec<AssertWire> {
    let block = BLOCK as i64;
    let requests = || linear(0, &[(1, REQUESTS)]);
    let of_requests = |more: i64, words: &[(i64, WordWire)]| AssertWire::AllHold {
        rank: 1,
        bounds: vec![requests()],
        guards: vec![],
        conclusion: sum(more, &[], words),
    };
    let had = |sign: i64| [old(by, -sign, 0), vec![(sign * block, ofs(BEFORE, 0, 0))]].concat();
    let of_rows = |sign: i64, more: i64| {
        let words = [
            (sign * block, ofs(COUNTS, 0, 0)),
            (-sign, ofs(by.lens, 0, 1)),
            (sign, ofs(by.starts, 1, 1)),
        ];
        AssertWire::AllHold {
            rank: 2,
            bounds: vec![linear(0, &[(1, LIVE)]), requests()],
            guards: by.own(0, 1),
            conclusion: sum(more - sign, &[(-sign, dim(0))], &words),
        }
    };
    vec![
        of_requests(0, &[(1, ofs(BEFORE, 0, 0))]),
        of_requests(block - 1, &had(1)),
        of_requests(0, &had(-1)),
        of_rows(-1, 0),
        of_rows(1, block - 1),
    ]
}

/// That no slot is the place of a position that a live request had before the step.
fn apart(by: &By) -> AssertWire {
    let own = sum(
        0,
        &[],
        &[(1, word(SLOTS, WordKindWire::I64, 0, &[(1, dim(0))]))],
    );
    let (page, long) = ((EACH * BLOCK) as i64, LONG as i64);
    let entry = word(LISTS, WordKindWire::I32, 0, &[(long, dim(0)), (1, dim(1))]);
    AssertWire::Apart {
        left: FamilyWire {
            rank: 1,
            bounds: vec![linear(0, &[(1, LIVE)])],
            guards: vec![own.clone()],
            value: own,
        },
        right: FamilyWire {
            rank: 3,
            bounds: vec![
                linear(0, &[(1, REQUESTS)]),
                linear(long, &[]),
                linear(page, &[]),
            ],
            guards: vec![sum(-1, &[(-page, dim(1)), (-1, dim(2))], &old(by, 1, 0))],
            value: sum(0, &[(1, dim(2))], &[(page, entry)]),
        },
    }
}

/// The step: each row's window from before, and the entries of its request, of which the step's
/// rows that end a block make the last.
pub(super) fn step(grouped: bool) -> (Hand, By) {
    let (mut h, by) = attend_through(W);
    let n = |x: usize| x as i64;
    let of = |x: &[usize]| x.iter().map(|x| *x as u64).collect::<Vec<u64>>();
    let made = [
        h.array(U8, &of(&[PAGES, EACH, POSITION])),
        h.array(U16, &of(&[PAGES, EACH, TURNED])),
        h.array(I32, &of(&[3, LONG])),
        h.array(I32, &of(&[ROWS])),
        h.array(U16, &of(&[ROWS, WIDTH])),
        h.array(I64, &of(&[ROWS])),
    ];
    assert_eq!(made, [CODED, REST, LISTS, COUNTS, NEW, SLOTS]);
    let mut attention = h.contract.body.pop().expect("the attention");
    let row = h.row(NEW, Bf16, n(WIDTH));
    let cut = |h: &mut Hand, first: usize, count: usize| {
        let words = of(&[1, WIDTH, first, count]);
        h.node("coral/slice", &words, std::slice::from_ref(&row), n(count))
    };
    let stays = [cut(&mut h, 0, CODES)];
    let words = of(&[CODES, GROUP, 8, 22]);
    let codes = h.node("coral/mx-codes", &words, &stays, n(CODES));
    let scales = h.node("coral/mx-scales", &words, &stays, n(CODES / GROUP));
    let turned = cut(&mut h, CODES, TURNED);
    let last = [
        (BLOCK as i64, ofs(COUNTS, 0, 0)),
        (-1, ofs(by.lens, 0, 3)),
        (1, ofs(by.starts, 1, 3)),
    ];
    for (part, node) in PARTS.into_iter().zip([codes, scales, turned]) {
        let OperandWire::Body(body) = node else {
            panic!("a node");
        };
        attention.args.push(OperandWire::Extended {
            init: h.contract.inputs.len() as u64,
            body,
            count: sum(0, &[], &[(1, ofs(COUNTS, 0, 0))]),
            own: OwnItemsWire {
                last: sum(-1, &[], &last),
                every: BLOCK as u64,
            },
        });
        h.contract.inputs.push(port(&by, part));
        let (pool, format, [position, first, count]) = part;
        let place = (n(first), n(count));
        let mut o = entry_at(n(BLOCK), (pool, SLOTS), (n(position), format), place);
        o.source = node;
        h.event().writes.push(o.view.clone());
        h.contract.outputs.push(o);
    }
    let at = (n(CODES + CODES / GROUP), 1);
    let filling = entry_at(n(BLOCK), (CODED, SLOTS), (n(POSITION), U8), at);
    h.event().writes.push(filling.view);
    h.contract.body.push(attention);
    h.contract.outputs[0].source = OperandWire::Body(h.contract.body.len() as u64 - 1);
    h.ops[0].attributes[5] = BLOCK as u64;
    ask(&mut h, SLOTS, n(EACH * BLOCK));
    let facts = [
        counts(&by),
        slot_is_place(&by, n(BLOCK), (SLOTS, LISTS)).to_vec(),
        vec![apart(&by)],
    ];
    h.event().int_pre.extend(facts.concat());
    if grouped {
        let seats = Seats::new(&mut h);
        h.event().int_pre.extend(seats.facts(&by));
    }
    (h, by)
}

/// The pages of each request's entries.
const OF_REQUEST: [[usize; LONG]; 2] = [[2, 0], [3, 1]];

/// What each buffer of [`step`] holds before it and behind it, other numbers by another `seed`.
///
/// Rows 0 and 2 end a block of two. Row 0 reads the entry that it makes itself, row 1 that too, and
/// row 2 both; row 3 ends none and reads the one from before. Everything in the store that is not
/// from before the step is none.
pub(super) fn numbers_of(seed: usize) -> [Vec<Vec<f64>>; 2] {
    let q: Vec<f64> = numbers(ROWS * H * WIDTH, 16 + seed)
        .iter()
        .map(|x| x / 8.0)
        .collect();
    let sink = vec![0.5 + seed as f64 / 8.0, -1.25];
    let (pools, new) = (Pools::of(P * C, seed), made_by(seed));
    let entries = Pools::of(PAGES * EACH, 41 + seed);
    let line = |r: usize, j: usize| OF_REQUEST[r][j / EACH] * EACH + j % EACH;
    let closed = OWN.map(|(_, _, own)| (own + 1) / BLOCK);
    assert_eq!(closed, [6, 6, 7, 1]);
    // Which row of the step ends block `j` of request `r`.
    let maker = |r: usize, j: usize| {
        let ends = |o: &(usize, usize, usize)| o.0 == r && o.2 + 1 == BLOCK * (j + 1);
        OWN.iter().position(ends)
    };
    let rows = |stale: bool| {
        let (pools, entries, new) = (&pools, &entries, &new);
        move |t: usize| -> Vec<Vec<f64>> {
            let near = seen(t, Reads::Right);
            let near = near.iter().map(|l| pools.row(*l, Reads::Right));
            let r = OWN[t].0;
            let far = (0..closed[t]).map(|j| match maker(r, j) {
                Some(k) if !stale => new[k].clone(),
                _ => entries.row(line(r, j), Reads::Right),
            });
            near.chain(far).collect()
        }
    };
    let out = attended(&q, &sink, rows(false));
    let stale = attended(&q, &sink, rows(true));
    let most = (out.iter().zip(&stale)).fold(0f64, |m, (a, b)| m.max((a - b).abs()));
    assert!(most > 5.0 * LIMIT, "{seed}: {most}");
    // Request 0 had five entries and request 1 one.
    let kept: Vec<usize> = (0..5).map(|j| line(0, j)).chain([line(1, 0)]).collect();
    let [coded, rest] = entries.but_for(&kept);
    let (mut coded_left, mut rest_left) = (coded.clone(), rest.clone());
    let page = EACH * BLOCK;
    let slots = OWN.map(|(r, _, p)| OF_REQUEST[r][p / page] * page + p % page);
    for (t, slot) in slots
        .iter()
        .enumerate()
        .filter(|s| (s.1 + 1).is_multiple_of(BLOCK))
    {
        let at = (slot + 1) / BLOCK - 1;
        let own = bytes(&new[t]);
        coded_left[at * POSITION..][..own.len()].copy_from_slice(&own);
        rest_left[at * TURNED..][..TURNED].copy_from_slice(&bf16_bits(&new[t][CODES..]));
    }
    let [near, near_rest] = pools.given();
    let lists = [OF_REQUEST.concat(), vec![0; LONG]].concat();
    let given = vec![
        words(&TABLE),
        words(&LISTED),
        words(&STARTS),
        q,
        sink,
        near,
        near_rest,
        out,
        coded,
        rest,
        words(&lists),
        words(&closed),
        bf16_bits(&new.concat()),
        words(&slots),
    ];
    let mut behind = given.clone();
    behind[CODED.0 as usize] = coded_left;
    behind[REST.0 as usize] = rest_left;
    [given, behind]
}

#[test]
fn a_row_attends_to_the_entries_of_its_own_step() {
    let [mut given, mut behind] = numbers_of(0);
    for grouped in [false, true] {
        let module = step(grouped).0.module();
        let module = module.unwrap_or_else(|why| panic!("{grouped}: {why:?}"));
        if grouped {
            given.extend(groups());
            behind.extend(groups());
        }
        let name = format!(
            "unit-kept-own-entries{}",
            if grouped { "-grouped" } else { "" }
        );
        let rows = only(&behind, |b| b == OUT);
        case_left(&name, &module, &given, &rows, LIMIT);
        let pools = only(&behind, |b| b != OUT);
        case_left(&format!("{name}-pools"), &module, &given, &pools, 0.0);
    }
}

/// Why the step is refused that is changed so.
fn refused(change: impl FnOnce(&mut Hand, &By)) -> &'static str {
    let (mut h, by) = step(false);
    change(&mut h, &by);
    match h.module() {
        Err(EmitError::View { why, .. } | EmitError::Unit { why, .. }) => why,
        other => panic!("{other:?}"),
    }
}

/// Changes the operand of part `at` of the entries.
fn operand(h: &mut Hand, at: usize, change: impl FnOnce(&mut AffineWire, &mut OwnItemsWire)) {
    let last = h.contract.body.last_mut().expect("the attention");
    match &mut last.args[5 + at] {
        OperandWire::Extended { count, own, .. } => change(count, own),
        other => panic!("{other:?}"),
    }
}

#[test]
fn an_attention_to_other_entries_is_refused() {
    let other = "other entries than those";
    for part in 0..3 {
        let why = refused(|h, _| operand(h, part, |_, own| own.every = 1));
        assert!(why.contains(other), "{part}: {why}");
        for more in [1, -1] {
            let why = refused(|h, _| operand(h, part, |_, own| own.last.linear.constant += more));
            assert!(why.contains(other), "{part}, {more}: {why}");
            let why = refused(|h, _| operand(h, part, |count, _| count.linear.constant += more));
            assert!(why.contains(other), "{part}, {more}: {why}");
        }
    }
    let facts = |by: &By| {
        let counts = counts(by);
        let place = slot_is_place(by, BLOCK as i64, (SLOTS, LISTS));
        [counts, place.to_vec(), vec![apart(by)]].concat()
    };
    let why = ["closed before the step"; 3].into_iter();
    let why = why.chain(["closed at a row"; 2]);
    let why = why.chain(["the place of its position"; 2]);
    for (at, why) in why.chain(["had before the step"]).enumerate() {
        let said = refused(|h, by| {
            let fact = &facts(by)[at];
            h.event().int_pre.retain(|f| f != fact);
        });
        assert!(said.contains(why), "{at}, {why}: {said}");
    }
}

/// The index's codes and scales, a row's queries and weights for the search, and its scores.
const INDEX: BufferIxWire = BufferIxWire(14);
const SIZES: BufferIxWire = BufferIxWire(15);
const ASKS: BufferIxWire = BufferIxWire(16);
const WEIGHTS: BufferIxWire = BufferIxWire(17);
const SCORES: BufferIxWire = BufferIxWire(18);
/// The queries of a row in a search.
const HEADS: usize = 2;

/// [`step`] with an index of which the same rows make the last entries, the first [`GROUP`] numbers
/// of their own, and a search of it. `planted` changes the search's last two operands.
fn searched(planted: impl FnOnce(&mut [OperandWire; 2])) -> Result<crate::ir::Module, EmitError> {
    let (mut h, by) = step(false);
    let n = |x: usize| x as i64;
    let of = |x: &[usize]| x.iter().map(|x| *x as u64).collect::<Vec<u64>>();
    let made = [
        h.array(U8, &of(&[PAGES, EACH, GROUP])),
        h.array(U32, &of(&[PAGES, EACH])),
        h.array(Bf16, &of(&[ROWS, HEADS * GROUP])),
        h.array(Bf16, &of(&[ROWS, HEADS])),
        h.array(F32, &of(&[ROWS, LONG * EACH + 1])),
    ];
    assert_eq!(made, [INDEX, SIZES, ASKS, WEIGHTS, SCORES]);
    let row = h.row(NEW, Bf16, n(WIDTH));
    let own = h.node("coral/slice", &of(&[1, WIDTH, 0, GROUP]), &[row], n(GROUP));
    let words = of(&[GROUP, GROUP, 8, 22]);
    let codes = h.node(
        "coral/mx-codes",
        &words,
        std::slice::from_ref(&own),
        n(GROUP),
    );
    let scales = h.node("coral/mx-scales", &words, &[own], 1);
    let last = [
        (BLOCK as i64, ofs(COUNTS, 0, 0)),
        (-1, ofs(by.lens, 0, 3)),
        (1, ofs(by.starts, 1, 3)),
    ];
    let parts = [
        ((INDEX, F8E4M3Fn, [GROUP, 0, GROUP]), codes),
        ((SIZES, F32, [1, 0, 1]), scales),
    ];
    let mut of_index = parts.map(|(part, node)| {
        let OperandWire::Body(body) = node else {
            panic!("a node");
        };
        let init = h.contract.inputs.len() as u64;
        h.contract.inputs.push(port(&by, part));
        let (pool, format, [position, first, count]) = part;
        let place = (n(first), n(count));
        let mut o = entry_at(n(BLOCK), (pool, SLOTS), (n(position), format), place);
        o.source = node;
        h.event().writes.push(o.view.clone());
        h.contract.outputs.push(o);
        OperandWire::Extended {
            init,
            body,
            count: sum(0, &[], &[(1, ofs(COUNTS, 0, 0))]),
            own: OwnItemsWire {
                last: sum(-1, &[], &last),
                every: BLOCK as u64,
            },
        }
    });
    planted(&mut of_index);
    let [codes, scales] = of_index;
    let args = [
        h.row(ASKS, Bf16, n(HEADS * GROUP)),
        h.row(WEIGHTS, Bf16, n(HEADS)),
        codes,
        scales,
    ];
    let words = of(&[HEADS, GROUP, BLOCK, GROUP, EACH, 1, 0, LONG * EACH]);
    let scores = h.node("coral/block-scores", &words, &args, n(LONG * EACH));
    let of_part = of(&[EACH, 1, 0, LONG * EACH]);
    let many = h.node("coral/entries-of-part", &of_part, &args[3..], 1);
    let both = [scores, many];
    let words = of(&[1, LONG * EACH, 1]);
    let scores = h.node("coral/concat", &words, &both, n(LONG * EACH + 1));
    h.store(SCORES, F32, n(LONG * EACH + 1), scores);
    h.module()
}

/// A search scores the entries that its own step makes as those from before it. Planted in the
/// numbers: with what the store had in their places before the step the scores are others, so a
/// text that reads the store before the step's own entries are in it gives a wrong list.
#[test]
fn a_search_finds_the_entries_of_its_own_step() {
    let [mut given, mut behind] = numbers_of(0);
    let (entries, new) = (Pools::of(PAGES * EACH, 41), made_by(0));
    let line = |r: usize, j: usize| OF_REQUEST[r][j / EACH] * EACH + j % EACH;
    let closed = OWN.map(|(_, _, own)| (own + 1) / BLOCK);
    let maker = |r: usize, j: usize| {
        let ends = |o: &(usize, usize, usize)| o.0 == r && o.2 + 1 == BLOCK * (j + 1);
        OWN.iter().position(ends)
    };
    let asks: Vec<f64> = (numbers(ROWS * HEADS * GROUP, 23).iter())
        .map(|x| x / 8.0)
        .collect();
    let weights = [0.5, 1.25, 1.0, -0.75, 0.25, 2.0, 1.5, 0.5].to_vec();
    let scores = |stale: bool| -> Vec<f64> {
        let of = |t: usize, j: usize| {
            let r = OWN[t].0;
            let entry = match maker(r, j) {
                Some(k) if !stale => new[k].clone(),
                _ => entries.row(line(r, j), Reads::Right),
            };
            let head = |h: usize| {
                let asked = &asks[(t * HEADS + h) * GROUP..][..GROUP];
                let dot: f64 = asked.iter().zip(&entry).map(|(a, b)| a * b).sum();
                dot.max(0.0) * weights[t * HEADS + h]
            };
            (0..HEADS).map(head).sum::<f64>()
        };
        let row = |t: usize| {
            let own = (0..LONG * EACH).map(move |j| if j < closed[t] { of(t, j) } else { 0.0 });
            own.chain([closed[t] as f64]).collect::<Vec<_>>()
        };
        (0..ROWS).flat_map(row).collect()
    };
    let (right, stale) = (scores(false), scores(true));
    let most = (right.iter().zip(&stale)).fold(0f64, |m, (a, b)| m.max((a - b).abs()));
    assert!(most > 5.0 * LIMIT, "{most}");
    // The index as the entries' own store has them: the first codes and scale of each.
    let first = |coded: &[f64]| -> [Vec<f64>; 2] {
        let lines = || coded.chunks(POSITION);
        let codes = lines().flat_map(|l| l[..GROUP].to_vec()).collect();
        let bits = |l: &[f64]| f64::from((l[CODES] as u32) << 23);
        [codes, lines().map(bits).collect()]
    };
    let none = vec![0.0; right.len()];
    for (arrays, scored) in [(&mut given, &none), (&mut behind, &right)] {
        let [codes, scales] = first(&arrays[CODED.0 as usize]);
        arrays.extend([codes, scales, asks.clone(), weights.clone(), scored.clone()]);
    }
    let module = searched(|_| ()).expect("one text");
    let of_search = |b: usize| b == SCORES.0 as usize;
    let name = "unit-search-own-entries";
    case_left(name, &module, &given, &only(&behind, of_search), LIMIT);
    let of_index = |b: usize| [INDEX.0, SIZES.0].contains(&(b as u64));
    let name = "unit-search-own-entries-pools";
    case_left(name, &module, &given, &only(&behind, of_index), 0.0);
}

/// Planted: the scales are those from before the step alone, and both operands are exchanged.
#[test]
fn a_search_without_its_steps_own_entries_is_refused() {
    let why = |planted: &dyn Fn(&mut [OperandWire; 2])| {
        format!("{:?}", searched(planted).expect_err("a refusal"))
    };
    let alone = why(&|of| {
        if let OperandWire::Extended { init, .. } = of[1] {
            of[1] = OperandWire::Input(init);
        }
    });
    assert!(alone.contains("a search of something other"), "{alone}");
    let exchanged = why(&|of| of.reverse());
    assert!(
        exchanged.contains("otherwise than the search's text reads them"),
        "{exchanged}"
    );
}
