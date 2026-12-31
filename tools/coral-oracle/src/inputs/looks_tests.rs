//! A kernel that takes the wrong page only in the middle of a long window. Where most of the pages
//! are wrong the two kinds of [`super::super::attention`] refuse it too; one wrong page is refused
//! by these rows alone.
use super::*;
use crate::inputs::attention::attention;
use crate::inputs::windows::tests::{members, stored, Grouped, Step};
use crate::inputs::Set;
use crate::judge::stored::Elem;
use crate::mistakes::{attend, Items, Operands};
use crate::oracle::{node, par_map, Op, Value};
use crate::policy::rule;

/// The models' attentions, as [`crate::inputs::attention`]'s tests have them; the last weighs the
/// newest 256 places alone.
const MODELS: [(&str, &[u64]); 5] = [
    ("coral/attention", &[1, 32, 8, 128, 1, 0, 0, 0]),
    ("coral/attention", &[1, 16, 2, 256, 1, 0, 0, 0]),
    ("coral/attention", &[1, 8, 1, 256, 1, 0, 0, 0]),
    ("coral/attention-scaled", &[1, 32, 16, 128, 1, 0, 0, 0, 168]),
    (
        "coral/attention-scaled",
        &[1, 32, 16, 128, 2, WINDOW as u64, 0, 0, 168],
    ),
];
const WINDOW: usize = 256;
const LLAMA: usize = 0;
const BEHIND_A_WINDOW: usize = 4;

fn op(model: usize) -> (Op, Attention) {
    let (op, _) = Op::from_attributes(MODELS[model].0, MODELS[model].1).expect("words");
    let Op::Attention(a) = op.clone() else {
        panic!("an attention")
    };
    (op, a)
}

/// How far `got` lies over the rule from the exact value; 1 and less passes.
fn far(model: usize, exact: &Value, got: &[f64]) -> f64 {
    let units = f64::from(rule(MODELS[model].0).expect("a row of the table").units);
    let one = |(i, got): (usize, &f64)| {
        let x = exact.values[i];
        (Elem::Bf16.round(*got) - x).abs() / (units * Elem::Bf16.ulp(x.abs()) + exact.also[i])
    };
    got.iter().enumerate().map(one).fold(0.0, f64::max)
}

/// One row of a set: what it reads at each port, and its exact value.
struct Row {
    model: usize,
    read: Vec<Vec<Vec<f64>>>,
    exact: Value,
}

/// Row `row` of `set`.
fn row_of(model: usize, set: &Set, row: usize, last: usize) -> Row {
    let (op, a) = op(model);
    let width = [None, Some(a.kv_heads * a.dim), Some(a.kv_heads * a.dim)];
    let given = stored(set, last, &width);
    // The rows of one request read the same places: the last one gives them.
    let mut query = set.cases[row].items[0].clone();
    query.truncate(1);
    let of = Set::of(vec![crate::inputs::InputCase::one("q", &[], query)]);
    let mut right = stored(&of, 0, &[None]);
    let seen = given[1].len() - (last - row);
    right.extend([1, 2].map(|port: usize| given[port][..seen].to_vec()));
    let exact = node(&op, &members(&right)).expect("a value");
    Row {
        model,
        read: right,
        exact,
    }
}

/// How far a row lies over the rule where the page of part `e` is that of the part beside for each
/// `e` that `wrong` says; 1 and less passes.
fn over(row: &Row, wrong: &(dyn Fn(usize) -> bool + Sync)) -> f64 {
    let Row {
        model,
        read: right,
        exact,
    } = row;
    let seen = right[1].len();
    let parts = seen.div_ceil(PART);
    let mut taken = right.clone();
    for e in (0..parts).filter(|e| wrong(*e)) {
        let beside = if e + 1 < parts { e + 1 } else { e - 1 };
        for port in [1, 2] {
            for i in (0..PART).filter(|i| (e.max(beside)) * PART + i < seen) {
                taken[port][e * PART + i].clone_from(&right[port][beside * PART + i]);
            }
        }
    }
    far(
        *model,
        exact,
        &node(&op(*model).0, &members(&taken))
            .expect("a value")
            .values,
    )
}

/// The worst of the step's rows.
fn worst(rows: &[Row], wrong: &(dyn Fn(usize) -> bool + Sync)) -> f64 {
    par_map(rows.len(), 1 << 20, &|row| over(&rows[row], wrong))
        .into_iter()
        .fold(0.0, f64::max)
}

/// The `rows` rows of a step's set.
fn rows_of(model: usize, set: &Set, rows: usize) -> Vec<Row> {
    (0..rows)
        .map(|row| row_of(model, set, row, rows - 1))
        .collect()
}

/// `rows` rows of one request, whose last one sees `parts` whole parts.
fn sets(model: usize, rows: usize, parts: usize) -> Vec<Set> {
    let step = Step(
        (0..rows)
            .map(|row| (0, parts * PART - (rows - 1 - row)))
            .collect(),
    );
    attention(MODELS[model].1, &step).expect("rows")
}

/// **Wrong at every part from 200 on but the middle and the last**: rows that look at the ends of
/// the window alone would take such a kernel for right.
#[test]
fn a_page_wrong_in_the_middle_alone_is_refused() {
    let (rows, parts) = (2, 512);
    let sets = sets(LLAMA, rows, parts);
    let middle = |e: usize| e >= 200 && e != parts / 2 && e != parts - 1;
    let [orderly, random, spread] = [0, 1, 2].map(|kind: usize| rows_of(LLAMA, &sets[kind], rows));
    assert!(worst(&spread, &|_| false) <= 0.6, "the right kernel");
    let far = worst(&spread, &middle);
    assert!(far > 10.0, "{far}");
    println!(
        "wrong from part 200 on: orderly {:.2}, random {:.2}, spread {far:.2}",
        worst(&orderly, &middle),
        worst(&random, &middle)
    );
}

/// **One wrong part** is refused where some head looks at it, and passes where none does: the row's
/// name says how many are looked at.
#[test]
fn one_wrong_page_is_refused_where_a_head_looks() {
    let (rows, parts) = (2, 512);
    let all = sets(LLAMA, rows, parts);
    let set = &all[2];
    assert!(
        set.cases[0].name.starts_with("spread, 120 of 512 parts"),
        "{}",
        set.cases[0].name
    );
    // Two heads of each row look at the ends of what it sees, all in parts that others look at too.
    let looked = super::parts(parts, 2 * 30 * rows);
    let asked = rows_of(LLAMA, set, rows);
    for e in looked.iter().copied().step_by(9) {
        let far = worst(&asked, &|x| x == e);
        assert!(far > 10.0, "part {e}: {far}");
    }
    // The page beside is looked at neither: else it stands there twice, and its keys get more
    // weight.
    let free = |e: usize| !looked.contains(&e) && !looked.contains(&(e + 1));
    let unseen = (0..parts - 1)
        .find(|e| free(*e))
        .expect("one that nobody looks at");
    assert!(
        worst(&asked, &|x| x == unseen) <= 1.0,
        "part {unseen} is looked at after all"
    );
}

/// Every part once while there are parts, the ends and both sides of each power of two among the
/// first; what is left lies evenly.
#[test]
fn the_looks_lie_over_the_whole_window() {
    // 16 rows of 32 heads over 131,072 places.
    let all = super::parts(8192, 1024);
    let mut sorted = all.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!((all.len(), sorted.len()), (1024, 1024));
    for k in (0..13).map(|k| 1usize << k) {
        assert!(sorted.contains(&k) && sorted.contains(&(k - 1)), "{k}");
    }
    let gap = sorted.windows(2).map(|w| w[1] - w[0]).max();
    assert!(gap <= Some(10), "{gap:?}");
    // One row of 32 heads has its 64 looks.
    let one = super::parts(8192, 64);
    assert!(one.len() == 64 && [0, 4095, 4096, 8191].iter().all(|e| one.contains(e)));
    // The middle one and the one a third along are among the first of sixteen, whatever the number
    // of parts: half of Qwen3.6 has eight heads.
    for parts in [2048, 3125, 6000, 6250, 8192] {
        let few = super::parts(parts, 16);
        assert!(
            [0, parts / 3, parts / 2, parts - 1]
                .iter()
                .all(|e| few.contains(e)),
            "{parts}: {few:?}"
        );
    }
    for (parts, looks) in [
        (1, 64),
        (2, 64),
        (3, 1),
        (7, 7),
        (100, 64),
        (64, 64),
        (65, 64),
    ] {
        let mut all = super::parts(parts, looks);
        assert_eq!(all.len(), parts.min(looks), "{parts} {looks}");
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), parts.min(looks), "{parts} {looks}: one twice");
        assert!(all.iter().all(|e| *e < parts));
    }
}

/// **The number in the row's name is that of the parts that somebody looks at.** The last part is
/// given to the first row, which does not see it in a step of more than 16 rows of one request:
/// there it is the last rows' own look at their newest place that counts it, and the first row's
/// that counts one more.
#[test]
fn a_part_that_no_row_sees_is_not_counted() {
    let a = op(LLAMA).1;
    for (rows, given, seen) in [
        (1, 60, 60),
        (16, 960, 960),
        (17, 1020, 1021),
        (512, 8192, 8192),
    ] {
        let step = Step((0..rows).map(|row| (0, 131_072 - rows + 1 + row)).collect());
        let requests = crate::inputs::windows::requests(&step, 1, &[2]).expect("requests");
        let looks = Looks::of(&a, &requests[0]);
        assert_eq!(
            (looks.of, looks.parts.len(), looks.count(&a, &requests[0])),
            (8192, given, seen),
            "{rows} rows"
        );
    }
}

/// A row looks at places that it weighs, whatever the step: a prompt, a window that slides, a
/// request of two places, and places before the window that the operator leaves out.
#[test]
fn a_row_looks_at_what_it_weighs() {
    let steps = [
        vec![(0, 5), (0, 6), (0, 7)],
        vec![(0, 32), (0, 32), (0, 32)],
        vec![(0, 1), (0, 2)],
        (1..200).map(|n| (0, n)).collect(),
        (3000..3040).map(|n| (0, n)).collect(),
    ];
    for (model, step) in (0..MODELS.len()).flat_map(|m| steps.iter().map(move |s| (m, s))) {
        let a = op(model).1;
        for request in
            crate::inputs::windows::requests(&Step(step.clone()), 1, &[2]).expect("requests")
        {
            let looks = Looks::of(&a, &request);
            for (row, (_, from, to)) in request.rows.iter().enumerate() {
                let first = if model == BEHIND_A_WINDOW {
                    (*from).max(to.saturating_sub(WINDOW))
                } else {
                    *from
                };
                let mut beyond = 0;
                for h in 0..a.heads {
                    for at in looks.places(&a, &request, row, h) {
                        // One head looks at the place behind the newest too, and one at the place
                        // before the oldest: a kernel must not see them, and they are the
                        // request's.
                        let next_to = at == *to && at < request.places || at + 1 == first;
                        assert!(
                            (first..*to).contains(&at) || next_to,
                            "{at} of {first}..{to}"
                        );
                        beyond += usize::from(next_to);
                    }
                }
                assert!(beyond <= 2, "{beyond} looks beyond");
            }
        }
    }
}

/// **Behind a window the looks lie in it**, though the unit gives every place before it too: each
/// page of the window is looked at, and one wrong page before it is no fault.
#[test]
fn behind_a_window_each_of_its_pages_is_looked_at() {
    let (rows, parts) = (1, 128);
    let set = &sets(BEHIND_A_WINDOW, rows, parts)[2];
    assert!(
        set.cases[0].name.starts_with("spread, 16 of 16 parts"),
        "{}",
        set.cases[0].name
    );
    let asked = rows_of(BEHIND_A_WINDOW, set, rows);
    let far = |e: usize| worst(&asked, &|x| x == e);
    for e in parts - WINDOW / PART..parts {
        assert!(far(e) > 10.0, "part {e}: {}", far(e));
    }
    assert!(far(20) <= 1.0, "a page before the window");
}

/// **A right kernel passes**, one that rounds each weight to bf16 before it multiplies, for every
/// model and from two places on.
#[test]
fn a_right_kernel_passes() {
    for (model, (id, words)) in MODELS.iter().enumerate() {
        let (op, a) = op(model);
        let width = [None, Some(a.kv_heads * a.dim), Some(a.kv_heads * a.dim)];
        for keys in [2, 17, 33, 2000] {
            let set = &attention(words, &Step(vec![(0, keys), (1, keys)])).expect("rows")[2];
            let of: Vec<_> = (0..2).map(|row| stored(set, row, &width)).collect();
            let all: Vec<Operands<'_>> = of.iter().map(|x| Operands(members(x))).collect();
            for (at, x) in all.iter().enumerate() {
                let exact = node(&op, &x.0).expect("a value");
                let items = Items::new(&all, &[0, 1], at, &exact.values).expect("two items");
                let by = attend::weighed(words, &items, &|scores| {
                    let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    scores
                        .iter()
                        .map(|s| Elem::Bf16.round((s - top).exp()))
                        .collect()
                });
                let far = far(model, &exact, &by.expect("weighed"));
                assert!(far <= 0.6, "{id} {words:?}, {keys} places: {far}");
            }
        }
    }
}

/// **A picture that is read one row short is refused**: 256 places at 2,500 of 3,000, by a kernel
/// whose rows leave the picture's last place out, but for the picture's last row and the words.
/// Each of those rows gives that place half of one head's weight, so each of them tells it; and a
/// right kernel stays well inside the rule.
#[test]
fn a_group_one_row_short_is_refused() {
    let words = [1, 16, 8, 128, 0, 0, 0, 0, 168];
    let (id, group) = ("coral/attention-scaled", 2500..2756);
    let (op, _) = Op::from_attributes(id, &words).expect("words");
    let units = f64::from(rule(id).expect("a row of the table").units);
    let set = &attention(&words, &Grouped::of(3000, 500, group.clone(), None)).expect("rows")[2];
    let all = stored(set, 499, &[None, Some(8 * 128), Some(8 * 128)]);
    for row in [0, 1, 100, 254] {
        let mut query = set.cases[row].items[0].clone();
        query.truncate(1);
        let query = Set::of(vec![crate::inputs::InputCase::one("q", &[], query)]);
        let to = |n: usize| {
            let mut read = stored(&query, 0, &[None]);
            read.extend([1, 2].map(|port: usize| all[port][..n].to_vec()));
            node(&op, &members(&read)).expect("a value")
        };
        let (exact, short) = (to(group.end), to(group.end - 1));
        let far = |got: &[f64]| {
            let one = |(i, got): (usize, &f64)| {
                let x = exact.values[i];
                (Elem::Bf16.round(*got) - x).abs()
                    / (units * Elem::Bf16.ulp(x.abs()) + exact.also[i])
            };
            got.iter().enumerate().map(one).fold(0.0, f64::max)
        };
        assert!(
            far(&exact.values) <= 0.6 && far(&short.values) > 10.0,
            "row {row}: {}",
            far(&short.values)
        );
    }
}

/// **A kernel that is one key short or one key too far is refused in each row**, at the newest end
/// and at the oldest, and not in a request's last row alone: 40 rows that end one place behind a
/// page and a tile, as the two kernels of a contract share them, for every model. A right one stays
/// well inside the rule in the same rows. The last row has no place behind its newest one, and a
/// row that sees its request from the first place on has none before it.
#[test]
fn a_row_one_key_off_is_refused_wherever_it_stands() {
    let rows = 40;
    for (model, (id, words)) in MODELS.iter().enumerate() {
        // The operator without its window takes what it is given, so a kernel that sees another
        // window is asked by it.
        let mut whole = words.to_vec();
        (whole[4], whole[5]) = (1, 0);
        let (op, _) = Op::from_attributes(id, &whole).expect("words");
        let a = self::op(model).1;
        let units = f64::from(rule(id).expect("a row of the table").units);
        let step = Step((0..rows).map(|row| (0, 1_025 - (rows - 1 - row))).collect());
        let set = &attention(words, &step).expect("rows")[2];
        let member = a.kv_heads * a.dim;
        let all = stored(set, rows - 1, &[None, Some(member), Some(member)]);
        for row in [0, 1, 22, 23, 38, 39] {
            let mut query = set.cases[row].items[0].clone();
            query.truncate(1);
            let query = Set::of(vec![crate::inputs::InputCase::one("q", &[], query)]);
            let read = stored(&query, 0, &[None]);
            let seen = 1_025 - (rows - 1 - row);
            let from = if model == BEHIND_A_WINDOW {
                seen - WINDOW
            } else {
                0
            };
            let of = |places: std::ops::Range<usize>| {
                let mut read = read.clone();
                read.extend([1, 2].map(|port: usize| all[port][places.clone()].to_vec()));
                node(&op, &members(&read)).expect("a value")
            };
            let exact = of(from..seen);
            let far = |got: &[f64]| {
                let one = |(i, got): (usize, &f64)| {
                    let x = exact.values[i];
                    (Elem::Bf16.round(*got) - x).abs()
                        / (units * Elem::Bf16.ulp(x.abs()) + exact.also[i])
                };
                got.iter().enumerate().map(one).fold(0.0, f64::max)
            };
            assert!(far(&exact.values) <= 0.6, "{id} {words:?}, row {row}");
            let mut wrong = vec![
                ("the newest left out", from..seen - 1),
                ("the oldest left out", from + 1..seen),
            ];
            wrong.extend((seen < 1_025).then(|| ("one behind it seen", from..seen + 1)));
            wrong.extend((from > 0).then(|| ("one before its window seen", from - 1..seen)));
            for (what, places) in wrong {
                let far = far(&of(places).values);
                assert!(far > 10.0, "{id} {words:?}, row {row}, {what}: {far}");
            }
        }
    }
}
