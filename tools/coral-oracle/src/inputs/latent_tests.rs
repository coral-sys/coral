//! How far over the one rule each mistake of latent attention lies in these rows, at
//! DeepSeek-V2-Lite's sizes.
use super::*;
use crate::inputs::of;
use crate::inputs::windows::tests::{
    a_prompt_is_given_once, held, members, prompt, stored, Over, Step, RIGHT,
};
use crate::judge::stored::Elem;
use crate::mistakes::latent::{BEFORE_THE_LAST, MISTAKES, MORE, OF_A_LONG_WINDOW};
use crate::mistakes::{Items, Operands};
use crate::oracle::{node, Value};
use crate::policy::rule;

const ID: &str = "coral/mla-attend-latent";
/// 16 heads of 128 and 64 numbers, latents and values of 512 and 128, and the gain.
const WORDS: [u64; 9] = [1, 16, 128, 64, 512, 128, 1_419_538_855_528_081, 1 << 50, 0];
/// The numbers of a member at each port: a latent's and a key's.
const WIDTHS: [Option<usize>; 5] = [None, None, None, Some(512), Some(64)];

fn round(x: Vec<f64>) -> Vec<f64> {
    x.into_iter().map(|x| Elem::Bf16.round(x)).collect()
}

/// **What a right kernel gives** that multiplies the query by the key weight first: that product,
/// each weight and the mean latent are stored in bf16 on the way.
fn right_kernel(a: &LatentAttention, x: &[Vec<Vec<f64>>]) -> Vec<f64> {
    by_scores_of(a, x, &x[3])
}

/// The same, with values of the latents `valued`: those of `x` give the scores.
fn by_scores_of(a: &LatentAttention, x: &[Vec<Vec<f64>>], valued: &[Vec<f64>]) -> Vec<f64> {
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let gain = a.gain_num as f64 / a.gain_den as f64;
    let (scale, made) = (
        gain * gain / ((a.nope + a.rope) as f64).sqrt(),
        a.nope + a.value,
    );
    let mut out = Vec::new();
    for h in 0..a.heads {
        let row = |i: usize| &x[2][0][(h * made + i) * a.latent..][..a.latent];
        let (q, turned) = (
            &x[0][0][h * a.nope..][..a.nope],
            &x[1][0][h * a.rope..][..a.rope],
        );
        let onto = round(
            (0..a.latent)
                .map(|l| (0..a.nope).map(|i| q[i] * row(i)[l]).sum())
                .collect(),
        );
        let scores: Vec<f64> = x[3]
            .iter()
            .zip(&x[4])
            .map(|(c, k)| scale * (dot(&onto, c) + dot(turned, k)))
            .collect();
        let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
        let sum: f64 = weights.iter().sum();
        let mean = |l: usize| {
            valued
                .iter()
                .zip(&weights)
                .map(|(c, w)| Elem::Bf16.round(*w) * c[l])
                .sum::<f64>()
                / sum
        };
        let mean = round((0..a.latent).map(mean).collect());
        out.extend((0..a.value).map(|e| dot(row(a.nope + e), &mean)));
    }
    out
}

/// How far each mistake lies over the rule in the rows of `set`, rows of two requests.
fn over(words: &[u64], set: &Set) -> Over {
    let (op, _) = Op::from_attributes(ID, words).expect("the model's words");
    let Op::AttendLatent(a) = op.clone() else {
        panic!("a latent attention")
    };
    let own: Vec<_> = (0..2).map(|row| stored(set, row, &WIDTHS)).collect();
    // A scale a sixteenth larger is a query a sixteenth larger.
    let mut larger = own.clone();
    larger
        .iter_mut()
        .flat_map(|x| &mut x[..2])
        .flatten()
        .flatten()
        .for_each(|x| *x *= 1.0625);
    let all: Vec<Operands<'_>> = own.iter().map(|x| Operands(members(x))).collect();
    let right: Vec<Value> = all
        .iter()
        .map(|x| node(&op, &x.0).expect("a value"))
        .collect();
    let units = f64::from(rule(ID).expect("a row of the table").units);
    let mut out = Over::default();
    for (at, exact) in right.iter().enumerate() {
        let mut take = |name: &str, got: &[f64]| {
            let one = |(i, got): (usize, &f64)| {
                let x = exact.values[i];
                (Elem::Bf16.round(*got) - x).abs()
                    / (units * Elem::Bf16.ulp(x.abs()) + exact.also[i])
            };
            out.take(name, got.iter().enumerate().map(one).fold(0.0, f64::max));
        };
        let items = Items::new(&all, &[0, 1], at, &exact.values).expect("two items");
        for m in MISTAKES.iter().chain(MORE) {
            if let Ok(wrong) = (m.wrong)(words, &items) {
                take(m.name, &wrong);
            }
        }
        take(
            "scale-a-sixteenth-larger",
            &node(&op, &members(&larger[at])).expect("a value").values,
        );
        for h in 0..a.heads {
            let of = |(i, x): (usize, &f64)| if i / a.value == h { 1.05 * x } else { *x };
            let wrong: Vec<f64> = exact.values.iter().enumerate().map(of).collect();
            take(&format!("head-{h}-a-twentieth-larger"), &wrong);
        }
        take(RIGHT, &right_kernel(&a, &own[at]));
    }
    out
}

/// Each kind of numbers is needed: alone, it lets some mistake pass at one of these lengths.
#[test]
fn the_two_kinds_of_numbers_show_every_mistake() {
    let (mut open, mut least) = (Vec::new(), [Over::default(), Over::default()]);
    for places in [2, 17, 33, 70, 150, 700, 2000] {
        let sets = of(ID, &WORDS, &Step(vec![(0, places), (1, places)])).expect("rows");
        let kinds = [0, 1].map(|kind| over(&WORDS, &sets[kind]));
        open.extend(held(
            &format!("latent {places}"),
            [ORDERLY, RANDOM],
            &kinds,
            &mut least,
        ));
    }
    for (kind, least) in ["orderly", "random"].iter().zip(&least) {
        for (name, (low, _)) in least
            .0
            .iter()
            .filter(|(name, _)| !name.starts_with("head-"))
        {
            println!("least {kind} {name}: {low:.2}");
        }
        assert!(
            least
                .0
                .iter()
                .any(|(name, (low, _))| name != RIGHT && *low <= 1.0),
            "{kind}: enough alone"
        );
    }
    let named = |name: &str| ORDERLY.contains(&name) || RANDOM.contains(&name);
    open.extend(
        MISTAKES
            .iter()
            .filter(|m| !named(m.name))
            .map(|m| format!("no row names {}", m.name)),
    );
    assert!(open.is_empty(), "{}", open.join("\n"));
}

/// **A kernel that keeps the weighted sum of the latents in 16 bits (f16) overflows in the row of
/// the largest numbers, and in no other**; a right one, which stores what it has on the way in
/// bf16, is well inside the rule there. Every score has more than a prompt gives, and less than
/// what our kernels are taken to be right for.
#[test]
fn the_largest_numbers_show_a_sum_kept_in_16_bits() {
    let (Op::AttendLatent(a), _) = Op::from_attributes(ID, &WORDS).expect("words") else {
        panic!("a latent attention")
    };
    let gain = a.gain_num as f64 / a.gain_den as f64;
    let scale = gain * gain / ((a.nope + a.rope) as f64).sqrt();
    for places in [2, 33, 700] {
        let sets = of(ID, &WORDS, &Step(vec![(0, places), (1, places)])).expect("rows");
        for (at, set) in sets.iter().enumerate() {
            let is_large = at + 1 == sets.len();
            assert_eq!(set.cases[0].name.starts_with("large, "), is_large);
            let right = over(&WORDS, set).0[RIGHT].1;
            assert!(
                right <= 0.6,
                "{places} places, {}: a right kernel at {right:.2} of the rule",
                set.cases[0].name
            );
            let x = stored(set, 0, &WIDTHS);
            // The newest place has weight 1 or next to it, so a sum that begins with it has its
            // latent at the least.
            let most = x[3].iter().flatten().fold(0f64, |m, x| m.max(x.abs()));
            assert_eq!(
                most >= 65_520.0,
                is_large,
                "{places} places: a latent of {most}"
            );
            if is_large {
                let own = |k: &Vec<f64>| scale * x[1][0][a.rope - 1] * k[a.rope - 1];
                let most = x[4].iter().map(own).fold(0.0, f64::max);
                println!("{places} places: {most:.0} beside each score, a right kernel at {right:.2} of the rule");
                assert!(
                    (7_068.0..7_230.0).contains(&most),
                    "{most} beside each score"
                );
            }
        }
    }
}

/// **And over a long window**, by two heads. Over 2,000 places these rows give weight to 2,000
/// alone. Rows that spread weight over all places would let the newest place and the weight read by
/// columns lie under the rule from 32,768 places on.
#[test]
fn a_long_window_shows_every_mistake() {
    let mut words = WORDS;
    words[1] = 2;
    let places = 20_000;
    let sets = of(ID, &words, &Step(vec![(0, places), (1, places)])).expect("rows");
    let name = &sets[0].cases[0].name;
    assert!(
        name.starts_with("orderly, 20") && name.contains(" of 20000 places have weight"),
        "{name}"
    );
    let kinds = [0, 1].map(|kind| over(&words, &sets[kind]));
    let mut least = [Over::default(), Over::default()];
    let open = held(
        &format!("latent {places}"),
        [ORDERLY, RANDOM],
        &kinds,
        &mut least,
    );
    for (kind, least) in ["orderly", "random"].iter().zip(&least) {
        for (name, (low, _)) in &least.0 {
            println!("LONG latent, {places} places, {kind} {name}: {low:.2}");
        }
    }
    assert!(open.is_empty(), "{}", open.join("\n"));
}

/// **What has no weight weighs next to nothing, in every head of every row**: the places that are
/// not heard have less than a thousandth of a head's weight together, by the scores of the part
/// with position. Of those every sixteenth is asked, and counts for sixteen. A head whose own draw
/// has a sum below 0 would weigh them most, if the draw counted.
#[test]
fn a_place_without_weight_has_none_in_the_longest_window() {
    let (places, heard) = (163_840, heard(163_840));
    assert!((1900..2200).contains(&heard.iter().filter(|heard| **heard).count()));
    // DeepSeek-V2-Lite's heads in a step of many rows, and the 128 heads of a larger model. The
    // latents are not read here, so they are short.
    for (heads, rows) in [(16, 32), (128, 1)] {
        let mut words = WORDS;
        (words[1], words[4]) = (heads, 4);
        let (Op::AttendLatent(a), _) = Op::from_attributes(ID, &words).expect("words") else {
            panic!("a latent attention")
        };
        let gain = a.gain_num as f64 / a.gain_den as f64;
        let scale = gain * gain / ((a.nope + a.rope) as f64).sqrt();
        for make in [followed, random] {
            let x = make(&a, 0, places, rows, SEED);
            let numbers = |of: &EvenRows, from, to| {
                if let PortNumbers::Of(x) = of.part(from, to) {
                    x
                } else {
                    panic!("numbers")
                }
            };
            let (with, keys) = (numbers(&x.with, 0, rows), numbers(&x.keys, 0, places));
            let asked = |of: bool| {
                let all = (0..places).filter(|j| heard[*j] == of);
                all.step_by(if of { 1 } else { 16 }).collect::<Vec<usize>>()
            };
            let (loud, silent) = (asked(true), asked(false));
            for (h, q) in with.chunks(a.rope).enumerate() {
                let one = |j: &usize| {
                    let key = &keys[j * a.rope..][..a.rope];
                    (scale * key.iter().zip(q).map(|(k, q)| k * q).sum::<f64>()).exp()
                };
                let (all, none) = (
                    loud.iter().map(one).sum::<f64>(),
                    16.0 * silent.iter().map(one).sum::<f64>(),
                );
                assert!(
                    none < 1e-3 * all,
                    "head {h}: the places without weight have {none} beside {all}"
                );
            }
        }
    }
}

#[test]
fn the_cases_of_a_prompt_hold_the_same_latents() {
    for set in of(ID, &WORDS, &prompt()).expect("rows") {
        a_prompt_is_given_once(&set, &WIDTHS, [3, 4], &[0, 1]);
    }
}

/// How far `got` lies from `exact` beside what the one rule allows, at the number that is farthest
/// off.
fn far(exact: &Value, got: &[f64]) -> f64 {
    let units = f64::from(rule(ID).expect("a row of the table").units);
    let one = |(i, got): (usize, &f64)| {
        let x = exact.values[i];
        (Elem::Bf16.round(*got) - x).abs() / (units * Elem::Bf16.ulp(x.abs()) + exact.also[i])
    };
    got.iter().enumerate().map(one).fold(0.0, f64::max)
}

/// The rows that look at two places each, in a step of `rows` rows of one request of `places`: what
/// row `row` reads, stored.
fn looking(rows: usize, places: usize, asked: &[usize]) -> Vec<Vec<Vec<Vec<f64>>>> {
    let step = Step(
        (0..rows)
            .map(|row| (0, places - (rows - 1 - row)))
            .collect(),
    );
    let set = &of(ID, &WORDS, &step).expect("rows")[2];
    assert!(
        set.cases[0].name.starts_with("spread, "),
        "{}",
        set.cases[0].name
    );
    let all = stored(set, rows - 1, &WIDTHS);
    let one = |row: &usize| {
        let mut x = all.clone();
        for port in [0, 1] {
            let PortNumbers::Of(q) = &set.cases[*row].items[0][port] else {
                panic!("a query")
            };
            x[port] = vec![round(q.clone())];
        }
        x
    };
    asked.iter().map(one).collect()
}

/// **A kernel that is one place short or one too far is refused in each row**, and not in a
/// request's last row alone: 40 rows that end one place behind a page. A right one stays inside the
/// rule in the same rows.
#[test]
fn a_row_one_place_off_is_refused_wherever_it_stands() {
    let (Op::AttendLatent(a), _) = Op::from_attributes(ID, &WORDS).expect("words") else {
        panic!("a latent attention")
    };
    let (op, rows, places) = (Op::AttendLatent(a), 40, 1_025);
    let asked = [0, 1, 22, 23, 38, 39];
    for (row, x) in asked.iter().zip(looking(rows, places, &asked)) {
        let seen = places - (rows - 1 - row);
        let of = |from: usize, to: usize| {
            let mut read = x.clone();
            for port in [3, 4] {
                read[port] = x[port][from..to].to_vec();
            }
            read
        };
        let exact = node(&op, &members(&of(0, seen))).expect("a value");
        let right = far(&exact, &right_kernel(&a, &of(0, seen)));
        println!("latent, row {row}: a right kernel at {right:.2} of the rule");
        assert!(right <= 0.6, "row {row}: a right kernel at {right:.2}");
        let mut wrong = vec![
            ("the newest left out", 0, seen - 1),
            ("the oldest left out", 1, seen),
        ];
        wrong.extend((seen < places).then_some(("one behind it seen", 0, seen + 1)));
        for (what, from, to) in wrong {
            let off = far(
                &exact,
                &node(&op, &members(&of(from, to))).expect("a value").values,
            );
            println!("latent, row {row}, {what}: {off:.1}");
            assert!(off > 10.0, "row {row}, {what}: {off}");
        }
    }
}

/// How far over the rule a wrong page has to lie.
const TOLD: f64 = 10.0;

/// **One wrong page is refused wherever it lies**, of the latents, of the keys, and of the latents
/// that the scores alone are made of: each page of 1,025 places is exchanged with the next one, and
/// some of 40 rows tells it.
#[test]
fn a_wrong_page_is_refused_wherever_it_lies() {
    let (Op::AttendLatent(a), _) = Op::from_attributes(ID, &WORDS).expect("words") else {
        panic!("a latent attention")
    };
    let (op, rows, places, page) = (Op::AttendLatent(a), 40, 1_025, 16);
    let asked: Vec<usize> = (0..rows).step_by(3).collect();
    let all = looking(rows, places, &asked);
    let seen = |i: usize| places - (rows - 1 - asked[i]);
    let cut = |i: usize, x: &[Vec<Vec<f64>>]| {
        let mut read = x.to_vec();
        for port in [3, 4] {
            read[port].truncate(seen(i));
        }
        read
    };
    let exact: Vec<Value> = (0..all.len())
        .map(|i| node(&op, &members(&cut(i, &all[i]))).expect("a value"))
        .collect();
    // What a kernel gives whose scores read the latents `scored`, and its values those of `x`.
    let apart = |x: &[Vec<Vec<f64>>], scored: &[Vec<f64>]| {
        let mut both = x.to_vec();
        both[3] = scored.to_vec();
        by_scores_of(&a, &both, &x[3])
    };
    // The last whole pages end where the first row still sees them.
    let pages = (places - rows) / page - 1;
    let told = |p: usize| -> [f64; 3] {
        let mut most = [0f64; 3];
        for (i, x) in all.iter().enumerate() {
            // Each until a row tells it.
            if most.iter().all(|x| *x > TOLD) {
                break;
            }
            let exchanged = |port: usize| {
                let mut of = x[port].clone();
                for t in p * page..(p + 1) * page {
                    of.swap(t, t + page);
                }
                of
            };
            let (latents, keys) = (exchanged(3), exchanged(4));
            let mut wrong = [x.clone(), x.clone()];
            wrong[0][3].clone_from(&latents);
            wrong[1][4].clone_from(&keys);
            for (most, wrong) in most.iter_mut().zip(&wrong).filter(|x| *x.0 <= TOLD) {
                let got = node(&op, &members(&cut(i, wrong))).expect("a value");
                *most = most.max(far(&exact[i], &got.values));
            }
            if most[2] <= TOLD {
                let mut scored = latents;
                scored.truncate(seen(i));
                most[2] = most[2].max(far(&exact[i], &apart(&cut(i, x), &scored)));
            }
        }
        most
    };
    let of_pages = crate::oracle::par_map(pages, 1 << 20, &told);
    let least = of_pages
        .iter()
        .flatten()
        .copied()
        .fold(f64::INFINITY, f64::min);
    println!("latent, {pages} pages, each exchanged in three ways: {least:.1} times over the rule at the least");
    let open: Vec<String> = of_pages
        .iter()
        .enumerate()
        .filter(|(_, most)| most.iter().any(|x| *x <= TOLD))
        .map(|(p, most)| format!("page {p}: {most:?}"))
        .collect();
    assert!(open.is_empty(), "{}", open.join("\n"));
}

/// How far each mistake that only some steps show lies over the rule in rows of the kind `kind`, by
/// its name and the row: the last three rows of one text of 1,100 places.
fn in_a_text(kind: usize) -> Vec<(&'static str, usize, f64)> {
    let (op, _) = Op::from_attributes(ID, &WORDS).expect("words");
    let (rows, places) = (3, 1_100);
    let step = Step(
        (0..rows)
            .map(|row| (0, places - (rows - 1 - row)))
            .collect(),
    );
    let set = &of(ID, &WORDS, &step).expect("rows")[kind];
    let last = stored(set, rows - 1, &WIDTHS);
    let read = |row: usize| {
        let mut x = last.clone();
        for port in [0, 1] {
            let PortNumbers::Of(q) = &set.cases[row].items[0][port] else {
                panic!("a query")
            };
            x[port] = vec![round(q.clone())];
        }
        for port in [3, 4] {
            x[port].truncate(places - (rows - 1 - row));
        }
        x
    };
    let own: Vec<_> = (0..rows).map(read).collect();
    let all: Vec<Operands<'_>> = own.iter().map(|x| Operands(members(x))).collect();
    let mut out = Vec::new();
    for (at, x) in all.iter().enumerate() {
        let exact = node(&op, &x.0).expect("a value");
        let items = Items::new(&all, &[0, 1, 2], at, &exact.values).expect("three items");
        for m in BEFORE_THE_LAST.iter().chain(OF_A_LONG_WINDOW) {
            let wrong = (m.wrong)(&WORDS, &items).expect("a wrong result");
            out.push((m.name, at, far(&exact, &wrong)));
        }
    }
    out
}

/// **Each mistake that only a long text shows is refused in each of its rows by the numbers that
/// look at two places**, and the orderly, the random and the large numbers do not do that: of a
/// place too few or too many at an end there is a row in which all three let it pass. A wrong page
/// in the middle shows there just over the limit, or not. In a text's last row the first two are no
/// mistakes.
#[test]
fn what_a_long_text_shows_each_row_that_looks_shows() {
    let kinds = [0, 1, 2, 3].map(in_a_text);
    let lies = |kind: usize, name: &str, rows: std::ops::Range<usize>| -> Vec<f64> {
        let of = |x: &&(&str, usize, f64)| x.0 == name && rows.contains(&x.1);
        kinds[kind].iter().filter(of).map(|x| x.2).collect()
    };
    let most = |all: Vec<f64>| all.into_iter().fold(0.0, f64::max);
    let mut open = Vec::new();
    for (name, rows) in BEFORE_THE_LAST
        .iter()
        .map(|m| (m.name, 0..2))
        .chain(OF_A_LONG_WINDOW.iter().map(|m| (m.name, 0..3)))
    {
        assert!(LOOKED_AT.contains(&name), "no row names {name}");
        let least = lies(2, name, rows.clone())
            .into_iter()
            .fold(f64::INFINITY, f64::min);
        // By row, how far it lies over at the most in the other three.
        let others: Vec<f64> = rows
            .clone()
            .map(|row| {
                most(
                    [0, 1, 3]
                        .map(|kind| most(lies(kind, name, row..row + 1)))
                        .to_vec(),
                )
            })
            .collect();
        println!("latent, {name}: {least:.1} at the least where two places are looked at, {others:.2?} by row at the most in the other numbers");
        if least <= 10.0 {
            open.push(format!("{name}: {least:.2} where it is looked at"));
        }
        let at_an_end = !name.starts_with("middle-page");
        if at_an_end && others.iter().all(|x| *x > 1.0) {
            open.push(format!(
                "{name}: the other numbers show it in each row: {others:.2?}"
            ));
        }
    }
    for name in BEFORE_THE_LAST.iter().map(|m| m.name) {
        let last = most(lies(2, name, 2..3));
        assert!(last <= 1.0, "{name} in the text's last row: {last}");
    }
    assert!(open.is_empty(), "{}", open.join("\n"));
}
