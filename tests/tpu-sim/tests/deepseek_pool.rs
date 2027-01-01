//! **The chips' parts of each pool, read back and put side by side, have what the separate program
//! says and nothing else.** One request has a prompt of two steps, 40 words, and 8 words behind it.
//! Then every position that it has holds its latent and its turned key, in each layer, on the chip
//! that has its page and on no other, and its pages lie on several chips.
//! The numbers that are left free behind them, and every position that nobody has, are the
//! not-a-numbers that the chips had there from the start: no program wrote them, and the words were
//! right, so none hung on them.
//!
//! **How near is near enough** is said before any server is asked, by the rule of
//! `coral_tpu_sim::sure`: 8 times the root of the mean square of what rounding does to these
//! numbers in the separate program.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_tpu_sim::chips::{said, EmittedPrograms};
use coral_tpu_sim::client::start_for;
use coral_tpu_sim::deepseek::contracts::POOL;
use coral_tpu_sim::deepseek::model::positions;
use coral_tpu_sim::deepseek::{WholeDeepSeek as Model, PAGE, PAGES};
use coral_tpu_sim::model::prompt;
use coral_tpu_sim::sure::{Sure, LEAD};
use coral_tpu_sim::telling::HeldPool;
use coral_tpu_sim::texts::CHIPS;
use std::collections::BTreeSet;

const LAYERS: usize = 3;
const WORDS: usize = 8;
/// The numbers of a position that are written: the latent's, then the key's.
const WRITTEN: usize = POOL.LATENT + POOL.ROPE;
/// The bits of a number that nobody wrote.
const UNWRITTEN: u16 = 0x7FC0;

/// The numbers of position `i` of page `page`.
fn position(pool: &HeldPool, page: usize, i: usize) -> &[u16] {
    &pool.numbers[(page * PAGE + i) * POOL.CELL..][..POOL.CELL]
}

fn number(bits: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(bits) << 16))
}

/// How far the pool's positions of the pages `at`, in the order of the text, are from `want`.
fn farthest(pool: &HeldPool, at: &[usize], want: &[Vec<f64>]) -> f64 {
    let each = want.iter().enumerate().map(|(place, want)| {
        let has = position(pool, at[place / PAGE], place % PAGE);
        let off = has.iter().zip(want).map(|(x, y)| (number(*x) - y).abs());
        off.fold(0.0, f64::max)
    });
    each.fold(0.0, f64::max)
}

/// The least distance at which rounding does not explain a number, for one layer.
fn limit(plain: &[Vec<f64>], rounded: &[Vec<f64>]) -> f64 {
    let pairs = plain.concat().into_iter().zip(rounded.concat());
    let squares: Vec<f64> = pairs.map(|(a, b)| (a - b).powi(2)).collect();
    LEAD * (squares.iter().sum::<f64>() / squares.len() as f64).sqrt()
}

/// The pages that a request with these positions has in `pool`, in the order of its text: of each
/// written page the nearest place in the text.
fn pages_of(pool: &HeldPool, want: &[Vec<f64>]) -> Vec<usize> {
    let written = (0..PAGES).filter(|p| position(pool, *p, 0)[0] != UNWRITTEN);
    let written: Vec<usize> = written.collect();
    let places = want.len().div_ceil(PAGE);
    assert_eq!(written.len(), places, "the pages of one request");
    let nearest = |n: usize| {
        let own = &want[n * PAGE..want.len().min((n + 1) * PAGE)];
        let off = |p: usize| farthest(pool, &[p], own);
        let mut all = written.clone();
        all.sort_by(|a, b| off(*a).total_cmp(&off(*b)));
        all[0]
    };
    (0..places).map(nearest).collect()
}

#[test]
fn the_chips_parts_have_the_latents_and_the_turned_keys() {
    let one = (0..4_000)
        .find_map(|s| Sure::by::<Model>(prompt(s, 40), WORDS).ok())
        .expect("a prompt that may be asked");
    // The last word of an answer takes no place.
    let text = [&one.prompt[..], &one.words[..WORDS - 1]].concat();
    let [plain, rounded] = [false, true].map(|rounds| positions(rounds, &text));
    let limits: Vec<f64> = (0..LAYERS).map(|l| limit(&plain[l], &rounded[l])).collect();
    println!("limits {limits:?}, a layer each");

    let server = start_for::<Model, EmittedPrograms>("pool").unwrap_or_else(|e| panic!("{e:#?}"));
    server.right(std::slice::from_ref(&one));
    let (code, lines) = server.ended();
    assert_eq!(code, 0, "{lines:#?}");
    let pools = said::<EmittedPrograms>().pools();
    assert_eq!(pools.len(), LAYERS * CHIPS as usize);
    // Each chip's parts were let go in one order of the layers.
    let own = |chip: usize| -> Vec<&HeldPool> { pools.iter().filter(|p| p.chip == chip).collect() };
    let parts: Vec<Vec<&HeldPool>> = (0..CHIPS as usize).map(own).collect();
    let part = PAGES / CHIPS as usize;
    let long = part * PAGE * POOL.CELL;
    assert!(parts
        .iter()
        .all(|p| p.len() == LAYERS && p.iter().all(|p| p.numbers.len() == long)));
    let whole = |n: usize| HeldPool {
        chip: 0,
        numbers: parts.iter().flat_map(|p| p[n].numbers.clone()).collect(),
    };
    let wholes: Vec<HeldPool> = (0..LAYERS).map(whole).collect();

    // Which layer a pool is of, and which pages the request had.
    let mut held = 0;
    let mut pages: Option<Vec<usize>> = None;
    for (layer, want) in rounded.iter().enumerate() {
        let far = |p: &HeldPool| farthest(p, &pages_of(p, want), want);
        let mut of: Vec<&HeldPool> = wholes.iter().collect();
        of.sort_by(|a, b| far(a).total_cmp(&far(b)));
        let (pool, others) = (of[0], &of[1..]);
        let at = pages_of(pool, want);
        println!(
            "layer {layer}: the farthest number is off by {}, those of the other layers by {:?}; pages {at:?}",
            far(pool),
            others.iter().map(|p| far(p)).collect::<Vec<_>>()
        );
        assert!(far(pool) <= limits[layer], "layer {layer}");
        // The rule tells layers apart, so a pool of another layer would be seen.
        assert!(others.iter().all(|p| far(p) > limits[layer]));
        assert_eq!(*pages.get_or_insert(at.clone()), at, "one table for all");
        // Two parts exchanged, as if the key stood where the latent is.
        let turned: Vec<Vec<f64>> = want
            .iter()
            .map(|w| [&w[POOL.LATENT..], &w[..POOL.LATENT]].concat())
            .collect();
        assert!(farthest(pool, &at, &turned) > limits[layer]);
        let on: BTreeSet<usize> = at.iter().map(|p| p / part).collect();
        println!("layer {layer}: its pages lie on chips {on:?}");
        assert!(on.len() > 1, "all pages lie on one chip");
        // What nobody wrote: the free numbers of every position, and all else.
        for page in 0..PAGES {
            let place = at.iter().position(|p| *p == page).map(|n| n * PAGE);
            for i in 0..PAGE {
                let numbers = position(pool, page, i);
                let taken = place.is_some_and(|p| p + i < text.len());
                let from = if taken { WRITTEN } else { 0 };
                assert!(
                    numbers[from..].iter().all(|x| *x == UNWRITTEN),
                    "layer {layer}, page {page}, position {i}: {numbers:x?}"
                );
                held += from;
            }
        }
    }
    println!(
        "{held} numbers of {} positions in {LAYERS} layers held, on {CHIPS} chips",
        text.len()
    );
    assert_eq!(held, LAYERS * text.len() * WRITTEN);
}
