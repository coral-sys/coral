//! **The start of V4's target over all 43 layers, without chips**: what it says of a chip's memory,
//! and its time and memory by part. What the programs need on a chip is what their manifests say.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at the start, and ends it"
)]

#[allow(
    dead_code,
    reason = "of the stand-ins only the merge and the library are asked for here"
)]
#[path = "support/v4_eight_stand_ins.rs"]
mod v4_eight_stand_ins;
#[path = "support/v4_start.rs"]
mod v4_start;
use coral_deepseek4_tpu::PAGES;
use v4_start::{refused, start, Program};

/// The published configuration: 43 layers.
const FLASH: &str = include_str!("../../../std/models/configs/deepseek_v4_flash.config.json");

/// **What the programs need on a chip**, as their manifests say it: the steps of 32 and of 1,024
/// rows, and the head of the second.
const COMPILED: [Program; 3] = [
    Program {
        code: 79_653_376,
        inside: 284_377_088,
    },
    Program {
        code: 127_716_352,
        inside: 483_131_392,
    },
    Program {
        code: 8_001_024,
        inside: 0,
    },
];

/// The bytes of a page on a chip in the two window stores together, as the start says them: each
/// chip has every page whole, and a line counts all eight.
fn window_page(said: &str) -> u64 {
    let of = |store: &str| -> u64 {
        let line = said.lines().find(|l| l.contains(store)).expect("its line");
        let word = line.split(" bytes a GPU").next().expect("its bytes");
        let bytes: u64 = word
            .rsplit(' ')
            .next()
            .and_then(|w| w.parse().ok())
            .expect("a number");
        bytes / PAGES[1] / 8
    };
    of("store 1 keeps") + of("store 2 keeps")
}

/// The bytes that are left on the fullest chip, as the start says them: a chip has what the plans
/// may take and what is kept free beside them. Of the plans' own bytes and of what the programs
/// and the library need, the second is kept free where it is more.
fn left(said: &str) -> u64 {
    let number = |front: &str, back: &str| -> u64 {
        let line = said.lines().find(|l| l.contains(front) && l.contains(back));
        let line = line.unwrap_or_else(|| panic!("no line with {front} and {back}: {said}"));
        let word = line.split(front).nth(1).expect("its front");
        let word = word.split(back).next().expect("its back");
        word.parse().unwrap_or_else(|e| panic!("{word}: {e}"))
    };
    let taken = number("together ", " of ");
    let chip = number(&format!("together {taken} of "), "; ") + number("; ", " more are kept free");
    let beside = number("beside the plans a chip needs ", " bytes");
    chip - taken - beside
}

/// **V4 is let in with as many window pages more as the start says that a chip has room for, and
/// refused with one more.** A page is one of each window store. They are played as so many bytes
/// more of code, since the programs have the number of pages in their texts.
#[test]
#[ignore = "the plans of 43 layers at two sizes take minutes"]
fn all_layers_are_let_in_and_a_window_page_too_many_is_not() -> Result<(), std::io::Error> {
    let said = start(FLASH, COMPILED)?;
    let asked = |g: &[String]| g.iter().any(|g| g.starts_with("stores "));
    assert!(asked(&said.given), "the root was not asked: {}", said.text);
    let (page, left) = (window_page(&said.text), left(&said.text));
    let most = left / page;
    println!("LEFT {left} bytes a chip: {most} pages more in both window stores, of {page}");
    let with = |pages: u64| {
        let [small, mut large, head] = COMPILED;
        large.code += pages * page;
        start(FLASH, [small, large, head])
    };
    let full = with(most)?;
    assert!(
        asked(&full.given),
        "refused with {most} more: {}",
        full.text
    );
    let over = with(most + 1)?;
    assert!(!asked(&over.given), "let in with {} pages more", most + 1);
    assert!(
        over.text
            .contains("code and inner values and the library need"),
        "{}",
        over.text
    );
    let why = refused(FLASH);
    println!("VERIFIER {why:?}");
    assert_eq!(why, None, "the plan verifier");
    Ok(())
}
