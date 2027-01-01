//! **The blocks that the host writes for DeepSeek-V4 over eight chips say what its launches ask**:
//! the plan as one unit, with the contracts that are written for it, and every fact of its launches
//! asked of real steps (`support/steps_facts.rs`). One layer of each kind, steps of 32 and of 1,024
//! rows. No program runs.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::TokenModel;
use coral_planner_lm::plan::Plans;
use coral_test_plans::libraries::{V4Codecs, V4Library};
use coral_test_plans::read::ReadPlans;

#[path = "support/v4_eight_plan.rs"]
#[allow(dead_code, reason = "this test asks for the plans alone")]
mod v4_eight_plan;
use v4_eight_plan::{model, placement, plans_of, read, LONG, LONGEST, STEP};
#[path = "support/v4_eight_real.rs"]
mod v4_eight_real;
use v4_eight_real::{with_contracts, PAGES};
#[path = "support/v4_eight_stand_ins.rs"]
mod v4_eight_stand_ins;
use v4_eight_stand_ins::{catalog, whole_steps};
#[path = "support/written.rs"]
mod written;
#[path = "support/families.rs"]
mod families;
#[path = "support/steps_facts.rs"]
mod steps_facts;
use steps_facts::{serving, Opened, Step};

/// The plans of `m` for steps of `size`, unmerged.
fn plans(m: &TokenModel, size: BatchBucketWire) -> Plans {
    let at = Placement {
        pages: PAGES.to_vec(),
        ..placement()
    };
    let entries = with_contracts(catalog(&at, &[size]), &at);
    plans_of(m, &at, &entries)
}

/// The serving plan of `p`, opened for its writer.
fn opened(p: Plans) -> Opened {
    let p = ReadPlans::from(p);
    let [(q, ..)] = serving(&p)[..] else {
        panic!("one serving plan")
    };
    Opened::of::<V4Library, V4Codecs>(&p, q, 0).expect("the plan opens")
}

/// The step that closes a block of 4 and one of 128, and the one that closes neither, near the
/// start of each text, where no block of either size is closed.
const BOTH: &str = "a block of 4 and one of 128 close";
const NEITHER: &str = "no block closes, and none is closed";

/// Steps with a row a request, each written over the one before it.
fn short_steps() -> Vec<Step> {
    let many: Vec<_> = (0..32).map(|s| (37 * s + s % 3, 1)).collect();
    vec![
        Step::of("the first of an empty store", &[(0, 1)]),
        Step::of("most requests and rows", &many),
        Step::of("one row behind a full step", &[(9, 1)]),
        Step::of(BOTH, &[(127, 1), (255, 1), (126, 1), (130, 1)]),
        Step::of(NEITHER, &[(0, 1), (1, 1), (2, 1)]),
        Step::of(
            "no block closes, in long texts",
            &[(128, 1), (4_097, 1), (24_000, 1)],
        ),
        Step::of("all rows of one request", &[(0, 32)]),
        Step::on_a_kept_prefix("a kept prefix", &[(1_024, 17), (1_024, 15)]),
        Step::of("one row that closes a block of 4", &[(3, 1)]),
        Step::of("one row that closes a block of 128", &[(127, 1)]),
        Step::of("the last row of the longest text", &[(40_959, 1)]),
        Step::of("an empty store again", &[(0, 1)]),
    ]
}

/// Steps with prompts.
fn long_steps() -> Vec<Step> {
    let mut many: Vec<_> = (0..31).map(|s| (37 * s + s % 3, 1)).collect();
    many.push((0, 993));
    vec![
        Step::of("the first of an empty store", &[(0, 200)]),
        Step::of("most requests and rows", &many),
        Step::of("one row behind a full step", &[(9, 1)]),
        Step::of(BOTH, &[(100, 60), (250, 9), (3, 1)]),
        Step::of(NEITHER, &[(0, 3), (1, 2), (2, 1)]),
        Step::of(
            "no block closes, in long texts",
            &[(129, 2), (4_097, 2), (24_000, 3)],
        ),
        Step::of("all rows of one request", &[(0, 1_024)]),
        Step::on_a_kept_prefix("a kept prefix", &[(1_024, 300), (1_024, 40)]),
        Step::of("a prompt of 257 rows", &[(0, 257)]),
        Step::of(
            "a prompt of 257 rows and one row that closes a block of 128",
            &[(127, 1), (0, 257)],
        ),
        Step::of("most groups", &[(5, 257), (70, 257), (900, 257), (11, 1)]),
        Step::of("one row that closes a block of 128", &[(127, 1)]),
        Step::of("the last rows of the longest text", &[(40_900, 60)]),
        Step::of("an empty store again", &[(0, 1)]),
    ]
}

/// Asks the plan `name` of steps of `size`, unmerged and as one unit, every fact at each of
/// `steps` and at steps by dice; and then with the counts of closed blocks of 4 and of 128 planted
/// in one table, where a step that closes both shows it and one that closes neither does not.
fn ask(m: &TokenModel, name: &str, size: BatchBucketWire, steps: &[Step]) {
    let apart = opened(plans(m, size));
    apart
        .ask_all(&format!("{name}, a unit an operator"), steps)
        .unwrap_or_else(|e| panic!("{e}"));
    ask_one_unit(m, name, size, steps);
}

/// The same of the plan as one unit alone, and then the planted table.
fn ask_one_unit(m: &TokenModel, name: &str, size: BatchBucketWire, steps: &[Step]) {
    let all = (size.requests as usize, size.tokens as usize);
    let mut whole = opened(whole_steps(plans(m, size)).plans);
    let of = format!("{name}, merged");
    whole.ask_all(&of, steps).unwrap_or_else(|e| panic!("{e}"));
    whole
        .by_dice(&of, all, LONGEST as usize, 40)
        .unwrap_or_else(|e| panic!("{e}"));
    // Each fact on a table of pages is asked of every step above, and a fault breaks it.
    let (pages, told) = (whole.of_pages(), whole.told_of_pages(&of));
    let told = told.unwrap_or_else(|e| panic!("{e}"));
    println!("PAGES {of}: {} facts, {} broken", pages.len(), told.len());
    assert_eq!(
        pages, told,
        "a fact on a table of pages that no fault breaks"
    );
    assert_eq!(pages.len(), 15);
    let alike = whole.alike(&of, steps).unwrap_or_else(|e| panic!("{e}"));
    // No fact is written in two tables: of such a pair a program may read one and a fault in the
    // other stays unseen.
    let twice = whole.told_twice(&alike);
    println!("TWICE {of}: {twice:?}");
    assert_eq!(twice, [], "one fact, one table");
    // Planted: one more closed block of 4 than there are, for the last row of a step that closes
    // one.
    let both = steps.iter().find(|s| s.name == BOTH).expect("the step");
    let last = both.requests.iter().map(|(_, count)| count).sum::<usize>() - 1;
    let broken = whole.one_too_high("closed_4", last, both);
    let broken = broken.unwrap_or_else(|e| panic!("{e}"));
    for (at, why) in &broken {
        let text = &whole.facts[*at].text;
        println!("PLANTED {of}, a count one too high: fact {at}, {why}: {text}");
        assert!(text.contains("closed_4"), "{text}");
    }
    assert!(
        !broken.is_empty(),
        "a count that is one too high is not seen"
    );
    let changed = whole.plant_one_table(128, 4).expect("the two tables");
    println!("PLANTED {of}: {} facts read the other table", changed.len());
    assert!(!changed.is_empty());
    let broken = |name: &str| {
        let step = steps.iter().find(|s| s.name == name).expect("the step");
        let said = whole.ask(&mut whole.empty(), step).expect("a step");
        said.expect("room").broken
    };
    let (both, neither) = (broken(BOTH), broken(NEITHER));
    for (at, why) in &both {
        println!("PLANTED {of}: fact {at}, {why}: {}", whole.facts[*at].text);
    }
    assert!(!both.is_empty(), "the one table is not seen");
    assert!(both.iter().all(|(at, _)| changed.contains(at)), "{both:?}");
    assert_eq!(neither, [], "no block is closed");
}

#[test]
fn the_facts_hold_on_the_blocks_of_steps_with_a_row_a_request() {
    ask(&model(), "32 rows", STEP, &short_steps());
}

#[test]
fn the_facts_hold_on_the_blocks_of_steps_with_prompts() {
    ask(&model(), "1,024 rows", LONG, &long_steps());
}

/// The published configuration: 43 layers.
const FLASH: &str = include_str!("../../../std/models/configs/deepseek_v4_flash.config.json");

/// **The same of all 43 layers as one unit**, at both sizes side by side: three layers cannot show
/// a number that slips from one layer to the next. To build the plans is nearly all of its time.
#[test]
#[ignore = "minutes: the plans of 43 layers at two sizes; coral-main-daily"]
fn the_facts_hold_on_the_blocks_of_all_layers() {
    let m = read(FLASH);
    std::thread::scope(|s| {
        s.spawn(|| ask_one_unit(&m, "43 layers, 32 rows", STEP, &short_steps()));
        s.spawn(|| ask_one_unit(&m, "43 layers, 1,024 rows", LONG, &long_steps()));
    });
}
