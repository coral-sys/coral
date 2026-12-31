//! The steps that a run takes for a plan whose rows read an auxiliary input of a request.
use super::*;
use value_rows::{taken, ValueRows};

const VALUE: ValueRows = ValueRows(256);
const NO_PART: &str = "the plan has no smaller step with a value and several requests";

/// **Each plan that has room for a smaller step gets one, with a value and several requests, and
/// says no gap**: in the plan of 320 rows, three quarters of the rows are too few for a value, so
/// its smaller step has more.
#[test]
fn a_plan_of_rows_that_read_a_value_has_a_smaller_step() {
    for (rows, less) in [
        (320, 282),
        (384, 288),
        (512, 384),
        (576, 432),
        (704, 528),
        (1024, 768),
        (2048, 1536),
    ] {
        let all = taken(VALUE, (32, rows), true, 16);
        let [(full, gap, _), (part, none, grows), ..] = &all[..] else {
            panic!("{rows} rows: {all:?}")
        };
        assert_eq!(
            (full.requests.len(), full.rows(), *gap),
            (32, rows, None),
            "{full:?}"
        );
        assert_eq!(
            (part.size, part.requests.len(), part.rows()),
            ((32, rows), 24, less),
            "{part:?}"
        );
        assert!(
            none.is_none() && *grows == windows::Longest::EndsInside,
            "{rows} rows: {none:?}"
        );
        for step in [full, part] {
            let holds = |(all, before): &(usize, usize)| VALUE.fit(all - before) > 0;
            assert!(
                step.requests.iter().any(holds),
                "no request of {step:?} has room for a value"
            );
        }
        assert_eq!(all.len(), if rows < 2 * 256 { 3 } else { 4 }, "{all:?}");
    }
}

/// **Each step takes as many pages as its prompts do**: they are given by the prompt as it is laid,
/// which goes on after a value by one token, and a run ends where a step took another number than
/// it counts.
#[test]
fn a_prompt_as_laid_has_the_pages_of_its_step() {
    for (rows, cells) in [320, 384, 512, 576, 704, 1024, 2048]
        .into_iter()
        .flat_map(|rows| [16, 32, 64].map(|cells| (rows, cells)))
    {
        let mut longer = 0;
        for (step, ..) in taken(VALUE, (32, rows), true, cells) {
            let laid = |(all, before): &(usize, usize)| VALUE.laid(*all, *before);
            let pages: usize = step.requests.iter().map(|r| laid(r).div_ceil(cells)).sum();
            assert_eq!(pages, step.pages(cells), "{cells} rows a page: {step:?}");
            longer += step.requests.iter().filter(|r| laid(r) > r.0).count();
        }
        assert_eq!(
            longer,
            if rows < 2 * 256 { 0 } else { 2 },
            "{rows} rows: the two values side by side end their rows"
        );
    }
}

/// **Where none fits the full step says so**: two requests of 260 rows have room for one value and
/// a row beside it, and with a row less they have none. With one row more they have a smaller step.
#[test]
fn a_plan_with_no_room_for_a_smaller_step_says_so() {
    let first = |size, parts| taken(VALUE, size, parts, 16).swap_remove(0);
    assert_eq!(first((2, 260), true).1, Some(NO_PART));
    assert_eq!(first((2, 261), true).1, None);
    assert_eq!(
        first((1, 512), true).1,
        Some(NO_PART),
        "one request has no other beside it"
    );
    assert_eq!(
        first((32, 320), false).1,
        Some("a further step of the plan was left out by --steps")
    );
}
