//! **What long prompts leave behind the window is given back beside a request that writes with
//! draft tokens**, in the engine's own session on the CPU backend ([`crate::cpu_session`]) with a
//! prefix cache.
//!
//! **A test run, not verified**: the declarations of its kernels are made up.
use crate::session::{all, beside_a_cache};
use coral_test_plans::gemma3::{PAGES, PAGE_ROWS};

/// The rows of a page.
const CELLS: u32 = PAGE_ROWS as u32;
/// The steps that a windowed layer reads, the row's own among them.
const STEPS: u32 = 3;
/// The number of the store behind the window, beside a cache.
const WINDOWED: usize = 1;
/// The records, and the tokens that the one who writes asks for: four in each record, and one
/// behind its prompt.
const RECORDS: u32 = 10;
const WRITES: u32 = 4 * RECORDS + 4;

/// **Two long prompts are read by turns beside one that writes**, whose last token and three right
/// draft tokens fill a page in each record. The step of that page is known with the record's
/// verdict alone, so as the record comes back a page waits for the cache, and nothing behind any
/// window may leave. It is offered behind each second record, and then both prompts hold the pages
/// that their next step reads, and no other: also the one that had no row in the record before.
#[test]
fn long_prompts_give_their_old_pages_back_beside_one_that_writes_with_draft_tokens() {
    let (first, long) = (all()[0].prompt.clone(), all()[5].prompt.clone());
    let mut answer = vec![];
    beside_a_cache([PAGES; 2], |mut live| {
        let mut alone = [live.admit(&first, WRITES)];
        live.whole(&mut alone, CELLS)
            .unwrap_or_else(|e| panic!("alone: {e}"));
        answer = alone[0].heard().0;
        live.close();
    });
    assert_eq!(answer.len(), WRITES as usize);
    beside_a_cache([PAGES; 2], |mut live| {
        // Prompts of whole pages that go on behind the last record, each with a beginning of its
        // own.
        let prompt = |from: usize| {
            long.iter()
                .cycle()
                .skip(from)
                .take((CELLS * RECORDS) as usize)
                .copied()
                .collect()
        };
        let prompts: [Vec<u32>; 2] = [prompt(0), prompt(1)];
        assert_ne!(prompts[0][..CELLS as usize], prompts[1][..CELLS as usize]);
        let mut cs = [
            live.admit(&first, WRITES),
            live.admit(&prompts[0], 1),
            live.admit(&prompts[1], 1),
        ];
        let row = live.row(&cs[0], CELLS);
        live.send(&mut cs, &[0], &[row])
            .unwrap_or_else(|e| panic!("its prompt: {e}"));
        let mut read = [0; 2];
        for record in 0..RECORDS {
            let (reads, told) = (record as usize % 2, 1 + 4 * record as usize);
            let rows = [
                live.row_with_drafts(&cs[0], 1, &answer[told..told + 3]),
                live.row(&cs[1 + reads], CELLS),
            ];
            live.send(&mut cs, &[0, 1 + reads], &rows)
                .unwrap_or_else(|e| panic!("record {record}: {e}"));
            read[reads] += CELLS;
            if reads == 0 {
                continue;
            }
            assert!(
                live.offer() > 0,
                "no page waited behind record {record}: this asks nothing"
            );
            let holds = [1, 2].map(|c| live.pages_of(&cs[c], WINDOWED));
            // The next step reads the rows of the last `STEPS - 1` places.
            let needs =
                read.map(|place| (place.div_ceil(CELLS) - (place + 1 - STEPS) / CELLS) as usize);
            assert_eq!(
                holds, needs,
                "the pages behind the window that the prompts hold behind record {record}"
            );
        }
        let told = 1 + 4 * RECORDS as usize;
        assert_eq!(
            cs[0].heard(),
            (answer[..told].to_vec(), false),
            "all draft tokens were right"
        );
        for c in &mut cs {
            live.cancel(c).unwrap_or_else(|e| panic!("{e}"));
        }
        live.nothing_is_lost().unwrap_or_else(|e| panic!("{e}"));
        live.close();
    });
}
