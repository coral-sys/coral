//! The joins of four H100s: the sum of four parts of a row of 4,096, the words of four shards of
//! 32,320 side by side, the copy of the six experts that GPU 0 chose, and the choice of 512 entries
//! among what each found. At which steps each runs says who asks
//! (`engines/deepseek4/h100-kernels`): no catalog here has them, for the first model on four GPUs,
//! DeepSeek-V4-Flash, whose rows and tokens have these sizes.
use super::*;
use crate::places::PlaceAmong;
use coral_plan_schema::contract_entry::EntryPlace;

entries_of!(sum_join, crate::contracts::rows::collective::sum_join, for p: PlaceAmong<'_>, [1, None, [p]], |at, variant| {
    at.joins_its_parts()?;
    let (live, rows) = at.live("ROWS")?;
    contract::variant(variant, live, rows)
});
entries_of!(
    head_join,
    crate::contracts::rows::collective::head_join,
    for p: [PlaceAmong<'_>; 2],
    [2, Some(true), [p[0]]; 3, Some(false), [p[1]]],
    |at, variant| {
        at.joins_its_parts()?;
        let (emitted, picks) = at.picked(on_picks(variant))?;
        contract::variant(variant, emitted, picks, at.param("rows")?)
    }
);
by_rows!(expert_ids_join, crate::contracts::rows::collective::expert_ids_join, for p: PlaceAmong<'_>, 0, p);
// The draft token of a pass, for the next pass of the same record.
by_rows!(draft_token_join, crate::contracts::rows::collective::draft_token_join, for p: PlaceAmong<'_>, 0, p);
// What every rank found in its part of the index, and the choice among it.
by_rows!(choice_of_parts_join, crate::contracts::rows::collective::choice_of_parts_join, for p: PlaceAmong<'_>, 0, p);

/// The rows of variant `nth` of the two contracts below: they are written for one size of a step
/// each.
const fn of_nth(nth: usize) -> usize {
    512 << nth
}

// The sum of all parts, each row on its owner alone.
entries_of!(
    sum_to_owner_join,
    crate::contracts::rows::collective::sum_to_owner_join,
    for p: [PlaceAmong<'_>; 4],
    [0, None, [p[0]]; 1, None, [p[1]]; 2, None, [p[2]]; 3, None, [p[3]]],
    |at, variant| {
        let (live, rows) = at.live_by("ROWS", of_nth(variant))?;
        contract::variant(variant, live, rows)
    }
);
// The rows of all owners on every GPU: four lines for normed rows, and four for those of the last
// mixing. How many live ones each has is a parameter of its own.
entries_of!(
    gather_rows_join,
    crate::contracts::rows::collective::gather_rows_join,
    for p: [PlaceAmong<'_>; 4],
    [0, None, [p[0]]; 1, None, [p[1]]; 2, None, [p[2]]; 3, None, [p[3]];
     4, None, [p[0]]; 5, None, [p[1]]; 6, None, [p[2]]; 7, None, [p[3]]],
    |at, variant| {
        contract::variant(variant, at.param("c0")?, at.param("c1")?, at.param("c2")?, at.param("c3")?)
    }
);
