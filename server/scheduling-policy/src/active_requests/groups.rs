//! **A step that works on its prompts in groups of rows** ([`RowListsWire`]). A kernel may read a
//! request's pages once for a run of its rows and not once a row, and a compiled program has room
//! for a fixed number of such runs. So a step may have fewer prompt tokens than its size: those
//! that would need one group more wait for the next step.
//!
//! The session counts the entries of each list again and refuses a step with too many, so nothing
//! rests on the count here. `tests/plans/tests/row_lists.rs` holds it against the session's own.
use super::RequestAsk;
use crate::Knobs;
use coral_runtime_requests::RowListsWire;

/// **How many groups a request with so many rows in a step needs.** This line repeats the session's
/// `count_entries` for `EntryList::Groups` (`coral-runtime-table-checks`, `kept_block/entries.rs`),
/// which no crate of the server may call. Who changes one of them changes both: the test
/// `the_batcher_repeats_count_entries` (`tests/plans/tests/row_lists.rs`) holds them together.
pub fn groups_needed(l: &RowListsWire, rows: u32) -> u32 {
    if rows <= l.small {
        0
    } else {
        rows.div_ceil(l.rows.max(1))
    }
}

/// **Whether a scheduler can go by `l`**, for steps of `steps` rows.
///
/// # Errors
/// - All groups together hold no whole step. If they do, [`keep_to_groups`] never cuts the first
///   prompt that a step was dealt, so somebody always goes on and each request is the first at some
///   time.
/// - A request that is only decoding needs a group: then some that decode would have to wait.
///
/// That each request of a step has a place in the list of small ones is not asked here: the session
/// does not open a plan where one can lack it.
pub fn check_row_lists(l: &RowListsWire, steps: u64) -> Result<(), String> {
    if l.rows == 0 || u64::from(l.groups) * u64::from(l.rows) < steps {
        return Err(format!(
            "its groups hold no whole step of {steps} rows: {l:?}"
        ));
    }
    if l.small == 0 {
        return Err(format!("a request that has one row needs a group: {l:?}"));
    }
    Ok(())
}

/// **Cuts what a step was dealt to what its groups hold.** `dealt[i]` are the rows of request `i`,
/// `request(i)`, in the order in which they go. The first whose rows need more groups than are left
/// gets a smaller piece, cut where any piece may be, or none; those behind it get what is left
/// then, and a request with few rows always keeps them. Nothing is ever added.
pub fn keep_to_groups<'a>(
    l: &RowListsWire,
    dealt: &mut [u32],
    request: impl Fn(usize) -> RequestAsk<'a>,
    k: Knobs,
) {
    let mut left = l.groups;
    for (i, rows) in dealt.iter_mut().enumerate() {
        if groups_needed(l, *rows) > left {
            *rows = request(i).piece(left.saturating_mul(l.rows), k);
        }
        left = left.saturating_sub(groups_needed(l, *rows));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const V4: RowListsWire = RowListsWire {
        groups: 6,
        rows: 256,
        small: 1,
        small_requests: 32,
    };

    fn knobs(grain: u32) -> Knobs {
        Knobs {
            chunk: 1_024,
            page: 256,
            grain,
            steps_per_batch: 1,
            pages_at_once: 1,
            token_from_host: true,
            token_from_gpu: false,
            depth: 1,
            places: 1 << 19,
            pages: 1 << 12,
            window: None,
        }
    }

    /// What is left of `dealt` where each request has a prompt of `prompts` tokens, none of them
    /// read, and the groups that it needs.
    fn kept(prompts: &[u32], dealt: &[u32], grain: u32) -> (Vec<u32>, u32) {
        let mut all = dealt.to_vec();
        let ask = |i: usize| RequestAsk {
            runs: true,
            len: prompts[i],
            ..RequestAsk::default()
        };
        keep_to_groups(&V4, &mut all, ask, knobs(grain));
        let groups = all.iter().map(|rows| groups_needed(&V4, *rows)).sum();
        (all, groups)
    }

    #[test]
    fn a_request_needs_a_group_for_each_256_rows_and_none_for_one() {
        let of = [0, 1, 2, 256, 257, 512, 513, 1_024];
        assert_eq!(
            of.map(|rows| groups_needed(&V4, rows)),
            [0, 0, 1, 1, 2, 2, 3, 4]
        );
    }

    /// A prompt that fills the step takes four groups, and nothing changes.
    #[test]
    fn a_prompt_alone_is_not_cut() {
        assert_eq!(kept(&[5_000], &[1_024], 1), (vec![1_024], 4));
        assert_eq!(check_row_lists(&V4, 1_024), Ok(()));
    }

    /// Lists by which somebody could wait for ever are refused, each by its reason.
    #[test]
    fn lists_that_nobody_can_go_by_are_refused() {
        let why =
            |l: RowListsWire| check_row_lists(&l, 1_024).expect_err("no scheduler goes by it");
        assert!(why(RowListsWire { groups: 3, ..V4 }).contains("no whole step of 1024 rows"));
        assert!(why(RowListsWire { rows: 0, ..V4 }).contains("no whole step of 1024 rows"));
        assert!(why(RowListsWire { small: 0, ..V4 }).contains("one row needs a group"));
    }

    /// With room for guesses a request of up to eight rows needs no group.
    #[test]
    fn a_small_request_needs_no_group() {
        let l = RowListsWire { small: 8, ..V4 };
        let of = [1, 8, 9, 256, 257].map(|rows| groups_needed(&l, rows));
        assert_eq!(of, [0, 0, 1, 1, 2]);
    }

    /// Seven short prompts: the seventh waits. One row beside them does not, wherever it stands.
    #[test]
    fn a_seventh_group_waits_for_the_next_step() {
        let prompts = [40; 9];
        let dealt = [40, 1, 40, 40, 40, 40, 40, 40, 1];
        let is = kept(&prompts, &dealt, 1);
        assert_eq!(is, (vec![40, 1, 40, 40, 40, 40, 40, 0, 1], 6));
    }

    /// A long piece gets the groups that are left, cut where a piece may be cut; the ones behind it
    /// find none.
    #[test]
    fn a_long_piece_is_cut_to_the_groups_that_are_left() {
        let prompts = [30, 30, 30, 30, 900, 30];
        let dealt = [30, 30, 30, 30, 700, 30];
        assert_eq!(kept(&prompts, &dealt, 1), (vec![30, 30, 30, 30, 512, 0], 6));
        assert_eq!(
            kept(&prompts, &dealt, 200),
            (vec![30, 30, 30, 30, 400, 0], 6)
        );
    }

    /// Where the groups hold all, nothing is touched.
    #[test]
    fn a_step_within_its_groups_stays() {
        let dealt = [256, 257, 1, 1, 300, 1];
        let is = kept(&[1_000; 6], &dealt, 1);
        assert_eq!(is, (dealt.to_vec(), 5));
    }
}
