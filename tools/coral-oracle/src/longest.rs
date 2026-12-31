//! **The longest request that a step of one plan can have.** A pool of pages is shared by the
//! requests of a step, so beside others one request cannot be as long as alone. A tester takes a
//! step with that request, for a kernel that goes by a request's length is wrong at the longest one
//! first.

/// A store of pages that a request keeps its rows in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageStore {
    /// How many pages a request may name: the places of its row of the store's table.
    pub table_pages: u64,
    /// The pages of the store, for all requests together.
    pub units: u64,
    /// The rows of a page.
    pub cells: u64,
}

/// **The most rows of a request** that keeps its rows in all of `stores`: what the least of them
/// has room for, by its row of the table and by its pages. `None` without a store. The session
/// holds every request to that number, which is that of its rows in the store: its last token is
/// taken in by no step and needs no room.
#[must_use]
pub fn most_rows(stores: &[PageStore]) -> Option<u64> {
    stores
        .iter()
        .map(|s| s.table_pages.min(s.units) * s.cells)
        .min()
}

/// The one of `stores` with room for the fewest rows of all requests together.
#[must_use]
pub fn pool_of(stores: &[PageStore]) -> Option<PageStore> {
    stores.iter().min_by_key(|s| s.units * s.cells).copied()
}

/// The places of two numbers among the parameters of a served plan's frame: the rows of a step, and
/// its requests.
pub const ROWS: usize = 1;
/// See [`ROWS`].
pub const REQUESTS: usize = 2;

/// See [`longest_in`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LongestIn {
    /// The fewest requests that the plan takes, and the most rows that go with them.
    pub fewest: (u64, u64),
    /// The rows of the longest request beside so many others, each on one page of its own.
    pub rows: u64,
}

/// **The longest request, in rows, that a step of a plan can have**, where each request keeps its
/// rows in all of `stores`: beside the fewest others that the plan takes, each of them on one page.
/// The page that a request writes is its own, also where those before it are shared, so no step of
/// the plan has a longer one. `params` are the ranges of the plan's frame (`FrameData::params`):
/// the engine's proof lets no step go to the plan whose numbers lie outside of them. Which plan the
/// scheduler takes for a step is nobody's promise, and is not asked here. `None`: the plan takes no
/// step, or the pages do not go round.
#[must_use]
pub fn longest_in(params: &[(i64, i64)], stores: &[PageStore]) -> Option<LongestIn> {
    let range = |n: usize| {
        let (lo, hi) = params.get(n)?;
        Some((
            u64::try_from(*lo).ok()?.max(1),
            u64::try_from(*hi).ok().filter(|hi| *hi > 0)?,
        ))
    };
    let ((least, rows), (requests, most)) = (range(ROWS)?, range(REQUESTS)?);
    // A plan for one token a request has no more rows than requests, and its kernels take one row
    // of each.
    let live = if rows > most { rows } else { requests };
    if live < requests.max(least) {
        return None;
    }
    let longest =
        |s: &PageStore| Some(s.table_pages.min(s.units.checked_sub(requests - 1)?) * s.cells);
    let longest = stores
        .iter()
        .map(longest)
        .collect::<Option<Vec<u64>>>()?
        .into_iter()
        .min()
        .filter(|n| *n > 0)?;
    Some(LongestIn {
        fewest: (requests, live),
        rows: longest,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Of a plan that takes from `requests` requests on up to so many, and up to so many rows: its
    /// frame's ranges, with the pool's pages in front and two more numbers behind.
    fn plan(requests: (i64, i64), rows: i64) -> Vec<(i64, i64)> {
        vec![(7840, 7840), (1, rows), requests, (0, requests.1), (32, 32)]
    }

    const HERS: PageStore = PageStore {
        table_pages: 8192,
        units: 7840,
        cells: 16,
    };

    /// Gemma's plans take one request each, whatever their size: it has the whole pool, also in the
    /// plan of 32, for which the scheduler never sends fewer than 17. Alone it brings the plan's
    /// rows, and one where the plan is for one token a request.
    #[test]
    fn a_request_alone_has_the_whole_pool() {
        for (requests, rows, live) in [
            (1, 1, 1),
            (2, 2, 1),
            (32, 32, 1),
            (32, 64, 64),
            (32, 2048, 2048),
        ] {
            let of = longest_in(&plan((1, requests), rows), &[HERS]);
            assert_eq!(
                of,
                Some(LongestIn {
                    fewest: (1, live),
                    rows: 125_440
                }),
                "{requests} x {rows}"
            );
        }
    }

    /// The table's row bounds it where the pool has room for more: Llama's numbers.
    #[test]
    fn a_large_pool_changes_nothing() {
        let hers = PageStore {
            units: 21_056,
            ..HERS
        };
        assert_eq!(
            longest_in(&plan((1, 32), 32), &[hers]).map(|l| l.rows),
            Some(131_072)
        );
    }

    /// A plan whose range begins with more requests has the longest one beside the others.
    #[test]
    fn others_that_the_plan_asks_for_have_a_page_each() {
        let of = |fewest, rows| longest_in(&plan((fewest, 32), rows), &[HERS]);
        assert_eq!(
            of(17, 32),
            Some(LongestIn {
                fewest: (17, 17),
                rows: (7840 - 16) * 16
            })
        );
        assert_eq!(
            of(32, 2048),
            Some(LongestIn {
                fewest: (32, 2048),
                rows: (7840 - 31) * 16
            })
        );
    }

    /// A plan that takes no step has none, and so has one of which the frame does not tell the
    /// numbers.
    #[test]
    fn a_plan_without_a_step_has_no_request() {
        assert_eq!(
            longest_in(&[(7840, 7840), (0, 0), (0, 0), (0, 0), (32, 32)], &[HERS]),
            None
        );
        assert_eq!(longest_in(&[(7840, 7840), (1, 32)], &[HERS]), None);
        assert_eq!(longest_in(&plan((-1, 32), 32), &[HERS]), None);
    }

    /// Of several stores the least one bounds a request, by its row of the table or by its pages,
    /// wherever it stands; and that is what [`longest_in`] gives to one that is alone.
    #[test]
    fn the_least_store_bounds_a_request() {
        let small = PageStore {
            table_pages: 40,
            units: 48,
            cells: 16,
        };
        let few = PageStore {
            table_pages: 8192,
            units: 30,
            cells: 16,
        };
        for (stores, rows) in [
            (vec![HERS], 125_440),
            (
                vec![PageStore {
                    units: 21_056,
                    ..HERS
                }],
                131_072,
            ),
            (vec![HERS, small], 640),
            (vec![small, HERS], 640),
            (vec![HERS, small, few], 480),
        ] {
            assert_eq!(most_rows(&stores), Some(rows), "{stores:?}");
            assert_eq!(
                longest_in(&plan((1, 32), 32), &stores).map(|l| l.rows),
                Some(rows),
                "{stores:?}"
            );
        }
        assert_eq!(pool_of(&[HERS, small, few]), Some(few));
        assert_eq!((most_rows(&[]), pool_of(&[])), (None, None));
    }

    /// The tighter of two stores bounds it, and a pool with fewer pages than requests has no step.
    #[test]
    fn every_store_has_to_hold_it() {
        let two = [
            PageStore {
                table_pages: 100,
                units: 100,
                cells: 16,
            },
            PageStore {
                table_pages: 40,
                units: 48,
                cells: 16,
            },
        ];
        assert_eq!(
            longest_in(&plan((17, 32), 32), &two).map(|l| l.rows),
            Some(32 * 16)
        );
        assert_eq!(
            longest_in(&plan((17, 32), 32), &[PageStore { units: 15, ..HERS }]),
            None
        );
        assert_eq!(
            longest_in(&plan((17, 32), 32), &[PageStore { units: 16, ..HERS }]),
            None
        );
    }
}
