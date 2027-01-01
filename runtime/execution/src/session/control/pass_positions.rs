//! **From which cached position a pass may read** ([`EngineHandle::first_readable_positions`]), and
//! what is recorded after it was submitted ([`EngineHandle::record_pass_positions`]). The session
//! computes these numbers from the pages that each request holds, and takes them from no caller.
use super::*;
use coral_runtime_table_checks::staged_facts::record_check::plain_pages::PassPositions;
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::{
    last_run_batched_requests, same_requests, RequestSlotSteps, RequestSlotPages,
};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::{
    held::{moves_on, pass_positions_stay},
    request_slots::{RequestSlotStore, Stores},
};

verus! {

/// **No position of a page names a pass in `now` that it did not name in `was`**
/// (`Stores::names_stay`), and each store has as many pages. So two such changes in a row are one,
/// whatever else changed.
#[verifier::opaque]
pub open spec fn names_on(now: Stores, was: Stores) -> bool {
    &&& now.names_stay(was) && now.count() == was.count()
    &&& forall|e: int|
        0 <= e < was.count() ==> (#[trigger] now.store(e)).pool().pages() == was.store(
            e,
        ).pool().pages()
}

/// `names_on` is reflexive.
pub broadcast proof fn lemma_names_itself(s: Stores)
    ensures
        #[trigger] names_on(s, s),
{
    reveal(names_on);
    reveal(Stores::names_stay);
}

/// `names_on` is transitive.
pub broadcast proof fn lemma_names_go_on(a: Stores, b: Stores, c: Stores)
    requires
        #[trigger] names_on(b, a),
        #[trigger] names_on(c, b),
    ensures
        names_on(c, a),
{
    reveal(names_on);
    Stores::lemma_names_twice(a, b, c);
    assert forall|e: int| 0 <= e < a.count() implies (#[trigger] c.store(e)).pool().pages()
        == a.store(e).pool().pages() by {
        assert(b.store(e).pool().pages() == a.store(e).pool().pages());
    }
}

/// A change that keeps the shape of the pages satisfies `names_on`.
pub broadcast proof fn lemma_names_of_shape(a: RequestSlotPages, b: RequestSlotPages)
    requires
        #[trigger] b.same_shape(a),
    ensures
        names_on(b.stores(), a.stores()),
{
    reveal(names_on);
    reveal(RequestSlotPages::same_pages);
}

/// So does a change of one request slot in the stores that records no pass.
pub broadcast proof fn lemma_names_of_stores(a: Stores, b: Stores, q: int)
    requires
        #[trigger] b.slots_unchanged_except(a, q),
        #[trigger] b.pass_positions_stay(a),
    ensures
        names_on(b, a),
{
    reveal(names_on);
    reveal(Stores::slots_unchanged_except);
    reveal(Stores::pass_positions_stay);
    reveal(moves_on);
    b.lemma_names_stay(a);
}

/// So does a launch.
pub broadcast proof fn lemma_names_of_launch(
    a: RequestSlotPages,
    b: RequestSlotPages,
    requests: Seq<RequestSlotSteps>,
    record: u64,
)
    requires
        #[trigger] b.request_slots_updated(a, requests, record),
    ensures
        names_on(b.stores(), a.stores()),
{
    reveal(names_on);
    reveal(RequestSlotPages::request_slots_updated);
}

/// Shows `EngineHandle::names_stay` across calls: from what each call guarantees about the pages,
/// and over two calls in a row.
#[allow(clippy::panic, reason = "plain cargo erases a broadcast group to a panicking stub")]
pub broadcast group group_names {
    lemma_names_itself,
    lemma_names_go_on,
    lemma_names_of_shape,
    lemma_names_of_stores,
    lemma_names_of_launch,
}

/// **Which cached positions a pass with the stages `stages` leaves for batched request
/// `batch_index`**: its first stage writes those from the first number up to the second, and a
/// later stage may overwrite positions from the second up to the third. A later stage begins after
/// the last accepted token. So after a rejected proposed token it begins inside the positions of
/// the first stage, and those from there on do not count.
pub fn rows_left(stages: &[&[PassPositions]], batch_index: usize) -> (at: (u32, u32, u32))
    ensures
        at == pass_positions_of_stages(stages@, batch_index as int),
        at.0 <= at.1 <= at.2,
{
    if stages.is_empty() || batch_index >= stages[0].len() {
        return (0, 0, 0);
    }
    let first = stages[0][batch_index];
    let end = first.old.saturating_add(first.count);
    proof {
        reveal(pass_positions_of_first_stages);
    }
    let mut at = (first.old, end, end);
    let mut x: usize = 1;
    while x < stages.len()
        invariant
            1 <= x <= stages@.len() && at == pass_positions_of_first_stages(
                stages@,
                batch_index as int,
                x as int,
            ) && at.0 <= at.1 <= at.2,
        decreases stages@.len() - x,
    {
        proof {
            reveal(pass_positions_of_first_stages);
        }
        if batch_index < stages[x].len() && stages[x][batch_index].count > 0 {
            let r = stages[x][batch_index];
            let to = if r.old < at.1 {
                r.old
            } else {
                at.1
            };
            let ends = r.old.saturating_add(r.count);
            at =
            (
                at.0,
                if to < at.0 {
                    at.0
                } else {
                    to
                },
                if ends > at.2 {
                    ends
                } else {
                    at.2
                },
            );
        }
        x += 1;
    }
    at
}

/// The position after the last one of `r`.
pub closed spec fn end_of(r: PassPositions) -> int {
    if r.old + r.count > u32::MAX {
        u32::MAX as int
    } else {
        r.old + r.count
    }
}

/// What the first `n` stages, at least one, leave for batched request `batch_index`.
#[verifier::opaque]
pub open spec fn pass_positions_of_first_stages(
    stages: Seq<&[PassPositions]>,
    batch_index: int,
    n: int,
) -> (u32, u32, u32)
    decreases n,
{
    if n <= 1 {
        (
            stages[0]@[batch_index].old,
            end_of(stages[0]@[batch_index]) as u32,
            end_of(stages[0]@[batch_index]) as u32,
        )
    } else {
        let (at, r) = (
            pass_positions_of_first_stages(stages, batch_index, n - 1),
            stages[n - 1]@[batch_index],
        );
        if batch_index < stages[n - 1]@.len() && r.count > 0 {
            let to = if r.old < at.1 {
                r.old
            } else {
                at.1
            };
            (
                at.0,
                if to < at.0 {
                    at.0
                } else {
                    to
                },
                if end_of(r) > at.2 {
                    end_of(r) as u32
                } else {
                    at.2
                },
            )
        } else {
            at
        }
    }
}

/// What all stages leave; nothing for a batched request that the first stage does not have.
// verus-lint: allow(no-new-open-spec): the definition of which rows of a pass count
pub open spec fn pass_positions_of_stages(stages: Seq<&[PassPositions]>, batch_index: int) -> (
    u32,
    u32,
    u32,
) {
    if stages.len() == 0 || batch_index >= stages[0]@.len() {
        (0, 0, 0)
    } else {
        pass_positions_of_first_stages(stages, batch_index, stages.len() as int)
    }
}

/// The positions that the pass `stages` makes and may write for batched request `s`, in the form
/// that `Stores::named_beside` takes.
// verus-lint: allow(no-new-open-spec): three numbers as integers
pub open spec fn pass_positions_at(stages: Seq<&[PassPositions]>, s: int) -> (int, int, int) {
    let at = pass_positions_of_stages(stages, s);
    (at.0 as int, at.1 as int, at.2 as int)
}

/// Position `i` of page `p` of store `store` is one that the first stage of `stages` makes for
/// batched request `s` and that no later stage may overwrite.
// verus-lint: allow(no-new-open-spec): `Stores::is_made_for` with the numbers of the stages
pub open spec fn made_for(
    a: Stores,
    store: int,
    stages: Seq<&[PassPositions]>,
    s: int,
    cells: int,
    p: int,
    i: int,
) -> bool {
    a.is_made_for(
        store,
        s,
        (pass_positions_at(stages, s).0, pass_positions_at(stages, s).1),
        cells,
        p,
        i,
    )
}

/// The same for a position that some stage may write.
// verus-lint: allow(no-new-open-spec): `Stores::is_made_for` with the numbers of the stages
pub open spec fn written_for(
    a: Stores,
    store: int,
    stages: Seq<&[PassPositions]>,
    s: int,
    cells: int,
    p: int,
    i: int,
) -> bool {
    a.is_made_for(
        store,
        s,
        (pass_positions_at(stages, s).0, pass_positions_at(stages, s).2),
        cells,
        p,
        i,
    )
}

/// Take a position of store `at.0`, whose pages have `at.1` positions each, that some stage may
/// write for one of the first `n` batched requests: it names no pass other than `record`.
#[verifier::opaque]
pub open spec fn none_older(
    b: Stores,
    a: Stores,
    at: (int, int),
    stages: Seq<&[PassPositions]>,
    n: int,
    record: nat,
) -> bool {
    forall|s: int, p: int, i: int|
        0 <= s < n && 0 <= p < a.store(at.0).pool().pages() && #[trigger] written_for(
            a,
            at.0,
            stages,
            s,
            at.1,
            p,
            i,
        ) ==> (b.pass_that_made_position(at.0, p, i) is None || b.pass_that_made_position(
            at.0,
            p,
            i,
        ) == Some(record))
}

/// `none_older` for one position.
proof fn lemma_not_older(
    b: Stores,
    a: Stores,
    at: (int, int),
    stages: Seq<&[PassPositions]>,
    n: int,
    record: nat,
    row: (int, int, int),
)
    requires
        none_older(b, a, at, stages, n, record),
        0 <= row.0 < n && 0 <= row.1 < a.store(at.0).pool().pages() && written_for(
            a,
            at.0,
            stages,
            row.0,
            at.1,
            row.1,
            row.2,
        ),
    ensures
        b.pass_that_made_position(at.0, row.1, row.2) is None || b.pass_that_made_position(
            at.0,
            row.1,
            row.2,
        ) == Some(record),
{
    reveal(none_older);
}

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// What `names_stay` says about each position in the stores (`Stores::names_stay`).
    pub proof fn lemma_names_stay_in_stores(&self, old: Self)
        requires
            self.names_stay(old),
        ensures
            self.pages().stores().names_stay(old.pages().stores()),
            forall|e: int, p: int, i: int|
                0 <= e < old.pages().stores().count() && 0 <= p < old.pages().stores().store(
                    e,
                ).pool().pages() ==> (#[trigger] self.pages().stores().pass_that_made_position(
                    e,
                    p,
                    i,
                ) is None || self.pages().stores().pass_that_made_position(e, p, i)
                    == old.pages().stores().pass_that_made_position(e, p, i)),
    {
        reveal(names_on);
        reveal(Stores::names_stay);
    }

    /// In a handle whose pages name no pass (`Stores::names_none`), no position names one.
    pub proof fn lemma_no_position_names_a_pass(&self)
        requires
            self.pages().stores().names_none(),
        ensures
            forall|e: int, p: int, i: int|
                0 <= e < self.pages().stores().count() && 0 <= p < self.pages().stores().store(
                    e,
                ).pool().pages() ==> #[trigger] self.pages().stores().pass_that_made_position(
                    e,
                    p,
                    i,
                ) is None,
    {
        reveal(Stores::names_none);
    }

    /// `names_none` still holds after a call that records no pass.
    pub proof fn lemma_none_goes_on(&self, old: Self)
        requires
            self.names_stay(old) && old.pages().stores().names_none(),
        ensures
            self.pages().stores().names_none(),
    {
        reveal(names_on);
        reveal(Stores::names_stay);
        reveal(Stores::names_none);
        let (a, b) = (old.pages().stores(), self.pages().stores());
        assert forall|e: int, p: int, i: int|
            0 <= e < b.count() && 0 <= p < b.store(
                e,
            ).pool().pages() implies #[trigger] b.pass_that_made_position(e, p, i) is None by {
            assert(b.store(e).pool().pages() == a.store(e).pool().pages());
        }
    }

    /// After a pass, each unit of a recurrent state is where it was (`all_but_pass_positions`).
    pub proof fn lemma_units_unchanged_by_pass(&self, old: Self)
        requires
            self.all_but_pass_positions(old),
        ensures
            self.pages().units() == old.pages().units(),
    {
        self.pages().lemma_over_stores_units(old.pages(), self.pages().stores());
    }

    /// **Which pass made position `j` of batched request `batch_index` of the last record**, in the
    /// page that its request has there (`Stores::pass_that_made`). `None`: that position does not
    /// count.
    pub closed spec fn pass_that_made(&self, store: int, batch_index: int, j: int) -> Option<nat> {
        if 0 <= store < self.pages().stores().count() {
            self.pages().stores().pass_that_made(
                store,
                batch_index,
                self.pages().cells_of(store),
                j,
            )
        } else {
            None
        }
    }

    /// Such a position names the pass that its page records for it
    /// (`Stores::pass_that_made_position`). The owner of the list of passes states page by page
    /// which pass that is.
    pub proof fn lemma_row_made(&self, store: int, batch_index: int, j: int) -> (p: int)
        requires
            self.inv() && self.pass_that_made(store, batch_index, j) is Some,
        ensures
            0 <= store < self.pages().stores().count() && 0 <= p < self.pages().stores().store(
                store,
            ).pool().pages(),
            self.pages().stores().pass_that_made_position(
                store,
                p,
                j % self.pages().cells_of(store),
            ) == self.pass_that_made(store, batch_index, j),
            // The store is one of the chain stores, which every call keeps.
            exists|e: int|
                0 <= e < self.chain_stores().len() && (#[trigger] self.chain_stores()[e]).store.0
                    == store && p < self.chain_stores()[e].units,
    {
        self.lemma_pages();
        self.pages().lemma_parts();
        self.pages().lemma_page_cells(store);
        self.pages().stores().lemma_cells(store, batch_index, self.pages().cells_of(store), j);
        self.lemma_store_with_cells(store);
        self.pages().stores().lemma_row_made(store, batch_index, self.pages().cells_of(store), j)
    }

    /// **`f` may be the first position that a pass reads for batched request `batch_index`** of the
    /// last record, among the `old` positions that it finds in store `store`: a pass made each
    /// position from `f` on.
    #[verifier::opaque]
    pub open spec fn first_right(&self, store: int, batch_index: int, old: int, f: int) -> bool {
        f <= old && forall|j: int|
            f <= j < old ==> #[trigger] self.pass_that_made(store, batch_index, j) is Some
    }

    /// **Whether `asked` are the positions of the last record that ran steps**
    /// (`last_run_batched_requests`), request by request: where each begins, and how many it has.
    /// By these counts a pass finds the positions that the model wrote.
    pub fn ran_batched_requests(&self, asked: &[PassPositions]) -> (b: bool)
        requires
            self.inv(),
        ensures
            b == same_requests(asked@, last_run_batched_requests(self.taken())),
    {
        proof {
            self.lemma_pages();
        }
        self.pages.ran_batched_requests(asked)
    }

    /// **The first position that a pass may read for each batched request of the last record**
    /// (`first_right`), among the positions that its first stage finds there. The later stages read
    /// the same ones, and those that this pass makes.
    pub fn first_readable_positions(&self, store: usize, stages: &[&[PassPositions]]) -> (first:
        Vec<u32>)
        requires
            self.inv(),
        ensures
            first@.len() == if stages@.len() > 0 {
                stages@[0]@.len()
            } else {
                0
            },
            forall|s: int|
                0 <= s < first@.len() ==> self.first_right(
                    store as int,
                    s,
                    stages@[0]@[s].old as int,
                    #[trigger] first@[s] as int,
                ),
    {
        proof {
            self.lemma_pages();
            reveal(EngineHandle::first_right);
        }
        let mut first: Vec<u32> = Vec::new();
        if stages.is_empty() {
            return first;
        }
        let requests = stages[0];
        first.reserve(requests.len());
        while first.len() < requests.len()
            invariant
                self.inv() && self.pages.inv() && first@.len() <= requests@.len() && stages@.len()
                    > 0 && requests@ == stages@[0]@,
                forall|s: int|
                    0 <= s < first@.len() ==> self.first_right(
                        store as int,
                        s,
                        requests@[s].old as int,
                        #[trigger] first@[s] as int,
                    ),
            decreases requests@.len() - first@.len(),
        {
            let s = first.len();
            let f = self.pages.first_position(store, s, requests[s].old);
            proof {
                reveal(EngineHandle::first_right);
                self.pages.lemma_parts();
                if f < requests[s as int].old {
                    self.pages.stores().lemma_all_made(
                        store as int,
                        s as int,
                        self.pages.cells_of(store as int),
                        f as int,
                        requests[s as int].old as int,
                    );
                }
            }
            first.push(f);
        }
        first
    }

    /// **What `names_own` says about each position**, in any store.
    pub proof fn lemma_named(
        &self,
        was: &Self,
        store: int,
        stages: Seq<&[PassPositions]>,
        n: int,
        record: nat,
    )
        requires
            self.names_own(was, store, stages, n, record),
        ensures
            forall|e: int, p: int, i: int|
                0 <= e < was.pages().stores().count() && 0 <= p < was.pages().stores().store(
                    e,
                ).pool().pages() ==> {
                    ||| #[trigger] self.pages().stores().pass_that_made_position(e, p, i) is None
                        || self.pages().stores().pass_that_made_position(e, p, i)
                        == was.pages().stores().pass_that_made_position(e, p, i)
                    ||| e == store && self.pages().stores().pass_that_made_position(e, p, i)
                        == Some(record)
                },
    {
        reveal(EngineHandle::names_own);
    }

    /// The handle is as in `old`, except for what is known about the cached positions of the pages.
    // verus-lint: allow(no-new-open-spec): what a pass leaves alone
    pub open spec fn all_but_pass_positions(&self, old: Self) -> bool {
        &&& self.inv() && self.steps() == old.steps() && self.outputs() == old.outputs()
            && self.rule() == old.rule() && self.name() == old.name()
            && self.finished_record_count() == old.finished_record_count() && self.broken()
            == old.broken()
        &&& self.chain_stores() == old.chain_stores() && self.issuer() == old.issuer()
            && self.states_name() == old.states_name() && self.taken() == old.taken()
        &&& self.pages().same_but_pass_positions(old.pages()) && old.pages().copy_holds().subset_of(
            self.pages().copy_holds(),
        )
    }

    /// **Which positions name a pass in store `store` after pass `record`**, once its first `n`
    /// batched requests were recorded. (1) A position names the pass that it named in `was`, or
    /// none, or this one; in the last case the first stage of this pass makes it for one of these
    /// requests. The pages of every other store name only what they named. (2) **No position that
    /// some stage of this pass may write names an older pass.**
    #[verifier::opaque]
    pub open spec fn names_own(
        &self,
        was: &Self,
        store: int,
        stages: Seq<&[PassPositions]>,
        n: int,
        record: nat,
    ) -> bool {
        let (a, b, cells) = (
            was.pages().stores(),
            self.pages().stores(),
            was.pages().cells_of(store),
        );
        &&& forall|e: int, p: int, i: int|
            0 <= e < a.count() && 0 <= p < a.store(e).pool().pages() ==> {
                ||| #[trigger] b.pass_that_made_position(e, p, i) is None
                    || b.pass_that_made_position(e, p, i) == a.pass_that_made_position(e, p, i)
                ||| e == store && b.pass_that_made_position(e, p, i) == Some(record) && exists|
                    s: int,
                |
                    0 <= s < n && #[trigger] made_for(a, store, stages, s, cells, p, i)
            }
        &&& 0 <= store < a.count() && 0 < cells <= u32::MAX ==> none_older(
            b,
            a,
            (store, cells),
            stages,
            n,
            record,
        )
    }

    /// Recording one more batched request extends `names_own` to it.
    proof fn lemma_names_next(
        &self,
        mid: &Self,
        was: &Self,
        store: int,
        stages: Seq<&[PassPositions]>,
        s: int,
        record: nat,
    )
        requires
            was.pages().stores().inv() && mid.pages().stores().inv() && 0 <= s
                && mid.pages().same_but_pass_positions(was.pages()) && mid.names_own(
                was,
                store,
                stages,
                s,
                record,
            ),
            forall|e: int|
                0 <= e < mid.pages().stores().count() && e != store
                    ==> #[trigger] self.pages().stores().store(e) == mid.pages().stores().store(e),
            !(0 <= store < mid.pages().stores().count() && 0 < was.pages().cells_of(store)
                <= u32::MAX) ==> self.pages().stores() == mid.pages().stores(),
            0 <= store < mid.pages().stores().count() && 0 < was.pages().cells_of(store) <= u32::MAX
                ==> self.pages().stores().named_beside(
                mid.pages().stores(),
                store,
                s,
                pass_positions_at(stages, s),
                was.pages().cells_of(store),
                record,
            ),
        ensures
            self.names_own(was, store, stages, s + 1, record),
    {
        reveal(EngineHandle::names_own);
        reveal(Stores::same_but_pass_positions);
        reveal(RequestSlotStore::same_but_pass_positions);
        reveal(Stores::named_beside);
        let (a, m, b, cells) = (
            was.pages().stores(),
            mid.pages().stores(),
            self.pages().stores(),
            was.pages().cells_of(store),
        );
        let live = 0 <= store < a.count() && 0 < cells <= u32::MAX;
        let at = pass_positions_at(stages, s);
        if live {
            m.lemma_makes_on(a, store, s, (at.0, at.1), cells);
            a.lemma_makes_on(m, store, s, (at.0, at.2), cells);
        }
        assert forall|e: int, p: int, i: int|
            0 <= e < a.count() && 0 <= p < a.store(e).pool().pages() implies {
            ||| #[trigger] b.pass_that_made_position(e, p, i) is None || b.pass_that_made_position(
                e,
                p,
                i,
            ) == a.pass_that_made_position(e, p, i)
            ||| e == store && b.pass_that_made_position(e, p, i) == Some(record) && exists|x: int|
                0 <= x < s + 1 && #[trigger] made_for(a, store, stages, x, cells, p, i)
        } by {
            assert(m.store(e).same_but_pass_positions(a.store(e)));
            if e != store || !live {
                b.lemma_made_same(m, e, p, i);
            } else {
                if !(b.pass_that_made_position(store, p, i) is None) && b.pass_that_made_position(
                    store,
                    p,
                    i,
                ) != m.pass_that_made_position(store, p, i) {
                    assert(a.is_made_for(store, s, (at.0, at.1), cells, p, i));
                    assert(made_for(a, store, stages, s, cells, p, i));
                }
            }
        }
        if live {
            assert(none_older(b, a, (store, cells), stages, s + 1, record)) by {
                assert(m.store(store).same_but_pass_positions(a.store(store)));
                reveal(none_older);
                assert forall|x: int, p: int, i: int|
                    0 <= x < s + 1 && 0 <= p < a.store(store).pool().pages()
                        && #[trigger] written_for(a, store, stages, x, cells, p, i) implies (
                b.pass_that_made_position(store, p, i) is None || b.pass_that_made_position(
                    store,
                    p,
                    i,
                ) == Some(record)) by {
                    if x == s {
                        assert(a.is_made_for(store, s, (at.0, at.2), cells, p, i));
                        assert(m.is_made_for(store, s, (at.0, at.2), cells, p, i));
                    } else {
                        lemma_not_older(m, a, (store, cells), stages, s, record, (x, p, i));
                    }
                    assert(b.pass_that_made_position(store, p, i) is None
                        || b.pass_that_made_position(store, p, i) == m.pass_that_made_position(
                        store,
                        p,
                        i,
                    ) || b.pass_that_made_position(store, p, i) == Some(record));
                }
            }
        }
    }

    /// **Records that pass `record` was submitted with the cached positions `stages`**: for each
    /// batched request, the positions that count according to `pass_positions_of_stages` are now
    /// this pass's, and the others that it may write name no older pass. It is called once for each
    /// pass, and only for one that was submitted.
    pub fn record_pass_positions(
        &mut self,
        store: usize,
        stages: &[&[PassPositions]],
        Ghost(record): Ghost<nat>,
    )
        requires
            old(self).inv() && record > old(self).pages().stores().last_invocations().0,
        ensures
            final(self).all_but_pass_positions(*old(self)),
            final(self).names_own(
                old(self),
                store as int,
                stages@,
                if stages@.len() > 0 {
                    stages@[0]@.len() as int
                } else {
                    0
                },
                record,
            ),
    {
        let ghost was = *self;
        proof {
            self.lemma_pages();
            self.pages().lemma_parts();
            self.pages().lemma_pages_still();
            reveal(EngineHandle::names_own);
            reveal(none_older);
        }
        if stages.is_empty() {
            return;
        }
        let n = stages[0].len();
        let mut s: usize = 0;
        while s < n
            invariant
                self.all_but_pass_positions(was) && record
                    > self.pages().stores().last_invocations().0 && stages@.len() > 0 && n
                    == stages@[0]@.len() && s <= n && was.pages().stores().inv(),
                self.names_own(&was, store as int, stages@, s as int, record)
                    && self.pages().cells_of(store as int) == was.pages().cells_of(store as int),
            decreases n - s,
        {
            let ghost before = *self;
            proof {
                self.lemma_pages();
                self.pages().lemma_parts();
                self.pages().lemma_page_cells(store as int);
            }
            self.pages.record_pass_launch(store, s, rows_left(stages, s), Ghost(record));
            proof {
                reveal(Stores::same_but_pass_positions);
                reveal(RequestSlotStore::same_but_pass_positions);
                before.lemma_pages_waited(*self);
                self.seen.lemma_pages_kept(self.steps, before.pages, self.pages);
                super::full::lemma_same_steps(before.pages, self.pages);
                self.full.lemma_stays(before.pages, self.pages);
                self.recurrent_states.lemma_stay(before.pages, self.pages);
                self.lemma_names_next(&before, &was, store as int, stages@, s as int, record);
                RequestSlotPages::lemma_pages_moved_twice(
                    was.pages(),
                    before.pages(),
                    self.pages(),
                );
                self.pages().lemma_page_cells(store as int);
            }
            s += 1;
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{rows_left, PassPositions};

    /// The first stage has four positions and two tokens are accepted: the later stages begin at
    /// 102, so positions 102 and 103 do not count. With all four accepted, or in a pass of one
    /// stage, every position of the first stage counts.
    #[test]
    fn rows_behind_a_rejected_proposed_token_do_not_count() {
        let row = |old, count| [PassPositions { old, count }];
        let (first, all) = (row(100, 4), [row(104, 1), row(105, 1)]);
        assert_eq!(
            rows_left(&[&first, &row(102, 1), &row(103, 1)], 0),
            (100, 102, 104)
        );
        assert_eq!(
            rows_left(&[&first, &row(102, 1), &row(105, 1)], 0),
            (100, 102, 106)
        );
        assert_eq!(rows_left(&[&first, &all[0], &all[1]], 0), (100, 104, 106));
        assert_eq!(rows_left(&[&first], 0), (100, 104, 104));
        // A request without proposed tokens has no position in the later stages.
        assert_eq!(
            rows_left(&[&first, &row(0, 0), &row(0, 0)], 0),
            (100, 104, 104)
        );
        assert_eq!(
            (rows_left(&[&first], 1), rows_left(&[], 0)),
            ((0, 0, 0), (0, 0, 0))
        );
    }
}
