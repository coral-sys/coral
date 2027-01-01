//! **The facts that the rule asks for, looked for** ([`check_store_asks`],
//! [`check_some_read_asks`]): each is built and compared whole with what the parts ask.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
use super::goes_on::*;
use super::goes_on_data::*;
use super::goes_on_words::*;
use super::joining::*;
use super::joining_next::check_fact_same;
#[cfg(verus_keep_ghost)]
use super::joined::*;
use coral_plan_ir::data::*;
use coral_plan_ir::terms::*;
#[cfg(verus_keep_ghost)]
use coral_math::pages::lemma_product_up_to;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`

verus! {

pub(super) fn check_in(fs: &Vec<AssertData>, f: &AssertData) -> (r: bool)
    ensures
        r ==> asserts_den(fs@).contains(f.den()),
{
    let mut i: usize = 0;
    while i < fs.len()
        invariant
            i <= fs@.len(),
        decreases fs@.len() - i,
    {
        if check_fact_same(&fs[i], f) {
            assert(asserts_den(fs@)[i as int] == f.den());
            return true;
        }
        i += 1;
    }
    false
}

/// Whether the parts so far ask for `f`.
pub(super) fn check_asked(j: &Joining<'_>, f: &AssertData) -> (r: bool)
    ensures
        r ==> asked(j.den(), f.den()),
{
    let mut i: usize = 0;
    while i < j.asks.len()
        invariant
            i <= j.asks@.len(),
        decreases j.asks@.len() - i,
    {
        if check_fact_same(j.asks[i], f) {
            assert(event(j.den()).int_pre[i as int] == f.den());
            return true;
        }
        i += 1;
    }
    false
}

/// The guards of [`slots_own`]: a row of a request, and the place of its own position.
fn own_places(x: &RowsData<'_>) -> (r: Vec<AffineData>)
    requires
        x.fine(),
    ensures
        forall|slots: Word, sign: int|
            affines_den(r@) == (#[trigger] slots_own(x.den(), slots, sign))->AllHold_guards,
{
    let no_less = with_dim(
        with_word(
            with_word(
                with_gone(with_dim(with_dim(num(0), x.page, 2), 1, 3), x, x.page, 1),
                -1,
                entry_data(x.len, 1, 0),
            ),
            1,
            entry_data(x.first, 1, 1),
        ),
        -1,
        0,
    );
    let no_more = with_dim(
        with_dim(with_gone(with_behind(with_dim(num(0), 1, 0), x, 1), x, -x.page, 1), -x.page, 2),
        -1,
        3,
    );
    let guards = then(
        then(then(one(after_first(x, 0, 1)), ahead_of_last(x, 0, 1)), no_less),
        no_more,
    );
    proof {
        let y = x.den();
        assert forall|slots: Word, sign: int|
            affines_den(guards@) == (#[trigger] slots_own(y, slots, sign))->AllHold_guards by {
            assert(affines_den(guards@) =~= slots_own(y, slots, sign)->AllHold_guards);
        }
    }
    guards
}

/// [`slots_own`].
pub(super) fn own_slots(x: &RowsData<'_>, slots: &WordData, up: bool) -> (r: AssertData)
    requires
        based(*slots) && x.fine(),
    ensures
        r.den() == slots_own(
            x.den(),
            slots.den(),
            if up {
                1
            } else {
                -1
            },
        ),
{
    let bounds = then(
        then(then(one(copy_linear(x.items)), copy_linear(x.requests)), num(x.row).linear),
        num(x.page).linear,
    );
    let guards = own_places(x);
    let (slot, page) = (entry_data(slots, 0, 0), page_entry(x.table, x.row, 1, 2));
    let conclusion = if up {
        with_dim(with_word(with_word(num(0), 1, slot), -x.page, page), -1, 3)
    } else {
        with_word(with_dim(with_word(num(0), x.page, page), 1, 3), -1, slot)
    };
    let r = holds_all(bounds, guards, conclusion);
    proof {
        let want = slots_own(
            x.den(),
            slots.den(),
            if up {
                1
            } else {
                -1
            },
        );
        assert(linears_den(bounds@) =~= want->AllHold_bounds);
        assert(affines_den(guards@) =~= want->AllHold_guards);
    }
    r
}

/// [`slots_free`].
pub(super) fn free_slots(x: &RowsData<'_>, slots: &WordData) -> (r: AssertData)
    requires
        based(*slots) && x.fine(),
    ensures
        r.den() == slots_free(x.den(), slots.den()),
{
    let left = FamilyData {
        rank: 1,
        bounds: one(copy_linear(x.items)),
        guards: one(slot_of(slots)),
        value: slot_of(slots),
    };
    let right = FamilyData {
        rank: 3,
        bounds: then(then(one(copy_linear(x.requests)), num(x.row).linear), num(x.page).linear),
        guards: one(
            with_dim(
                with_dim(with_gone(with_before(num(-1), x, 0), x, -x.page, 0), -x.page, 1),
                -1,
                2,
            ),
        ),
        value: with_dim(with_word(num(0), x.page, page_entry(x.table, x.row, 0, 1)), 1, 2),
    };
    let r = AssertData::Apart { left, right };
    proof {
        reveal(AssertData::den);
        let want = slots_free(x.den(), slots.den());
        assert(left.den().bounds =~= want->Apart_left.bounds);
        assert(left.den().guards =~= want->Apart_left.guards);
        assert(right.den().bounds =~= want->Apart_right.bounds);
        assert(right.den().guards =~= want->Apart_right.guards);
    }
    r
}

/// [`store_asks`].
pub(super) fn check_store_asks(
    j: &Joining<'_>,
    x: &RowsData<'_>,
    slots: &WordData,
    pages: &VarData,
) -> (r: bool)
    requires
        based(*slots) && x.fine(),
    ensures
        r ==> store_asks(j.den(), x.den(), slots.den(), pages.den()),
{
    let inside = with_word(with_var(num(-1), x.page, pages), -1, entry_data(slots, 0, 0));
    let bounds = one(copy_linear(x.items));
    let guards = one(slot_of(slots));
    proof {
        assert(linears_den(bounds@) =~= seq![x.den().items]);
        assert(affines_den(guards@) =~= seq![slot_at(slots.den())]);
    }
    let within = holds_all(bounds, guards, inside);
    let bounds = one(copy_linear(x.items));
    let guards = one(slot_of(slots));
    let distinct = AssertData::Distinct { rank: 1, bounds, guards, value: slot_of(slots) };
    proof {
        reveal(AssertData::den);
        assert(linears_den(bounds@) =~= seq![x.den().items]);
        assert(affines_den(guards@) =~= seq![slot_at(slots.den())]);
    }
    check_asked(j, &within) && check_asked(j, &distinct) && check_asked(j, &free_slots(x, slots))
        && check_asked(j, &own_slots(x, slots, true)) && check_asked(j, &own_slots(x, slots, false))
}

/// [`still_asked`].
pub(super) fn check_still_asked(j: &Joining<'_>, k: &ContractData, f: &AssertData) -> (r: bool)
    requires
        k.events@.len() == 1 && !(f is Stores),
    ensures
        r ==> still_asked(j.den(), k.den(), f.den()),
{
    if !check_in(&k.events[0].int_pre, f) {
        return false;
    }
    let ghost all = event(j.den()).int_post;
    let mut i: usize = 0;
    while i < j.leaves.len()
        invariant
            all == event(j.den()).int_post && all.len() == j.leaves@.len(),
            i <= j.leaves@.len() && !(f is Stores),
            forall|m: int| 0 <= m < i ==> #[trigger] all[m] != f.den(),
        decreases j.leaves@.len() - i,
    {
        assert(all[i as int] == j.leaves@[i as int].den());
        if check_fact_same(f, j.leaves[i]) {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(ContractData::den);
        reveal(EventData::den);
        assert(k.den().events[0] == k.events@[0].den());
    }
    true
}

/// Whether `k` asks that the step has no more items than `window`.
pub(super) fn check_items_most(
    j: &Joining<'_>,
    k: &ContractData,
    x: &RowsData<'_>,
    window: i64,
) -> (r: bool)
    requires
        k.events@.len() == 1 && is_count(x.items.den()),
    ensures
        r ==> exists|rows: int|
            rows <= window && #[trigger] still_asked(j.den(), k.den(), items_most(x.den(), rows)),
{
    assert(x.items.den().terms.len() == x.items.terms@.len());
    let fs = &k.events[0].int_pre;
    let mut i: usize = 0;
    while i < fs.len()
        invariant
            fs == &k.events@[0].int_pre && k.events@.len() == 1,
            x.items.terms@.len() == 1 && x.items.den().terms.len() == 1,
            i <= fs@.len(),
        decreases fs@.len() - i,
    {
        if let AssertData::AllHold { rank, conclusion, .. } = &fs[i] {
            let rows = conclusion.linear.constant;
            if *rank == 0 && rows <= window {
                let none = Vec::new();
                assert(linears_den(none@) =~= Seq::<Linear>::empty());
                let most = holds_all(
                    none,
                    no_guards(),
                    with_var(num(rows), -1, &x.items.terms[0].1),
                );
                assert(most.den() == items_most(x.den(), rows as int));
                if check_still_asked(j, k, &most) {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

/// The three facts of a window about a request or an item alone.
pub(super) fn check_words_asked(
    j: &Joining<'_>,
    k: &ContractData,
    x: &RowsData<'_>,
    s: &SlidData<'_>,
) -> (r: bool)
    requires
        k.events@.len() == 1 && x.fine() && s.fine(),
    ensures
        r ==> still_asked(j.den(), k.den(), all_listed(x.den(), s.den())),
        r ==> still_asked(j.den(), k.den(), first_counted(x.den(), s.den())),
        r ==> still_asked(j.den(), k.den(), low_counted(x.den(), s.den())),
{
    let listed = holds_all(
        one_bound(x.requests),
        no_guards(),
        with_word(
            with_word(
                with_word(num(0), 1, entry_data(s.listed, 0, 0)),
                -1,
                entry_data(x.len, 0, 0),
            ),
            x.page,
            entry_data(s.first, 0, 0),
        ),
    );
    let first = holds_all(
        one_bound(x.requests),
        no_guards(),
        with_word(num(0), 1, entry_data(s.first, 0, 0)),
    );
    let low = holds_all(
        one_bound(x.items),
        no_guards(),
        with_word(num(0), 1, entry_data(s.low, 0, 0)),
    );
    check_still_asked(j, k, &listed) && check_still_asked(j, k, &first) && check_still_asked(
        j,
        k,
        &low,
    )
}

/// The three about an item and its request.
pub(super) fn check_windows_asked(
    j: &Joining<'_>,
    k: &ContractData,
    x: &RowsData<'_>,
    s: &SlidData<'_>,
) -> (r: bool)
    requires
        k.events@.len() == 1 && x.fine() && s.fine() && x.slid == Some(*s),
    ensures
        r ==> still_asked(j.den(), k.den(), low_listed(x.den(), s.den())),
        r ==> still_asked(j.den(), k.den(), in_window(x.den(), s.den())),
        r ==> still_asked(j.den(), k.den(), window_full(x.den(), s.den())),
{
    let begins = of_items(
        x,
        None,
        with_word(
            with_word(num(0), 1, entry_data(s.low, 0, 0)),
            -x.page,
            entry_data(s.first, 1, 0),
        ),
    );
    let within = of_items(
        x,
        None,
        with_word(
            with_word(
                with_word(with_dim(num(s.window - 1), -1, 0), -1, entry_data(x.len, 1, 0)),
                1,
                entry_data(x.first, 1, 1),
            ),
            1,
            entry_data(s.low, 0, 0),
        ),
    );
    let full = of_items(
        x,
        Some(with_word(num(-1), 1, entry_data(s.low, 0, 0))),
        with_low(with_behind(with_dim(num(1 - s.window), 1, 0), x, 1), x, -1),
    );
    check_still_asked(j, k, &begins) && check_still_asked(j, k, &within) && check_still_asked(
        j,
        k,
        &full,
    )
}

/// What a window whose count is the word `w` asks of it.
pub(super) fn check_had_asked(
    j: &Joining<'_>,
    k: &ContractData,
    x: &RowsData<'_>,
    w: &WordData,
) -> (r: bool)
    requires
        k.events@.len() == 1 && x.fine() && based(*w),
    ensures
        r ==> still_asked(j.den(), k.den(), no_fewer(x.den(), w.den())),
        r ==> still_asked(j.den(), k.den(), no_more(x.den(), w.den())),
{
    check_still_asked(j, k, &had_at_least(x, w)) && check_still_asked(j, k, &had_at_most(x, w))
}

/// Whether `k` asks that no item has fewer members than none from before the step, for all items
/// that the step may have.
pub(super) fn check_had_counted(
    j: &Joining<'_>,
    k: &ContractData,
    x: &RowsData<'_>,
    w: &WordData,
) -> (r: bool)
    requires
        k.events@.len() == 1 && x.fine() && based(*w) && is_count(x.items.den()),
    ensures
        r ==> exists|most: int, rows: int|
            most <= rows && #[trigger] still_asked(j.den(), k.den(), items_most(x.den(), most))
                && #[trigger] still_asked(j.den(), k.den(), had_counted(w.den(), rows)),
{
    let fs = &k.events[0].int_pre;
    let mut i: usize = 0;
    while i < fs.len()
        invariant
            fs == &k.events@[0].int_pre && k.events@.len() == 1 && x.fine() && based(*w),
            is_count(x.items.den()) && i <= fs@.len(),
        decreases fs@.len() - i,
    {
        if let AssertData::AllHold { rank, bounds, .. } = &fs[i] {
            if *rank == 1 && bounds.len() == 1 {
                let rows = bounds[0].constant;
                let below = one_bound(&num(rows).linear);
                let f = holds_all(below, no_guards(), with_word(num(0), 1, entry_data(w, 0, 0)));
                assert(f.den() == had_counted(w.den(), rows as int));
                if check_still_asked(j, k, &f) && check_items_most(j, k, x, rows) {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

/// [`closed_no_fewer`].
pub(super) fn closed_at_least(x: &RowsData<'_>, b: &BlocksData<'_>) -> (r: AssertData)
    requires
        x.fine() && b.fine() && x.blocks == Some(*b),
    ensures
        r.den() == closed_no_fewer(x.den()) && r is AllHold,
{
    let c = with_word(with_dim(num(b.every - 2), -1, 0), -1, entry_data(x.len, 1, 0));
    let d = with_word(
        with_word(c, 1, entry_data(x.first, 1, 1)),
        b.every,
        entry_data(b.closed, 0, 0),
    );
    of_items(x, None, d)
}

/// [`block_asks`].
pub(super) fn check_block_asks(j: &Joining<'_>, k: &ContractData, x: &RowsData<'_>) -> (r: bool)
    requires
        k.events@.len() == 1 && x.fine(),
    ensures
        r ==> block_asks(j.den(), k.den(), x.den()),
{
    let Some(b) = &x.blocks else { return true };
    let Some(w) = x.had else { return false };
    x.slid.is_none() && check_still_asked(j, k, &closed_at_most(x, b)) && check_still_asked(
        j,
        k,
        &closed_at_least(x, b),
    ) && check_had_asked(j, k, x, w)
}

/// [`slid_asks`].
pub(super) fn check_slid_asks(j: &Joining<'_>, k: &ContractData, x: &RowsData<'_>) -> (r: bool)
    requires
        k.events@.len() == 1 && x.fine() && is_count(x.items.den()),
    ensures
        r ==> slid_asks(j.den(), k.den(), x.den()),
{
    let Some(s) = &x.slid else { return true };
    check_words_asked(j, k, x, s) && check_windows_asked(j, k, x, s) && match x.had {
        Some(w) => check_had_asked(j, k, x, w) && check_had_counted(j, k, x, w),
        None => check_items_most(j, k, x, s.window),
    }
}

/// F5 of [`read_asks`]: how long the requests are.
pub(super) fn check_lengths_asked(
    j: &Joining<'_>,
    k: &ContractData,
    x: &RowsData<'_>,
    most: i64,
) -> (r: bool)
    requires
        k.events@.len() == 1 && x.fine(),
    ensures
        r ==> still_asked(
            j.den(),
            k.den(),
            all_hold(lengths_of(x.den(), most as int), Seq::empty(), length_left(x.den())),
        ),
{
    proof {
        lemma_product_up_to(x.page as int, x.row as int, MOST as int, MOST as int);
    }
    let bounds = if x.slid.is_some() {
        one_bound(x.requests)
    } else {
        one_bound(&num(most).linear)
    };
    let left = with_gone(with_word(num(x.page * x.row), -1, entry_data(x.len, 0, 0)), x, x.page, 0);
    check_still_asked(j, k, &holds_all(bounds, no_guards(), left))
}

/// [`read_asks`], for the table rows `held`, where [`slid_asks`] holds.
pub(super) fn check_read_asks(
    j: &Joining<'_>,
    k: &ContractData,
    x: &RowsData<'_>,
    most: i64,
    held: &VarData,
) -> (r: bool)
    requires
        k.events@.len() == 1 && 0 <= most <= MOST,
        x.fine() && is_count(x.requests.den()) && slid_asks(j.den(), k.den(), x.den())
            && block_asks(j.den(), k.den(), x.den()),
    ensures
        r ==> read_asks(j.den(), k.den(), x.den(), most as int, held.den()),
{
    proof {
        lemma_product_up_to(x.page as int, x.row as int, MOST as int, MOST as int);
    }
    let each = || -> (r: Vec<LinearData>)
        ensures
            linears_den(r@) == seq![number(most as int).linear],
        {
            let r = one(num(most).linear);
            assert(linears_den(r@) =~= seq![number(most as int).linear]);
            r
        };
    let point = Vec::new();
    let once = Vec::new();
    let rows = one(with_var(num(0), x.row, held).linear);
    let live = one(copy_linear(x.requests));
    proof {
        assert(linears_den(point@) =~= Seq::<Linear>::empty());
        assert(linears_den(once@) =~= Seq::<Linear>::empty());
        assert(x.requests.den().terms.len() == x.requests.terms@.len());
        assert(linears_den(rows@) =~= seq![and_var(number(0), x.row as int, held.den()).linear]);
        assert(linears_den(live@) =~= seq![x.den().requests]);
        reveal(AssertData::den);
    }
    let few = holds_all(once, no_guards(), with_var(num(most), -1, &x.requests.terms[0].1));
    let there = holds_all(point, no_guards(), with_var(num(-most), 1, held));
    let listed = holds_all(rows, no_guards(), with_word(num(0), 1, entry_data(x.table, 0, 0)));
    let begun = holds_all(each(), no_guards(), with_word(num(0), 1, entry_data(x.first, 0, 0)));
    let rising = holds_all(
        each(),
        no_guards(),
        with_word(with_word(num(0), 1, entry_data(x.first, 0, 1)), -1, entry_data(x.first, 0, 0)),
    );
    let enough = holds_all(live, no_guards(), with_before(num(0), x, 0));
    check_still_asked(j, k, &few) && check_lengths_asked(j, k, x, most) && check_still_asked(
        j,
        k,
        &there,
    ) && check_still_asked(j, k, &listed) && check_still_asked(j, k, &begun) && check_still_asked(
        j,
        k,
        &rising,
    ) && check_still_asked(j, k, &enough)
}

/// Whether `k` asks for the facts of the read, for some rows of the table and requests below
/// `most`.
pub(super) fn check_asks_below(
    j: &Joining<'_>,
    k: &ContractData,
    x: &RowsData<'_>,
    most: i64,
) -> (r: bool)
    requires
        k.events@.len() == 1 && 0 <= most <= MOST,
        x.fine() && is_count(x.requests.den()) && slid_asks(j.den(), k.den(), x.den())
            && block_asks(j.den(), k.den(), x.den()),
    ensures
        r ==> exists|held: Var| #[trigger] read_asks(j.den(), k.den(), x.den(), most as int, held),
{
    let fs = &k.events[0].int_pre;
    let mut i: usize = 0;
    while i < fs.len()
        invariant
            fs == &k.events@[0].int_pre && k.events@.len() == 1 && 0 <= most <= MOST,
            x.fine() && is_count(x.requests.den()) && slid_asks(j.den(), k.den(), x.den())
                && block_asks(j.den(), k.den(), x.den()),
            i <= fs@.len(),
        decreases fs@.len() - i,
    {
        if let AssertData::AllHold { rank, conclusion, .. } = &fs[i] {
            let l = &conclusion.linear;
            if *rank == 0 && l.constant == -most && l.terms.len() == 1 && l.terms[0].0 == 1
                && check_read_asks(j, k, x, most, &l.terms[0].1) {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Whether `k` asks for the facts of the read. How many requests they speak of is the constant of
/// the fact that bounds the step's own.
pub(super) fn check_some_read_asks(j: &Joining<'_>, k: &ContractData, x: &RowsData<'_>) -> (r: bool)
    requires
        k.events@.len() == 1 && x.fine() && is_count(x.requests.den()) && is_count(x.items.den()),
    ensures
        r ==> exists|most: int, held: Var| #[trigger]
            read_asks(j.den(), k.den(), x.den(), most, held),
{
    assert(x.requests.den().terms.len() == x.requests.terms@.len());
    if !check_slid_asks(j, k, x) || !check_block_asks(j, k, x) {
        return false;
    }
    let fs = &k.events[0].int_pre;
    let mut i: usize = 0;
    while i < fs.len()
        invariant
            fs == &k.events@[0].int_pre && k.events@.len() == 1,
            x.fine() && is_count(x.requests.den()) && x.requests.terms@.len() == 1,
            slid_asks(j.den(), k.den(), x.den()) && block_asks(j.den(), k.den(), x.den()),
            i <= fs@.len(),
        decreases fs@.len() - i,
    {
        if let AssertData::AllHold { rank, conclusion, .. } = &fs[i] {
            let l = &conclusion.linear;
            if *rank == 0 && 0 <= l.constant && l.constant <= MOST && l.terms.len() == 1
                && l.terms[0].0 == -1 && var_eq(&l.terms[0].1, &x.requests.terms[0].1)
                && check_asks_below(j, k, x, l.constant) {
                return true;
            }
        }
        i += 1;
    }
    false
}

} // verus!
