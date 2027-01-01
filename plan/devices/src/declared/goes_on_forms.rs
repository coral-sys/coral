//! **The forms of a read, compared** ([`check_reads_rows`]), and of the port that is cut where the
//! step begins with the items that go on behind it ([`check_before`], [`check_own`]).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
use super::goes_on::*;
use super::goes_on_data::*;
use super::goes_on_words::*;
use super::joining_next::affines_same;
use coral_plan_ir::data::*;
use coral_plan_ir::terms::*;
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

/// The guards of [`reads_rows`] behind those of the pin.
pub(super) open spec fn place_forms(x: Rows) -> Seq<Affine> {
    seq![
        up_to_own(x),
        and_gone(
            and_low(and_dim(and_dim(and_dim(number(0), 1, 1), -x.each, 4), -1, 5), x, 1),
            x,
            -x.page,
            3,
        ),
        and_gone(
            and_low(and_dim(and_dim(and_dim(number(0), -1, 1), x.each, 4), 1, 5), x, -1),
            x,
            x.page,
            3,
        ),
    ]
}

/// [`members_of`].
pub(super) fn all_members(x: &RowsData<'_>) -> (r: AffineData)
    requires
        x.fine(),
    ensures
        r.den() == members_of(x.den()),
{
    match &x.blocks {
        Some(b) => with_word(num(0), 1, entry_data(b.closed, 0, 0)),
        None => with_low(with_behind(with_dim(num(1), 1, 0), x, 3), x, -1),
    }
}

/// [`up_to_own`].
pub(super) fn own_end(x: &RowsData<'_>) -> (r: AffineData)
    requires
        x.fine(),
    ensures
        r.den() == up_to_own(x.den()),
{
    match &x.blocks {
        Some(b) => with_word(with_dim(num(-1), -1, 1), 1, entry_data(b.closed, 0, 0)),
        None => with_low(with_behind(with_dim(with_dim(num(0), 1, 0), -1, 1), x, 3), x, -1),
    }
}

/// [`had_of`].
pub(super) fn old_members(x: &RowsData<'_>) -> (r: AffineData)
    requires
        x.fine(),
    ensures
        r.den() == had_of(x.den()),
{
    match x.had {
        Some(w) => with_word(
            num(0),
            1,
            entry_data(
                w,
                if x.blocks.is_some() {
                    3
                } else {
                    0
                },
                0,
            ),
        ),
        None => with_low(with_before(num(0), x, 3), x, -1),
    }
}

/// [`all_there_before`].
pub(super) fn old_end(x: &RowsData<'_>) -> (r: AffineData)
    requires
        x.fine(),
    ensures
        r.den() == all_there_before(x.den()),
{
    let k = match &x.blocks {
        Some(b) => b.every,
        None => 1,
    };
    with_low(with_before(with_dim(num(-k), -k, 1), x, 3), x, -1)
}

/// Whether `own` is [`own_of`] what port `q` names, of a part that asks for `fs`.
pub(super) fn check_own(q: &PortData, fs: &Vec<AssertData>, own: &OwnItemsData) -> (r: bool)
    ensures
        r ==> own.den() == own_of(rows_in(asserts_den(fs@), q.den())),
{
    let Some(x) = read_rows(q, fs) else { return false };
    match &x.blocks {
        Some(b) => {
            let last = with_word(
                with_word(
                    with_word(num(-1), 1, entry_data(x.first, 3, 1)),
                    -1,
                    entry_data(x.len, 3, 0),
                ),
                b.every,
                entry_data(b.closed, 0, 0),
            );
            own.every == b.every as u64 && affine_eq(&own.last, &last)
        },
        None => own.check_up_to_reader(),
    }
}

pub(super) fn place_guards(own: Vec<AffineData>, x: &RowsData<'_>) -> (r: Vec<AffineData>)
    requires
        x.fine(),
    ensures
        affines_den(r@) == affines_den(own@) + place_forms(x.den()) + on_list(x.den()),
{
    let ghost was = affines_den(own@);
    let ends = own_end(x);
    let no_less = with_gone(
        with_low(with_dim(with_dim(with_dim(num(0), 1, 1), -x.each, 4), -1, 5), x, 1),
        x,
        -x.page,
        3,
    );
    let no_more = with_gone(
        with_low(with_dim(with_dim(with_dim(num(0), -1, 1), x.each, 4), 1, 5), x, -1),
        x,
        x.page,
        3,
    );
    let r = then(then(then(own, ends), no_less), no_more);
    assert(affines_den(r@) =~= was + place_forms(x.den()));
    with_list(r, x)
}

/// [`reads_rows`].
pub(super) fn check_reads_rows(q: &PortData, x: &RowsData<'_>) -> (r: bool)
    requires
        x.fine() && x.den().items == q.den().view.bounds[0] && x.den().wide
            == q.den().view.bounds[2] && x.den().requests == q.den().view.bounds[3],
        q.view.cells@.len() == 1 && q.view.bounds@.len() == 6,
    ensures
        r ==> reads_rows(q.den(), x.den()),
{
    proof {
        reveal(ViewData::den);
    }
    let Some(pin) = &q.pin else { return false };
    if !q.zero.is_empty() || q.mirror.is_some() || q.view.rank != 6 {
        return false;
    }
    let own = then(one(after_first(x, 0, 3)), ahead_of_last(x, 0, 3));
    if !affines_same(&pin.guards, &own) || !linear_eq(&pin.count, x.requests) {
        return false;
    }
    if !affine_eq(&q.members, &all_members(x)) {
        return false;
    }
    let b = &q.view.bounds;
    if !linear_eq(&b[1], &num(reach_of(x)).linear) || !linear_eq(&b[4], &num(x.row).linear)
        || !linear_eq(&b[5], &num(x.each).linear) {
        return false;
    }
    let guards = place_guards(own, x);
    if !affines_same(&q.view.guards, &guards) {
        return false;
    }
    let cell = with_word(
        with_dim(with_dim(num(x.at), x.row_bytes, 5), x.step, 2),
        x.page_bytes,
        page_entry(x.table, x.row, 3, 4),
    );
    if !affine_eq(&q.view.cells[0].offset, &cell) {
        return false;
    }
    proof {
        let (d, y) = (q.den(), x.den());
        let two = seq![from_first(y, 0, 3), to_last(y, 0, 3)];
        lemma_pinned(pin.den());
        assert(affines_den(own@) =~= two);
        assert(d.pin.get() == Some(Pin { guards: two, count: y.requests }));
        assert(affines_den(q.zero@).len() == 0);
        assert(d.view.bounds =~= seq![
            y.items,
            number(most_read(y)).linear,
            y.wide,
            y.requests,
            number(y.row).linear,
            number(y.each).linear,
        ]);
        assert(d.view.cells[0] == q.view.cells@[0].den());
    }
    true
}

/// The port [`cut`] of `q`, of a part that asks for `fs`, compared with `b`: whether `b` is that
/// port, word for word.
pub(super) fn check_before(q: &PortData, fs: &Vec<AssertData>, b: &PortData) -> (r: bool)
    ensures
        r ==> cut(q.den(), rows_in(asserts_den(fs@), q.den())) == b.den(),
{
    proof {
        reveal(ViewData::den);
    }
    let Some(x) = read_rows(q, fs) else { return false };
    let (v, w) = (&q.view, &b.view);
    let (Some(p), Some(o)) = (&q.pin, &b.pin) else { return false };
    if v.guards.len() != w.guards.len() || v.guards.len() <= 2 || !q.zero.is_empty()
        || !b.zero.is_empty() || q.mirror.is_some() || b.mirror.is_some() || !affines_same(
        &p.guards,
        &o.guards,
    ) || !linear_eq(&p.count, &o.count) {
        return false;
    }
    if v.rank != w.rank || v.codec != w.codec || !linear_eq(&v.lane, &w.lane) || !linears_eq(
        &v.bounds,
        &w.bounds,
    ) || !cells_eq(&v.cells, &w.cells) || !cells_eq(&v.write_units, &w.write_units) {
        return false;
    }
    if !affine_eq(&b.members, &old_members(&x)) || !affine_eq(&w.guards[2], &old_end(&x)) {
        return false;
    }
    let mut i: usize = 0;
    while i < v.guards.len()
        invariant
            i <= v.guards@.len() && v.guards@.len() == w.guards@.len(),
            forall|j: int|
                0 <= j < i && j != 2 ==> (#[trigger] v.guards@[j]).den() == w.guards@[j].den(),
        decreases v.guards@.len() - i,
    {
        if i != 2 && !affine_eq(&v.guards[i], &w.guards[i]) {
            return false;
        }
        i += 1;
    }
    proof {
        let (d, e) = (cut(q.den(), x.den()), b.den());
        assert(affines_den(q.zero@) =~= affines_den(b.zero@));
        assert(p.den() == o.den());
        assert(d.view.guards =~= e.view.guards);
        assert(d.view == e.view);
    }
    true
}

} // verus!
