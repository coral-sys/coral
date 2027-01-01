//! **Where a part stores its rows, compared** ([`check_at_slots`], [`check_writes_at_slots`]): a
//! row for each position or for each block, and every other piece of it in the same pages.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
use super::goes_on::*;
use super::goes_on_data::*;
use super::joining::*;
use super::joining_next::affines_same;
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

/// The guards of a view that is [`at_slots`].
pub(super) fn slot_guards(x: &RowsData<'_>, slots: &WordData) -> (r: Vec<AffineData>)
    requires
        based(*slots) && x.fine(),
    ensures
        affines_den(r@) == seq![
            slot_at(slots.den()),
            and_word(
                and_dim(and_dim(number(0), x.den().page, 3), 1, 4),
                -1,
                entry_of(slots.den(), 0, 0),
            ),
            and_dim(and_dim(slot_at(slots.den()), -x.den().page, 3), -1, 4),
        ],
{
    let r = then(
        then(
            one(slot_of(slots)),
            with_word(with_dim(with_dim(num(0), x.page, 3), 1, 4), -1, entry_data(slots, 0, 0)),
        ),
        with_dim(with_dim(slot_of(slots), -x.page, 3), -1, 4),
    );
    assert(affines_den(r@) =~= seq![
        slot_at(slots.den()),
        and_word(
            and_dim(and_dim(number(0), x.den().page, 3), 1, 4),
            -1,
            entry_of(slots.den(), 0, 0),
        ),
        and_dim(and_dim(slot_at(slots.den()), -x.den().page, 3), -1, 4),
    ]);
    r
}

/// A [`Piece`] that lies in a page of `page` rows, as data, with the byte behind its last row.
#[derive(Clone, Copy)]
pub(super) struct PieceData {
    pub(super) at: i64,
    pub(super) row: i64,
    pub(super) span: i64,
    pub(super) ends: i64,
}

impl PieceData {
    pub(super) open spec fn den(self) -> Piece {
        Piece { at: self.at as int, row: self.row as int, span: self.span as int }
    }

    /// It is the piece of `v`, and lies in the pages of `x`.
    pub(super) open spec fn of(self, v: View, x: Rows) -> bool {
        &&& self.den() == piece_of(v) && self.den().fits(x.each, x.page_bytes)
        &&& self.ends == self.den().ends(x.each)
    }
}

/// [`Piece::beside`].
pub(super) fn check_beside(v: PieceData, w: PieceData) -> (r: bool)
    ensures
        r == v.den().beside(w.den()),
{
    v.row == w.row && v.at as i128 + v.span as i128 <= w.at as i128 && w.at as i128 + w.span as i128
        <= v.at as i128 + v.row as i128
}

/// [`pieces_apart`], of two that lie in pages of `page` rows.
pub(super) fn check_pieces_apart(v: PieceData, w: PieceData, Ghost(page): Ghost<int>) -> (r: bool)
    requires
        v.ends == v.den().ends(page) && w.ends == w.den().ends(page),
    ensures
        r == pieces_apart(v.den(), w.den(), page),
{
    v.ends <= w.at || w.ends <= v.at || check_beside(v, w) || check_beside(w, v)
}

/// The piece that view `v` stores, if its numbers lie in a page of `x`.
pub(super) fn read_piece(v: &ViewData, x: &RowsData<'_>) -> (r: Option<PieceData>)
    requires
        x.fine(),
    ensures
        r matches Some(u) ==> v.cells@.len() == 1 && v.bounds@.len() >= 3 && u.of(v.den(), x.den())
            && 0 < v.cells@[0].width <= 64 && 0 < v.bounds@[2].constant,
        r matches Some(u) ==> u.at == v.cells@[0].offset.linear.constant
            && v.cells@[0].offset.linear.terms@.len() == 3 && u.row
            == v.cells@[0].offset.linear.terms@[1].0,
{
    proof {
        reveal(ViewData::den);
    }
    if v.bounds.len() < 3 || v.cells.len() != 1 {
        return None;
    }
    let c = &v.cells[0];
    let (at, wide) = (c.offset.linear.constant, v.bounds[2].constant);
    if at < 0 || c.width == 0 || c.width > 64 || wide <= 0 || wide > MOST
        || c.offset.linear.terms.len() != 3 {
        return None;
    }
    let row = c.offset.linear.terms[1].0;
    let width = c.width as i64;
    proof {
        lemma_product_up_to(width as int, wide as int, 64, MOST as int);
    }
    let span = width * wide;
    let ends = row.checked_mul(x.each - 1)?.checked_add(at)?.checked_add(span)?;
    if span > row || ends > x.page_bytes {
        return None;
    }
    proof {
        assert(v.den().cells[0] == c.den());
        assert(v.den().bounds[2] == v.bounds@[2].den());
        assert(c.den().offset.linear.terms[1].0 == c.offset.linear.terms@[1].0);
    }
    Some(PieceData { at, row, span, ends })
}

/// The piece that view `v` stores, if `v` is [`at_slots`].
pub(super) fn check_at_slots(
    v: &ViewData,
    x: &RowsData<'_>,
    slots: &WordData,
    pages: &VarData,
) -> (r: Option<PieceData>)
    requires
        based(*slots) && x.fine(),
    ensures
        r matches Some(u) ==> at_slots(v.den(), x.den(), slots.den(), pages.den()) && u.of(
            v.den(),
            x.den(),
        ),
{
    let u = read_piece(v, x)?;
    let is = match &x.blocks {
        Some(b) => check_at_blocks(v, x, b.every, u, slots, pages),
        None => check_at_positions(v, x, u, slots, pages),
    };
    if is {
        Some(u)
    } else {
        None
    }
}

/// [`stores_where`].
pub(super) open spec fn past_forms(x: Rows, slots: Word, k: int) -> Seq<Affine> {
    stores_where(x, slots) + past_slot(slots, k) + seq![
        and_dim(and_dim(and_dim(number(1), x.each, 4), 1, 5), -1, 3),
        and_dim(and_dim(and_dim(number(-1), 1, 3), -x.each, 4), -1, 5),
    ]
}

/// [`slot_over`].
pub(super) fn over_slot(slots: &WordData, c: i64, k: i64) -> (r: AffineData)
    requires
        based(*slots) && k != i64::MIN,
    ensures
        r.den() == slot_over(slots.den(), c as int, k as int),
{
    with_word(with_dim(num(c), -k, 3), 1, entry_data(slots, 0, 0))
}

/// The guards of a view that is [`at_blocks`].
pub(super) fn block_guards(x: &RowsData<'_>, b: &BlocksData<'_>, slots: &WordData) -> (r: Vec<
    AffineData,
>)
    requires
        based(*slots) && x.fine() && b.fine() && x.blocks == Some(*b),
    ensures
        affines_den(r@) == past_forms(x.den(), slots.den(), b.every as int),
{
    let k = b.every;
    let live = then(one(slot_of(slots)), over_slot(slots, 1, k));
    let past = then(
        then(live, over_slot(slots, k, k)),
        with_word(with_dim(num(-1), k, 3), -1, entry_data(slots, 0, 0)),
    );
    let r = then(
        then(past, with_dim(with_dim(with_dim(num(1), x.each, 4), 1, 5), -1, 3)),
        with_dim(with_dim(with_dim(num(-1), 1, 3), -x.each, 4), -1, 5),
    );
    assert(affines_den(r@) =~= past_forms(x.den(), slots.den(), k as int));
    r
}

/// [`at_blocks`], for a view with the piece `u`.
pub(super) fn check_at_blocks(
    v: &ViewData,
    x: &RowsData<'_>,
    k: i64,
    u: PieceData,
    slots: &WordData,
    pages: &VarData,
) -> (r: bool)
    requires
        based(*slots) && x.fine() && (x.blocks matches Some(b) && b.every == k && b.fine()),
        v.cells@.len() == 1 && v.bounds@.len() >= 3 && u.of(v.den(), x.den()),
        0 < v.cells@[0].width <= 64 && 0 < v.bounds@[2].constant,
        u.at == v.cells@[0].offset.linear.constant && v.cells@[0].offset.linear.terms@.len() == 3,
        u.row == v.cells@[0].offset.linear.terms@[1].0,
    ensures
        r ==> at_blocks(v.den(), x.den(), k as int, slots.den(), pages.den()),
{
    proof {
        reveal(ViewData::den);
    }
    let Some(b) = &x.blocks else { return false };
    if v.rank != 6 || v.bounds.len() != 6 {
        return false;
    }
    let (c, wide) = (&v.cells[0], v.bounds[2].constant);
    if !linear_eq(&v.bounds[0], x.items) || !linear_eq(&v.bounds[1], &num(1).linear) || !linear_eq(
        &v.bounds[2],
        &num(wide).linear,
    ) || !linear_eq(&v.bounds[3], &with_var(num(1), x.each, pages).linear) || !linear_eq(
        &v.bounds[4],
        &with_var(num(0), 1, pages).linear,
    ) || !linear_eq(&v.bounds[5], &num(x.each).linear) {
        return false;
    }
    let guards = block_guards(x, b, slots);
    let width = c.width as i64;
    let cell = with_dim(with_dim(with_dim(num(u.at), x.page_bytes, 4), u.row, 5), width, 2);
    if !affines_same(&v.guards, &guards) || !cells_eq(&v.cells, &v.write_units) || !affine_eq(
        &c.offset,
        &cell,
    ) {
        return false;
    }
    proof {
        let (d, y) = (v.den(), x.den());
        assert(d.cells[0] == c.den());
        assert(d.bounds[2] == v.bounds@[2].den());
        assert(d.bounds =~= seq![
            y.items,
            number(1).linear,
            number(wide as int).linear,
            past_rows(y, pages.den()),
            and_var(number(0), 1, pages.den()).linear,
            number(y.each).linear,
        ]);
        assert(d.write_units == d.cells);
    }
    true
}

/// [`at_positions`], for a view with the piece `u`.
pub(super) fn check_at_positions(
    v: &ViewData,
    x: &RowsData<'_>,
    u: PieceData,
    slots: &WordData,
    pages: &VarData,
) -> (r: bool)
    requires
        based(*slots) && x.fine() && x.den().each == x.den().page,
        v.cells@.len() == 1 && v.bounds@.len() >= 3 && u.of(v.den(), x.den()),
        0 < v.cells@[0].width <= 64 && 0 < v.bounds@[2].constant,
        u.at == v.cells@[0].offset.linear.constant && v.cells@[0].offset.linear.terms@.len() == 3,
        u.row == v.cells@[0].offset.linear.terms@[1].0,
    ensures
        r ==> at_positions(v.den(), x.den(), slots.den(), pages.den()),
{
    proof {
        reveal(ViewData::den);
    }
    if v.rank != 5 || v.bounds.len() != 5 || v.guards.len() != 3 {
        return false;
    }
    let (c, wide) = (&v.cells[0], v.bounds[2].constant);
    if !linear_eq(&v.bounds[0], x.items) || !linear_eq(&v.bounds[1], &num(1).linear) || !linear_eq(
        &v.bounds[2],
        &num(wide).linear,
    ) || !linear_eq(&v.bounds[3], &with_var(num(0), 1, pages).linear) || !linear_eq(
        &v.bounds[4],
        &num(x.page).linear,
    ) {
        return false;
    }
    let guards = slot_guards(x, slots);
    let width = c.width as i64;
    let cell = with_dim(with_dim(with_dim(num(u.at), x.page_bytes, 3), u.row, 4), width, 2);
    if !affines_same(&v.guards, &guards) || !cells_eq(&v.cells, &v.write_units) || !affine_eq(
        &c.offset,
        &cell,
    ) {
        return false;
    }
    proof {
        let (d, y) = (v.den(), x.den());
        assert(d.cells[0] == c.den());
        assert(d.bounds[2] == v.bounds@[2].den());
        assert(d.bounds =~= seq![
            y.items,
            number(1).linear,
            number(wide as int).linear,
            and_var(number(0), 1, pages.den()).linear,
            number(y.page).linear,
        ]);
        assert(d.write_units == d.cells);
    }
    true
}

/// Whether a cell of `cs` lies in buffer `b`.
pub(super) fn check_cells_in(cs: &Vec<CellData>, b: u64) -> (r: bool)
    ensures
        r == cells_in(cells_den(cs@), BufferId(b as nat)),
{
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len(),
            forall|j: int|
                0 <= j < i ==> (#[trigger] cells_den(cs@)[j]).buffer != BufferId(b as nat),
        decreases cs@.len() - i,
    {
        assert(cells_den(cs@)[i as int] == cs@[i as int].den());
        if cs[i].buffer.0 == b {
            return true;
        }
        i += 1;
    }
    false
}

/// [`writes_at_slots`], for a view `v` that is itself [`at_slots`] with the piece `own`.
pub(super) fn check_writes_at_slots(
    j: &Joining<'_>,
    v: &ViewData,
    piece: PieceData,
    x: &RowsData<'_>,
    slots: &WordData,
    pages: &VarData,
) -> (r: bool)
    requires
        j.firsts_right(),
        based(*slots) && x.fine() && v.cells@.len() == 1 && piece.of(v.den(), x.den()),
    ensures
        r ==> writes_at_slots(j.den(), v.den(), x.den(), slots.den(), pages.den()),
{
    let ghost all = event(j.den()).writes;
    let b = v.cells[0].buffer.0;
    let ghost place = BufferId(b as nat);
    proof {
        reveal(ViewData::den);
        assert(v.den().cells[0] == v.cells@[0].den());
    }
    let mut own: Option<usize> = None;
    let mut i: usize = 0;
    while i < j.writes.len()
        invariant
            j.firsts_right(),
            based(*slots) && x.fine() && all == event(j.den()).writes && all.len()
                == j.writes@.len(),
            i <= j.writes@.len() && place == BufferId(b as nat),
            piece.of(v.den(), x.den()),
            own matches Some(o) ==> o < i && all[o as int] == v.den(),
            forall|m: int|
                0 <= m < i && own != Some(m as usize) && (cells_in((#[trigger] all[m]).cells, place)
                    || cells_in(all[m].write_units, place)) ==> at_slots(
                    all[m],
                    x.den(),
                    slots.den(),
                    pages.den(),
                ) && pieces_apart(piece_of(v.den()), piece_of(all[m]), x.den().each),
        decreases j.writes@.len() - i,
    {
        proof {
            reveal(Joining::firsts_right);
            assert(all[i as int] == j.writes@[i as int].den());
        }
        // Most writes lie in one buffer, and it is another.
        let only = j.writes_in[i];
        if only != b && only != u64::MAX {
            assert(!cells_in(all[i as int].cells, place) && !cells_in(
                all[i as int].write_units,
                place,
            ));
            i += 1;
            continue;
        }
        let w = j.writes[i];
        proof {
            reveal(ViewData::den);
        }
        if check_cells_in(&w.cells, b) || check_cells_in(&w.write_units, b) {
            if own.is_none() && view_eq(v, w) {
                own = Some(i);
            } else {
                let Some(other) = check_at_slots(w, x, slots, pages) else { return false };
                if !check_pieces_apart(piece, other, Ghost(x.den().each)) {
                    return false;
                }
            }
        }
        i += 1;
    }
    own.is_some()
}

} // verus!
