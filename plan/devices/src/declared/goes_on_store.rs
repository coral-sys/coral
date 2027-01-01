//! **The points of a store at the slots of a step, in numbers** ([`Step::lemma_store_point`]): the
//! item, the page and the row that its slot names, and where its bytes lie. A number that is read
//! shares no byte with one that is stored at another place ([`Step::lemma_other_place`]).
//!
//! It stands apart from `goes_on_step`, whose proofs are of positions and know nothing of the bytes
//! of a row.
#[cfg(verus_keep_ghost)]
use super::goes_on::*;
#[cfg(verus_keep_ghost)]
use super::goes_on_blocks::*;
#[cfg(verus_keep_ghost)]
use super::goes_on_read::*;
#[cfg(verus_keep_ghost)]
use super::goes_on_step::*;
use super::goes_on_step::Step; // its impl stands in a plain build too
#[cfg(verus_keep_ghost)]
use super::goes_on_terms::*;
#[cfg(verus_keep_ghost)]
use super::pieces::*;
#[cfg(verus_keep_ghost)]
use super::rows_of_pages::*;
#[cfg(verus_keep_ghost)]
use coral_math::pages::lemma_in_part;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_unary_negation;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The forms
/// The page of a point of a store, and the row in it: its last two coordinates.
pub(super) open spec fn page_and_row(w: Point) -> (int, int) {
    (w[w.len() - 2], w[w.len() - 1])
}

/// What the numbers of a point of a store say: item, the one member, number, and the page and the
/// row in it whose last position is the item's slot. In blocks one coordinate more stands in front
/// of these two, the row of the pool and one.
pub(super) open spec fn puts_at(s: Step, wide: int, w: Point) -> bool {
    let (n, (p, i)) = (s.rows(), page_and_row(w));
    &&& w.len() == if s.x.blocks is Some {
        6nat
    } else {
        5
    }
    &&& 0 <= w[0] < n.items && w[1] == 0 && 0 <= w[2] < wide
    &&& 0 <= p < n.pages && 0 <= i < n.each
    &&& 0 <= n.at(w[0]) && n.at(w[0]) == n.row(p, n.ends(i))
    &&& s.x.blocks is Some ==> w[3] == n.each * p + i + 1
}

/// `v` stores at the slots.
#[verifier::opaque]
pub(super) open spec fn store_form(v: View, x: Rows, slots: Word, pages: Var) -> bool {
    at_slots(v, x, slots, pages)
}

pub(super) open spec fn store_guards(x: Rows, slots: Word) -> Seq<Affine> {
    seq![
        slot_at(slots),
        and_word(and_dim(and_dim(number(0), x.page, 3), 1, 4), -1, entry_of(slots, 0, 0)),
        and_dim(and_dim(slot_at(slots), -x.page, 3), -1, 4),
    ]
}

pub(super) open spec fn store_bounds(x: Rows, pages: Var, wide: int) -> Seq<Linear> {
    seq![
        x.items,
        number(1).linear,
        number(wide).linear,
        and_var(number(0), 1, pages).linear,
        number(x.page).linear,
    ]
}

pub(super) open spec fn store_cell(x: Rows, u: Piece, width: int) -> Affine {
    and_dim(and_dim(and_dim(number(u.at), x.page_bytes, 3), u.row, 4), width, 2)
}

/// What the form is, term by term, where each position has a row.
proof fn lemma_position_terms(v: View, x: Rows, slots: Word, pages: Var)
    requires
        store_form(v, x, slots, pages) && x.blocks is None,
    ensures
        v.rank == 5 && v.bounds == store_bounds(x, pages, v.bounds[2].constant),
        v.guards == store_guards(x, slots),
        v.cells[0].offset == store_cell(x, piece_of(v), v.cells[0].dtype.width as int),
{
    reveal(store_form);
}

/// What it says of the store's cell and its piece in every case.
pub(super) proof fn lemma_store_terms(v: View, x: Rows, slots: Word, pages: Var)
    requires
        store_form(v, x, slots, pages),
    ensures
        v.bounds[2] == number(v.bounds[2].constant).linear,
        v.cells.len() == 1 && v.write_units == v.cells,
        0 < v.bounds[2].constant && piece_of(v).fits(x.each, x.page_bytes),
{
    reveal(store_form);
    let bs = v.bounds;
    assert(bs[2] == number(v.bounds[2].constant).linear);
}

/// Two cells of one buffer share no byte if one ends before the other begins.
pub(super) proof fn lemma_cells_apart(m: Mem, args: Args, x: (Point, Cell), y: (Point, Cell))
    requires
        x.1.buffer == y.1.buffer,
        val(m, args, x.0, x.1.offset) matches Some(a) && val(m, args, y.0, y.1.offset) matches Some(
            b,
        ) && (a + x.1.dtype.width <= b || b + y.1.dtype.width <= a),
    ensures
        cell_bytes(m, args, x.0, x.1).disjoint(cell_bytes(m, args, y.0, y.1)),
{
    reveal(val);
    let (s, t) = (cell_bytes(m, args, x.0, x.1), cell_bytes(m, args, y.0, y.1));
    assert forall|b: Addr| !(#[trigger] s.contains(b) && t.contains(b)) by {}
}

// ---------------------------------------------------------------- The points
impl Step {
    /// The guards of a store at the slots.
    pub(super) proof fn lemma_store_guards(self, w: Point)
        requires
            self.ready(),
            w.len() == 5 && 0 <= w[0] < self.rows().items,
        ensures
            guards_hold(self.m, self.args, w, store_guards(self.x, self.slots)) <==> 0
                <= self.rows().at(w[0]) && self.rows().at(w[0]) == self.rows().row(w[3], w[4]),
    {
        let (m, args, n, x) = (self.m, self.args, self.rows(), self.x);
        let gs = store_guards(x, self.slots);
        self.lemma_slot(w[0]);
        lemma_mul_unary_negation(x.page, w[3]);
        broadcast use group_values;

        assert(w[0] + 0 == w[0]);
        assert(val(m, args, w, gs[0]) == Some(n.at(w[0])));
        assert(val(m, args, w, gs[1]) == Some(n.row(w[3], w[4]) - n.at(w[0])));
        assert(val(m, args, w, gs[2]) == Some(n.at(w[0]) - n.row(w[3], w[4])));
        lemma_three_guards(m, args, w, gs);
    }

    /// **The points of a store at the slots, in numbers.**
    pub(super) proof fn lemma_store_point(self, v: View, w: Point)
        requires
            self.ready() && store_form(v, self.x, self.slots, self.pages),
        ensures
            point_ok(self.m, self.args, v, w) <==> puts_at(self, v.bounds[2].constant, w),
    {
        if self.x.blocks is Some {
            self.lemma_block_point(v, w);
        } else {
            self.lemma_position_point(v, w);
        }
    }

    /// The same where each position has a row.
    proof fn lemma_position_point(self, v: View, w: Point)
        requires
            self.ready() && store_form(v, self.x, self.slots, self.pages) && self.x.blocks is None,
        ensures
            point_ok(self.m, self.args, v, w) <==> puts_at(self, v.bounds[2].constant, w),
    {
        let (args, x, wide) = (self.args, self.x, v.bounds[2].constant);
        lemma_position_terms(v, x, self.slots, self.pages);
        let bs = store_bounds(x, self.pages, wide);
        self.lemma_sized();
        lemma_box_of_five(args, w, bs);
        assert(bs[0] == x.items && x.page == x.each);
        assert(bound(args, w, bs[1]) == Some(1int) && bound(args, w, bs[2]) == Some(wide) && bound(
            args,
            w,
            bs[4],
        ) == Some(x.page)) by {
            broadcast use lemma_bound_number;

        }
        assert(bound(args, w, bs[3]) == plus(Some(0int), 1, var_val(args, w, self.pages))) by {
            lemma_bound_var(args, w, 1, self.pages);
        }
        if w.len() == 5 && 0 <= w[0] < self.rows().items {
            self.lemma_store_guards(w);
            assert(self.rows().ends(w[4]) == w[4]) by {
                assert(1 * w[4] == w[4]);
            }
        }
    }

    /// Where the cell of a store lies at a point.
    pub(super) proof fn lemma_store_cell(self, v: View, w: Point)
        requires
            store_form(v, self.x, self.slots, self.pages),
            w.len() == if self.x.blocks is Some {
                6nat
            } else {
                5
            },
        ensures
            val(self.m, self.args, w, v.cells[0].offset) == Some(
                self.x.page_bytes * page_and_row(w).0 + piece_of(v).at + piece_of(v).row
                    * page_and_row(w).1 + v.cells[0].dtype.width * w[2],
            ),
    {
        if self.x.blocks is Some {
            self.lemma_block_at(v, w);
        } else {
            lemma_position_terms(v, self.x, self.slots, self.pages);
            let (u, width) = (piece_of(v), v.cells[0].dtype.width as int);
            assert(val(self.m, self.args, w, store_cell(self.x, u, width)) == Some(
                u.at + self.x.page_bytes * w[3] + u.row * w[4] + width * w[2],
            )) by {
                broadcast use group_values;

            }
        }
    }

    /// The bytes of a number of the read share none with those of a number that is stored, if the
    /// two stand at two rows of the pool or are of two pieces that are apart. `u` is the piece that
    /// the read has of a row, and `on` its page, its row and its number.
    pub(super) proof fn lemma_other_place(
        self,
        c: (Point, Cell),
        (u, wide): (Piece, int),
        on: (int, int, int),
        v: View,
        w: Point,
    )
        requires
            store_form(v, self.x, self.slots, self.pages) && puts_at(self, v.bounds[2].constant, w),
            u.fits(self.x.each, self.x.page_bytes) && u.span == c.1.dtype.width * wide,
            0 <= on.1 < self.x.each && 0 <= on.2 < wide,
            val(self.m, self.args, c.0, c.1.offset) == Some(
                self.x.page_bytes * on.0 + u.at + u.row * on.1 + c.1.dtype.width * on.2,
            ),
            pieces_apart(u, piece_of(v), self.x.each) || (u == piece_of(v) && self.rows().at(w[0])
                != self.rows().row(on.0, self.rows().ends(on.1))),
            c.1.buffer == v.cells[0].buffer,
        ensures
            cell_bytes(self.m, self.args, c.0, c.1).disjoint(
                cell_bytes(self.m, self.args, w, v.cells[0]),
            ),
    {
        self.lemma_store_cell(v, w);
        lemma_store_terms(v, self.x, self.slots, self.pages);
        let (d, y) = (v.cells[0], piece_of(v));
        let (p, i) = page_and_row(w);
        lemma_pieces_apart(self.x.each, self.x.page_bytes, (u, on.0, on.1), (y, p, i));
        lemma_in_part(0, c.1.dtype.width as int, wide, on.2);
        lemma_in_part(0, d.dtype.width as int, v.bounds[2].constant, w[2]);
        lemma_cells_apart(self.m, self.args, c, (w, d));
    }
}

} // verus!
