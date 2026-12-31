//! A row, or a weight, of several pieces, one behind the other: `gate: WIDTH | up: WIDTH`. A text
//! gives each its name; [`Pieces::next`] gives the elements that it has.
use crate::boxes::*;
use crate::buffer::*;
use crate::num::*;
use crate::num::{add, mul};
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// Some elements of each row of a buffer, one behind the other.
#[derive(Clone, Copy)]
pub struct Piece {
    /// The buffer.
    pub of: Buf,
    /// The elements of a row before it; none where the pieces have more than a size holds.
    pub from: Option<usize>,
    /// Its own.
    pub size: usize,
}

/// The pieces of a buffer's rows that were taken, from the first element on.
pub struct Pieces {
    of: Buf,
    taken: Option<usize>,
}

impl Pieces {
    /// The elements of the pieces so far; none where they are more than a size holds.
    pub closed spec fn taken(self) -> Option<int> {
        match self.taken {
            Some(n) => Some(n as int),
            None => None,
        }
    }

    /// The elements of a row; all of a buffer without rows.
    pub closed spec fn row(self) -> int {
        match (self.of.len, self.of.rows) {
            (Some(n), _) => n as int,
            (None, RowCount::Known(n)) => n as int,
            (None, RowCount::Live(n)) => n.size as int,
            (None, RowCount::Refused(_)) => 0,
        }
    }

    /// None of `x` yet.
    pub fn of(x: Buf) -> (r: Pieces)
        ensures
            r.taken() == Some(0int),
    {
        Pieces { of: x, taken: Some(0) }
    }

    /// The next `size` elements.
    pub fn next(&mut self, size: usize) -> (r: Piece)
        ensures
            r.size == size,
            r.from matches Some(from) ==> old(self).taken() == Some(from as int),
            final(self).taken() matches Some(n) ==> r.from is Some && n == r.from->Some_0 + size,
    {
        let from = self.taken;
        self.taken = match from {
            Some(n) => n.checked_add(size),
            None => None,
        };
        Piece { of: self.of, from, size }
    }

    /// WhyNot the pieces are refused: they do not fill the rows.
    pub fn rest(&self) -> (r: Option<WhyNot>)
        ensures
            r is None ==> self.taken() == Some(self.row()),
    {
        let row = match self.of.len {
            Some(n) => n,
            None => match self.of.rows {
                RowCount::Live(n) => n.size,
                RowCount::Known(n) => n,
                RowCount::Refused(_) => 0,
            },
        };
        match self.taken {
            Some(n) if n == row => None,
            _ => Some("the pieces of a row do not fill it"),
        }
    }
}

/// The byte at which element `e` of the piece `x` begins in row `t`; of a buffer without rows every
/// `t` has the one piece.
// verus-lint: allow(no-new-open-spec): the meaning of a buffer's shape, which a reader of a contract reads
pub open spec fn piece_at(x: Piece, t: int, e: int) -> int {
    (x.of.format.bits / 8) * ((if x.of.len is Some {
        x.of.stride * t
    } else {
        0
    }) + x.from->Some_0 + e)
}

/// The view `v` shows element `e` of the piece `x` of row `t` at the point `[t, 0, e]`, over `n`
/// rows, and nothing else.
pub closed spec fn shows_piece<N: IntoNum>(v: View, x: Piece, n: N) -> bool {
    &&& x.from is Some
    &&& v.rank == 3 && v.bounds.len() == 3 && v.guards.len() == 0 && v.cells.len() == 1
    &&& v.cells[0].buffer == BufferId(x.of.ix.0 as nat) && v.cells[0].dtype.width
        == x.of.format.bits / 8
    &&& forall|m: Mem, args: Args, pt: Point| #[trigger]
        n.val(m, args, pt) == eval_linear(args, pt, v.bounds[0])
    &&& forall|args: Args, pt: Point| #[trigger] eval_linear(args, pt, v.bounds[1]) == Some(1int)
    &&& forall|args: Args, pt: Point| #[trigger]
        eval_linear(args, pt, v.bounds[2]) == Some(x.size as int)
    &&& forall|m: Mem, args: Args, pt: Point|
        pt.len() == 3 ==> #[trigger] eval_affine(m, args, pt, v.cells[0].offset) == Some(
            piece_at(x, pt[0], pt[2]),
        )
}

/// The byte at which element `e` of the piece `x` begins in row `t`.
fn piece_place(x: Piece, t: Coord, e: Coord) -> (r: Num)
    ensures
        r.ok() ==> x.from is Some && forall|m: Mem, args: Args, pt: Point|
            #![trigger r.says(m, args, pt)]
            t.place < pt.len() && e.place < pt.len() ==> r.says(m, args, pt) == Some(
                piece_at(x, pt[t.place as int], pt[e.place as int]),
            ),
{
    proof {
        reveal(always::<usize>);
    }
    let from = match x.from {
        Some(from) => from.num(),
        None => refused("the pieces have more elements than a size holds"),
    };
    let ghost before = from;
    let width = size(x.of.format);
    let ghost wide = width;
    let inside = add(from, e);
    let ghost inner = inside;
    let ghost row: Num = arbitrary();
    let place = match x.of.len {
        Some(_) => {
            let rows = mul(x.of.stride, t);
            proof {
                row = rows;
            }
            add(rows, inside)
        },
        None => inside,
    };
    let ghost placed = place;
    let r = mul(width, place);
    proof {
        if r.ok() {
            let w = (x.of.format.bits / 8) as int;
            assert forall|m: Mem, args: Args, pt: Point|
                #![trigger r.says(m, args, pt)]
                t.place < pt.len() && e.place < pt.len() implies r.says(m, args, pt) == Some(
                piece_at(x, pt[t.place as int], pt[e.place as int]),
            ) by {
                let (a, b) = (pt[t.place as int], pt[e.place as int]);
                assert(wide.val(m, args, pt) == Some(w));
                assert(t.val(m, args, pt) == Some(a) && e.val(m, args, pt) == Some(b));
                assert(before.says(m, args, pt) == Some(x.from->Some_0 as int));
                assert(inner.says(m, args, pt) == Some(x.from->Some_0 + b));
                if x.of.len is Some {
                    assert(row.says(m, args, pt) == Some(x.of.stride * a));
                    assert(placed.says(m, args, pt) == Some(
                        x.of.stride * a + (x.from->Some_0 + b),
                    ));
                }
                assert(r.says(m, args, pt) == product(
                    wide.val(m, args, pt),
                    placed.val(m, args, pt),
                ));
            }
        }
    }
    r
}

/// Element `e` of the piece `x` in row `t`, over `n` rows; of a buffer without rows the piece whole
/// for each of the `n`. As an input each row has one member.
pub fn over<N: IntoNum>(x: Piece, n: N) -> (r: ViewOf)
    ensures
        r.ok() ==> n.fine() && shows_piece(r.view(false), x, n),
{
    let mut q = bounds();
    let t = q.below(n);
    let ghost b0 = q.bounds();
    let _ = q.below(1i32);
    let ghost b1 = q.bounds();
    let e = q.below(x.size);
    let ghost b2 = q.bounds();
    let at = piece_place(x, t, e);
    let ghost byte = at;
    let c = x.of.byte(at);
    let ghost cell = c.cell();
    let r = q.view(c).members(1i32);
    proof {
        if r.ok() {
            let v = r.view(false);
            assert(v.bounds == b2 && v.cells[0] == cell);
            assert(b0.len() == 1 && b1.len() == 2 && b2.len() == 3);
            assert(b2[0] == b0[0] && b2[1] == b1[1]);
            assert(v.guards =~= Seq::<Affine>::empty());
            assert(t.place == 0 && e.place == 2);
            assert forall|args: Args, pt: Point| #[trigger]
                eval_linear(args, pt, v.bounds[1]) == Some(1int) by {
                let m: Mem = arbitrary();
                assert(1i32.val(m, args, pt) == eval_linear(args, pt, v.bounds[1]));
            }
            assert forall|args: Args, pt: Point| #[trigger]
                eval_linear(args, pt, v.bounds[2]) == Some(x.size as int) by {
                let m: Mem = arbitrary();
                assert(x.size.val(m, args, pt) == eval_linear(args, pt, v.bounds[2]));
            }
            assert forall|m: Mem, args: Args, pt: Point|
                pt.len() == 3 implies #[trigger] eval_affine(m, args, pt, v.cells[0].offset)
                == Some(piece_at(x, pt[0], pt[2])) by {
                assert(byte.says(m, args, pt) == Some(piece_at(x, pt[0], pt[2])));
                assert(byte.val(m, args, pt) == eval_affine(m, args, pt, v.cells[0].offset));
            }
        }
    }
    r
}

} // verus!
