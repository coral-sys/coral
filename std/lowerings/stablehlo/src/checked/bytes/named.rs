//! **What a launch may write of a result, whatever its numbers are** (`named`): rectangles of
//! rows and columns, one a write view that has the same number of rows in every launch. A view of
//! the live rows alone names nothing here, since a launch may have fewer.
#[cfg(verus_keep_ghost)]
use super::super::{asked::array_at, outputs::pointer_of};
use super::super::blocks::Block;
use crate::compose::dense::{rows::is_always, stored, Starts};
#[cfg(verus_keep_ghost)]
use crate::compose::dense::Columns;
use crate::compose::formats::bytes;
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::compose::dense::rows::{reads_columns, run_of_columns};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::width, unit::*, wire::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::{array_places::*, bytes::UnitBytes, outputs::as_port, ports::*};
use coral_plan_schema::data::ViewWire;
use coral_plan_schema::ids::BufferIxWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::views_write_bytes;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_fundamental_div_mod;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `memory::View` hides

verus! {

/// Rows and columns of an array that a launch may write, whatever its numbers are.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Named {
    /// The first row.
    pub row: u64,
    /// How many.
    pub rows: u64,
    /// The first column.
    pub column: u64,
    /// How many.
    pub columns: u64,
}

impl Named {
    /// It has row `r` and column `c`.
    pub(crate) open spec fn has(self, r: int, c: int) -> bool {
        self.row <= r < self.row + self.rows && self.column <= c < self.column + self.columns
    }
}

/// Where a result of the program lies.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Lies {
    /// The buffer.
    pub buffer: BufferIxWire,
    /// Its first byte there.
    pub first: i64,
    /// The type of its elements.
    pub element: Element,
}

impl Lies {
    /// The array, for what is said of memory.
    pub(crate) open spec fn array(self) -> ArrayIn {
        array_at(self.buffer, self.first, self.element)
    }
}

/// **Result `g` of the unit lies there**, in every launch.
#[verifier::opaque]
pub(crate) open spec fn lies_at(u: UnitBytes, g: int, at: Lies) -> bool {
    &&& 0 <= g < u.p.gives.len() && u.element(g) == at.element
    &&& points_to(launch_of(u.k), pointer_of(u.p, g), at.array())
}

/// **The event may write each element of result `g` that the rectangle has**, the result being
/// rows of `wide` numbers.
#[verifier::opaque]
pub(crate) open spec fn may_write(u: UnitBytes, g: int, wide: int, n: Named) -> bool {
    forall|args: Args, m: Mem, x: int|
        u.starts(args, m) && u.has_element(g, x) && n.has(x / wide, x % wide)
            ==> #[trigger] u.is_named(args, m, g, x)
}

// ---------------------------------------------------------------- One write view
/// Where the elements of a result begin in a launch.
pub(crate) proof fn lemma_result_begins(u: UnitBytes, g: int, at: Lies, args: Args, m: Mem)
    requires
        lies_at(u, g, at),
        u.starts(args, m),
    ensures
        given_at(u.p, launch_of(u.k), args, m, g) == Some(at.array().begins(args)),
        args.base.contains_key(at.array().buffer),
{
    reveal(lies_at);
    assert(given_at(u.p, launch_of(u.k), args, m, g) is Some) by {
        reveal(UnitBytes::starts);
        reveal(placed);
    }
    lemma_points_to(launch_of(u.k), pointer_of(u.p, g), at.array(), args, m);
}

/// The view has the point of a number of its rows.
proof fn lemma_point_there(v: View, c: Columns, at: Lies, args: Args, m: Mem, of: (int, int))
    requires
        reads_columns(v, c, false, at.first as int),
        v.cells[0].dtype.width == width(at.element),
        in_items(v, args, point_of(of.0, of.1)) && 0 <= of.1 < c.count,
    ensures
        v.cells.len() == 1,
        point_ok(m, args, v, point_of(of.0, of.1)),
        eval_linear(args, point_of(of.0, of.1), v.lane) == Some(0int),
{
    let pt = point_of(of.0, of.1);
    let rd = lemma_stands(v, c, at);
    reveal(stands_in);
    assert(pt.len() == 3 && pt[0] == of.0 && pt[1] == 0 && pt[2] == of.1);
    assert forall|k: int| 0 <= k < 3 implies match #[trigger] eval_linear(args, pt, v.bounds[k]) {
        Some(b) => 0 <= pt[k] < b,
        None => false,
    } by {
        assert(k == 0 || k == 1 || k == 2);
    }
}

/// The byte of the buffer at which its cell stands there.
proof fn lemma_offset_there(v: View, c: Columns, at: Lies, args: Args, m: Mem, of: (int, int))
    requires
        reads_columns(v, c, false, at.first as int),
        v.cells[0].dtype.width == width(at.element),
        in_items(v, args, point_of(of.0, of.1)) && 0 <= of.1 < c.count,
    ensures
        eval_affine(m, args, point_of(of.0, of.1), v.cells[0].offset) == Some(
            at.first + ((c.row + of.0) * c.width + c.first + of.1) * width(at.element),
        ),
{
    let run = run_of_columns(v, c, false, at.element, at.first as int);
    let rd = lemma_stands(v, c, at);
    reveal(stands_in);
    assert(number_at(run, of.0, of.1) == (c.row + of.0) * c.width + c.first + of.1);
}

/// A cell `place` bytes behind byte `first` of its buffer.
proof fn lemma_address_there(m: Mem, args: Args, pt: Point, c: Cell, first: int, place: int)
    requires
        eval_affine(m, args, pt, c.offset) == Some(first + place),
        args.base.contains_key(c.buffer),
    ensures
        cell_addr(m, args, pt, c) == Some(addr_plus(addr_plus(args.base[c.buffer], first), place)),
{
}

/// The first byte of the cell at which a view of rows has a number.
pub(crate) proof fn lemma_cell_there(
    v: View,
    c: Columns,
    at: Lies,
    args: Args,
    m: Mem,
    of: (int, int),
)
    requires
        reads_columns(v, c, false, at.first as int),
        v.cells[0].dtype.width == width(at.element),
        v.cells[0].buffer == at.array().buffer,
        args.base.contains_key(at.array().buffer),
        in_items(v, args, point_of(of.0, of.1)) && 0 <= of.1 < c.count,
    ensures
        v.cells.len() == 1,
        point_ok(m, args, v, point_of(of.0, of.1)),
        eval_linear(args, point_of(of.0, of.1), v.lane) == Some(0int),
        cell_addr(m, args, point_of(of.0, of.1), v.cells[0]) == Some(
            addr_plus(
                at.array().begins(args),
                ((c.row + of.0) * c.width + c.first + of.1) * width(at.element),
            ),
        ),
{
    let place = ((c.row + of.0) * c.width + c.first + of.1) * width(at.element);
    lemma_point_there(v, c, at, args, m, of);
    lemma_offset_there(v, c, at, args, m, of);
    lemma_address_there(m, args, point_of(of.0, of.1), v.cells[0], at.first as int, place);
}

/// What a view of rows says holds for one reading of bytes at least, whatever the plan's is.
pub(crate) proof fn lemma_stands(v: View, c: Columns, at: Lies) -> (rd: ByteReading)
    requires
        reads_columns(v, c, false, at.first as int),
        v.cells[0].dtype.width == width(at.element),
    ensures
        stands_in(as_port(v), rd, run_of_columns(v, c, false, at.element, at.first as int)),
{
    let rd = ByteReading { codecs: arbitrary(), codec: |f: Element| v.codec, kernels: arbitrary() };
    reveal(reads_columns);
    assert((rd.codec)(at.element) == v.codec);
    rd
}

/// The bytes of a cell that is written are among the bytes that the views may write.
pub(crate) proof fn lemma_cell_written(
    m: Mem,
    args: Args,
    vs: Seq<View>,
    k: int,
    pt: Point,
    a: Addr,
    j: int,
)
    requires
        0 <= k < vs.len() && vs[k].cells.len() == 1 && vs[k].write_units == vs[k].cells,
        point_ok(m, args, vs[k], pt),
        cell_addr(m, args, pt, vs[k].cells[0]) == Some(a),
        0 <= j < vs[k].cells[0].dtype.width,
    ensures
        views_write_bytes(m, args, vs).contains(addr_plus(a, j)),
{
    let (v, y) = (vs[k], addr_plus(a, j));
    assert(cell_bytes(m, args, pt, v.write_units[0]).contains(y));
    assert(cells_bytes(m, args, pt, v.write_units).contains(y));
    assert(view_write_bytes(m, args, v).contains(y));
}

/// **A write view with a fixed number of rows names its rectangle.**
proof fn lemma_view_named(u: UnitBytes, g: int, at: Lies, k: int, c: Columns, rows: u64)
    requires
        lies_at(u, g, at),
        0 <= k < u.k.events[0].writes.len(),
        ({
            let v = u.k.events[0].writes[k];
            &&& reads_columns(v, c, false, at.first as int) && v.write_units == v.cells
            &&& forall|a: Args, pt: Point| #[trigger]
                eval_linear(a, pt, v.bounds[0]) == Some(rows as int)
            &&& v.cells[0].dtype.width == width(at.element)
            &&& v.cells[0].buffer == at.array().buffer
        }),
        c.width > 0,
    ensures
        may_write(
            u,
            g,
            c.width as int,
            Named { row: c.row, rows, column: c.first, columns: c.count },
        ),
{
    let (vs, wide) = (u.k.events[0].writes, c.width as int);
    let v = vs[k];
    let n = Named { row: c.row, rows, column: c.first, columns: c.count };
    assert(u.element(g) == at.element) by {
        reveal(lies_at);
    }
    assert forall|args: Args, m: Mem, x: int|
        u.starts(args, m) && u.has_element(g, x) && n.has(
            x / wide,
            x % wide,
        ) implies #[trigger] u.is_named(args, m, g, x) by {
        lemma_result_begins(u, g, at, args, m);
        let (i, e) = (x / wide - c.row, x % wide - c.first);
        assert(eval_linear(args, point_of(i, e), v.bounds[0]) == Some(rows as int));
        assert(in_items(v, args, point_of(i, e)));
        lemma_cell_there(v, c, at, args, m, (i, e));
        lemma_fundamental_div_mod(x, wide);
        lemma_mul_is_commutative(wide, x / wide);
        assert((c.row + i) * wide + c.first + e == x);
        assert forall|j: int| 0 <= j < width(u.element(g)) implies views_write_bytes(
            m,
            args,
            vs,
        ).contains(#[trigger] addr_plus(u.at(args, m, g, x), j)) by {
            lemma_cell_written(m, args, vs, k, point_of(i, e), u.at(args, m, g, x), j);
        }
        reveal(UnitBytes::is_named);
    }
    reveal(may_write);
}

/// The first bound of a view, where it is one number that a launch does not change.
fn fixed_rows(w: &ViewWire) -> (r: Option<u64>)
    ensures
        r matches Some(n) ==> w.bounds@.len() > 0 && forall|a: Args, pt: Point| #[trigger]
            eval_linear(a, pt, read_linear(w.bounds@[0])) == Some(n as int),
{
    if w.bounds.is_empty() {
        return None;
    }
    let items = &w.bounds[0];
    if items.constant >= 0 && is_always(items, items.constant) {
        Some(items.constant as u64)
    } else {
        None
    }
}

/// The rectangle that one write view names in every launch, where it has one.
fn names(w: &ViewWire, at: Lies, total: u64, wide: u64) -> (r: Option<Named>)
    ensures
        r matches Some(n) ==> forall|u: UnitBytes, g: int, k: int| #[trigger]
            lies_at(u, g, at) && 0 <= k < u.k.events[0].writes.len()
                && #[trigger] u.k.events[0].writes[k] == read_view(*w) ==> may_write(
                u,
                g,
                wide as int,
                n,
            ),
{
    let rows = fixed_rows(w)?;
    if w.cells.len() != 1 || w.write_units.len() != 1 || wide == 0 {
        return None;
    }
    if w.cells[0].buffer.0 != at.buffer.0 || w.cells[0].width != bytes(at.element) {
        return None;
    }
    let starts = Starts { array: at.first, table: 0 };
    let c = match stored(w, &w.bounds[0], total, starts) {
        Ok(c) => c,
        Err(_) => return None,
    };
    if c.width != wide {
        return None;
    }
    let n = Named { row: c.row, rows, column: c.first, columns: c.count };
    proof {
        crate::compose::dense::rows::lemma_view_parts(*w);
        let v = read_view(*w);
        assert(v.write_units.len() == 1) by {
            reveal(read_view);
        }
        assert forall|u: UnitBytes, g: int, k: int| #[trigger]
            lies_at(u, g, at) && 0 <= k < u.k.events[0].writes.len()
                && #[trigger] u.k.events[0].writes[k] == v implies may_write(
            u,
            g,
            wide as int,
            n,
        ) by {
            lemma_view_named(u, g, at, k, c, rows);
        }
    }
    Some(n)
}

/// **The rectangles of a result that the launch's write views name in every launch**, as rows of
/// `wide` numbers, of which it has `total`.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
pub(crate) fn named(writes: &Vec<ViewWire>, at: Lies, total: u64, wide: u64) -> (r: Vec<Named>)
    ensures
        forall|u: UnitBytes, g: int, n: int| #[trigger]
            lies_at(u, g, at) && u.k.events[0].writes == read_views(writes@) && 0 <= n < r@.len()
                ==> may_write(u, g, wide as int, #[trigger] r@[n]),
{
    let mut all: Vec<Named> = Vec::new();
    let mut i = 0;
    while i < writes.len()
        invariant
            i <= writes.len(),
            forall|u: UnitBytes, g: int, n: int| #[trigger]
                lies_at(u, g, at) && u.k.events[0].writes == read_views(writes@) && 0 <= n
                    < all@.len() ==> may_write(u, g, wide as int, #[trigger] all@[n]),
        decreases writes.len() - i,
    {
        let ghost was = all@;
        if let Some(one) = names(&writes[i], at, total, wide) {
            all.push(one);
            proof {
                assert forall|u: UnitBytes, g: int, n: int| #[trigger]
                    lies_at(u, g, at) && u.k.events[0].writes == read_views(writes@) && 0 <= n
                        < all@.len() implies may_write(u, g, wide as int, #[trigger] all@[n]) by {
                    if n < was.len() {
                        assert(all@[n] == was[n]);
                    } else {
                        assert(u.k.events[0].writes[i as int] == read_view(writes@[i as int]));
                    }
                }
            }
        }
        i += 1;
    }
    all
}

// ---------------------------------------------------------------- Several beside each other
/// Column `c` of all of the block's rows is named.
spec fn column_named(b: Block, named: Seq<Named>, c: int) -> bool {
    exists|n: int|
        0 <= n < named.len() && (#[trigger] named[n]).row <= b.row && b.row + b.rows <= named[n].row
            + named[n].rows && named[n].column <= c < named[n].column + named[n].columns
}

/// **Where each column of the block is named, each element of it is.**
proof fn lemma_all_named(b: Block, named: Seq<Named>)
    requires
        forall|c: int|
            b.column <= c < b.column + b.columns ==> #[trigger] column_named(b, named, c),
    ensures
        forall|x: int, y: int| #[trigger]
            b.has(x, y) ==> exists|n: int| 0 <= n < named.len() && #[trigger] named[n].has(x, y),
{
    assert forall|x: int, y: int| #[trigger] b.has(x, y) implies exists|n: int|
        0 <= n < named.len() && #[trigger] named[n].has(x, y) by {
        assert(column_named(b, named, y));
        let n = choose|n: int|
            0 <= n < named.len() && (#[trigger] named[n]).row <= b.row && b.row + b.rows
                <= named[n].row + named[n].rows && named[n].column <= y < named[n].column
                + named[n].columns;
        assert(named[n].has(x, y));
    }
}

/// How far the block's columns are named, from its first to before `at`, once `n` is looked at too.
fn goes_on(b: &Block, end: u64, n: &Named, at: u64) -> (r: u64)
    requires
        end == b.row + b.rows,
    ensures
        at <= r,
        at < r ==> n.row <= b.row && b.row + b.rows <= n.row + n.rows && n.column <= at && r
            == n.column + n.columns,
{
    let (Some(rows), Some(columns)) = (
        n.row.checked_add(n.rows),
        n.column.checked_add(n.columns),
    ) else {
        return at;
    };
    if n.row <= b.row && end <= rows && n.column <= at && columns > at {
        columns
    } else {
        at
    }
}

/// **Whether the named rectangles have every element of the block**: one has it whole, or those
/// that have all of its rows have its columns, one behind the other.
#[allow(clippy::ptr_arg, reason = "the statement reads the list")]
pub(crate) fn all_named(b: &Block, named: &Vec<Named>) -> (r: bool)
    ensures
        r ==> forall|x: int, y: int| #[trigger]
            b.has(x, y) ==> exists|n: int| 0 <= n < named@.len() && #[trigger] named@[n].has(x, y),
{
    let (Some(end), Some(last)) = (
        b.row.checked_add(b.rows),
        b.column.checked_add(b.columns),
    ) else {
        return false;
    };
    let mut at = b.column;
    let mut round = 0;
    // Each round that goes on goes on by one of the list, so there are no more rounds than those.
    while round < named.len()
        invariant
            end == b.row + b.rows && last == b.column + b.columns && b.column <= at,
            forall|c: int| b.column <= c < at ==> #[trigger] column_named(*b, named@, c),
        decreases named.len() - round,
    {
        let mut n = 0;
        while n < named.len()
            invariant
                n <= named.len(),
                end == b.row + b.rows && b.column <= at,
                forall|c: int| b.column <= c < at ==> #[trigger] column_named(*b, named@, c),
            decreases named.len() - n,
        {
            let to = goes_on(b, end, &named[n], at);
            proof {
                assert forall|c: int| b.column <= c < to implies #[trigger] column_named(
                    *b,
                    named@,
                    c,
                ) by {
                    if at <= c {
                        assert(named@[n as int].column <= c);
                    }
                }
            }
            at = to;
            n += 1;
        }
        round += 1;
    }
    proof {
        if at >= last {
            lemma_all_named(*b, named@);
        }
    }
    at >= last
}

} // verus!
