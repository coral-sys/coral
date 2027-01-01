//! **A listed position before a row's window is a number** (`lemma_before_the_window`). The port
//! does not show it: its members begin at the first position that the row sees. But the unit's
//! promise speaks of a row only if the port's own view, read at members below 0, has numbers
//! wherever its guards let such a member through ([`crate::meaning::requests`],
//! `numbers_before_first`). Here is that these members are just the listed positions before the
//! window, element by element of the program's pool. The pinned kernel reads them, and gives them
//! the weight 0.
#[cfg(verus_keep_ghost)]
use crate::ir::float_format;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, requests::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::{array_places::*, compose::*, paged_port::*, paged_view::*, ports::lemma_one_cell};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::*, memory::*};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Scalar;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_fundamental_div_mod;
use vstd::prelude::*;

verus! {

/// The point of a listed position `k` before the window of row `i`: its member is counted below 0,
/// and it is a point of the port's view in all else.
proof fn lemma_point_before(
    u: Lowered,
    p: nat,
    x: PoolWithTables,
    r: ProgramLaunch,
    (i, q): (int, int),
    (k, e): (int, int),
)
    requires
        p < u.k.inputs.len() && pool_view(u.k.inputs[p as int], u.rd, x),
        x.sound(r.m0, r.args) && x.is_row(r.m0, r.args, i, q),
        0 <= k < x.from(r.m0, r.args, i, q) <= x.had(r.m0, r.args, q) <= x.listed * x.page,
        x.sees(r.m0, r.args, i, q) <= x.had(r.m0, r.args, q),
        0 <= e < x.dim && 0 < x.page,
    ensures
        before_the_first(
            r.m0,
            r.args,
            u.k.inputs[p as int].view,
            i,
            paged_point(x, i, q, (k - x.from(r.m0, r.args, i, q), k), e),
        ),
{
    let (m, args, v) = (r.m0, r.args, u.k.inputs[p as int].view);
    let from = x.from(m, args, i, q);
    let pt = paged_point(x, i, q, (k - from, k), e);
    lemma_page_listed(x, x.had(m, args, q), k);
    lemma_fundamental_div_mod(k, x.page);
    reveal(pool_view);
    assert(pt.len() == 6 && x.names(args, pt[0], pt[3]));
    assert(at_old_row(x, m, args, pt));
    assert(guards_hold(m, args, pt, v.guards));
    assert forall|d: int|
        #![trigger eval_linear(args, pt, v.bounds[d])]
        0 <= d < v.rank && d != 1 implies (eval_linear(args, pt, v.bounds[d]) matches Some(n) && 0
        <= pt[d] < n) by {
        assert(d == 0 || d == 2 || d == 3 || d == 4 || d == 5);
    }
    reveal(before_the_first);
}

/// What the promise says of such a point: the port has a number there.
proof fn lemma_told_before(u: Lowered, p: nat, r: ProgramLaunch, i: int, pt: Point)
    requires
        p < u.k.inputs.len() && goes_on_from(u.k, p as int),
        numbers_before_first(u.sem.codecs, u.k, u.unit(r), i),
        before_the_first(r.m0, r.args, u.k.inputs[p as int].view, i, pt),
    ensures
        port_scalar(u.sem.codecs, r.m0, r.args, u.k.inputs[p as int], pt) matches Some(
            Scalar::Finite(_),
        ),
{
    let ev = u.unit(r);
    assert(entry(ev) == r.m0 && ev.args == r.args);
    assert(before_the_first(entry(ev), ev.args, u.k.inputs[p as int].view, i, pt));
    reveal(numbers_before_first);
}

/// The one cell of the port at such a point: the number of the pool that the listed position has.
proof fn lemma_cell_before(
    port: Port,
    rd: ByteReading,
    x: PoolWithTables,
    (m, args): (Mem, Args),
    (i, q): (int, int),
    (j, k, e): (int, int, int),
)
    requires
        pool_view(port, rd, x) && args.base.contains_key(x.pool.buffer) && x.sound(m, args),
        0 <= q < x.requests && 0 <= k < x.had(m, args, q) <= x.listed * x.page,
        0 <= x.page_at(m, args, q, k) < x.pages && 0 <= e < x.dim && 0 < x.page,
    ensures
        ({
            let (pt, view) = (paged_point(x, i, q, (j, k), e), port.view);
            let n = x.number(m, args, q, k, e);
            &&& view.cells.len() == 1 && port.zero.len() == 0
            &&& view.cells[0].dtype.width == width(x.format)
            &&& view.codec == x.codec(rd) && x.reads_right(rd)
            &&& eval_linear(args, pt, view.lane) == Some(0int)
            &&& cell_addr(m, args, pt, view.cells[0]) == Some(
                addr_plus(x.pool.begins(args), n * width(x.format)),
            )
        }),
{
    let (pt, view) = (paged_point(x, i, q, (j, k), e), port.view);
    let n = x.number(m, args, q, k, e);
    assert(eval_affine(m, args, pt, view.cells[0].offset) == Some(
        x.pool.start + n * width(x.format),
    ) && view.cells[0].buffer == x.pool.buffer) by {
        reveal(pool_view);
    }
    reveal(pool_view);
}

/// **What the program's pool has there is a number**, for a row that the promise speaks of.
pub(crate) proof fn lemma_before_the_window(
    u: Lowered,
    p: nat,
    x: PoolWithTables,
    v: PagedValues,
    c: int,
    r: ProgramLaunch,
    (i, k, e): (int, int, int),
)
    requires
        p < u.k.inputs.len() && u.rd.codecs == u.sem.codecs,
        pool_view(u.k.inputs[p as int], u.rd, x) && goes_on_from(u.k, p as int),
        holds_pool(u, x, v, c) && paged_types(x) && tables_fit(u, x, v.of),
        none_behind(u, x, v.of),
        u.happened(r) && u.item(r, i),
        numbers_before_first(u.sem.codecs, u.k, u.unit(r), i),
        0 <= k < x.from(r.m0, r.args, i, (v.of)(u.start(r), i)) && 0 <= e < x.dim,
    ensures
        v.kept(x, u.start(r), c, (v.of)(u.start(r), i), k, e) is Real,
{
    let (w, m, args, port, cx) = (u.start(r), r.m0, r.args, u.k.inputs[p as int], u.sem.codecs);
    let (q, view) = ((v.of)(w, i), port.view);
    assert(args.base.contains_key(x.pool.buffer) && x.sound(m, args) && x.is_row(m, args, i, q)
        && x.from(m, args, i, q) <= x.had(m, args, q) <= x.listed * x.page && 0 <= x.page_at(
        m,
        args,
        q,
        k,
    ) < x.pages) by {
        reveal(tables_fit);
    }
    assert(x.sees(m, args, i, q) <= x.had(m, args, q)) by {
        reveal(none_behind);
    }
    assert(0 < x.page && width(x.format) == width(x.pool.element)) by {
        reveal(paged_types);
    }
    let pt = paged_point(x, i, q, (k - x.from(m, args, i, q), k), e);
    lemma_point_before(u, p, x, r, (i, q), (k, e));
    lemma_told_before(u, p, r, i, pt);
    lemma_kept(u, x, v, c, r, (q, k, e));
    let n = x.number(m, args, q, k, e);
    lemma_cell_before(port, u.rd, x, (m, args), (i, q), (k - x.from(m, args, i, q), k, e));
    lemma_one_cell(cx, m, args, view, pt);
    assert(!zero_at(m, args, port, pt));
    lemma_number_shown(u, r, x, n);
}

} // verus!
