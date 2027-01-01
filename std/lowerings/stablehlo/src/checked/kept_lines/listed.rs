//! **The contract's list, number by number** (`lemma_list_is`): what stands behind the step's store
//! at the positions that the row sees, and so what such a read says of the row; and each of its
//! numbers is known.
//!
//! The list has the old rows first and the step's own behind them. Each kind has a lemma of its
//! own, and so has each side: how long it is, and number `e` of its row `j`.
#[cfg(verus_keep_ghost)]
use super::*;
use vstd::prelude::*;

verus! {

/// The read's words for a request are the port's: how long it was, where its rows begin, and its
/// pages.
proof fn lemma_read_words(
    (f, g, chip): (ModuleValues, LinesFound, int),
    (w, args): (RunStart, Args),
    (q, n): (int, int),
)
    ensures
        ({
            let at = g.at(f, chip);
            let (y, v) = (at.read(w, args), at.before());
            &&& v.had(w, chip, q) == y.had(q) && entry_of(v.starts, w, chip, seq![q])
                == y.call.start(q)
            &&& y.call.listed(q, n) == entry_of(v.table, w, chip, seq![q, n])
        }),
{
}

/// Row `i` is one of its request by memory, and the request fits its list of pages.
proof fn lemma_row_fits(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
    (r, i): (ProgramLaunch, int),
)
    requires
        lines_right(u, (b, a), f, g) && u.happened(r) && u.item(r, i),
    ensures
        ({
            let (at, w, x) = (g.at(f, u.nodes[b].chip), u.start(r), g.s.rows(g.half));
            let q = at.whose(w, i);
            &&& x.is_row(r.m0, r.args, i, q) && 0 <= q < x.requests
            &&& x.had(r.m0, r.args, q) <= x.listed * x.page
            &&& at.before().had(w, at.chip, q) == x.had(r.m0, r.args, q)
        }),
{
    let (at, w, x) = (g.at(f, u.nodes[b].chip), u.start(r), g.s.rows(g.half));
    let q = at.whose(w, i);
    lemma_lines_ready(u, (b, a), f, g);
    lemma_fit(u, at, g.half);
    assert(x.is_row(r.m0, r.args, i, q) && x.had(r.m0, r.args, q) <= x.listed * x.page) by {
        reveal(tables_fit);
    }
    lemma_tables(u, x, at.before(), at.chip, r, q);
}

/// The page of each old position is one of the pool.
proof fn lemma_page_fits(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
    (r, i): (ProgramLaunch, int),
    p: int,
)
    requires
        lines_right(u, (b, a), f, g) && u.happened(r) && u.item(r, i),
        0 <= p < g.s.rows(g.half).had(r.m0, r.args, g.at(f, u.nodes[b].chip).whose(u.start(r), i)),
    ensures
        ({
            let (x, q) = (g.s.rows(g.half), g.at(f, u.nodes[b].chip).whose(u.start(r), i));
            0 <= x.page_at(r.m0, r.args, q, p) < x.pages
        }),
{
    lemma_lines_ready(u, (b, a), f, g);
    lemma_fit(u, g.at(f, u.nodes[b].chip), g.half);
    reveal(tables_fit);
}

/// The line of an old position is the same by the lists that the contract speaks of and by the
/// text's, and the pool has it.
proof fn lemma_same_line(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
    (r, i): (ProgramLaunch, int),
    p: int,
)
    requires
        lines_right(u, (b, a), f, g) && u.happened(r) && u.item(r, i),
        ({
            let (at, w) = (g.at(f, u.nodes[b].chip), u.start(r));
            0 <= p < at.read(w, r.args).had(at.whose(w, i))
        }),
    ensures
        ({
            let (at, w, x) = (g.at(f, u.nodes[b].chip), u.start(r), g.s.rows(g.half));
            let (y, q) = (at.read(w, r.args), at.whose(w, i));
            let page = x.page_at(r.m0, r.args, q, p);
            &&& line_of(y.call, q, p) == page * x.page + p % x.page
            &&& 0 <= page < x.pages && 0 <= p % x.page < x.page && 0 <= q < x.requests
            &&& p < x.had(r.m0, r.args, q) <= x.listed * x.page
        }),
{
    let (at, w, x) = (g.at(f, u.nodes[b].chip), u.start(r), g.s.rows(g.half));
    let (q, v) = (at.whose(w, i), at.before());
    lemma_row_fits(u, (b, a), f, g, (r, i));
    lemma_read_words((f, g, u.nodes[b].chip), (w, r.args), (q, p / x.page));
    lemma_page_fits(u, (b, a), f, g, (r, i), p);
    lemma_lines_ready(u, (b, a), f, g);
    lemma_sizes_agree(u, (b, a), f, g);
    lemma_lines_call(u, (b, a), f, g, w);
    assert(at.read(w, r.args).call.z.page == x.page);
    lemma_page_listed(x, x.had(r.m0, r.args, q), p);
    crate::proofs::paged_port::lemma_table_word(u, x, v, at.chip, r, q, p / x.page);
}

/// Number `e` of a line of the store's pool is that number of the array in memory.
proof fn lemma_pool_number(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
    r: ProgramLaunch,
    (line, e): (int, int),
)
    requires
        lines_right(u, (b, a), f, g) && u.happened(r),
        ({
            let k = g.kept.pool_in(f);
            0 <= line < k.places && 0 <= e < k.wide
        }),
    ensures
        ({
            let k = g.kept.pool_in(f);
            ((f.m)(g.kept.pool)(u.start(r)).at)(
                u.nodes[b].chip,
                in_line(k.t.shape, k.wide, line, e),
            ) == number_in(g.s.pool.array(), u, r, line * k.wide + e)
        }),
{
    let k = g.kept.pool_in(f);
    let place = line * k.wide + e;
    lemma_sizes_agree(u, (b, a), f, g);
    assert(0 <= place < volume(k.t.shape)) by {
        reveal(RowPool::fits);
        lemma_line_inside(line, e, k.places, k.wide);
    }
    lemma_index_of(k.t.shape, place);
    assert(is_array(u, (f.m)(g.kept.pool), g.s.pool, u.nodes[b].chip, f.ty(g.kept.pool).shape)) by {
        reveal(lines_right);
    }
    reveal(is_array);
    reveal(numbers_of);
}

/// An old number as the port shows it is that of the pool which the store was given.
proof fn lemma_line_is(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
    (r, i): (ProgramLaunch, int),
    (p, e): (int, int),
)
    requires
        lines_right(u, (b, a), f, g) && u.happened(r) && u.item(r, i) && 0 <= e < g.s.dim,
        ({
            let (at, w) = (g.at(f, u.nodes[b].chip), u.start(r));
            0 <= p < at.read(w, r.args).had(at.whose(w, i))
        }),
    ensures
        ({
            let (at, w, x) = (g.at(f, u.nodes[b].chip), u.start(r), g.s.rows(g.half));
            let (y, q, k) = (at.read(w, r.args), at.whose(w, i), g.kept.pool_in(f));
            at.before().kept(x, w, at.chip, q, p, e) == g.by.number(
                w,
                g.s.pool.element,
                ((f.m)(g.kept.pool)(w).at)(
                    at.chip,
                    in_line(k.t.shape, k.wide, line_of(y.call, q, p), g.first() + e),
                ),
            )
        }),
{
    let (at, w, x) = (g.at(f, u.nodes[b].chip), u.start(r), g.s.rows(g.half));
    let (y, q, k) = (at.read(w, r.args), at.whose(w, i), g.kept.pool_in(f));
    lemma_lines_ready(u, (b, a), f, g);
    lemma_sizes_agree(u, (b, a), f, g);
    lemma_same_line(u, (b, a), f, g, (r, i), p);
    let (page, line) = (x.page_at(r.m0, r.args, q, p), line_of(y.call, q, p));
    lemma_line_inside(page, p % x.page, x.pages, x.page);
    lemma_kept(u, x, at.before(), at.chip, r, (q, p, e));
    lemma_pool_number(u, (b, a), f, g, r, (line, g.first() + e));
    let place = line * k.wide + (g.first() + e);
    assert(place == x.number(r.m0, r.args, q, p, e));
    assert(g.by.is_of(g.s)) by {
        reveal(lines_right);
    }
}

/// Number `e` of the run at position `p` of request `q`, behind the store.
#[verifier::opaque]
spec fn behind_at(
    (f, g, chip): (ModuleValues, LinesFound, int),
    (w, args): (RunStart, Args),
    (q, p, e): (int, int, int),
) -> HloNum {
    g.by.number(
        w,
        g.s.pool.element,
        row_behind(
            g.at(f, chip).read(w, args),
            (g.kept.pool_in(f), g.kept.arrays(f)),
            w,
            (q, p, g.first() + e),
        ),
    )
}

/// The few numbers that the list of row `i` is counted by.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
ghost struct ListCounts {
    /// The row's request.
    q: int,
    /// How many positions it had before the step.
    had: int,
    /// Its first row in the step.
    start: int,
    /// The first position that the row sees.
    sees: int,
    /// How many of them are old.
    old: int,
    /// The first row of the step that it sees.
    first: int,
    /// How many positions it sees.
    many: int,
}

/// They are these.
#[verifier::opaque]
spec fn counts_of(
    (f, g, chip): (ModuleValues, LinesFound, int),
    (w, args): (RunStart, Args),
    i: int,
) -> ListCounts {
    let (at, x) = (g.at(f, chip), g.s.rows(g.half));
    let (y, v, q) = (at.read(w, args), at.before(), at.whose(w, i));
    ListCounts {
        q,
        had: v.had(w, chip, q),
        start: y.call.start(q),
        sees: v.sees(x, w, chip, i),
        old: (v.old_rows(x))(w, chip, i).len() as int,
        first: (v.own_from(x, chip))(w, i),
        many: rows_there(y.call, (i, q), g.read.places as int),
    }
}

/// What they are to each other: the old positions that the row sees and its step's own make up
/// what it sees, and that ends with the row.
spec fn counts_agree(n: ListCounts, i: int) -> bool {
    &&& 0 <= n.sees && 0 <= n.old && n.had <= n.sees + n.old && (0 < n.old ==> n.old == n.had
        - n.sees)
    &&& n.first == n.start + n.sees + n.old - n.had && n.many == n.had + (i - n.start) + 1 - n.sees
}

/// They are so.
proof fn lemma_counts_agree(
    (f, g, chip): (ModuleValues, LinesFound, int),
    (w, args): (RunStart, Args),
    i: int,
)
    requires
        sizes_agree(f, g),
    ensures
        counts_agree(counts_of((f, g, chip), (w, args), i), i),
{
    reveal(counts_of);
    lemma_read_words((f, g, chip), (w, args), (g.at(f, chip).whose(w, i), 0));
}

/// The row is one of its request, so it sees itself.
proof fn lemma_counts(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
    (r, i): (ProgramLaunch, int),
)
    requires
        lines_right(u, (b, a), f, g) && u.happened(r) && u.item(r, i),
    ensures
        ({
            let n = counts_of((f, g, u.nodes[b].chip), (u.start(r), r.args), i);
            &&& counts_agree(n, i) && n.start <= i && 0 <= n.had && 0 < n.many && n.first <= i
            &&& n.q == g.at(f, u.nodes[b].chip).whose(u.start(r), i)
        }),
{
    let (chip, w) = (u.nodes[b].chip, u.start(r));
    lemma_lines_run(u, (b, a), f, g, (r, i));
    lemma_sizes_agree(u, (b, a), f, g);
    lemma_counts_agree((f, g, chip), (w, r.args), i);
    lemma_read_words((f, g, chip), (w, r.args), (g.at(f, chip).whose(w, i), 0));
    reveal(counts_of);
}

/// The contract's list has the old rows first, and behind them the step's own.
proof fn lemma_list_member(
    (f, g, chip): (ModuleValues, LinesFound, int),
    (w, args): (RunStart, Args),
    i: int,
)
    ensures
        ({
            let (n, all) = (counts_of((f, g, chip), (w, args), i), (g.list(f, chip))(w, chip, i));
            let old = (g.at(f, chip).before().old_rows(g.s.rows(g.half)))(w, chip, i);
            &&& all.len() == n.old + (i + 1 - n.first) as nat && old.len() == n.old
            &&& forall|j: int|
                0 <= j < all.len() ==> #[trigger] all[j] == if j < n.old {
                    old[j]
                } else {
                    numbers_of_row((f.m)(g.new)(w), chip, n.first + (j - n.old))
                }
        }),
{
    reveal(counts_of);
}

/// An old row that the row sees is the one at its position.
proof fn lemma_old_member(
    (f, g, chip): (ModuleValues, LinesFound, int),
    (w, args): (RunStart, Args),
    i: int,
    (j, e): (int, int),
)
    requires
        0 <= j < counts_of((f, g, chip), (w, args), i).old && 0 <= e < g.s.dim,
    ensures
        ({
            let (v, x) = (g.at(f, chip).before(), g.s.rows(g.half));
            let (old, n) = ((v.old_rows(x))(w, chip, i), counts_of((f, g, chip), (w, args), i));
            &&& old[j].len() == g.s.dim
            &&& old[j].get(e) == v.kept(x, w, chip, n.q, n.sees + j, e)
        }),
{
    reveal(counts_of);
}

/// Number `e` of an old row that the row sees is what stands at its position behind the store.
proof fn lemma_old_listed(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
    (r, i): (ProgramLaunch, int),
    (j, e): (int, int),
)
    requires
        lines_right(u, (b, a), f, g) && u.happened(r) && u.item(r, i) && 0 <= e < g.s.dim,
        0 <= j < counts_of((f, g, u.nodes[b].chip), (u.start(r), r.args), i).old,
    ensures
        ({
            let (c, w) = (u.nodes[b].chip, u.start(r));
            let n = counts_of((f, g, c), (w, r.args), i);
            (g.at(f, c).before().old_rows(g.s.rows(g.half)))(w, c, i)[j].get(e) == behind_at(
                (f, g, c),
                (w, r.args),
                (n.q, n.sees + j, e),
            )
        }),
{
    let (c, w) = (u.nodes[b].chip, u.start(r));
    let n = counts_of((f, g, c), (w, r.args), i);
    lemma_counts(u, (b, a), f, g, (r, i));
    lemma_old_member((f, g, c), (w, r.args), i, (j, e));
    lemma_old_place((f, g, c), (w, r.args), i, (n.sees + j, e));
    lemma_line_is(u, (b, a), f, g, (r, i), (n.sees + j, e));
}

/// What stands at an old position behind the store is what the pool had.
proof fn lemma_old_place(
    (f, g, chip): (ModuleValues, LinesFound, int),
    (w, args): (RunStart, Args),
    i: int,
    (p, e): (int, int),
)
    requires
        p < counts_of((f, g, chip), (w, args), i).had,
    ensures
        ({
            let (y, k) = (g.at(f, chip).read(w, args), g.kept.pool_in(f));
            let q = counts_of((f, g, chip), (w, args), i).q;
            &&& p < y.had(q) && q == g.at(f, chip).whose(w, i)
            &&& behind_at((f, g, chip), (w, args), (q, p, e)) == g.by.number(
                w,
                g.s.pool.element,
                ((f.m)(g.kept.pool)(w).at)(
                    chip,
                    in_line(k.t.shape, k.wide, line_of(y.call, q, p), g.first() + e),
                ),
            )
        }),
{
    reveal(counts_of);
    reveal(behind_at);
    lemma_read_words((f, g, chip), (w, args), (g.at(f, chip).whose(w, i), 0));
}

/// A row of the step's own that the operand goes on with has its numbers, and the store was given
/// what stands for them.
proof fn lemma_own_number(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
    (r, i): (ProgramLaunch, int),
    (h, e): (int, int),
)
    requires
        lines_right(u, (b, a), f, g) && u.happened(r) && u.item(r, i) && 0 <= e < g.s.dim,
        u.request_known(r, i, b),
        counts_of((f, g, u.nodes[b].chip), (u.start(r), r.args), i).first <= h <= i,
    ensures
        ({
            let (w, c, at) = (u.start(r), u.nodes[b].chip, g.first() - g.kept.first + e);
            &&& g.by.number(w, g.s.pool.element, cell((f.m)(g.kept.new)(w), c, h, at)) == cell(
                (f.m)(g.new)(w),
                c,
                h,
                e,
            )
            &&& (f.m)(g.new)(w).ty.shape == seq![g.read.rows, g.s.dim]
        }),
{
    let (at, w) = (g.at(f, u.nodes[b].chip), u.start(r));
    let first = (at.before().own_from(g.s.rows(g.half), at.chip))(w, i);
    assert(first == counts_of((f, g, u.nodes[b].chip), (w, r.args), i).first) by {
        reveal(counts_of);
    }
    lemma_lines_own(u, (b, a), f, g, (r, i));
    lemma_known_row(u, ((f.m)(g.new), at.chip), (r, i, b), (first, h));
    assert(brings_in(
        u,
        (b, at.chip),
        ((f.m)(g.kept.new), (f.m)(g.new)),
        (g.first() - g.kept.first, g.s.dim as int),
        (g.s.pool.element, g.by),
    ) && typed_as((f.m)(g.new), Ty { element: g.of, shape: seq![g.read.rows, g.s.dim] })) by {
        reveal(lines_right);
    }
    reveal(brings_in);
    reveal(typed_as);
}

/// What stands at a position of the step's own behind the store is what the store was given.
proof fn lemma_own_place(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
    (r, i): (ProgramLaunch, int),
    (p, e): (int, int),
)
    requires
        lines_right(u, (b, a), f, g) && 0 <= e < g.s.dim,
        counts_of((f, g, u.nodes[b].chip), (u.start(r), r.args), i).had <= p,
    ensures
        ({
            let (c, w) = (u.nodes[b].chip, u.start(r));
            let n = counts_of((f, g, c), (w, r.args), i);
            let at = g.first() - g.kept.first + e;
            behind_at((f, g, c), (w, r.args), (n.q, p, e)) == g.by.number(
                w,
                g.s.pool.element,
                cell((f.m)(g.kept.new)(w), c, n.start + (p - n.had), at),
            )
        }),
{
    let (c, w) = (u.nodes[b].chip, u.start(r));
    lemma_sizes_agree(u, (b, a), f, g);
    reveal(counts_of);
    reveal(behind_at);
    lemma_read_words((f, g, c), (w, r.args), (g.at(f, c).whose(w, i), 0));
    assert(g.kept.pool_in(f).brings(g.first() + e));
}

/// Number `e` of a row of the step's own, `j` behind the first that the row sees, is what stands at
/// its position behind the store.
proof fn lemma_own_listed(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
    (r, i): (ProgramLaunch, int),
    (j, e): (int, int),
)
    requires
        lines_right(u, (b, a), f, g) && u.happened(r) && u.item(r, i) && 0 <= e < g.s.dim,
        u.request_known(r, i, b),
        0 <= j <= i - counts_of((f, g, u.nodes[b].chip), (u.start(r), r.args), i).first,
    ensures
        ({
            let (c, w) = (u.nodes[b].chip, u.start(r));
            let n = counts_of((f, g, c), (w, r.args), i);
            numbers_of_row((f.m)(g.new)(w), c, n.first + j).get(e) == behind_at(
                (f, g, c),
                (w, r.args),
                (n.q, n.sees + n.old + j, e),
            )
        }),
{
    let (c, w) = (u.nodes[b].chip, u.start(r));
    let n = counts_of((f, g, c), (w, r.args), i);
    lemma_counts(u, (b, a), f, g, (r, i));
    lemma_own_place(u, (b, a), f, g, (r, i), (n.sees + n.old + j, e));
    lemma_own_number(u, (b, a), f, g, (r, i), (n.first + j, e));
}

/// The contract's list, number by number, is what stands behind the store at the positions that the
/// row sees.
proof fn lemma_listed_behind(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
    (r, i): (ProgramLaunch, int),
    (j, e): (int, int),
)
    requires
        lines_right(u, (b, a), f, g) && u.happened(r) && u.item(r, i),
        u.request_known(r, i, b),
        0 <= e < g.s.dim,
        0 <= j < (g.list(f, u.nodes[b].chip))(u.start(r), u.nodes[b].chip, i).len(),
    ensures
        ({
            let (c, w) = (u.nodes[b].chip, u.start(r));
            let n = counts_of((f, g, c), (w, r.args), i);
            (g.list(f, c))(w, c, i)[j].get(e) == behind_at(
                (f, g, c),
                (w, r.args),
                (n.q, n.sees + j, e),
            )
        }),
{
    let (c, w) = (u.nodes[b].chip, u.start(r));
    let n = counts_of((f, g, c), (w, r.args), i);
    lemma_counts(u, (b, a), f, g, (r, i));
    lemma_list_member((f, g, c), (w, r.args), i);
    let _ = (g.list(f, c))(w, c, i)[j];
    if j < n.old {
        lemma_old_listed(u, (b, a), f, g, (r, i), (j, e));
    } else {
        lemma_own_listed(u, (b, a), f, g, (r, i), (j - n.old, e));
    }
}

/// What is read is what the step's store left of the pool that it was given.
proof fn lemma_store_left(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
    w: RunStart,
)
    requires
        lines_right(u, (b, a), f, g),
    ensures
        ({
            let (k, left) = (g.kept.pool_in(f), (f.m)(g.read.array));
            &&& stores_rows(k, g.read.rows, g.kept.arrays(f), left)
            &&& left(w).ty.shape == k.t.shape && f.ty(g.read.array).element == g.s.pool.element
        }),
{
    reveal(lines_right);
    reveal(StoredRowsNote::holds);
    reveal(has_types);
}

/// The rows of the pool that such a read says are the row's last ones.
spec fn last_of(
    (f, g, chip): (ModuleValues, LinesFound, int),
    (w, args): (RunStart, Args),
    i: int,
) -> Seq<TensorNumbers> {
    last_rows_of(
        g.at(f, chip).read(w, args).call,
        ((f.m)(g.read.array)(w), g.kept.pool_in(f).wide),
        (i, g.at(f, chip).whose(w, i)),
        g.read.places as int,
    )
}

/// What is read are these rows, each number by what the pool's integers are.
proof fn lemma_read_lines(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
    (r, i): (ProgramLaunch, int),
    read: ListMeaning,
)
    requires
        lines_right(u, (b, a), f, g) && u.happened(r) && u.item(r, i),
        g.read.is_read(f, read, (g.first(), g.s.dim as int), g.by),
    ensures
        read(u.start(r), u.nodes[b].chip, i) == lines_as(
            u.start(r),
            last_of((f, g, u.nodes[b].chip), (u.start(r), r.args), i),
            (g.first(), g.s.dim as int),
            (g.s.pool.element, g.by),
        ),
{
    let (at, c, w) = (g.at(f, u.nodes[b].chip), u.nodes[b].chip, u.start(r));
    let (y, q, m) = (at.read(w, r.args), at.whose(w, i), g.read);
    lemma_lines_run(u, (b, a), f, g, (r, i));
    lemma_sizes_agree(u, (b, a), f, g);
    lemma_store_left(u, (b, a), f, g, w);
    reveal(StepLines::is_read);
    assert((m.calls(f))(w, c).tables_right(y.live) && (m.calls(f))(w, c).is_row_of(i, q));
}

/// And they stand behind the store.
proof fn lemma_last_is(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
    (r, i): (ProgramLaunch, int),
)
    requires
        lines_right(u, (b, a), f, g) && u.happened(r) && u.item(r, i),
    ensures
        ({
            let (c, w) = (u.nodes[b].chip, u.start(r));
            let (n, rows) = (
                counts_of((f, g, c), (w, r.args), i),
                last_of((f, g, c), (w, r.args), i),
            );
            &&& rows.len() == n.many
            &&& forall|j: int, e: int|
                0 <= j < n.many && 0 <= e < g.s.dim ==> g.by.number(
                    w,
                    g.s.pool.element,
                    #[trigger] rows[j].get(g.first() + e),
                ) == behind_at((f, g, c), (w, r.args), (n.q, n.sees + j, e))
        }),
{
    let (at, c, w) = (g.at(f, u.nodes[b].chip), u.nodes[b].chip, u.start(r));
    let (y, q) = (at.read(w, r.args), at.whose(w, i));
    let (k, arrays, left) = (g.kept.pool_in(f), g.kept.arrays(f), (f.m)(g.read.array));
    lemma_lines_run(u, (b, a), f, g, (r, i));
    lemma_sizes_agree(u, (b, a), f, g);
    lemma_store_left(u, (b, a), f, g, w);
    lemma_last_rows_behind(y, (k, arrays), left, w, (i, q), g.read.places as int);
    lemma_position_of((f, g, c), (w, r.args), i);
    let n = counts_of((f, g, c), (w, r.args), i);
    assert(n.q == q && n.many == rows_there(y.call, (i, q), g.read.places as int)) by {
        reveal(counts_of);
    }
    let (rows, first) = (last_of((f, g, c), (w, r.args), i), g.first());
    assert(rows.len() == n.many && n.sees == y.call.position(i, q) - (n.many - 1));
    assert(0 <= first && first + g.s.dim <= k.wide);
    assert forall|j: int, e: int| 0 <= j < n.many && 0 <= e < g.s.dim implies g.by.number(
        w,
        g.s.pool.element,
        #[trigger] rows[j].get(first + e),
    ) == behind_at((f, g, c), (w, r.args), (n.q, n.sees + j, e)) by {
        assert(rows[j].get(first + e) == row_behind(y, (k, arrays), w, (q, n.sees + j, first + e)));
        reveal(behind_at);
    }
}

/// **Such a read says of the row what stands behind the store**, number by number.
proof fn lemma_read_is(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
    (r, i): (ProgramLaunch, int),
    read: ListMeaning,
)
    requires
        lines_right(u, (b, a), f, g) && u.happened(r) && u.item(r, i),
        g.read.is_read(f, read, (g.first(), g.s.dim as int), g.by),
    ensures
        ({
            let (c, w) = (u.nodes[b].chip, u.start(r));
            let (n, theirs) = (counts_of((f, g, c), (w, r.args), i), read(w, c, i));
            &&& theirs.len() == n.many
            &&& forall|j: int| 0 <= j < theirs.len() ==> (#[trigger] theirs[j]).len() == g.s.dim
            &&& forall|j: int, e: int|
                0 <= j < theirs.len() && 0 <= e < g.s.dim ==> #[trigger] theirs[j].get(e)
                    == behind_at((f, g, c), (w, r.args), (n.q, n.sees + j, e))
        }),
{
    let (c, w) = (u.nodes[b].chip, u.start(r));
    let rows = last_of((f, g, c), (w, r.args), i);
    lemma_read_lines(u, (b, a), f, g, (r, i), read);
    lemma_last_is(u, (b, a), f, g, (r, i));
    let (n, theirs) = (counts_of((f, g, c), (w, r.args), i), read(w, c, i));
    assert forall|j: int, e: int|
        0 <= j < theirs.len() && 0 <= e < g.s.dim implies #[trigger] theirs[j].get(e) == behind_at(
        (f, g, c),
        (w, r.args),
        (n.q, n.sees + j, e),
    ) by {
        let _ = rows[j].get(g.first() + e);
    }
}

/// The row's own position is the last that it sees.
proof fn lemma_position_of(
    (f, g, chip): (ModuleValues, LinesFound, int),
    (w, args): (RunStart, Args),
    i: int,
)
    requires
        sizes_agree(f, g),
    ensures
        ({
            let (at, n) = (g.at(f, chip), counts_of((f, g, chip), (w, args), i));
            at.read(w, args).call.position(i, at.whose(w, i)) == n.sees + n.many - 1
        }),
{
    reveal(counts_of);
}

/// The contract's list is as long.
proof fn lemma_list_long(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
    (r, i): (ProgramLaunch, int),
)
    requires
        lines_right(u, (b, a), f, g) && u.happened(r) && u.item(r, i),
    ensures
        (g.list(f, u.nodes[b].chip))(u.start(r), u.nodes[b].chip, i).len() == counts_of(
            (f, g, u.nodes[b].chip),
            (u.start(r), r.args),
            i,
        ).many,
{
    lemma_counts(u, (b, a), f, g, (r, i));
    lemma_list_member((f, g, u.nodes[b].chip), (u.start(r), r.args), i);
}

/// And so is row `j` of it.
proof fn lemma_list_wide(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
    (r, i): (ProgramLaunch, int),
    j: int,
)
    requires
        lines_right(u, (b, a), f, g) && 0 <= j < (g.list(f, u.nodes[b].chip))(
            u.start(r),
            u.nodes[b].chip,
            i,
        ).len(),
    ensures
        (g.list(f, u.nodes[b].chip))(u.start(r), u.nodes[b].chip, i)[j].len() == g.s.dim,
{
    let (c, w) = (u.nodes[b].chip, u.start(r));
    lemma_list_member((f, g, c), (w, r.args), i);
    assert((f.m)(g.new)(w).ty.shape == seq![g.read.rows, g.s.dim] && 0 < g.s.dim) by {
        reveal(lines_right);
        reveal(typed_as);
    }
    let _ = (g.list(f, c))(w, c, i)[j];
    if j < counts_of((f, g, c), (w, r.args), i).old {
        lemma_old_member((f, g, c), (w, r.args), i, (j, 0));
    }
}

/// **In each launch the contract's list is what such a read says of the row.**
pub(super) proof fn lemma_list_is(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
    (r, i): (ProgramLaunch, int),
    read: ListMeaning,
)
    requires
        lines_right(u, (b, a), f, g) && u.happened(r) && u.item(r, i),
        u.request_known(r, i, b),
        g.read.is_read(f, read, (g.first(), g.s.dim as int), g.by),
    ensures
        ({
            let (c, w) = (u.nodes[b].chip, u.start(r));
            (g.list(f, c))(w, c, i) == read(w, c, i)
        }),
{
    let (c, w) = (u.nodes[b].chip, u.start(r));
    let (mine, theirs) = ((g.list(f, c))(w, c, i), read(w, c, i));
    lemma_read_is(u, (b, a), f, g, (r, i), read);
    lemma_list_long(u, (b, a), f, g, (r, i));
    assert forall|j: int| 0 <= j < mine.len() implies mine[j] == theirs[j] by {
        lemma_list_wide(u, (b, a), f, g, (r, i), j);
        assert(mine[j].len() == g.s.dim && theirs[j].len() == g.s.dim);
        assert forall|e: int| 0 <= e < g.s.dim implies mine[j].get(e) == theirs[j].get(e) by {
            lemma_listed_behind(u, (b, a), f, g, (r, i), (j, e));
        }
        assert(mine[j] =~= theirs[j]);
    }
    assert(mine =~= theirs);
}

/// **And each of its numbers is known**, for a row whose whole request is: also for one of which
/// node `b` itself, or a later row's, is not known yet.
pub(super) proof fn lemma_list_known(
    u: Lowered,
    (b, a): (int, int),
    f: ModuleValues,
    g: LinesFound,
    (r, i): (ProgramLaunch, int),
    read: ListMeaning,
)
    requires
        lines_right(u, (b, a), f, g) && u.happened(r) && u.item(r, i),
        u.request_known(r, i, b),
        g.read.is_read(f, read, (g.first(), g.s.dim as int), g.by),
    ensures
        is_list(g.of, read(u.start(r), u.nodes[b].chip, i)),
{
    let (at, w) = (g.at(f, u.nodes[b].chip), u.start(r));
    let (x, v, c, q) = (g.s.rows(g.half), at.before(), at.chip, at.whose(w, i));
    lemma_list_is(u, (b, a), f, g, (r, i), read);
    lemma_lines_ready(u, (b, a), f, g);
    lemma_fit(u, at, g.half);
    lemma_lines_own(u, (b, a), f, g, (r, i));
    assert(float_format(g.of) && typed_as(
        (f.m)(g.new),
        Ty { element: g.of, shape: seq![g.read.rows, g.s.dim] },
    ) && lines_lie(u, (b, a), f, g)) by {
        reveal(lines_right);
    }
    lemma_port_lists_as(u, g.own.0, x, v, c, g.of);
    let (old, all) = ((v.old_rows(x))(w, c, i), (g.list(f, c))(w, c, i));
    assert(is_list(g.of, old)) by {
        reveal(Lowered::port_lists);
    }
    let first = (v.own_from(x, c))(w, i);
    assert forall|j: int, e: int| 0 <= j < all.len() && 0 <= e < all[j].len() implies is_known(
        g.of,
        #[trigger] all[j].get(e),
    ) by {
        reveal(is_list);
        if j < old.len() {
            assert(all[j] == old[j]);
        } else {
            let h = first + (j - old.len());
            assert(all[j] == numbers_of_row((f.m)(g.new)(w), c, h));
            assert(all.len() == old.len() + (i + 1 - first) as nat);
            lemma_known_row(u, ((f.m)(g.new), c), (r, i, b), (first, h));
            assert(first <= h <= i);
            assert(is_row((f.m)(g.new)(w), c, h));
            reveal(is_row);
            reveal(typed_as);
        }
    }
    reveal(is_list);
}

} // verus!
