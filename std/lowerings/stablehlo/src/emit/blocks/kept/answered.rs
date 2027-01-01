//! **What the steps of [`super`]'s `by_pages` come to** (`lemma_by_pages`, `lemma_by_both`): each
//! of them has a word for what it promises, and together they give each place of the groups its
//! row's answer, over the window alone or over the entries too.
#[cfg(verus_keep_ghost)]
use super::*;
use crate::emit::blocks::BlockPiece;
use crate::emit::reads::{PagesRead, Stand};
use crate::ir::Val;
use vstd::prelude::*;

verus! {

/// What was made on the way to the rows' results.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct PagesAttended {
    /// Where the first row of each group stands.
    pub first: Stand,
    /// Where each row of the groups stands.
    pub own: Stand,
    /// The pages.
    pub reach: PagesRead,
    /// The window's piece.
    pub near: BlockPiece,
    /// The queries of the groups' rows.
    pub query: Val,
}

/// **The rows that stand `at` have their answers**, each at its place: `[M * B, heads * width]`.
pub(crate) open spec fn rows_answered(
    (was, b): (ModuleBuilder, ModuleBuilder),
    (of, asked, at): (Requests, BlockQuestion, Grouped),
    v: Val,
) -> bool {
    let (laid, q) = (was.type_of(at.row).shape, was.type_of(asked.query).shape);
    &&& b.has(v) && laid.len() == 2 && 0 < laid[1]
    &&& laid[0] * laid[1] <= u64::MAX && q[1] * q[2] <= u64::MAX && b.type_of(v) == (Ty {
        element: Element::Bf16,
        shape: seq![(laid[0] * laid[1]) as u64, (q[1] * q[2]) as u64],
    })
    &&& forall|says: HostWords|
        places_answer(#[trigger] asked.asks(was, of, says), at.laid(was), b.m(v))
}

/// How much the groups `at` read, by the pages that were found for them.
pub(crate) open spec fn pages_sizes(
    b: ModuleBuilder,
    (of, asked, at): (Requests, BlockQuestion, Grouped),
    reach: PagesRead,
) -> PageSizes {
    let (laid, t) = (b.type_of(at.row).shape, b.type_of(of.lists).shape);
    PageSizes {
        groups: laid[0] as int,
        rows: laid[1] as int,
        window: asked.window as int,
        pages: b.type_of(reach.pages).shape[1] as int,
        lists: ListSizes { requests: t[0] as int, listed: t[1] as int, page: asked.page as int },
    }
}

/// How the groups' rows stand, as the read is asked for them.
pub(crate) open spec fn stands_of(
    b: ModuleBuilder,
    at: Grouped,
    (first, own): (Stand, Stand),
) -> GroupedRows {
    GroupedRows {
        request: b.m(first.request),
        first: b.m(first.own),
        own: b.m(own.own),
        counts: b.m(at.counts),
    }
}

/// The groups' rows stand where the step's rows do that they are.
pub(crate) open spec fn stands_found(
    b: ModuleBuilder,
    (all, at): (Stand, Grouped),
    (first, own): (Stand, Stand),
) -> bool {
    let laid = b.type_of(at.row).shape;
    let (front, line) = (first_rows(b.m(at.row), laid[0]), line_of_i32(laid[0]));
    &&& b.m(first.request) == means::take_rows(b.m(all.request), front, line)
    &&& b.m(first.own) == means::take_rows(b.m(all.own), front, line)
    &&& b.m(own.own) == means::take_rows(b.m(all.own), b.m(at.row), laid_type(laid[0], laid[1]))
}

/// The pages were found, and who sees what.
pub(crate) open spec fn pages_found(
    b: ModuleBuilder,
    (of, asked, at): (Requests, BlockQuestion, Grouped),
    stands: (Stand, Stand),
    reach: PagesRead,
) -> bool {
    let (laid, pages) = (b.type_of(at.row).shape, b.type_of(reach.pages).shape);
    let z = pages_sizes(b, (of, asked, at), reach);
    &&& z.reach_all() && finds_pages(
        z,
        (stands_of(b, at, stands), b.m(of.lists)),
        (b.m(reach.pages), b.m(reach.sees)),
    )
    &&& b.has(reach.pages) && b.has(reach.sees)
    &&& pages.len() == 2 && pages[0] == laid[0] && pages[1] * asked.page <= u64::MAX
    &&& b.type_of(reach.sees).shape == seq![laid[0], laid[1], (pages[1] * asked.page) as u64]
}

/// What is read, in the words that the read is said in.
pub(crate) open spec fn window_read(
    b: ModuleBuilder,
    (of, asked, at): (Requests, BlockQuestion, Grouped),
    by: PagesAttended,
) -> GroupsRead {
    let q = b.type_of(asked.query).shape;
    GroupsRead {
        z: pages_sizes(b, (of, asked, at), by.reach),
        q: stands_of(b, at, (by.first, by.own)),
        lists: b.m(of.lists),
        read: b.m(by.reach.pages),
        sees: b.m(by.reach.sees),
        keys: b.m(by.near.keys),
        marked: value_of(b, by.near.marked),
        lines: asked.kept.pages(b) * asked.page,
        array: LastRows {
            array: b.m(asked.kept.first()),
            wide: q[2] as int,
            places: asked.window as int,
            rows: q[0] as int,
            which: |w: RunStart, c: int, u: int| u,
        },
    }
}

/// The queries were taken for the groups' rows.
pub(crate) open spec fn queries_found(
    b: ModuleBuilder,
    (asked, at): (BlockQuestion, Grouped),
    query: Val,
) -> bool {
    let (laid, q) = (b.type_of(at.row).shape, b.type_of(asked.query).shape);
    let to = Ty { element: Element::Bf16, shape: seq![laid[0], laid[1], q[1], q[2]] };
    &&& b.has(query) && b.type_of(query) == to
    &&& b.m(query) == means::take_rows(b.m(asked.query), b.m(at.row), to)
}

/// The window's piece has the kept rows of the pages that were read, as `was` has the pool.
pub(crate) open spec fn window_kept(
    (was, b): (ModuleBuilder, ModuleBuilder),
    asked: BlockQuestion,
    (reach, near): (PagesRead, BlockPiece),
    width: u64,
) -> bool {
    let pages = b.type_of(reach.pages).shape;
    &&& near.there(b) && near.sees == reach.sees
    &&& gives_kept_rows(
        (b.m(reach.pages), b.m(near.keys), value_of(b, near.marked)),
        (asked.kept.lines(was, width), asked.kept.pages(was) * asked.page),
        (pages[0], pages[1], asked.page, width),
    )
}

/// **All steps in front of the attention hold together.** `was` is the module at the start, `stood`
/// behind the rows' places, `read` behind the window's pages, and `b` before the attention.
pub(crate) proof fn lemma_steps_hold(
    (was, stood, read): (ModuleBuilder, ModuleBuilder, ModuleBuilder),
    b: ModuleBuilder,
    (of, all, asked, at): (Requests, Stand, BlockQuestion, Grouped),
    by: PagesAttended,
)
    requires
        asked.there(was, of, all) && at.there(was),
        stood.grows(was) && read.grows(stood) && b.grows(read),
        stood.has(by.first.request) && stood.has(by.first.own) && stood.has(by.own.own),
        stands_found(stood, (all, at), (by.first, by.own)),
        pages_found(read, (of, asked, at), (by.first, by.own), by.reach),
        window_kept((stood, read), asked, (by.reach, by.near), was.type_of(asked.query).shape[2]),
        b.has(by.query) && ({
            let (laid, q) = (was.type_of(at.row).shape, was.type_of(asked.query).shape);
            let to = Ty {
                element: Element::Bf16,
                shape: laid_type(laid[0], laid[1]).shape + q.skip(1),
            };
            &&& b.type_of(by.query) == to
            &&& b.m(by.query) == means::take_rows(was.m(asked.query), was.m(at.row), to)
        }),
        ({
            let z = asked_sizes(b, by.query);
            &&& z.groups * z.rows <= u64::MAX && z.heads * z.width <= u64::MAX
            &&& types_fit(b, by.query, by.near, sizes_of(b, by.query, by.near))
        }),
    ensures
        steps_hold(b, (of, all, asked, at), by),
{
    broadcast use {ModuleBuilder::lemma_keeps, ModuleBuilder::lemma_keeps_through};

    asked.lemma_still_asked((was, stood), of, all);
    asked.lemma_still_asked((was, b), of, all);
    let (laid, q) = (was.type_of(at.row).shape, was.type_of(asked.query).shape);
    assert(laid_type(laid[0], laid[1]).shape + q.skip(1) =~= seq![laid[0], laid[1], q[1], q[2]]);
    lemma_still_found((stood, read, b), (of, all, asked, at), by);
}

/// What was found before the queries were taken is there behind them: `stood` is the module before
/// the read, `read` behind it, and `b` later.
pub(crate) proof fn lemma_still_found(
    (stood, read, b): (ModuleBuilder, ModuleBuilder, ModuleBuilder),
    (of, all, asked, at): (Requests, Stand, BlockQuestion, Grouped),
    by: PagesAttended,
)
    requires
        asked.there(stood, of, all) && at.there(stood) && read.grows(stood) && b.grows(read),
        stood.has(by.first.request) && stood.has(by.first.own) && stood.has(by.own.own),
        stands_found(stood, (all, at), (by.first, by.own)),
        pages_found(read, (of, asked, at), (by.first, by.own), by.reach),
        window_kept((stood, read), asked, (by.reach, by.near), stood.type_of(asked.query).shape[2]),
    ensures
        stands_found(b, (all, at), (by.first, by.own)),
        pages_found(b, (of, asked, at), (by.first, by.own), by.reach),
        window_kept((b, b), asked, (by.reach, by.near), b.type_of(asked.query).shape[2]),
{
    broadcast use {ModuleBuilder::lemma_keeps, ModuleBuilder::lemma_keeps_through};

    let width = stood.type_of(asked.query).shape[2];
    assert(asked.kept.lines(b, width) == asked.kept.lines(stood, width));
    assert(asked.kept.pages(b) == asked.kept.pages(stood));
    assert(value_of(b, by.near.marked) == value_of(read, by.near.marked));
}

/// The read is of what is asked, and each row of the step stands where the tables have it.
pub(crate) proof fn lemma_what_is_read(
    b: ModuleBuilder,
    (of, all, asked, at): (Requests, Stand, BlockQuestion, Grouped),
    by: PagesAttended,
    seats: Option<(GroupSizes, SeatTables)>,
)
    requires
        asked.there(b, of, all) && at.there(b),
        pages_found(b, (of, asked, at), (by.first, by.own), by.reach),
        window_kept((b, b), asked, (by.reach, by.near), b.type_of(asked.query).shape[2]),
    ensures
        reads_what_is_asked(window_read(b, (of, asked, at), by), asked.told(b, of, seats)),
        each_row_known(asked.told(b, of, seats).calls, (b.m(all.request), b.m(all.own))),
{
    let (q, t) = (b.type_of(asked.query).shape, b.type_of(of.lists).shape);
    let (pages, u) = (b.type_of(by.reach.pages).shape, window_read(b, (of, asked, at), by));
    let (a, lines) = (asked.told(b, of, seats), asked.kept.pages(b) * asked.page);
    let tables = (b.m(of.lists), b.m(of.lens), b.m(of.starts));
    b.lemma_typed_as(of.lists);
    b.lemma_typed_as(of.lens);
    b.lemma_typed_as(of.starts);
    vstd::arithmetic::mul::lemma_mul_nonnegative(asked.kept.pages(b), asked.page as int);
    vstd::arithmetic::div_mod::lemma_mod_multiples_basic(asked.kept.pages(b), asked.page as int);
    lemma_calls(
        asked.sizes(b, of),
        u.array.array,
        tables,
        (q[0], t[0], t[1]),
        (asked.page, lines),
        u.array,
    );
    lemma_each_row_known(
        a.calls,
        (tables.2, tables.1),
        (b.m(all.request), b.m(all.own)),
        (q[0], t[0]),
    );
    lemma_read_is_kept(
        u,
        (b.m(by.reach.pages), b.m(by.near.keys), value_of(b, by.near.marked)),
        (asked.kept.lines(b, q[2]), lines),
        (pages[0], pages[1], asked.page, q[2]),
    );
    assert(a.kept == asked.kept.lines(b, q[2]) && a.width == q[2]);
}

/// What the steps of [`by_pages`] made for the attention, in the words of its proof.
pub(crate) open spec fn groups_attend(
    b: ModuleBuilder,
    (of, all, asked, at): (Requests, Stand, BlockQuestion, Grouped),
    by: PagesAttended,
) -> GroupsAttend {
    GroupsAttend {
        u: window_read(b, (of, asked, at), by),
        z: asked_sizes(b, by.query),
        query: b.m(by.query),
        piece: in_runs(by.near, b),
        stand: (b.m(all.request), b.m(all.own)),
    }
}

/// What each of the steps of [`by_pages`] promises, in front of the attention.
pub(crate) open spec fn steps_hold(
    b: ModuleBuilder,
    (of, all, asked, at): (Requests, Stand, BlockQuestion, Grouped),
    by: PagesAttended,
) -> bool {
    let z = asked_sizes(b, by.query);
    &&& asked.there(b, of, all) && at.there(b)
    &&& stands_found(b, (all, at), (by.first, by.own))
    &&& pages_found(b, (of, asked, at), (by.first, by.own), by.reach)
    &&& queries_found(b, (asked, at), by.query)
    &&& window_kept((b, b), asked, (by.reach, by.near), b.type_of(asked.query).shape[2])
    &&& z.groups * z.rows <= u64::MAX && z.heads * z.width <= u64::MAX
    &&& types_fit(b, by.query, by.near, sizes_of(b, by.query, by.near))
}

/// **Then all holds that the proof of the attention asks of the window's part.**
pub(crate) proof fn lemma_groups_hold(
    b: ModuleBuilder,
    (of, all, asked, at): (Requests, Stand, BlockQuestion, Grouped),
    by: PagesAttended,
    seats: Option<(GroupSizes, SeatTables)>,
)
    requires
        steps_hold(b, (of, all, asked, at), by),
    ensures
        groups_attend(b, (of, all, asked, at), by).holds(
            asked.told(b, of, seats),
            at.laid(b),
            b.type_of(asked.query).shape[0] as int,
        ),
{
    let (laid, q) = (b.type_of(at.row).shape, b.type_of(asked.query).shape);
    let (a, l, near) = (asked.told(b, of, seats), at.laid(b), by.near);
    let stand = (b.m(all.request), b.m(all.own));
    let g = groups_attend(b, (of, all, asked, at), by);
    b.lemma_typed_as(at.row);
    b.lemma_typed_as(all.request);
    b.lemma_typed_as(all.own);
    b.lemma_typed_as(asked.query);
    lemma_what_is_read(b, (of, all, asked, at), by, seats);
    lemma_asks_for(l, stand, (q[0], laid[0], laid[1]));
    lemma_queries_taken(
        (b.m(asked.query), b.type_of(asked.query)),
        l,
        (q[0], laid[0], laid[1]),
        b.type_of(by.query),
    );
    lemma_types_of_the_piece(b, (by.query, near), g.z);
    assert(g.typed()) by {
        reveal(GroupsAttend::typed);
    }
    assert(g.reads_its_piece(a)) by {
        reveal(GroupsAttend::reads_its_piece);
    }
}

/// **The steps of [`by_pages`] give each place its row's answer over its window.** `b` is the
/// module before the attention.
pub(crate) proof fn lemma_by_pages(
    b: ModuleBuilder,
    (of, all, asked, at): (Requests, Stand, BlockQuestion, Grouped),
    by: PagesAttended,
    made: HloMeaning,
    seats: Option<(GroupSizes, SeatTables)>,
)
    requires
        steps_hold(b, (of, all, asked, at), by),
        forall|w: RunStart| #[trigger]
            made(w) == attended_blocks(
                w,
                asked_sizes(b, by.query),
                (b.m(by.query)(w), b.m(asked.sink)(w)),
                pieces_at(b, seq![by.near], w),
            ),
    ensures
        places_answer(StepAsks::Window(asked.told(b, of, seats)), at.laid(b), made),
{
    let (a, g) = (asked.told(b, of, seats), groups_attend(b, (of, all, asked, at), by));
    lemma_groups_hold(b, (of, all, asked, at), by, seats);
    assert forall|w: RunStart| #[trigger]
        made(w) == attended_blocks(w, g.z, ((g.query)(w), (a.sink)(w)), seq![(g.piece)(w)]) by {
        assert(pieces_at(b, seq![by.near], w) =~= seq![by.near.at(b, w)]);
    }
    lemma_places_answer(g, (a, at.laid(b), made), b.type_of(asked.query).shape[0] as int);
}

/// **And over its entries, where the piece `more` has them.**
pub(crate) proof fn lemma_by_both(
    b: ModuleBuilder,
    (of, all, asked, at): (Requests, Stand, BlockQuestion, Grouped),
    (by, more): (PagesAttended, BlockPiece),
    made: HloMeaning,
    a: BlocksAsked,
    seats: Option<(GroupSizes, SeatTables)>,
)
    requires
        steps_hold(b, (of, all, asked, at), by) && a.near == asked.told(b, of, seats),
        types_fit(b, by.query, more, sizes_of(b, by.query, more)),
        piece_of_entries(a, at.laid(b), asked_sizes(b, by.query), in_runs(more, b)),
        forall|w: RunStart| #[trigger]
            made(w) == attended_blocks(
                w,
                asked_sizes(b, by.query),
                (b.m(by.query)(w), b.m(asked.sink)(w)),
                pieces_at(b, seq![by.near, more], w),
            ),
    ensures
        places_answer(StepAsks::Entries(a), at.laid(b), made),
{
    let (g, far) = (groups_attend(b, (of, all, asked, at), by), in_runs(more, b));
    lemma_groups_hold(b, (of, all, asked, at), by, seats);
    lemma_entries_have_types(b, (by.query, more));
    assert forall|w: RunStart| #[trigger]
        made(w) == attended_blocks(
            w,
            g.z,
            ((g.query)(w), (a.near.sink)(w)),
            seq![(g.piece)(w), far(w)],
        ) by {
        lemma_two_pieces(b, (by.near, more), w);
    }
    lemma_both_answer(g, far, (a, at.laid(b), made), b.type_of(asked.query).shape[0] as int);
}

/// **The piece that [`entries_of`] made is one of these rows' entries**, in the sizes of their
/// queries. `was` is the module before it, `b` behind it.
pub(crate) proof fn lemma_more_is_right(
    (was, b): (ModuleBuilder, ModuleBuilder),
    (of, all, asked, at): (Requests, Stand, BlockQuestion, Grouped),
    (by, more): (PagesAttended, BlockPiece),
    says: HostWords,
)
    requires
        asked.far is Some && asked.there(was, of, all) && at.there(was) && b.grows(was),
        was.has(by.first.request) && steps_hold(b, (of, all, asked, at), by),
        has_entries(
            (was, b),
            (asked.far->0, at, by.first.request),
            (was.type_of(asked.query).shape[0], was.type_of(of.lists).shape[0]),
            more,
        ),
    ensures
        piece_of_entries(
            (asked.far->0).asked(b, asked.told(b, of, says.seats), says.closed),
            at.laid(b),
            asked_sizes(b, by.query),
            in_runs(more, b),
        ),
{
    let (far, near) = (asked.far->0, asked.told(was, of, says.seats));
    let (q, t) = (was.type_of(asked.query).shape, was.type_of(of.lists).shape);
    let (a, z) = (far.asked(was, near, says.closed), asked_sizes(b, by.query));
    asked.lemma_still_asked((was, b), of, all);
    assert(far.asked(b, asked.told(b, of, says.seats), says.closed) == a) by {
        broadcast use ModuleBuilder::lemma_keeps;

    }
    assert(at.laid(b) == at.laid(was) && b.m(by.first.request) == was.m(by.first.request)
        && b.type_of(asked.query) == was.type_of(asked.query) && b.type_of(at.row) == was.type_of(
        at.row,
    )) by {
        broadcast use ModuleBuilder::lemma_keeps;

    }
    lemma_groups_are_of(b, (of, all, asked, at), by, a, says.seats);
    assert(tables_of_step(a, (q[0] as int, t[0] as int)));
    assert(z.rows == was.type_of(at.row).shape[1] && z.width == q[2] && near.width == q[2]);
    assert(far.entries.wide == q[2]);
    assert(piece_of_entries(far.asked(was, near, says.closed), at.laid(was), z, in_runs(more, b)));
}

/// Two pieces in a run.
pub(crate) proof fn lemma_two_pieces(
    b: ModuleBuilder,
    (near, more): (BlockPiece, BlockPiece),
    w: RunStart,
)
    ensures
        pieces_at(b, seq![near, more], w) == seq![in_runs(near, b)(w), in_runs(more, b)(w)],
{
    assert(pieces_at(b, seq![near, more], w) =~= seq![near.at(b, w), more.at(b, w)]);
}

/// A piece of entries has its types in every run.
pub(crate) proof fn lemma_entries_have_types(b: ModuleBuilder, (query, more): (Val, BlockPiece))
    requires
        b.wf() && types_fit(b, query, more, sizes_of(b, query, more)),
    ensures
        entries_typed(asked_sizes(b, query), in_runs(more, b)),
{
    lemma_types_of_the_piece(b, (query, more), asked_sizes(b, query));
    reveal(entries_typed);
}

/// The groups are of the requests that their first rows are of.
pub(crate) proof fn lemma_groups_are_of(
    b: ModuleBuilder,
    (of, all, asked, at): (Requests, Stand, BlockQuestion, Grouped),
    by: PagesAttended,
    a: BlocksAsked,
    seats: Option<(GroupSizes, SeatTables)>,
)
    requires
        steps_hold(b, (of, all, asked, at), by) && a.near == asked.told(b, of, seats),
    ensures
        groups_are_of(a, at.laid(b), b.m(by.first.request)),
{
    let (g, l) = (groups_attend(b, (of, all, asked, at), by), at.laid(b));
    let asks = StepAsks::Entries(a);
    lemma_groups_hold(b, (of, all, asked, at), by, seats);
    assert forall|at2: (RunStart, int), live: int, m: int, p: int, r: int|
        #![trigger asks.lists_right(at2, live), asks.call(at2).is_row_of(l.row_at(at2, (m, p)), r)]
        asks.lists_right(at2, live) && of_one_request(l, asks.call(at2), at2, live) && 0 <= m
            < l.groups && 0 <= p < l.many && l.counts_at(at2, (m, p)) && asks.call(at2).is_row_of(
            l.row_at(at2, (m, p)),
            r,
        ) implies index_at(b.m(by.first.request)(at2.0), at2.1, m) == HloNum::Int(r) by {
        let calls = a.near.calls;
        assert(calls(at2.0, at2.1).z.rows == b.type_of(asked.query).shape[0]);
        lemma_row_in_its_group((g.u.z, g.u.q), l, calls, g.stand, (at2, live), (m, p, r));
    }
    reveal(groups_are_of);
}

/// The query and the piece have their types in every run.
pub(crate) proof fn lemma_types_of_the_piece(
    b: ModuleBuilder,
    (query, near): (Val, BlockPiece),
    z: RoundSizes,
)
    requires
        b.wf() && types_fit(b, query, near, sizes_of(b, query, near)),
        z == asked_sizes(b, query),
    ensures
        forall|w: RunStart|
            {
                let (p, z) = (#[trigger] near.at(b, w), sizes_of(b, query, near));
                &&& with_places(asked_sizes(b, query), p) == z
                &&& b.m(query)(w).ty == (Ty { element: z.element, shape: z.wide().shape })
                &&& p.keys.ty == z.kept(z.element) && p.sees.ty == z.seen()
                &&& p.marked matches Some(v) ==> v.ty == z.there()
            },
{
    b.lemma_typed_as(query);
    b.lemma_typed_as(near.keys);
    b.lemma_typed_as(near.sees);
    if let Some(v) = near.marked {
        b.lemma_typed_as(v);
    }
    reveal(typed_as);
}

} // verus!
