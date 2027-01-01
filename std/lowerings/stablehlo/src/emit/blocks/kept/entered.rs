//! **The piece that `entries_of` makes has the entries that its rows read** (`has_entries`), for
//! each of its three ways: all closed entries, the taken ones by their truths, and the taken ones
//! of rows alone by their lists.
#[cfg(verus_keep_ghost)]
use super::*;
use vstd::prelude::*;

verus! {

/// **The piece has the entries that the rows `at` read**, whatever else the host says of the step:
/// for groups of the requests `request`.
pub(crate) open spec fn has_entries(
    (was, b): (ModuleBuilder, ModuleBuilder),
    (far, at, request): (Far, Grouped, Val),
    (rows, requests): (u64, u64),
    p: BlockPiece,
) -> bool {
    &&& p.there(b)
    &&& forall|near: WindowAsked, closed: HloMeaning, z: RoundSizes|
        #![trigger piece_of_entries(far.asked(was, near, closed), at.laid(was), z, in_runs(p, b))]
        {
            let a = far.asked(was, near, closed);
            &&& tables_of_step(a, (rows as int, requests as int))
            &&& groups_are_of(a, at.laid(was), was.m(request))
            &&& near.width == far.entries.wide && z.width == far.entries.wide
            &&& z.rows == was.type_of(at.row).shape[1]
        } ==> piece_of_entries(far.asked(was, near, closed), at.laid(was), z, in_runs(p, b))
}

/// What is read of the entries, in the words that the read is said in.
pub(crate) open spec fn entries_read(
    b: ModuleBuilder,
    (far, at, request): (Far, Grouped, Val),
    pages: Val,
    p: BlockPiece,
    requests: u64,
) -> GroupsRead {
    let laid = b.type_of(at.row).shape;
    let lists = ListSizes {
        requests: requests as int,
        listed: far.listed(b) as int,
        page: far.entries.page as int,
    };
    let none = b.m(request);
    GroupsRead {
        z: PageSizes {
            groups: laid[0] as int,
            rows: laid[1] as int,
            window: 1,
            pages: far.listed(b) as int,
            lists,
        },
        q: GroupedRows { request: none, first: none, own: none, counts: b.m(at.counts) },
        lists: b.m(far.lists),
        read: b.m(pages),
        sees: b.m(p.sees),
        keys: b.m(p.keys),
        marked: value_of(b, p.marked),
        lines: far.pages(b) * far.entries.page,
        array: LastRows {
            array: none,
            wide: far.entries.wide as int,
            places: 1,
            rows: 0,
            which: |w: RunStart, c: int, u: int| u,
        },
    }
}

/// The piece in each run is what was read, by its types.
pub(crate) proof fn lemma_entries_piece(
    b: ModuleBuilder,
    u: GroupsRead,
    p: BlockPiece,
    z: RoundSizes,
)
    requires
        b.wf() && p.there(b) && u.keys == b.m(p.keys) && u.sees == b.m(p.sees),
        u.marked == value_of(b, p.marked),
        b.type_of(p.keys).shape.len() == 3 && b.type_of(p.keys).shape[1] == u.z.places(),
    ensures
        is_what_was_read(u, z, in_runs(p, b)),
{
    b.lemma_typed_as(p.keys);
    reveal(typed_as);
    reveal(is_what_was_read);
}

/// **All closed entries**: the pages of each group's request, all of them, and the places less than
/// each row's count.
pub(crate) proof fn lemma_closed_entries(
    (was, found, b): (ModuleBuilder, ModuleBuilder, ModuleBuilder),
    (far, at, request): (Far, Grouped, Val),
    (rows, requests): (u64, u64),
    (reach, p): (PagesRead, BlockPiece),
)
    requires
        far.there(was, (rows, requests, far.entries.wide)) && was.wf() && at.there(was),
        was.has(request) && found.grows(was) && b.grows(found),
        far.which is Closed && p.there(b) && p.sees == reach.sees,
        found.has(reach.pages) && found.has(reach.sees),
        ({
            let (laid, of, many) = (was.type_of(at.row).shape, far.entries, far.listed(was));
            let z = EntryPages {
                groups: laid[0] as int,
                rows: laid[1] as int,
                from: 0,
                pages: many as int,
                lists: ListSizes {
                    requests: requests as int,
                    listed: many as int,
                    page: of.page as int,
                },
            };
            let closed = means::take_rows(
                was.m(far.which->Closed_0),
                was.m(at.row),
                laid_type(laid[0], laid[1]),
            );
            let q = EntriesAsked { request: was.m(request), closed, counts: was.m(at.counts) };
            &&& finds_entries(z, (q, was.m(far.lists)), (found.m(reach.pages), found.m(reach.sees)))
            &&& many * of.page <= u64::MAX
            &&& b.type_of(p.keys) == (Ty {
                element: Element::Bf16,
                shape: seq![laid[0], (many * of.page) as u64, of.wide],
            })
            &&& gives_kept_rows(
                (found.m(reach.pages), b.m(p.keys), value_of(b, p.marked)),
                (KeptForm::of_entries(of).lines(found, of.wide), far.pages(found) * of.page),
                (laid[0], many, of.page, of.wide),
            )
        }),
    ensures
        has_entries((was, b), (far, at, request), (rows, requests), p),
{
    broadcast use {ModuleBuilder::lemma_keeps, ModuleBuilder::lemma_keeps_through};

    let (laid, of, many) = (was.type_of(at.row).shape, far.entries, far.listed(was));
    let (l, u) = (at.laid(was), entries_read(b, (far, at, request), reach.pages, p, requests));
    let given = was.m(far.which->Closed_0);
    was.lemma_typed_as(at.row);
    was.lemma_typed_as(far.which->Closed_0);
    assert(KeptForm::of_entries(of).lines(found, of.wide) == lines_of_codes(
        (was.m(of.coded), was.m(of.turned)),
        (of.wide, of.codes, of.group),
    ));
    lemma_read_is_kept(
        u,
        (found.m(reach.pages), b.m(p.keys), value_of(b, p.marked)),
        (KeptForm::of_entries(of).lines(found, of.wide), far.pages(found) * of.page),
        (laid[0], many, of.page, of.wide),
    );
    assert forall|near: WindowAsked, closed: HloMeaning, z: RoundSizes|
        #![trigger piece_of_entries(far.asked(was, near, closed), at.laid(was), z, in_runs(p, b))]
        ({
            let a = far.asked(was, near, closed);
            &&& tables_of_step(a, (rows as int, requests as int))
            &&& groups_are_of(a, at.laid(was), was.m(request))
            &&& near.width == of.wide && z.width == of.wide && z.rows == laid[1]
        }) implies piece_of_entries(
        far.asked(was, near, closed),
        at.laid(was),
        z,
        in_runs(p, b),
    ) by {
        let a = far.asked(was, near, closed);
        let ez = EntryPages {
            groups: laid[0] as int,
            rows: laid[1] as int,
            from: 0,
            pages: many as int,
            lists: u.z.lists,
        };
        let counted = means::take_rows(given, l.row, laid_type(laid[0], laid[1]));
        let q = EntriesAsked { request: was.m(request), closed: counted, counts: l.counts };
        lemma_groups_ask(
            (a, l),
            (was.m(request), given),
            (rows, laid[0], laid[1]),
            requests as int,
        );
        lemma_sees_closed(
            (a, l),
            (ez, q, was.m(far.lists)),
            (b.m(reach.pages), b.m(reach.sees)),
            given,
        );
        lemma_entries_piece(b, u, p, z);
        assert(calls_of_entries(a, u));
        lemma_in_order((a, l, u), (z, in_runs(p, b)));
    }
}

/// **The entries that rows alone have taken, by their lists**: the same pages, and out of them the
/// entries that each row's list names.
pub(crate) proof fn lemma_entries_listed(
    (was, found, b): (ModuleBuilder, ModuleBuilder, ModuleBuilder),
    (far, at, request): (Far, Grouped, Val),
    (rows, requests): (u64, u64),
    (own, places, given): (Val, Val, HloMeaning),
    p: BlockPiece,
)
    requires
        far.there(was, (rows, requests, far.entries.wide)) && was.wf() && at.there(was),
        was.has(request) && found.grows(was) && b.grows(found),
        was.type_of(request) == line_of_i32(was.type_of(at.row).shape[0]),
        rows_are_listed(was, (Some(far), at), rows, Some(places)) && found.has(own) && p.there(b),
        ({
            let (laid, of, many) = (was.type_of(at.row).shape, far.entries, far.listed(was));
            let to = Ty { element: Element::I32, shape: seq![laid[0], many] };
            let s = of.taken_sizes(found, own, places);
            &&& given == means::take_rows(was.m(far.lists), was.m(request), to)
            &&& same_inside(found.m(own), given, to.shape) && found.type_of(own) == to
            &&& s.fit()
            &&& forall|lines: int| #[trigger]
                of.has_lines(found, lines) ==> takes_listed(
                    s,
                    of.taken_of(found, own, (places, at.counts), lines),
                    in_runs(p, b),
                )
        }),
    ensures
        has_entries((was, b), (far, at, request), (rows, requests), p),
{
    broadcast use {ModuleBuilder::lemma_keeps, ModuleBuilder::lemma_keeps_through};

    let (laid, of, many) = (was.type_of(at.row).shape, far.entries, far.listed(was));
    let (l, lines) = (at.laid(was), far.pages(was) * of.page);
    let (s, x) = (
        of.taken_sizes(found, own, places),
        of.taken_of(found, own, (places, at.counts), lines),
    );
    was.lemma_typed_as(far.lists);
    was.lemma_typed_as(request);
    assert(of.has_lines(found, lines));
    assert forall|near: WindowAsked, closed: HloMeaning, z: RoundSizes|
        #![trigger piece_of_entries(far.asked(was, near, closed), at.laid(was), z, in_runs(p, b))]
        ({
            let a = far.asked(was, near, closed);
            &&& tables_of_step(a, (rows as int, requests as int))
            &&& groups_are_of(a, at.laid(was), was.m(request))
            &&& near.width == of.wide && z.width == of.wide && z.rows == laid[1]
        }) implies piece_of_entries(
        far.asked(was, near, closed),
        at.laid(was),
        z,
        in_runs(p, b),
    ) by {
        let a = far.asked(was, near, closed);
        lemma_reads_own_lists(
            (a, l),
            (was.m(request), was.m(far.lists), found.m(own)),
            (rows, requests, laid[0], many),
        );
        assert(rows_have_pages(s, x, a, l)) by {
            reveal(reads_the_lists);
            reveal(rows_have_pages);
        }
        lemma_rows_listed_of((a, l), (s, x), far.truths(was), (rows as int, requests as int));
        assert(tables_of_entries(s, x, a)) by {
            reveal(tables_of_entries);
        }
        lemma_taken_piece(s, x, (a, l), z, in_runs(p, b));
    }
}

/// **The entries that the rows have taken, by their truths**: the same pages, and the places whose
/// bits are set.
pub(crate) proof fn lemma_entries_by_truths(
    (was, found, b): (ModuleBuilder, ModuleBuilder, ModuleBuilder),
    (far, at, request): (Far, Grouped, Val),
    (rows, requests): (u64, u64),
    (own, words, given): (Val, Val, HloMeaning),
    p: BlockPiece,
)
    requires
        far.there(was, (rows, requests, far.entries.wide)) && was.wf() && at.there(was),
        was.has(request) && found.grows(was) && b.grows(found),
        was.type_of(request) == line_of_i32(was.type_of(at.row).shape[0]),
        far.which is Taken && p.there(b) && found.has(own) && found.has(words),
        ({
            let (laid, of, many) = (was.type_of(at.row).shape, far.entries, far.listed(was));
            let (to, deep) = (
                Ty { element: Element::I32, shape: seq![laid[0], many] },
                Ty { element: Element::U32, shape: seq![laid[0], laid[1], many] },
            );
            &&& given == means::take_rows(was.m(far.lists), was.m(request), to) && same_inside(
                found.m(own),
                given,
                to.shape,
            )
            &&& found.m(words) == means::take_rows(
                was.m(far.which->Taken_words),
                was.m(at.row),
                deep,
            )
            &&& many * 32 <= u64::MAX && laid[0] * laid[1] <= u64::MAX
            &&& b.type_of(p.keys) == (Ty {
                element: Element::Bf16,
                shape: seq![laid[0], (many * 32) as u64, of.wide],
            })
            &&& gives_kept_rows(
                (found.m(own), b.m(p.keys), value_of(b, p.marked)),
                (KeptForm::of_entries(of).lines(found, of.wide), far.pages(found) * of.page),
                (laid[0], many, of.page, of.wide),
            )
            &&& sees_by_truths(
                (found.m(words), found.m(at.counts)),
                b.m(p.sees),
                (laid[0], laid[1], many),
            )
        }),
    ensures
        has_entries((was, b), (far, at, request), (rows, requests), p),
{
    broadcast use {ModuleBuilder::lemma_keeps, ModuleBuilder::lemma_keeps_through};

    let (laid, of, many) = (was.type_of(at.row).shape, far.entries, far.listed(was));
    let (l, u) = (at.laid(was), entries_read(b, (far, at, request), own, p, requests));
    was.lemma_typed_as(at.row);
    was.lemma_typed_as(far.lists);
    was.lemma_typed_as(request);
    was.lemma_typed_as(far.which->Taken_words);
    assert(KeptForm::of_entries(of).lines(found, of.wide) == lines_of_codes(
        (was.m(of.coded), was.m(of.turned)),
        (of.wide, of.codes, of.group),
    ));
    lemma_read_is_kept(
        u,
        (found.m(own), b.m(p.keys), value_of(b, p.marked)),
        (KeptForm::of_entries(of).lines(found, of.wide), far.pages(found) * of.page),
        (laid[0], many, of.page, of.wide),
    );
    lemma_words_of_rows(was.m(far.which->Taken_words), l, (rows, laid[0], laid[1], many));
    assert forall|near: WindowAsked, closed: HloMeaning, z: RoundSizes|
        #![trigger piece_of_entries(far.asked(was, near, closed), at.laid(was), z, in_runs(p, b))]
        ({
            let a = far.asked(was, near, closed);
            &&& tables_of_step(a, (rows as int, requests as int))
            &&& groups_are_of(a, at.laid(was), was.m(request))
            &&& near.width == of.wide && z.width == of.wide && z.rows == laid[1]
        }) implies piece_of_entries(
        far.asked(was, near, closed),
        at.laid(was),
        z,
        in_runs(p, b),
    ) by {
        let a = far.asked(was, near, closed);
        lemma_reads_own_lists(
            (a, l),
            (was.m(request), was.m(far.lists), b.m(own)),
            (rows, requests, laid[0], many),
        );
        lemma_sees_taken(
            (a, l),
            (b.m(words), b.m(p.sees)),
            a.taken->0,
            (laid[0], laid[1], many),
            rows as int,
        );
        lemma_entries_piece(b, u, p, z);
        assert(calls_of_entries(a, u));
        lemma_in_order((a, l, u), (z, in_runs(p, b)));
    }
}

} // verus!
