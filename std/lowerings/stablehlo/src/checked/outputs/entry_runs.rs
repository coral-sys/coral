//! **A store of entries holds its nodes' rows**: an output whose view reads a run of an entry's
//! numbers at the block that the item's row ends ([`super::super::ending_view`]). The text makes an
//! entry for each row that the host's list names, so the stored rows are the list's and not the
//! step's: item `i`'s is the one whose entry of the list is `i`.
//!
//! What the list owes is `goes_by_list`: every item whose row ends a block stands in it, at an
//! entry that is stored at that block's place. The rest is `RowsThere`, as for a store of all rows.
use super::coded::check_coded_entries;
use super::row_runs::{find_piece, format_kept, run_hinted};
#[cfg(verus_keep_ghost)]
use super::row_runs::*;
use super::*;
use crate::checked::ending_view::{check_ending_view, RunPlace};
#[cfg(verus_keep_ghost)]
use crate::checked::{
    bytes::named::Lies,
    ending_view::{is_ending_view, lemma_point_ends, EndsSeen},
    for_some::full_of,
    ports::shown::has_rows_for,
    rows_found::rows_there,
    stored_rows::StoredRowsNote,
};
use crate::checked::{entries_kept::find_entries, ports::has_room, rows_found::RowsSeen, unit::SeenAs};
#[cfg(verus_keep_ghost)]
use crate::checked::for_some::SomeSeen;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::ArrayIn,
    for_some::{entry_is, gathered},
    paged_port::word_of,
    row_store::*,
    row_store_calls::numbered,
    rows_left::*,
    rows_output::*,
    states_read::{is_kept_table, lemma_word_stays},
    store::slot_of,
    stored::integer_in,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecId;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_fundamental_div_mod, lemma_mod_bound};
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

verus! {

/// Item `i`'s stored row is the one whose entry of the list `which` names it, on chip `chip`.
pub(crate) open spec fn listed_row(u: Lowered, which: HloMeaning, chip: int) -> OfItem {
    |r: ProgramLaunch, i: int, q: int| index_at(which(u.start(r)), chip, q) == HloNum::Int(i)
}

/// Entry `q` of the list is item `i`, and is stored at place `p`.
pub(crate) open spec fn stands_in_list(
    (which, slots): (HloValue, HloValue),
    c: int,
    (q, i, p): (int, int, int),
) -> bool {
    index_at(which, c, q) == HloNum::Int(i) && index_at(slots, c, q) == HloNum::Int(p)
}

/// **The rows of store `s` are those that the list `which` names**, in every launch: their places
/// fit the store, and each item whose slot ends a block stands in the list, at an entry that is
/// stored at that block's place. `table` is the program's argument with the slots, of so many
/// words.
#[verifier::opaque]
pub(crate) open spec fn goes_by_list(
    (p, k): (Program, KernelContract),
    s: RowsLeft,
    (t, which): (EndsSeen, HloMeaning),
    (table, words): ((int, int), u64),
) -> bool {
    &&& forall|rd: ByteReading| #[trigger] slots_fit(p, rd, k, s)
    &&& is_kept_table(p, k, table, (t.slots.array(), words), s.chip)
    &&& forall|rd: ByteReading, run: (Args, Mem, bool, RunsOwn), i: int| #[trigger]
        item_is_listed((p, k), (s, t, which, words), rd, run, i)
}

/// In this run item `i`, if its slot ends a block, stands in the list at an entry that is stored at
/// the block's place.
#[verifier::opaque]
pub(crate) open spec fn item_is_listed(
    (p, k): (Program, KernelContract),
    (s, t, which, words): (RowsLeft, EndsSeen, HloMeaning, u64),
    rd: ByteReading,
    run: (Args, Mem, bool, RunsOwn),
    i: int,
) -> bool {
    launched(p, k, run.0, run.1) && 0 <= i < item_count(run.1, run.0, k) ==> {
        let w = world(p, rd, launch_of(k), run.0, run.1, run.2, run.3);
        let a = t.slots.array();
        let place = closed_place(word_of(a, run.1, run.0, i), t.block as int);
        &&& i < words && integer_in(run.1, a.begins(run.0), a.element, i) is Int
        &&& (s.a.slots)(w).ty.shape == seq![s.rows]
        &&& place >= 0 ==> exists|q: int|
            0 <= q < s.rows && #[trigger] stands_in_list(
                (which(w), (s.a.slots)(w)),
                s.chip,
                (q, i, place),
            )
    }
}

/// Place `p` is that of the block that live row `i` ends, on a page that is live.
pub(crate) open spec fn ends_at(t: EndsSeen, (m, args): (Mem, Args), (i, p): (int, int)) -> bool {
    let (rows, pages) = (ParamId(t.rows as nat), ParamId(t.pages as nat));
    &&& args.ints.contains_key(rows) && args.ints.contains_key(pages) && 0 <= i < args.ints[rows]
    &&& t.known(m, args, i) && closed_place(t.slot(m, args, i), t.block as int) == p
    &&& 0 <= p < t.page * args.ints[pages]
}

/// **An entry that is stored is that of a live row which ends its block**, in every launch: the
/// other half of [`goes_by_list`].
#[verifier::opaque]
pub(crate) open spec fn stores_ended_alone(
    (p, k): (Program, KernelContract),
    s: RowsLeft,
    t: EndsSeen,
) -> bool {
    forall|rd: ByteReading, run: (Args, Mem, bool, RunsOwn), q: int| #[trigger]
        entry_is_ended((p, k), (s, t), rd, run, q)
}

/// In this run entry `q` of the store, if it has a place, is that of a live row that ends the block
/// there.
#[verifier::opaque]
pub(crate) open spec fn entry_is_ended(
    (p, k): (Program, KernelContract),
    (s, t): (RowsLeft, EndsSeen),
    rd: ByteReading,
    run: (Args, Mem, bool, RunsOwn),
    q: int,
) -> bool {
    launched(p, k, run.0, run.1) && 0 <= q < s.rows ==> {
        let w = world(p, rd, launch_of(k), run.0, run.1, run.2, run.3);
        let place = slot_of((s.a.slots)(w), s.chip, q);
        place >= 0 ==> exists|i: int| #[trigger] ends_at(t, (run.1, run.0), (i, place))
    }
}

/// That, for one entry in one run.
pub(crate) proof fn lemma_one_is_ended(
    (p, k): (Program, KernelContract),
    (s, t): (RowsLeft, EndsSeen),
    rd: ByteReading,
    run: (Args, Mem, bool, RunsOwn),
    q: int,
)
    requires
        stores_ended_alone((p, k), s, t),
    ensures
        entry_is_ended((p, k), (s, t), rd, run, q),
{
    reveal(stores_ended_alone);
}

/// The output that reads run `b` of the entry of each item that has one.
pub(crate) open spec fn entry_of(
    (u, s, o): (Lowered, RowsLeft, int),
    which: HloMeaning,
    b: RunPlace,
) -> StoredRun {
    StoredRun {
        o,
        a: b.array.array(),
        first: b.first as int,
        many: b.many as int,
        of_item: listed_row(u, which, s.chip),
    }
}

/// What a run of the contract's view has to do with a store.
pub(crate) open spec fn is_entry_run(s: RowsLeft, t: EndsSeen, b: RunPlace) -> bool {
    &&& b.wide == s.k.wide && b.array.element == s.k.t.element && 0 < t.block
    &&& s.k.first <= b.first && b.first + b.many <= s.k.first + s.k.many
    &&& s.k.block == 1 && s.k.fits()
}

/// One point of such a view: the entry of the item is stored where it stands.
proof fn lemma_point_at_entry(
    (u, s, o): (Lowered, RowsLeft, int),
    (t, which, b): (EndsSeen, HloMeaning, RunPlace),
    (table, words): ((int, int), u64),
    (r, pt): (ProgramLaunch, Point),
)
    requires
        is_ending_view(u.k.outputs[o].view, t, b) && is_entry_run(s, t, b),
        goes_by_list((u.p, u.k), s, (t, which), (table, words)),
        u.happened(r) && pt.len() >= 3 && u.item(r, pt[0]),
        point_ok(r.m1, r.args, u.k.outputs[o].view, pt),
    ensures
        exists|at: (int, int)| #[trigger]
            at_place((u, s, entry_of((u, s, o), which, b)), r, pt, at),
{
    let (v, i, a) = (u.k.outputs[o].view, pt[0], t.slots.array());
    let (run, w) = ((r.args, r.m0, true, r.own), u.start(r));
    let place = closed_place(word_of(a, r.m0, r.args, i), t.block as int);
    let slots = (s.a.slots)(w);
    assert(launched(u.p, u.k, run.0, run.1)) by {
        reveal(Lowered::happened);
    }
    assert(w == world(u.p, u.rd, launch_of(u.k), run.0, run.1, run.2, run.3));
    assert(is_kept_table(u.p, u.k, table, (a, words), s.chip) && slots_fit(u.p, u.rd, u.k, s) && 0
        <= i < words && integer_in(r.m0, a.begins(r.args), a.element, i) is Int && slots.ty.shape
        == seq![s.rows] && (place >= 0 ==> exists|q: int|
        0 <= q < s.rows && #[trigger] stands_in_list((which(w), slots), s.chip, (q, i, place))))
        by {
        reveal(goes_by_list);
        assert(item_is_listed((u.p, u.k), (s, t, which, words), u.rd, run, i));
        reveal(item_is_listed);
    }
    lemma_word_stays(u, r, table, (a, words), s.chip, i);
    assert(r.args.base.contains_key(a.buffer)) by {
        reveal(is_kept_table);
        lemma_table_based(u, r, table, (a, words), s.chip);
    }
    assert(t.known(r.m1, r.args, i) && t.slot(r.m1, r.args, i) == word_of(a, r.m0, r.args, i));
    lemma_point_ends((v, t, b), (r.m1, r.args), pt);
    assert(place == t.page * pt[4] + pt[5] && place >= 0);
    let q = choose|q: int|
        0 <= q < s.rows && #[trigger] stands_in_list((which(w), slots), s.chip, (q, i, place));
    let live = choose|live: int| #[trigger] s.k.asked(slots, u.p.chips, (s.chip, live));
    assert(s.k.asked(slots, u.p.chips, (s.chip, live))) by {
        reveal(slots_fit);
        assert(launched(u.p, u.k, run.0, run.1));
    }
    lemma_places_apart(s.k, slots, (s.chip, live), (q, q));
    lemma_fundamental_div_mod(place, 1);
    lemma_mod_bound(place, 1);
    assert(slot_of(slots, s.chip, q) == place && closed_place(place, 1) == place);
    vstd::arithmetic::mul::lemma_mul_is_commutative(b.wide as int, place);
    assert(at_place((u, s, entry_of((u, s, o), which, b)), r, pt, (q, place)));
}

/// The launch has the buffer of such a table.
proof fn lemma_table_based(
    u: Lowered,
    r: ProgramLaunch,
    table: (int, int),
    (a, words): (ArrayIn, u64),
    chip: int,
)
    requires
        u.happened(r) && is_kept_table(u.p, u.k, table, (a, words), chip),
    ensures
        r.args.base.contains_key(a.buffer),
{
    reveal(is_kept_table);
    reveal(crate::proofs::stored::is_argument);
    assert(launched(u.p, u.k, r.args, r.m0)) by {
        reveal(Lowered::happened);
    }
    assert(taken_at(u.p, launch_of(u.k), r.args, r.m0, table.0) is Some) by {
        reveal(placed);
    }
    lemma_points_to(launch_of(u.k), u.p.takes[table.0].slot, a, r.args, r.m0);
}

/// **The output names that run of the entries that are stored.**
pub(crate) proof fn lemma_names_entry(
    (u, s, o): (Lowered, RowsLeft, int),
    (t, which, b): (EndsSeen, HloMeaning, RunPlace),
    (table, words): ((int, int), u64),
)
    requires
        is_ending_view(u.k.outputs[o].view, t, b) && is_entry_run(s, t, b),
        goes_by_list((u.p, u.k), s, (t, which), (table, words)),
    ensures
        names_run(u, s, entry_of((u, s, o), which, b)),
{
    let v = u.k.outputs[o].view;
    assert forall|r: ProgramLaunch, pt: Point|
        #![trigger u.happened(r), point_ok(r.m1, r.args, v, pt)]
        u.happened(r) && pt.len() >= 3 && u.item(r, pt[0]) && point_ok(
            r.m1,
            r.args,
            v,
            pt,
        ) implies exists|at: (int, int)| #[trigger]
        at_place((u, s, entry_of((u, s, o), which, b)), r, pt, at) by {
        lemma_point_at_entry((u, s, o), (t, which, b), (table, words), (r, pt));
    }
    reveal(is_ending_view);
    reveal(names_run);
}

// ---------------------------------------------------------------- What is stored there
/// The value has a row for each entry of the list, each the node's row of the item that the entry
/// names; and its numbers are `v`'s, as they are or as their bits. So `v` reads as the node there.
proof fn lemma_listed_reads(
    (u, j): (Lowered, int),
    (made, v, which): (HloMeaning, HloMeaning, HloMeaning),
    (rows, items, chip): (int, int, int),
    (of, long): ((Element, Element), int),
)
    requires
        gathered(made, u.nodes[j].m, which, (rows, items)) && held_as(made, v, of),
        u.nodes[j].chip == chip && 0 <= chip < u.p.chips && has_rows_for(u, items),
        has_numbers(u.rd, of.1) && width(of.0) == width(of.1),
        of.0 == of.1 || float_format(of.1) && (of.0 is U16 || of.0 is U32),
        forall|w: RunStart| (#[trigger] made(w)).ty.shape.len() == 2 && made(w).ty.shape[1] == long,
    ensures
        node_reads(
            (u, j),
            (v, chip, rows),
            listed_row(u, which, chip),
            (of.0, (u.rd.codec)(of.1)),
            long,
        ),
{
    let own = listed_row(u, which, chip);
    let by = (of.0, (u.rd.codec)(of.1));
    assert forall|r: ProgramLaunch, i: int, q: int| #[trigger]
        row_stands((u, j), (v, chip, rows), own, (r, i, q), (by, long)) by {
        reveal(row_stands);
        if is_owed(u, r, i, j, chip) && own(r, i, q) && 0 <= q < rows {
            let w = u.start(r);
            let all = (u.nodes[j].m)(w);
            let want = row_of(all, chip, i);
            assert(w.exact && w.chips == u.p.chips) by {
                reveal(world);
            }
            assert(0 <= i < items) by {
                reveal(has_rows_for);
                assert(u.item(r, i));
            }
            assert(is_row(all, chip, i)) by {
                reveal(has_row_of);
            }
            assert(entry_is(which, w, chip, (q, i))) by {
                reveal(entry_is);
            }
            assert(is_row(made(w), chip, q) && row_of(made(w), chip, q) == want) by {
                reveal(gathered);
            }
            reveal(row_is_read);
            reveal(row_of);
            reveal(is_row);
            assert forall|e: int| 0 <= e < long implies reads_as(
                u.rd,
                by,
                #[trigger] cell(v(w), chip, q, e),
                want[e],
            ) by {
                let z = cell(made(w), chip, q, e);
                assert(is_known(made(w).ty.element, z) && want[e] == real_of(z));
                assert(stands_for(w.decode, cell(v(w), chip, q, e), of, real_of(z))) by {
                    reveal(held_as);
                }
                lemma_reads_as(u, r, cell(v(w), chip, q, e), of, want[e]);
            }
        }
    }
    reveal(node_reads);
}

// ---------------------------------------------------------------- The check
/// The walk says that node `j` is for some items the value `v`, made for the rows of `which`, of so
/// many items at the most.
pub(super) open spec fn is_made_by(
    who: WhoHasWhat,
    (j, n): (int, SomeSeen),
    (which, v, items): (Val, Val, u64),
) -> bool {
    let s = who.some@[n.by as int];
    &&& who.nodes@[j].at.of == SeenAs::ForSome(n) && n.by < who.some@.len()
    &&& s.which == which && s.value == v && s.items == items
}

/// The value that the text makes for the rows of the list `which`, of which node `j` is for every
/// item, and how many items the walk says that there are.
pub(super) fn find_made(
    asked: Asked<'_>,
    who: &WhoHasWhat,
    (j, chip): (u64, u64),
    (which, long): (Val, u64),
) -> (r: Result<(Val, u64), No>)
    requires
        asked.right() && who.nodes@.len() == asked.contract.body@.len(),
    ensures
        r matches Ok((v, items)) ==> j < who.nodes@.len() && who.nodes@[j as int].chip == chip
            && exists|n: SomeSeen| #[trigger] is_made_by(*who, (j as int, n), (which, v, items)),
        r matches Ok((_, items)) ==> forall|u: Lowered|
            u.k == read_contract(*asked.contract) ==> #[trigger] has_rows_for(u, items as int),
{
    if j >= who.nodes.len() as u64 {
        return Err("a node of which the walk says nothing");
    }
    let seen = &who.nodes[j as usize];
    let SeenAs::ForSome(n) = &seen.at.of else {
        return Err(
            "an entry that is stored by a list, of a node that the text makes for every row",
        );
    };
    if seen.chip != chip {
        return Err("an output of a value that another chip has");
    }
    if n.by >= who.some.len() {
        return Err("a value for some items that the walk does not list");
    }
    let s = &who.some[n.by];
    if s.which.0 != which.0 || s.long != long {
        return Err(
            "a value that is made by another list than the store goes by, or of another length",
        );
    }
    if !has_room(asked, s.items) {
        return Err("more items than the value is made of");
    }
    proof {
        assert(is_made_by(*who, (j as int, *n), (which, s.value, s.items)));
    }
    Ok((s.value, s.items))
}

/// The value that the walk says is made for the rows of the list has those rows of the node.
proof fn lemma_made_for(
    who: WhoHasWhat,
    f: ModuleValues,
    j: int,
    (which, made, items): (Val, Val, u64),
) -> (n: SomeSeen)
    requires
        all_some_right(who, f),
        exists|n: SomeSeen| #[trigger] is_made_by(who, (j, n), (which, made, items)),
    ensures
        is_made_by(who, (j, n), (which, made, items)),
        gathered(
            (f.m)(made),
            full_of(who.some@, f, n.by as int),
            (f.m)(which),
            (f.ty(which).shape[0] as int, items as int),
        ),
{
    let n = choose|n: SomeSeen| #[trigger] is_made_by(who, (j, n), (which, made, items));
    reveal(all_some_right);
    assert(some_right(who.some@, f, n.by as int));
    reveal(some_right);
    n
}

/// Whose row is whose, in each unit: the list on chip `chip` says it.
pub(crate) open spec fn listed_rows(list: HloMeaning, chip: int) -> spec_fn(Lowered) -> OfItem {
    |u: Lowered| listed_row(u, list, chip)
}

/// **Whether value `v` has on chip `chip`, in each of `rows` rows, `long` elements of `kept` that
/// codec `codec` reads as node `j`'s row** of the item that the list `which` names there. The text
/// makes the node for these items alone.
fn check_entries_read(
    asked: Asked<'_>,
    (f, steps): (&NotedModule, &Steps<'_>),
    who: &WhoHasWhat,
    (j, which): (u64, Val),
    (v, chip): (Val, u64),
    (rows, long): (u64, u64),
    (kept, codec): (Element, u64),
) -> (r: Result<(), No>)
    requires
        asked.right() && steps.right() && steps.it() == f.it() && steps.values() == f.values(),
        who.nodes@.len() == asked.contract.body@.len() && chip < f.it().chips,
        all_some_right(*who, f.values()),
        f.values().ty(which).shape == seq![rows],
        f.values().ty(v).shape.len() == 2 && f.values().ty(v).shape[1] == long,
    ensures
        r is Ok ==> j < asked.contract.body@.len() && read_in_each(
            (*f, *asked.contract, asked.tables(), *who),
            (j as int, v, chip as int),
            listed_rows(f.it().m(which), chip as int),
            (rows as int, (kept, CodecId(codec as nat)), long as int),
        ),
{
    if same_element(kept, Element::U8) {
        let (at, sizes) = ((v, chip), (rows, long));
        return check_coded_entries(asked, (f, steps), who, (j, which), at, sizes, codec);
    }
    let format = format_kept(asked, (kept, codec))?;
    let (made, items) = find_made(asked, who, (j, chip), (which, long))?;
    let at = ValueSeen { value: made, bits_of: None, of: SeenAs::Itself };
    if !is_held(steps, at, v, kept, format) {
        return Err("another value than that of the node which the output names");
    }
    proof {
        let (c, tables, vals, on) = (*asked.contract, asked.tables(), f.values(), chip as int);
        lemma_has_types(steps);
        reveal(has_types);
        let n = lemma_made_for(*who, vals, j as int, (which, made, items));
        let (m_made, m_v, list) = ((vals.m)(made), (vals.m)(v), (vals.m)(which));
        let full = full_of(who.some@, vals, n.by as int);
        assert(gathered(m_made, full, list, (rows as int, items as int)));
        assert(at.meaning(vals) == m_made);
        let (own, of) = (listed_rows(list, on), (kept, CodecId(codec as nat)));
        assert forall|u: Lowered| #[trigger]
            unit_of_check(*f, c, tables, *who, u) && joins_everywhere(
                u,
                f.noted(),
                *who,
            ) implies has_it_too(u, j as int, on) && node_reads(
            (u, j as int),
            (m_v, on, rows as int),
            own(u),
            of,
            long as int,
        ) by {
            assert(u.nodes[j as int].m == full);
            assert(of.1 == (u.rd.codec)(format) && has_numbers(u.rd, format)) by {
                reveal(reads_codecs);
                assert(names_format(asked.codecs@[codec as int].id@, format));
            }
            lemma_listed_reads(
                (u, j as int),
                (m_made, m_v, list),
                (rows as int, items as int, on),
                ((kept, format), long as int),
            );
        }
        let all = (*f, c, tables, *who);
        let (x, to) = ((j as int, v, on), (rows as int, of, long as int));
        assert forall|u: Lowered| #[trigger] read_there(all, x, own, to, u) by {
            reveal(read_there);
        }
        reveal(read_in_each);
    }
    Ok(())
}

/// **Whether pool `g` of entries holds what output `o`, the value of node `j`, asks for.**
pub(super) fn check_in_entries(
    asked: Asked<'_>,
    (f, steps): (&NotedModule, &Steps<'_>),
    who: &WhoHasWhat,
    (o, j): (usize, u64),
    (left, x): (&Left<'_>, &RowsSeen),
    g: Ghost<int>,
) -> (r: Result<(), No>)
    requires
        asked.right() && steps.right() && steps.it() == f.it() && steps.values() == f.values(),
        o < asked.contract.outputs@.len(),
        asked.contract.outputs@[o as int].source == OperandWire::Body(j),
        who.nodes@.len() == asked.contract.body@.len(),
        !drawn_by_note(f.noted(), *who, j as int),
        all_some_right(*who, f.values()) && x.what.holds(f.values()),
        x.at == (Lies { buffer: left.buffer, first: left.first, element: left.array.element }),
        rows_there(
            f.it().program(),
            read_contract(*asked.contract),
            (x.store(f.values(), *left, g@), x.at.array()),
        ),
        is_left(steps.it(), steps.kept_types(), read_launch(*asked.launch), g@, *left),
    ensures
        r is Ok ==> output_right(*f, *asked.contract, asked.tables(), *who, o as int),
{
    proof {
        reveal(crate::meaning::wire::read_operand);
    }
    let view = &asked.contract.outputs[o].view;
    let writes = &asked.contract.events[0].writes;
    let what = &x.what;
    proof {
        assert(left.chip < f.it().chips) by {
            reveal(is_left);
        }
    }
    let (t, which, Ghost(z)) = find_entries(
        asked,
        (f.module(), steps, f.notes()),
        writes,
        (left, x),
    )?;
    let Some((first, many)) = run_hinted(view, 6, (left.first, x.at.element)) else {
        return Err("no view of a run of an entry's numbers");
    };
    let b = RunPlace { array: x.at, wide: what.wide, first, many };
    if !check_ending_view(view, &t, &b) {
        return Err("no view of a run of an entry's numbers at the block that its row ends");
    }
    let v = find_piece(steps, x, (first, many))?;
    proof {
        reveal(is_piece);
    }
    let (on, by) = ((v, left.chip), (x.at.element, view.codec));
    check_entries_read(asked, (f, steps), who, (j, which), on, (what.rows, many), by)?;
    proof {
        let (c, k, vals) = (*asked.contract, read_contract(*asked.contract), f.values());
        asked.lemma_reads();
        lemma_has_types(steps);
        reveal(has_types);
        let s = x.store(vals, *left, g@);
        assert(s.k.fits() && x.at.element == s.k.t.element) by {
            reveal(StoredRowsNote::holds);
            reveal(numbered);
            reveal(rows_there);
        }
        let m_v = (vals.m)(v);
        assert(is_piece(vals, *what, v, (first, many)));
        reveal(is_piece);
        reveal(output_right);
        assert forall|u: Lowered| #[trigger]
            unit_of_check(*f, c, asked.tables(), *who, u) && joins_everywhere(
                u,
                f.noted(),
                *who,
            ) implies u.output_owed(o as int) by {
            assert(u.p == f.it().program() && u.k == k);
            assert(u.k.outputs[o as int] == read_output(c.outputs@[o as int]) && u.k.body.len()
                == c.body@.len()) by {
                reveal(read_contract);
            }
            assert(has_it_too(u, j as int, s.chip) && node_reads(
                (u, j as int),
                (m_v, s.chip, s.rows as int),
                listed_row(u, z.which, s.chip),
                (x.at.element, read_view(*view).codec),
                many as int,
            )) by {
                let to = (s.rows as int, (x.at.element, CodecId(view.codec as nat)), many as int);
                let (all, at) = ((*f, c, asked.tables(), *who), (j as int, v, s.chip));
                assert(m_v == f.it().m(v) && z.which == f.it().m(which));
                lemma_read_there(all, at, listed_rows(z.which, s.chip), to, u);
                assert(listed_rows(z.which, s.chip)(u) == listed_row(u, z.which, s.chip));
                assert(read_view(*view).codec == to.1.1) by {
                    reveal(read_view);
                }
            }
            let of = (u, s, o as int);
            let there = RowsThere { s, x: entry_of(of, z.which, b), v: m_v };
            assert(goes_by_list((u.p, u.k), s, (t, z.which), (z.table, z.words)));
            lemma_names_entry(of, (t, z.which, b), (z.table, z.words));
            assert(slots_fit(u.p, u.rd, u.k, s)) by {
                reveal(goes_by_list);
            }
            assert(there.stands(u, j as nat));
            lemma_rows_owe_nothing(there, u, j as nat);
        }
    }
    Ok(())
}

} // verus!
