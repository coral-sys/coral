//! **The attention over the last kept rows, with its note** (`attended`): the two texts of
//! [`super::kept`], each row for itself or in groups, for a contract's words, and behind the value
//! what it is told to be ([`WindowNote`], or [`EntriesNote`] where the rows read entries of their
//! closed blocks too), for whoever holds the module against the contract.
use super::groups::SeatLists;
#[cfg(verus_keep_ghost)]
use super::kept::HostWords;
use super::kept::{each_for_itself, in_groups, BlockQuestion, Far, KeptForm, Which};
use super::refuse;
use crate::builder::{same_element, ModuleBuilder};
#[cfg(verus_keep_ghost)]
use crate::checked::note::ModuleValues;
use crate::checked::entries_note::{EntriesNote, EntriesRead};
use crate::checked::note::LoweringNote;
use crate::checked::window_note::{SeatsNote, WindowNote};
use crate::emit::reads::{stand, Requests};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
use crate::ir::{Element, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attention::PagedCall, block_asks::*, block_lines::*, block_told::*, rows::typed_as,
    rows_stand::line_of_i32,
};
use crate::why::EmitError;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// Whether the value has this type, of one dimension or more.
fn is_typed(b: &ModuleBuilder, v: Val, element: Element, shape: &[u64]) -> (r: bool)
    ensures
        r ==> b.has(v) && b.type_of(v) == (Ty { element, shape: shape@ }),
{
    let own = b.shape(v);
    b.knows(v) && same_element(b.element(v), element) && crate::builder::same_shape(own, shape)
}

/// The sizes of such an attention, by its words and the module's arrays.
#[derive(Clone, Copy)]
struct Sizes {
    rows: u64,
    heads: u64,
    width: u64,
    codes: u64,
    group: u64,
    window: u64,
    requests: u64,
    listed: u64,
    page: u64,
    lines: u64,
}

/// What goes into it.
#[derive(Clone, Copy)]
struct Given {
    given: Val,
    sink: Val,
    coded: Val,
    turned: Val,
    of: Requests,
}

/// The sizes go together, and the module has the arrays.
spec fn fits(z: Sizes, g: Given, words: Seq<u64>, b: ModuleBuilder) -> bool {
    &&& words.len() == 8 && words[0] == z.heads && words[1] == z.width && words[2] == z.width
        - z.codes && words[3] == z.group && words[4] == z.window && words[5] == 0 && words[6] == 0
    &&& 0 < z.heads && 0 < z.codes < z.width && 0 < z.window && 0 < z.page && z.heads * z.width
        <= u64::MAX && bytes_laid((z.width, z.codes, z.group)).right()
    &&& z.listed * z.page <= i32::MAX && z.lines <= i32::MAX && z.requests < u64::MAX
    &&& b.has(g.coded) && b.type_of(g.coded).element is U8 && b.has(g.turned) && b.type_of(
        g.turned,
    ).element is U16 && b.type_of(g.turned).shape[0] == b.type_of(g.coded).shape[0]
    &&& z.lines == b.type_of(g.coded).shape[0] * z.page
    &&& b.has(g.given) && b.type_of(g.given) == (Ty {
        element: Element::Bf16,
        shape: seq![z.rows, (z.heads * z.width) as u64],
    })
    &&& b.has(g.sink) && b.type_of(g.sink) == (Ty { element: Element::F32, shape: seq![z.heads] })
    &&& b.has(g.of.lists) && b.type_of(g.of.lists) == (Ty {
        element: Element::I32,
        shape: seq![z.requests, z.listed],
    })
    &&& b.has(g.of.lens) && b.type_of(g.of.lens) == line_of_i32(z.requests)
    &&& b.has(g.of.starts) && b.type_of(g.of.starts) == line_of_i32((z.requests + 1) as u64)
}

/// Whether they do, and which they are.
fn sizes_of(
    b: &ModuleBuilder,
    words: &[u64],
    g: Given,
    (position, codes, group, page): (u64, u64, u64, u64),
) -> (r: Option<Sizes>)
    ensures
        r matches Some(z) ==> fits(z, g, words@, *b) && z.codes == codes && z.group == group
            && z.page == page && z.width == position,
{
    if words.len() != 8 || words[5] != 0 || words[6] != 0 || group == 0 || codes == 0 || page == 0 {
        return None;
    }
    let (heads, width, window) = (words[0], words[1], words[4]);
    if heads == 0 || window == 0 || width != position || width <= codes || words[2] != width - codes
        || words[3] != group || width > i32::MAX as u64 || group > i32::MAX as u64 || codes % group
        != 0 || codes / group > width - codes {
        return None;
    }
    let all = heads.checked_mul(width)?;
    if !b.knows(g.given) || !b.knows(g.coded) || !b.knows(g.turned) || !b.knows(g.of.lists) {
        return None;
    }
    let (given, lists) = (slice_to_vec(b.shape(g.given)), slice_to_vec(b.shape(g.of.lists)));
    let (coded, turned) = (slice_to_vec(b.shape(g.coded)), slice_to_vec(b.shape(g.turned)));
    if given.len() != 2 || lists.len() != 2 || coded.len() != 3 || turned.len() != 3 || coded[0]
        != turned[0] || lists[0] == u64::MAX {
        return None;
    }
    let (rows, requests, listed) = (given[0], lists[0], lists[1]);
    let lines = coded[0].checked_mul(page)?;
    let reach = listed.checked_mul(page)?;
    if lines > i32::MAX as u64 || reach > i32::MAX as u64 {
        return None;
    }
    let right = is_typed(b, g.given, Element::Bf16, &[rows, all]) && is_typed(
        b,
        g.sink,
        Element::F32,
        &[heads],
    ) && is_typed(b, g.of.lists, Element::I32, &[requests, listed]) && is_typed(
        b,
        g.of.lens,
        Element::I32,
        &[requests],
    ) && is_typed(b, g.of.starts, Element::I32, &[requests + 1]) && same_element(
        b.element(g.coded),
        Element::U8,
    ) && same_element(b.element(g.turned), Element::U16);
    if !right {
        return None;
    }
    proof {
        assert([rows, all]@ =~= seq![rows, all] && [heads]@ =~= seq![heads] && [requests, listed]@
            =~= seq![requests, listed]);
        assert([requests]@ =~= seq![requests] && [(requests + 1) as u64]@ =~= seq![
            (requests + 1) as u64,
        ]);
        assert(bytes_laid((width, codes, group)).right());
        assert(b.type_of(g.given).shape == seq![rows, (heads * width) as u64]);
        assert(b.type_of(g.turned).shape[0] == b.type_of(g.coded).shape[0]);
    }
    Some(Sizes { rows, heads, width, codes, group, window, requests, listed, page, lines })
}

/// The tables of the groups, if the module has them for this many rows.
fn seats_of(b: &ModuleBuilder, rows: u64, (t, many): (SeatLists, u64)) -> (r: Option<SeatsNote>)
    ensures
        r matches Some(s) ==> t.there(*b, rows) == b.wf() && s == (SeatsNote {
            many,
            groups: b.type_of(t.group_start).shape[0],
            singles: b.type_of(t.alone).shape[0],
            start: t.group_start,
            single: t.alone,
            seat: t.seat,
        }) && b.has(t.group_start) && b.has(t.alone) && b.has(t.seat) && b.type_of(t.group_start)
            == line_of_i32(s.groups) && b.type_of(t.alone) == line_of_i32(s.singles) && b.type_of(
            t.seat,
        ) == line_of_i32(rows),
{
    if !b.knows(t.group_start) || !b.knows(t.alone) {
        return None;
    }
    let (start, lone) = (slice_to_vec(b.shape(t.group_start)), slice_to_vec(b.shape(t.alone)));
    if start.len() != 1 || lone.len() != 1 {
        return None;
    }
    let (groups, singles) = (start[0], lone[0]);
    if !is_typed(b, t.group_start, Element::I32, &[groups]) || !is_typed(
        b,
        t.alone,
        Element::I32,
        &[singles],
    ) || !is_typed(b, t.seat, Element::I32, &[rows]) {
        return None;
    }
    proof {
        assert([groups]@ =~= seq![groups] && [singles]@ =~= seq![singles] && [rows]@ =~= seq![
            rows,
        ]);
    }
    Some(SeatsNote { many, groups, singles, start: t.group_start, single: t.alone, seat: t.seat })
}

/// The first `n` of an array along its first dimension, or the array itself where it has no more.
fn first_of(b: &mut ModuleBuilder, x: Val, n: u64) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> final(b).has(v)),
{
    broadcast use {ModuleBuilder::lemma_keeps, ModuleBuilder::lemma_keeps_itself};

    let shape = slice_to_vec(b.shape(x));
    if !b.knows(x) || shape.is_empty() {
        return refuse("a table that the module has not");
    }
    if shape[0] == n {
        return Ok(x);
    }
    b.slice(x, 0, 0, n)
}

/// **What the note says is what the text's proof told**, of the same values.
proof fn lemma_as_told(
    n: WindowNote,
    (z, g): (Sizes, Given),
    (b, asked): (ModuleBuilder, BlockQuestion),
    many: Option<(SeatLists, u64)>,
)
    requires
        b.wf() && asked.kept == (KeptForm::Coded {
            coded: g.coded,
            position: z.width,
            codes: z.codes,
            group: z.group,
            turned: g.turned,
        }) && asked.window == z.window && asked.page == z.page && asked.sink == g.sink,
        b.type_of(asked.query).shape == seq![z.rows, z.heads, z.width] && 0 < z.page,
        b.type_of(g.of.lists).shape == seq![z.requests, z.listed],
        z.lines == b.type_of(g.coded).shape[0] * z.page,
        n.rows == z.rows && n.heads == z.heads && n.width == z.width && n.codes == z.codes
            && n.group == z.group && n.window == z.window && n.requests == z.requests && n.listed
            == z.listed && n.page == z.page && n.lines == z.lines,
        n.query == asked.query && n.sink == g.sink && n.coded == g.coded && n.turned == g.turned,
        n.starts == g.of.starts && n.lens == g.of.lens && n.lists == g.of.lists,
        match (n.seats, many) {
            (None, None) => true,
            (Some(s), Some((t, k))) => s.many == k && s.groups == b.type_of(t.group_start).shape[0]
                && s.singles == b.type_of(t.alone).shape[0] && s.start == t.group_start && s.single
                == t.alone && s.seat == t.seat,
            _ => false,
        },
    ensures
        n.told(b.values()) == asked.told(
            b,
            g.of,
            match many {
                Some((t, k)) => Some((t.sizes(b, (z.rows, k)), t.of(b))),
                None => None,
            },
        ),
{
    let (x, y) = (
        n.told(b.values()),
        asked.told(
            b,
            g.of,
            match many {
                Some((t, k)) => Some((t.sizes(b, (z.rows, k)), t.of(b))),
                None => None,
            },
        ),
    );
    assert forall|w: RunStart, c: int| #[trigger] (x.calls)(w, c) == (y.calls)(w, c) by {
        assert((x.calls)(w, c).xs =~= (y.calls)(w, c).xs);
    }
    assert(x.calls =~= y.calls);
    assert(x.kept == y.kept);
    assert(x.seats == y.seats);
}

/// What a step has of entries: pages of a request's list, pages of the pools, and which of them
/// each row reads.
#[derive(Clone, Copy)]
struct FarSizes {
    listed: u64,
    pages: u64,
    read: EntriesRead,
}

/// Which entries are read, in the note's words.
spec fn read_as_said(which: Which) -> EntriesRead {
    match which {
        Which::Closed(v) => EntriesRead::All(v),
        Which::Taken { words, most } => EntriesRead::Taken { words, most },
    }
}

/// What a row reads the entries by has the type of it: a number a row, or for each of its pages a
/// word of truths.
spec fn is_read_by(
    b: ModuleBuilder,
    read: EntriesRead,
    (rows, listed, page): (u64, u64, u64),
) -> bool {
    match read {
        EntriesRead::All(v) => b.has(v) && b.type_of(v) == line_of_i32(rows),
        EntriesRead::Taken { words, .. } => b.has(words) && page == 32 && b.type_of(words) == (Ty {
            element: Element::U32,
            shape: seq![rows, listed],
        }),
    }
}

/// It, if the module has it so.
fn read_of(b: &ModuleBuilder, which: Which, (rows, listed, page): (u64, u64, u64)) -> (r: Option<
    EntriesRead,
>)
    ensures
        r matches Some(v) ==> v == read_as_said(which) && is_read_by(*b, v, (rows, listed, page)),
{
    proof {
        assert([rows]@ =~= seq![rows] && [rows, listed]@ =~= seq![rows, listed]);
    }
    match which {
        Which::Closed(v) => if is_typed(b, v, Element::I32, &[rows]) {
            Some(EntriesRead::All(v))
        } else {
            None
        },
        Which::Taken { words, most } => if page == 32 && is_typed(
            b,
            words,
            Element::U32,
            &[rows, listed],
        ) {
            Some(EntriesRead::Taken { words, most })
        } else {
            None
        },
    }
}

/// The entries' sizes, if the module has them in the form of the window's kept rows, and what the
/// rows read them by.
fn far_sizes(b: &ModuleBuilder, far: Far, z: Sizes) -> (r: Option<FarSizes>)
    ensures
        r matches Some(s) ==> {
            let of = far.entries;
            &&& s.read == read_as_said(far.which) && s.listed == far.listed(*b) && s.pages
                == far.pages(*b)
            &&& b.wf() ==> far.there(*b, (z.rows, z.requests, z.width))
            &&& of.codes == z.codes && of.group == z.group && of.wide == z.width && 0 < of.page
            &&& b.has(of.coded) && b.type_of(of.coded).element is U8 && b.has(of.turned)
                && b.type_of(of.turned).element is U16
            &&& b.type_of(of.coded).shape[0] == s.pages && b.type_of(of.turned).shape[0] == s.pages
            &&& b.has(far.lists) && b.type_of(far.lists) == (Ty {
                element: Element::I32,
                shape: seq![z.requests, s.listed],
            })
            &&& is_read_by(*b, s.read, (z.rows, s.listed, of.page))
        },
{
    let of = far.entries;
    if of.codes != z.codes || of.group != z.group || of.wide != z.width || of.page == 0 || !b.knows(
        of.coded,
    ) || !b.knows(of.turned) || !b.knows(far.lists) {
        return None;
    }
    let (coded, turned) = (slice_to_vec(b.shape(of.coded)), slice_to_vec(b.shape(of.turned)));
    let lists = slice_to_vec(b.shape(far.lists));
    if coded.is_empty() || turned.is_empty() || lists.len() != 2 || coded[0] != turned[0]
        || !same_element(b.element(of.coded), Element::U8) || !same_element(
        b.element(of.turned),
        Element::U16,
    ) {
        return None;
    }
    let listed = lists[1];
    if !is_typed(b, far.lists, Element::I32, &[z.requests, listed]) {
        return None;
    }
    let read = read_of(b, far.which, (z.rows, listed, of.page))?;
    proof {
        assert([z.requests, listed]@ =~= seq![z.requests, listed]);
    }
    Some(FarSizes { listed, pages: coded[0], read })
}

/// The words without those of entries: of an attention over the window alone they are the same.
fn words_near(words: &[u64]) -> (r: Option<Vec<u64>>)
    ensures
        r matches Some(v) ==> words@.len() == 8 && v@ == seq![
            words@[0],
            words@[1],
            words@[2],
            words@[3],
            words@[4],
            0u64,
            0u64,
            words@[7],
        ],
{
    if words.len() != 8 {
        return None;
    }
    let v = vec![words[0], words[1], words[2], words[3], words[4], 0, 0, words[7]];
    proof {
        assert(v@ =~= seq![
            words@[0],
            words@[1],
            words@[2],
            words@[3],
            words@[4],
            0u64,
            0u64,
            words@[7],
        ]);
    }
    Some(v)
}

/// Whether the operator's words say so of the entries: a block's length, and a word of truths for
/// each page that a request lists, or none where a row reads all.
fn words_fit(words: &[u64], s: FarSizes) -> (r: bool)
    requires
        words@.len() == 8,
    ensures
        r ==> 1 <= words@[5] && match s.read {
            EntriesRead::All(_) => words@[6] == 0,
            EntriesRead::Taken { .. } => 1 <= words@[6] && words@[6] == s.listed,
        },
{
    words[5] != 0 && match s.read {
        EntriesRead::All(_) => words[6] == 0,
        EntriesRead::Taken { .. } => words[6] != 0 && words[6] == s.listed,
    }
}

/// `coral/attend-blocks` and `coral/attend-taken-blocks` for the rows of `given`,
/// `[rows, heads * width]`, by the step's tables `of`, without entries, with all that are closed,
/// or with those that a choice has taken: each row for itself, or in groups by the host's tables.
///
/// The queries get their shape by heads here where there are no entries, and the query of `asked`
/// is not looked at. With entries that shape stands in front of the entries' own calls in the text,
/// so it is the query of `asked`; that it is a shape of `given` is read from the module's steps by
/// the check of it.
///
/// **The order of the calls is the text's, which is settled**: the queries by heads, the cut of the
/// lists to the tables' requests, [`stand`], the cut of the seats to the step's rows, and then the
/// attention. So the lists and the seats are given whole.
///
/// # Errors
/// Words, arrays or tables of other sizes than they have together.
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
pub(crate) fn attended(
    b: &mut ModuleBuilder,
    (words, given): (&[u64], Val),
    of: Requests,
    asked: BlockQuestion,
    seats: Option<(SeatLists, u64)>,
) -> (r: Result<Val, EmitError>)
    ensures
        final(b).grows(*old(b)),
        r matches Ok(v) ==> final(b).has(v),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    let ghost was = *b;
    let KeptForm::Coded { coded, position, codes, group, turned } = asked.kept else {
        return refuse("no kept rows in codes");
    };
    let Some(near) = words_near(words) else {
        return refuse("words of another number");
    };
    let none = words[5] == 0 && words[6] == 0;
    if asked.far.is_none() != none {
        return refuse("entries that the words do not say, or the other way round");
    }
    let (own, lens) = (slice_to_vec(b.shape(given)), slice_to_vec(b.shape(of.lens)));
    if words.len() != 8 || own.len() != 2 || lens.len() != 1 {
        return refuse("words of another number, or no row of queries for each row");
    }
    let (rows, heads, width) = (own[0], words[0], words[1]);
    let query = if none {
        b.reshape(given, &[rows, heads, width])?
    } else if is_typed(b, asked.query, Element::Bf16, &[rows, heads, width]) {
        asked.query
    } else {
        return refuse("queries beside entries that are not laid by heads");
    };
    let lists = first_of(b, of.lists, lens[0])?;
    let of = Requests { lists, ..of };
    let g = Given { given, sink: asked.sink, coded, turned, of };
    let Some(z) = sizes_of(b, near.as_slice(), g, (position, codes, group, asked.page)) else {
        return refuse("words, arrays or tables of other sizes");
    };
    if asked.window != z.window || rows != z.rows {
        return refuse("a window of another size than the words say");
    }
    let all = stand(b, of, z.rows)?;
    let seats = match seats {
        Some((t, many)) => {
            let seat = first_of(b, t.seat, z.rows)?;
            Some((SeatLists { seat, ..t }, many))
        },
        None => None,
    };
    let noted = match seats {
        Some(t) => match seats_of(b, z.rows, t) {
            Some(s) => Some(s),
            None => return refuse("no tables of the groups"),
        },
        None => None,
    };
    let asked = BlockQuestion { query, ..asked };
    let far = match asked.far {
        Some(far) => match far_sizes(b, far, z) {
            Some(s) => {
                if !words_fit(words, s) {
                    return refuse("entries that are read by other truths than the words say");
                }
                Some((far, s))
            },
            None => return refuse("entries in another form than the kept rows"),
        },
        None => None,
    };
    let ghost ready = *b;
    proof {
        assert([rows, heads, width]@ =~= seq![z.rows, z.heads, z.width]);
        assert(asked.there(ready, of, all));
    }
    let value = match seats {
        None => each_for_itself(b, of, all, asked)?,
        Some(t) => in_groups(b, of, all, t, asked)?,
    };
    let note = WindowNote {
        words: near,
        rows: z.rows,
        heads: z.heads,
        width: z.width,
        codes: z.codes,
        group: z.group,
        window: z.window,
        requests: z.requests,
        listed: z.listed,
        page: z.page,
        lines: z.lines,
        given,
        query,
        sink: asked.sink,
        coded,
        turned,
        starts: of.starts,
        lens: of.lens,
        lists: of.lists,
        seats: noted,
        value,
    };
    proof {
        let (f, now) = (b.values(), *b);
        lemma_as_told(note, (z, g), (ready, asked), seats);
        assert(now.grows(ready) && now.grows(was));
        assert(note.told(f) == note.told(ready.values())) by {
            assert(note.step_lines(true).calls(f) =~= note.step_lines(true).calls(ready.values()));
        }
        now.lemma_typed_as(of.starts);
        now.lemma_typed_as(of.lens);
        now.lemma_typed_as(of.lists);
        assert(note.sized() && note.typed(f));
    }
    let Some((far, s)) = far else {
        proof {
            assert(note.holds(b.values())) by {
                reveal(WindowNote::holds);
            }
            reveal(LoweringNote::holds);
        }
        b.note(LoweringNote::AttendWindow(note));
        return Ok(value);
    };
    let all = EntriesNote {
        near: note,
        words: slice_to_vec(words),
        page: far.entries.page,
        listed: s.listed,
        pages: s.pages,
        coded: far.entries.coded,
        turned: far.entries.turned,
        lists: far.lists,
        read: s.read,
    };
    proof {
        let f = b.values();
        let told = match seats {
            Some((t, k)) => Some((t.sizes(ready, (z.rows, k)), t.of(ready))),
            None => None,
        };
        assert forall|closed: HloMeaning| #[trigger] all.gives(f, closed) by {
            if all.may_close(f, closed) {
                let says = HostWords { seats: told, closed };
                let a = all.told(f, closed);
                assert(asked.asks(ready, of, says) == StepAsks::Entries(a)) by {
                    assert(a.near == asked.told(ready, of, told));
                    assert(a.entries == far.asked(ready, a.near, closed).entries);
                    assert(a.far == far.asked(ready, a.near, closed).far);
                    assert(a.taken == far.asked(ready, a.near, closed).taken);
                }
                lemma_gives_entries(a, b.m(value));
            }
            reveal(EntriesNote::gives);
        }
        assert(all.holds(f)) by {
            reveal(EntriesNote::holds);
        }
        reveal(LoweringNote::holds);
    }
    b.note(LoweringNote::AttendEntries(all));
    Ok(value)
}

} // verus!
