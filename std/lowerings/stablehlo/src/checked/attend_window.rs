//! **Whether a node is the attention over the last kept rows** that its note says
//! ([`super::window_note`]): the contract's `coral/attend-blocks` without entries, of the query and
//! the sinks that the contract names, and of three lists, each a request's last rows from before
//! the step and the step's own behind them ([`super::kept_lines`]): codes, scales and turned
//! numbers. Why the node then owes nothing more is in `crate::proofs::window_owed`.
//!
//! **The unit has to tie a request's rows.** What the text computes of a row rests on all rows of
//! the row's request in the step, for the rows of a group read one array. The unit's promise says
//! of such rows that they are numbers only where the contract itself ties them, by an operand that
//! goes on from row to row. So a text in groups is refused in a unit whose rows are not tied.
use super::asked::No;
#[cfg(verus_keep_ghost)]
use super::attended::is_array;
use super::attended::step::TablesSeen;
use super::attended::find_array;
use super::first_rows::find_first_rows;
use super::bytes_brought::check_bytes_brought;
#[cfg(verus_keep_ghost)]
use super::blocks::{has_types, lemma_has_types};
#[cfg(verus_keep_ghost)]
use super::held::{
    gives_on, head_right, lemma_operand_kept, lemma_unit, node_right, operand_right, read_so,
    HeldAgainst,
};
use super::held::{NodesAsked, PortAsked};
use super::kept_lines::{check_kept_lines, KeptAs, LinesGiven, StepLines, OTHER_ROWS};
#[cfg(verus_keep_ghost)]
use super::kept_lines::{
    is_node_before, lemma_shown_of, lemma_told_of, lines_as, lines_shown, numbers_told,
    operand_shown, step_told, store_brings,
};
use super::nodes::{check_head, check_operand};
#[cfg(verus_keep_ghost)]
use super::noted::*;
#[cfg(verus_keep_ghost)]
use super::note::ModuleValues;
use super::note::LoweringNote;
use super::read_lines::check_brings;
#[cfg(verus_keep_ghost)]
use super::read_lines::lemma_bits_bring;
use super::seats::{asks_seats, front_of, SeatsSeen};
#[cfg(verus_keep_ghost)]
use super::seats::{lemma_seats_right, seats_lie, seats_stand};
use super::window_note::{SeatsNote, WindowNote};
use crate::emit::OperatorInput;
use crate::ir::{is_float, Element};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    means, num::*, ops::*, requests::rows_with, unit::launched, wire::*, HloMeaning, RunStart,
};
use crate::proofs::operators::ProvedOperator;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attended::lemma_one_request, attention::PagedCall, block_lines::*, block_node::*,
    block_rounds::at3, block_told::*, compose::*, last_rows::*, operators::*, rows::*,
    window_owed::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::ShapedOp;
#[cfg(verus_keep_ghost)]
use coral_op_sparse_attention::attend::AttendBlocks;
use coral_plan_schema::data::OperandWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What a row reads
/// Row `i` is of request `q` by tables that are right.
pub(crate) open spec fn is_of(call: PagedCall, i: int, q: int) -> bool {
    call.is_row_of(i, q) && exists|live: int| #[trigger] call.tables_right(live)
}

/// The request of row `i` by tables that are right.
pub(crate) open spec fn request_by(call: PagedCall, i: int) -> int {
    choose|q: int| is_of(call, i, q)
}

/// **What each row of the step reads of a pool**, by the step's tables: of its request's last
/// positions so many numbers each. Nothing is said where the tables are not right.
pub(crate) open spec fn read_of(
    n: StepLines,
    b: ModuleValues,
    run: (int, int),
    by: KeptAs,
) -> ListMeaning {
    |w: RunStart, c: int, i: int|
        {
            let call = (n.calls(b))(w, c);
            let q = request_by(call, i);
            lines_as(
                w,
                last_rows_of(call, ((b.m)(n.array)(w), n.wide as int), (i, q), n.places as int),
                run,
                (b.ty(n.array).element, by),
            )
        }
}

/// It is such a read, for a row is of one request alone.
proof fn lemma_read_of(n: StepLines, b: ModuleValues, run: (int, int), by: KeptAs)
    ensures
        n.is_read(b, read_of(n, b, run, by), run, by),
{
    assert forall|w: RunStart, c: int, i: int, q: int, live: int|
        #![trigger (n.calls(b))(w, c).tables_right(live), (n.calls(b))(w, c).is_row_of(i, q)]
        (n.calls(b))(w, c).tables_right(live) && (n.calls(b))(w, c).is_row_of(i, q) implies read_of(
        n,
        b,
        run,
        by,
    )(w, c, i) == lines_as(
        w,
        last_rows_of(
            (n.calls(b))(w, c),
            ((b.m)(n.array)(w), n.wide as int),
            (i, q),
            n.places as int,
        ),
        run,
        (b.ty(n.array).element, by),
    ) by {
        let call = (n.calls(b))(w, c);
        assert(is_of(call, i, q));
        let p = request_by(call, i);
        assert(call.rows_by_request(live)) by {
            reveal(PagedCall::tables_right);
        }
        lemma_one_request(call, live, i, p, q);
    }
    reveal(StepLines::is_read);
}

/// Two calls with the same tables say the same of them, whatever the pool is.
proof fn lemma_same_tables(x: PagedCall, y: PagedCall, live: int)
    requires
        x.xs.len() == 5 && y.xs.len() == 5 && x.chip == y.chip,
        x.xs[2] == y.xs[2] && x.xs[3] == y.xs[3] && x.xs[4] == y.xs[4],
        x.z.requests == y.z.requests && x.z.listed == y.z.listed && x.z.page == y.z.page,
        x.z.pages == y.z.pages && x.z.rows == y.z.rows && x.tables_right(live),
    ensures
        y.tables_right(live),
{
    reveal(PagedCall::tables_right);
    assert(y.tables_known()) by {
        reveal(PagedCall::tables_known);
        assert forall|table: int, i: HloIndex|
            2 <= table < 5 && inside(y.xs[table].ty.shape, i) implies (#[trigger] (y.xs[table].at)(
            y.chip,
            i,
        )) is Int by {
            assert(x.xs[table] == y.xs[table]);
            assert((x.xs[table].at)(x.chip, i) is Int);
        }
    }
    assert(forall|r: int| #[trigger] y.start(r) == x.start(r));
    assert(forall|r: int| #[trigger] y.len(r) == x.len(r));
    assert(forall|r: int, p: int| #[trigger] y.listed(r, p) == x.listed(r, p));
    assert(y.rows_by_request(live)) by {
        reveal(PagedCall::rows_by_request);
        assert(forall|r: int| x.start(r) == #[trigger] y.start(r));
    }
    assert(y.lengths_right()) by {
        reveal(PagedCall::lengths_right);
        assert(forall|r: int| x.len(r) == #[trigger] y.len(r));
    }
    assert(y.pages_right()) by {
        reveal(PagedCall::pages_right);
        assert(forall|r: int, p: int| x.listed(r, p) == #[trigger] y.listed(r, p));
    }
}

// ---------------------------------------------------------------- What was found
/// What the check has found, for the proof: the three lists, and the type that each is known as.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct WindowFound {
    /// Of the codes, of the scales and of the turned numbers.
    pub of: (Element, Element, Element),
    /// The step's tables in memory.
    pub t: TablesSeen,
    /// The groups, if there are some.
    pub seats: Option<SeatsSeen>,
}

/// The runs of a kept row: where each begins in its line, and how many numbers it has.
pub(crate) open spec fn run_at(n: WindowNote, k: int) -> (bool, (int, int), KeptAs) {
    if k == 0 {
        (true, (0, n.codes as int), KeptAs::Bits(Element::F8E4M3Fn))
    } else if k == 1 {
        (true, (n.codes as int, n.codes as int / n.group as int), KeptAs::Power)
    } else {
        (false, (0, n.width - n.codes), KeptAs::Bits(Element::Bf16))
    }
}

/// Such a list.
pub(crate) open spec fn list_at(n: WindowNote, f: ModuleValues, k: int) -> ListMeaning {
    let (coded, run, by) = run_at(n, k);
    read_of(n.step_lines(coded), f, run, by)
}

/// What the node's proof speaks of.
pub(crate) open spec fn node_at(
    n: WindowNote,
    f: ModuleValues,
    g: WindowFound,
    chip: int,
) -> WindowNode {
    WindowNode {
        a: n.told(f),
        words: attr_words(n.words@),
        chip,
        rows: n.rows,
        arrays: ((f.m)(n.coded), (f.m)(n.turned)),
        sizes: (n.width, n.codes, n.group),
        query: (f.m)(n.given),
        lists: ((g.of.0, list_at(n, f, 0)), (g.of.1, list_at(n, f, 1)), (g.of.2, list_at(n, f, 2))),
    }
}

/// List `k` is operand `k + 2` of node `b`, and it is known for the rows that are tied.
pub(crate) open spec fn is_listed(
    (h, f): (HeldAgainst, ModuleValues),
    n: WindowNote,
    (b, chip, k): (int, int, int),
    of: Element,
) -> bool {
    let (coded, run, by) = run_at(n, k);
    float_format(of) && lines_shown((h, f), (b, k + 2, chip), n.step_lines(coded), (run, by), of)
}

/// The groups of the text are those that the contract asks of.
pub(crate) open spec fn is_seated(
    x: NodesAsked<'_>,
    n: WindowNote,
    g: WindowFound,
    chip: int,
) -> bool {
    match (n.seated(x.f.values()), g.seats) {
        (Some(own), Some(s)) => {
            &&& forall|u: Lowered| #[trigger] x.held().is_unit(u) ==> seats_lie(u, s, own, chip)
            &&& forall|m: Mem, args: Args| #[trigger]
                ints_hold(read_asserts(x.asked.facts@), m, args) && g.t.has_numbers(args) && 0
                    <= g.t.live(args) ==> seats_stand(g.t, s, m, args)
        },
        (None, None) => true,
        _ => false,
    }
}

// ---------------------------------------------------------------- Of values alone
/// The note's words and types are what the node's proof asks.
pub(crate) proof fn lemma_note_fits(n: WindowNote, x: NodesAsked<'_>, g: WindowFound, chip: int)
    requires
        x.right() && n.is_laid(x.f.values()),
    ensures
        ({
            let (f, at) = (x.f.values(), node_at(n, x.f.values(), g, chip));
            &&& at.fits()
            &&& typed_as(
                (f.m)(n.value),
                Ty { element: at.a.query_type(), shape: seq![n.rows, at.whole() as u64] },
            )
        }),
{
    let (f, at) = (x.f.values(), node_at(n, x.f.values(), g, chip));
    let (a, words) = (at.a, attr_words(n.words@));
    reveal(WindowNote::is_laid);
    lemma_has_types(x.steps);
    assert(typed_as((f.m)(n.value), f.ty(n.value)) && typed_as((f.m)(n.given), f.ty(n.given))
        && typed_as((f.m)(n.sink), f.ty(n.sink)) && typed_as((f.m)(n.query), f.ty(n.query))) by {
        reveal(has_types);
        reveal(typed_as);
    }
    assert(a.query_type() == f.ty(n.value).element) by {
        reveal(typed_as);
    }
    assert forall|i: int| 0 <= i < words.len() implies words[i] == n.words@[i] as nat by {}
    vstd::arithmetic::mul::lemma_mul_nonnegative(n.heads as int, n.width as int);
    assert(words_of_window(a, words));
    assert forall|w: RunStart, c: int, t: int, h: int, e: int|
        w.exact && 0 <= t < n.rows && 0 <= h < a.heads && 0 <= e < a.width implies #[trigger] at3(
        (a.query)(w),
        c,
        t,
        h,
        e,
    ) == cell((f.m)(n.given)(w), c, t, h * a.width + e) by {
        assert((f.m)(n.given)(w).ty.shape == seq![n.rows, (n.heads * n.width) as u64]) by {
            reveal(typed_as);
        }
        lemma_row_by_heads(
            ((f.m)(n.given), f.ty(n.query)),
            (n.rows, n.heads, n.width),
            (w, c),
            (t, h, e),
        );
    }
    reveal(WindowNode::fits);
}

/// Number `e` of head `h` of a row stands `h * width + e` in it.
proof fn lemma_row_by_heads(
    (given, to): (HloMeaning, Ty),
    (rows, heads, width): (u64, u64, u64),
    (w, c): (RunStart, int),
    (t, h, e): (int, int, int),
)
    requires
        given(w).ty.shape == seq![rows, (heads * width) as u64] && heads * width <= u64::MAX,
        to.shape == seq![rows, heads, width],
        0 <= t < rows && 0 <= h < heads && 0 <= e < width && w.exact,
    ensures
        at3(means::reshape(given, to)(w), c, t, h, e) == cell(given(w), c, t, h * width + e),
{
    let all = (heads * width) as u64;
    let (i, k) = (seq![t, h, e], h * width + e);
    lemma_line_inside(h, e, heads as int, width as int);
    reveal_with_fuel(flat, 4);
    reveal_with_fuel(unflat, 4);
    assert(seq![rows, heads, width].drop_last() =~= seq![rows, heads]);
    assert(seq![rows, heads].drop_last() =~= seq![rows]);
    assert(seq![rows].drop_last() =~= Seq::<u64>::empty());
    assert(i.drop_last() =~= seq![t, h] && seq![t, h].drop_last() =~= seq![t] && seq![t].drop_last()
        =~= Seq::<int>::empty());
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(width as int, t * heads, h);
    vstd::arithmetic::mul::lemma_mul_is_associative(t, heads as int, width as int);
    assert(flat(to.shape, i) == t * all + k);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(t * all + k, all as int, t, k);
    vstd::arithmetic::div_mod::lemma_small_mod(t as nat, rows as nat);
    assert(seq![rows, all].drop_last() =~= seq![rows]);
    assert(unflat(seq![rows, all], t * all + k) =~= seq![t, k]);
}

/// The three lists are a row's last codes, scales and turned numbers.
pub(crate) proof fn lemma_lists_read(n: WindowNote, x: NodesAsked<'_>, g: WindowFound, chip: int)
    requires
        x.right() && n.is_laid(x.f.values()),
    ensures
        node_at(n, x.f.values(), g, chip).lists_read(),
{
    let (f, at) = (x.f.values(), node_at(n, x.f.values(), g, chip));
    let (one, two) = (n.step_lines(true), n.step_lines(false));
    assert(n.sized() && n.typed(f)) by {
        reveal(WindowNote::is_laid);
    }
    let (a, b, c) = (run_at(n, 0), run_at(n, 1), run_at(n, 2));
    lemma_read_of(one, f, a.1, a.2);
    lemma_read_of(one, f, b.1, b.2);
    lemma_read_of(two, f, c.1, c.2);
    assert forall|w: RunStart, t: int, q: int, live: int|
        #![trigger (at.a.calls)(w, chip).tables_right(live), (at.a.calls)(w, chip).is_row_of(t, q)]
        (at.a.calls)(w, chip).tables_right(live) && (at.a.calls)(w, chip).is_row_of(t, q) implies ({
        let (width, codes, group) = at.sizes;
        &&& (at.lists.0.1)(w, chip, t) == at.run(
            (w, t, q),
            (at.arrays.0, width as int),
            a.1,
            (Element::U8, a.2),
        )
        &&& (at.lists.1.1)(w, chip, t) == at.run(
            (w, t, q),
            (at.arrays.0, width as int),
            b.1,
            (Element::U8, b.2),
        )
        &&& (at.lists.2.1)(w, chip, t) == at.run(
            (w, t, q),
            (at.arrays.1, width - codes),
            c.1,
            (Element::U16, c.2),
        )
    }) by {
        let (mine, other) = ((one.calls(f))(w, chip), (two.calls(f))(w, chip));
        assert((at.a.calls)(w, chip) == mine);
        lemma_same_tables(mine, other, live);
        assert(other.is_row_of(t, q));
        let wide = (n.width - n.codes) as u64;
        assert(last_rows_of(other, ((f.m)(n.turned)(w), wide as int), (t, q), n.window as int)
            =~= last_rows_of(mine, ((f.m)(n.turned)(w), wide as int), (t, q), n.window as int)) by {
            let (p, r) = (
                last_rows_of(other, ((f.m)(n.turned)(w), wide as int), (t, q), n.window as int),
                last_rows_of(mine, ((f.m)(n.turned)(w), wide as int), (t, q), n.window as int),
            );
            assert(p.len() == r.len());
            assert forall|m: int| 0 <= m < p.len() implies p[m] == r[m] by {
                assert(p[m] =~= r[m]);
            }
        }
        reveal(StepLines::is_read);
    }
    reveal(WindowNode::lists_read);
}

// ---------------------------------------------------------------- In one unit
/// The launches' tables, ties and groups.
proof fn lemma_launches(x: NodesAsked<'_>, u: Lowered, n: WindowNote, g: WindowFound, chip: int)
    requires
        x.right() && x.held().is_unit(u),
        step_told((x.held(), x.f.values()), (n.step_lines(true), g.t), chip),
        is_seated(x, n, g, chip) && 1 < n.window,
    ensures
        launches_right(u, node_at(n, x.f.values(), g, chip)),
{
    let (f, h) = (x.f.values(), x.held());
    let at = node_at(n, f, g, chip);
    let call_of = n.step_lines(true).calls(f);
    assert forall|r: ProgramLaunch| #[trigger] u.happened(r) implies ({
        let live = item_count(r.m0, r.args, u.k);
        let call = (at.a.calls)(u.start(r), chip);
        &&& at.a.tables_hold((u.start(r), chip), live) && call.tables_right(live)
        &&& forall|i: int, k: int, q: int|
            #![trigger call.is_row_of(i, q), call.is_row_of(k, q)]
            call.is_row_of(i, q) && call.is_row_of(k, q) ==> rows_with(u.k, u.unit(r), i, k)
    }) by {
        let (call, live) = (call_of(u.start(r), chip), item_count(r.m0, r.args, u.k));
        lemma_told_of((h, f), (n.step_lines(true), g.t), chip, (u, r));
        assert(call.tables_right(live) && g.t.live(r.args) == live);
        if let Some((z, tables)) = n.seated(f) {
            let s = g.seats->0;
            assert(ints_hold(read_asserts(x.asked.facts@), r.m0, r.args)) by {
                lemma_facts_hold(x, u, r);
            }
            assert(0 <= live <= n.rows) by {
                reveal(PagedCall::tables_right);
                reveal(PagedCall::rows_by_request);
            }
            lemma_seats_right(u, (g.t, s), (z, tables), (r, chip), call);
        }
    }
    reveal(launches_right);
}

/// The contract's facts hold in a launch.
proof fn lemma_facts_hold(x: NodesAsked<'_>, u: Lowered, r: ProgramLaunch)
    requires
        x.right() && x.held().is_unit(u) && u.happened(r),
    ensures
        ints_hold(read_asserts(x.asked.facts@), r.m0, r.args),
{
    x.asked.lemma_reads();
    lemma_unit(x.held(), u);
    reveal(Lowered::happened);
    reveal(launched);
}

/// The lists of a tied row are numbers.
proof fn lemma_lists_known(
    x: NodesAsked<'_>,
    u: Lowered,
    (n, g): (WindowNote, WindowFound),
    (b, chip): (int, int),
)
    requires
        x.held().is_unit(u),
        is_listed((x.held(), x.f.values()), n, (b, chip, 0), g.of.0),
        is_listed((x.held(), x.f.values()), n, (b, chip, 1), g.of.1),
        is_listed((x.held(), x.f.values()), n, (b, chip, 2), g.of.2),
    ensures
        lists_known(u, b, node_at(n, x.f.values(), g, chip)),
        u.operand_is(b, 2, OperandMeaning::List(g.of.0, list_at(n, x.f.values(), 0))),
        u.operand_is(b, 3, OperandMeaning::List(g.of.1, list_at(n, x.f.values(), 1))),
        u.operand_is(b, 4, OperandMeaning::List(g.of.2, list_at(n, x.f.values(), 2))),
{
    let (h, f) = (x.held(), x.f.values());
    let (p, q, r) = (run_at(n, 0), run_at(n, 1), run_at(n, 2));
    lemma_read_of(n.step_lines(true), f, p.1, p.2);
    lemma_read_of(n.step_lines(true), f, q.1, q.2);
    lemma_read_of(n.step_lines(false), f, r.1, r.2);
    lemma_shown_of(
        (h, f),
        (b, 2, chip),
        n.step_lines(true),
        (p.1, p.2),
        (g.of.0, list_at(n, f, 0)),
    );
    lemma_shown_of(
        (h, f),
        (b, 3, chip),
        n.step_lines(true),
        (q.1, q.2),
        (g.of.1, list_at(n, f, 1)),
    );
    lemma_shown_of(
        (h, f),
        (b, 4, chip),
        n.step_lines(false),
        (r.1, r.2),
        (g.of.2, list_at(n, f, 2)),
    );
    assert(numbers_told(h, (b, chip), (g.of.0, list_at(n, f, 0))) && numbers_told(
        h,
        (b, chip),
        (g.of.1, list_at(n, f, 1)),
    ) && numbers_told(h, (b, chip), (g.of.2, list_at(n, f, 2))));
    assert(operand_shown(h, b, 2, OperandMeaning::List(g.of.0, list_at(n, f, 0))) && operand_shown(
        h,
        b,
        3,
        OperandMeaning::List(g.of.1, list_at(n, f, 1)),
    ) && operand_shown(h, b, 4, OperandMeaning::List(g.of.2, list_at(n, f, 2))));
    reveal(operand_shown);
    assert forall|e: ProgramLaunch, i: int|
        u.happened(e) && #[trigger] u.item(e, i) && u.request_known(e, i, b) implies node_at(
        n,
        f,
        g,
        chip,
    ).known(u.start(e), i) by {
        reveal(numbers_told);
    }
    reveal(lists_known);
}

/// **What the check finds of the window's part of node `b`**: its first five operands, the step's
/// tables and the groups.
pub(crate) open spec fn is_near(
    x: NodesAsked<'_>,
    asks: Seq<PortAsked>,
    (n, g): (WindowNote, WindowFound),
    (b, chip): (int, int),
) -> bool {
    let (h, f) = (x.held(), x.f.values());
    &&& operand_right(h, asks, b, 0, OperandMeaning::Rows((f.m)(n.given)))
    &&& operand_right(h, asks, b, 1, OperandMeaning::Flat((f.m)(n.sink)))
    &&& is_listed((h, f), n, (b, chip, 0), g.of.0) && is_listed((h, f), n, (b, chip, 1), g.of.1)
    &&& is_listed((h, f), n, (b, chip, 2), g.of.2)
    &&& step_told((h, f), (n.step_lines(true), g.t), chip) && is_seated(x, n, g, chip) && 1
        < n.window
}

/// So in each unit of these parts whose ports read what is asked the operands are known, and the
/// launches are right.
pub(crate) proof fn lemma_near_unit(
    x: NodesAsked<'_>,
    asks: Seq<PortAsked>,
    (n, g): (WindowNote, WindowFound),
    (b, chip): (int, int),
    u: Lowered,
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && x.held().given(u, asks, b),
        x.who.nodes@[b].chip == chip && x.asked.contract.body@[b].args@.len() >= 5,
        0 <= chip < x.f.it().chips && is_near(x, asks, (n, g), (b, chip)),
    ensures
        ({
            let at = node_at(n, x.f.values(), g, chip);
            &&& x.held().is_unit(u) && u.nodes[b].chip == chip && u.k.body[b] == read_body_node(
                x.asked.contract.body@[b],
            )
            &&& launches_right(u, at) && lists_known(u, b, at) && at.counts_requests()
            &&& forall|a: int| 0 <= a < 5 ==> #[trigger] u.operand_is(b, a, at.operands()[a])
        }),
{
    let (h, f) = (x.held(), x.f.values());
    let at = node_at(n, f, g, chip);
    assert(h.is_unit(u)) by {
        reveal(HeldAgainst::given);
    }
    lemma_unit(h, u);
    assert(u.k.body[b] == read_body_node(h.c.body@[b]) && u.p.chips == x.f.it().chips);
    assert(is_found(u, b, 0, OperandMeaning::Rows((f.m)(n.given))) && is_found(
        u,
        b,
        1,
        OperandMeaning::Flat((f.m)(n.sink)),
    )) by {
        reveal(operand_right);
    }
    lemma_found_one(u, b, 0, OperandMeaning::Rows((f.m)(n.given)));
    lemma_found_one(u, b, 1, OperandMeaning::Flat((f.m)(n.sink)));
    lemma_lists_known(x, u, (n, g), (b, chip));
    lemma_launches(x, u, n, g, chip);
    assert forall|a: int| 0 <= a < 5 implies #[trigger] u.operand_is(b, a, at.operands()[a]) by {
        assert(a == 0 || a == 1 || a == 2 || a == 3 || a == 4);
    }
}

/// **The node owes nothing more**, in each unit of these parts whose ports read what is asked.
proof fn lemma_window_right(
    x: NodesAsked<'_>,
    asks: Seq<PortAsked>,
    (n, g): (WindowNote, WindowFound),
    (b, chip): (int, int),
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && n.holds(x.f.values()),
        x.who.nodes@[b].chip == chip && x.asked.contract.body@[b].args@.len() == 5,
        0 <= chip < x.f.it().chips,
        x.who.nodes@[b].note < x.f.noted().len() && x.f.noted()[x.who.nodes@[b].note as int]
            == LoweringNote::AttendWindow(n),
        x.who.nodes@[b].at == (super::unit::ValueSeen {
            value: n.value,
            bits_of: None,
            of: super::unit::SeenAs::Itself,
        }),
        head_right(x.held(), b, ProvedOperator::AttendBlocks, n.words@, n.rows),
        is_near(x, asks, (n, g), (b, chip)),
    ensures
        node_right(x.held(), asks, b),
{
    reveal(ProvedOperator::stands);
    let (h, f, words) = (x.held(), x.f.values(), attr_words(n.words@));
    let at = node_at(n, f, g, chip);
    assert(n.is_laid(f) && attends_window(at.a, (f.m)(n.value))) by {
        reveal(WindowNote::holds);
        reveal(WindowNote::is_laid);
    }
    lemma_note_fits(n, x, g, chip);
    lemma_lists_read(n, x, g, chip);
    assert forall|u: Lowered| #[trigger] h.given(u, asks, b) implies u.node_owed(b) && gives_on(
        h,
        u,
        b,
    ) by {
        lemma_near_unit(x, asks, (n, g), (b, chip), u);
        lemma_unit(h, u);
        assert(u.nodes[b].m == (f.m)(n.value));
        assert(has_its_rows(u, b, n.rows as int, f.ty(n.value)) && stands_for::<
            ShapedOp<AttendBlocks>,
        >(u.sem.policy, u.k.body[b].op, words)) by {
            reveal(head_right);
        }
        lemma_is_operator::<ShapedOp<AttendBlocks>>(u.sem, u.k.body[b].op, words);
        lemma_has_shape(u, b, n.rows as int, f.ty(n.value));
        lemma_window_owed(u, b, at);
    }
    reveal(node_right);
}

// ---------------------------------------------------------------- The check
/// The refusal of a text whose rows share an array and whose unit says nothing of their neighbours.
pub(crate) const NOT_TIED: &str = "a text in groups, of a unit whose rows are not tied";

/// The store was given what stands for the node's numbers.
spec fn is_brought(
    x: NodesAsked<'_>,
    b: int,
    (n, k): (StepLines, LinesGiven),
    (many, by): (int, KeptAs),
) -> bool {
    store_brings(
        (x.held(), x.f.values()),
        (b, x.who.nodes@[b].chip as int),
        (k.new, k.node),
        (k.at as int, many),
        (x.f.values().ty(n.array).element, by),
    )
}

/// What a store is given of a run that is the bits of its node's numbers.
fn check_bits_brought(
    x: NodesAsked<'_>,
    Ghost(b): Ghost<int>,
    (rows, k): (u64, &LinesGiven),
    many: u64,
    Ghost(n): Ghost<StepLines>,
) -> (r: Result<(), No>)
    requires
        x.right() && x.f.values().has(k.node) && n.rows == rows && 0 <= b < x.who.nodes@.len(),
        typed_as((x.f.values().m)(k.node), Ty { element: k.of, shape: seq![rows, many] }),
        x.f.values().ty(n.array).element is U16 && is_node_before(x, b, k.node_at as int, k.node),
    ensures
        r is Ok ==> is_brought(x, b, (n, *k), (many as int, KeptAs::Bits(Element::Bf16))),
{
    let of = (Element::Bf16, Element::U16);
    if !matches!(k.of, Element::Bf16) {
        return Err(OTHER_ROWS);
    }
    check_brings(x.steps, (k.new, k.node), k.at, ((rows, many), of))?;
    proof {
        lemma_bits_bring(x, (b, *k), (rows, many), of);
    }
    Ok(())
}

/// The groups of the text, held against the contract's facts about them.
fn check_seats(
    x: NodesAsked<'_>,
    (n, s): (&WindowNote, &SeatsNote),
    (given, chip): (&LinesGiven, u64),
) -> (r: Result<SeatsSeen, No>)
    requires
        x.right() && n.is_laid(x.f.values()) && n.seats == Some(*s),
    ensures
        r matches Ok(own) ==> is_seated(
            x,
            *n,
            WindowFound { of: arbitrary(), t: given.tables, seats: Some(own) },
            chip as int,
        ),
{
    proof {
        reveal(WindowNote::is_laid);
    }
    let (_, start) = find_array(x, s.start, chip)?;
    let (_, single) = find_array(x, s.single, chip)?;
    let seat = find_first_rows(x, s.seat, chip)?;
    let found = SeatsSeen {
        start,
        single,
        seat,
        front: seat,
        groups: s.groups,
        singles: s.singles,
        many: s.many,
        rows: n.rows,
    };
    let Some(front) = front_of(x.asked.facts, &given.tables, &found) else {
        return Err("a group that may be of two requests");
    };
    let own = SeatsSeen { front, ..found };
    asks_seats(x.asked.facts, &given.tables, &own)?;
    Ok(own)
}

/// Whether operand `a` goes on from row to row of the step.
fn goes_on(x: NodesAsked<'_>, b: usize, a: usize) -> bool
    requires
        b < x.asked.contract.body@.len() && a < x.asked.contract.body@[b as int].args@.len(),
{
    matches!(x.asked.contract.body[b].args[a], OperandWire::Extended { .. })
}

/// What is known of operand `a` once the store is known to be given what stands for its node's
/// numbers.
proof fn lemma_listed(
    x: NodesAsked<'_>,
    (n, k): (WindowNote, LinesGiven),
    (b, chip, which): (int, int, int),
)
    requires
        ({
            let ((coded, run, by), f) = (run_at(n, which), x.f.values());
            &&& is_brought(x, b, (n.step_lines(coded), k), (run.1, by)) && float_format(k.of)
            &&& chip == x.who.nodes@[b].chip
            &&& is_brought(x, b, (n.step_lines(coded), k), (run.1, by)) ==> lines_shown(
                (x.held(), f),
                (b, which + 2, chip),
                n.step_lines(coded),
                (run, by),
                k.of,
            ) && step_told((x.held(), f), (n.step_lines(coded), k.tables), chip)
        }),
    ensures
        is_listed((x.held(), x.f.values()), n, (b, chip, which), k.of),
        step_told((x.held(), x.f.values()), (n.step_lines(run_at(n, which).0), k.tables), chip),
{
}

/// What was found of the window's part: what each list's store was given, and the groups.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) struct NearFound {
    /// Of the codes, of the scales and of the turned numbers.
    pub given: (LinesGiven, LinesGiven, LinesGiven),
    /// The groups, if there are some.
    pub seats: Option<SeatsSeen>,
}

impl NearFound {
    /// The same for the proof.
    pub(crate) open spec fn found(self) -> WindowFound {
        let (x, y, z) = self.given;
        WindowFound { of: (x.of, y.of, z.of), t: x.tables, seats: self.seats }
    }
}

/// The three lists of each row's last kept rows, and the step's tables that they go by.
fn check_near_lists(x: NodesAsked<'_>, b: usize, n: &WindowNote) -> (r: Result<
    (LinesGiven, LinesGiven, LinesGiven),
    No,
>)
    requires
        x.right() && b < x.who.nodes@.len() && n.is_laid(x.f.values()),
        b < x.asked.contract.body@.len() && x.asked.contract.body@[b as int].args@.len() >= 5,
        x.who.nodes@[b as int].chip < x.f.it().chips,
    ensures
        r matches Ok((p, q, s)) ==> {
            let (h, f, at) = (x.held(), x.f.values(), b as int);
            let chip = x.who.nodes@[at].chip as int;
            &&& is_listed((h, f), *n, (at, chip, 0), p.of) && is_listed(
                (h, f),
                *n,
                (at, chip, 1),
                q.of,
            )
            &&& is_listed((h, f), *n, (at, chip, 2), s.of) && step_told(
                (h, f),
                (n.step_lines(true), p.tables),
                chip,
            )
        },
{
    proof {
        assert(n.sized() && n.typed(x.f.values())) by {
            reveal(WindowNote::is_laid);
        }
    }
    let (coded, turned, ends) = (n.lines_of(true), n.lines_of(false), n.width - n.codes);
    let eighths = KeptAs::Bits(Element::F8E4M3Fn);
    let codes = check_kept_lines(x, (b, 2), &coded, eighths, (0, n.codes))?;
    check_bytes_brought(x, (b, &codes), (n.rows, n.codes), eighths)?;
    let many = n.codes / n.group;
    let scales = check_kept_lines(x, (b, 3), &coded, KeptAs::Power, (n.codes, many))?;
    check_bytes_brought(x, (b, &scales), (n.rows, many), KeptAs::Power)?;
    let halves = KeptAs::Bits(Element::Bf16);
    let rest = check_kept_lines(x, (b, 4), &turned, halves, (0, ends))?;
    check_bits_brought(x, Ghost(b as int), (n.rows, &rest), ends, Ghost(turned))?;
    if !is_float(codes.of) || !is_float(scales.of) || !is_float(rest.of) {
        return Err(OTHER_ROWS);
    }
    proof {
        let (c, at) = (x.who.nodes@[b as int].chip as int, b as int);
        lemma_listed(x, (*n, codes), (at, c, 0));
        lemma_listed(x, (*n, scales), (at, c, 1));
        lemma_listed(x, (*n, rest), (at, c, 2));
    }
    Ok((codes, scales, rest))
}

/// **Whether the first five operands of node `b` are what the note says of the window**: the query,
/// the sinks, and the three lists of each row's last kept rows.
///
/// # Errors
/// What of the node, of the text or of the contract is another, by its name.
pub(crate) fn check_near(
    x: NodesAsked<'_>,
    b: usize,
    n: &WindowNote,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<NearFound, No>)
    requires
        x.right() && b < x.who.nodes@.len() && n.is_laid(x.f.values()),
        b < x.asked.contract.body@.len() && x.asked.contract.body@[b as int].args@.len() >= 5,
        x.who.nodes@[b as int].chip < x.f.it().chips,
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r matches Ok(g) ==> is_near(
            x,
            final(asks)@,
            (*n, g.found()),
            (b as int, x.who.nodes@[b as int].chip as int),
        ),
{
    proof {
        assert(n.sized() && n.typed(x.f.values())) by {
            reveal(WindowNote::is_laid);
        }
    }
    let tied = goes_on(x, b, 2) && goes_on(x, b, 3) && goes_on(x, b, 4);
    if n.seats.is_some() && !tied {
        return Err(NOT_TIED);
    }
    if n.window < 2 {
        return Err("rows that read their own position alone, which ties none to another");
    }
    let chip = x.who.nodes[b].chip;
    check_operand(x, (b, 0), OperatorInput::Rows(n.given), (None, None), asks)?;
    let ghost first = asks@;
    check_operand(x, (b, 1), OperatorInput::Flat(n.sink), (None, None), asks)?;
    proof {
        let given = read_so(x.f.values(), OperatorInput::Rows(n.given), None);
        lemma_operand_kept(x.held(), first, asks@, (b as int, 0), given);
    }
    let (codes, scales, rest) = check_near_lists(x, b, n)?;
    let seats = match &n.seats {
        Some(s) => Some(check_seats(x, (n, s), (&codes, chip))?),
        None => None,
    };
    let found = NearFound { given: (codes, scales, rest), seats };
    proof {
        assert(is_seated(x, *n, found.found(), chip as int));
    }
    Ok(found)
}

/// **Whether node `b` is the attention over the last kept rows that its note says.**
///
/// # Errors
/// What of the node, of the text or of the contract is another, by its name.
pub(crate) fn check_attend_window(
    x: NodesAsked<'_>,
    b: usize,
    note: &LoweringNote,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        x.who.nodes@[b as int].note < x.f.noted().len(),
        *note == x.f.noted()[x.who.nodes@[b as int].note as int],
        note.holds(x.f.values()) && note is AttendWindow,
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    let LoweringNote::AttendWindow(n) = note else {
        return Err("a node whose note is no attention's over kept rows");
    };
    proof {
        assert(n.holds(x.f.values())) by {
            reveal(LoweringNote::holds);
        }
        assert(n.sized() && n.typed(x.f.values())) by {
            reveal(WindowNote::holds);
        }
    }
    check_head(x, b, ProvedOperator::AttendBlocks, n.words.as_slice(), n.rows, n.value)?;
    if x.asked.contract.body[b].args.len() != 5 {
        return Err("an attention over kept rows with other operands than it has");
    }
    proof {
        assert(n.is_laid(x.f.values())) by {
            reveal(WindowNote::holds);
            reveal(WindowNote::is_laid);
        }
    }
    let found = check_near(x, b, n, asks)?;
    proof {
        let chip = x.who.nodes@[b as int].chip as int;
        lemma_window_right(x, asks@, (*n, found.found()), (b as int, chip));
    }
    Ok(())
}

} // verus!
