//! **What a unit that runs a program copies, its event names** (`check_copies_named`): every byte
//! that a copied port reads is one that the event reads, and every byte of the output is one that
//! it may write.
//!
//! A program takes whole arrays, so its event reads all rows of one. The port that a sampling unit
//! copies names the rows that a table picks: its row is a word in memory. The check compares the
//! two as data. The port's cell is the read's cell with the word in the place of the row, two
//! guards of the port hold the word between 0 and a parameter, and the plan lets that parameter
//! grow no larger than the rows that the event reads.
//!
//! A store of keys and values that is a program of its own copies in a second form. Its ports are
//! the first rows of what the event reads, and its outputs are the event's writes as they stand,
//! views of the pool with guards on a table. These two are one view only if the event leaves the
//! table as it was (`outlasts`).
//!
//! The event also reads every word that says which numbers these are (`named_words`).
//!
//! With `plans_fit` this gives `copies_checked`, which the story of a run rests on
//! (`lemma_copies_checked`). That both ends of a copy are of whole numbers is `copied_whole`, a
//! part of `plans_fit`. `plans_move_whole` cannot give it: it says something of operators, and
//! nothing of an output that copies a port.
#[cfg(verus_keep_ghost)]
use crate::copies::*;
#[cfg(verus_keep_ghost)]
use crate::data::*;
use crate::misfit::ProgramMisfit;
use crate::named_words::*;
use crate::outlasts::*;
#[cfg(verus_keep_ghost)]
use crate::one_array::texts_differ;
use crate::plans::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::arrays::format_of;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::exact::*;
use coral_collections::same::same_bytes;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::coverage::lemma_linear_prefix;
use coral_plan_analysis::guard_words::check_dims_below;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::page_bound::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::word_range::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::terms::*;
use coral_plan_schema::program::ProgramWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::lemma_affine_agree;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::prelude::View as _;

verus! {

// ---------------------------------------------------------------- The two views
/// `p - 1`, of parameter `p`: the last of so many rows.
// verus-lint: allow(no-new-open-spec): a term that the check compares field by field
pub open spec fn last_row(p: int) -> Linear {
    Linear {
        constant: -1,
        terms: seq![(1int, Var::Param(ParamId(p as nat)))],
        stride_terms: Seq::empty(),
    }
}

/// Parameter `p`: so many rows.
// verus-lint: allow(no-new-open-spec): a term that the check compares field by field
pub open spec fn row_count(p: int) -> Linear {
    Linear {
        constant: 0,
        terms: seq![(1int, Var::Param(ParamId(p as nat)))],
        stride_terms: Seq::empty(),
    }
}

/// The variable does not read the row, coordinate 0.
// verus-lint: allow(no-new-open-spec): a term that the check compares field by field
pub open spec fn no_row(v: Var) -> bool {
    match v {
        Var::Dim(d) => 0 < d.0,
        Var::Param(_) => true,
        Var::ItemDiv(_) | Var::ItemMod(_) => false,
    }
}

/// The word that cell `c` has as its row.
// verus-lint: allow(no-new-open-spec): a term that the check compares field by field
pub open spec fn row_word(c: Cell) -> Word {
    c.offset.words[0].1
}

/// **Cell `c` is cell `r` with a word in the place of the row**: one buffer and width, the same
/// terms, and the row's factor is the word's.
#[verifier::opaque]
pub open spec fn row_by_word(c: Cell, r: Cell) -> bool {
    &&& c.buffer == r.buffer && c.dtype == r.dtype
    &&& c.offset.words.len() == 1 && r.offset.words.len() == 0
    &&& c.offset.linear.stride_terms.len() == 0 && r.offset.linear.stride_terms.len() == 0
    &&& c.offset.linear.constant == r.offset.linear.constant
    &&& r.offset.linear.terms == seq![(c.offset.words[0].0, Var::Dim(DimId(0)))]
        + c.offset.linear.terms
    &&& forall|i: int|
        0 <= i < c.offset.linear.terms.len() ==> no_row((#[trigger] c.offset.linear.terms[i]).1)
}

/// View `r` has `rows` rows and no guard, and else the lengths of view `v`.
#[verifier::opaque]
pub open spec fn same_but_rows(v: View, r: View, rows: int) -> bool {
    &&& 0 < v.rank && v.rank == r.rank && v.bounds.len() == v.rank && r.bounds.len() == r.rank
    &&& r.guards.len() == 0 && r.bounds[0] == lin_c(rows)
    &&& forall|k: int|
        1 <= k < v.rank ==> v.bounds[k] == #[trigger] r.bounds[k] && linear_dims_below(
            r.bounds[k],
            0,
        )
}

/// The rows of a view that has a fixed number of them.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn rows_of(r: ViewData) -> int {
    r.bounds@[0].constant as int
}

/// **The port's view `v` picks its rows out of those of the event's read `r`**: the same view but
/// for the row, which is a word that two guards of the port hold from 0 to below parameter `p`.
#[verifier::opaque]
pub open spec fn picks_rows_of(v: ViewData, r: ViewData, p: int) -> bool {
    let (from, read) = (v.den(), r.den());
    &&& v.rank == v.bounds@.len() && from.codec == read.codec
    &&& from.cells.len() == 1 && read.cells.len() == 1 && row_by_word(from.cells[0], read.cells[0])
    &&& same_but_rows(from, read, rows_of(r))
    &&& low_guarded(from, row_word(from.cells[0]))
    &&& up_guarded(from, row_word(from.cells[0]), last_row(p))
}

/// **The output's view `v` is the first rows of the event's write `r`**, as many as parameter `p`
/// says.
#[verifier::opaque]
pub open spec fn first_rows_of(v: ViewData, r: ViewData, p: int) -> bool {
    let (to, write) = (v.den(), r.den());
    &&& to.codec == write.codec
    &&& to.cells.len() == 1 && write.write_units.len() == 1 && to.cells[0] == write.write_units[0]
    &&& to.cells[0].offset.words.len() == 0
    &&& same_but_rows(to, write, rows_of(r))
    &&& to.bounds[0] == row_count(p)
}

/// **The port's view `v` is the first rows of the event's read `r`**, as many as parameter `p`
/// says: a plain copy, whose row no word names.
#[verifier::opaque]
pub open spec fn first_read_of(v: ViewData, r: ViewData, p: int) -> bool {
    let (from, read) = (v.den(), r.den());
    &&& from.codec == read.codec
    &&& from.cells.len() == 1 && read.cells.len() == 1 && from.cells[0] == read.cells[0]
    &&& from.cells[0].offset.words.len() == 0
    &&& same_but_rows(from, read, rows_of(r))
    &&& from.bounds[0] == row_count(p)
}

/// **The output's view `v` is the event's write `r`**, guard for guard and byte for byte.
#[verifier::opaque]
pub open spec fn is_write(v: ViewData, r: ViewData) -> bool {
    let (to, write) = (v.den(), r.den());
    &&& to.codec == write.codec && to.rank == write.rank
    &&& to.bounds == write.bounds && to.guards == write.guards
    &&& to.cells.len() == 1 && write.write_units.len() == 1 && to.cells[0] == write.write_units[0]
    &&& to.cells[0].offset.words.len() == 0
}

/// The plan lets parameter `p` grow to `rows` at most.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn at_most(params: Seq<(i64, i64)>, p: int, rows: int) -> bool {
    0 <= p < params.len() && params[p].1 <= rows
}

/// Some read of the event has all rows that the port may pick.
#[verifier::opaque]
pub open spec fn port_named(params: Seq<(i64, i64)>, v: ViewData, e: EventData) -> bool {
    exists|i: int, p: int|
        0 <= i < e.reads@.len() && #[trigger] picks_rows_of(v, e.reads@[i], p) && at_most(
            params,
            p,
            rows_of(e.reads@[i]),
        )
}

/// Some read of the event has all rows that the plain port may have.
#[verifier::opaque]
pub open spec fn plain_port_named(params: Seq<(i64, i64)>, v: ViewData, e: EventData) -> bool {
    exists|i: int, p: int|
        0 <= i < e.reads@.len() && #[trigger] first_read_of(v, e.reads@[i], p) && at_most(
            params,
            p,
            rows_of(e.reads@[i]),
        )
}

/// The output is one of the event's writes.
#[verifier::opaque]
pub open spec fn output_written(v: ViewData, e: EventData) -> bool {
    exists|i: int| 0 <= i < e.writes@.len() && is_write(v, #[trigger] e.writes@[i])
}

/// Some write of the event has all rows that the output may have.
#[verifier::opaque]
pub open spec fn output_named(params: Seq<(i64, i64)>, v: ViewData, e: EventData) -> bool {
    exists|i: int, p: int|
        0 <= i < e.writes@.len() && #[trigger] first_rows_of(v, e.writes@[i], p) && at_most(
            params,
            p,
            rows_of(e.writes@[i]),
        )
}

/// How many members port `v` has, that none of its elements is zero without a read, and how many
/// items there are: no word of memory says one of these.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn counts_plain(c: ContractData, v: PortData) -> bool {
    v.pin is None && v.members.words@.len() == 0 && v.zero@.len() == 0 && c.items.words@.len() == 0
}

/// **The one event of contract `c` of plan `q` names the copy of port `p` in output `o`**: its
/// bytes at both ends, and every word that says which bytes these are.
///
/// The port has rows that a table picks, or the first rows of a read. The output is the first rows
/// of a write, or a write itself; then the event leaves the words of its guards as they were, since
/// the write is read in the memory before the event and the output in the one behind it.
#[verifier::opaque]
pub open spec fn names_copy(d: DeploymentData, q: int, c: ContractData, o: int, p: int) -> bool {
    let (e, from, to) = (c.events@[0], c.inputs@[p], c.outputs@[o].view);
    let params = d.plans@[q].frame.params@;
    &&& port_named(params, from.view, e) || plain_port_named(params, from.view, e)
    &&& output_named(params, to, e) || (output_written(to, e) && outlasts(d, q, e, to))
    &&& words_named(params, from.view, e) && words_named(params, to, e) && counts_plain(c, from)
}

/// The one event of contract `c` of plan `q` names every copy of a port that the contract has.
#[verifier::opaque]
pub open spec fn contract_names(d: DeploymentData, q: int, c: ContractData) -> bool {
    &&& c.events@.len() == 1
    &&& forall|o: int|
        0 <= o < c.outputs@.len() ==> ((#[trigger] c.outputs@[o]).source matches OperandData::Input(
            p,
        ) ==> p < c.inputs@.len() && names_copy(d, q, c, o, p as int))
}

/// One of `ps` has the text `text`.
// verus-lint: allow(bytes): a text is named by its digest
#[verifier::opaque]
pub open spec fn is_text_of(ps: Seq<&ProgramWire>, text: Seq<u8>) -> bool {
    exists|i: int| 0 <= i < ps.len() && (#[trigger] ps[i]).text_sha256@ == text
}

/// Some event of `c` is one launch with the text of one of `ps`.
#[verifier::opaque]
pub open spec fn launches_one_of(ps: Seq<&ProgramWire>, c: ContractData) -> bool {
    exists|j: int|
        0 <= j < c.events@.len() && (#[trigger] c.events@[j]).launches@.len() == 1 && is_text_of(
            ps,
            c.events@[j].launches@[0].digest@,
        )
}

/// Unit `u` of plan `q` launches none of `ps`, or it runs one and its event names what it copies.
#[verifier::opaque]
pub open spec fn unit_names(d: DeploymentData, ps: Seq<&ProgramWire>, q: int, u: int) -> bool {
    &&& d.plans@[q].units@[u].contract.0 < d.contracts@.len()
    &&& launches_one_of(ps, contract_at(d, q, u)) ==> asks_program(d.devices@, contract_at(d, q, u))
        && contract_names(d, q, contract_at(d, q, u))
}

/// **What a unit copies through one of `ps`, its event names** (`unit_names`), of every unit of
/// every plan.
#[verifier::opaque]
pub open spec fn copies_named(d: DeploymentData, ps: Seq<&ProgramWire>) -> bool {
    forall|q: int, u: int|
        #![trigger d.plans@[q].units@[u]]
        0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len() ==> unit_names(d, ps, q, u)
}

// ---------------------------------------------------------------- What it gives
/// Terms that do not read the row have the same value at another row, behind the row's own term.
proof fn lemma_row_first(args: Args, pt: Point, at: Point, k: int, ts: Seq<(int, Var)>, n: nat)
    requires
        n <= ts.len(),
        0 < pt.len() && at.len() == pt.len(),
        forall|d: int| 0 < d < pt.len() ==> #[trigger] pt[d] == at[d],
        forall|i: int| 0 <= i < ts.len() ==> no_row((#[trigger] ts[i]).1),
        sum_terms(args, pt, ts, n) is Some,
    ensures
        sum_terms(args, at, seq![(k, Var::Dim(DimId(0)))] + ts, n + 1) == Some(
            k * at[0] + sum_terms(args, pt, ts, n)->Some_0,
        ),
    decreases n,
{
    let all = seq![(k, Var::Dim(DimId(0)))] + ts;
    if n == 0 {
        reveal_with_fuel(sum_terms, 2);
        assert(all[0] == (k, Var::Dim(DimId(0))));
    } else {
        reveal_with_fuel(sum_terms, 1);
        lemma_row_first(args, pt, at, k, ts, (n - 1) as nat);
        assert(all[n as int] == ts[n - 1]);
        assert(no_row(ts[n - 1].1));
        assert(var_val(args, at, ts[n - 1].1) == var_val(args, pt, ts[n - 1].1));
    }
}

/// `c + 1 * p` has the parameter's value beside `c`.
pub(crate) proof fn lemma_param_value(args: Args, pt: Point, c: int, p: int)
    requires
        args.ints.contains_key(ParamId(p as nat)),
    ensures
        eval_linear(
            args,
            pt,
            Linear {
                constant: c,
                terms: seq![(1int, Var::Param(ParamId(p as nat)))],
                stride_terms: Seq::empty(),
            },
        ) == Some(c + args.ints[ParamId(p as nat)]),
{
    let ts = seq![(1int, Var::Param(ParamId(p as nat)))];
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    assert(ts[0] == (1int, Var::Param(ParamId(p as nat))));
}

/// A point of view `v` whose first coordinate is moved to one of the rows of `r` lies in the box
/// of `r`.
proof fn lemma_in_rows(args: Args, pt: Point, at: Point, v: View, r: View, rows: int)
    requires
        same_but_rows(v, r, rows),
        in_box(args, pt, v.rank, v.bounds),
        at.len() == pt.len() && 0 <= at[0] < rows,
        forall|k: int| 1 <= k < pt.len() ==> #[trigger] at[k] == pt[k],
    ensures
        in_box(args, at, r.rank, r.bounds),
{
    reveal(same_but_rows);
    assert forall|k: int|
        #![trigger eval_linear(args, at, r.bounds[k])]
        0 <= k < r.rank implies match eval_linear(args, at, r.bounds[k]) {
        Some(b) => 0 <= at[k] < b,
        None => false,
    } by {
        if k == 0 {
            lemma_const_at(args, at, rows);
        } else {
            assert(v.bounds[k] == r.bounds[k]);
            assert(eval_linear(args, pt, v.bounds[k]) is Some);
            assert(at[k] == pt[k]);
            lemma_linear_prefix(args, pt, at, r.bounds[k], 0);
        }
    }
}

/// The two cells have one address: the port's at `pt`, whose word is `w`, and the read's at the
/// point with `w` as its row.
proof fn lemma_one_address(m: Mem, args: Args, pt: Point, c: Cell, b: Cell, w: int)
    requires
        row_by_word(c, b),
        0 < pt.len(),
        word_value(m, args, pt, row_word(c)) == Some(w),
        cell_addr(m, args, pt, c) is Some,
    ensures
        cell_addr(m, args, pt.update(0, w), b) == cell_addr(m, args, pt, c),
{
    reveal(row_by_word);
    let at = pt.update(0, w);
    let (ts, k) = (c.offset.linear.terms, c.offset.words[0].0);
    assert(sum_words(m, args, pt, c.offset.words, 1) == Some(k * w)) by {
        reveal_with_fuel(sum_words, 2);
    }
    reveal_with_fuel(sum_strides, 1);
    assert(sum_words(m, args, at, b.offset.words, 0) == Some(0int)) by {
        reveal_with_fuel(sum_words, 1);
    }
    lemma_row_first(args, pt, at, k, ts, ts.len());
    assert(b.offset.linear.terms.len() == ts.len() + 1);
}

/// The word that picks the row is one of the rows.
proof fn lemma_picked_row(m: Mem, args: Args, pt: Point, v: ViewData, r: ViewData, p: int)
    requires
        0 <= p,
        picks_rows_of(v, r, p),
        point_ok(m, args, v.den(), pt),
        args.ints.contains_key(ParamId(p as nat)),
        args.ints[ParamId(p as nat)] <= rows_of(r),
    ensures
        word_value(m, args, pt, row_word(v.den().cells[0])) matches Some(w) && 0 <= w < rows_of(r),
{
    reveal(picks_rows_of);
    let (w, up) = (row_word(v.den().cells[0]), last_row(p));
    let (none, no) = (Seq::<Ivl>::empty(), Seq::<AssertData>::empty());
    let at = At { m, args, pt };
    assert(params_in(args, none)) by {
        reveal(params_in);
    }
    assert(word_below(none, v, no, w, up)) by {
        reveal(word_below);
    }
    assert(low_known(none, v, no, w)) by {
        reveal(low_known);
    }
    lemma_word_below(at, none, v, no, w, up);
    lemma_word_low(at, none, v, no, w);
    lemma_param_value(args, pt, -1, p);
}

/// **For each point of the port there is a point of the read with the same address**: the point
/// whose row is the word.
pub proof fn lemma_row_is_read(m: Mem, args: Args, pt: Point, v: ViewData, r: ViewData, p: int)
    requires
        0 <= p,
        picks_rows_of(v, r, p),
        point_ok(m, args, v.den(), pt),
        args.ints.contains_key(ParamId(p as nat)),
        args.ints[ParamId(p as nat)] <= rows_of(r),
    ensures
        exists|at: Point| #[trigger]
            point_ok(m, args, r.den(), at) && (cell_addr(m, args, pt, v.den().cells[0]) is Some
                ==> cell_addr(m, args, at, r.den().cells[0]) == cell_addr(
                m,
                args,
                pt,
                v.den().cells[0],
            )),
{
    reveal(same_but_rows);
    lemma_picked_row(m, args, pt, v, r, p);
    reveal(picks_rows_of);
    let (from, read) = (v.den(), r.den());
    let w = word_value(m, args, pt, row_word(from.cells[0]))->Some_0;
    let at = pt.update(0, w);
    lemma_in_rows(args, pt, at, from, read, rows_of(r));
    assert(point_ok(m, args, read, at));
    if cell_addr(m, args, pt, from.cells[0]) is Some {
        lemma_one_address(m, args, pt, from.cells[0], read.cells[0], w);
    }
}

/// Parameter `p` has a value, no larger than the plan lets it grow.
pub(crate) open(crate) spec fn param_kept(args: Args, params: Seq<(i64, i64)>, p: int) -> bool {
    args.ints.contains_key(ParamId(p as nat)) && args.ints[ParamId(p as nat)] <= params[p].1
}

/// No parameter is past what the plan lets it grow to.
#[verifier::opaque]
pub(crate) open(crate) spec fn kept_within(args: Args, params: Seq<(i64, i64)>) -> bool {
    forall|p: int| 0 <= p < params.len() ==> #[trigger] param_kept(args, params, p)
}

/// One parameter of those.
pub(crate) proof fn lemma_kept_at(args: Args, params: Seq<(i64, i64)>, p: int)
    requires
        kept_within(args, params) && 0 <= p < params.len(),
    ensures
        args.ints.contains_key(ParamId(p as nat)),
        args.ints[ParamId(p as nat)] <= params[p].1,
{
    reveal(kept_within);
    assert(param_kept(args, params, p));
}

/// Each byte that the port reads is one that the event reads.
proof fn lemma_port_bytes(
    m: Mem,
    args: Args,
    params: Seq<(i64, i64)>,
    v: ViewData,
    e: EventData,
    pt: Point,
    x: Addr,
)
    requires
        port_named(params, v, e),
        kept_within(args, params),
        point_ok(m, args, v.den(), pt),
        cells_bytes(m, args, pt, v.den().cells).contains(x),
    ensures
        views_footprint(m, args, e.den().reads).contains(x),
{
    reveal(port_named);
    let (i, p) = choose|i: int, p: int|
        0 <= i < e.reads@.len() && #[trigger] picks_rows_of(v, e.reads@[i], p) && at_most(
            params,
            p,
            rows_of(e.reads@[i]),
        );
    let r = e.reads@[i];
    lemma_kept_at(args, params, p);
    lemma_row_is_read(m, args, pt, v, r, p);
    reveal(picks_rows_of);
    let (from, read) = (v.den(), r.den());
    let at = choose|at: Point| #[trigger]
        point_ok(m, args, read, at) && (cell_addr(m, args, pt, from.cells[0]) is Some ==> cell_addr(
            m,
            args,
            at,
            read.cells[0],
        ) == cell_addr(m, args, pt, from.cells[0]));
    assert(cell_bytes(m, args, pt, from.cells[0]).contains(x));
    assert(from.cells[0].dtype == read.cells[0].dtype) by {
        reveal(row_by_word);
    }
    assert(cell_bytes(m, args, at, read.cells[0]).contains(x));
    assert(cells_bytes(m, args, at, read.cells).contains(x));
    assert(in_box(args, at, read.rank, read.bounds));
    assert(view_footprint(m, args, read).contains(x));
    assert(e.den().reads[i] == read && e.den().reads.len() == e.reads@.len()) by {
        reveal(EventData::den);
    }
}

/// The same of a plain port: its points are points of the read, with the same address.
proof fn lemma_plain_port_bytes(at: At, params: Seq<(i64, i64)>, v: ViewData, e: EventData, x: Addr)
    requires
        plain_port_named(params, v, e),
        kept_within(at.args, params),
        point_ok(at.m, at.args, v.den(), at.pt),
        cells_bytes(at.m, at.args, at.pt, v.den().cells).contains(x),
    ensures
        views_footprint(at.m, at.args, e.den().reads).contains(x),
{
    let At { m, args, pt } = at;
    reveal(plain_port_named);
    let (i, p) = choose|i: int, p: int|
        0 <= i < e.reads@.len() && #[trigger] first_read_of(v, e.reads@[i], p) && at_most(
            params,
            p,
            rows_of(e.reads@[i]),
        );
    let r = e.reads@[i];
    lemma_kept_at(args, params, p);
    reveal(first_read_of);
    reveal(same_but_rows);
    let (from, read) = (v.den(), r.den());
    assert(eval_linear(args, pt, from.bounds[0]) is Some);
    lemma_param_value(args, pt, 0, p);
    lemma_in_rows(args, pt, pt, from, read, rows_of(r));
    assert(point_ok(m, args, read, pt));
    assert(cell_bytes(m, args, pt, read.cells[0]).contains(x));
    assert(cells_bytes(m, args, pt, read.cells).contains(x));
    assert(view_footprint(m, args, read).contains(x));
    assert(e.den().reads[i] == read && e.den().reads.len() == e.reads@.len()) by {
        reveal(EventData::den);
    }
}

/// **A write that the event does not disturb is the same view behind it**: each byte of the output
/// is one that the event may write, from the memory that it began in.
proof fn lemma_written_bytes(
    d: DeploymentData,
    q: int,
    v: ViewData,
    e: EventData,
    args: Args,
    ran: EventExecution,
    at: (Point, Addr),
)
    requires
        output_written(v, e) && outlasts(d, q, e, v),
        args_ok(d.den(), q as nat, args),
        ints_hold(e.den().int_pre, ran.m0, args) && event_ok(e.den(), args, ran),
        point_ok(ran.m1, args, v.den(), at.0),
        cells_bytes(ran.m1, args, at.0, v.den().cells).contains(at.1),
    ensures
        views_write_bytes(ran.m0, args, e.den().writes).contains(at.1),
{
    let (pt, x) = at;
    let (to, m0, m1) = (v.den(), ran.m0, ran.m1);
    reveal(output_written);
    let i = choose|i: int| 0 <= i < e.writes@.len() && is_write(v, #[trigger] e.writes@[i]);
    let write = e.writes@[i].den();
    reveal(is_write);
    assert(e.den().writes == views_den(e.writes@) && e.den().int_pre == asserts_den(e.int_pre@))
        by {
        reveal(EventData::den);
    }
    let words = view_index_words(args, to);
    assert(agree_on(m1, m0, words)) by {
        reveal(outlasts);
        assert forall|y: Addr| #[trigger]
            words.contains(y) implies ran.stores.complement().contains(y) by {
            assert(!views_write_bytes(m0, args, e.den().writes).contains(y));
        }
    }
    assert(guards_hold(m0, args, pt, to.guards)) by {
        assert forall|k: int|
            #![trigger eval_affine(m0, args, pt, to.guards[k])]
            0 <= k < to.guards.len() implies match eval_affine(m0, args, pt, to.guards[k]) {
            Some(g) => g >= 0,
            None => false,
        } by {
            assert forall|y: Addr| #[trigger]
                affine_reads(args, pt, to.guards[k]).contains(y) implies words.contains(y) by {
                assert(guards_reads(args, pt, to.guards).contains(y));
                assert(in_box(args, pt, to.rank, to.bounds));
            }
            lemma_affine_agree(m1, m0, args, pt, to.guards[k]);
            assert(eval_affine(m1, args, pt, to.guards[k]) is Some);
        }
    }
    assert(point_ok(m0, args, write, pt));
    let c = to.cells[0];
    assert(cell_bytes(m1, args, pt, c).contains(x));
    assert(eval_affine(m0, args, pt, c.offset) == eval_affine(m1, args, pt, c.offset)) by {
        reveal_with_fuel(sum_words, 1);
    }
    assert(cell_bytes(m0, args, pt, write.write_units[0]).contains(x));
    assert(cells_bytes(m0, args, pt, write.write_units).contains(x));
    assert(view_write_bytes(m0, args, write).contains(x));
    assert(e.den().writes[i] == write && e.den().writes.len() == e.writes@.len());
}

/// Each byte of the output is one that the event may write, whatever the memory.
proof fn lemma_output_bytes(
    m0: Mem,
    at: At,
    params: Seq<(i64, i64)>,
    v: ViewData,
    e: EventData,
    x: Addr,
)
    requires
        output_named(params, v, e),
        kept_within(at.args, params),
        point_ok(at.m, at.args, v.den(), at.pt),
        cells_bytes(at.m, at.args, at.pt, v.den().cells).contains(x),
    ensures
        views_write_bytes(m0, at.args, e.den().writes).contains(x),
{
    let At { m: m1, args, pt } = at;
    reveal(same_but_rows);
    reveal(output_named);
    let (i, p) = choose|i: int, p: int|
        0 <= i < e.writes@.len() && #[trigger] first_rows_of(v, e.writes@[i], p) && at_most(
            params,
            p,
            rows_of(e.writes@[i]),
        );
    let r = e.writes@[i];
    lemma_kept_at(args, params, p);
    reveal(first_rows_of);
    let (to, write) = (v.den(), r.den());
    assert(eval_linear(args, pt, to.bounds[0]) is Some);
    lemma_param_value(args, pt, 0, p);
    lemma_in_rows(args, pt, pt, to, write, rows_of(r));
    assert(point_ok(m0, args, write, pt));
    let c = to.cells[0];
    assert(cell_bytes(m1, args, pt, c).contains(x));
    assert(eval_affine(m0, args, pt, c.offset) == eval_affine(m1, args, pt, c.offset)) by {
        reveal_with_fuel(sum_words, 1);
    }
    assert(cell_bytes(m0, args, pt, write.write_units[0]).contains(x));
    assert(cells_bytes(m0, args, pt, write.write_units).contains(x));
    assert(view_write_bytes(m0, args, write).contains(x));
    assert(e.den().writes[i] == write && e.den().writes.len() == e.writes@.len()) by {
        reveal(EventData::den);
    }
}

/// An array of whole numbers has whole numbers in the words of the proofs.
proof fn lemma_taken_whole(w: ProgramWire, file: Seq<u8>, l: LaunchData, b: u64)
    requires
        taken_whole(w, l, b),
    ensures
        whole_in(data_of(w, file).takes, l.den(), BufferId(b as nat)),
{
    reveal(taken_whole);
    reveal(LaunchData::den);
    reveal(whole_in);
    let ports = data_of(w, file).takes;
    assert forall|i: int|
        0 <= i < ports.len() && points_into(
            l.den(),
            (#[trigger] ports[i]).slot,
            BufferId(b as nat),
        ) implies whole_numbers(ports[i].kind.element) by {
        assert(slot_in(l, w.takes@[i].slot as int, b));
        assert(whole_number(w.takes@[i].array.element));
    }
}

/// The same of a result.
proof fn lemma_given_whole(w: ProgramWire, file: Seq<u8>, l: LaunchData, b: u64)
    requires
        given_whole(w, l, b),
    ensures
        whole_in(data_of(w, file).gives, l.den(), BufferId(b as nat)),
{
    reveal(given_whole);
    reveal(LaunchData::den);
    reveal(whole_in);
    let ports = data_of(w, file).gives;
    assert forall|r: int|
        0 <= r < ports.len() && points_into(
            l.den(),
            (#[trigger] ports[r]).slot,
            BufferId(b as nat),
        ) implies whole_numbers(ports[r].kind.element) by {
        assert(slot_in(l, slot_of_result(w, r), b));
        assert(whole_number(w.gives@[r].array.element));
    }
}

/// Where the start found whole numbers at both ends of a copy, the output hands on whole numbers.
proof fn lemma_hands_on(w: ProgramWire, file: Seq<u8>, c: ContractData, o: int, s: u64)
    requires
        c.events@.len() == 1 && c.events@[0].launches@.len() == 1,
        0 <= o < c.outputs@.len() && c.outputs@[o].source == OperandData::Input(s),
        copied_whole(w, c.events@[0].launches@[0], c),
    ensures
        hands_on_whole(data_of(w, file), c.den(), o),
{
    let (k, l, p) = (c.den(), c.events@[0].launches@[0], data_of(w, file));
    reveal(copied_whole);
    reveal(hands_on_whole);
    assert(port_whole(w, l, c, s as int) && stored_whole(w, l, c.outputs@[o]));
    assert(k.events[0].launches[0] == l.den() && copy_source(k, o) == s) by {
        reveal(ContractData::den);
        reveal(EventData::den);
    }
    assert(k.inputs.len() == c.inputs@.len() && k.outputs.len() == c.outputs@.len()) by {
        reveal(ContractData::den);
    }
    assert forall|q: int, i: int|
        #![trigger k.inputs[q].view.cells[i]]
        0 <= q < k.inputs.len() && (q == s || k.inputs[q].mirror == Some(s as nat)) && 0 <= i
            < k.inputs[q].view.cells.len() implies whole_in(
        p.takes,
        l.den(),
        k.inputs[q].view.cells[i].buffer,
    ) by {
        reveal(ContractData::den);
        reveal(ViewData::den);
        reveal(port_whole);
        let cell = c.inputs@[q].view.cells@[i];
        assert(k.inputs[q].view.cells[i] == cell.den());
        assert(q == s || c.inputs@[q].mirror == Some(s));
        lemma_taken_whole(w, file, l, cell.buffer.0);
    }
    assert forall|i: int| 0 <= i < k.outputs[o].view.write_units.len() implies whole_in(
        p.gives,
        l.den(),
        (#[trigger] k.outputs[o].view.write_units[i]).buffer,
    ) by {
        reveal(ContractData::den);
        reveal(ViewData::den);
        reveal(stored_whole);
        let cell = c.outputs@[o].view.write_units@[i];
        assert(k.outputs[o].view.write_units[i] == cell.den());
        lemma_given_whole(w, file, l, cell.buffer.0);
    }
}

/// A parameter of arguments that fit the plan stays within its frame.
proof fn lemma_param_kept(d: DeploymentData, q: int, args: Args, p: int)
    requires
        0 <= q < d.plans@.len() && 0 <= p < d.plans@[q].frame.params@.len(),
        args_ok(d.den(), q as nat, args),
    ensures
        args.ints.contains_key(ParamId(p as nat)),
        args.ints[ParamId(p as nat)] <= d.plans@[q].frame.params@[p].1,
{
    let f = d.den().plans[q].frame;
    assert(f == d.plans@[q].frame.den()) by {
        reveal(PlanData::den);
    }
    reveal(FrameData::den);
    assert(f.params.contains_key(ParamId(p as nat)));
    assert(f.params[ParamId(p as nat)].hi == d.plans@[q].frame.params@[p].1);
}

/// The parameters of arguments that fit the plan stay within its frame.
proof fn lemma_kept_within(d: DeploymentData, q: int, args: Args, params: Seq<(i64, i64)>)
    requires
        0 <= q < d.plans@.len() && params == d.plans@[q].frame.params@,
        args_ok(d.den(), q as nat, args),
    ensures
        kept_within(args, params),
{
    reveal(kept_within);
    assert forall|p: int| 0 <= p < params.len() implies #[trigger] param_kept(args, params, p) by {
        lemma_param_kept(d, q, args, p);
    }
}

/// The event reads each word by which the copy is found.
proof fn lemma_copy_found(
    args: Args,
    params: Seq<(i64, i64)>,
    c: ContractData,
    ev: UnitEvent,
    o: int,
    s: u64,
)
    requires
        kept_within(args, params) && ev.args == args,
        c.events@.len() == 1 && s < c.inputs@.len(),
        0 <= o < c.outputs@.len() && c.outputs@[o].source == OperandData::Input(s),
        words_named(params, c.inputs@[s as int].view, c.events@[0]),
        words_named(params, c.outputs@[o].view, c.events@[0]),
        counts_plain(c, c.inputs@[s as int]),
    ensures
        copy_is_found(c.den(), ev, o),
{
    let (k, m) = (c.den(), entry(ev));
    let (from, to, e) = (c.inputs@[s as int], c.outputs@[o].view, c.events@[0]);
    let read = views_footprint(m, args, e.den().reads);
    assert(k.events[0] == e.den() && copy_source(k, o) == s && k.inputs[s as int] == from.den()
        && k.outputs[o].view == to.den() && k.items == c.items.den()) by {
        reveal(ContractData::den);
    }
    reveal(copy_is_found);
    assert forall|x: Addr| #[trigger] view_index_words(args, from.view.den()).contains(x) implies {
        read.contains(x)
    } by {
        lemma_index_words(m, args, params, from.view, e, x);
    }
    assert forall|x: Addr| #[trigger] view_index_words(args, to.den()).contains(x) implies {
        read.contains(x)
    } by {
        lemma_index_words(m, args, params, to, e, x);
    }
    assert(from.den().pin.get() is None) by {
        lemma_no_pin();
    }
    assert(from.den().members.words.len() == 0 && from.den().zero.len() == 0
        && c.items.den().words.len() == 0);
}

/// The event names the bytes of every copy of the contract.
proof fn lemma_copy_named(d: DeploymentData, q: int, c: ContractData, ev: UnitEvent, o: int, s: u64)
    requires
        0 <= q < d.plans@.len(),
        args_ok(d.den(), q as nat, ev.args),
        contract_names(d, q, c),
        ev.events.len() == 1 && ints_hold(c.den().events[0].int_pre, entry(ev), ev.args),
        event_ok(c.den().events[0], ev.args, ev.events[0]),
        0 <= o < c.outputs@.len() && c.outputs@[o].source == OperandData::Input(s),
    ensures
        copy_is_named(c.den(), ev, o),
{
    let (k, params) = (c.den(), d.plans@[q].frame.params@);
    lemma_kept_within(d, q, ev.args, params);
    assert(c.events@.len() == 1 && s < c.inputs@.len() && names_copy(d, q, c, o, s as int)) by {
        reveal(contract_names);
    }
    let (v, t, e) = (c.inputs@[s as int].view, c.outputs@[o].view, c.events@[0]);
    assert({
        &&& port_named(params, v, e) || plain_port_named(params, v, e)
        &&& output_named(params, t, e) || (output_written(t, e) && outlasts(d, q, e, t))
        &&& words_named(params, v, e) && words_named(params, t, e) && counts_plain(
            c,
            c.inputs@[s as int],
        )
    }) by {
        reveal(names_copy);
    }
    lemma_copy_found(ev.args, params, c, ev, o, s);
    assert(k.events[0] == e.den() && copy_source(k, o) == s && k.inputs[s as int].view == v.den()
        && k.outputs[o].view == t.den()) by {
        reveal(ContractData::den);
    }
    reveal(copy_is_named);
    assert forall|pt: Point, x: Addr| #[trigger]
        point_ok(entry(ev), ev.args, v.den(), pt) && #[trigger] cells_bytes(
            entry(ev),
            ev.args,
            pt,
            v.den().cells,
        ).contains(x) implies views_footprint(entry(ev), ev.args, e.den().reads).contains(x) by {
        if port_named(params, v, e) {
            lemma_port_bytes(entry(ev), ev.args, params, v, e, pt, x);
        } else {
            lemma_plain_port_bytes(At { m: entry(ev), args: ev.args, pt }, params, v, e, x);
        }
    }
    assert forall|pt: Point, x: Addr| #[trigger]
        point_ok(exit(ev), ev.args, t.den(), pt) && #[trigger] cells_bytes(
            exit(ev),
            ev.args,
            pt,
            t.den().cells,
        ).contains(x) implies views_write_bytes(entry(ev), ev.args, e.den().writes).contains(x) by {
        if output_named(params, t, e) {
            lemma_output_bytes(entry(ev), At { m: exit(ev), args: ev.args, pt }, params, t, e, x);
        } else {
            lemma_written_bytes(d, q, t, e, ev.args, ev.events[0], (pt, x));
        }
    }
}

/// `p` is the data of program `w`, compiled to some file.
#[verifier::opaque]
pub open spec fn is_data_of(p: ProgramData, w: ProgramWire) -> bool {
    exists|file: Seq<u8>| p == #[trigger] data_of(w, file)
}

/// **The table has the data of the programs `ps`**, in their order.
#[verifier::opaque]
pub open spec fn has_data_of(table: Seq<ProgramData>, ps: Seq<&ProgramWire>) -> bool {
    table.len() == ps.len() && forall|i: int|
        0 <= i < ps.len() ==> is_data_of(#[trigger] table[i], *ps[i])
}

/// Program `t` of the table is the one that unit `u` runs, and it fits there.
proof fn lemma_runs_that_one(
    d: DeploymentData,
    ps: Seq<&ProgramWire>,
    table: Seq<ProgramData>,
    q: int,
    u: int,
    t: int,
)
    requires
        plans_fit(d, ps) && copies_named(d, ps),
        has_data_of(table, ps),
        0 <= q && launched_by(d.den(), table, q as nat, u, t),
    ensures
        0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len() && 0 <= t < ps.len(),
        contract_of(d.den(), q as nat, u) == contract_at(d, q, u).den(),
        contract_names(d, q, contract_at(d, q, u)),
        program_fits(d, q, contract_at(d, q, u), *ps[t]),
{
    reveal(has_data_of);
    reveal(is_data_of);
    reveal(launched_by);
    let (c, k) = (contract_at(d, q, u), contract_of(d.den(), q as nat, u));
    assert(0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len()) by {
        reveal(PlanData::den);
    }
    assert(unit_names(d, ps, q, u)) by {
        reveal(copies_named);
        let _ = d.plans@[q].units@[u];
    }
    assert(unit_fits(d, ps, q, u)) by {
        reveal(plans_fit);
        reveal(units_fit);
        let _ = d.plans@[q].units@[u];
    }
    reveal(unit_names);
    assert(k == c.den()) by {
        reveal(PlanData::den);
    }
    let j = choose|j: int|
        0 <= j < k.events.len() && (#[trigger] k.events[j]).launches.len() == 1
            && k.events[j].launches[0].digest == table[t].text;
    assert(is_data_of(table[t], *ps[t]));
    assert(table[t].text == ps[t].text_sha256@);
    assert(0 <= j < c.events@.len() && c.events@[j].launches@.len() == 1
        && c.events@[j].launches@[0].digest@ == ps[t].text_sha256@) by {
        reveal(ContractData::den);
        reveal(EventData::den);
        reveal(LaunchData::den);
    }
    assert(launches_one_of(ps, c)) by {
        reveal(is_text_of);
        reveal(launches_one_of);
        let _ = c.events@[j];
    }
    reveal(unit_fits);
    let i = choose|i: int| 0 <= i < ps.len() && program_fits(d, q, c, *#[trigger] ps[i]);
    assert(ps[i].text_sha256@ == ps[t].text_sha256@) by {
        reveal(contract_names);
        reveal(program_fits);
    }
    assert(i == t) by {
        reveal(plans_fit);
        reveal(texts_differ);
        let _ = (ps[i], ps[t]);
    }
}

/// Output `o` of a contract that program `w` fits is a copy that the program can make exactly.
proof fn lemma_whole_copy(
    d: DeploymentData,
    q: int,
    c: ContractData,
    w: ProgramWire,
    p: ProgramData,
    ev: UnitEvent,
    o: int,
)
    requires
        0 <= q < d.plans@.len() && args_ok(d.den(), q as nat, ev.args),
        contract_names(d, q, c) && program_fits(d, q, c, w),
        is_data_of(p, w),
        ev.events.len() == 1 && ints_hold(c.den().events[0].int_pre, entry(ev), ev.args),
        event_ok(c.den().events[0], ev.args, ev.events[0]),
        0 <= o < c.den().outputs.len(),
        0 <= copy_source(c.den(), o) < c.den().inputs.len(),
    ensures
        is_whole_copy(p, c.den(), ev, o),
{
    reveal(is_data_of);
    let (s, k) = (copy_source(c.den(), o), c.den());
    let file = choose|file: Seq<u8>| p == #[trigger] data_of(w, file);
    assert(o < c.outputs@.len() && c.outputs@[o].source == OperandData::Input(s as u64)) by {
        reveal(ContractData::den);
        assert(k.outputs[o] == c.outputs@[o].den());
    }
    assert(c.events@.len() == 1 && c.events@[0].launches@.len() == 1 && copied_whole(
        w,
        c.events@[0].launches@[0],
        c,
    )) by {
        reveal(program_fits);
    }
    lemma_hands_on(w, file, c, o, s as u64);
    lemma_copy_named(d, q, c, ev, o, s as u64);
}

/// **What a start says of the copies of its plans' programs** (`copies_checked`), from the two
/// checks that it makes: `plans_fit` has that both ends of a copy are of whole numbers, and
/// `copies_named` that the event names its bytes.
pub proof fn lemma_copies_checked(d: DeploymentData, ps: Seq<&ProgramWire>, table: Seq<ProgramData>)
    requires
        plans_fit(d, ps) && copies_named(d, ps),
        has_data_of(table, ps),
    ensures
        copies_checked(d.den(), table),
{
    reveal(has_data_of);
    reveal(copies_checked);
    assert forall|q: nat, u: int, t: int| #[trigger] launched_by(d.den(), table, q, u, t) implies {
        let k = contract_of(d.den(), q, u);
        &&& k.events.len() == 1
        &&& forall|ev: UnitEvent, o: int|
            args_ok(d.den(), q, ev.args) && ev.events.len() == 1 && ints_hold(
                k.events[0].int_pre,
                entry(ev),
                ev.args,
            ) && event_ok(k.events[0], ev.args, ev.events[0]) && 0 <= o < k.outputs.len() && 0
                <= copy_source(k, o) < k.inputs.len() ==> #[trigger] is_whole_copy(
                table[t],
                k,
                ev,
                o,
            )
    } by {
        lemma_runs_that_one(d, ps, table, q as int, u, t);
        let (c, k) = (contract_at(d, q as int, u), contract_of(d.den(), q, u));
        assert(k.events.len() == 1) by {
            reveal(ContractData::den);
            reveal(contract_names);
        }
        assert(is_data_of(table[t], *ps[t]));
        assert forall|ev: UnitEvent, o: int|
            args_ok(d.den(), q, ev.args) && ev.events.len() == 1 && ints_hold(
                k.events[0].int_pre,
                entry(ev),
                ev.args,
            ) && event_ok(k.events[0], ev.args, ev.events[0]) && 0 <= o < k.outputs.len() && 0
                <= copy_source(k, o) < k.inputs.len() implies #[trigger] is_whole_copy(
            table[t],
            k,
            ev,
            o,
        ) by {
            lemma_whole_copy(d, q as int, c, *ps[t], table[t], ev, o);
        }
    }
}

// ---------------------------------------------------------------- The check
/// `no_row`, decided.
fn is_no_row(v: &VarData) -> (r: bool)
    ensures
        r == no_row(v.den()),
{
    match v {
        VarData::Dim(d) => *d > 0,
        VarData::Param(_) => true,
        VarData::ItemDiv(_) | VarData::ItemMod(_) => false,
    }
}

/// `row_by_word`, soundly, but for the buffer, which the caller has compared.
fn check_row_by_word(c: &CellData, r: &CellData) -> (ok: bool)
    ensures
        ok ==> c.offset.words@.len() == 1,
        ok && c.buffer.0 == r.buffer.0 ==> row_by_word(c.den(), r.den()),
{
    let (a, b) = (&c.offset.linear, &r.offset.linear);
    if c.width != r.width || c.offset.words.len() != 1 || !r.offset.words.is_empty() {
        return false;
    }
    if !a.stride_terms.is_empty() || !b.stride_terms.is_empty() || a.constant != b.constant {
        return false;
    }
    if b.terms.is_empty() || b.terms.len() - 1 != a.terms.len() {
        return false;
    }
    if b.terms[0].0 != c.offset.words[0].0 || !var_eq(&b.terms[0].1, &VarData::Dim(0)) {
        return false;
    }
    let ghost (x, y) = (a.den().terms, b.den().terms);
    let mut i: usize = 0;
    while i < a.terms.len()
        invariant
            i <= a.terms@.len(),
            b.terms@.len() == a.terms@.len() + 1,
            x == a.den().terms && y == b.den().terms,
            forall|j: int| 0 <= j < i ==> no_row((#[trigger] x[j]).1) && y[j + 1] == x[j],
        decreases a.terms@.len() - i,
    {
        let (s, t) = (&a.terms[i], &b.terms[i + 1]);
        if s.0 != t.0 || !var_eq(&s.1, &t.1) || !is_no_row(&s.1) {
            return false;
        }
        assert(x[i as int] == (s.0 as int, s.1.den()) && y[i + 1] == (t.0 as int, t.1.den()));
        i += 1;
    }
    assert(y =~= seq![(c.den().offset.words[0].0, Var::Dim(DimId(0)))] + x);
    proof {
        reveal(row_by_word);
    }
    true
}

/// `same_but_rows`, soundly.
fn check_same_but_rows(v: &ViewData, r: &ViewData) -> (ok: bool)
    ensures
        ok ==> v.rank == v.bounds@.len() && v.bounds@.len() > 0 && r.bounds@.len() > 0
            && same_but_rows(v.den(), r.den(), rows_of(*r)),
{
    let n = v.bounds.len();
    if n == 0 || v.rank != n as u64 || r.rank != n as u64 || r.bounds.len() != n
        || !r.guards.is_empty() {
        return false;
    }
    if !check_is_constant_linear(&r.bounds[0], r.bounds[0].constant as i128) {
        return false;
    }
    proof {
        reveal(ViewData::den);
    }
    let mut k: usize = 1;
    while k < n
        invariant
            1 <= k <= n,
            n == v.bounds@.len() && n == r.bounds@.len(),
            forall|j: int|
                1 <= j < k ==> v.bounds@[j].den() == (#[trigger] r.bounds@[j]).den()
                    && linear_dims_below(r.bounds@[j].den(), 0),
        decreases n - k,
    {
        if !linear_eq(&v.bounds[k], &r.bounds[k]) || !check_dims_below(&r.bounds[k], 0) {
            return false;
        }
        k += 1;
    }
    proof {
        reveal(same_but_rows);
    }
    true
}

/// The parameter of the one term of `l`, if `l` is `c` and one such term.
pub(crate) fn one_param(l: &LinearData, c: i64) -> (r: Option<u64>)
    ensures
        r matches Some(p) ==> l.den() == (Linear {
            constant: c as int,
            terms: seq![(1int, Var::Param(ParamId(p as nat)))],
            stride_terms: Seq::empty(),
        }),
{
    if l.constant != c || l.terms.len() != 1 || l.terms[0].0 != 1 || !l.stride_terms.is_empty() {
        return None;
    }
    match &l.terms[0].1 {
        VarData::Param(p) => {
            proof {
                assert(l.den().terms =~= seq![(1int, Var::Param(ParamId(p.0 as nat)))]);
                assert(l.den().stride_terms =~= Seq::<(DimId, ParamId)>::empty());
            }
            Some(p.0)
        },
        _ => None,
    }
}

/// The parameter that guard `g` holds word `w` below.
fn held_below(g: &AffineData, w: &WordData) -> (r: Option<u64>)
    ensures
        r matches Some(p) ==> g.den() == up_less(last_row(p as int), w.den()),
{
    if g.words.len() != 1 || g.words[0].0 != -1 || !word_eq(&g.words[0].1, w) {
        return None;
    }
    let r = one_param(&g.linear, -1);
    proof {
        assert(g.den().words =~= seq![(-1int, w.den())]);
    }
    r
}

/// The parameter that the guards of `v` hold `w` below, if they also hold it from 0 on.
fn find_held(v: &ViewData, w: &WordData) -> (r: Option<u64>)
    ensures
        r matches Some(p) ==> low_guarded(v.den(), w.den()) && up_guarded(
            v.den(),
            w.den(),
            last_row(p as int),
        ),
{
    let mut low = false;
    let mut up: Option<u64> = None;
    let mut g: usize = 0;
    proof {
        reveal(ViewData::den);
    }
    while g < v.guards.len()
        invariant
            g <= v.guards@.len(),
            v.den().guards == affines_den(v.guards@),
            low ==> low_guarded(v.den(), w.den()),
            up matches Some(p) ==> up_guarded(v.den(), w.den(), last_row(p as int)),
        decreases v.guards@.len() - g,
    {
        assert(v.den().guards[g as int] == v.guards@[g as int].den());
        if one_word_is(&v.guards[g], 0, 1, w) {
            low = true;
            assert(low_guarded(v.den(), w.den())) by {
                reveal(low_guarded);
            }
        }
        if let Some(p) = held_below(&v.guards[g], w) {
            up = Some(p);
            assert(up_guarded(v.den(), w.den(), last_row(p as int))) by {
                reveal(up_guarded);
            }
        }
        g += 1;
    }
    if low {
        up
    } else {
        None
    }
}

/// The largest that the plan lets parameter `p` grow; `None`: it has no such parameter.
pub(crate) fn limit_of(params: &Vec<(i64, i64)>, p: u64) -> (r: Option<i64>)
    ensures
        r matches Some(hi) ==> p < params@.len() && params@[p as int].1 == hi,
{
    if p < params.len() as u64 {
        Some(params[p as usize].1)
    } else {
        None
    }
}

/// Whether the rows that port `v` picks are among those of read `r`, of the same buffer.
fn check_picks(params: &Vec<(i64, i64)>, v: &ViewData, r: &ViewData) -> (ok: Result<
    (),
    ProgramMisfit,
>)
    ensures
        ok is Ok ==> exists|p: int| #[trigger]
            picks_rows_of(*v, *r, p) && at_most(params@, p, rows_of(*r)),
{
    if v.codec != r.codec || v.cells.len() != 1 || r.cells.len() != 1 || v.cells[0].buffer.0
        != r.cells[0].buffer.0 || !check_row_by_word(&v.cells[0], &r.cells[0]) {
        return Err(ProgramMisfit::CopyOtherCell);
    }
    if !check_same_but_rows(v, r) {
        return Err(ProgramMisfit::CopyOtherLengths);
    }
    let Some(p) = find_held(v, &v.cells[0].offset.words[0].1) else {
        return Err(ProgramMisfit::CopyRowUnguarded);
    };
    let (limit, rows) = (limit_of(params, p), r.bounds[0].constant);
    match limit {
        Some(limit) if limit <= rows => {},
        _ => return Err(ProgramMisfit::CopyPastRead { limit, rows }),
    }
    proof {
        assert(picks_rows_of(*v, *r, p as int)) by {
            reveal(picks_rows_of);
            reveal(ViewData::den);
        }
    }
    Ok(())
}

/// Whether the rows of output `v` are among those of write `r`, of the same buffer.
fn check_first_rows(params: &Vec<(i64, i64)>, v: &ViewData, r: &ViewData) -> (ok: Result<
    (),
    ProgramMisfit,
>)
    ensures
        ok is Ok ==> exists|p: int| #[trigger]
            first_rows_of(*v, *r, p) && at_most(params@, p, rows_of(*r)),
{
    if v.codec != r.codec || v.cells.len() != 1 || r.write_units.len() != 1 || !cell_eq(
        &v.cells[0],
        &r.write_units[0],
    ) || !v.cells[0].offset.words.is_empty() || !check_same_but_rows(v, r) {
        return Err(ProgramMisfit::CopyOtherWrite);
    }
    let Some(p) = one_param(&v.bounds[0], 0) else {
        return Err(ProgramMisfit::CopyOtherWrite);
    };
    let (limit, rows) = (limit_of(params, p), r.bounds[0].constant);
    match limit {
        Some(limit) if limit <= rows => {},
        _ => return Err(ProgramMisfit::CopyPastWrite { limit, rows }),
    }
    proof {
        assert(first_rows_of(*v, *r, p as int)) by {
            reveal(first_rows_of);
            reveal(ViewData::den);
        }
    }
    Ok(())
}

/// Whether the first cell of each list is in one buffer.
fn is_one_buffer(a: &Vec<CellData>, b: &Vec<CellData>) -> bool {
    !a.is_empty() && !b.is_empty() && a[0].buffer.0 == b[0].buffer.0
}

/// `port_named`, soundly. The reason is that of the last read of the port's buffer.
fn check_port_named(params: &Vec<(i64, i64)>, v: &ViewData, e: &EventData) -> (r: Result<
    (),
    ProgramMisfit,
>)
    ensures
        r is Ok ==> port_named(params@, *v, *e),
{
    let mut why = ProgramMisfit::CopyOtherBuffer;
    let mut i: usize = 0;
    while i < e.reads.len()
        invariant
            i <= e.reads@.len(),
        decreases e.reads@.len() - i,
    {
        if is_one_buffer(&v.cells, &e.reads[i].cells) {
            match check_picks(params, v, &e.reads[i]) {
                Ok(()) => {
                    assert(port_named(params@, *v, *e)) by {
                        reveal(port_named);
                    }
                    return Ok(());
                },
                Err(other) => why = other,
            }
        }
        i += 1;
    }
    Err(why)
}

/// `output_named`, soundly.
fn check_output_named(params: &Vec<(i64, i64)>, v: &ViewData, e: &EventData) -> (r: Result<
    (),
    ProgramMisfit,
>)
    ensures
        r is Ok ==> output_named(params@, *v, *e),
{
    let mut why = ProgramMisfit::CopyOtherWrite;
    let mut i: usize = 0;
    while i < e.writes.len()
        invariant
            i <= e.writes@.len(),
        decreases e.writes@.len() - i,
    {
        if is_one_buffer(&v.cells, &e.writes[i].write_units) {
            match check_first_rows(params, v, &e.writes[i]) {
                Ok(()) => {
                    assert(output_named(params@, *v, *e)) by {
                        reveal(output_named);
                    }
                    return Ok(());
                },
                Err(other) => why = other,
            }
        }
        i += 1;
    }
    Err(why)
}

/// Whether port `v` is the first rows of read `r`, of the same buffer.
fn check_first_read(params: &Vec<(i64, i64)>, v: &ViewData, r: &ViewData) -> (ok: Result<
    (),
    ProgramMisfit,
>)
    ensures
        ok is Ok ==> exists|p: int| #[trigger]
            first_read_of(*v, *r, p) && at_most(params@, p, rows_of(*r)),
{
    if v.codec != r.codec || v.cells.len() != 1 || r.cells.len() != 1 || !cell_eq(
        &v.cells[0],
        &r.cells[0],
    ) || !v.cells[0].offset.words.is_empty() {
        return Err(ProgramMisfit::CopyOtherCell);
    }
    if !check_same_but_rows(v, r) {
        return Err(ProgramMisfit::CopyOtherLengths);
    }
    let Some(p) = one_param(&v.bounds[0], 0) else {
        return Err(ProgramMisfit::CopyOtherLengths);
    };
    let (limit, rows) = (limit_of(params, p), r.bounds[0].constant);
    match limit {
        Some(limit) if limit <= rows => {},
        _ => return Err(ProgramMisfit::CopyPastRead { limit, rows }),
    }
    proof {
        assert(first_read_of(*v, *r, p as int)) by {
            reveal(first_read_of);
            reveal(ViewData::den);
        }
    }
    Ok(())
}

/// `plain_port_named`, soundly. The reason is that of the last read of the port's buffer.
fn check_plain_port_named(params: &Vec<(i64, i64)>, v: &ViewData, e: &EventData) -> (r: Result<
    (),
    ProgramMisfit,
>)
    ensures
        r is Ok ==> plain_port_named(params@, *v, *e),
{
    let mut why = ProgramMisfit::CopyOtherBuffer;
    let mut i: usize = 0;
    while i < e.reads.len()
        invariant
            i <= e.reads@.len(),
        decreases e.reads@.len() - i,
    {
        if is_one_buffer(&v.cells, &e.reads[i].cells) {
            match check_first_read(params, v, &e.reads[i]) {
                Ok(()) => {
                    assert(plain_port_named(params@, *v, *e)) by {
                        reveal(plain_port_named);
                    }
                    return Ok(());
                },
                Err(other) => why = other,
            }
        }
        i += 1;
    }
    Err(why)
}

/// `is_write`, soundly.
fn check_is_write(v: &ViewData, r: &ViewData) -> (ok: bool)
    ensures
        ok ==> is_write(*v, *r),
{
    if v.codec != r.codec || v.rank != r.rank || v.cells.len() != 1 || r.write_units.len() != 1
        || !cell_eq(&v.cells[0], &r.write_units[0]) || !v.cells[0].offset.words.is_empty()
        || !linears_eq(&v.bounds, &r.bounds) || !affines_eq(&v.guards, &r.guards) {
        return false;
    }
    proof {
        reveal(is_write);
        reveal(ViewData::den);
    }
    true
}

/// `output_written`, soundly.
fn check_output_written(v: &ViewData, e: &EventData) -> (ok: bool)
    ensures
        ok ==> output_written(*v, *e),
{
    let mut i: usize = 0;
    while i < e.writes.len()
        invariant
            i <= e.writes@.len(),
        decreases e.writes@.len() - i,
    {
        if check_is_write(v, &e.writes[i]) {
            proof {
                reveal(output_written);
            }
            return true;
        }
        i += 1;
    }
    false
}

/// Whether some word names the place of a cell of `v`.
fn is_placed_by_word(v: &ViewData) -> bool {
    let mut k: usize = 0;
    while k < v.cells.len()
        decreases v.cells@.len() - k,
    {
        if !v.cells[k].offset.words.is_empty() {
            return true;
        }
        k += 1;
    }
    false
}

/// `names_copy`, soundly, of a contract that launches `w`. Each end has two forms, and the view
/// itself says which one is asked: a port with a word in its place has rows that a table picks, and
/// an output with guards has to be a write as it stands.
fn check_names_copy(
    d: &DeploymentData,
    q: usize,
    c: &ContractData,
    w: &ProgramWire,
    (o, p): (usize, usize),
) -> (r: Result<(), ProgramMisfit>)
    requires
        q < d.plans@.len(),
        c.events@.len() == 1 && o < c.outputs@.len() && p < c.inputs@.len(),
    ensures
        r is Ok ==> names_copy(*d, q as int, *c, o as int, p as int),
{
    let params = &d.plans[q].frame.params;
    let (e, from, to) = (&c.events[0], &c.inputs[p], &c.outputs[o].view);
    if is_placed_by_word(&from.view) {
        check_port_named(params, &from.view, e)?;
    } else {
        check_plain_port_named(params, &from.view, e)?;
    }
    let guarded = !to.guards.is_empty();
    if !guarded {
        check_output_named(params, to, e)?;
    } else if !check_output_written(to, e) {
        return Err(ProgramMisfit::CopyOtherWrite);
    }
    check_words_named(params, &from.view, e)?;
    check_words_named(params, to, e)?;
    if guarded {
        check_outlasts(d, q, e, w, to)?;
    }
    if from.pin.is_some() || !from.members.words.is_empty() || !from.zero.is_empty()
        || !c.items.words.is_empty() {
        return Err(ProgramMisfit::CopyCountedByWord);
    }
    proof {
        reveal(names_copy);
    }
    Ok(())
}

/// `contract_names`, soundly.
fn check_contract_names(d: &DeploymentData, q: usize, c: &ContractData, w: &ProgramWire) -> (r:
    Result<(), ProgramMisfit>)
    requires
        q < d.plans@.len(),
    ensures
        r is Ok ==> contract_names(*d, q as int, *c),
{
    if c.events.len() != 1 {
        return Err(ProgramMisfit::NotOneLaunch);
    }
    let mut o: usize = 0;
    while o < c.outputs.len()
        invariant
            o <= c.outputs@.len() && c.events@.len() == 1 && q < d.plans@.len(),
            forall|j: int|
                0 <= j < o ==> ((#[trigger] c.outputs@[j]).source matches OperandData::Input(p)
                    ==> p < c.inputs@.len() && names_copy(*d, q as int, *c, j, p as int)),
        decreases c.outputs@.len() - o,
    {
        if let OperandData::Input(p) = &c.outputs[o].source {
            if *p >= c.inputs.len() as u64 {
                return Err(ProgramMisfit::CopyOtherBuffer);
            }
            check_names_copy(d, q, c, w, (o, *p as usize))?;
        }
        o += 1;
    }
    proof {
        reveal(contract_names);
    }
    Ok(())
}

/// `is_text_of`, decided.
fn has_text(ps: &[&ProgramWire], text: &[u8]) -> (r: bool)
    ensures
        r == is_text_of(ps@, text@),
{
    proof {
        reveal(is_text_of);
    }
    let mut i: usize = 0;
    while i < ps.len()
        invariant
            i <= ps@.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] ps@[j]).text_sha256@ != text@,
        decreases ps@.len() - i,
    {
        if same_bytes(ps[i].text_sha256.as_slice(), text) {
            proof {
                reveal(is_text_of);
            }
            return true;
        }
        i += 1;
    }
    false
}

/// `launches_one_of`, decided.
fn is_launching_one_of(ps: &[&ProgramWire], c: &ContractData) -> (r: bool)
    ensures
        r == launches_one_of(ps@, *c),
{
    proof {
        reveal(launches_one_of);
    }
    let mut j: usize = 0;
    while j < c.events.len()
        invariant
            j <= c.events@.len(),
            forall|i: int|
                0 <= i < j ==> !((#[trigger] c.events@[i]).launches@.len() == 1 && is_text_of(
                    ps@,
                    c.events@[i].launches@[0].digest@,
                )),
        decreases c.events@.len() - j,
    {
        let e = &c.events[j];
        if e.launches.len() == 1 && has_text(ps, e.launches[0].digest.as_slice()) {
            proof {
                reveal(launches_one_of);
                let _ = c.events@[j as int];
            }
            return true;
        }
        j += 1;
    }
    false
}

/// `unit_names`, soundly.
fn check_unit_names(d: &DeploymentData, ps: &[&ProgramWire], q: usize, u: usize) -> (r: Result<
    (),
    ProgramMisfit,
>)
    requires
        q < d.plans@.len() && u < d.plans@[q as int].units@.len(),
    ensures
        r is Ok ==> unit_names(*d, ps@, q as int, u as int),
{
    proof {
        reveal(unit_names);
    }
    let at = d.plans[q].units[u].contract.0;
    if at >= d.contracts.len() as u64 {
        return Err(ProgramMisfit::NoProgram);
    }
    let c = &d.contracts[at as usize];
    if !is_launching_one_of(ps, c) {
        return Ok(());
    }
    if !is_asking_program(d.devices.as_slice(), c) {
        return Err(ProgramMisfit::TextNotRun);
    }
    if c.events.len() != 1 || c.events[0].launches.len() != 1 {
        return Err(ProgramMisfit::NotOneLaunch);
    }
    let Some(i) = find_program(ps, c.events[0].launches[0].digest.as_slice()) else {
        return Err(ProgramMisfit::NoProgram);
    };
    check_contract_names(d, q, c, ps[i])
}

/// Whether `copies_named`.
///
/// # Errors
/// The first unit that copies through a program what its event does not name.
pub fn check_copies_named(d: &DeploymentData, ps: &[&ProgramWire]) -> (r: Result<
    (),
    ProgramMisfitAt,
>)
    ensures
        r is Ok ==> copies_named(*d, ps@),
{
    proof {
        reveal(unit_names);
    }
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|x: int, u: int|
                #![trigger d.plans@[x].units@[u]]
                0 <= x < q && 0 <= u < d.plans@[x].units@.len() ==> unit_names(*d, ps@, x, u),
        decreases d.plans@.len() - q,
    {
        proof {
            reveal(unit_names);
        }
        let mut u: usize = 0;
        while u < d.plans[q].units.len()
            invariant
                q < d.plans@.len(),
                u <= d.plans@[q as int].units@.len(),
                forall|y: int|
                    #![trigger d.plans@[q as int].units@[y]]
                    0 <= y < u ==> unit_names(*d, ps@, q as int, y),
            decreases d.plans@[q as int].units@.len() - u,
        {
            proof {
                reveal(unit_names);
            }
            if let Err(why) = check_unit_names(d, ps, q, u) {
                return Err(ProgramMisfitAt { plan: q, unit: u, why });
            }
            u += 1;
        }
        q += 1;
    }
    proof {
        reveal(copies_named);
    }
    Ok(())
}

} // verus!
