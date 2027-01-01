//! **Rows that a number chooses**: the entry of a table that a row number names, for a contract's
//! view with an index word and for a program's gather.
//!
//! A gather takes a number outside its table to the nearest entry. So what a proof needs of the
//! number is that it is known and inside (`lemma_row_taken`), whoever says it: a view's own
//! condition, a comparison that puts zeros elsewhere, or a table of constants.
//!
//! A view with an index word reads, once the word is known, the run of rows that all items share
//! and whose row is that word (`run_at`). So all that is said of such a run holds of it.
use crate::proofs::{array_places::ArrayIn, compose::ProgramLaunch};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{array_places::*, compose::*, ports::*, rows::*, words::*};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::{Linear, WordKind};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, Scalar};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- A gather
/// **An entry whose number is known and inside the table is that entry**, element by element.
/// `rest`: the index behind the first dimension.
pub proof fn lemma_row_taken(
    w: RunStart,
    x: HloValue,
    at: HloValue,
    to: Ty,
    c: int,
    u: int,
    rest: HloIndex,
)
    requires
        w.exact || !float_format(to.element),
        at.ty.shape.len() == 1 && x.ty.shape.len() > 0,
    ensures
        index_at(at, c, u) matches HloNum::Int(n) ==> 0 <= n < x.ty.shape[0] ==> (take_rows(
            w,
            x,
            at,
            to,
        ).at)(c, seq![u] + rest) == (x.at)(c, seq![n] + rest),
{
    let i = seq![u] + rest;
    assert(i.take(1) =~= seq![u]);
    assert(i.skip(1) =~= rest);
}

// ---------------------------------------------------------------- A run that a word chooses
/// Which operand of which body node.
pub ghost struct OperandOf {
    /// The node.
    pub node: int,
    /// The operand's place among its own.
    pub arg: int,
}

/// An item of one launch.
pub ghost struct LaunchItem {
    /// The launch.
    pub r: ProgramLaunch,
    /// The item.
    pub i: int,
}

/// An element of an item's row.
pub ghost struct ItemElement {
    /// The item.
    pub i: int,
    /// The element.
    pub e: int,
}

/// Item `i` has the numbers `first .. first + count` of the row that its word names, of an array
/// read as rows of `width` numbers. Its word is number `column` of row `i` of a table with
/// `words` words a row.
pub ghost struct PickedRun {
    /// The array.
    pub array: ArrayIn,
    /// The first column.
    pub first: int,
    /// Numbers of a whole row.
    pub width: int,
    /// How many an item has.
    pub count: nat,
    /// The table.
    pub table: ArrayIn,
    /// How a contract reads its words.
    pub kind: WordKind,
    /// The word's place in the item's row.
    pub column: int,
    /// Words of a row of the table.
    pub words: int,
}

/// The word of item `i`; none if a byte of it is missing.
#[verifier::opaque]
pub open spec fn word_of(at: PickedRun, m: Mem, args: Args, i: int) -> Option<int> {
    match element_bytes(m, at.table.begins(args), at.table.element, i * at.words + at.column) {
        Some(bs) => Some(decode_word(at.kind, bs)),
        None => None,
    }
}

/// The run of row `n`, which all items share.
// verus-lint: allow(no-new-open-spec): one run, which both halves of a port's proof name
pub open spec fn run_at(at: PickedRun, n: int) -> RowRun {
    RowRun {
        array: at.array,
        row: n,
        first: at.first,
        width: at.width,
        count: at.count,
        shared: true,
    }
}

/// How far the words may go.
pub ghost struct WordLimit {
    /// The view's conditions keep each word below this sum: a number, or one of the launch's
    /// parameters.
    pub below: Linear,
    /// The rows of the array.
    pub entries: int,
}

impl WordLimit {
    /// **In this launch the sum is no more than the array's rows.** A view does not say so: how far
    /// a parameter goes is the contract's to say, and the emitter's check of it is to show it.
    #[verifier::opaque]
    pub open spec fn fits(self, args: Args) -> bool {
        forall|i: int, e: int| #[trigger]
            eval_linear(args, point_of(i, e), self.below) matches Some(b) ==> b <= self.entries
    }
}

/// **Port `p` reads the run that its words choose**, each of them below the sum `below`. As
/// `stands_in`, but the row is the word's, and the view's conditions keep the word inside.
#[verifier::opaque]
pub open spec fn stands_picked(p: Port, rd: ByteReading, at: PickedRun, below: Linear) -> bool {
    let v = p.view;
    &&& p.zero.len() == 0 && v.rank == 3 && v.bounds.len() == 3
    &&& v.cells.len() == 1 && v.cells[0].buffer == at.array.buffer && v.cells[0].dtype.width
        == width(at.array.element)
    &&& v.codec == (rd.codec)(at.array.element)
    &&& forall|m: Mem, args: Args, i: int| #[trigger] member_count(m, args, p, i) == 1
    &&& forall|args: Args, pt: Point|
        pt.len() >= 2 ==> (#[trigger] eval_linear(args, pt, v.bounds[2])) == Some(at.count as int)
    &&& forall|args: Args, pt: Point| (#[trigger] eval_linear(args, pt, v.lane)) == Some(0int)
    &&& forall|m: Mem, args: Args, i: int, e: int|
        0 <= e < at.count && in_items(v, args, point_of(i, e)) && #[trigger] guards_hold(
            m,
            args,
            point_of(i, e),
            v.guards,
        ) ==> (word_of(at, m, args, i) matches Some(n) && 0 <= n && (eval_linear(
            args,
            point_of(i, e),
            below,
        ) matches Some(b) && n < b) && eval_affine(m, args, point_of(i, e), v.cells[0].offset)
            == Some(at.array.start + number_at(run_at(at, n), i, e) * width(at.array.element)))
}

/// An element that is there has its point in the view.
pub(crate) proof fn lemma_element_point(cx: CodecEnv, m: Mem, args: Args, p: Port, of: ItemElement)
    requires
        p.view.rank == 3 && p.view.bounds.len() == 3,
        elem_at(cx, m, args, p, of.i, 0, of.e) is Some,
    ensures
        elem_point(m, args, p.view, of.i, 0, of.e) == Some(point_of(of.i, of.e)),
        guards_hold(m, args, point_of(of.i, of.e), p.view.guards),
        in_items(p.view, args, point_of(of.i, of.e)),
{
    let (v, pt) = (p.view, point_of(of.i, of.e));
    assert(elem_point(m, args, v, of.i, 0, of.e) == Some(pt) && point_ok(m, args, v, pt)) by {
        reveal(elem_point);
        reveal_with_fuel(first_point, 1);
    }
    assert(eval_linear(args, pt, v.bounds[0]) is Some);
}

/// At a point of the view the word is inside, and the cell has the number of the word's row.
pub(crate) proof fn lemma_picked_cell(
    rd: ByteReading,
    m: Mem,
    args: Args,
    p: Port,
    at: PickedRun,
    limit: WordLimit,
    of: ItemElement,
)
    requires
        stands_picked(p, rd, at, limit.below) && limit.fits(args),
        args.base.contains_key(at.array.buffer),
        0 <= of.e < at.count,
        guards_hold(m, args, point_of(of.i, of.e), p.view.guards),
        in_items(p.view, args, point_of(of.i, of.e)),
    ensures
        p.view.cells.len() == 1,
        word_of(at, m, args, of.i) matches Some(n) && 0 <= n < limit.entries && cell_value(
            m,
            args,
            point_of(of.i, of.e),
            p.view.cells[0],
        ) == bytes_in(run_at(at, n), m, args, of.i, of.e),
{
    reveal(stands_picked);
    reveal(WordLimit::fits);
    let (c, pt) = (p.view.cells[0], point_of(of.i, of.e));
    let n = word_of(at, m, args, of.i)->0;
    let place = number_at(run_at(at, n), of.i, of.e) * width(at.array.element);
    assert(eval_affine(m, args, pt, c.offset) == Some(at.array.start + place));
    assert(cell_addr(m, args, pt, c) == Some(addr_plus(at.array.begins(args), place)));
}

/// What one element says that is there: its word is inside, and it is the run's number.
proof fn lemma_picked_element(
    rd: ByteReading,
    m: Mem,
    args: Args,
    p: Port,
    at: PickedRun,
    limit: WordLimit,
    of: ItemElement,
)
    requires
        stands_picked(p, rd, at, limit.below) && limit.fits(args),
        args.base.contains_key(at.array.buffer),
        0 <= of.e < at.count,
        elem_at(rd.codecs, m, args, p, of.i, 0, of.e) is Some,
    ensures
        word_of(at, m, args, of.i) matches Some(n) && 0 <= n < limit.entries && elem_at(
            rd.codecs,
            m,
            args,
            p,
            of.i,
            0,
            of.e,
        ) == match bytes_in(run_at(at, n), m, args, of.i, of.e) {
            Some(bs) => Some((rd.codecs.decode)((rd.codec)(at.array.element), 0, seq![bs])),
            None => None,
        },
{
    let (v, pt) = (p.view, point_of(of.i, of.e));
    assert(v.rank == 3 && v.bounds.len() == 3 && p.zero.len() == 0 && eval_linear(args, pt, v.lane)
        == Some(0int) && v.codec == (rd.codec)(at.array.element)) by {
        reveal(stands_picked);
    }
    lemma_element_point(rd.codecs, m, args, p, of);
    lemma_picked_cell(rd, m, args, p, at, limit, of);
    assert(!zero_at(m, args, p, pt));
    lemma_one_cell(rd.codecs, m, args, v, pt);
}

/// The numbers of item `i` are there and are numbers, where the port has a tensor of them.
proof fn lemma_picked_known(
    rd: ByteReading,
    m: Mem,
    args: Args,
    p: Port,
    at: PickedRun,
    limit: WordLimit,
    i: int,
)
    requires
        stands_picked(p, rd, at, limit.below) && limit.fits(args),
        at.count > 0,
        args.base.contains_key(at.array.buffer),
        member_len(args, p.view, i, 0) == at.count,
        member_tensor(rd.codecs, m, args, p, i, 0) is Some,
    ensures
        word_of(at, m, args, i) matches Some(n) && 0 <= n < limit.entries && run_known(
            rd,
            run_at(at, n),
            m,
            args,
            i,
        ) && member_tensor(rd.codecs, m, args, p, i, 0) == Some(
            run_of(rd, run_at(at, n), m, args, i),
        ),
{
    let cx = rd.codecs;
    let one = member_tensor(cx, m, args, p, i, 0);
    assert(elem_at(cx, m, args, p, i, 0, 0) matches Some(Scalar::Finite(_)));
    lemma_picked_element(rd, m, args, p, at, limit, ItemElement { i, e: 0 });
    let run = run_at(at, word_of(at, m, args, i)->0);
    assert forall|e: int| 0 <= e < at.count implies (#[trigger] bytes_in(
        run,
        m,
        args,
        i,
        e,
    )) is Some && float_of(rd, run.array.element, bytes_in(run, m, args, i, e)->0) == HloNum::Real(
        one->0[e],
    ) by {
        assert(elem_at(cx, m, args, p, i, 0, e) matches Some(Scalar::Finite(_)));
        lemma_picked_element(rd, m, args, p, at, limit, ItemElement { i, e });
    }
    reveal(run_known);
    reveal(run_of);
    assert(one->0 =~= run_of(rd, run, m, args, i));
}

/// **What the contract has of the port**: item `i`'s one tensor, the numbers of the row that its
/// word names, which is a row of the array.
pub proof fn lemma_picked_reads(
    rd: ByteReading,
    m: Mem,
    args: Args,
    p: Port,
    at: PickedRun,
    limit: WordLimit,
    i: int,
)
    requires
        stands_picked(p, rd, at, limit.below) && limit.fits(args),
        at.count > 0,
        args.base.contains_key(at.array.buffer),
        port_tensors(rd.codecs, m, args, p, i) is Some,
    ensures
        word_of(at, m, args, i) matches Some(n) && 0 <= n < limit.entries && run_known(
            rd,
            run_at(at, n),
            m,
            args,
            i,
        ) && port_tensors(rd.codecs, m, args, p, i) == Some(
            seq![run_of(rd, run_at(at, n), m, args, i)],
        ),
{
    assert(member_count(m, args, p, i) == 1 && member_len(args, p.view, i, 0) == at.count) by {
        reveal(stands_picked);
        assert(seq![i, 0int].len() == 2);
    }
    let one = member_tensor(rd.codecs, m, args, p, i, 0);
    assert(one is Some);
    lemma_picked_known(rd, m, args, p, at, limit, i);
    assert(port_tensors(rd.codecs, m, args, p, i)->0 =~= seq![one->0]);
}

// ---------------------------------------------------------------- The program's side
/// **The gather's row numbers are the contract's words**: a value of one integer an item, made of
/// the table's numbers and taken to an i32, has the word, where the word is a row of the array.
pub proof fn lemma_words_taken(
    u: Lowered,
    at: PickedRun,
    x: HloMeaning,
    c: int,
    rows: u64,
    r: ProgramLaunch,
    i: int,
)
    requires
        u.happened(r) && 0 <= i < rows,
        word_in(at.table.element) == Some(at.kind),
        numbers_of(x, u, at.table, c, seq![rows], |j: HloIndex| j[0] * at.words + at.column),
        word_of(at, r.m0, r.args, i) matches Some(n) && 0 <= n <= i32::MAX,
    ensures
        converted(index_at(x(u.start(r)), c, i), Element::I32) == HloNum::Int(
            word_of(at, r.m0, r.args, i)->0,
        ),
{
    let v = x(u.start(r));
    assert(inside(seq![rows], seq![i])) by {
        reveal(inside);
    }
    assert(index_at(v, c, i) == number_in(at.table, u, r, i * at.words + at.column)) by {
        reveal(numbers_of);
        assert(seq![i][0] == i);
    }
    reveal(word_of);
    let bytes = element_bytes(
        r.m0,
        at.table.begins(r.args),
        at.table.element,
        i * at.words + at.column,
    );
    lemma_word_is_element(u.rd, at.table.element, at.kind, bytes->0);
    reveal(converted);
}

/// **A row of the gather is the row that the number names**, of a value with all rows of the array.
pub proof fn lemma_picked_row(
    u: Lowered,
    at: PickedRun,
    x: HloMeaning,
    numbers: HloMeaning,
    all: PlacedNumbers,
    r: ProgramLaunch,
    of: ItemElement,
)
    requires
        u.happened(r) && numbers_of(x, u, all.array, all.chip, all.shape, all.place),
        all.shape.len() == 2 && 0 <= of.e < all.shape[1],
        numbers(u.start(r)).ty.shape.len() == 1,
        index_at(numbers(u.start(r)), all.chip, of.i) matches HloNum::Int(n) && 0 <= n
            < all.shape[0],
    ensures
        forall|to: Ty|
            cell(
                #[trigger] take_rows(u.start(r), x(u.start(r)), numbers(u.start(r)), to),
                all.chip,
                of.i,
                of.e,
            ) == number_in(
                all.array,
                u,
                r,
                (all.place)(seq![index_at(numbers(u.start(r)), all.chip, of.i)->Int_0, of.e]),
            ),
{
    let (i, k) = (of.i, of.e);
    let (w, v, at_value) = (u.start(r), x(u.start(r)), numbers(u.start(r)));
    let n = index_at(at_value, all.chip, i)->Int_0;
    assert(w.exact) by {
        reveal(world);
    }
    assert(v.ty.shape == all.shape) by {
        reveal(numbers_of);
    }
    assert(inside(all.shape, seq![n, k])) by {
        reveal(inside);
    }
    assert((v.at)(all.chip, seq![n, k]) == number_in(all.array, u, r, (all.place)(seq![n, k]))) by {
        reveal(numbers_of);
    }
    assert(seq![i] + seq![k] =~= seq![i, k] && seq![n] + seq![k] =~= seq![n, k]);
    assert forall|to: Ty|
        cell(#[trigger] take_rows(w, v, at_value, to), all.chip, i, k) == number_in(
            all.array,
            u,
            r,
            (all.place)(seq![n, k]),
        ) by {
        lemma_row_taken(w, v, at_value, to, all.chip, i, seq![k]);
    }
}

/// Operand `a` of node `b` is port `p`, whose words choose rows of the array.
#[verifier::opaque]
pub open spec fn operand_picks(
    u: Lowered,
    of: OperandOf,
    p: nat,
    at: PickedRun,
    limit: WordLimit,
) -> bool {
    let (b, a) = (of.node, of.arg);
    &&& 0 <= b < u.k.body.len() && 0 <= a < u.k.body[b].args.len() && u.k.body[b].args[a]
        == Operand::Input(p) && p < u.k.inputs.len()
    &&& u.rd.codecs == u.sem.codecs && at.count > 0 && has_numbers(u.rd, at.array.element)
    &&& stands_picked(u.k.inputs[p as int], u.rd, at, limit.below)
    &&& forall|r: ProgramLaunch, i: int| #[trigger]
        u.item(r, i) && u.happened(r) ==> r.args.base.contains_key(at.array.buffer) && limit.fits(
            r.args,
        )
}

/// Value `x` has for item `i` the numbers of the row that its word names.
#[verifier::opaque]
pub open spec fn shows_picked(
    u: Lowered,
    at: PickedRun,
    entries: int,
    x: HloMeaning,
    c: int,
) -> bool {
    forall|r: ProgramLaunch, i: int| #[trigger]
        u.item(r, i) && u.happened(r) ==> x(u.start(r)).ty.element == at.array.element && x(
            u.start(r),
        ).ty.shape.len() == 2 && x(u.start(r)).ty.shape[1] == at.count && (word_of(
            at,
            r.m0,
            r.args,
            i,
        ) matches Some(n) ==> 0 <= n < entries ==> forall|e: int|
            0 <= e < at.count ==> #[trigger] cell(x(u.start(r)), c, i, e) == number_in(
                at.array,
                u,
                r,
                number_at(run_at(at, n), i, e),
            ))
}

/// **Rows that words choose are the operand**: `x` has a row for each item, that of its word.
pub proof fn lemma_port_picked(
    u: Lowered,
    of: OperandOf,
    p: nat,
    at: PickedRun,
    limit: WordLimit,
    x: HloMeaning,
)
    requires
        operand_picks(u, of, p, at, limit),
        shows_picked(u, at, limit.entries, x, u.nodes[of.node].chip),
    ensures
        u.operand_is(of.node, of.arg, OperandMeaning::Rows(x)),
{
    reveal(tensors_at);
    let (b, a) = (of.node, of.arg);
    reveal(Lowered::operand_is);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && #[trigger] u.nodes_known(r, i, b) implies {
        let ins = item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0;
        let t = tensor_of(OperandMeaning::Rows(x), u.start(r), u.nodes[b].chip, i);
        t is Some && operand_vals(u.k, u.unit(r), ins, i, u.k.body[b].args[a]) == seq![t->0]
    } by {
        lemma_item_picked(u, of, p, at, limit, x, LaunchItem { r, i });
        reveal(tensor_of);
    }
}

/// The same for one item: what the contract has of the operand is the value's row.
proof fn lemma_item_picked(
    u: Lowered,
    of: OperandOf,
    p: nat,
    at: PickedRun,
    limit: WordLimit,
    x: HloMeaning,
    it: LaunchItem,
)
    requires
        operand_picks(u, of, p, at, limit),
        shows_picked(u, at, limit.entries, x, u.nodes[of.node].chip),
        u.happened(it.r) && u.item(it.r, it.i),
    ensures
        is_row(x(u.start(it.r)), u.nodes[of.node].chip, it.i),
        operand_vals(
            u.k,
            u.unit(it.r),
            item_inputs(u.sem.codecs, it.r.m0, it.r.args, u.k, it.i)->0,
            it.i,
            u.k.body[of.node].args[of.arg],
        ) == seq![row_of(x(u.start(it.r)), u.nodes[of.node].chip, it.i)],
{
    let (r, i) = (it.r, it.i);
    let c = u.nodes[of.node].chip;
    let v = x(u.start(r));
    reveal(operand_picks);
    let port = u.k.inputs[p as int];
    assert(port_tensors(u.rd.codecs, r.m0, r.args, port, i) is Some);
    lemma_picked_reads(u.rd, r.m0, r.args, port, at, limit, i);
    let run = run_at(at, word_of(at, r.m0, r.args, i)->0);
    assert(v.ty.element == at.array.element && v.ty.shape.len() == 2 && v.ty.shape[1] == at.count
        && forall|e: int|
        0 <= e < at.count ==> #[trigger] cell(v, c, i, e) == number_in(
            at.array,
            u,
            r,
            number_at(run, i, e),
        )) by {
        reveal(shows_picked);
    }
    lemma_cells_are_run(u, run, v, c, it);
}

/// A row whose elements are the run's numbers is the run's row.
pub(crate) proof fn lemma_cells_are_run(
    u: Lowered,
    run: RowRun,
    v: HloValue,
    c: int,
    it: LaunchItem,
)
    requires
        has_numbers(u.rd, run.array.element) && v.ty.element == run.array.element,
        v.ty.shape.len() == 2 && v.ty.shape[1] == run.count,
        run_known(u.rd, run, it.r.m0, it.r.args, it.i),
        forall|e: int|
            0 <= e < run.count ==> #[trigger] cell(v, c, it.i, e) == number_in(
                run.array,
                u,
                it.r,
                number_at(run, it.i, e),
            ),
    ensures
        is_row(v, c, it.i),
        row_of(v, c, it.i) == run_of(u.rd, run, it.r.m0, it.r.args, it.i),
{
    let (r, i) = (it.r, it.i);
    assert forall|e: int| 0 <= e < run.count implies is_known(
        v.ty.element,
        #[trigger] cell(v, c, i, e),
    ) && real_of(cell(v, c, i, e)) == run_of(u.rd, run, r.m0, r.args, i)[e] by {
        reveal(run_known);
        reveal(run_of);
        assert(bytes_in(run, r.m0, r.args, i, e) is Some);
        lemma_known_number(u.rd, run.array.element, bytes_in(run, r.m0, r.args, i, e)->0);
    }
    reveal(is_row);
    assert(row_of(v, c, i) =~= run_of(u.rd, run, r.m0, r.args, i)) by {
        reveal(row_of);
        reveal(run_of);
    }
}

} // verus!
