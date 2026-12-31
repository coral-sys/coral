//! **Which bytes each event names, and that no two events race.**
//!
//! `lemma_flat` and `lemma_words` give the bytes of the two forms of view that the contracts use;
//! `lemma_named` gives those of each event, by place. Two events that share a byte, one of them
//! writing it, are always next to each other in one chain, and one wait of the logs orders them
//! (`lemma_waits`): 0 before 1 before 4, 2 before 3 before 4, 4 before 5 before 6.
#[cfg(verus_keep_ghost)]
use crate::model::*;
#[cfg(verus_keep_ghost)]
use crate::facts::*;
use crate::plans::*;
#[cfg(verus_keep_ghost)]
use crate::ran::*;
use crate::run::*;
#[cfg(verus_keep_ghost)]
use crate::trace::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Terms
/// The request slot of `args` is 0, or the value has no part.
pub open spec fn at_first_buffer_part(args: Args, part: BlockPart) -> bool {
    part is Whole || (args.ints.contains_key(ParamId(3)) && args.ints[ParamId(3)] == 0)
}

/// `l` is the number `v` at every point.
pub open spec fn is_num(args: Args, l: Linear, v: int) -> bool {
    forall|pt: Point| #[trigger] eval_linear(args, pt, l) == Some(v)
}

pub proof fn lemma_num(args: Args, c: int)
    ensures
        is_num(args, num(c), c),
{
}

pub proof fn lemma_param_term_value(args: Args, p: nat)
    requires
        args.ints.contains_key(ParamId(p)),
    ensures
        is_num(args, par(p), args.ints[ParamId(p)]),
{
    assert forall|pt: Point| #[trigger]
        eval_linear(args, pt, par(p)) == Some(args.ints[ParamId(p)]) by {
        reveal_with_fuel(sum_terms, 2);
    }
}

/// Terms one after the other: the sums add up.
proof fn lemma_append(args: Args, pt: Point, a: Seq<(int, Var)>, b: Seq<(int, Var)>, n: nat)
    requires
        n <= b.len() && sum_terms(args, pt, a, a.len()) is Some && sum_terms(
            args,
            pt,
            b,
            n,
        ) is Some,
    ensures
        sum_terms(args, pt, a + b, a.len() + n) == Some(
            sum_terms(args, pt, a, a.len())->0 + sum_terms(args, pt, b, n)->0,
        ),
    decreases n,
{
    if n == 0 {
        lemma_same_terms(args, pt, a, a + b, a.len());
    } else {
        lemma_append(args, pt, a, b, (n - 1) as nat);
        assert((a + b)[a.len() + n - 1] == b[n - 1]);
    }
}

proof fn lemma_same_terms(args: Args, pt: Point, a: Seq<(int, Var)>, c: Seq<(int, Var)>, n: nat)
    requires
        n <= a.len() && n <= c.len() && forall|i: int| 0 <= i < n ==> a[i] == c[i],
    ensures
        sum_terms(args, pt, a, n) == sum_terms(args, pt, c, n),
    decreases n,
{
    if n > 0 {
        lemma_same_terms(args, pt, a, c, (n - 1) as nat);
    }
}

/// At request slot 0, or without a part, the part starts at the first byte.
proof fn lemma_part_zero(args: Args, pt: Point, part: BlockPart)
    requires
        at_first_buffer_part(args, part),
    ensures
        sum_terms(args, pt, part_terms(part), part_terms(part).len()) == Some(0int),
{
    reveal_with_fuel(sum_terms, 3);
}

/// A number's place in the first member of the first item.
proof fn lemma_form_place(args: Args, pt: Point, form: BlockForm)
    requires
        pt.len() == 3 && pt[0] == 0 && pt[1] == 0,
    ensures
        sum_terms(args, pt, form_terms(form), form_terms(form).len()) == Some(4 * pt[2]),
{
    let ts = form_terms(form);
    let n = ts.len();
    reveal_with_fuel(sum_terms, 1);
    assert(var_val(args, pt, dim(0)) == Some(0int) && var_val(args, pt, dim(1)) == Some(0int)
        && var_val(args, pt, dim(2)) == Some(pt[2]));
    assert(ts[n - 1] == (4int, dim(2)));
    assert(sum_terms(args, pt, ts, 0) == Some(0int));
    if n == 2 {
        assert(ts[0] == (4int, dim(1)) || ts[0] == (8int, dim(0)));
        assert(sum_terms(args, pt, ts, 1) == Some(0int));
    }
    assert(sum_terms(args, pt, ts, (n - 1) as nat) == Some(0int));
}

/// Terms `ts`, then those of a part, as an offset.
pub proof fn lemma_offset(m: Mem, args: Args, pt: Point, ts: Seq<(int, Var)>, part: BlockPart)
    requires
        at_first_buffer_part(args, part) && sum_terms(args, pt, ts, ts.len()) is Some,
    ensures
        eval_affine(m, args, pt, plain(lin(0, ts + part_terms(part)))) == sum_terms(
            args,
            pt,
            ts,
            ts.len(),
        ),
{
    let ps = part_terms(part);
    lemma_part_zero(args, pt, part);
    lemma_append(args, pt, ts, ps, ps.len());
    assert((ts + ps).len() == ts.len() + ps.len());
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
}

/// The offset of a byte of a flat view.
proof fn lemma_flat_offset(m: Mem, args: Args, part: BlockPart, pt: Point)
    requires
        at_first_buffer_part(args, part) && pt.len() == 1,
    ensures
        eval_affine(m, args, pt, plain(lin(0, seq![(1int, dim(0))] + part_terms(part)))) == Some(
            pt[0],
        ),
{
    reveal_with_fuel(sum_terms, 2);
    lemma_offset(m, args, pt, seq![(1int, dim(0))], part);
}

/// The offset of a number of the first member of the first item.
pub proof fn lemma_words_offset(m: Mem, args: Args, form: BlockForm, part: BlockPart, pt: Point)
    requires
        at_first_buffer_part(args, part) && pt.len() == 3 && pt[0] == 0 && pt[1] == 0,
    ensures
        eval_affine(m, args, pt, plain(lin(0, form_terms(form) + part_terms(part)))) == Some(
            4 * pt[2],
        ),
{
    lemma_form_place(args, pt, form);
    lemma_offset(m, args, pt, form_terms(form), part);
}

// ---------------------------------------------------------------- The bytes of a view
/// **A flat view names its `n` bytes**, and writes them if it is written. It reads no index word.
pub proof fn lemma_flat(m: Mem, args: Args, b: nat, part: BlockPart, n: int, written: bool)
    requires
        at_first_buffer_part(args, part) && args.base.contains_key(BufferId(b)) && 0 <= n,
    ensures
        view_footprint(m, args, flat(b, part, n, written)) =~= byte_range(
            args.base[BufferId(b)],
            n as nat,
        ),
        written ==> view_write_bytes(m, args, flat(b, part, n, written)) =~= byte_range(
            args.base[BufferId(b)],
            n as nat,
        ),
        view_index_words(args, flat(b, part, n, written)) =~= ISet::<Addr>::empty(),
{
    let (v, a) = (flat(b, part, n, written), args.base[BufferId(b)]);
    let c = v.cells[0];
    lemma_num(args, n);
    assert forall|pt: Point| #[trigger] in_box(args, pt, v.rank, v.bounds) implies pt.len() == 1
        && 0 <= pt[0] < n && cell_bytes(m, args, pt, c) == byte_range(addr_plus(a, pt[0]), 1) by {
        assert(eval_linear(args, pt, v.bounds[0]) == Some(n));
        lemma_flat_offset(m, args, part, pt);
    }
    assert forall|x: Addr| #[trigger] byte_range(a, n as nat).contains(x) implies exists|pt: Point|
     #[trigger]
        in_box(args, pt, v.rank, v.bounds) && point_ok(m, args, v, pt) && cells_bytes(
            m,
            args,
            pt,
            v.cells,
        ).contains(x) by {
        let pt = seq![x.offset - a.offset];
        assert(in_box(args, pt, v.rank, v.bounds)) by {
            assert forall|k: int|
                #![trigger eval_linear(args, pt, v.bounds[k])]
                0 <= k < 1 implies eval_linear(args, pt, v.bounds[k]) == Some(n) && 0 <= pt[k]
                < n by {}
        }
        assert(cell_bytes(m, args, pt, v.cells[0]).contains(x));
    }
    assert(forall|pt: Point| #![auto] guards_reads(args, pt, v.guards) =~= ISet::<Addr>::empty());
    assert(c.offset.words.len() == 0);
}

/// A point of a value's box is a number of the one member, and its cell is the number's four bytes.
proof fn lemma_words_cell(
    m: Mem,
    args: Args,
    b: nat,
    bounds: (Linear, Linear, int),
    counts: int,
    form: BlockForm,
    part: BlockPart,
    pt: Point,
)
    requires
        at_first_buffer_part(args, part) && args.base.contains_key(BufferId(b)) && 0 <= bounds.2,
        is_num(args, bounds.0, 1) && is_num(args, bounds.1, counts) && 0 <= counts <= 1,
    ensures
        in_box(args, pt, 3, words_view(b, bounds, form, part).bounds) <==> counts == 1 && pt.len()
            == 3 && pt[0] == 0 && pt[1] == 0 && 0 <= pt[2] < bounds.2,
        pt.len() == 3 && pt[0] == 0 && pt[1] == 0 ==> cell_bytes(
            m,
            args,
            pt,
            words_view(b, bounds, form, part).cells[0],
        ) == byte_range(addr_plus(args.base[BufferId(b)], 4 * pt[2]), 4),
{
    let v = words_view(b, bounds, form, part);
    lemma_num(args, bounds.2);
    assert(eval_linear(args, pt, v.bounds[0]) == Some(1int) && eval_linear(args, pt, v.bounds[1])
        == Some(counts) && eval_linear(args, pt, v.bounds[2]) == Some(bounds.2));
    if pt.len() == 3 && pt[0] == 0 && pt[1] == 0 {
        lemma_words_offset(m, args, form, part, pt);
    }
}

/// How many bytes a value of at most one member has.
proof fn lemma_words_len(len: int, counts: int)
    requires
        0 <= counts <= 1,
    ensures
        4 * len * counts == if counts == 0 {
            0
        } else {
            4 * len
        },
{
    if counts == 0 {
        assert(4 * len * 0 == 0);
    } else {
        assert(4 * len * 1 == 4 * len);
    }
}

/// The number that byte `x` of a value of one member is of.
proof fn lemma_words_reach(
    m: Mem,
    args: Args,
    b: nat,
    bounds: (Linear, Linear, int),
    form: BlockForm,
    part: BlockPart,
    x: Addr,
) -> (pt: Point)
    requires
        at_first_buffer_part(args, part) && args.base.contains_key(BufferId(b)) && 0 <= bounds.2,
        is_num(args, bounds.0, 1) && is_num(args, bounds.1, 1),
        byte_range(args.base[BufferId(b)], (4 * bounds.2) as nat).contains(x),
    ensures
        in_box(args, pt, 3, words_view(b, bounds, form, part).bounds),
        cell_bytes(m, args, pt, words_view(b, bounds, form, part).cells[0]).contains(x),
{
    let e = (x.offset - args.base[BufferId(b)].offset) / 4;
    let pt = seq![0int, 0, e];
    assert(0 <= e < bounds.2 && 4 * e <= x.offset - args.base[BufferId(b)].offset < 4 * e + 4);
    lemma_words_cell(m, args, b, bounds, 1, form, part, pt);
    pt
}

/// **A value of at most one member names its bytes**: four for each number.
proof fn lemma_words_read(
    m: Mem,
    args: Args,
    b: nat,
    bounds: (Linear, Linear, int),
    counts: int,
    form: BlockForm,
    part: BlockPart,
)
    requires
        at_first_buffer_part(args, part) && args.base.contains_key(BufferId(b)) && 0 <= bounds.2,
        is_num(args, bounds.0, 1) && is_num(args, bounds.1, counts) && 0 <= counts <= 1,
    ensures
        view_footprint(m, args, words_view(b, bounds, form, part)) =~= byte_range(
            args.base[BufferId(b)],
            (4 * bounds.2 * counts) as nat,
        ),
{
    let (v, a) = (words_view(b, bounds, form, part), args.base[BufferId(b)]);
    let (got, want) = (view_footprint(m, args, v), byte_range(a, (4 * bounds.2 * counts) as nat));
    lemma_words_len(bounds.2, counts);
    assert(v.guards.len() == 0 && v.cells.len() == 1 && v.write_units.len() == 0
        && v.cells[0].offset.words.len() == 0);
    assert forall|x: Addr| got.contains(x) <==> want.contains(x) by {
        if got.contains(x) {
            let pt = choose|pt: Point| #[trigger]
                in_box(args, pt, 3, v.bounds) && cell_bytes(m, args, pt, v.cells[0]).contains(x);
            lemma_words_cell(m, args, b, bounds, counts, form, part, pt);
        }
        if want.contains(x) {
            let pt = lemma_words_reach(m, args, b, bounds, form, part, x);
            assert(cells_bytes(m, args, pt, v.cells).contains(x));
        }
    }
}

/// **And writes them**, when it is written. It reads no index word.
proof fn lemma_words_written(
    m: Mem,
    args: Args,
    b: nat,
    bounds: (Linear, Linear, int),
    counts: int,
    form: BlockForm,
    part: BlockPart,
)
    requires
        at_first_buffer_part(args, part) && args.base.contains_key(BufferId(b)) && 0 <= bounds.2,
        is_num(args, bounds.0, 1) && is_num(args, bounds.1, counts) && 0 <= counts <= 1,
    ensures
        view_write_bytes(m, args, as_written(words_view(b, bounds, form, part))) =~= byte_range(
            args.base[BufferId(b)],
            (4 * bounds.2 * counts) as nat,
        ),
        view_index_words(args, as_written(words_view(b, bounds, form, part))) =~= ISet::<
            Addr,
        >::empty(),
{
    let (w, a) = (as_written(words_view(b, bounds, form, part)), args.base[BufferId(b)]);
    let (got, want) = (view_write_bytes(m, args, w), byte_range(a, (4 * bounds.2 * counts) as nat));
    lemma_words_len(bounds.2, counts);
    assert(w.guards.len() == 0 && w.write_units.len() == 1 && w.cells.len() == 1
        && w.cells[0].offset.words.len() == 0 && w.write_units[0] == w.cells[0]);
    assert forall|x: Addr| got.contains(x) <==> want.contains(x) by {
        if got.contains(x) {
            let pt = choose|pt: Point| #[trigger]
                point_ok(m, args, w, pt) && cells_bytes(m, args, pt, w.write_units).contains(x);
            lemma_words_cell(m, args, b, bounds, counts, form, part, pt);
        }
        if want.contains(x) {
            let pt = lemma_words_reach(m, args, b, bounds, form, part, x);
            assert(point_ok(m, args, w, pt));
            assert(cells_bytes(m, args, pt, w.write_units).contains(x));
        }
    }
}

/// `lemma_words_read` and `lemma_words_written` together.
pub proof fn lemma_words(
    m: Mem,
    args: Args,
    b: nat,
    bounds: (Linear, Linear, int),
    counts: int,
    form: BlockForm,
    part: BlockPart,
)
    requires
        at_first_buffer_part(args, part) && args.base.contains_key(BufferId(b)) && 0 <= bounds.2,
        is_num(args, bounds.0, 1) && is_num(args, bounds.1, counts) && 0 <= counts <= 1,
    ensures
        view_footprint(m, args, words_view(b, bounds, form, part)) =~= byte_range(
            args.base[BufferId(b)],
            (4 * bounds.2 * counts) as nat,
        ),
        view_write_bytes(m, args, as_written(words_view(b, bounds, form, part))) =~= byte_range(
            args.base[BufferId(b)],
            (4 * bounds.2 * counts) as nat,
        ),
        view_index_words(args, as_written(words_view(b, bounds, form, part))) =~= ISet::<
            Addr,
        >::empty(),
{
    lemma_words_read(m, args, b, bounds, counts, form, part);
    lemma_words_written(m, args, b, bounds, counts, form, part);
}

// ---------------------------------------------------------------- The bytes of an event
/// Event `j` reads place `i`, by its contract. An upload does, though it loads nothing.
pub open spec fn reads_place(j: nat, i: nat) -> bool {
    loads_place(j, i) || (j == 1 && i == 1) || (j == 3 && i == 4)
}

/// The places that event `j` reads.
pub open spec fn read_bytes_of(j: nat) -> ISet<Addr> {
    ISet::new(|x: Addr| exists|i: nat| reads_place(j, i) && #[trigger] in_place(x, i))
}

/// The one place that event `j` writes: none for the host's read.
pub open spec fn written_place(j: nat) -> nat {
    if j < 2 {
        j + 1
    } else if j < 4 {
        j + 2
    } else {
        j + 2
    }
}

/// The arguments of a record name its places.
pub proof fn lemma_bases(k: nat)
    requires
        k < 3,
    ensures
        forall|b: nat|
            b < buffers_of(plan_of(k)) ==> run_args(k).base.contains_key(BufferId(b))
                && #[trigger] run_args(k).base[BufferId(b)] == base_at(k, b),
        k > 0 ==> at_first_buffer_part(run_args(k), BlockPart::RequestPart),
        k > 0 ==> is_num(run_args(k), par(0), 1) && is_num(run_args(k), par(1), 1) && is_num(
            run_args(k),
            par(2),
            0,
        ),
{
    if k > 0 {
        lemma_param_term_value(run_args(k), 0);
        lemma_param_term_value(run_args(k), 1);
        lemma_param_term_value(run_args(k), 2);
    }
}

/// The bytes of a place, from its first.
pub proof fn lemma_place_range(i: nat)
    requires
        i < 8,
    ensures
        place_bytes(i) =~= byte_range(
            Addr { device: DeviceId(place_at(i).row), offset: place_at(i).first },
            4 * place_at(i).nums.len(),
        ),
{
}

/// What event `j` stores is its place.
pub proof fn lemma_stores(j: nat)
    requires
        j < 7,
    ensures
        run_event(j).stores =~= if j == 6 {
            ISet::<Addr>::empty()
        } else {
            place_bytes(written_place(j))
        },
{
    assert forall|i: nat| i < 8 && #[trigger] place_at(i).since == j + 1 implies j < 6 && i
        == written_place(j) by {}
    if j < 6 {
        assert(place_at(written_place(j)).since == j + 1);
    }
}

/// **The bytes that event `j` names**, at any memory: the ones it stores, and the places that it
/// reads.
pub proof fn lemma_named(j: nat, m: Mem)
    requires
        j < 7,
    ensures
        ({
            let (e, a) = (contract_at(contract_no(j)).events[0], run_args(event_ref(j).step));
            &&& views_footprint(m, a, e.reads) =~= read_bytes_of(j)
            &&& views_write_bytes(m, a, e.writes) =~= run_event(j).stores
            &&& views_index_words(a, e.writes) =~= ISet::<Addr>::empty()
        }),
{
    lemma_stores(j);
    if j == 4 {
        lemma_named_round(m);
    } else if j == 6 {
        lemma_named_read(m);
    } else {
        lemma_named_copy(j, m);
    }
}

/// A copy's bytes: the ranges at the first bytes of its two buffers.
proof fn lemma_copy_bytes(m: Mem, a: Args, x: CopyOf)
    requires
        at_first_buffer_part(a, x.src.1) && at_first_buffer_part(a, x.dst.1) && a.base.contains_key(
            BufferId(x.src.0),
        ) && a.base.contains_key(BufferId(x.dst.0)) && 0 <= x.n,
    ensures
        ({
            let e = contract_of_copy(x).events[0];
            &&& views_footprint(m, a, e.reads) =~= byte_range(a.base[BufferId(x.src.0)], x.n as nat)
            &&& views_write_bytes(m, a, e.writes) =~= byte_range(
                a.base[BufferId(x.dst.0)],
                x.n as nat,
            )
            &&& views_index_words(a, e.writes) =~= ISet::<Addr>::empty()
        }),
{
    lemma_copy_event(x);
    lemma_flat(m, a, x.src.0, x.src.1, x.n, false);
    lemma_flat(m, a, x.dst.0, x.dst.1, x.n, true);
    let e = contract_of_copy(x).events[0];
    assert(e.reads[0] == flat(x.src.0, x.src.1, x.n, false) && e.writes[0] == flat(
        x.dst.0,
        x.dst.1,
        x.n,
        true,
    ));
}

/// The place that a copy, or the host's read, reads.
pub open spec fn source_place(j: nat) -> nat {
    if j < 2 {
        j
    } else {
        (j + 1) as nat
    }
}

/// The two places of a copy, by its buffers.
pub proof fn lemma_copy_places(j: nat)
    requires
        j < 7 && j != 4 && j != 6,
    ensures
        ({
            let (x, k) = (copy_at(contract_no(j)), event_ref(j).step);
            let (s, t) = (place_at(source_place(j)), place_at(written_place(j)));
            &&& x.src.0 < buffers_of(plan_of(k)) && x.dst.0 < buffers_of(plan_of(k)) && (k == 0
                ==> x.src.1 is Whole && x.dst.1 is Whole)
            &&& base_at(k, x.src.0) == (Addr { device: DeviceId(s.row), offset: s.first }) && x.n
                == 4 * s.nums.len()
            &&& base_at(k, x.dst.0) == (Addr { device: DeviceId(t.row), offset: t.first }) && x.n
                == 4 * t.nums.len()
        }),
{
}

/// The place that an event reads, by number.
proof fn lemma_one_source(j: nat)
    requires
        j < 7 && j != 4,
    ensures
        read_bytes_of(j) =~= place_bytes(source_place(j)),
{
    assert(forall|q: nat| reads_place(j, q) <==> q == source_place(j));
}

/// The same of the copies.
proof fn lemma_named_copy(j: nat, m: Mem)
    requires
        j < 7 && j != 4 && j != 6,
    ensures
        ({
            let (e, a) = (contract_at(contract_no(j)).events[0], run_args(event_ref(j).step));
            &&& views_footprint(m, a, e.reads) =~= read_bytes_of(j)
            &&& views_write_bytes(m, a, e.writes) =~= place_bytes(written_place(j))
            &&& views_index_words(a, e.writes) =~= ISet::<Addr>::empty()
        }),
{
    let (x, k) = (copy_at(contract_no(j)), event_ref(j).step);
    let a = run_args(k);
    lemma_copy_places(j);
    lemma_bases(k);
    assert(a.base[BufferId(x.src.0)] == base_at(k, x.src.0) && a.base[BufferId(x.dst.0)] == base_at(
        k,
        x.dst.0,
    ));
    lemma_copy_bytes(m, a, x);
    lemma_place_range(source_place(j));
    lemma_place_range(written_place(j));
    lemma_one_source(j);
}

/// The same of the host's read, which writes nothing.
proof fn lemma_named_read(m: Mem)
    ensures
        ({
            let (e, a) = (read_contract().events[0], run_args(2));
            &&& views_footprint(m, a, e.reads) =~= read_bytes_of(6)
            &&& views_write_bytes(m, a, e.writes) =~= ISet::<Addr>::empty()
            &&& views_index_words(a, e.writes) =~= ISet::<Addr>::empty()
        }),
{
    let (e, a) = (read_contract().events[0], run_args(2));
    lemma_bases(2);
    lemma_flat(m, a, 3, BlockPart::Moved, 8, false);
    lemma_place_range(7);
    lemma_one_source(6);
    assert(e.reads =~= seq![flat(3, BlockPart::Moved, 8, false)] && e.writes.len() == 0);
    assert(views_footprint(m, a, e.reads) =~= view_footprint(m, a, e.reads[0]));
}

/// The round's views: what it reads, and what it writes.
proof fn lemma_round_views()
    ensures
        round_contract().events[0].reads == seq![
            words_view(
                1,
                (par(p_rows()), par(p_words()), 1),
                BlockForm::Words,
                BlockPart::RequestPart,
            ),
            words_view(
                2,
                (par(p_rows()), par(p_before()), 2),
                BlockForm::Rows,
                BlockPart::RequestPart,
            ),
            words_view(0, (par(p_rows()), num(1), 6), BlockForm::Weight, BlockPart::Whole),
        ],
        round_contract().events[0].writes == seq![
            as_written(
                words_view(2, (par(p_rows()), num(1), 2), BlockForm::Rows, BlockPart::RequestPart),
            ),
        ],
{
    assert(round_contract().events[0].reads =~= seq![
        words_view(1, (par(p_rows()), par(p_words()), 1), BlockForm::Words, BlockPart::RequestPart),
        words_view(2, (par(p_rows()), par(p_before()), 2), BlockForm::Rows, BlockPart::RequestPart),
        words_view(0, (par(p_rows()), num(1), 6), BlockForm::Weight, BlockPart::Whole),
    ]);
    assert(round_contract().events[0].writes =~= seq![
        as_written(
            words_view(2, (par(p_rows()), num(1), 2), BlockForm::Rows, BlockPart::RequestPart),
        ),
    ]);
}

/// The bytes that three views read.
proof fn lemma_three_reads(m: Mem, a: Args, v0: View, v1: View, v2: View)
    ensures
        views_footprint(m, a, seq![v0, v1, v2]) =~= view_footprint(m, a, v0).union(
            view_footprint(m, a, v1),
        ).union(view_footprint(m, a, v2)),
{
    let r = seq![v0, v1, v2];
    assert(r[0] == v0 && r[1] == v1 && r[2] == v2);
}

/// The bytes that one view writes.
proof fn lemma_one_write(m: Mem, a: Args, v: View)
    ensures
        views_write_bytes(m, a, seq![v]) =~= view_write_bytes(m, a, v),
        views_index_words(a, seq![v]) =~= view_index_words(a, v),
{
    assert(seq![v][0] == v);
}

/// The bytes that the round loaded are those of W and P.
proof fn lemma_round_loads()
    ensures
        read_bytes_of(4) =~= place_bytes(2).union(place_bytes(5)),
{
}

/// The first view of the round is P, the second no byte, the third W.
proof fn lemma_round_each(m: Mem, a: Args)
    requires
        a == run_args(2),
    ensures
        view_footprint(
            m,
            a,
            words_view(
                1,
                (par(p_rows()), par(p_words()), 1),
                BlockForm::Words,
                BlockPart::RequestPart,
            ),
        ) =~= place_bytes(5),
        view_footprint(
            m,
            a,
            words_view(
                2,
                (par(p_rows()), par(p_before()), 2),
                BlockForm::Rows,
                BlockPart::RequestPart,
            ),
        ) =~= ISet::<Addr>::empty(),
        view_footprint(
            m,
            a,
            words_view(0, (par(p_rows()), num(1), 6), BlockForm::Weight, BlockPart::Whole),
        ) =~= place_bytes(2),
{
    lemma_bases(2);
    lemma_num(a, 1);
    lemma_place_range(5);
    lemma_place_range(2);
    lemma_words_read(
        m,
        a,
        1,
        (par(p_rows()), par(p_words()), 1),
        1,
        BlockForm::Words,
        BlockPart::RequestPart,
    );
    lemma_words_read(
        m,
        a,
        2,
        (par(p_rows()), par(p_before()), 2),
        0,
        BlockForm::Rows,
        BlockPart::RequestPart,
    );
    lemma_words_read(m, a, 0, (par(p_rows()), num(1), 6), 1, BlockForm::Weight, BlockPart::Whole);
}

/// The round reads W and P, and no byte of B, since no round is before.
proof fn lemma_round_reads(m: Mem, a: Args)
    requires
        a == run_args(2),
    ensures
        views_footprint(
            m,
            a,
            seq![
                words_view(
                    1,
                    (par(p_rows()), par(p_words()), 1),
                    BlockForm::Words,
                    BlockPart::RequestPart,
                ),
                words_view(
                    2,
                    (par(p_rows()), par(p_before()), 2),
                    BlockForm::Rows,
                    BlockPart::RequestPart,
                ),
                words_view(0, (par(p_rows()), num(1), 6), BlockForm::Weight, BlockPart::Whole),
            ],
        ) =~= read_bytes_of(4),
{
    lemma_round_each(m, a);
    lemma_three_reads(
        m,
        a,
        words_view(1, (par(p_rows()), par(p_words()), 1), BlockForm::Words, BlockPart::RequestPart),
        words_view(2, (par(p_rows()), par(p_before()), 2), BlockForm::Rows, BlockPart::RequestPart),
        words_view(0, (par(p_rows()), num(1), 6), BlockForm::Weight, BlockPart::Whole),
    );
    lemma_round_loads();
}

/// And it writes B.
proof fn lemma_round_writes(m: Mem, a: Args)
    requires
        a == run_args(2),
    ensures
        view_write_bytes(
            m,
            a,
            as_written(
                words_view(2, (par(p_rows()), num(1), 2), BlockForm::Rows, BlockPart::RequestPart),
            ),
        ) =~= place_bytes(6),
        view_index_words(
            a,
            as_written(
                words_view(2, (par(p_rows()), num(1), 2), BlockForm::Rows, BlockPart::RequestPart),
            ),
        ) =~= ISet::<Addr>::empty(),
{
    lemma_bases(2);
    lemma_num(a, 1);
    lemma_words_written(
        m,
        a,
        2,
        (par(p_rows()), num(1), 2),
        1,
        BlockForm::Rows,
        BlockPart::RequestPart,
    );
    lemma_place_range(6);
}

/// The same of the round.
proof fn lemma_named_round(m: Mem)
    ensures
        ({
            let (e, a) = (round_contract().events[0], run_args(2));
            &&& views_footprint(m, a, e.reads) =~= read_bytes_of(4)
            &&& views_write_bytes(m, a, e.writes) =~= place_bytes(6)
            &&& views_index_words(a, e.writes) =~= ISet::<Addr>::empty()
        }),
{
    lemma_round_views();
    lemma_round_reads(m, run_args(2));
    lemma_round_writes(m, run_args(2));
    lemma_one_write(
        m,
        run_args(2),
        as_written(
            words_view(2, (par(p_rows()), num(1), 2), BlockForm::Rows, BlockPart::RequestPart),
        ),
    );
}

// ---------------------------------------------------------------- Each op stays in its contract
/// **Every op stayed inside its contract event**, a host's and an upload too.
pub proof fn lemma_op_in_contract(i: int)
    requires
        0 <= i < 7,
    ensures
        op_event_ok(block_d(), block_run(), i),
{
    let j = i as nat;
    lemma_op(i);
    lemma_event(j);
    lemma_contract(contract_no(j));
    lemma_named(j, run_mem(j));
    lemma_only_stores(j);
    assert(run_event(j).loads.subset_of(read_bytes_of(j)));
}

/// **Every op stayed in its event**, the engine's own work too.
pub proof fn lemma_in_events()
    ensures
        ops_in_events(block_d(), block_run()),
        host_built_physical_ok(block_d(), block_run()),
{
    lemma_block_run();
    reveal(ops_in_events);
    assert forall|i: int| 0 <= i < 7 implies op_event_ok(block_d(), block_run(), i) by {
        lemma_op_in_contract(i);
    }
}

// ---------------------------------------------------------------- No race
/// Event `i` is a wait of event `j`: the one before it in its stream, or the one whose completion
/// its call held.
pub open spec fn waited(i: nat, j: nat) -> bool {
    (i == 0 && j == 1) || (i == 1 && j == 4) || (i == 2 && j == 3) || (i == 3 && j == 4) || (i == 4
        && j == 5) || (i == 5 && j == 6)
}

/// **One wait orders them.**
pub proof fn lemma_waits(i: nat, j: nat)
    requires
        waited(i, j),
    ensures
        run_fences(block_run()).contains((event_ref(i), event_ref(j))),
        waits_for(
            block_run().logs,
            (event_ref(i), DeviceId(event_row(i))),
            (event_ref(j), DeviceId(event_row(j))),
        ),
        hb(block_d(), run_fences(block_run()), block_run().trace, i as int, j as int),
{
    let (r, x, y) = (block_run(), DeviceId(event_row(i)), DeviceId(event_row(j)));
    let (a, b) = ((event_ref(i), x), (event_ref(j), y));
    lemma_entry(i);
    lemma_entry(j);
    assert(waits_for(r.logs, a, b)) by {
        reveal(waits_for);
        reveal(wait_kind);
        if held_by(j) == Some(i) {
            assert(entry_waits(op_entry(j)).contains(Wait::HostObserved(event_ref(i), x)));
            assert(host_seen_wait(r.logs, a, b)) by {
                reveal(host_seen_wait);
                assert(logged(r.logs, b.1, pos_of(j), b.0));
            }
        } else {
            assert(entry_stream(op_entry(i)) == entry_stream(op_entry(j)));
            assert(stream_wait(r.logs, a, b)) by {
                reveal(stream_wait);
                assert(logged(r.logs, a.1, pos_of(i), a.0) && logged(r.logs, b.1, pos_of(j), b.0)
                    && pos_of(i) < pos_of(j));
            }
        }
    }
    assert(run_fences(r).contains((a.0, b.0))) by {
        reveal(run_fences);
        reveal(submitted_waits);
        let pair = (event_ref(i), event_ref(j));
        assert(waits_for(r.logs, (pair.0, x), (pair.1, y)));
    }
    lemma_op(i as int);
    lemma_op(j as int);
    let path = seq![i as int, j as int];
    assert(path.len() == 2 && path[0] == i as int && path.last() == j as int);
    assert forall|k: int| #![trigger path[k]] 0 <= k < path.len() - 1 implies hb_edge(
        block_d(),
        run_fences(r),
        r.trace.ops[path[k]],
        r.trace.ops[path[k + 1]],
    ) by {
        assert(k == 0 && path[0] == i as int && path[1] == j as int);
    }
}

/// Two different events of which one writes a byte that the other names are joined by a wait.
pub proof fn lemma_sharers_wait(i: nat, j: nat, x: Addr)
    requires
        i < 7 && j < 7 && i != j,
        run_event(i).stores.contains(x),
        read_bytes_of(j).contains(x) || run_event(j).stores.contains(x),
    ensures
        waited(i, j) || waited(j, i),
{
    lemma_stores(i);
    lemma_stores(j);
    assert(in_place(x, written_place(i)));
    if run_event(j).stores.contains(x) {
        lemma_places_apart(x, written_place(i), written_place(j));
    } else {
        let q = choose|q: nat| reads_place(j, q) && #[trigger] in_place(x, q);
        lemma_places_apart(x, written_place(i), q);
    }
}

/// `o` is the call of event `i`, whatever memory it started from and left.
pub open spec fn same_call(o: DeviceOp, i: nat) -> bool {
    o.step == event_ref(i).step && o.plan == plan_of(event_ref(i).step) && o.unit == event_ref(
        i,
    ).unit && o.local == 0
}

/// `r` has the run's records and calls.
pub open spec fn same_calls(r: Run) -> bool {
    r.invocations == block_run().invocations && r.trace.ops.len() == 7 && forall|i: int|
        0 <= i < 7 ==> same_call(#[trigger] r.trace.ops[i], i as nat)
}

/// What op `i` writes and names, by its contract, at any memory.
pub proof fn lemma_call_names(r: Run, i: int)
    requires
        same_calls(r) && 0 <= i < 7,
    ensures
        contract_writes(block_d(), r, i) =~= run_event(i as nat).stores,
        contract_consults(block_d(), r, i) =~= read_bytes_of(i as nat).union(
            run_event(i as nat).stores,
        ),
{
    let j = i as nat;
    let o = r.trace.ops[i];
    assert(same_call(o, j));
    lemma_event(j);
    lemma_unit_contract(j);
    lemma_contract(contract_no(j));
    lemma_named(j, o.event.m0);
    lemma_consulted(
        contract_at(contract_no(j)).events[0],
        run_args(event_ref(j).step),
        o.event,
        read_bytes_of(j),
        run_event(j).stores,
    );
}

/// What one launch names whose facts read no memory.
proof fn lemma_consulted(
    ae: AtomicEvent,
    a: Args,
    e: EventExecution,
    reads: ISet<Addr>,
    writes: ISet<Addr>,
)
    requires
        plain_facts(ae.int_pre) && ae.int_post.len() == 0,
        views_footprint(e.m0, a, ae.reads) =~= reads && views_write_bytes(e.m0, a, ae.writes)
            =~= writes && views_index_words(a, ae.writes) =~= ISet::<Addr>::empty(),
    ensures
        views_footprint(e.m0, a, ae.reads).union(views_write_bytes(e.m0, a, ae.writes)).union(
            views_index_words(a, ae.writes),
        ).union(asserts_footprint(e.m0, a, ae.int_pre)).union(
            asserts_footprint(e.m1, a, ae.int_post),
        ) =~= reads.union(writes),
{
    lemma_no_bytes(e.m0, a, ae.int_pre);
}

/// Two calls that nothing orders never name a byte that one of them writes: of any run with these
/// calls and this order.
pub proof fn lemma_calls_apart(r: Run)
    requires
        same_calls(r),
        forall|i: int, i2: int| #[trigger]
            ops_unordered(block_d(), r, i, i2) ==> ops_unordered(block_d(), block_run(), i, i2),
    ensures
        contracts_apart(block_d(), r),
{
    let d = block_d();
    reveal(contracts_apart);
    assert forall|i: int, i2: int|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && #[trigger] ops_unordered(
            d,
            r,
            i,
            i2,
        ) implies contract_writes(d, r, i).disjoint(contract_consults(d, r, i2)) by {
        lemma_call_names(r, i);
        lemma_call_names(r, i2);
        assert(ops_unordered(d, block_run(), i, i2));
        assert forall|x: Addr| contract_writes(d, r, i).contains(x) implies !contract_consults(
            d,
            r,
            i2,
        ).contains(x) by {
            if contract_consults(d, r, i2).contains(x) {
                lemma_sharers_wait(i as nat, i2 as nat, x);
                if waited(i as nat, i2 as nat) {
                    lemma_waits(i as nat, i2 as nat);
                } else {
                    lemma_waits(i2 as nat, i as nat);
                }
            }
        }
    }
}

/// **The calls are apart.**
pub proof fn lemma_apart()
    ensures
        contracts_apart(block_d(), block_run()),
{
    lemma_op(0);
    assert forall|i: int| 0 <= i < 7 implies same_call(
        #[trigger] block_run().trace.ops[i],
        i as nat,
    ) by {
        lemma_op(i);
    }
    lemma_calls_apart(block_run());
}

} // verus!
