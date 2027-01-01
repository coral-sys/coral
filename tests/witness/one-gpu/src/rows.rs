//! **What a view holds for each of several items, and when a unit of several items meets its
//! contract**: general lemmas over places, ports and contracts of this deployment's forms, for any
//! number of items. Nothing here names the deployment or the run: a proof that can reach their
//! constants pays for each of them.
//!
//! `rows_right` says that a view holds the numbers `ts[i]` for item `i`; `lemma_rows` gives it from
//! the buffer's bytes; `lemma_unit_rows` gives `meets` from it, for a unit whose ports have one
//! member an item. The words of a list of ports stand port by port: `xs[p][i]` is what port `p`
//! gives item `i`.
#[cfg(verus_keep_ghost)]
use {
    super::data::ValuePlace,
    super::deploy::*,
    super::plan_numbers::*,
    super::formats::{formats_are, lemma_small_word, is_word_format},
    super::values::{bytes_there, lemma_num, lemma_plain, lemma_term, lemma_terms, port_plain},
    coral_runtime_table_checks::staged_facts::byte_in,
    coral_theorems::execution::kernel_contract::elem_point::lemma_elem_point,
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::*,
    coral_spec::execution::memory::{*, View},
    crate::fits::lemma_number_in,
    vstd::arithmetic::mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way,
    },
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What a view holds
/// `items` is `n` items at `args`.
pub open spec fn counts(args: Args, items: Linear, n: nat) -> bool {
    items == num(n as int) || items == row_count() && args.ints.contains_key(rows_param())
        && args.ints[rows_param()] == n
}

/// The first byte of row `i` at place `p`.
pub open spec fn row_first(p: ValuePlace, i: int) -> int {
    p.first + p.stride * i
}

/// The numbers of row `i` at place `p` of block `b` are `t`.
// verus-lint: allow(bytes): the host's bytes, as the inbox holds them
pub open spec fn row_numbers(cx: CodecEnv, p: ValuePlace, i: int, b: Seq<u8>, t: Tensor) -> bool {
    let o = row_first(p, i);
    &&& t.len() == p.count && 0 <= o && 0 < p.width && o + p.width * p.count <= b.len()
    &&& forall|e: int|
        #![trigger t[e]]
        0 <= e < p.count ==> (cx.decode)(
            CodecId(p.codec as nat),
            0,
            seq![b.subrange(o + p.width * e, o + p.width * e + p.width)],
        ) == Scalar::Finite(t[e])
}

/// **View `v` holds the numbers `ts[i]`** as the one member of item `i`, for each item, and has no
/// other.
#[verifier::opaque]
pub open spec fn rows_right(cx: CodecEnv, m: Mem, args: Args, v: View, ts: Seq<Tensor>) -> bool {
    &&& v.rank == 3 && v.bounds.len() == 3 && v.guards.len() == 0
    &&& forall|q: Point| #[trigger]
        in_box(args, q, v.rank, v.bounds) <==> q.len() == 3 && 0 <= q[0] < ts.len() && q[1] == 0
            && 0 <= q[2] < ts[q[0]].len()
    &&& forall|i: int| 0 <= i < ts.len() ==> member_len(args, v, i, 0) == (#[trigger] ts[i]).len()
    &&& forall|q: Point|
        q.len() == 3 && 0 <= q[0] < ts.len() && 0 <= q[2] < ts[q[0]].len()
            ==> #[trigger] view_scalar(cx, m, args, v, q) == Some(Scalar::Finite(ts[q[0]][q[2]]))
}

/// A field whose number is known, times `c`: the solver multiplies by a number that is written out,
/// and not by a name for it.
pub proof fn lemma_times(a: int, b: int, c: int)
    requires
        a == b,
    ensures
        a * c == b * c,
{
}

/// How many bytes a place's row has, from its width and count.
pub proof fn lemma_row_length(p: ValuePlace, w: int, c: int, n: int)
    requires
        p.width == w && p.count == c && w * c == n,
    ensures
        p.width * p.count == n,
{
}

/// The cell of number `q[2]` of row `q[0]` holds the buffer's bytes there.
pub proof fn lemma_row_cell(m: Mem, args: Args, p: ValuePlace, q: Point, bs: Seq<u8>)
    requires
        q.len() == 3 && 0 <= q[2] < p.count,
        0 <= row_first(p, q[0]) && 0 < p.width && row_first(p, q[0]) + p.width * p.count
            <= bs.len(),
        bytes_there(m, args, p.buffer as nat, bs),
    ensures
        ({
            let o = row_first(p, q[0]) + p.width * q[2];
            cell_value(m, args, q, value_cell(p)) == Some(bs.subrange(o, o + p.width))
        }),
{
    let (e, w) = (q[2], p.width as int);
    let o = row_first(p, q[0]) + w * e;
    if p.stride == 0 {
        lemma_term(args, q, p.first as int, w, dim(2), e);
        lemma_mul_basics(q[0]);
    } else {
        lemma_terms(args, q, p.first as int, p.stride as int, dim(0), q[0], w, dim(2), e);
    }
    lemma_plain(m, args, q, value_cell(p).offset.linear);
    assert(0 <= w * e && w * e + w <= w * p.count) by {
        lemma_mul_inequality(e + 1, p.count as int, w);
        lemma_mul_is_commutative(w, e + 1);
        lemma_mul_is_commutative(w, p.count as int);
        lemma_mul_is_commutative(w, e);
        lemma_mul_is_distributive_add_other_way(w, e, 1);
        lemma_mul_basics(w);
        lemma_mul_inequality(0, e, w);
    }
    reveal(bytes_there);
    let base = args.base[BufferId(p.buffer as nat)];
    let a = addr_plus(base, o);
    assert(cell_addr(m, args, q, value_cell(p)) == Some(a));
    assert forall|i: int| 0 <= i < w implies #[trigger] m.bytes.contains_key(addr_plus(a, i))
        && m.bytes[addr_plus(a, i)] == bs[o + i] by {
        assert(byte_in(m, addr_plus(base, o + i), bs[o + i]));
        assert(addr_plus(a, i) == addr_plus(base, o + i));
    }
    let got = read_bytes(m, a, p.width as nat);
    assert(got is Some);
    assert(got->Some_0 =~= bs.subrange(o, o + w));
}

/// The same of the first row.
pub proof fn lemma_value_cell(m: Mem, args: Args, p: ValuePlace, q: Point, bs: Seq<u8>)
    requires
        q.len() == 3 && q[0] == 0 && 0 <= q[2] < p.count,
        0 <= p.first && 0 < p.width && p.first + p.width * p.count <= bs.len(),
        bytes_there(m, args, p.buffer as nat, bs),
    ensures
        cell_value(m, args, q, value_cell(p)) == Some(
            bs.subrange(p.first + p.width * q[2], p.first + p.width * q[2] + p.width),
        ),
{
    lemma_mul_basics(p.stride as int);
    lemma_row_cell(m, args, p, q, bs);
}

/// The bounds of a value's view: the items, one member, and its numbers.
proof fn lemma_view_bounds(args: Args, p: ValuePlace, items: Linear, write: bool, n: nat, q: Point)
    requires
        counts(args, items, n),
    ensures
        ({
            let v = value_view(p, items, write);
            eval_linear(args, q, v.bounds[0]) == Some(n as int) && eval_linear(args, q, v.bounds[1])
                == Some(1int) && eval_linear(args, q, v.bounds[2]) == Some(p.count as int)
        }),
{
    lemma_num(args, q, 1);
    lemma_num(args, q, p.count as int);
    lemma_num(args, q, n as int);
    if items != num(n as int) {
        lemma_term(args, q, 0, 1, Var::Param(rows_param()), n as int);
        lemma_mul_basics(n as int);
    }
}

/// **The numbers that a buffer's bytes hold, row by row, are what the view holds.**
pub proof fn lemma_rows(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    p: ValuePlace,
    items: Linear,
    write: bool,
    bs: Seq<u8>,
    ts: Seq<Tensor>,
)
    requires
        forall|i: int| 0 <= i < ts.len() ==> row_numbers(cx, p, i, bs, #[trigger] ts[i]),
        bytes_there(m, args, p.buffer as nat, bs),
        counts(args, items, ts.len()),
    ensures
        rows_right(cx, m, args, value_view(p, items, write), ts),
{
    let v = value_view(p, items, write);
    assert forall|q: Point| #[trigger]
        in_box(args, q, v.rank, v.bounds) <==> q.len() == 3 && 0 <= q[0] < ts.len() && q[1] == 0
            && 0 <= q[2] < ts[q[0]].len() by {
        lemma_view_bounds(args, p, items, write, ts.len(), q);
        assert(eval_linear(args, q, v.bounds[0]) == Some(ts.len() as int));
        assert(eval_linear(args, q, v.bounds[1]) == Some(1int));
        assert(eval_linear(args, q, v.bounds[2]) == Some(p.count as int));
        if 0 <= q[0] < ts.len() {
            assert(row_numbers(cx, p, q[0], bs, ts[q[0]]));
        }
    }
    assert forall|i: int| 0 <= i < ts.len() implies member_len(args, v, i, 0) == (
    #[trigger] ts[i]).len() by {
        lemma_view_bounds(args, p, items, write, ts.len(), seq![i, 0int]);
        assert(row_numbers(cx, p, i, bs, ts[i]));
    }
    assert forall|q: Point|
        q.len() == 3 && 0 <= q[0] < ts.len() && 0 <= q[2]
            < ts[q[0]].len() implies #[trigger] view_scalar(cx, m, args, v, q) == Some(
        Scalar::Finite(ts[q[0]][q[2]]),
    ) by {
        assert(row_numbers(cx, p, q[0], bs, ts[q[0]]));
        lemma_row_cell(m, args, p, q, bs);
        lemma_num(args, q, 0);
        let o = row_first(p, q[0]) + p.width * q[2];
        assert(v.cells[0] == value_cell(p));
        assert(Seq::new(v.cells.len(), |j: int| cell_value(m, args, q, v.cells[j]).unwrap())
            =~= seq![bs.subrange(o, o + p.width)]);
    }
    reveal(rows_right);
}

/// Such a port gives item `i` its row of the view's numbers.
proof fn lemma_row_port(cx: CodecEnv, m: Mem, args: Args, p: Port, ts: Seq<Tensor>, i: int)
    requires
        port_plain(p),
        rows_right(cx, m, args, p.view, ts),
        0 <= i < ts.len(),
    ensures
        member_count(m, args, p, i) == 1,
        member_tensor(cx, m, args, p, i, 0) == Some(ts[i]),
        port_tensors(cx, m, args, p, i) == Some(seq![ts[i]]),
{
    reveal(rows_right);
    let (v, t) = (p.view, ts[i]);
    lemma_num(args, seq![i], 1);
    lemma_plain(m, args, seq![i], num(1));
    lemma_no_pin();
    assert(member_count(m, args, p, i) == 1);
    assert(bounds_in_order(v));
    assert forall|e: int| 0 <= e < t.len() implies #[trigger] elem_at(cx, m, args, p, i, 0, e)
        == Some(Scalar::Finite(t[e])) by {
        let q = seq![i, 0int, e];
        assert(in_box(args, q, v.rank, v.bounds));
        assert(at_ije(m, args, v, i, 0, e, q));
        assert(has_point(m, args, v, i, 0, e));
        lemma_elem_point(m, args, v, i, 0, e);
        let z = elem_point(m, args, v, i, 0, e)->Some_0;
        assert(at_ije(m, args, v, i, 0, e, z));
        assert(in_box(args, z, v.rank, v.bounds));
        assert(!zero_at(m, args, p, z));
        assert(view_scalar(cx, m, args, v, z) == Some(Scalar::Finite(ts[z[0]][z[2]])));
    }
    assert(member_len(args, v, i, 0) == t.len());
    assert(member_tensor(cx, m, args, p, i, 0)->Some_0 =~= t);
    assert forall|j: int| 0 <= j < 1 implies #[trigger] member_tensor(cx, m, args, p, i, j) == Some(
        t,
    ) by {
        assert(j == 0);
    }
    assert(port_tensors(cx, m, args, p, i)->Some_0 =~= seq![t]);
}

// ---------------------------------------------------------------- A unit of several items
/// What item `i` reads: one member a port.
pub open spec fn item_of(xs: Seq<Seq<Tensor>>, i: int) -> Seq<Seq<Tensor>> {
    Seq::new(xs.len(), |p: int| seq![xs[p][i]])
}

/// At memory `m`, port `p` of the contract holds `xs[p]`, a row for each of the `n` items.
#[verifier::opaque]
pub open spec fn ports_rows(
    cx: CodecEnv,
    m: Mem,
    a: Args,
    k: KernelContract,
    n: nat,
    xs: Seq<Seq<Tensor>>,
) -> bool {
    k.inputs.len() == xs.len() && forall|p: int|
        0 <= p < xs.len() ==> port_plain(#[trigger] k.inputs[p]) && xs[p].len() == n && rows_right(
            cx,
            m,
            a,
            k.inputs[p].view,
            xs[p],
        )
}

/// At memory `m`, output `o` of the contract holds `ys[o]`: the rows of the port that it copies, or
/// for each item the body value that it names.
#[verifier::opaque]
pub open spec fn outputs_rows(
    cx: CodecEnv,
    m: Mem,
    k: KernelContract,
    ev: UnitEvent,
    n: nat,
    xs: Seq<Seq<Tensor>>,
    ys: Seq<Seq<Tensor>>,
) -> bool {
    k.outputs.len() == ys.len() && forall|o: int|
        0 <= o < ys.len() ==> ys[o].len() == n && rows_right(
            cx,
            m,
            ev.args,
            (#[trigger] k.outputs[o]).view,
            ys[o],
        ) && match k.outputs[o].source {
            Operand::Input(p) => p < xs.len() && ys[o] == xs[p as int],
            Operand::Body(b) => b < k.body.len() && forall|i: int|
                0 <= i < n ==> #[trigger] ys[o][i] == ev.body_values[(i, b as int)],
            Operand::Carry { .. } | Operand::Extended { .. } => false,
        }
}

/// Body value `b` of item `i` has its length, and its op relates it to its operands.
pub open spec fn row_did(
    sem: Sem,
    k: KernelContract,
    ev: UnitEvent,
    xs: Seq<Seq<Tensor>>,
    i: int,
    b: int,
) -> bool {
    &&& ev.body_values.contains_key((i, b)) && body_len(entry(ev), ev.args, k, i, b) == Some(
        ev.body_values[(i, b)].len() as int,
    )
    &&& (sem.policy.rel)(
        k.body[b].op,
        body_ins(k, ev, item_of(xs, i), i, b),
        ev.body_values[(i, b)],
    )
}

/// Every one of the `n` items' does.
#[verifier::opaque]
pub open spec fn body_rows(
    sem: Sem,
    k: KernelContract,
    ev: UnitEvent,
    n: nat,
    xs: Seq<Seq<Tensor>>,
) -> bool {
    forall|i: int, b: int|
        0 <= i < n && 0 <= b < k.body.len() ==> #[trigger] row_did(sem, k, ev, xs, i, b)
}

/// Item `i`'s inputs are the ports' rows for it.
proof fn lemma_row_inputs(
    cx: CodecEnv,
    m: Mem,
    a: Args,
    k: KernelContract,
    n: nat,
    xs: Seq<Seq<Tensor>>,
    i: int,
)
    requires
        ports_rows(cx, m, a, k, n, xs),
        0 <= i < n,
    ensures
        item_inputs(cx, m, a, k, i) == Some(item_of(xs, i)),
        forall|p: int|
            0 <= p < xs.len() ==> member_count(m, a, #[trigger] k.inputs[p], i) == 1
                && member_tensor(cx, m, a, k.inputs[p], i, 0) == Some(xs[p][i]),
{
    reveal(ports_rows);
    assert forall|p: int| 0 <= p < k.inputs.len() implies (#[trigger] port_tensors(
        cx,
        m,
        a,
        k.inputs[p],
        i,
    )) == Some(seq![xs[p][i]]) by {
        lemma_row_port(cx, m, a, k.inputs[p], xs[p], i);
    }
    assert(item_inputs(cx, m, a, k, i)->Some_0 =~= item_of(xs, i));
    assert forall|p: int| 0 <= p < xs.len() implies member_count(m, a, #[trigger] k.inputs[p], i)
        == 1 && member_tensor(cx, m, a, k.inputs[p], i, 0) == Some(xs[p][i]) by {
        lemma_row_port(cx, m, a, k.inputs[p], xs[p], i);
    }
}

/// A point of item `i` in an output holds that output's number of row `i`.
proof fn lemma_row_point(
    cx: CodecEnv,
    m: Mem,
    k: KernelContract,
    ev: UnitEvent,
    n: nat,
    xs: Seq<Seq<Tensor>>,
    ys: Seq<Seq<Tensor>>,
    o: int,
    q: Point,
)
    requires
        outputs_rows(cx, m, k, ev, n, xs, ys),
        0 <= o < k.outputs.len() && point_ok(m, ev.args, k.outputs[o].view, q) && q.len() >= 3,
    ensures
        0 <= q[0] < n && q[1] == 0 && 0 <= q[2] < ys[o][q[0]].len(),
        view_scalar(cx, m, ev.args, k.outputs[o].view, q) == Some(
            Scalar::Finite(ys[o][q[0]][q[2]]),
        ),
{
    reveal(outputs_rows);
    assert(rows_right(cx, m, ev.args, k.outputs[o].view, ys[o]));
    reveal(rows_right);
    assert(in_box(ev.args, q, k.outputs[o].view.rank, k.outputs[o].view.bounds));
}

/// Each item is correct.
pub proof fn lemma_row_item(
    k: KernelContract,
    sem: Sem,
    ev: UnitEvent,
    n: nat,
    xs: Seq<Seq<Tensor>>,
    ys: Seq<Seq<Tensor>>,
    i: int,
)
    requires
        ports_rows(sem.codecs, entry(ev), ev.args, k, n, xs),
        outputs_rows(sem.codecs, exit(ev), k, ev, n, xs, ys),
        body_rows(sem, k, ev, n, xs),
        0 <= i < n,
    ensures
        item_ok(sem, k, ev, i),
{
    let (cx, a, ins) = (sem.codecs, ev.args, item_of(xs, i));
    lemma_row_inputs(cx, entry(ev), a, k, n, xs, i);
    assert forall|b: int| 0 <= b < k.body.len() implies #[trigger] ev.body_values.contains_key(
        (i, b),
    ) && body_len(entry(ev), a, k, i, b) == Some(ev.body_values[(i, b)].len() as int) && (
    sem.policy.rel)(k.body[b].op, body_ins(k, ev, ins, i, b), ev.body_values[(i, b)]) by {
        reveal(body_rows);
        assert(row_did(sem, k, ev, xs, i, b));
    }
    assert forall|o: int| 0 <= o < k.outputs.len() implies output_stored(
        cx,
        exit(ev),
        a,
        #[trigger] k.outputs[o],
        i,
        operand_vals(k, ev, ins, i, k.outputs[o].source),
    ) by {
        assert(operand_vals(k, ev, ins, i, k.outputs[o].source) =~= seq![ys[o][i]]) by {
            reveal(outputs_rows);
        }
        assert forall|q: Point| #[trigger]
            point_ok(exit(ev), a, k.outputs[o].view, q) && q.len() >= 3 && q[0] == i implies q[1]
            == 0 && 0 <= q[2] < ys[o][i].len() && view_scalar(cx, exit(ev), a, k.outputs[o].view, q)
            == Some(Scalar::Finite(ys[o][i][q[2]])) by {
            lemma_row_point(cx, exit(ev), k, ev, n, xs, ys, o, q);
        }
    }
}

/// And its copies are exact.
proof fn lemma_row_copies(
    k: KernelContract,
    cx: CodecEnv,
    ev: UnitEvent,
    n: nat,
    xs: Seq<Seq<Tensor>>,
    ys: Seq<Seq<Tensor>>,
    i: int,
)
    requires
        ports_rows(cx, entry(ev), ev.args, k, n, xs),
        outputs_rows(cx, exit(ev), k, ev, n, xs, ys),
        0 <= i < n,
    ensures
        copies_exact(cx, k, ev, i),
{
    let a = ev.args;
    lemma_row_inputs(cx, entry(ev), a, k, n, xs, i);
    assert forall|o: int, q: Point|
        #![trigger point_ok(exit(ev), a, k.outputs[o].view, q)]
        0 <= o < k.outputs.len() && 0 <= copy_source(k, o) < k.inputs.len() && point_ok(
            exit(ev),
            a,
            k.outputs[o].view,
            q,
        ) && q.len() >= 3 && q[0] == i && 0 <= q[1] < member_count(
            entry(ev),
            a,
            k.inputs[copy_source(k, o)],
            i,
        ) && member_tensor(cx, entry(ev), a, k.inputs[copy_source(k, o)], i, q[1]) is Some implies {
        let t = member_tensor(cx, entry(ev), a, k.inputs[copy_source(k, o)], i, q[1]).unwrap();
        0 <= q[2] < t.len() && view_scalar(cx, exit(ev), a, k.outputs[o].view, q) == Some(
            Scalar::Finite(t[q[2]]),
        )
    } by {
        lemma_row_point(cx, exit(ev), k, ev, n, xs, ys, o, q);
        reveal(outputs_rows);
        reveal(ports_rows);
        assert(k.outputs[o].source is Input && ys[o] == xs[copy_source(k, o)]);
        assert(member_tensor(cx, entry(ev), a, k.inputs[copy_source(k, o)], i, 0) == Some(
            xs[copy_source(k, o)][i],
        ));
    }
}

/// **A unit of `n` items that read `xs` and stored `ys` meets its contract.**
pub proof fn lemma_unit_rows(
    k: KernelContract,
    sem: Sem,
    ev: UnitEvent,
    n: nat,
    xs: Seq<Seq<Tensor>>,
    ys: Seq<Seq<Tensor>>,
)
    requires
        k.events.len() == 1 && ev.events.len() == 1 && event_ok(k.events[0], ev.args, ev.events[0]),
        item_count(entry(ev), ev.args, k) == n,
        ports_rows(sem.codecs, entry(ev), ev.args, k, n, xs),
        outputs_rows(sem.codecs, exit(ev), k, ev, n, xs, ys),
        body_rows(sem, k, ev, n, xs),
    ensures
        meets(k, sem, ev),
        forall|i: int| 0 <= i < n ==> #[trigger] item_ok(sem, k, ev, i),
{
    assert forall|i: int| 0 <= i < n implies #[trigger] item_ok(sem, k, ev, i) && copies_exact(
        sem.codecs,
        k,
        ev,
        i,
    ) by {
        lemma_row_item(k, sem, ev, n, xs, ys, i);
        lemma_row_copies(k, sem.codecs, ev, n, xs, ys, i);
    }
    assert forall|j: int| 0 <= j < k.events.len() implies event_ok(
        #[trigger] k.events[j],
        ev.args,
        ev.events[j],
    ) by {
        assert(j == 0);
    }
}

/// A copy has no body.
pub proof fn lemma_no_body_rows(
    sem: Sem,
    k: KernelContract,
    ev: UnitEvent,
    n: nat,
    xs: Seq<Seq<Tensor>>,
)
    requires
        k.body.len() == 0,
    ensures
        body_rows(sem, k, ev, n, xs),
{
    reveal(body_rows);
}

// ---------------------------------------------------------------- Small numbers in bytes
/// The word of `w` bytes at byte `o` of `b` is the number `v`, below 256: its first byte is `v` and
/// the others are 0.
// verus-lint: allow(bytes): the host's bytes, as the inbox holds them
pub open spec fn small_at(b: Seq<u8>, o: int, w: int, v: u8) -> bool {
    b[o] == v && forall|j: int| 1 <= j < w ==> #[trigger] b[o + j] == 0
}

/// **A row of small words is the row of their numbers.**
pub proof fn lemma_small_row(
    cx: CodecEnv,
    p: ValuePlace,
    i: int,
    b: Seq<u8>,
    vs: Seq<u8>,
    t: Tensor,
)
    requires
        formats_are(cx),
        is_word_format(p.codec as nat, p.width as int),
        vs.len() == p.count && t.len() == p.count,
        0 <= row_first(p, i) && row_first(p, i) + p.width * p.count <= b.len(),
        forall|e: int|
            0 <= e < vs.len() ==> small_at(
                b,
                row_first(p, i) + p.width * e,
                p.width as int,
                #[trigger] vs[e],
            ) && t[e] == vs[e] as real,
    ensures
        row_numbers(cx, p, i, b, t),
{
    let (o, w) = (row_first(p, i), p.width as int);
    assert forall|e: int| #![trigger t[e]] 0 <= e < p.count implies (cx.decode)(
        CodecId(p.codec as nat),
        0,
        seq![b.subrange(o + w * e, o + w * e + w)],
    ) == Scalar::Finite(t[e]) by {
        let at = o + w * e;
        assert(small_at(b, at, w, vs[e]));
        lemma_number_in(e, w, p.count as int);
        lemma_mul_is_commutative(w, p.count as int);
        let c = b.subrange(at, at + w);
        assert forall|j: int| 1 <= j < w implies #[trigger] c[j] == 0 by {
            assert(c[j] == b[at + j]);
        }
        assert(c[0] == b[at]);
        lemma_small_word(cx, p.codec as nat, w, c, vs[e]);
    }
}

/// Control: **a view of two rows does not hold a list of one**, so a second item that nobody spoke
/// of cannot pass.
proof fn control_second_row_left_out(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    v: View,
    a: Tensor,
    b: Tensor,
)
    requires
        rows_right(cx, m, args, v, seq![a, b]) && b.len() > 0,
    ensures
        !rows_right(cx, m, args, v, seq![a]),
{
    reveal(rows_right);
    let q = seq![1int, 0int, 0int];
    assert(in_box(args, q, v.rank, v.bounds));
}

} // verus!
