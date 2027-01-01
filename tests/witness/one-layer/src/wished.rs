//! **Results that are written down for words that a session has read**: the logits of a row are 1
//! at the token that was read of it and 0 elsewhere (`lemma_logits`), and then the sampler may
//! store the words that were read, in every row of its step (`lemma_words`). A token whose logit is
//! the largest is a right choice under any settings that leave one, and the sampler's facts ask for
//! such settings.
//!
//! The logits are made from the token. So this says what can be, and nothing of the logits that a
//! card computed.
use super::bytes::*;
use super::check::*;
use super::elements::*;
use super::facts::*;
use super::formats::*;
use super::frame::*;
use super::lengths::*;
use super::met::*;
use super::operators::*;
use super::ports::*;
use super::rows::*;
use super::starts::*;
use super::steps::*;
use super::values::*;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::acceptable;
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::lemma_whole;
use coral_op_dense::linear::Matmul;
use coral_op_dense::sample::always::*;
use coral_op_dense::sample::*;
use coral_plan_analysis::ranges::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::{lemma_all_hold, lin_c};
use coral_plan_units::unit::UnitLens;
use coral_plan_units::unit_sound::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::prefixes::{lemma_linear_prefix, prefix_of};
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::serial::can::left_all;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::apply;
use coral_spec::model::eval::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- The words that came back
/// The 8 bytes of row `r` in the block `b`, 0 past its ends.
// verus-lint: allow(bytes): what a host read brought back, which the results before it have to give
pub open spec fn row_bytes(b: Seq<u8>, r: int) -> Seq<u8> {
    Seq::new(
        8,
        |k: int|
            if 0 <= 8 * r + k < b.len() {
                b[8 * r + k]
            } else {
                0u8
            },
    )
}

/// The word of row `r`. Opaque, so that who names a word does not decode its 8 bytes.
#[verifier::opaque]
// verus-lint: allow(bytes): what a host read brought back, which the results before it have to give
pub open spec fn row_word(b: Seq<u8>, r: int) -> int {
    decode_word(WordKind::I64, row_bytes(b, r))
}

/// **The block is one word a row, `rows` of them.** The first `live` are tokens of a vocabulary of
/// `n`, and the others lie in the range that a sampler promises of a row without a request.
// verus-lint: allow(bytes): what a host read brought back, which the results before it have to give
pub open spec fn words_fit(b: Seq<u8>, n: int, rows: int, live: int) -> bool {
    &&& b.len() == 8 * rows
    &&& forall|r: int|
        0 <= r < rows ==> -2 <= #[trigger] row_word(b, r) < n && (r < live ==> row_word(b, r) >= 0)
}

/// Past the block's ends the word is 0.
proof fn lemma_word_outside(b: Seq<u8>, n: int, rows: int, live: int, r: int)
    requires
        words_fit(b, n, rows, live) && n >= 1,
    ensures
        -2 <= row_word(b, r) < n,
{
    if !(0 <= r < rows) {
        reveal(row_word);
        let x = row_bytes(b, r);
        assert(forall|k: int| 0 <= k < 8 ==> #[trigger] x[k] == 0u8);
        let (lo, hi) = (x.subrange(0, 4), x.subrange(4, 8));
        assert(lo[0] == 0 && lo[1] == 0 && lo[2] == 0 && lo[3] == 0);
        assert(hi[0] == 0 && hi[1] == 0 && hi[2] == 0 && hi[3] == 0);
    }
}

/// The bytes of a logit at `pt`: 1 at the row's token, 0 elsewhere, as `bf16`.
// verus-lint: allow(bytes): what a written-down result stores
pub open spec fn logit_at(b: Seq<u8>, n: int, pt: Point) -> Seq<u8> {
    if 0 <= pt[2] < n && pt[2] == row_word(b, pt[0]) {
        seq![0x80u8, 0x3Fu8]
    } else {
        seq![0u8, 0u8]
    }
}

/// **The memory has these logits** at each point of the view `v`.
#[verifier::opaque]
// verus-lint: allow(bytes): what a written-down result stores
pub open spec fn logits_say(m: Mem, args: Args, v: View, n: int, b: Seq<u8>) -> bool {
    forall|pt: Point| #[trigger]
        point_ok(m, args, v, pt) ==> cell_value(m, args, pt, v.cells[0]) == Some(logit_at(b, n, pt))
}

/// **The memory has the words of the block** at each point of the view `v`.
#[verifier::opaque]
// verus-lint: allow(bytes): what a written-down result stores
pub open spec fn words_say(m: Mem, args: Args, v: View, b: Seq<u8>) -> bool {
    forall|pt: Point| #[trigger]
        point_ok(m, args, v, pt) ==> cell_value(m, args, pt, v.cells[0]) == Some(
            row_bytes(b, pt[0]),
        )
}

// ---------------------------------------------------------------- A result with bytes of one's own
/// **There is a written-down result with these values and these bytes.**
proof fn lemma_with_bytes(
    sem: Sem,
    k: KernelContract,
    args: Args,
    near: ISet<DeviceId>,
    g: Mem,
    vals: IMap<(int, int), Tensor>,
    want: Wants,
) -> (x: Written)
    requires
        formed(k) && contract_on(args, near, k) && starts_right(k, args, g),
        values_good(sem, k, args, g, vals) && wants_right(sem.codecs, k, args, g, vals, want),
        fits(out_views(k), want),
    ensures
        x.right() && x.sem == sem && x.k == k && x.args == args && x.near == near && x.g == g
            && x.vals == vals && x.want == want,
{
    assert(apart(g, args, out_views(k))) by {
        reveal(starts_right);
    }
    let g1 = lemma_bytes_written(g, args, out_views(k), want);
    Written { sem, k, args, near, g, g1, want, vals }
}

/// An event that left a value at each byte that it stored changes nothing else.
pub proof fn lemma_only_stored(x: EventExecution, m: Mem)
    requires
        left_all(x),
    ensures
        same_outside(m, apply(m, x), x.stores),
{
    let m1 = apply(m, x);
    assert forall|a: Addr| #[trigger] x.stores.complement().contains(a) implies (
    m.bytes.contains_key(a) <==> m1.bytes.contains_key(a)) && (m.bytes.contains_key(a)
        ==> m.bytes[a] == m1.bytes[a]) by {
        assert(!x.stores.contains(a));
    }
}

// ---------------------------------------------------------------- The logits
/// The contract of the logits: one product of rows of `n` numbers, which it stores as `bf16`.
#[verifier::opaque]
pub open spec fn makes_logits(sem: Sem, k: KernelContract, ps: Seq<Ivl>, n: nat) -> bool {
    &&& k.events.len() == 1 && k.events[0].int_post.len() == 0
    &&& k.body.len() == 1 && k.outputs.len() == 1 && k.outputs[0].source == Operand::Body(0)
    &&& k.body[0].len == const_affine(n as int)
    &&& reads_as(sem.codecs, k.outputs[0].view.codec, CellFormat::Short)
        && k.outputs[0].view.cells[0].dtype.width == 2
    &&& exists|seen: Seq<PortSeen>, w: Seq<nat>|
        seen_right(sem, k, ps, seen) && #[trigger] takes_there::<Matmul>(sem, k, seen, w) && w[0]
            * w[1] == n
}

/// The logits of a row as numbers.
// verus-lint: allow(bytes): the block of words that the host read, as the session's record has it
spec fn hot(b: Seq<u8>, n: nat, r: int) -> Tensor {
    Seq::new(
        n,
        |e: int|
            if e == row_word(b, r) {
                1real
            } else {
                0real
            },
    )
}

/// The values of all rows.
// verus-lint: allow(bytes): the block of words that the host read, as the session's record has it
spec fn hot_values(b: Seq<u8>, n: nat) -> IMap<(int, int), Tensor> {
    IMap::new(|at: (int, int)| true, |at: (int, int)| hot(b, n, at.0))
}

/// What an operator with ports alone takes in is the same in the contract's words and in ours.
proof fn lemma_ports_alone(k: KernelContract, ev: UnitEvent, ins: Seq<Seq<Tensor>>, i: int)
    requires
        formed(k) && k.body.len() >= 1,
    ensures
        body_ins(k, ev, ins, i, 0) == args_of(k, ins, Seq::empty(), 0),
{
    assert forall|a: int| 0 <= a < k.body[0].args.len() implies #[trigger] body_ins(
        k,
        ev,
        ins,
        i,
        0,
    )[a] == args_of(k, ins, Seq::empty(), 0)[a] by {
        assert(body_operand(k, k.body[0].args[a], 0) && !goes_on(k.body[0].args[a])) by {
            reveal(formed);
        }
    }
    assert(body_ins(k, ev, ins, i, 0) =~= args_of(k, ins, Seq::empty(), 0));
}

/// These logits are right values.
proof fn lemma_hot_right(
    sem: Sem,
    k: KernelContract,
    ps: Seq<Ivl>,
    h: Here,
    l: UnitLens,
    n: nat,
    b: Seq<u8>,
)
    requires
        makes_logits(sem, k, ps, n) && formed(k) && starts_here(k, ps, h, l),
    ensures
        values_good(sem, k, h.args, h.m, hot_values(b, n)),
{
    reveal(makes_logits);
    let (cx, args, g, vals) = (sem.codecs, h.args, h.m, hot_values(b, n));
    let (seen, w) = choose|seen: Seq<PortSeen>, w: Seq<nat>|
        seen_right(sem, k, ps, seen) && #[trigger] takes_there::<Matmul>(sem, k, seen, w) && w[0]
            * w[1] == n;
    let v = k.outputs[0].view;
    lemma_short_bits(cx, v.codec);
    assert(seq![0x80u8, 0x3Fu8].len() == 2 && seq![0u8, 0u8].len() == 2);
    assert(can_mean(cx, v.codec, 2, 1real) && can_mean(cx, v.codec, 2, 0real));
    assert(can_store(cx, k, args, g, vals)) by {
        assert forall|o: int| 0 <= o < k.outputs.len() implies ((
        #[trigger] k.outputs[o]).source matches Operand::Body(c) ==> output_can(
            cx,
            k,
            args,
            g,
            vals,
            o,
            c,
        )) by {
            assert(o == 0);
        }
    }
    assert forall|i: int, c: int| 0 <= i < item_count(g, args, k) && 0 <= c < k.body.len() implies {
        item_inputs(cx, g, args, k, i) matches Some(ins) ==> {
            &&& #[trigger] vals.contains_key((i, c))
            &&& body_len(g, args, k, i, c) == Some(vals[(i, c)].len() as int)
            &&& (sem.policy.rel)(
                k.body[c].op,
                body_ins(
                    k,
                    unit_from(k.events.len(), event_from(k, args, g, g), args, vals, g),
                    ins,
                    i,
                    c,
                ),
                vals[(i, c)],
            )
        }
    } by {
        assert(c == 0);
        reveal_with_fuel(sum_words, 1);
        lemma_const_at(args, seq![i], n as int);
        if let Some(ins) = item_inputs(cx, g, args, k, i) {
            assert(as_seen(ins, seen)) by {
                reveal(seen_right);
                assert(0 <= i < h.n());
            }
            let ev = unit_from(k.events.len(), event_from(k, args, g, g), args, vals, g);
            lemma_ports_alone(k, ev, ins, i);
            let us = args_of(k, ins, Seq::empty(), 0);
            reveal(takes_there);
            lemma_any_product(w, us, vals[(i, 0)]);
            reveal(operator_is);
        }
    }
    reveal(values_right);
    reveal(facts_follow);
}

/// **The logits' unit can write these logits**, from a memory in which it starts right.
pub proof fn lemma_logits(
    sem: Sem,
    k: KernelContract,
    ps: Seq<Ivl>,
    (h, l): (Here, UnitLens),
    near: ISet<DeviceId>,
    n: nat,
    b: Seq<u8>,
) -> (x: Written)
    requires
        makes_logits(sem, k, ps, n) && formed(k) && contract_on(h.args, near, k),
        starts_here(k, ps, h, l) && starts_right(k, h.args, h.m),
    ensures
        x.right() && x.sem == sem && x.k == k && x.args == h.args && x.near == near && x.g == h.m,
        forall|m: Mem| #[trigger]
            alike(h.m, m, near) ==> logits_say(x.after(m), h.args, k.outputs[0].view, n as int, b),
{
    lemma_hot_right(sem, k, ps, h, l, n, b);
    let (cx, vals, v) = (sem.codecs, hot_values(b, n), k.outputs[0].view);
    let want: Wants = |o: int, pt: Point| logit_at(b, n as int, pt);
    assert(k.outputs.len() == 1 && k.outputs[0].source == Operand::Body(0) && k.events.len() == 1
        && k.events[0].int_post.len() == 0 && v.cells[0].dtype.width == 2 && reads_as(
        cx,
        v.codec,
        CellFormat::Short,
    )) by {
        reveal(makes_logits);
    }
    lemma_short_bits(cx, v.codec);
    assert(all_rows(k) is None && out_views(k)[0] == v);
    assert(wants_right(cx, k, h.args, h.m, vals, want)) by {
        assert forall|o: int, pt: Point| 0 <= o < k.outputs.len() implies {
            let y = #[trigger] want(o, pt);
            let e = elem_of(vals, pt[0], 0, pt[2]);
            y.len() == 2 && means(cx, v.codec, y, e)
        } by {
            assert(vals.contains_key((pt[0], 0)));
        }
        reveal(wants_right);
    }
    assert(fits(out_views(k), want)) by {
        assert forall|o: int, pt: Point| 0 <= o < out_views(k).len() implies (#[trigger] want(
            o,
            pt,
        )).len() == out_views(k)[o].cells[0].dtype.width by {
            assert(o == 0);
        }
    }
    let x = lemma_with_bytes(sem, k, h.args, near, h.m, vals, want);
    assert forall|m: Mem| #[trigger] alike(h.m, m, near) implies logits_say(
        x.after(m),
        h.args,
        v,
        n as int,
        b,
    ) by {
        assert forall|pt: Point| #[trigger] point_ok(x.after(m), h.args, v, pt) implies cell_value(
            x.after(m),
            h.args,
            pt,
            v.cells[0],
        ) == Some(logit_at(b, n as int, pt)) by {
            lemma_left_cell(x, m, 0, pt);
        }
        reveal(logits_say);
    }
    x
}

// ---------------------------------------------------------------- The sampler
/// The 4-byte word `z + y * i` of buffer `b`, at item `i`.
pub open spec fn setting_word(b: BufferId, y: int, z: int) -> Word {
    let at = Linear {
        constant: z,
        terms: seq![(y, Var::Dim(DimId(0)))],
        stride_terms: Seq::empty(),
    };
    Word { buffer: b, index: at, kind: WordKind::U32 }
}

/// The fact `c + s * W[z + y * i] >= 0` of each item `i`, where `W` are the 4-byte words of a
/// buffer.
pub open spec fn setting_fact(
    items: Linear,
    b: BufferId,
    y: int,
    z: int,
    c: int,
    s: int,
) -> MemAssert {
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![items],
        guards: Seq::empty(),
        conclusion: Affine { linear: lin_c(c), words: seq![(s, setting_word(b, y, z))] },
    }
}

/// `a` is `4 z + 4 y i + 4 e` at the element `e` of item `i`.
pub open spec fn setting_place(a: Affine, y: int, z: int) -> bool {
    &&& a.words.len() == 0 && a.linear.constant == 4 * z && a.linear.stride_terms.len() == 0
    &&& a.linear.terms.len() == 2 && a.linear.terms[0] == (4 * y, Var::Dim(DimId(0)))
        && a.linear.terms[1] == (4int, Var::Dim(DimId(2)))
}

/// **The contract asks for settings that leave a choice**: a top-p (setting 2) from 1 to the bits
/// of 1.0, and a min-p (setting 3) of at most these.
#[verifier::opaque]
pub open spec fn asks_settings(cx: CodecEnv, k: KernelContract, y: int, z: int) -> bool {
    let (q, pre) = (k.inputs[1], k.events[0].int_pre);
    let (i, b) = (k.items.linear, q.view.cells[0].buffer);
    &&& k.items.words.len() == 0 && q.zero.len() == 0 && plain_read(q.view) && q.view.rank == 3
    &&& q.view.cells[0].dtype.width == 4 && reads_as(
        cx,
        q.view.codec,
        CellFormat::Word(WordKind::U32),
    )
    &&& setting_place(q.view.cells[0].offset, y, z)
    &&& pre.contains(setting_fact(i, b, y, z + 2, -1, 1))
    &&& pre.contains(setting_fact(i, b, y, z + 2, 0x3f80_0000, -1))
    &&& pre.contains(setting_fact(i, b, y, z + 3, 0x3f80_0000, -1))
}

/// The contract of the sampler: it chooses among `n` logits a row, which it reads through the view
/// `v`, and stores `rows` words of 8 bytes.
#[verifier::opaque]
pub open spec fn chooses_words(
    sem: Sem,
    k: KernelContract,
    ps: Seq<Ivl>,
    v: View,
    n: nat,
    rows: nat,
) -> bool {
    let q = k.inputs[0];
    &&& k.events.len() == 1 && k.body.len() == 1 && k.outputs.len() == 1 && k.inputs.len() == 3
    &&& k.outputs[0].source == Operand::Body(0) && k.body[0].len == const_affine(1)
    &&& all_rows(k) is Some && all_rows(k)->0.bounds[0] == lin_c(rows as int) && 1 <= n <= MAX_VOCAB
    &&& reads_as(
        sem.codecs,
        k.outputs[0].view.codec,
        CellFormat::Word(WordKind::I64),
    )
    // It reads what the logits' unit wrote.
    &&& q.zero.len() == 0 && plain_read(q.view) && q.view.rank == 3 && v.rank == 3 && q.view.bounds
        == v.bounds && q.view.guards == v.guards && q.view.cells == v.cells
    &&& reads_as(sem.codecs, q.view.codec, CellFormat::Short)
    &&& k.body[0].args.len() == 3 && k.body[0].args[0] == Operand::Input(0) && k.body[0].args[1]
        == Operand::Input(1) && k.body[0].args[2] == Operand::Input(2)
    &&& exists|y: int, z: int| #[trigger] asks_settings(sem.codecs, k, y, z)
    &&& exists|seen: Seq<PortSeen>, xs: Seq<OpSeen>, fs: Seq<CellFormat>| #[trigger]
        walked(sem, k, ps, seen, xs, fs) && takes_there::<Sample>(sem, k, seen, seq![n])
            && xs[0].numbers == NumbersFrom::Words(n as u64)
}

/// `4 z + 4 y i + 4 e`.
proof fn lemma_setting_place(m: Mem, args: Args, a: Affine, y: int, z: int, i: int, e: int)
    requires
        setting_place(a, y, z),
    ensures
        eval_affine(m, args, seq![i, 0int, e], a) == Some(4 * (z + e + y * i)),
{
    reveal_with_fuel(sum_terms, 3);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
    let pt = seq![i, 0int, e];
    assert(pt[0] == i && pt[2] == e);
    vstd::arithmetic::mul::lemma_mul_is_associative(4, y, i);
}

/// Where that word is.
proof fn lemma_setting_word(args: Args, i: int, b: BufferId, y: int, z: int)
    requires
        args.base.contains_key(b),
    ensures
        word_addr(args, seq![i], setting_word(b, y, z)) == Some(
            addr_plus(args.base[b], 4 * (z + y * i)),
        ),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    let ts = seq![(y, Var::Dim(DimId(0)))];
    assert(ts[0] == (y, Var::Dim(DimId(0))));
}

/// **What a fact says of its word** at item `i`.
proof fn lemma_fact_word(
    m: Mem,
    args: Args,
    items: Linear,
    b: BufferId,
    (y, z): (int, int),
    (c, s): (int, int),
    i: int,
)
    requires
        holds(
            no_codecs(),
            m,
            args,
            IMap::empty(),
            setting_fact(items, b, y, z, c, s),
            IMap::empty(),
        ),
        eval_linear(args, Seq::empty(), items) matches Some(n) && 0 <= i < n,
    ensures
        word_value(m, args, seq![i], setting_word(b, y, z)) matches Some(d) && c + s * d >= 0,
{
    let (none, pt, w): (Point, Point, Word) = (Seq::empty(), seq![i], setting_word(b, y, z));
    assert(prefix_of(none, pt));
    lemma_linear_prefix(args, none, pt, items);
    let a = Affine { linear: lin_c(c), words: seq![(s, w)] };
    assert(in_box(args, pt, 1, seq![items]));
    assert(guards_hold(m, args, pt, Seq::<Affine>::empty()));
    lemma_all_hold(m, args, setting_fact(items, b, y, z, c, s), pt);
    reveal_with_fuel(sum_words, 2);
    assert(a.words[0].1 == w && a.words[0].0 == s);
    let d = word_value(m, args, pt, w)->0;
    assert(word_value(m, args, pt, w) is Some);
    lemma_bound_value(args, m, pt, c, s, w, d);
}

/// What a setting's cell means, by its fact's word.
proof fn lemma_setting_value(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    v: View,
    (y, z): (int, int),
    (i, e): (int, int),
    x: real,
)
    requires
        reads_number(cx, m, args, v, seq![i, 0int, e], x) && v.cells[0].dtype.width == 4,
        reads_as(cx, v.codec, CellFormat::Word(WordKind::U32)),
        setting_place(v.cells[0].offset, y, z),
    ensures
        word_value(m, args, seq![i], setting_word(v.cells[0].buffer, y, z + e)) == Some(x.floor()),
        x == x.floor() as real,
{
    reveal(reads_number);
    let (pt, c) = (seq![i, 0int, e], v.cells[0]);
    let bs = cell_value(m, args, pt, c)->0;
    lemma_setting_place(m, args, c.offset, y, z, i, e);
    lemma_setting_word(args, i, c.buffer, y, z + e);
    let d = decode_word(WordKind::U32, bs);
    assert((cx.decode)(v.codec, 0, seq![bs]) == Scalar::Finite(d as real)) by {
        reveal(reads_as);
        reveal(coral_plan_ir::plugin::library::decodes_word);
    }
    lemma_whole(d as real, d);
}

/// **What a fact says of setting `e` of item `i`.**
proof fn lemma_setting(
    cx: CodecEnv,
    k: KernelContract,
    m: Mem,
    args: Args,
    (y, z): (int, int),
    (i, e): (int, int),
    (c, s): (int, int),
    x: real,
)
    requires
        asks_settings(cx, k, y, z) && ints_hold(k.events[0].int_pre, m, args),
        k.events[0].int_pre.contains(
            setting_fact(k.items.linear, k.inputs[1].view.cells[0].buffer, y, z + e, c, s),
        ),
        reads_number(cx, m, args, k.inputs[1].view, seq![i, 0int, e], x) && 0 <= i < item_count(
            m,
            args,
            k,
        ),
    ensures
        x == x.floor() as real && c + s * x.floor() >= 0,
{
    let (v, pre, l) = (k.inputs[1].view, k.events[0].int_pre, k.items.linear);
    let b = v.cells[0].buffer;
    let a = setting_fact(l, b, y, z + e, c, s);
    let j = choose|j: int| 0 <= j < pre.len() && pre[j] == a;
    assert(holds(no_codecs(), m, args, IMap::empty(), pre[j], IMap::empty()));
    assert(k.items.words.len() == 0 && v.cells[0].dtype.width == 4 && reads_as(
        cx,
        v.codec,
        CellFormat::Word(WordKind::U32),
    ) && setting_place(v.cells[0].offset, y, z)) by {
        reveal(asks_settings);
    }
    assert(eval_linear(args, Seq::empty(), l) matches Some(n) && 0 <= i < n) by {
        reveal_with_fuel(sum_words, 1);
    }
    lemma_fact_word(m, args, l, b, (y, z + e), (c, s), i);
    lemma_setting_value(cx, m, args, v, (y, z), (i, e), x);
}

/// **The settings that an item reads leave a choice.**
proof fn lemma_settings_leave(
    cx: CodecEnv,
    k: KernelContract,
    m: Mem,
    args: Args,
    (y, z): (int, int),
    i: int,
    s: Tensor,
)
    requires
        asks_settings(cx, k, y, z) && ints_hold(k.events[0].int_pre, m, args),
        inputs_of(cx, m, args, k, i) is Some && 0 <= i < item_count(m, args, k) && k.inputs.len()
            == 3,
        inputs_of(cx, m, args, k, i)->0[1] == seq![s] && s.len() == 7,
    ensures
        1real <= s[2] <= 1065353216real && s[3] <= 1065353216real,
{
    let (b, l, pre) = (k.inputs[1].view.cells[0].buffer, k.items.linear, k.events[0].int_pre);
    assert(plain_port(k.inputs[1]) && pre.contains(setting_fact(l, b, y, z + 2, -1, 1))
        && pre.contains(setting_fact(l, b, y, z + 2, 0x3f80_0000, -1)) && pre.contains(
        setting_fact(l, b, y, z + 3, 0x3f80_0000, -1),
    )) by {
        reveal(asks_settings);
    }
    lemma_read_at(cx, m, args, k, i, 1, 2);
    lemma_read_at(cx, m, args, k, i, 1, 3);
    lemma_setting(cx, k, m, args, (y, z), (i, 2), (-1, 1), s[2]);
    lemma_setting(cx, k, m, args, (y, z), (i, 2), (0x3f80_0000, -1), s[2]);
    lemma_setting(cx, k, m, args, (y, z), (i, 3), (0x3f80_0000, -1), s[3]);
}

/// One logit that an item reads.
proof fn lemma_logit_read(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    (q, v): (View, View),
    n: nat,
    b: Seq<u8>,
    (i, e): (int, int),
    x: real,
)
    requires
        logits_say(m, args, v, n as int, b) && reads_number(cx, m, args, q, seq![i, 0int, e], x),
        q.rank == v.rank && q.bounds == v.bounds && q.guards == v.guards && q.cells == v.cells,
        reads_as(cx, q.codec, CellFormat::Short) && 0 <= e < n,
    ensures
        x == hot(b, n, i)[e],
{
    let pt = seq![i, 0int, e];
    reveal(reads_number);
    assert(point_ok(m, args, v, pt));
    assert(cell_value(m, args, pt, v.cells[0]) == Some(logit_at(b, n as int, pt))) by {
        reveal(logits_say);
    }
    lemma_short_bits(cx, q.codec);
}

/// The logits that an item reads are the row's.
proof fn lemma_reads_logits(
    cx: CodecEnv,
    k: KernelContract,
    m: Mem,
    args: Args,
    v: View,
    n: nat,
    b: Seq<u8>,
    i: int,
)
    requires
        logits_say(m, args, v, n as int, b) && inputs_of(cx, m, args, k, i) is Some
            && k.inputs.len() > 0,
        plain_port(k.inputs[0]) && v.rank == 3 && k.inputs[0].view.bounds == v.bounds
            && k.inputs[0].view.guards == v.guards && k.inputs[0].view.cells == v.cells,
        reads_as(cx, k.inputs[0].view.codec, CellFormat::Short),
        inputs_of(cx, m, args, k, i)->0[0].len() >= 1,
        inputs_of(cx, m, args, k, i)->0[0][0].len() == n,
    ensures
        inputs_of(cx, m, args, k, i)->0[0][0] == hot(b, n, i),
{
    let (t, q) = (inputs_of(cx, m, args, k, i)->0[0][0], k.inputs[0].view);
    assert forall|e: int| 0 <= e < n implies #[trigger] t[e] == hot(b, n, i)[e] by {
        lemma_read_at(cx, m, args, k, i, 0, e);
        lemma_logit_read(cx, m, args, (q, v), n, b, (i, e), t[e]);
    }
    assert(t =~= hot(b, n, i));
}

/// The words as values.
// verus-lint: allow(bytes): the block of words that the host read, as the session's record has it
spec fn word_values(b: Seq<u8>) -> IMap<(int, int), Tensor> {
    IMap::new(|at: (int, int)| true, |at: (int, int)| seq![row_word(b, at.0) as real])
}

/// The ports, the settings and the logits of the sampler, as `chooses_words` says them.
proof fn lemma_sampler_parts(
    sem: Sem,
    k: KernelContract,
    ps: Seq<Ivl>,
    v: View,
    n: nat,
    rows: nat,
) -> (r: (Seq<PortSeen>, (int, int)))
    requires
        chooses_words(sem, k, ps, v, n, rows),
    ensures
        seen_right(sem, k, ps, r.0) && takes_there::<Sample>(sem, k, r.0, seq![n]),
        asks_settings(sem.codecs, k, r.1.0, r.1.1),
        k.events.len() == 1 && k.inputs.len() == 3 && k.body.len() == 1 && 1 <= n <= MAX_VOCAB,
        plain_port(k.inputs[0]) && v.rank == 3 && k.inputs[0].view.bounds == v.bounds
            && k.inputs[0].view.guards == v.guards && k.inputs[0].view.cells == v.cells,
        reads_as(sem.codecs, k.inputs[0].view.codec, CellFormat::Short),
        k.body[0].args.len() == 3 && k.body[0].args[0] == Operand::Input(0) && k.body[0].args[1]
            == Operand::Input(1) && k.body[0].args[2] == Operand::Input(2),
{
    reveal(chooses_words);
    let (seen, xs, fs) = choose|seen: Seq<PortSeen>, xs: Seq<OpSeen>, fs: Seq<CellFormat>|
     #[trigger]
        walked(sem, k, ps, seen, xs, fs) && takes_there::<Sample>(sem, k, seen, seq![n])
            && xs[0].numbers == NumbersFrom::Words(n as u64);
    let (y, z) = choose|y: int, z: int| #[trigger] asks_settings(sem.codecs, k, y, z);
    reveal(walked);
    (seen, (y, z))
}

/// The sampler's three inputs: as many logits as there are tokens, seven settings that are whole
/// numbers, a position.
proof fn lemma_sampler_takes(
    sem: Sem,
    k: KernelContract,
    seen: Seq<PortSeen>,
    n: nat,
    ins: Seq<Seq<Tensor>>,
)
    requires
        takes_there::<Sample>(sem, k, seen, seq![n]) && as_seen(ins, seen) && ins.len() == 3,
        k.body[0].args.len() == 3 && k.body[0].args[0] == Operand::Input(0) && k.body[0].args[1]
            == Operand::Input(1) && k.body[0].args[2] == Operand::Input(2),
    ensures
        ins == seq![seq![ins[0][0]], seq![ins[1][0]], seq![ins[2][0]]],
        args_of(k, ins, Seq::empty(), 0) == ins,
        ins[0].len() == 1 && ins[0][0].len() == n && ins[1].len() == 1 && ins[1][0].len() == 7
            && ins[2][0].len() == 1,
        forall|j: int|
            0 <= j < 7 ==> #[trigger] ins[1][0][j] >= 0real && ins[1][0][j]
                == ins[1][0][j].floor() as real,
{
    let us = args_of(k, ins, Seq::empty(), 0);
    assert(us =~= ins);
    assert(Sample::takes(seq![n], us)) by {
        reveal(takes_there);
    }
    let lens = seq![n, SETTINGS_WORDS as nat, 1nat];
    assert(lens[0] == n && lens[1] == 7 && lens[2] == 1);
    assert(seq![n][0] == n);
    assert(one_of_each(us, lens));
    assert(us[0].len() == 1 && us[1].len() == 1 && us[2].len() == 1);
    lemma_three(ins, ins[0][0], ins[1][0], ins[2][0]);
}

/// The sampler accepts the word of row `i` over the inputs `ins`: logits that are made for it, and
/// settings that leave a choice.
proof fn lemma_choice_accepted(
    sem: Sem,
    k: KernelContract,
    seen: Seq<PortSeen>,
    n: nat,
    ins: Seq<Seq<Tensor>>,
    b: Seq<u8>,
    i: int,
)
    requires
        takes_there::<Sample>(sem, k, seen, seq![n]) && as_seen(ins, seen) && ins.len() == 3,
        k.body[0].args.len() == 3 && k.body[0].args[0] == Operand::Input(0) && k.body[0].args[1]
            == Operand::Input(1) && k.body[0].args[2] == Operand::Input(2),
        ins[0][0] == hot(b, n, i) && 0 <= row_word(b, i) < n <= MAX_VOCAB,
        1real <= ins[1][0][2] <= 1065353216real && ins[1][0][3] <= 1065353216real,
    ensures
        (sem.policy.rel)(
            k.body[0].op,
            args_of(k, ins, Seq::empty(), 0),
            seq![row_word(b, i) as real],
        ),
{
    lemma_sampler_takes(sem, k, seen, n, ins);
    let t = row_word(b, i) as nat;
    let one = seq![t as real];
    assert(ins[0][0][t as int] == 1real);
    lemma_sample_largest(n, ins[0][0], ins[1][0], ins[2][0], t);
    assert(acceptable::<Sample>(seq![n], ins, one));
    assert(operator_is::<Sample>(sem, k.body[0].op, seq![n])) by {
        reveal(takes_there);
    }
    assert((sem.policy.rel)(k.body[0].op, ins, one) == acceptable::<Sample>(seq![n], ins, one)) by {
        reveal(operator_is);
    }
}

/// What an item of the sampler reads, where the logits are made for its word.
proof fn lemma_item_read(
    sem: Sem,
    k: KernelContract,
    ps: Seq<Ivl>,
    (h, l): (Here, UnitLens),
    v: View,
    n: nat,
    rows: nat,
    b: Seq<u8>,
    i: int,
) -> (seen: Seq<PortSeen>)
    requires
        chooses_words(sem, k, ps, v, n, rows) && starts_here(k, ps, h, l),
        logits_say(h.m, h.args, v, n as int, b) && 0 <= i < item_count(h.m, h.args, k),
        inputs_of(sem.codecs, h.m, h.args, k, i) is Some,
    ensures
        ({
            let ins = inputs_of(sem.codecs, h.m, h.args, k, i)->0;
            &&& takes_there::<Sample>(sem, k, seen, seq![n]) && as_seen(ins, seen) && ins.len() == 3
            &&& ins[0][0] == hot(b, n, i) && 1real <= ins[1][0][2] <= 1065353216real && ins[1][0][3]
                <= 1065353216real
        }),
{
    let (cx, m, args) = (sem.codecs, h.m, h.args);
    let ins = inputs_of(cx, m, args, k, i)->0;
    let (seen, at) = lemma_sampler_parts(sem, k, ps, v, n, rows);
    assert(as_seen(ins, seen) && ins.len() == 3) by {
        reveal(inputs_of);
        reveal(seen_right);
        assert(0 <= i < h.n());
    }
    lemma_sampler_takes(sem, k, seen, n, ins);
    lemma_reads_logits(cx, k, m, args, v, n, b, i);
    lemma_settings_leave(cx, k, m, args, at, i, ins[1][0]);
    seen
}

/// **The sampler accepts the word of a row whose logits are made for it.**
proof fn lemma_word_accepted(
    sem: Sem,
    k: KernelContract,
    ps: Seq<Ivl>,
    (h, l): (Here, UnitLens),
    v: View,
    n: nat,
    rows: nat,
    b: Seq<u8>,
    i: int,
)
    requires
        chooses_words(sem, k, ps, v, n, rows) && starts_here(k, ps, h, l),
        logits_say(h.m, h.args, v, n as int, b) && 0 <= i < item_count(h.m, h.args, k),
        0 <= row_word(b, i) < n && inputs_of(sem.codecs, h.m, h.args, k, i) is Some,
    ensures
        (sem.policy.rel)(
            k.body[0].op,
            args_of(k, inputs_of(sem.codecs, h.m, h.args, k, i)->0, Seq::empty(), 0),
            seq![row_word(b, i) as real],
        ),
{
    let seen = lemma_item_read(sem, k, ps, (h, l), v, n, rows, b, i);
    let parts = lemma_sampler_parts(sem, k, ps, v, n, rows);
    lemma_choice_accepted(sem, k, seen, n, inputs_of(sem.codecs, h.m, h.args, k, i)->0, b, i);
}

/// These words are right values of the sampler, and its promised range follows from them.
proof fn lemma_words_right(
    sem: Sem,
    k: KernelContract,
    ps: Seq<Ivl>,
    (h, l): (Here, UnitLens),
    v: View,
    n: nat,
    rows: nat,
    b: Seq<u8>,
)
    requires
        chooses_words(sem, k, ps, v, n, rows) && formed(k) && starts_here(k, ps, h, l),
        logits_say(h.m, h.args, v, n as int, b),
        words_fit(b, n as int, rows as int, item_count(h.m, h.args, k)) && item_count(
            h.m,
            h.args,
            k,
        ) <= rows,
    ensures
        values_good(sem, k, h.args, h.m, word_values(b)),
{
    let (cx, args, g, vals) = (sem.codecs, h.args, h.m, word_values(b));
    let ev = unit_from(k.events.len(), event_from(k, args, g, g), args, vals, g);
    assert(values_right(sem, k, args, g, vals)) by {
        reveal(chooses_words);
        let c = k.outputs[0].view.codec;
        assert(k.outputs[0].view.cells[0].dtype.width == 8) by {
            lemma_out_view(k, 0);
        }
        lemma_can_mean_zero(cx, c, CellFormat::Word(WordKind::I64));
        assert forall|o: int| 0 <= o < k.outputs.len() implies ((
        #[trigger] k.outputs[o]).source matches Operand::Body(d) ==> output_can(
            cx,
            k,
            args,
            g,
            vals,
            o,
            d,
        )) by {
            assert(o == 0);
            assert forall|i: int, e: int| can_mean(cx, c, 8, #[trigger] elem_of(vals, i, 0, e)) by {
                assert(vals.contains_key((i, 0)));
                lemma_word_bytes(cx, c, row_bytes(b, i));
                reveal(row_word);
                assert(row_bytes(b, i).len() == 8);
            }
        }
        assert forall|i: int, d: int|
            0 <= i < item_count(g, args, k) && 0 <= d < k.body.len() implies {
            item_inputs(cx, g, args, k, i) matches Some(ins) ==> {
                &&& #[trigger] vals.contains_key((i, d))
                &&& body_len(g, args, k, i, d) == Some(vals[(i, d)].len() as int)
                &&& (sem.policy.rel)(k.body[d].op, body_ins(k, ev, ins, i, d), vals[(i, d)])
            }
        } by {
            assert(d == 0);
            reveal_with_fuel(sum_words, 1);
            lemma_const_at(args, seq![i], 1);
            if let Some(ins) = item_inputs(cx, g, args, k, i) {
                assert(0 <= row_word(b, i) < n);
                reveal(inputs_of);
                lemma_word_accepted(sem, k, ps, (h, l), v, n, rows, b, i);
                lemma_ports_alone(k, ev, ins, i);
            }
        }
        reveal(values_right);
    }
    lemma_range_follows(sem, k, ps, (h, l), v, n, rows, b);
}

/// What the walk over the sampler has found of its choice, and of the range that it promises.
proof fn lemma_sampler_promises(
    sem: Sem,
    k: KernelContract,
    ps: Seq<Ivl>,
    v: View,
    n: nat,
    rows: nat,
) -> (xs: Seq<OpSeen>)
    requires
        chooses_words(sem, k, ps, v, n, rows),
    ensures
        xs.len() == 1 && xs[0].numbers == NumbersFrom::Words(n as u64) && k.events.len() == 1 && 1
            <= n <= MAX_VOCAB,
        forall|j: int|
            0 <= j < k.events.last().int_post.len() ==> fact_known(
                sem.codecs,
                k,
                ps,
                xs,
                #[trigger] k.events.last().int_post[j],
            ),
{
    reveal(chooses_words);
    let (seen, xs, fs) = choose|seen: Seq<PortSeen>, xs: Seq<OpSeen>, fs: Seq<CellFormat>|
     #[trigger]
        walked(sem, k, ps, seen, xs, fs) && takes_there::<Sample>(sem, k, seen, seq![n])
            && xs[0].numbers == NumbersFrom::Words(n as u64);
    reveal(walked);
    xs
}

/// The range that the sampler promises follows from the words.
proof fn lemma_range_follows(
    sem: Sem,
    k: KernelContract,
    ps: Seq<Ivl>,
    (h, l): (Here, UnitLens),
    v: View,
    n: nat,
    rows: nat,
    b: Seq<u8>,
)
    requires
        chooses_words(sem, k, ps, v, n, rows) && formed(k) && starts_here(k, ps, h, l),
        words_fit(b, n as int, rows as int, item_count(h.m, h.args, k)),
    ensures
        facts_follow(sem.codecs, k, h.args, h.m, word_values(b)),
{
    let xs = lemma_sampler_promises(sem, k, ps, v, n, rows);
    let vals = word_values(b);
    assert forall|c: int| 0 <= c < xs.len() implies words_below(
        vals,
        c,
        #[trigger] xs[c].numbers,
    ) by {
        assert forall|i: int, e: int|
            {
                let x = #[trigger] elem_of(vals, i, 0, e);
                x == 0real || (whole_word(x) && x.floor() < n)
            } by {
            assert(vals.contains_key((i, 0)));
            lemma_word_outside(b, n as int, rows as int, item_count(h.m, h.args, k), i);
            lemma_whole(row_word(b, i) as real, row_word(b, i));
        }
    }
    lemma_facts(sem.codecs, k, ps, xs, h.args, h.m, vals);
}

/// The bytes that the sampler stores: the words that were read, in every row.
// verus-lint: allow(bytes): what a written-down result stores
pub open spec fn stored_words(b: Seq<u8>) -> Wants {
    |o: int, pt: Point|
        if pt[2] == 0 {
            row_bytes(b, pt[0])
        } else {
            no_bytes(8)
        }
}

/// **The sampler can store the words that were read**, from a memory in which it starts right and
/// the logits are made for them.
pub proof fn lemma_words(
    sem: Sem,
    k: KernelContract,
    ps: Seq<Ivl>,
    (h, l): (Here, UnitLens),
    near: ISet<DeviceId>,
    v: View,
    n: nat,
    rows: nat,
    b: Seq<u8>,
) -> (x: Written)
    requires
        chooses_words(sem, k, ps, v, n, rows) && formed(k) && contract_on(h.args, near, k),
        starts_here(k, ps, h, l) && starts_right(k, h.args, h.m),
        logits_say(h.m, h.args, v, n as int, b),
        words_fit(b, n as int, rows as int, item_count(h.m, h.args, k)) && item_count(
            h.m,
            h.args,
            k,
        ) <= rows,
    ensures
        x.right() && x.sem == sem && x.k == k && x.args == h.args && x.near == near && x.g == h.m,
        forall|m: Mem| #[trigger]
            alike(h.m, m, near) ==> words_say(x.after(m), h.args, all_rows(k)->0, b),
{
    lemma_words_right(sem, k, ps, (h, l), v, n, rows, b);
    let (cx, vals, want, c) = (
        sem.codecs,
        word_values(b),
        stored_words(b),
        k.outputs[0].view.codec,
    );
    assert(k.outputs.len() == 1 && k.outputs[0].source == Operand::Body(0) && all_rows(k) is Some
        && reads_as(cx, c, CellFormat::Word(WordKind::I64))) by {
        reveal(chooses_words);
    }
    lemma_out_view(k, 0);
    let w = all_rows(k)->0;
    assert(wants_right(cx, k, h.args, h.m, vals, want)) by {
        assert forall|o: int, pt: Point| 0 <= o < k.outputs.len() implies {
            let y = #[trigger] want(o, pt);
            y.len() == 8 && means(cx, c, y, elem_of(vals, pt[0], 0, pt[2]))
        } by {
            assert(vals.contains_key((pt[0], 0)));
            if pt[2] == 0 {
                lemma_word_bytes(cx, c, row_bytes(b, pt[0]));
                reveal(row_word);
            } else {
                lemma_no_word(cx, c);
            }
        }
        reveal(wants_right);
    }
    assert(fits(out_views(k), want)) by {
        assert forall|o: int, pt: Point| 0 <= o < out_views(k).len() implies (#[trigger] want(
            o,
            pt,
        )).len() == out_views(k)[o].cells[0].dtype.width by {
            assert(o == 0);
        }
    }
    let x = lemma_with_bytes(sem, k, h.args, near, h.m, vals, want);
    assert forall|m: Mem| #[trigger] alike(h.m, m, near) implies words_say(
        x.after(m),
        h.args,
        w,
        b,
    ) by {
        assert forall|pt: Point| #[trigger] point_ok(x.after(m), h.args, w, pt) implies cell_value(
            x.after(m),
            h.args,
            pt,
            w.cells[0],
        ) == Some(row_bytes(b, pt[0])) by {
            lemma_row_point(h.args, w, pt);
            lemma_left_cell(x, m, 0, pt);
        }
        reveal(words_say);
    }
    x
}

/// 8 bytes 0 are the word 0.
proof fn lemma_no_word(cx: CodecEnv, c: CodecId)
    requires
        reads_as(cx, c, CellFormat::Word(WordKind::I64)),
    ensures
        means(cx, c, no_bytes(8), 0real),
{
    let b = no_bytes(8);
    lemma_word_bytes(cx, c, b);
    let (lo, hi) = (b.subrange(0, 4), b.subrange(4, 8));
    assert(lo[0] == 0 && lo[1] == 0 && lo[2] == 0 && lo[3] == 0);
    assert(hi[0] == 0 && hi[1] == 0 && hi[2] == 0 && hi[3] == 0);
}

} // verus!
