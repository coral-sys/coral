//! The replicated sampler meets its contract, on any execution of one item where both ranks' copies
//! of the logits, the words and the position hold the same values, and both ranks store the token
//! the policy accepts on them.
//!
//! Its two launches are two events. The body reads rank 0's three ports; rank 1's are their
//! mirrors. The words, the position and the token are integer tables: `lemma_table_holds`
//! (packed_rows) reads one from its bytes.
use crate::head_model::*;
use crate::head_units::*;
use crate::model::*;
use crate::local::*;
use crate::token::*;
use crate::sampler::*;
use crate::one_item::*;
use crate::packed_rows::*;
use crate::table::*;
#[cfg(verus_keep_ghost)]
use crate::serve_entry::lemma_we_int_slot;
use crate::serve_meets_head::*;
use crate::serve_meets_run::*;
use crate::serve_run::*;
use crate::serve_trace::*;
use crate::tile::*;
use crate::unit::*;
use crate::units::*;
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::{lemma_sample_greedy, lemma_sample_wf, Sample, SETTINGS_WORDS};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::lemma_exact_acceptable;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use crate::terms::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What an execution supplies
/// Rank `q`'s arguments: one item, a row of `v` logits, and its three tables placed.
pub open spec fn sampler_rank_args(args: Args, q: nat, v: nat) -> bool {
    tile_ok(args, t_logits(q), 1, v) && table_ok(args, b_words(q), 1) && table_ok(args, b_pos(q), 1)
        && table_ok(args, b_token(q), 1)
}

/// Both ranks' arguments.
#[verifier::opaque]
pub open spec fn sampler_args(args: Args, v: nat) -> bool {
    sampler_rank_args(args, 0, v) && sampler_rank_args(args, 1, v)
}

/// Rank `q`'s inputs in `m`: its logits `l`, words `w` and position `p`.
pub open spec fn sampler_inputs_read(
    cx: CodecEnv,
    c: SampleCodecs,
    m: Mem,
    args: Args,
    q: nat,
    l: Tensor,
    w: Tensor,
    p: Tensor,
) -> bool {
    &&& row_decodes(cx, c.real, m, args.base[b_logits(q)], elem_bytes(), l)
    &&& row_decodes(cx, c.word, m, args.base[b_words(q)], 4, w)
    &&& row_decodes(cx, c.long, m, args.base[b_pos(q)], 8, p)
}

/// The sampler has one item, reads ports 0 to 2 and stores its one body node on both ranks.
pub proof fn lemma_sampler_shape(c: SampleCodecs, ev: UnitEvent)
    requires
        ev.args.ints.contains_key(p_b()) && ev.args.ints[p_b()] == 1,
    ensures
        one_item(sampler_contract(c), ev),
        computes_picked(sampler_contract(c), seq![0nat, 1nat, 2nat]),
        body_len(entry(ev), ev.args, sampler_contract(c), 0, 0) == Some(1int),
{
    lemma_no_pin();
    let (k, ps) = (sampler_contract(c), seq![0nat, 1nat, 2nat]);
    lemma_sampler_contract(c);
    lemma_lin_var(ev.args, Seq::empty(), Var::Param(p_b()), 1);
    lemma_aff_without_words(entry(ev), ev.args, Seq::empty(), param(p_b()));
    lemma_lin_const(ev.args, seq![0int], 1);
    lemma_aff_without_words(entry(ev), ev.args, seq![0int], lin(1, seq![]));
    assert(one_item(k, ev)) by {
        reveal(one_item);
        assert forall|p: int| 0 <= p < k.inputs.len() implies (#[trigger] k.inputs[p]).members
            == one_member() && k.inputs[p].pin.get() is None && k.inputs[p].zero.len() == 0 by {
            assert(p == 0 || p == 1 || p == 2 || p == 3 || p == 4 || p == 5);
        }
    }
    assert(computes_picked(k, ps)) by {
        reveal(computes_picked);
        assert forall|a: int| 0 <= a < ps.len() implies #[trigger] k.body[0].args[a]
            == Operand::Input(ps[a]) && ps[a] < k.inputs.len() by {
            assert(a == 0 || a == 1 || a == 2);
        }
        assert forall|o: int| 0 <= o < k.outputs.len() implies (#[trigger] k.outputs[o]).source
            == Operand::Body(0) by {
            assert(o == 0 || o == 1);
        }
    }
}

/// Rank `q`'s three views read its three tensors.
pub proof fn lemma_sampler_rank_ports(
    c: SampleCodecs,
    cx: CodecEnv,
    m: Mem,
    args: Args,
    q: nat,
    l: Tensor,
    w: Tensor,
    p: Tensor,
)
    requires
        sampler_rank_args(args, q, l.len()),
        w.len() == words() && p.len() == 1,
        sampler_inputs_read(cx, c, m, args, q, l, w, p),
    ensures
        row_reads(cx, m, args, tile_view(t_logits(q), c.real), l),
        row_reads(cx, m, args, words_view(q, c), w),
        row_reads(cx, m, args, pos_view(q, c), p),
{
    lemma_tile_holds(cx, m, args, t_logits(q), c.real, l);
    lemma_table_holds(cx, m, args, b_words(q), 4, c.word, w);
    lemma_table_holds(cx, m, args, b_pos(q), 8, c.long, p);
}

/// The six ports: rank 0's three tensors, then rank 1's copies of them.
pub proof fn lemma_sampler_ports(
    c: SampleCodecs,
    cx: CodecEnv,
    ev: UnitEvent,
    l: Tensor,
    w: Tensor,
    p: Tensor,
)
    requires
        sampler_args(ev.args, l.len()),
        w.len() == words() && p.len() == 1,
        sampler_inputs_read(cx, c, entry(ev), ev.args, 0, l, w, p),
        sampler_inputs_read(cx, c, entry(ev), ev.args, 1, l, w, p),
    ensures
        ports_read(cx, sampler_contract(c), ev, seq![l, w, p, l, w, p]),
{
    // Hidden: 125,783 with it, 179,652 without (dearest of four seeds).
    hide(member_tensor);
    let (k, xs) = (sampler_contract(c), seq![l, w, p, l, w, p]);
    lemma_sampler_contract(c);
    reveal(sampler_args);
    lemma_sampler_rank_ports(c, cx, entry(ev), ev.args, 0, l, w, p);
    lemma_sampler_rank_ports(c, cx, entry(ev), ev.args, 1, l, w, p);
    reveal(ports_read);
    assert forall|i: int| 0 <= i < xs.len() implies row_reads(
        cx,
        entry(ev),
        ev.args,
        (#[trigger] k.inputs[i]).view,
        xs[i],
    ) by {
        assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4 || i == 5);
    }
}

/// Both ranks' token tables hold the token.
pub proof fn lemma_sampler_outs(c: SampleCodecs, cx: CodecEnv, ev: UnitEvent, v: nat, t: Tensor)
    requires
        sampler_args(ev.args, v),
        t.len() == 1,
        row_decodes(cx, c.long, exit(ev), ev.args.base[b_token(0)], 8, t),
        row_decodes(cx, c.long, exit(ev), ev.args.base[b_token(1)], 8, t),
    ensures
        outputs_store(
            cx,
            sampler_contract(c),
            ev,
            Seq::new(sampler_contract(c).outputs.len(), |o: int| t),
        ),
{
    let k = sampler_contract(c);
    let ys = Seq::new(k.outputs.len(), |o: int| t);
    lemma_sampler_contract(c);
    reveal(sampler_args);
    lemma_table_holds(cx, exit(ev), ev.args, b_token(0), 8, c.long, t);
    lemma_table_holds(cx, exit(ev), ev.args, b_token(1), 8, c.long, t);
    reveal(outputs_store);
    assert forall|o: int| 0 <= o < ys.len() implies row_stores(
        cx,
        exit(ev),
        ev.args,
        (#[trigger] k.outputs[o]).view,
        ys[o],
    ) by {
        assert(o == 0 || o == 1);
    }
}

/// The sampler has two events, one a rank, and its one body node samples.
proof fn lemma_sampler_two_events(c: SampleCodecs)
    ensures
        sampler_contract(c).events.len() == 2,
        sampler_contract(c).body.len() == 1,
        sampler_contract(c).body[0].op == op_sample(),
{
    lemma_sampler_contract(c);
}

/// **The replicated sampler meets its contract**: both ranks read the same logits `l`, words `w`
/// and position `p`, both store the token `t`, the policy accepts `t` on them, and each launch
/// touched only its own views.
pub proof fn lemma_sampler_meets(
    c: SampleCodecs,
    sem: Sem,
    ev: UnitEvent,
    l: Tensor,
    w: Tensor,
    p: Tensor,
    t: Tensor,
)
    requires
        sampler_args(ev.args, l.len()),
        w.len() == words() && p.len() == 1 && t.len() == 1,
        ev.events.len() == 2,
        event_confined(sampler_contract(c), ev, 0),
        event_confined(sampler_contract(c), ev, 1),
        sampler_inputs_read(sem.codecs, c, entry(ev), ev.args, 0, l, w, p),
        sampler_inputs_read(sem.codecs, c, entry(ev), ev.args, 1, l, w, p),
        row_decodes(sem.codecs, c.long, exit(ev), ev.args.base[b_token(0)], 8, t),
        row_decodes(sem.codecs, c.long, exit(ev), ev.args.base[b_token(1)], 8, t),
        ev.body_values.contains_key((0int, 0int)) && ev.body_values[(0int, 0int)] == t,
        (sem.policy.rel)(op_sample(), one_member_each(seq![l, w, p]), t),
    ensures
        meets(sampler_contract(c), sem, ev),
        no_item_faulted(sem.codecs, sampler_contract(c), ev),
{
    let (k, ps, xs) = (sampler_contract(c), seq![0nat, 1nat, 2nat], seq![l, w, p, l, w, p]);
    lemma_sampler_two_events(c);
    assert(ev.args.ints.contains_key(p_b()) && ev.args.ints[p_b()] == 1) by {
        reveal(sampler_args);
    }
    lemma_sampler_shape(c, ev);
    assert forall|j: int| 0 <= j < k.events.len() implies #[trigger] event_confined(k, ev, j) by {
        assert(j == 0 || j == 1);
    }
    lemma_events_safe(k, ev);
    lemma_sampler_ports(c, sem.codecs, ev, l, w, p);
    lemma_sampler_outs(c, sem.codecs, ev, l.len(), t);
    assert(picked(xs, ps) =~= seq![l, w, p]);
    assert(body_value_is(k, sem, ev, picked(xs, ps), t)) by {
        reveal(body_value_is);
    }
    lemma_compute_picked_meets(k, sem, ev, ps, xs, t);
}

// ---------------------------------------------------------------- The sampler on the run
/// Every byte of a one-row table at its own slot is in the table's footprint and among the bytes it
/// may write.
pub proof fn lemma_sampler_table_bytes(
    rec: nat,
    m: Mem,
    b: nat,
    w: nat,
    n: nat,
    codec: CodecId,
    x: Addr,
)
    requires
        table_ok(run_args(rec), BufferId(b), 1),
        run_args(rec).base[BufferId(b)] == run_addr(b),
        run_size(b) == w * n,
        w > 0,
        in_buf(x, b),
    ensures
        view_footprint(m, run_args(rec), table_view(BufferId(b), w, n, codec)).contains(x),
        view_write_bytes(m, run_args(rec), table_view(BufferId(b), w, n, codec)).contains(x),
{
    let (args, v) = (run_args(rec), table_view(BufferId(b), w, n, codec));
    let off = x.offset - 256 * b;
    let e = off / (w as int);
    let pt: Point = seq![0int, 0int, e];
    lemma_table_view(BufferId(b), w, n, codec);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(off, w as int);
    vstd::arithmetic::div_mod::lemma_mod_bound(off, w as int);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(off, w as int);
    vstd::arithmetic::div_mod::lemma_multiply_divide_lt(off, w as int, n as int);
    assert(0 <= e < n && w * e <= off < w * e + w);
    lemma_table_point(m, args, BufferId(b), w, n, codec, 1, pt);
    lemma_table_cell(m, args, BufferId(b), w, n, pt);
    vstd::arithmetic::mul::lemma_mul_basics((w * n) as int);
    assert(pt[0] == 0 && (w * n) * pt[0] == 0);
    assert(cell_bytes(m, args, pt, v.cells[0]).contains(x));
    assert(cell_bytes(m, args, pt, v.write_units[0]).contains(x));
    assert(cells_bytes(m, args, pt, v.cells).contains(x) && cells_bytes(
        m,
        args,
        pt,
        v.write_units,
    ).contains(x));
    assert(point_ok(m, args, v, pt));
}

/// Read view `p` of `e` is the one-row table over buffer `b`, so `e` covers `b`.
pub proof fn lemma_sampler_reads_table(
    rec: nat,
    e: AtomicEvent,
    m: Mem,
    p: int,
    b: nat,
    w: nat,
    n: nat,
    codec: CodecId,
)
    requires
        0 <= p < e.reads.len(),
        e.reads[p] == table_view(BufferId(b), w, n, codec),
        table_ok(run_args(rec), BufferId(b), 1),
        run_args(rec).base[BufferId(b)] == run_addr(b),
        run_size(b) == w * n,
        w > 0,
    ensures
        sr_reads(rec, e, m, b),
{
    reveal(sr_reads);
    assert forall|x: Addr| #[trigger] in_buf(x, b) implies views_footprint(
        m,
        run_args(rec),
        e.reads,
    ).contains(x) by {
        lemma_sampler_table_bytes(rec, m, b, w, n, codec, x);
        assert(view_footprint(m, run_args(rec), e.reads[p]).contains(x));
    }
}

/// Written view `p` of `e` is the one-row table over buffer `b`.
pub proof fn lemma_sampler_writes_table(
    rec: nat,
    e: AtomicEvent,
    m: Mem,
    p: int,
    b: nat,
    w: nat,
    n: nat,
    codec: CodecId,
)
    requires
        0 <= p < e.writes.len(),
        e.writes[p] == table_view(BufferId(b), w, n, codec),
        table_ok(run_args(rec), BufferId(b), 1),
        run_args(rec).base[BufferId(b)] == run_addr(b),
        run_size(b) == w * n,
        w > 0,
    ensures
        sr_writes(rec, e, m, b),
{
    reveal(sr_writes);
    assert forall|x: Addr| #[trigger] in_buf(x, b) implies views_write_bytes(
        m,
        run_args(rec),
        e.writes,
    ).contains(x) by {
        lemma_sampler_table_bytes(rec, m, b, w, n, codec, x);
        assert(view_write_bytes(m, run_args(rec), e.writes[p]).contains(x));
    }
}

/// Rank `q`'s three tables and token table are placed at their own slots in a serving record.
pub proof fn lemma_sampler_tables(rec: nat, q: nat)
    requires
        rec == 1 || rec == 2,
        q < 2,
    ensures
        table_ok(run_args(rec), b_words(q), 1) && run_args(rec).base[b_words(q)] == run_addr(
            44 + q,
        ),
        table_ok(run_args(rec), b_pos(q), 1) && run_args(rec).base[b_pos(q)] == run_addr(46 + q),
        table_ok(run_args(rec), b_token(q), 1) && run_args(rec).base[b_token(q)] == run_addr(
            42 + q,
        ),
        tile_ok(run_args(rec), t_logits(q), 1, 2) && run_args(rec).base[b_logits(q)] == run_addr(
            40 + q,
        ),
{
    lemma_run_ints(rec);
    lemma_run_base(rec);
    lemma_head_tiles(rec, q);
    assert(run_buffer(b_words(q)) && run_buffer(b_pos(q)) && run_buffer(b_token(q)) && run_buffer(
        b_logits(q),
    ));
}

/// Rank `q`'s sampler event of serving record `rec` loads only what its read views cover.
pub proof fn lemma_sampler_loads(rec: nat, q: nat)
    requires
        rec == 1 || rec == 2,
        q < 2,
    ensures
        wit_loads(op_index(rec, 24, q)).subset_of(
            views_footprint(
                wit_mem(op_index(rec, 24, q)),
                run_args(rec),
                sampler_event(q, sample_codecs(wit_codec())).reads,
            ),
        ),
{
    let c = sample_codecs(wit_codec());
    let j = op_index(rec, 24, q);
    let (m, e) = (wit_mem(j), sampler_event(q, c));
    lemma_op_index(rec, 24, q);
    lemma_sampler_tables(rec, q);
    lemma_serving_state_reads_tile(rec, e, m, 0, t_logits(q), c.real);
    lemma_sampler_reads_table(rec, e, m, 1, 44 + q, 4, words(), c.word);
    lemma_sampler_reads_table(rec, e, m, 2, 46 + q, 8, 1, c.long);
    assert forall|b: nat| #[trigger] reads_at(j, b) implies sr_reads(rec, e, m, b) by {
        reveal(reads_at);
        assert(op_record(j) == rec && op_place(j) == 24 + q);
        assert(b == 40 + q || b == 44 + q || b == 46 + q);
    }
    assert forall|x: Addr| #[trigger] wit_loads(j).contains(x) implies views_footprint(
        m,
        run_args(rec),
        e.reads,
    ).contains(x) by {
        let b = choose|b: nat| reads_at(j, b) && #[trigger] in_buf(x, b);
        assert(sr_reads(rec, e, m, b));
        reveal(sr_reads);
    }
}

/// Rank `q`'s sampler event of serving record `rec` stores only what its written views cover.
pub proof fn lemma_sampler_stores(rec: nat, q: nat)
    requires
        rec == 1 || rec == 2,
        q < 2,
    ensures
        wit_stores(op_index(rec, 24, q)).subset_of(
            views_write_bytes(
                wit_mem(op_index(rec, 24, q)),
                run_args(rec),
                sampler_event(q, sample_codecs(wit_codec())).writes,
            ),
        ),
{
    let c = sample_codecs(wit_codec());
    let j = op_index(rec, 24, q);
    let (m, e) = (wit_mem(j), sampler_event(q, c));
    lemma_op_index(rec, 24, q);
    lemma_sampler_tables(rec, q);
    lemma_sampler_writes_table(rec, e, m, 0, 42 + q, 8, 1, c.long);
    assert forall|b: nat| #[trigger] writes_at(j, b) implies sr_writes(rec, e, m, b) by {
        reveal(writes_at);
        assert(op_record(j) == rec && op_place(j) == 24 + q);
        assert(b == 42 + q);
    }
    assert forall|x: Addr| #[trigger] wit_stores(j).contains(x) implies views_write_bytes(
        m,
        run_args(rec),
        e.writes,
    ).contains(x) by {
        let b = choose|b: nat| writes_at(j, b) && #[trigger] in_buf(x, b);
        assert(sr_writes(rec, e, m, b));
        reveal(sr_writes);
    }
}

/// Rank `q`'s sampler event of serving record `rec` touched only its views and promised nothing.
pub proof fn lemma_sampler_confined(rec: nat, q: nat)
    requires
        rec == 1 || rec == 2,
        q < 2,
    ensures
        event_confined(sampler_contract(sample_codecs(wit_codec())), wit_unit(rec, 24), q as int),
{
    let c = sample_codecs(wit_codec());
    let k = sampler_contract(c);
    let j = op_index(rec, 24, q);
    let ev = wit_unit(rec, 24);
    lemma_sampler_contract(c);
    assert(k.events[q as int] == sampler_event(q, c));
    lemma_op_index(rec, 24, q);
    lemma_witness_unit(rec, 24);
    lemma_witness_mem_step(j);
    assert(ev.events[q as int] == wit_event(j));
    assert(ev.args == run_args(rec));
    lemma_sampler_loads(rec, q);
    lemma_sampler_stores(rec, q);
    reveal(event_confined);
}

/// Serving record `rec`'s sampler reads the logits `[1, 2]`, words 0 and position `rec - 1` on both
/// ranks, and both ranks store the token 1.
pub proof fn lemma_sampler_values(rec: nat, q: nat)
    requires
        rec == 1 || rec == 2,
        q < 2,
    ensures
        sampler_inputs_read(
            wit_codecs(),
            sample_codecs(wit_codec()),
            wit_mem(op_index(rec, 24, 0)),
            run_args(rec),
            q,
            seq![1real, 2real],
            Seq::new(7, |e: int| 0real),
            seq![(rec - 1) as real],
        ),
        row_decodes(
            wit_codecs(),
            sample_codecs(wit_codec()).long,
            wit_mem(op_index(rec, 24, 0) + 2),
            run_args(rec).base[b_token(q)],
            8,
            seq![1real],
        ),
{
    let (c, j) = (sample_codecs(wit_codec()), op_index(rec, 24, 0));
    lemma_witness_sample_codecs();
    lemma_sampler_tables(rec, q);
    lemma_serving_state_row(rec, j, 40 + q);
    lemma_we_int_slot(j, 44 + q);
    lemma_we_int_slot(j, 46 + q);
    lemma_we_int_slot(j + 2, 42 + q);
    reveal(sr_vals);
    assert(op_record(j) == rec && op_place(j) == 24);
    assert(sr_vals(j, 40 + q) =~= seq![1real, 2real]);
    assert(sr_vals(j, 44 + q) =~= Seq::new(7, |e: int| 0real));
    assert(sr_vals(j, 46 + q) =~= seq![(rec - 1) as real]);
    assert(sr_vals(j + 2, 42 + q) =~= seq![1real]);
}

/// The policy's sampler accepts token 1 on the logits `[1, 2]` at temperature 0, whatever the
/// position.
pub proof fn lemma_sampler_rel(l: Tensor, w: Tensor, p: Tensor, t: Tensor)
    requires
        l == seq![1real, 2real],
        w.len() == SETTINGS_WORDS && w[0] == 0real,
        p.len() == 1,
        t == seq![1real],
    ensures
        (wit_sem().policy.rel)(op_sample(), one_member_each(seq![l, w, p]), t),
{
    lemma_witness_policy();
    let ins = one_member_each(seq![l, w, p]);
    assert(ins =~= seq![seq![l], seq![w], seq![p]]);
    lemma_sample_greedy(l, w, p, 1);
    lemma_sample_wf(sample_words());
    lemma_exact_acceptable::<Sample>(sample_words(), ins, t);
    assert(op_sample() != op_slice(0) && op_sample() != op_slice(1) && op_sample() != op_hslice(0)
        && op_sample() != op_hslice(1));
    assert(op_sample() != op_norm() && op_sample() != op_fnorm() && op_sample() != op_part(0)
        && op_sample() != op_part(1));
    assert(op_sample() != op_hpart(0) && op_sample() != op_hpart(1) && op_sample() != op_add()
        && op_sample() != op_concat());
}

/// Serving record `rec`'s sampler unit: one item, its two events, its entry and exit memories and
/// its body value.
pub proof fn lemma_sampler_unit(rec: nat)
    requires
        rec == 1 || rec == 2,
    ensures
        sampler_args(wit_unit(rec, 24).args, 2),
        wit_unit(rec, 24).events.len() == 2,
        entry(wit_unit(rec, 24)) == wit_mem(op_index(rec, 24, 0)),
        exit(wit_unit(rec, 24)) == wit_mem(op_index(rec, 24, 0) + 2),
        wit_unit(rec, 24).args == run_args(rec),
        wit_unit(rec, 24).body_values.contains_key((0int, 0int)) && wit_unit(rec, 24).body_values[(
            0int,
            0int,
        )] == seq![1real],
{
    let (ev, j) = (wit_unit(rec, 24), op_index(rec, 24, 0));
    lemma_witness_unit(rec, 24);
    lemma_witness_unit_ends(rec, 24);
    assert(op_index(rec, 24, 1) + 1 == j + 2);
    lemma_sampler_tables(rec, 0);
    lemma_sampler_tables(rec, 1);
    assert(sampler_args(ev.args, 2)) by {
        reveal(sampler_args);
    }
    assert(op_record(j) == rec && op_place(j) == 24);
}

/// **The replicated sampler meets its contract on the run**, in both serving records.
pub proof fn lemma_witness_sampler_meets(rec: nat)
    requires
        rec == 1 || rec == 2,
    ensures
        meets(sampler_contract(sample_codecs(wit_codec())), wit_sem(), wit_unit(rec, 24)),
        no_item_faulted(
            wit_codecs(),
            sampler_contract(sample_codecs(wit_codec())),
            wit_unit(rec, 24),
        ),
{
    let (c, ev) = (sample_codecs(wit_codec()), wit_unit(rec, 24));
    let (l, w, p, t) = (
        seq![1real, 2real],
        Seq::new(7, |e: int| 0real),
        seq![(rec - 1) as real],
        seq![1real],
    );
    lemma_sampler_unit(rec);
    lemma_sampler_values(rec, 0);
    lemma_sampler_values(rec, 1);
    lemma_sampler_confined(rec, 0);
    lemma_sampler_confined(rec, 1);
    lemma_sampler_rel(l, w, p, t);
    lemma_sampler_meets(c, wit_sem(), ev, l, w, p, t);
}

} // verus!
