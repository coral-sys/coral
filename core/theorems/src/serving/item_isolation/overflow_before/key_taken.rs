//! **A right run in which a row fails after the next one took its key** (`Operand::Extended`): the
//! example of the file above for a kernel that computes keys and an attention over them in one
//! call. No theorem reads this file.
//!
//! The two rows, their numbers and the places of the call are those of the file above. For each row
//! the kernel computes a key, twice the row's own number, and a result, the sum of the keys of the
//! request's rows up to this one and ten times the row's own number. No key was stored before the
//! call: port 1, of which the operand takes the members first, has none.
//!
//! Row 0 has 30: its key is 60, and its result would be 360, so infinity is stored. Row 1 has 1:
//! its key is 2 and its result 72, both right. It reads row 0's key and never row 0's result.
//!
//! - [`lemma_the_run_with_keys_is_right`]: the call meets its contract. Row 1 is whole and row 0 is
//!   not.
//! - [`control_overflow_after_its_key`]: the premise read row by row is false of every run with
//!   this call, and the premise asks nothing of row 1.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::up_to_reader;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::{lemma_one_apart, lemma_up_to_reader};
use super::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::extended_item;

verus! {

// ---------------------------------------------------------------- The contract and the call
/// How many rows the request has up to this one.
spec fn rows_so_far() -> Affine {
    Affine {
        linear: Linear {
            constant: 1,
            terms: seq![(1int, Var::Dim(DimId(0)))],
            stride_terms: Seq::empty(),
        },
        words: Seq::empty(),
    }
}

/// The keys of the request that were stored before the call: none.
spec fn stored_keys() -> Port {
    port(byte_of_row(0), constant_affine(0))
}

/// The keys of the rows up to this one.
spec fn keys_so_far() -> Operand {
    Operand::Extended { init: 1, body: 0, count: rows_so_far(), own: up_to_reader() }
}

/// The contract. Node 0 is the key, stored in buffer 1. Node 1 is the result, stored in buffer 2;
/// no other row reads it.
spec fn rows_with_keys(launches: Seq<Launch>) -> KernelContract {
    let one = constant_affine(1);
    KernelContract {
        inputs: seq![own_numbers(), stored_keys()],
        body: seq![
            BodyNode { op: OpId(0), args: seq![Operand::Input(0)], len: one },
            BodyNode { op: OpId(1), args: seq![keys_so_far(), Operand::Input(0)], len: one },
        ],
        ..two_rows(launches)
    }
}

/// The sum of the keys, each of one number.
spec fn sum_of_keys(keys: Seq<Tensor>) -> real
    decreases keys.len(),
{
    if keys.len() == 0 {
        0real
    } else {
        sum_of_keys(keys.drop_last()) + keys.last()[0]
    }
}

/// The exact result: node 0 doubles its operand, node 1 adds ten times the second to the sum of the
/// keys.
spec fn exact_by_keys(op: OpId, ins: Seq<Seq<Tensor>>) -> Tensor {
    seq![
        if op == OpId(0) {
            2real * ins[0][0][0]
        } else {
            sum_of_keys(ins[0]) + 10real * ins[1][0][0]
        },
    ]
}

/// What the operators and the bytes mean. No result but the exact one is right.
spec fn meaning_by_keys() -> Sem {
    Sem {
        policy: OperatorSemantics {
            rel: |op: OpId, ins: Seq<Seq<Tensor>>, t: Tensor| t == exact_by_keys(op, ins),
            exact: |op: OpId, ins: Seq<Seq<Tensor>>| Some(exact_by_keys(op, ins)),
        },
        ..meaning()
    }
}

/// After the call: the rows' own numbers, the two keys, and the two results, of which row 0's is
/// infinity.
spec fn after_keys() -> Seq<int> {
    seq![30int, 1int, 60int, 2int, 255int, 72int]
}

/// The call; `said` is what the run says of row 0's result.
spec fn call_with_keys(said: Option<Tensor>) -> UnitEvent {
    let vals = IMap::empty().insert((0int, 0int), seq![60real]).insert(
        (1int, 0int),
        seq![2real],
    ).insert((1int, 1int), seq![72real]);
    UnitEvent {
        args: where_they_lie(),
        events: seq![
            EventExecution {
                m0: memory(before()),
                m1: memory(after_keys()),
                loads: places(0, 2),
                stores: places(2, 6),
            },
        ],
        body_values: match said {
            Some(x) => vals.insert((0int, 1int), x),
            None => vals,
        },
    }
}

// ---------------------------------------------------------------- What is shown of it
/// **The run is right.** The call meets its contract whole, so also the half that the assumption
/// `device_ok` asks of it. Row 1 is right and whole, and takes the key of row 0. Row 0 stored a
/// number that is not finite, so it is not whole.
proof fn lemma_the_run_with_keys_is_right(launches: Seq<Launch>, said: Option<Tensor>)
    ensures
        meets(rows_with_keys(launches), meaning_by_keys(), call_with_keys(said)),
        meets_frame(rows_with_keys(launches), meaning().codecs, call_with_keys(said)),
        item_whole(meaning().codecs, rows_with_keys(launches), call_with_keys(said), 1),
        in_item_chain(
            rows_with_keys(launches),
            where_they_lie(),
            entry(call_with_keys(said)),
            1,
            0,
        ),
        output_nonfinite(meaning().codecs, rows_with_keys(launches), call_with_keys(said), 0),
        !item_whole(meaning().codecs, rows_with_keys(launches), call_with_keys(said), 0),
{
    reveal(in_item_chain);
    let (k, ev, sem) = (rows_with_keys(launches), call_with_keys(said), meaning_by_keys());
    lemma_takes_keys(launches, entry(ev));
    lemma_row_0_with_keys(launches, said);
    lemma_row_1_with_keys(launches, said);
    lemma_bytes_with_keys(launches, said);
    lemma_outputs(launches);
    lemma_no_copy(sem.codecs, k, ev);
    lemma_framed(sem.codecs, k, ev);
    lemma_met(sem, k, ev);
}

/// Control: **a right run that the premise takes, and that it would refuse row by row.** Of any run
/// that has the call as unit `at.1` of invocation `at.0`, made by a kernel, of a deployment whose
/// units all run declared contracts (else the premise asks nothing), if `pinned_gives` means for
/// row 1 of this call what the trust row says.
proof fn control_overflow_after_its_key(
    t: SessionTrace,
    w: Served,
    at: (int, int),
    launches: Seq<Launch>,
    said: Option<Tensor>,
)
    requires
        ({
            let r = read_run(t, w).r;
            &&& 0 <= at.0 < r.invocations.len() && 0 <= at.1 < r.invocations[at.0].units.len()
            &&& r.invocations[at.0].units[at.1] == call_with_keys(said)
            &&& contract_of(t.opened.d, r.invocations[at.0].plan, at.1) == rows_with_keys(launches)
            &&& !unit_engine_built(t.opened.d, r, at.0, at.1)
            &&& t.opened.sem.codecs == meaning().codecs
        }),
        nothing_where_not_finite(
            pinned_gives(launch_digests_of(rows_with_keys(launches))),
            meaning().codecs,
            rows_with_keys(launches),
            call_with_keys(said),
            1,
        ),
        contracts_declared(t.opened.d, t.opened.declared),
    ensures
        !results_alone_allowed(t, w),
        forall|i: int| #[trigger] gave_at(t, w, (at.0, at.1, i)),
{
    let (k, ev, cx) = (rows_with_keys(launches), call_with_keys(said), meaning().codecs);
    lemma_the_run_with_keys_is_right(launches, said);
    lemma_takes_keys(launches, entry(ev));
    assert(!gives_some(pinned_gives(launch_digests_of(k)), k, ev.args, entry(ev), 1));
    assert(!kernel_may_compute(k, ev.args, entry(ev), 1, item_vals(k, ev, 1))) by {
        reveal(gives_some);
        reveal(kernel_may_compute);
    }
    control_lost_before(t, w, (at.0, at.1, 1), 0);
    assert forall|i: int| #[trigger] gave_at(t, w, (at.0, at.1, i)) by {
        if i == 0 {
            assert(!item_chain_whole(cx, k, ev, 0)) by {
                if item_chain_whole(cx, k, ev, 0) {
                    lemma_chain_whole_item(cx, k, ev, 0);
                }
            }
        }
        if i != 1 {
            reveal(gave_at);
        }
    }
}

// ---------------------------------------------------------------- The two rows
/// Row `i` takes `i + 1` keys, and no stored one is among them; so row 1 takes that of row 0.
proof fn lemma_takes_keys(launches: Seq<Launch>, m: Mem)
    ensures
        forall|i: int| #[trigger]
            carry_eval(m, where_they_lie(), rows_with_keys(launches), 1, rows_so_far(), i) == Some(
                i + 1,
            ),
        forall|i: int| #[trigger] member_count(m, where_they_lie(), stored_keys(), i) == 0,
        in_item_chain(rows_with_keys(launches), where_they_lie(), m, 1, 0),
        item_count(m, where_they_lie(), rows_with_keys(launches)) == 2,
{
    let (args, k, l) = (where_they_lie(), rows_with_keys(launches), rows_so_far().linear);
    lemma_no_pin();
    assert(k.inputs[1] == stored_keys() && stored_keys().pin == no_pin());
    assert forall|i: int| #[trigger] carry_eval(m, args, k, 1, rows_so_far(), i) == Some(i + 1) by {
        let pt = seq![i];
        reveal_with_fuel(sum_terms, 2);
        reveal_with_fuel(sum_strides, 1);
        reveal_with_fuel(sum_words, 1);
        assert(l.terms.len() == 1 && l.terms[0] == (1int, Var::Dim(DimId(0))));
        assert(var_val(args, pt, l.terms[0].1) == Some(i));
        assert(sum_terms(args, pt, l.terms, 0) == Some(0int));
        assert(sum_terms(args, pt, l.terms, 1) == Some(0 + 1 * pt[0]));
        assert(sum_strides(args, pt, l.stride_terms, 0) == Some(0int));
        assert(eval_linear(args, pt, l) == Some(i + 1));
        assert(sum_words(m, args, pt, rows_so_far().words, 0) == Some(0int));
        assert(eval_affine(m, args, pt, rows_so_far()) == Some(i + 1));
        reveal(carry_eval);
    }
    assert forall|i: int| #[trigger] member_count(m, args, stored_keys(), i) == 0 by {
        lemma_two_item_terms(m, args, seq![i]);
    }
    assert(item_takes_from(k, args, m, 1, 0)) by {
        reveal(item_takes_from);
        assert(k.body[1].args[0] == keys_so_far());
        assert(carry_eval(m, args, k, 1, rows_so_far(), 1) == Some(2int));
        assert(member_count(m, args, k.inputs[1], 1) == 0);
        coral_spec::execution::memory::lemma_no_pin();
        lemma_up_to_reader(k, args, m, 1, 1);
        let a = k.body[1].args[0];
        let n = carry_eval(m, args, k, a->Extended_init, a->Extended_count, 1)->Some_0;
        let last = carry_eval(m, args, k, a->Extended_init, a->own.last, 1)->Some_0;
        assert(last == 1 && n == 2);
        lemma_one_apart(last, a->own.every, n, 0);
        assert(0 == extended_item(last, a->own.every, n, 0));
    }
    reveal_with_fuel(in_item_chain, 2);
    lemma_two_item_terms(m, args, Seq::empty());
}

/// A port without a member shows nothing.
proof fn lemma_none_shown(cx: CodecEnv, m: Mem, args: Args, p: Port, i: int)
    requires
        member_count(m, args, p, i) == 0,
    ensures
        port_tensors(cx, m, args, p, i) == Some(Seq::<Tensor>::empty()),
{
    assert(port_tensors(cx, m, args, p, i)->Some_0 =~= Seq::<Tensor>::empty());
}

/// The inputs of a contract with two ports are what those show.
proof fn lemma_two_ports(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    k: KernelContract,
    i: int,
    x: (Seq<Tensor>, Seq<Tensor>),
)
    requires
        k.inputs.len() == 2 && port_tensors(cx, m, args, k.inputs[0], i) == Some(x.0),
        port_tensors(cx, m, args, k.inputs[1], i) == Some(x.1),
    ensures
        item_inputs(cx, m, args, k, i) == Some(seq![x.0, x.1]),
{
    hide(port_tensors);
    let ins = seq![x.0, x.1];
    assert forall|q: int| 0 <= q < 2 implies #[trigger] port_tensors(cx, m, args, k.inputs[q], i)
        == Some(ins[q]) by {
        assert(q == 0 || q == 1);
    }
    assert(item_inputs(cx, m, args, k, i)->Some_0 =~= ins);
}

/// The two ports.
proof fn lemma_ports_with_keys(launches: Seq<Launch>)
    ensures
        rows_with_keys(launches).inputs.len() == 2,
        rows_with_keys(launches).inputs[0] == own_numbers(),
        rows_with_keys(launches).inputs[1] == stored_keys(),
{
}

/// The own number of row 1, as its port shows it.
proof fn lemma_number_shown()
    ensures
        port_tensors(meaning().codecs, memory(before()), where_they_lie(), own_numbers(), 1)
            == Some(seq![seq![1real]]),
{
    let (cx, m, args) = (meaning().codecs, memory(before()), where_they_lie());
    assert(before()[1] == 1);
    lemma_own_number(1);
    lemma_one_each(m, 1);
    lemma_one_member(cx, m, args, own_numbers(), 1, 1real);
    lemma_one_shown(cx, m, args, own_numbers(), 1, seq![1real]);
}

/// What row 1 has at its ports: its own number, and no stored key.
spec fn row_1_has() -> Seq<Seq<Tensor>> {
    seq![seq![seq![1real]], Seq::<Tensor>::empty()]
}

/// The inputs of row 1 are these.
proof fn lemma_input_with_keys(launches: Seq<Launch>)
    ensures
        item_inputs(
            meaning().codecs,
            memory(before()),
            where_they_lie(),
            rows_with_keys(launches),
            1,
        ) == Some(row_1_has()),
{
    let (cx, m, args) = (meaning().codecs, memory(before()), where_they_lie());
    lemma_number_shown();
    lemma_takes_keys(launches, m);
    assert(member_count(m, args, stored_keys(), 1) == 0);
    lemma_none_shown(cx, m, args, stored_keys(), 1);
    lemma_ports_with_keys(launches);
    lemma_two_ports(
        cx,
        m,
        args,
        rows_with_keys(launches),
        1,
        (seq![seq![1real]], Seq::<Tensor>::empty()),
    );
}

/// An item that left a number that is not finite in an output is not whole, whatever its inputs.
proof fn lemma_not_finite_not_whole(
    cx: CodecEnv,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    o: int,
    pt: Point,
)
    requires
        0 <= o < k.outputs.len() && point_ok(exit(ev), ev.args, k.outputs[o].view, pt),
        pt.len() >= 3 && pt[0] == i,
        view_scalar(cx, exit(ev), ev.args, k.outputs[o].view, pt) == Some(Scalar::NonFinite),
    ensures
        output_nonfinite(cx, k, ev, i) && !item_whole(cx, k, ev, i),
{
    reveal(item_whole);
    if item_whole(cx, k, ev, i) {
        let ins = item_inputs(cx, entry(ev), ev.args, k, i)->Some_0;
        assert(output_stored(
            cx,
            exit(ev),
            ev.args,
            k.outputs[o],
            i,
            operand_vals(k, ev, ins, i, k.outputs[o].source),
        ));
        assert(false);
    }
}

/// Place 4, the result of row 0, holds infinity after the call.
proof fn lemma_infinity_left()
    ensures
        ({
            let (m, args, pt) = (memory(after_keys()), where_they_lie(), seq![0int, 0int, 0int]);
            point_ok(m, args, byte_of_row(2), pt) && view_scalar(
                meaning().codecs,
                m,
                args,
                byte_of_row(2),
                pt,
            ) == Some(Scalar::NonFinite)
        }),
{
    let pt = seq![0int, 0int, 0int];
    lemma_point(memory(after_keys()), 2, pt);
    lemma_shown(after_keys(), 2, pt);
    assert(after_keys()[4] == 255);
}

/// Row 0 left infinity as its result, so it is not whole.
proof fn lemma_row_0_with_keys(launches: Seq<Launch>, said: Option<Tensor>)
    ensures
        output_nonfinite(meaning().codecs, rows_with_keys(launches), call_with_keys(said), 0),
        !item_whole(meaning().codecs, rows_with_keys(launches), call_with_keys(said), 0),
{
    let (k, ev, pt) = (rows_with_keys(launches), call_with_keys(said), seq![0int, 0int, 0int]);
    lemma_outputs(launches);
    lemma_infinity_left();
    lemma_not_finite_not_whole(meaning().codecs, k, ev, 0, 1, pt);
}

/// The values that the run says of the call, but for row 0's result.
proof fn lemma_values_with_keys(said: Option<Tensor>)
    ensures
        call_with_keys(said).body_values[(0int, 0int)] == seq![60real],
        call_with_keys(said).body_values[(1int, 0int)] == seq![2real],
        call_with_keys(said).body_values[(1int, 1int)] == seq![72real],
        call_with_keys(said).body_values.contains_key((1int, 0int)),
        call_with_keys(said).body_values.contains_key((1int, 1int)),
{
}

/// What row 1 stored in buffer `o + 1` is the value of node `o`, and the call stored it.
proof fn lemma_row_1_stored_with_keys(launches: Seq<Launch>, said: Option<Tensor>, o: int)
    requires
        o == 0 || o == 1,
    ensures
        output_left(
            meaning().codecs,
            rows_with_keys(launches),
            call_with_keys(said),
            row_1_has(),
            1,
            o,
        ),
{
    let (ev, b, output) = (call_with_keys(said), (o + 1) as nat, two_rows(launches).outputs[o]);
    lemma_outputs(launches);
    lemma_values_with_keys(said);
    assert(after_keys()[3] == 2 && after_keys()[5] == 72);
    let n = if o == 0 {
        2int
    } else {
        72int
    };
    assert(output.view == byte_of_row(b) && ev.body_values[(1int, o)] == seq![n as real]) by {
        assert(o == 0 && b == 1 || o == 1 && b == 2);
    }
    lemma_left(after_keys(), b, output, n);
    lemma_written(ev, output, b);
    assert(rows_with_keys(launches).outputs[o] == output && output.source == Operand::Body(
        o as nat,
    ));
    reveal(output_left);
}

/// What row 1's nodes take: its own number; then the keys of rows 0 and 1, and its number.
proof fn lemma_row_1_takes_keys(launches: Seq<Launch>, said: Option<Tensor>)
    ensures
        ({
            let (k, ev) = (rows_with_keys(launches), call_with_keys(said));
            let ins = seq![seq![seq![1real]], Seq::<Tensor>::empty()];
            &&& body_ins(k, ev, ins, 1, 0) == seq![seq![seq![1real]]]
            &&& body_ins(k, ev, ins, 1, 1) == seq![
                seq![seq![60real], seq![2real]],
                seq![seq![1real]],
            ]
        }),
{
    reveal(coral_spec::execution::kernel_contract::extended_vals);
    let (k, ev) = (rows_with_keys(launches), call_with_keys(said));
    let ins = seq![seq![seq![1real]], Seq::<Tensor>::empty()];
    lemma_takes_keys(launches, entry(ev));
    coral_spec::execution::memory::lemma_no_pin();
    lemma_up_to_reader(k, ev.args, entry(ev), 1, 1);
    lemma_values_with_keys(said);
    assert(carry_eval(entry(ev), ev.args, k, 1, rows_so_far(), 1) == Some(2int));
    assert(k.body[0].args == seq![Operand::Input(0)]);
    assert(k.body[1].args == seq![keys_so_far(), Operand::Input(0)]);
    assert(extended_item(1, 1, 2, 0) == 0 && extended_item(1, 1, 2, 1) == 1);
    assert(operand_vals(k, ev, ins, 1, keys_so_far()) =~= seq![seq![60real], seq![2real]]);
    assert(body_ins(k, ev, ins, 1, 0) =~= seq![ins[0]]);
    assert(body_ins(k, ev, ins, 1, 1) =~= seq![seq![seq![60real], seq![2real]], ins[0]]);
}

/// The exact results of row 1.
proof fn lemma_row_1_exact_by_keys()
    ensures
        exact_by_keys(OpId(0), seq![seq![seq![1real]]]) == seq![2real],
        exact_by_keys(OpId(1), seq![seq![seq![60real], seq![2real]], seq![seq![1real]]]) == seq![
            72real,
        ],
{
    let keys = seq![seq![60real], seq![2real]];
    reveal_with_fuel(sum_of_keys, 3);
    assert(keys.drop_last() =~= seq![seq![60real]]);
    assert(keys.drop_last().drop_last() =~= Seq::<Tensor>::empty());
    assert(sum_of_keys(keys) == 62real);
    assert(exact_by_keys(OpId(0), seq![seq![seq![1real]]]) =~= seq![2real]);
    assert(exact_by_keys(OpId(1), seq![keys, seq![seq![1real]]]) =~= seq![72real]);
}

/// The value of node `b` at row 1 is there, as long as it is said to be, and right.
proof fn lemma_row_1_value_with_keys(launches: Seq<Launch>, said: Option<Tensor>, b: int)
    requires
        b == 0 || b == 1,
    ensures
        node_right(
            meaning_by_keys(),
            rows_with_keys(launches),
            call_with_keys(said),
            row_1_has(),
            1,
            b,
        ),
{
    let (k, ev) = (rows_with_keys(launches), call_with_keys(said));
    lemma_values_with_keys(said);
    lemma_two_item_terms(entry(ev), ev.args, seq![1int]);
    lemma_row_1_takes_keys(launches, said);
    lemma_row_1_exact_by_keys();
    assert(k.body[0].op == OpId(0) && k.body[1].op == OpId(1));
    assert(k.body[b].len == constant_affine(1));
    reveal(node_right);
}

/// It has two nodes and two outputs.
proof fn lemma_sizes_with_keys(launches: Seq<Launch>)
    ensures
        rows_with_keys(launches).body.len() == 2 && rows_with_keys(launches).outputs.len() == 2,
{
}

/// Row 1 is right by its own number and the two keys, and whole.
proof fn lemma_row_1_with_keys(launches: Seq<Launch>, said: Option<Tensor>)
    ensures
        item_ok(meaning_by_keys(), rows_with_keys(launches), call_with_keys(said), 1),
        item_whole(meaning().codecs, rows_with_keys(launches), call_with_keys(said), 1),
{
    lemma_input_with_keys(launches);
    lemma_sizes_with_keys(launches);
    lemma_row_1_value_with_keys(launches, said, 0);
    lemma_row_1_value_with_keys(launches, said, 1);
    lemma_row_1_stored_with_keys(launches, said, 0);
    lemma_row_1_stored_with_keys(launches, said, 1);
    lemma_two_nodes_two_outputs(
        meaning_by_keys(),
        rows_with_keys(launches),
        call_with_keys(said),
        row_1_has(),
        1,
    );
}

/// The call loaded and stored the places of the call above, and touched nothing else.
proof fn lemma_bytes_with_keys(launches: Seq<Launch>, said: Option<Tensor>)
    ensures
        event_ok(
            rows_with_keys(launches).events[0],
            where_they_lie(),
            call_with_keys(said).events[0],
        ),
{
    let (m0, m1, st) = (memory(before()), memory(after_keys()), places(2, 6));
    lemma_bytes(launches, said);
    assert(same_outside(m0, m1, st)) by {
        assert forall|x: Addr| #[trigger] st.complement().contains(x) implies (
        m0.bytes.contains_key(x) <==> m1.bytes.contains_key(x)) && (m0.bytes.contains_key(x)
            ==> m0.bytes[x] == m1.bytes[x]) by {
            if 0 <= x.offset < 2 {
                assert(x.offset == 0 || x.offset == 1);
                assert(before()[x.offset] == after_keys()[x.offset]);
            }
        }
    }
}

} // verus!
