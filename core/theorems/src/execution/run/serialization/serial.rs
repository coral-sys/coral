//! `theorem_serialization` from the reordering lemma.
//!
//! The trace order and the submission order are two schedules of the same ops. Race freedom gives a
//! happens-before path for every conflicting pair, and `hb_forward` makes each edge point forward
//! in submission order, so both schedules list every conflicting pair in trace order;
//! `lemma_reorder` then gives the same final memory and the same loaded bytes per op. The statement
//! mentions no names: ghost `Names` attach after serialization, from device words in the serialized
//! memory, so nothing is prophesied.
//!
//! `hb` is reachability over direct edges (`hb_edge`). `theorem_serialization_keyed` needs only
//! `conflicts_keyed` (every conflicting trace pair in submission order); `order` derives it from
//! the theorem's premises.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use super::reorder::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Happens-before points forward
/// A direct happens-before edge between in-range ops goes forward in submission order.
pub proof fn lemma_hb_key(d: Deployment, fences: Fences, a: DeviceOp, b: DeviceOp)
    requires
        hb_forward(d, fences),
        hb_edge(d, fences, a, b),
        op_in_plan(d, a),
        op_in_plan(d, b),
        a.step == b.step ==> a.plan == b.plan,
    ensures
        op_submitted_before(a, b),
{
    if a.step == b.step && a.unit == b.unit && contract_of(
        d,
        a.plan,
        a.unit as int,
    ).events[b.local as int].preds.contains(EventId(a.local)) {
        let c = plan_unit(d, a.plan, a.unit as int).contract;
        let preds = d.contracts[c].events[b.local as int].preds;
        let p = choose|p: int| 0 <= p < preds.len() && preds[p] == EventId(a.local);
        assert(d.contracts[c].events[b.local as int].preds[p].0 < b.local);
    } else if a.step == b.step && d.plans[a.plan as int].sync.contains((a.unit, b.unit)) {
    } else {
        assert(fences.contains((op_ref(a), op_ref(b))));
        assert(ref_lt(op_ref(a), op_ref(b)));
    }
}

proof fn lemma_key_trans(a: DeviceOp, b: DeviceOp, c: DeviceOp)
    requires
        op_submitted_before(a, b),
        op_submitted_before(b, c),
    ensures
        op_submitted_before(a, c),
{
}

/// Submission order is strictly increasing in (step, unit, event) over every pair, not only
/// adjacent ones.
proof fn lemma_serial_sorted(t: DeviceTrace, perm: Seq<nat>, i: int, j: int)
    requires
        serial_perm(t, perm),
        0 <= i < j < perm.len(),
    ensures
        op_submitted_before(t.ops[perm[i] as int], t.ops[perm[j] as int]),
    decreases j - i,
{
    if j > i + 1 {
        lemma_serial_sorted(t, perm, i, j - 1);
        assert(op_submitted_before(t.ops[perm[j - 1] as int], t.ops[perm[j] as int]));
        lemma_key_trans(t.ops[perm[i] as int], t.ops[perm[j - 1] as int], t.ops[perm[j] as int]);
    }
}

// ---------------------------------------------------------------- Pigeonhole (perm lists every op)
/// A duplicate-free sequence of naturals below `m` has at most `m` entries.
proof fn lemma_len_bound(s: Seq<nat>, m: nat)
    requires
        s.no_duplicates(),
        forall|i: int| 0 <= i < s.len() ==> #[trigger] s[i] < m,
    ensures
        s.len() <= m,
    decreases m,
{
    if m == 0 {
        if s.len() > 0 {
            assert(s[0] < m);
        }
    } else if s.contains((m - 1) as nat) {
        lemma_pos(s, (m - 1) as nat);
        let q = pos(s, (m - 1) as nat);
        let d = drop_at(s, q);
        lemma_drop_at_no_dup(s, q);
        assert forall|i: int| 0 <= i < d.len() implies #[trigger] d[i] < m - 1 by {
            let i0 = if i < q {
                i
            } else {
                i + 1
            };
            assert(d[i] == s[i0]);
        }
        lemma_len_bound(d, (m - 1) as nat);
    } else {
        assert forall|i: int| 0 <= i < s.len() implies #[trigger] s[i] < m - 1 by {
            if s[i] == m - 1 {
                assert(s.contains((m - 1) as nat));
            }
        }
        lemma_len_bound(s, (m - 1) as nat);
    }
}

/// A duplicate-free sequence of `n` naturals below `n` contains every natural below `n`.
pub(crate) proof fn lemma_onto(s: Seq<nat>, n: nat)
    requires
        s.len() == n,
        s.no_duplicates(),
        forall|i: int| 0 <= i < s.len() ==> #[trigger] s[i] < n,
    ensures
        forall|x: nat| x < n ==> s.contains(x),
{
    assert forall|x: nat| x < n implies s.contains(x) by {
        if !s.contains(x) {
            let f = Seq::new(
                s.len(),
                |k: int|
                    if s[k] < x {
                        s[k]
                    } else {
                        (s[k] - 1) as nat
                    },
            );
            assert forall|i: int| 0 <= i < f.len() implies #[trigger] f[i] < n - 1 by {
                assert(s[i] != x);
            }
            assert forall|i: int, j: int|
                0 <= i < f.len() && 0 <= j < f.len() && i != j implies f[i] != f[j] by {
                assert(s[i] != x && s[j] != x && s[i] != s[j]);
            }
            lemma_len_bound(f, (n - 1) as nat);
        }
    }
}

// ---------------------------------------------------------------- Trace order as a schedule
pub open spec fn ident(n: nat) -> Seq<nat> {
    Seq::new(n, |k: int| k as nat)
}

/// An op applied to its own entry memory gives its exit memory.
pub proof fn lemma_apply_own(e: EventExecution)
    requires
        same_outside(e.m0, e.m1, e.stores),
    ensures
        apply(e.m0, e) == e.m1,
{
    assert forall|x: Addr| !e.stores.contains(x) implies e.stores.complement().contains(x) by {}
    assert(apply(e.m0, e).bytes =~= e.m1.bytes);
}

/// Replaying the trace in its own order passes through each op's entry memory and ends at the
/// trace's final memory.
pub proof fn lemma_device_trace_run(t: DeviceTrace, i: nat)
    requires
        device_trace_wf(t),
        i <= t.ops.len(),
    ensures
        run(t.mem0, t.ops, ident(t.ops.len()), i) == if i < t.ops.len() {
            t.ops[i as int].event.m0
        } else {
            device_trace_final(t)
        },
    decreases i,
{
    if i > 0 {
        let k = (i - 1) as int;
        lemma_device_trace_run(t, (i - 1) as nat);
        assert(ident(t.ops.len())[k] == k);
        lemma_apply_own(t.ops[k].event);
        if i < t.ops.len() {
            assert(t.ops[k].event.m1 == t.ops[k + 1].event.m0);
        }
    }
}

/// `replay` of `permute(ops, perm)` is `run` over the schedule `perm`.
pub proof fn lemma_run_permute(m: Mem, ops: Seq<DeviceOp>, perm: Seq<nat>, n: nat)
    requires
        n <= perm.len(),
    ensures
        run(m, ops, perm, n) == replay(m, permute(ops, perm), n),
    decreases n,
{
    if n > 0 {
        lemma_run_permute(m, ops, perm, (n - 1) as nat);
        assert(permute(ops, perm)[n - 1] == ops[perm[n - 1] as int]);
    }
}

// ---------------------------------------------------------------- The theorem
/// Every conflicting pair of trace ops runs in submission (step, unit, event) order. The one
/// ordering fact the reordering needs; `order` derives it from the theorem's premises (race freedom
/// over transitive `hb`, `hb_forward`).
pub open spec fn conflicts_keyed(t: DeviceTrace) -> bool {
    forall|i: int, i2: int|
        0 <= i < i2 < t.ops.len() && conflict(#[trigger] t.ops[i].event, #[trigger] t.ops[i2].event)
            ==> op_submitted_before(t.ops[i], t.ops[i2])
}

/// Serialization from the ordering fact alone: if every conflicting pair of a well-formed trace
/// runs in submission order, the trace has the same final memory as its replay in submission order,
/// and every op loads the same bytes in both. Any happens-before model whose edges point forward in
/// submission order reduces to this.
#[verifier::spinoff_prover]
pub proof fn theorem_serialization_keyed(t: DeviceTrace, perm: Seq<nat>)
    requires
        device_trace_wf(t),
        serial_perm(t, perm),
        conflicts_keyed(t),
    ensures
        replay(t.mem0, permute(t.ops, perm), perm.len()) == device_trace_final(t),
        forall|j: int|
            0 <= j < perm.len() ==> agree_on(
                #[trigger] replay(t.mem0, permute(t.ops, perm), j as nat),
                t.ops[perm[j] as int].event.m0,
                t.ops[perm[j] as int].event.loads,
            ),
{
    let n = t.ops.len();
    let ops = t.ops;
    let s1 = ident(n);
    assert(s1.no_duplicates());
    lemma_onto(perm, n);
    assert forall|i: int| 0 <= i < n implies perm.contains(#[trigger] s1[i]) by {
        assert(s1[i] == i as nat);
    }
    assert forall|j: int| 0 <= j < n implies s1.contains(#[trigger] perm[j]) by {
        assert(s1[perm[j] as int] == perm[j]);
    }
    assert(conflicts_ranked(ops, s1));
    assert forall|i: int, j: int|
        0 <= i < j < perm.len() && conflict(
            ops[perm[i] as int].event,
            ops[perm[j] as int].event,
        ) implies #[trigger] perm[i] < #[trigger] perm[j] by {
        if perm[i] >= perm[j] {
            let a = perm[j] as int;
            let b = perm[i] as int;
            assert(a != b);
            lemma_conflict_sym(ops[b].event, ops[a].event);
            assert(conflict(t.ops[a].event, t.ops[b].event));
            assert(op_submitted_before(t.ops[a], t.ops[b]));
            lemma_serial_sorted(t, perm, i, j);
        }
    }
    lemma_reorder(t.mem0, ops, s1, perm);
    lemma_device_trace_run(t, n);
    lemma_run_permute(t.mem0, ops, perm, n);
    assert forall|j: int| 0 <= j < perm.len() implies agree_on(
        #[trigger] replay(t.mem0, permute(ops, perm), j as nat),
        ops[perm[j] as int].event.m0,
        ops[perm[j] as int].event.loads,
    ) by {
        assert(s1[perm[j] as int] == perm[j]);
        lemma_pos_unique(s1, perm[j] as int);
        lemma_device_trace_run(t, perm[j]);
        lemma_run_permute(t.mem0, ops, perm, j as nat);
    }
}

/// `theorem_serialization`, with its exact premises and conclusions: race freedom over transitive
/// happens-before puts every conflicting pair in submission order
/// (`crate::execution::run::serialization::order::lemma_conflicts_keyed`), and that alone
/// serializes (`theorem_serialization_keyed`).
pub proof fn theorem_serialization_proof(
    d: Deployment,
    fences: Fences,
    t: DeviceTrace,
    perm: Seq<nat>,
)
    requires
        plans_have_contracts(d),
        device_trace_ops_wf(d, t),
        device_trace_wf(t),
        race_free(d, fences, t),
        hb_forward(d, fences),
        serial_perm(t, perm),
    ensures
        replay(t.mem0, permute(t.ops, perm), perm.len()) == device_trace_final(t),
        forall|j: int|
            0 <= j < perm.len() ==> agree_on(
                #[trigger] replay(t.mem0, permute(t.ops, perm), j as nat),
                t.ops[perm[j] as int].event.m0,
                t.ops[perm[j] as int].event.loads,
            ),
{
    super::order::lemma_conflicts_keyed(d, fences, t);
    theorem_serialization_keyed(t, perm);
}

// ---------------------------------------------------------------- Words that both memories give
// one value
/// Memories that agree on a word's bytes give it the same value.
pub proof fn lemma_word_agree(m0: Mem, m1: Mem, args: Args, pt: Point, w: Word, s: ISet<Addr>)
    requires
        agree_on(m0, m1, s),
        word_bytes(args, pt, w).subset_of(s),
    ensures
        word_value(m0, args, pt, w) == word_value(m1, args, pt, w),
{
    match word_addr(args, pt, w) {
        Some(a) => {
            assert forall|k: int| 0 <= k < word_width(w.kind) implies s.contains(
                #[trigger] addr_plus(a, k),
            ) by {
                assert(byte_range(a, word_width(w.kind)).contains(addr_plus(a, k)));
            }
            if read_bytes(m0, a, word_width(w.kind)) is Some {
                assert forall|k: int|
                    0 <= k < word_width(w.kind) implies #[trigger] m1.bytes.contains_key(
                    addr_plus(a, k),
                ) by {
                    assert(s.contains(addr_plus(a, k)));
                    assert(m0.bytes.contains_key(addr_plus(a, k)));
                }
                assert forall|k: int|
                    0 <= k < word_width(w.kind) implies m0.bytes[#[trigger] addr_plus(a, k)]
                    == m1.bytes[addr_plus(a, k)] by {
                    assert(s.contains(addr_plus(a, k)));
                    assert(m0.bytes.contains_key(addr_plus(a, k)));
                }
                assert(read_bytes(m0, a, word_width(w.kind))->Some_0 =~= read_bytes(
                    m1,
                    a,
                    word_width(w.kind),
                )->Some_0);
            } else if read_bytes(m1, a, word_width(w.kind)) is Some {
                assert forall|k: int|
                    0 <= k < word_width(w.kind) implies #[trigger] m0.bytes.contains_key(
                    addr_plus(a, k),
                ) by {
                    assert(s.contains(addr_plus(a, k)));
                    assert(m1.bytes.contains_key(addr_plus(a, k)));
                }
            }
        },
        None => {},
    }
}

} // verus!
