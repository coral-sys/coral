//! Entry facts: one that passes the check loads a word (`entry_facts_read_words`), none of a host
//! (`entry_words_off_host`), and has closed terms (`int_facts_defined`).
use super::*;

verus! {

/// A term with a word loads some buffer.
proof fn lemma_some_load(a: AffineData) -> (b: BufferId)
    requires
        has_word(a),
    ensures
        affine_uses_buffer(a.den(), b),
{
    assert(a.den().words[0] == (a.words@[0].0 as int, a.words@[0].1.den()));
    a.den().words[0].1.buffer
}

/// A list with a term that has a word loads some buffer.
proof fn lemma_guards_load(gs: Seq<AffineData>) -> (b: BufferId)
    requires
        exists|k: int| 0 <= k < gs.len() && has_word(#[trigger] gs[k]),
    ensures
        exists|k: int|
            0 <= k < affines_den(gs).len() && affine_uses_buffer(#[trigger] affines_den(gs)[k], b),
{
    let k = choose|k: int| 0 <= k < gs.len() && has_word(#[trigger] gs[k]);
    let b = lemma_some_load(gs[k]);
    assert(affines_den(gs)[k] == gs[k].den());
    b
}

/// A guarded term with a word loads some buffer.
proof fn lemma_family_load(gs: Seq<AffineData>, v: AffineData) -> (b: BufferId)
    requires
        family_reads(gs, v),
    ensures
        family_loads(affines_den(gs), v.den(), b),
{
    if has_word(v) {
        lemma_some_load(v)
    } else {
        lemma_guards_load(gs)
    }
}

/// A guarded term of the core that loads `b`.
spec fn family_loads(gs: Seq<Affine>, v: Affine, b: BufferId) -> bool {
    affine_uses_buffer(v, b) || exists|k: int|
        0 <= k < gs.len() && affine_uses_buffer(#[trigger] gs[k], b)
}

/// `fact_loads`, by the fact's guarded terms.
proof fn lemma_loads_of(a: MemAssert, b: BufferId)
    ensures
        a matches MemAssert::AllHold { guards, conclusion, .. } ==> family_loads(
            guards,
            conclusion,
            b,
        ) ==> fact_loads(a, b),
        a matches MemAssert::Distinct { guards, value, .. } ==> family_loads(guards, value, b)
            ==> fact_loads(a, b),
        a matches MemAssert::Apart { left, right } ==> family_loads(left.guards, left.value, b)
            || family_loads(right.guards, right.value, b) ==> fact_loads(a, b),
{
}

/// An integer fact that reads loads some buffer.
proof fn lemma_fact_load(a: AssertData) -> (b: BufferId)
    requires
        fact_reads(a),
        !(a is Stores),
    ensures
        fact_loads(a.den(), b),
{
    reveal(AssertData::den);
    let d = a.den();
    match a {
        AssertData::Stores { .. } => BufferId(0),
        AssertData::AllHold { rank, bounds, guards, conclusion } => {
            assert(d == (MemAssert::AllHold {
                rank: rank as nat,
                bounds: linears_den(bounds@),
                guards: affines_den(guards@),
                conclusion: conclusion.den(),
            }));
            let b = lemma_family_load(guards@, conclusion);
            lemma_loads_of(d, b);
            b
        },
        AssertData::Distinct { rank, bounds, guards, value } => {
            assert(d == (MemAssert::Distinct {
                rank: rank as nat,
                bounds: linears_den(bounds@),
                guards: affines_den(guards@),
                value: value.den(),
            }));
            let b = lemma_family_load(guards@, value);
            lemma_loads_of(d, b);
            b
        },
        AssertData::Apart { left, right } => {
            assert(d == (MemAssert::Apart { left: left.den(), right: right.den() }));
            let b = if family_reads(left.guards@, left.value) {
                lemma_family_load(left.guards@, left.value)
            } else {
                lemma_family_load(right.guards@, right.value)
            };
            lemma_loads_of(d, b);
            b
        },
    }
}

pub(super) proof fn lemma_entry_words(d: DeploymentData)
    requires
        forall|q: int| 0 <= q < d.plans@.len() ==> #[trigger] entry_reads(d.plans@[q]),
    ensures
        entry_facts_read_words(d.den()),
{
    reveal(entry_facts_read_words);
    let dd = d.den();
    assert forall|q: int, x: int|
        0 <= q < dd.plans.len() && 0 <= x < dd.plans[q].entry.len() && !(
        #[trigger] dd.plans[q].entry[x] is Stores) implies exists|b: BufferId| #[trigger]
        fact_loads(dd.plans[q].entry[x], b) by {
        assert(entry_reads(d.plans@[q]));
        reveal(entry_reads);
        reveal(PlanData::den);
        let a = d.plans@[q].entry@[x];
        assert(dd.plans[q].entry[x] == a.den());
        assert(!(a is Stores)) by {
            reveal(AssertData::den);
        }
        let b = lemma_fact_load(a);
        assert(fact_loads(dd.plans[q].entry[x], b));
    }
}

pub(super) proof fn lemma_entry_words_off(d: DeploymentData)
    requires
        forall|q: int| 0 <= q < d.plans@.len() ==> #[trigger] entry_off(d, q),
    ensures
        entry_words_off_host(d.den()),
{
    reveal(entry_words_off_host);
    let dd = d.den();
    assert forall|q: int, x: int, b: BufferId|
        0 <= q < dd.plans.len() && 0 <= x < dd.plans[q].entry.len() && !(
        dd.plans[q].entry[x] is Stores) && #[trigger] fact_loads(
            dd.plans[q].entry[x],
            b,
        ) implies !is_host(dd.devices, buffer_device(dd.plans[q].frame, b)) by {
        assert(entry_off(d, q));
        reveal(entry_off);
        reveal(PlanData::den);
        let a = d.plans@[q].entry@[x];
        assert(dd.plans[q].entry[x] == a.den());
        assert(!(a is Stores)) by {
            reveal(AssertData::den);
        }
        lemma_fact_off(d, q, a, b);
    }
}

// ---------------------------------------------------------------- Soundness: closed facts
/// The first `n` words of a closed term load at a memory that has every byte.
proof fn lemma_words_load(m: Mem, args: Args, pt: Point, a: Affine, nn: (nat, nat), n: nat)
    requires
        full_mem(m),
        affine_closed(a, pt.len(), nn.0, nn.1),
        ints_in(args, nn.0),
        bases_in(args, nn.1),
        n <= a.words.len(),
    ensures
        sum_words(m, args, pt, a.words, n) is Some,
    decreases n,
{
    if n > 0 {
        lemma_words_load(m, args, pt, a, nn, (n - 1) as nat);
        let w = a.words[n - 1].1;
        lemma_linear_known(args, pt, w.index, nn.0);
        reveal(bases_in);
        reveal(full_mem);
        assert(word_value(m, args, pt, w) is Some);
    }
}

/// A closed term evaluates at a memory that has every byte.
proof fn lemma_closed_value(m: Mem, args: Args, pt: Point, a: Affine, nn: (nat, nat))
    requires
        full_mem(m),
        affine_closed(a, pt.len(), nn.0, nn.1),
        ints_in(args, nn.0),
        bases_in(args, nn.1),
    ensures
        eval_affine(m, args, pt, a) is Some,
{
    lemma_linear_known(args, pt, a.linear, nn.0);
    lemma_words_load(m, args, pt, a, nn, a.words.len());
}

/// Closed guards and a closed term evaluate at every point of a box.
proof fn lemma_family_defined(
    m: Mem,
    args: Args,
    f: FrameData,
    rank: u64,
    bounds: Seq<Linear>,
    gs: Seq<AffineData>,
    v: AffineData,
)
    requires
        full_mem(m),
        family_closed(f, rank, gs, v),
        ints_in(args, f.params@.len()),
        bases_in(args, f.buffers@.len()),
    ensures
        forall|pt: Point| #[trigger]
            in_box(args, pt, rank as nat, bounds) ==> guards_defined(m, args, pt, affines_den(gs))
                && eval_affine(m, args, pt, v.den()) is Some,
{
    let nn = (f.params@.len(), f.buffers@.len());
    assert forall|pt: Point| #[trigger]
        in_box(args, pt, rank as nat, bounds) implies guards_defined(m, args, pt, affines_den(gs))
        && eval_affine(m, args, pt, v.den()) is Some by {
        lemma_closed_value(m, args, pt, v.den(), nn);
        assert forall|k: int| 0 <= k < affines_den(gs).len() implies (#[trigger] eval_affine(
            m,
            args,
            pt,
            affines_den(gs)[k],
        )) is Some by {
            assert(affine_closed(gs[k].den(), pt.len(), nn.0, nn.1));
            lemma_closed_value(m, args, pt, gs[k].den(), nn);
        }
    }
}

/// A closed fact's terms evaluate at a memory that has every byte.
proof fn lemma_fact_defined(m: Mem, args: Args, f: FrameData, a: AssertData)
    requires
        full_mem(m),
        fact_closed(f, a),
        ints_in(args, f.params@.len()),
        bases_in(args, f.buffers@.len()),
    ensures
        int_fact_defined(m, args, a.den()),
{
    reveal(AssertData::den);
    match a {
        AssertData::Stores { .. } => {
            reveal(int_fact_defined);
        },
        AssertData::AllHold { rank, bounds, guards, conclusion } => {
            lemma_family_defined(m, args, f, rank, linears_den(bounds@), guards@, conclusion);
            reveal(int_fact_defined);
        },
        AssertData::Distinct { rank, bounds, guards, value } => {
            lemma_family_defined(m, args, f, rank, linears_den(bounds@), guards@, value);
            reveal(int_fact_defined);
        },
        AssertData::Apart { left, right } => {
            lemma_family_defined(
                m,
                args,
                f,
                left.rank,
                linears_den(left.bounds@),
                left.guards@,
                left.value,
            );
            lemma_family_defined(
                m,
                args,
                f,
                right.rank,
                linears_den(right.bounds@),
                right.guards@,
                right.value,
            );
            reveal(int_fact_defined);
        },
    }
}

pub(super) proof fn lemma_facts_defined(d: DeploymentData)
    requires
        forall|q: int| 0 <= q < d.plans@.len() ==> #[trigger] plan_good(d, q),
    ensures
        int_facts_defined(d.den()),
{
    reveal(int_facts_defined);
    let dd = d.den();
    assert forall|q: int, x: int, args: Args, m: Mem|
        0 <= q < dd.plans.len() && 0 <= x < dd.plans[q].entry.len() && args_ok(dd, q as nat, args)
            && full_mem(m) implies #[trigger] int_fact_defined(m, args, dd.plans[q].entry[x]) by {
        assert(plan_good(d, q));
        reveal(plan_good);
        reveal(PlanData::den);
        let (f, a) = (d.plans@[q].frame, d.plans@[q].entry@[x]);
        assert(dd.plans[q].entry[x] == a.den());
        assert(fact_closed(f, a));
        lemma_frame_known(dd, q as nat, args, f);
        lemma_fact_defined(m, args, f, a);
    }
}

} // verus!
