//! **The gate** between the rule's `commit` and its `cut`. A kept step leaves the commit if its
//! output, or the output of a candidate it descends from, is not one that the rule may keep
//! (`StepRule::valid`). So no such output reaches `cut`, the log or a client, whatever the rule
//! decided.
use coral_runtime_plugin::plugin::step_rule::Few;
use coral_graph_ir::plugin::op::OpList;
use coral_runtime_plugin::plugin::step_rule::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

/// The two lists are equal.
pub fn same_list(a: &[u32], b: &[u32]) -> (e: bool)
    ensures
        e == (a@ == b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            a@.len() == b@.len(),
            i <= a@.len(),
            forall|j: int| 0 <= j < i ==> a@[j] == b@[j],
        decreases a.len() - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    assert(a@ =~= b@);
    true
}

/// Which candidates are `live`, one flag each.
fn live_flags<O: OpList, R: StepRule<O>>(rule: &R, c: &Candidates<'_>) -> (v: Vec<bool>)
    requires
        c@.wf(),
    ensures
        v@.len() == c@.len(),
        forall|j: int| 0 <= j < c@.len() ==> #[trigger] v@[j] == live(c@, rule.valid_set(), j),
{
    proof {
        reveal(GhostCandidates::wf);
    }
    let n = c.outs.len();
    let mut v: Vec<bool> = Vec::with_capacity(n);
    let mut j: usize = 0;
    while j < n
        invariant
            c@.wf(),
            n == c@.len(),
            n == c.outs@.len(),
            n == c.up@.len(),
            j <= n,
            v@.len() == j,
            forall|i: int| 0 <= i < j ==> #[trigger] v@[i] == live(c@, rule.valid_set(), i),
        decreases n - j,
    {
        proof {
            reveal(GhostCandidates::wf);
        }
        assert(c@.outs[j as int] == c.outs@[j as int]@);
        assert(c@.outs[j as int].wf());
        let own = rule.valid(&c.outs[j]);
        let up_live = match c.up[j] {
            None => true,
            Some(u) => {
                assert(c@.up[j as int] matches Some(x) ==> x < j);
                v[u as usize]
            },
        };
        proof {
            reveal_with_fuel(live, 2);
        }
        v.push(own && up_live);
        j += 1;
    }
    v
}

/// The steps of `kept` that are `live`, in `kept`'s order.
pub closed spec fn live_of(c: GhostCandidates, valid: ISet<TensorDataV>, kept: Seq<u32>) -> Seq<u32>
    decreases kept.len(),
{
    if kept.len() == 0 {
        Seq::empty()
    } else {
        let p = live_of(c, valid, kept.drop_last());
        if live(c, valid, kept.last() as int) {
            p.push(kept.last())
        } else {
            p
        }
    }
}

/// A step is in `live_of` exactly when it is kept and live.
proof fn lemma_live_of_contains(
    c: GhostCandidates,
    valid: ISet<TensorDataV>,
    kept: Seq<u32>,
    k: u32,
)
    ensures
        live_of(c, valid, kept).contains(k) <==> kept.contains(k) && live(c, valid, k as int),
    decreases kept.len(),
{
    reveal(live_of);
    if kept.len() > 0 {
        let d = kept.drop_last();
        lemma_live_of_contains(c, valid, d, k);
        assert(kept =~= d.push(kept.last()));
        if kept.contains(k) && k != kept.last() {
            let x = choose|x: int| 0 <= x < kept.len() && kept[x] == k;
            assert(d[x] == k);
        }
        if d.contains(k) {
            let x = choose|x: int| 0 <= x < d.len() && d[x] == k;
            assert(kept[x] == k);
        }
        let p = live_of(c, valid, d);
        if live(c, valid, kept.last() as int) {
            if p.push(kept.last()).contains(k) && k != kept.last() {
                let a = choose|a: int|
                    0 <= a < p.push(kept.last()).len() && p.push(kept.last())[a] == k;
                assert(p[a] == k);
            }
            if p.contains(k) {
                let a = choose|a: int| 0 <= a < p.len() && p[a] == k;
                assert(p.push(kept.last())[a] == k);
            }
            if k == kept.last() {
                assert(p.push(kept.last())[p.len() as int] == k);
            }
        }
    }
}

/// `live_of` of an increasing `kept` is increasing.
proof fn lemma_live_of_increasing(c: GhostCandidates, valid: ISet<TensorDataV>, kept: Seq<u32>)
    requires
        forall|i: int, j: int| 0 <= i < j < kept.len() ==> #[trigger] kept[i] < #[trigger] kept[j],
    ensures
        forall|a: int, b: int|
            0 <= a < b < live_of(c, valid, kept).len() ==> #[trigger] live_of(c, valid, kept)[a]
                < #[trigger] live_of(c, valid, kept)[b],
    decreases kept.len(),
{
    reveal(live_of);
    if kept.len() > 0 {
        let d = kept.drop_last();
        assert forall|i: int, j: int| 0 <= i < j < d.len() implies #[trigger] d[i]
            < #[trigger] d[j] by {
            assert(d[i] == kept[i] && d[j] == kept[j]);
        }
        lemma_live_of_increasing(c, valid, d);
        let p = live_of(c, valid, d);
        if live(c, valid, kept.last() as int) {
            assert forall|a: int| 0 <= a < p.len() implies #[trigger] p[a] < kept.last() by {
                lemma_live_of_contains(c, valid, d, p[a]);
                assert(p.contains(p[a]));
                let x = choose|x: int| 0 <= x < d.len() && d[x] == p[a];
                assert(kept[x] == p[a]);
            }
            let q = p.push(kept.last());
            assert forall|a: int, b: int| 0 <= a < b < q.len() implies #[trigger] q[a]
                < #[trigger] q[b] by {
                if b < p.len() {
                    assert(q[a] == p[a] && q[b] == p[b]);
                } else {
                    assert(q[a] == p[a]);
                }
            }
        }
    }
}

/// `live_of` is `gated`, and names candidates only.
proof fn lemma_live_of_gated(c: GhostCandidates, valid: ISet<TensorDataV>, kept: Seq<u32>)
    requires
        forall|i: int| 0 <= i < kept.len() ==> #[trigger] kept[i] < c.len(),
        forall|i: int, j: int| 0 <= i < j < kept.len() ==> #[trigger] kept[i] < #[trigger] kept[j],
    ensures
        gated(c, valid, kept, live_of(c, valid, kept)),
        forall|i: int|
            0 <= i < live_of(c, valid, kept).len() ==> #[trigger] live_of(c, valid, kept)[i]
                < c.len(),
{
    reveal(live_of);
    reveal(gated);
    let g = live_of(c, valid, kept);
    lemma_live_of_increasing(c, valid, kept);
    assert forall|k: u32| #[trigger]
        g.contains(k) <==> kept.contains(k) && live(c, valid, k as int) by {
        lemma_live_of_contains(c, valid, kept, k);
    }
    assert forall|i: int| 0 <= i < g.len() implies #[trigger] g[i] < c.len() by {
        assert(g.contains(g[i]));
        lemma_live_of_contains(c, valid, kept, g[i]);
        let x = choose|x: int| 0 <= x < kept.len() && kept[x] == g[i];
    }
}

/// Every candidate's output is one that the rule may keep.
fn all_valid<O: OpList, R: StepRule<O>>(rule: &R, c: &Candidates<'_>) -> (b: bool)
    requires
        c@.wf(),
    ensures
        b ==> forall|j: int| 0 <= j < c@.len() ==> rule.valid_set().contains(#[trigger] c@.outs[j]),
{
    let n = c.outs.len();
    let mut j: usize = 0;
    while j < n
        invariant
            c@.wf(),
            n == c.outs@.len(),
            j <= n,
            forall|i: int| 0 <= i < j ==> rule.valid_set().contains(#[trigger] c@.outs[i]),
        decreases n - j,
    {
        proof {
            reveal(GhostCandidates::wf);
        }
        assert(c@.outs[j as int] == c.outs@[j as int]@);
        if !rule.valid(&c.outs[j]) {
            return false;
        }
        j += 1;
    }
    proof {
        reveal(GhostCandidates::wf);
    }
    true
}

/// Where the rule may keep every output, every candidate is `live`.
proof fn lemma_all_live(c: GhostCandidates, valid: ISet<TensorDataV>, j: int)
    requires
        c.wf(),
        forall|i: int| 0 <= i < c.len() ==> valid.contains(#[trigger] c.outs[i]),
        0 <= j < c.len(),
    ensures
        live(c, valid, j),
    decreases j,
{
    reveal(GhostCandidates::wf);
    if let Some(u) = c.up[j] {
        lemma_all_live(c, valid, u as int);
    }
}

/// Where the rule may keep every output, the gate takes nothing out of `kept`.
proof fn lemma_gated_whole(c: GhostCandidates, valid: ISet<TensorDataV>, kept: Seq<u32>)
    requires
        c.wf(),
        forall|i: int| 0 <= i < c.len() ==> valid.contains(#[trigger] c.outs[i]),
        forall|i: int| 0 <= i < kept.len() ==> #[trigger] kept[i] < c.len(),
        forall|i: int, j: int| 0 <= i < j < kept.len() ==> #[trigger] kept[i] < #[trigger] kept[j],
    ensures
        gated(c, valid, kept, kept),
{
    reveal(gated);
    assert forall|k: u32| #[trigger] kept.contains(k) implies live(c, valid, k as int) by {
        let i = choose|i: int| 0 <= i < kept.len() && kept[i] == k;
        lemma_all_live(c, valid, kept[i] as int);
    }
}

/// **The gate, on the rule's own list**: the steps of `kept` that are `live`, and whether any was
/// not. If every output may be kept, which is the case unless there is a fault, the result is the
/// list itself and nothing is copied.
pub(super) fn through<O: OpList, R: StepRule<O>>(
    rule: &R,
    c: &Candidates<'_>,
    kept: Few<u32>,
) -> (r: (Few<u32>, bool))
    requires
        c@.wf(),
        forall|i: int| 0 <= i < kept@.len() ==> #[trigger] kept@[i] < c@.len(),
        forall|i: int, j: int|
            0 <= i < j < kept@.len() ==> #[trigger] kept@[i] < #[trigger] kept@[j],
    ensures
        gated(c@, rule.valid_set(), kept@, r.0@),
        forall|i: int| 0 <= i < r.0@.len() ==> #[trigger] r.0@[i] < c@.len(),
        r.1 == (r.0@ != kept@),
{
    if all_valid(rule, c) {
        proof {
            lemma_gated_whole(c@, rule.valid_set(), kept@);
        }
        return (kept, false);
    }
    let g = gate_steps(rule, c, kept.as_slice());
    let stopped = !same_list(g.as_slice(), kept.as_slice());
    (Few::of(g), stopped)
}

/// **The gate**: the steps of `kept` that are `live`, in order.
pub fn gate_steps<O: OpList, R: StepRule<O>>(rule: &R, c: &Candidates<'_>, kept: &[u32]) -> (g: Vec<
    u32,
>)
    requires
        c@.wf(),
        forall|i: int| 0 <= i < kept@.len() ==> #[trigger] kept@[i] < c@.len(),
        forall|i: int, j: int|
            0 <= i < j < kept@.len() ==> #[trigger] kept@[i] < #[trigger] kept@[j],
    ensures
        gated(c@, rule.valid_set(), kept@, g@),
        forall|i: int| 0 <= i < g@.len() ==> #[trigger] g@[i] < c@.len(),
{
    proof {
        reveal(live_of);
    }
    let flags = live_flags(rule, c);
    let mut g: Vec<u32> = Vec::new();
    let mut i: usize = 0;
    while i < kept.len()
        invariant
            i <= kept@.len(),
            flags@.len() == c@.len(),
            forall|x: int|
                0 <= x < c@.len() ==> #[trigger] flags@[x] == live(c@, rule.valid_set(), x),
            forall|x: int| 0 <= x < kept@.len() ==> #[trigger] kept@[x] < c@.len(),
            g@ == live_of(c@, rule.valid_set(), kept@.take(i as int)),
        decreases kept.len() - i,
    {
        let k = kept[i];
        proof {
            assert(kept@.take(i + 1).drop_last() =~= kept@.take(i as int));
            assert(kept@.take(i + 1).last() == k);
        }
        if flags[k as usize] {
            g.push(k);
        }
        i += 1;
    }
    proof {
        assert(kept@.take(kept@.len() as int) =~= kept@);
        lemma_live_of_gated(c@, rule.valid_set(), kept@);
    }
    g
}

/// The gated steps' outputs may all be kept.
pub proof fn lemma_gated_valid(
    c: GhostCandidates,
    valid: ISet<TensorDataV>,
    kept: Seq<u32>,
    g: Seq<u32>,
)
    requires
        c.wf(),
        gated(c, valid, kept, g),
        forall|i: int| 0 <= i < g.len() ==> #[trigger] g[i] < c.len(),
    ensures
        forall|i: int|
            0 <= i < g.len() ==> valid.contains(#[trigger] picked(c.outs, g)[i]) && picked(
                c.outs,
                g,
            )[i].wf(),
{
    reveal(gated);
    reveal(GhostCandidates::wf);
    assert forall|i: int| 0 <= i < g.len() implies valid.contains(#[trigger] picked(c.outs, g)[i])
        && picked(c.outs, g)[i].wf() by {
        assert(g.contains(g[i]));
        assert(live(c, valid, g[i] as int));
        assert(c.outs[g[i] as int].wf());
    }
}

} // verus!
