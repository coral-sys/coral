//! The optimized graph's nodes and value lengths computed from the plan data's reference graph and
//! certificate (`derive_expansions`), equal to `derive`'s (of the reference graph and the
//! certificate). One expansion per reference-graph base, indexed by sub (`NodesData`, `LensData`).
//! Here: the contract of an expansion (`expansion_ok`, `expansion_end`), `read_of` / `rewire`
//! computed, the `Identity` and `Replicate` expansions, expansions to `derive_ok`, and the top. The
//! partition, slice and law expansions are `derive_parts`'.
use coral_graph_ir::data::*;
use crate::derive_laws::*;
use crate::derive_parts::*;
use crate::derive_slices::*;
use coral_graph_ir::parts::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
use coral_graph_ir::ids::*;
use crate::law_indices::*;
use crate::places::*;
use coral_graph_ir::refusal::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::model::graph::*;
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- The optimized graph's expansions
/// The optimized graph's nodes, by base and sub: `expansions[base].subs[sub]` is the node at
/// `(base, sub)`, `None` where the optimized graph has none.
pub struct NodesData {
    /// One expansion per reference-graph base.
    pub expansions: Vec<ExpansionNodes>,
}

/// One reference-graph base's optimized-graph nodes, by sub.
pub struct ExpansionNodes {
    /// `subs[sub]` is the node at `(base, sub)`, `None` where the optimized graph has none. Only
    /// what is there is kept.
    pub subs: Places<Option<NodeData>>,
}

impl NodesData {
    /// The optimized graph has a node at `n`.
    // verus-lint: allow(no-new-open-spec): a bounds check on one expansion; the lemmas of expansions unfold it
    pub open spec fn listed(self, n: GraphNodeId) -> bool {
        n.base < self.expansions@.len() && n.sub < self.expansions@[n.base as int].subs@.len()
            && self.expansions@[n.base as int].subs@[n.sub as int] is Some
    }

    /// The nodes this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the expansions; every lemma of expansions unfolds it
    pub open spec fn den(self) -> IMap<GraphNodeId, GraphNode> {
        IMap::new(
            |n: GraphNodeId| self.listed(n),
            |n: GraphNodeId| self.expansions@[n.base as int].subs@[n.sub as int]->Some_0.den(),
        )
    }
}

/// The element count of every optimized-graph node's value, by base and sub (the same at every
/// step).
pub struct LensData {
    /// One expansion per reference-graph base, the same shape as `NodesData::expansions`.
    pub expansion_lens: Vec<ExpansionLens>,
}

/// One reference-graph base's value lengths, by sub.
pub struct ExpansionLens {
    /// `subs[sub]` is the element count at `(base, sub)`: the base's own where no node stands.
    pub subs: Places<u64>,
}

impl LensData {
    /// The table has an entry at `n`.
    // verus-lint: allow(no-new-open-spec): a bounds check on one expansion; the lemmas of expansions unfold it
    pub open spec fn listed(self, n: GraphNodeId) -> bool {
        n.base < self.expansion_lens@.len() && n.sub
            < self.expansion_lens@[n.base as int].subs@.len()
    }

    /// The entry at `n`.
    // verus-lint: allow(no-new-open-spec): one table lookup; the length lemmas unfold it
    pub open spec fn at(self, n: GraphNodeId) -> u64 {
        self.expansion_lens@[n.base as int].subs@[n.sub as int]
    }
}

/// Every listed entry of `t` is `g`'s value length there.
#[verifier::opaque]
pub open spec fn lens_table(g: OperatorGraph, t: LensData) -> bool {
    forall|id: ValueId| #[trigger] t.listed(id.node) ==> (g.lens)(id) == t.at(id.node)
}

/// `derive_expansions` and `replicate_expansion`: the derived graph has more nodes than
/// `G2_NODE_CAP`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_TOO_MANY_NODES: &'static str = "the derived graph has more nodes than G2_NODE_CAP";

/// `replicate_expansion`: the certificate does not replicate the node.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_NOT_REPLICATE: &'static str =
    "the replicated expansion was asked for a node that is not replicated";

/// `derive_expansions`: the certificate lists more nodes than the reference graph has.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_CERT_LONGER: &'static str = "the certificate lists more nodes than G1 has";

/// `derive_expansions`: a replicated node's uses are not in the order of `use_lt`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_USES_ORDER: &'static str =
    "a replicated node's uses are not in (consumer base, consumer sub, input) order";

// ---------------------------------------------------------------- The contract of an expansion
/// Subs `lo..hi` of base `b`'s expansion are `expand`'s nodes there, and every sub in range carries
/// `derive`'s length.
#[verifier::opaque]
pub open spec fn expansion_ok(
    g: OperatorGraph,
    c: RewriteCert,
    b: nat,
    expansion: Seq<Option<NodeData>>,
    lens: Seq<u64>,
    lo: nat,
    hi: nat,
) -> bool {
    &&& lo <= hi <= expansion.len()
    &&& lens.len() == expansion.len()
    &&& forall|j: nat|
        #![trigger expansion[j as int]]
        lo <= j < hi ==> {
            &&& (expansion[j as int] is Some <==> expand(g, c, nid(b, 0)).contains_key(nid(b, j)))
            &&& expansion[j as int] matches Some(x) ==> x.den() == expand(g, c, nid(b, 0))[nid(
                b,
                j,
            )]
            &&& forall|s: StepId| #[trigger]
                (derive(g, c).lens)(ValueId { step: s, node: nid(b, j) }) == lens[j as int] as nat
        }
}

/// Nothing of base `b`'s expansion lies past sub `hi`.
#[verifier::opaque]
pub open spec fn expansion_end(g: OperatorGraph, c: RewriteCert, b: nat, hi: nat) -> bool {
    forall|j: nat| j >= hi ==> !(#[trigger] expand(g, c, nid(b, 0)).contains_key(nid(b, j)))
}

/// `a + b`, saturating (a step count never wraps).
pub(crate) fn sat_add(a: u64, b: u64) -> (r: u64) {
    if a > u64::MAX - b {
        u64::MAX
    } else {
        a + b
    }
}

// ---------------------------------------------------------------- read_of and rewire, computed
/// Every replicated node's uses list is in use order (`uses_sorted`). Opaque: the builders of
/// expansions only pass it along.
#[verifier::opaque]
pub open spec fn cert_sorted(cert: Seq<RewriteData>) -> bool {
    forall|b: int|
        0 <= b < cert.len() ==> match #[trigger] cert[b] {
            RewriteData::Replicate { copies: _, uses } => uses_sorted(uses@),
            _ => true,
        }
}

/// The order of a use: its consumer's base, then its consumer's sub, then the input.
// verus-lint: allow(no-new-open-spec): the order on uses, three comparisons; the binary search unfolds it
pub open spec fn use_lt(a: UseData, b: UseData) -> bool {
    ||| a.consumer.base.0 < b.consumer.base.0
    ||| (a.consumer.base.0 == b.consumer.base.0 && a.consumer.sub < b.consumer.sub)
    ||| (a.consumer.base.0 == b.consumer.base.0 && a.consumer.sub == b.consumer.sub && a.input
        < b.input)
}

/// A replicated node's uses list strictly in use order (so every consumer input has at most one
/// entry).
#[verifier::opaque]
pub open spec fn uses_sorted(uses: Seq<UseData>) -> bool {
    forall|k: int| 0 <= k < uses.len() - 1 ==> #[trigger] use_lt(uses[k], uses[k + 1])
}

/// Strictly sorted by adjacent pairs is strictly sorted.
proof fn lemma_uses_sorted(uses: Seq<UseData>, a: int, b: int)
    requires
        uses_sorted(uses),
        0 <= a < b < uses.len(),
    ensures
        use_lt(uses[a], uses[b]),
    decreases b - a,
{
    reveal(uses_sorted);
    let p = b - 1;
    assert(use_lt(uses[p], uses[p + 1]));
    if b > a + 1 {
        lemma_uses_sorted(uses, a, p);
    }
}

/// Use `u` comes before input `i` of consumer `c` in the order of `use_lt`.
// verus-lint: allow(no-new-open-spec): a use before a lookup key, three comparisons; the binary search unfolds it
pub open spec fn use_key_lt(u: UseData, c: NodeIdData, i: u64) -> bool {
    ||| u.consumer.base.0 < c.base.0
    ||| (u.consumer.base.0 == c.base.0 && u.consumer.sub < c.sub)
    ||| (u.consumer.base.0 == c.base.0 && u.consumer.sub == c.sub && u.input < i)
}

// verus-lint: allow(no-new-open-spec): a use at a lookup key, two equalities; the binary search unfolds it
pub open spec fn use_key_eq(u: UseData, c: NodeIdData, i: u64) -> bool {
    u.consumer.base.0 == c.base.0 && u.consumer.sub == c.sub && u.input == i
}

/// A sorted uses list with an entry for `(c, i)` at `mid`: the map gives that entry's copy.
proof fn lemma_uses_found(uses: Seq<UseData>, c: NodeIdData, i: u64, mid: int)
    requires
        uses_sorted(uses),
        0 <= mid < uses.len(),
        use_key_eq(uses[mid], c, i),
    ensures
        ({
            let m = imap_of(uses.map_values(|u: UseData| u.den()));
            let key = ConsumerUse { consumer: c.den(), input: i as nat };
            m.contains_key(key) && m[key] == uses[mid].copy as nat
        }),
{
    let s = uses.map_values(|u: UseData| u.den());
    let key = ConsumerUse { consumer: c.den(), input: i as nat };
    assert(s[mid] == (key, uses[mid].copy as nat));
    lemma_find(s, key, s.len());
    assert forall|k: int| 0 <= k < s.len() && s[k].0 == key implies k == mid by {
        assert(s[k] == uses[k].den());
        assert(use_key_eq(uses[k], c, i));
        if k < mid {
            lemma_uses_sorted(uses, k, mid);
        } else if k > mid {
            lemma_uses_sorted(uses, mid, k);
        }
    }
}

/// A uses list with no entry for `(c, i)`: the map has none.
proof fn lemma_uses_absent(uses: Seq<UseData>, c: NodeIdData, i: u64)
    requires
        forall|k: int| 0 <= k < uses.len() ==> !use_key_eq(#[trigger] uses[k], c, i),
    ensures
        !imap_of(uses.map_values(|u: UseData| u.den())).contains_key(
            ConsumerUse { consumer: c.den(), input: i as nat },
        ),
{
    let s = uses.map_values(|u: UseData| u.den());
    let key = ConsumerUse { consumer: c.den(), input: i as nat };
    lemma_find(s, key, s.len());
    if find(s, key, s.len()) is Some {
        let k = choose|k: int|
            0 <= k < s.len() && #[trigger] s[k] == (key, find(s, key, s.len())->Some_0);
        assert(s[k] == uses[k].den());
        assert(use_key_eq(uses[k], c, i));
    }
}

/// The copy that `uses` assigns to input `i` of consumer `c`, by binary search over a sorted list.
/// Also returns its steps (the probes, at most 64).
fn uses_find(uses: &[UseData], c: &NodeIdData, i: u64) -> (r: (Option<u64>, u64))
    requires
        uses_sorted(uses@),
    ensures
        ({
            let m = imap_of(uses@.map_values(|u: UseData| u.den()));
            let key = ConsumerUse { consumer: c.den(), input: i as nat };
            match r.0 {
                Some(k) => m.contains_key(key) && m[key] == k as nat,
                None => !m.contains_key(key),
            }
        }),
{
    let mut lo: usize = 0;
    let mut hi: usize = uses.len();
    let mut probes: u64 = 0;
    while lo < hi
        invariant
            lo <= hi <= uses@.len(),
            uses_sorted(uses@),
            probes <= 64,
            forall|k: int| 0 <= k < lo ==> #[trigger] use_key_lt(uses@[k], *c, i),
            forall|k: int|
                hi <= k < uses@.len() ==> !use_key_lt(#[trigger] uses@[k], *c, i) && !use_key_eq(
                    uses@[k],
                    *c,
                    i,
                ),
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        let u = &uses[mid];
        probes =
        if probes < 64 {
            probes + 1
        } else {
            64
        };
        if u.consumer.base.0 == c.base.0 && u.consumer.sub == c.sub && u.input == i {
            proof {
                lemma_uses_found(uses@, *c, i, mid as int);
            }
            return (Some(u.copy), probes);
        }
        let less = u.consumer.base.0 < c.base.0 || (u.consumer.base.0 == c.base.0 && u.consumer.sub
            < c.sub) || (u.consumer.base.0 == c.base.0 && u.consumer.sub == c.sub && u.input < i);
        if less {
            proof {
                assert forall|k: int| 0 <= k <= mid implies #[trigger] use_key_lt(
                    uses@[k],
                    *c,
                    i,
                ) by {
                    if k < mid {
                        lemma_uses_sorted(uses@, k, mid as int);
                    }
                }
            }
            lo = mid + 1;
        } else {
            proof {
                assert forall|k: int| mid <= k < uses@.len() implies !use_key_lt(
                    #[trigger] uses@[k],
                    *c,
                    i,
                ) && !use_key_eq(uses@[k], *c, i) by {
                    if k > mid {
                        lemma_uses_sorted(uses@, mid as int, k);
                    }
                }
            }
            hi = mid;
        }
    }
    proof {
        assert forall|k: int| 0 <= k < uses@.len() implies !use_key_eq(
            #[trigger] uses@[k],
            *c,
            i,
        ) by {
            if k < lo {
                assert(use_key_lt(uses@[k], *c, i));
            }
        }
        lemma_uses_absent(uses@, *c, i);
    }
    (None, probes)
}

/// `read_of(cert, c, me, i, s)`.
/// Also returns the uses probes.
pub fn find_rewired_source(
    cert: &[RewriteData],
    c: &NodeIdData,
    me: &NodeIdData,
    i: u64,
    s: &NodeIdData,
) -> (r: (NodeIdData, u64))
    requires
        cert_sorted(cert@),
    ensures
        r.0.den() == read_of(cert_den(cert@), c.den(), me.den(), i as nat, s.den()),
{
    proof {
        reveal(cert_sorted);
        reveal(read_of);
        lemma_rewrite_of_data(cert@, s.base.0 as nat);
        assert(base_id(s.den()) == nid(s.base.0 as nat, 0));
    }
    let sb = s.base.0;
    if sb < cert.len() as u64 {
        match &cert[sb as usize] {
            RewriteData::Replicate { copies, uses } => {
                let (own, n1) = uses_find(uses.as_slice(), me, i);
                // A copy at or past `copies` (or none) falls through to the next lookup.
                let k = match own {
                    Some(k) => k,
                    None => *copies,
                };
                if k < *copies {
                    return (NodeIdData { base: NodeIx(sb), sub: k + 1 }, n1);
                }
                let (edge, n2) = uses_find(uses.as_slice(), c, i);
                let n = sat_add(n1, n2);
                // A copy at or past `copies` (or none) falls through to the next lookup.
                let k = match edge {
                    Some(k) => k,
                    None => *copies,
                };
                if k < *copies {
                    return (NodeIdData { base: NodeIx(sb), sub: k + 1 }, n);
                }
                (NodeIdData { base: NodeIx(sb), sub: 0 }, n)
            },
            _ => (NodeIdData { base: NodeIx(sb), sub: 0 }, 0),
        }
    } else {
        (NodeIdData { base: NodeIx(sb), sub: 0 }, 0)
    }
}

/// `rewire(cert, c, me, node)`: every input re-pointed through `read_of`, window kept.
/// Also returns its steps: one per input plus the uses probes.
pub fn rewire_data(cert: &Vec<RewriteData>, c: &NodeIdData, me: &NodeIdData, node: &NodeData) -> (r:
    (NodeData, u64))
    requires
        cert_sorted(cert@),
    ensures
        r.0.den() == rewire(cert_den(cert@), c.den(), me.den(), node.den()),
{
    let ghost want = rewire(cert_den(cert@), c.den(), me.den(), node.den()).inputs;
    let mut out: Vec<InputData> = Vec::new();
    let mut steps: u64 = 0;
    let mut k: usize = 0;
    while k < node.inputs.len()
        invariant
            k <= node.inputs@.len(),
            cert_sorted(cert@),
            want == rewire(cert_den(cert@), c.den(), me.den(), node.den()).inputs,
            want.len() == node.inputs@.len(),
            out@.len() == k,
            forall|j: int| 0 <= j < k ==> (#[trigger] out@[j]).den() == want[j],
        decreases node.inputs@.len() - k,
    {
        let inp = &node.inputs[k];
        let (src, n) = find_rewired_source(cert.as_slice(), c, me, k as u64, &inp.source);
        steps = sat_add(steps, sat_add(n, 1));
        out.push(InputData { source: src, edge: inp.edge, lo: inp.lo, hi: inp.hi, pick: inp.pick });
        k += 1;
    }
    let r = NodeData { op: node.op, inputs: out };
    proof {
        assert(r.den().inputs =~= want);
    }
    (r, steps)
}

// ---------------------------------------------------------------- Identity and Replicate
// expansions
/// The length of reference-graph base `b` (`GraphData::den`'s `lens`).
fn reference_node_len(g1: &GraphData, b: u64) -> (l: u64)
    ensures
        forall|s: StepId| #[trigger]
            (g1.den().lens)(ValueId { step: s, node: nid(b as nat, 0) }) == l as nat,
{
    proof {
        reveal(GraphData::den);
    }
    if b < g1.lens.len() as u64 {
        g1.lens[b as usize]
    } else {
        0
    }
}

/// One reference-graph base's expansion as built: its optimized-graph nodes by sub, their lengths,
/// and the steps spent.
pub type BuiltExpansion = (Vec<Option<NodeData>>, Vec<u64>, u64);

/// The same with the base's slices behind its own subs, and nothing kept for a sub without a node.
pub type WholeExpansion = (Places<Option<NodeData>>, Places<u64>, u64);

/// The reference graph's node at base `b` is the data's node `b`.
pub proof fn lemma_reference_node(g1: GraphData, b: nat)
    requires
        b < g1.nodes@.len(),
    ensures
        g1.den().nodes.contains_key(nid(b, 0)),
        g1.den().nodes[nid(b, 0)] == g1.nodes@[b as int].den(),
{
    reveal(GraphData::den);
}

/// The optimized graph keeps the reference graph's length at sub 0.
proof fn lemma_len_sub0(g: OperatorGraph, c: RewriteCert, b: nat, l: u64)
    requires
        forall|s: StepId| #[trigger] (g.lens)(ValueId { step: s, node: nid(b, 0) }) == l as nat,
    ensures
        forall|s: StepId| #[trigger]
            (derive(g, c).lens)(ValueId { step: s, node: nid(b, 0) }) == l as nat,
{
    reveal(derive);
    reveal(added_len);
    assert forall|s: StepId| #[trigger]
        (derive(g, c).lens)(ValueId { step: s, node: nid(b, 0) }) == l as nat by {
        assert((g.lens)(ValueId { step: s, node: nid(b, 0) }) == l as nat);
    }
}

/// The expansion of a base whose rewrite is `Identity`: the node itself, rewired.
#[allow(clippy::vec_init_then_push, reason = "Verus has no vec! literal; the expansion is built by push")]
pub fn identity_expansion(g1: &GraphData, cert: &Vec<RewriteData>, b: u64) -> (r: BuiltExpansion)
    requires
        cert_sorted(cert@),
        b < g1.nodes@.len(),
        rewrite_of(cert_den(cert@), nid(b as nat, 0)) is Identity,
    ensures
        r.0@.len() == 1,
        expansion_ok(g1.den(), cert_den(cert@), b as nat, r.0@, r.1@, 0, 1),
{
    let ghost (g, c) = (g1.den(), cert_den(cert@));
    let nl = g1.nodes.len();
    let bu: usize = b as usize;
    assert(bu as int == b as int && (bu as int) < nl);
    let n = NodeIdData { base: NodeIx(b), sub: 0 };
    let n2 = NodeIdData { base: NodeIx(b), sub: 0 };
    let (x, steps) = rewire_data(cert, &n, &n2, &g1.nodes[bu]);
    let ghost xd = x.den();
    let l = reference_node_len(g1, b);
    let mut expansion: Vec<Option<NodeData>> = Vec::new();
    expansion.push(Some(x));
    let mut lens: Vec<u64> = Vec::new();
    lens.push(l);
    proof {
        reveal(expand);
        reveal(expand_base);
        lemma_reference_node(*g1, b as nat);
        let m = nid(b as nat, 0);
        assert(n.den() == m && n2.den() == m);
        assert(g.nodes[m] == g1.nodes@[b as int].den());
        assert(expand_base(g, c, m).contains_key(m));
        assert(expand_base(g, c, m)[m] == xd);
        assert(expand(g, c, m).contains_key(m));
        assert(expand(g, c, m)[m] == xd);
        assert(expansion@[0] is Some && expansion@[0]->Some_0.den() == xd);
        lemma_len_sub0(g, c, b as nat, l);
        assert forall|j: nat| 0 <= j < 1 implies {
            &&& (expansion@[j as int] is Some <==> expand(g, c, nid(b as nat, 0)).contains_key(
                nid(b as nat, j),
            ))
            &&& expansion@[j as int] matches Some(x) ==> x.den() == expand(
                g,
                c,
                nid(b as nat, 0),
            )[nid(b as nat, j)]
            &&& forall|s: StepId| #[trigger]
                (derive(g, c).lens)(ValueId { step: s, node: nid(b as nat, j) })
                    == lens@[j as int] as nat
        } by {
            assert(j == 0);
        }
        reveal(expansion_ok);
        assert(expansion_ok(g, c, b as nat, expansion@, lens@, 0, 1));
    }
    (expansion, lens, steps)
}

/// Sub `j <= copies` of a replicated base: the base node rewired for `nid(b, j)`, with the base's
/// length.
proof fn lemma_rep_entry(g: OperatorGraph, c: RewriteCert, b: nat, j: nat)
    requires
        rewrite_of(c, nid(b, 0)) is Replicate,
        j <= rewrite_of(c, nid(b, 0))->Replicate_copies,
    ensures
        expand(g, c, nid(b, 0)).contains_key(nid(b, j)),
        expand(g, c, nid(b, 0))[nid(b, j)] == rewire(c, nid(b, 0), nid(b, j), g.nodes[nid(b, 0)]),
        forall|s: StepId| #[trigger]
            (derive(g, c).lens)(ValueId { step: s, node: nid(b, j) }) == (g.lens)(
                ValueId { step: s, node: nid(b, 0) },
            ),
{
    reveal(expand);
    reveal(expand_base);
    reveal(expand_len);
    reveal(derive);
    reveal(added_len);
    assert(expand_base(g, c, nid(b, 0)).contains_key(nid(b, j)));
    assert forall|s: StepId| #[trigger]
        (derive(g, c).lens)(ValueId { step: s, node: nid(b, j) }) == (g.lens)(
            ValueId { step: s, node: nid(b, 0) },
        ) by {
        assert(base_id(nid(b, j)) == nid(b, 0));
        assert(rewrite_sub_count(c, nid(b, 0)) == rewrite_of(c, nid(b, 0))->Replicate_copies);
    }
}

/// The most nodes that `derive_expansions` accepts in the derived graph. The check keeps every one
/// in memory, so this bounds its own memory: 2^20 entries of some 40 bytes and their inputs.
/// Nothing that it promises rests on the number. A place where no node stands is not kept and does
/// not count (`places`): DeepSeek-V4's 43 layers on eight chips have a million places and some
/// forty thousand nodes.
pub const G2_NODE_CAP: u64 = 0x10_0000;

/// The expansion of a replicated base: the base node and its copies at subs `1..=copies`, each
/// rewired for its own id. Refuses an expansion past `G2_NODE_CAP` (`InputBounds`,
/// `CAUSE_TOO_MANY_NODES`, values: the copies). A copy may have no reader: a fused kernel stores
/// the last layer's sum that nothing reads. Refuses a base that is not replicated
/// (`CAUSE_NOT_REPLICATE`: it assumes nothing about its caller's certificate).
#[allow(clippy::vec_init_then_push, reason = "Verus has no vec! literal; the expansion is built by push")]
pub fn replicate_expansion(g1: &GraphData, cert: &Vec<RewriteData>, b: u64) -> (r: Result<
    BuiltExpansion,
    GraphRefusal,
>)
    requires
        cert_sorted(cert@),
        b < g1.nodes@.len(),
    ensures
        r matches Ok((expansion, lens, _)) ==> expansion@.len() == rewrite_sub_count(
            cert_den(cert@),
            nid(b as nat, 0),
        ) + 1 && expansion_ok(
            g1.den(),
            cert_den(cert@),
            b as nat,
            expansion@,
            lens@,
            0,
            expansion@.len() as nat,
        ),
{
    let ghost (g, c) = (g1.den(), cert_den(cert@));
    proof {
        lemma_rewrite_of_data(cert@, b as nat);
    }
    let cl = cert.len();
    if b >= cl as u64 {
        return Err(
            GraphRefusal::Failed {
                rule: GraphRule::InputBounds,
                cause: CAUSE_NOT_REPLICATE,
                node: Some(NodeIx(b)),
                values: Vec::new(),
            },
        );
    }
    let cb: usize = b as usize;
    assert(cb as int == b as int && (cb as int) < cl);
    let copies = match &cert[cb] {
        RewriteData::Replicate { copies, uses: _ } => *copies,
        _ => {
            return Err(
                GraphRefusal::Failed {
                    rule: GraphRule::InputBounds,
                    cause: CAUSE_NOT_REPLICATE,
                    node: Some(NodeIx(b)),
                    values: Vec::new(),
                },
            );
        },
    };
    assert(rewrite_of(c, nid(b as nat, 0)) is Replicate);
    assert(copies as nat == rewrite_of(c, nid(b as nat, 0))->Replicate_copies);
    let nl = g1.nodes.len();
    let bu: usize = b as usize;
    assert(bu as int == b as int && (bu as int) < nl);
    if copies >= G2_NODE_CAP {
        let mut values: Vec<i64> = Vec::new();
        values.push(copies as i64);
        return Err(
            GraphRefusal::Failed {
                rule: GraphRule::InputBounds,
                cause: CAUSE_TOO_MANY_NODES,
                node: Some(NodeIx(b)),
                values,
            },
        );
    }
    let l = reference_node_len(g1, b);
    let n = NodeIdData { base: NodeIx(b), sub: 0 };
    let mut expansion: Vec<Option<NodeData>> = Vec::new();
    let mut lens: Vec<u64> = Vec::new();
    let mut steps: u64 = 0;
    let mut j: u64 = 0;
    while j <= copies
        invariant
            j <= copies + 1,
            copies < G2_NODE_CAP,
            cert_sorted(cert@),
            copies as nat == rewrite_of(c, nid(b as nat, 0))->Replicate_copies,
            rewrite_of(c, nid(b as nat, 0)) is Replicate,
            b < g1.nodes@.len(),
            bu as int == b as int,
            g == g1.den() && c == cert_den(cert@),
            n.den() == nid(b as nat, 0),
            forall|s: StepId| #[trigger]
                (g.lens)(ValueId { step: s, node: nid(b as nat, 0) }) == l as nat,
            expansion@.len() == j && lens@.len() == j,
            forall|jj: int|
                0 <= jj < j ==> (#[trigger] expansion@[jj]) is Some && expansion@[jj]->Some_0.den()
                    == expand(g, c, nid(b as nat, 0))[nid(b as nat, jj as nat)] && expand(
                    g,
                    c,
                    nid(b as nat, 0),
                ).contains_key(nid(b as nat, jj as nat)),
            forall|jj: int| 0 <= jj < j ==> #[trigger] lens@[jj] == l,
        decreases copies + 1 - j,
    {
        let me = NodeIdData { base: NodeIx(b), sub: j };
        let (x, n1) = rewire_data(cert, &n, &me, &g1.nodes[bu]);
        steps = sat_add(steps, n1);
        proof {
            lemma_rep_entry(g, c, b as nat, j as nat);
            lemma_reference_node(*g1, b as nat);
            assert(me.den() == nid(b as nat, j as nat));
        }
        expansion.push(Some(x));
        lens.push(l);
        j += 1;
    }
    proof {
        assert forall|jj: nat| 0 <= jj < expansion@.len() implies {
            &&& (expansion@[jj as int] is Some <==> expand(g, c, nid(b as nat, 0)).contains_key(
                nid(b as nat, jj),
            ))
            &&& expansion@[jj as int] matches Some(x) ==> x.den() == expand(
                g,
                c,
                nid(b as nat, 0),
            )[nid(b as nat, jj)]
            &&& forall|s: StepId| #[trigger]
                (derive(g, c).lens)(ValueId { step: s, node: nid(b as nat, jj) })
                    == lens@[jj as int] as nat
        } by {
            lemma_rep_entry(g, c, b as nat, jj);
            assert(expansion@[jj as int] is Some);
        }
        reveal(expansion_ok);
        assert(expansion_ok(g, c, b as nat, expansion@, lens@, 0, expansion@.len() as nat));
    }
    Ok((expansion, lens, steps))
}

// ---------------------------------------------------------------- Expansions to the optimized
// graph
/// Every reference-graph base's expansion (`ns.expansions[b]`, lengths `t.expansion_lens[b]`) is
/// right and complete.
#[verifier::opaque]
pub open spec fn expansions_ok(
    g: OperatorGraph,
    c: RewriteCert,
    n: nat,
    ns: NodesData,
    t: LensData,
) -> bool {
    &&& ns.expansions@.len() == n && t.expansion_lens@.len() == n
    &&& forall|b: int|
        #![trigger ns.expansions@[b]]
        0 <= b < n ==> expansion_ok(
            g,
            c,
            b as nat,
            ns.expansions@[b].subs@,
            t.expansion_lens@[b].subs@,
            0,
            ns.expansions@[b].subs@.len() as nat,
        ) && expansion_end(g, c, b as nat, ns.expansions@[b].subs@.len() as nat)
}

/// What `derive_expansions` returns is right: `ns` holds the nodes of the core's `derive`, each
/// length in `t` is right, and `t` lists every node.
#[verifier::opaque]
pub open spec fn derive_ok(g: OperatorGraph, c: RewriteCert, ns: NodesData, t: LensData) -> bool {
    &&& ns.den() == derive(g, c).nodes
    &&& lens_table(derive(g, c), t)
    &&& forall|m: GraphNodeId| #[trigger] ns.den().contains_key(m) ==> t.listed(m)
}

/// Right and complete expansions for every reference-graph base give `derive_ok`.
pub proof fn lemma_expansions_derive(g1: GraphData, c: RewriteCert, ns: NodesData, t: LensData)
    requires
        expansions_ok(g1.den(), c, g1.nodes@.len(), ns, t),
    ensures
        derive_ok(g1.den(), c, ns, t),
{
    reveal(expansions_ok);
    reveal(expansion_ok);
    reveal(expansion_end);
    reveal(derive_ok);
    reveal(lens_table);
    reveal(GraphData::den);
    reveal(derive);
    let g = g1.den();
    let n = g1.nodes@.len();
    let d = derive(g, c);
    assert forall|m: GraphNodeId| #[trigger]
        ns.den().contains_key(m) == d.nodes.contains_key(m) by {
        let b = m.base;
        assert(base_id(m) == nid(b, 0) && m == nid(b, m.sub));
        if b < n {
            let expansion = ns.expansions@[b as int].subs@;
            assert(expansion_ok(
                g,
                c,
                b,
                expansion,
                t.expansion_lens@[b as int].subs@,
                0,
                expansion.len() as nat,
            ));
            assert(expansion_end(g, c, b, expansion.len() as nat));
            if m.sub < expansion.len() {
                assert(expansion[m.sub as int] is Some <==> expand(g, c, nid(b, 0)).contains_key(
                    nid(b, m.sub),
                ));
            } else {
                assert(!expand(g, c, nid(b, 0)).contains_key(nid(b, m.sub)));
            }
        }
    }
    assert forall|m: GraphNodeId| #[trigger] ns.den().contains_key(m) implies ns.den()[m]
        == d.nodes[m] by {
        let b = m.base;
        assert(base_id(m) == nid(b, 0) && m == nid(b, m.sub));
        let expansion = ns.expansions@[b as int].subs@;
        assert(expansion_ok(
            g,
            c,
            b,
            expansion,
            t.expansion_lens@[b as int].subs@,
            0,
            expansion.len() as nat,
        ));
        assert(expansion[m.sub as int] matches Some(x) ==> x.den() == expand(g, c, nid(b, 0))[nid(
            b,
            m.sub,
        )]);
    }
    assert(ns.den() =~= d.nodes);
    assert forall|id: ValueId| #[trigger] t.listed(id.node) implies (d.lens)(id) == t.at(
        id.node,
    ) by {
        let b = id.node.base;
        let j = id.node.sub;
        assert(id.node == nid(b, j));
        let expansion = ns.expansions@[b as int].subs@;
        assert(expansion_ok(
            g,
            c,
            b,
            expansion,
            t.expansion_lens@[b as int].subs@,
            0,
            expansion.len() as nat,
        ));
        assert(expansion[j as int] == expansion[j as int]);
        assert((d.lens)(ValueId { step: id.step, node: nid(b, j) })
            == t.expansion_lens@[b as int].subs@[j as int] as nat);
        assert(id == ValueId { step: id.step, node: nid(b, j) });
    }
    assert forall|m: GraphNodeId| #[trigger] ns.den().contains_key(m) implies t.listed(m) by {
        let expansion = ns.expansions@[m.base as int].subs@;
        assert(expansion_ok(
            g,
            c,
            m.base,
            expansion,
            t.expansion_lens@[m.base as int].subs@,
            0,
            expansion.len() as nat,
        ));
    }
}

/// The first index `k` whose use is not strictly after use `k - 1`, if any; also returns its steps
/// (one per use).
fn first_unsorted(uses: &[UseData]) -> (r: (Option<usize>, u64))
    ensures
        r.0 is None ==> uses_sorted(uses@),
{
    let mut k: usize = 1;
    while k < uses.len()
        invariant
            1 <= k,
            forall|j: int|
                0 <= j < k - 1 && j < uses@.len() - 1 ==> #[trigger] use_lt(uses@[j], uses@[j + 1]),
        decreases uses@.len() - k,
    {
        let (a, b) = (&uses[k - 1], &uses[k]);
        let lt = a.consumer.base.0 < b.consumer.base.0 || (a.consumer.base.0 == b.consumer.base.0
            && a.consumer.sub < b.consumer.sub) || (a.consumer.base.0 == b.consumer.base.0
            && a.consumer.sub == b.consumer.sub && a.input < b.input);
        if !lt {
            return (Some(k), k as u64);
        }
        k += 1;
    }
    proof {
        reveal(uses_sorted);
    }
    (None, uses.len() as u64)
}

// ---------------------------------------------------------------- The top
/// The optimized graph's nodes and lengths from the plan data, with `derive_ok`. Needs the
/// certificate admissible (`admissible_data`, which `certificate::check_admissible` gives before
/// this in `verify_plan`). Adds its work to `steps`: one per certificate entry, per use checked for
/// order, per use of a partition, per use of a law (one pass finds every law rewrite's use), per
/// reference-graph base, per node of an expansion, per input rewired, per consumer input looked at
/// for slices, and per binary-search probe when a read of a replicated node looks up its copy (at
/// most 64). Refuses a derived graph of more than `G2_NODE_CAP` nodes before building the base
/// expansion that passes it, and again after its slice subs (`InputBounds`, `CAUSE_TOO_MANY_NODES`,
/// values: the size it would reach). A replicated node's uses must be strictly ordered by (consumer
/// base, consumer sub, input); otherwise `InputBounds` at that node, value: the first index out of
/// order. The partition, slice and law expansions are `derive_parts`'.
#[allow(clippy::vec_init_then_push, reason = "Verus has no vec! literal; the refusal values are built by push")]
pub fn derive_expansions(g1: &GraphData, cert: &Vec<RewriteData>, steps: &mut u64) -> (r: Result<
    (NodesData, LensData),
    GraphRefusal,
>)
    requires
        admissible_data(g1.den(), cert_den(cert@)),
    ensures
        r matches Ok((ns, t)) ==> derive_ok(g1.den(), cert_den(cert@), ns, t),
{
    let ghost (g, c) = (g1.den(), cert_den(cert@));
    let nl = g1.nodes.len();
    if cert.len() > nl {
        let mut values: Vec<i64> = Vec::new();
        values.push(cert.len() as i64);
        return Err(
            GraphRefusal::Failed {
                rule: GraphRule::InputBounds,
                cause: CAUSE_CERT_LONGER,
                node: None,
                values,
            },
        );
    }
    let mut count: u64 = cert.len() as u64;
    let mut size: u64 = 0;
    let mut q: usize = 0;
    while q < cert.len()
        invariant
            q <= cert@.len(),
            forall|b: int|
                0 <= b < q ==> match #[trigger] cert@[b] {
                    RewriteData::Replicate { copies: _, uses } => uses_sorted(uses@),
                    _ => true,
                },
        decreases cert@.len() - q,
    {
        if let RewriteData::Replicate { copies: _, uses } = &cert[q] {
            let (bad, n) = first_unsorted(uses.as_slice());
            count = sat_add(count, n);
            if let Some(k) = bad {
                let mut values: Vec<i64> = Vec::new();
                values.push(k as i64);
                return Err(
                    GraphRefusal::Failed {
                        rule: GraphRule::InputBounds,
                        cause: CAUSE_USES_ORDER,
                        node: Some(NodeIx(q as u64)),
                        values,
                    },
                );
            }
        }
        q += 1;
    }
    assert(cert_sorted(cert@)) by {
        reveal(cert_sorted);
    }
    if !check_partition_table_canonical(g1.parts.as_slice(), &mut count) {
        return Err(GraphRefusal::Unsupported(FEATURE_NON_CANONICAL_PARTS));
    }
    // The use of every law rewrite, in one pass over the law table.

    let law_indices_found = law_indices(g1.laws.as_slice(), cert.as_slice(), &mut count);
    let st = match build_slice_table(g1, cert, &mut count) {
        Ok(t) => t,
        Err(e) => {
            return Err(e);
        },
    };
    let mut expansions: Vec<ExpansionNodes> = Vec::new();
    let mut lens: Vec<ExpansionLens> = Vec::new();
    let mut b: usize = 0;
    while b < nl
        invariant
            nl == g1.nodes@.len(),
            b <= nl,
            cert@.len() <= nl,
            g == g1.den() && c == cert_den(cert@),
            admissible_data(g, c),
            cert_sorted(cert@),
            partition_table_canonical(g1.parts@),
            slice_table_ok(*g1, cert@, st@),
            law_indices_found@.len() == cert@.len(),
            forall|bb: int|
                0 <= bb < cert@.len() ==> #[trigger] law_index_ok(
                    g1.laws@,
                    cert@,
                    law_indices_found@,
                    g1.laws@.len(),
                    bb,
                ),
            expansions@.len() == b && lens@.len() == b,
            size <= G2_NODE_CAP,
            forall|bb: int|
                #![trigger expansions@[bb]]
                0 <= bb < b ==> expansion_ok(
                    g,
                    c,
                    bb as nat,
                    expansions@[bb].subs@,
                    lens@[bb].subs@,
                    0,
                    expansions@[bb].subs@.len() as nat,
                ) && expansion_end(g, c, bb as nat, expansions@[bb].subs@.len() as nat),
        decreases nl - b,
    {
        // The base expansion's width (its own rewrite's subs), checked against the cap before it is
        // built.
        let width: u64 = if b < cert.len() {
            match &cert[b] {
                RewriteData::Replicate { copies, uses: _ } => sat_add(*copies, 1),
                RewriteData::Partition { axis: _, extent: _, parts } => sat_add(
                    parts.len() as u64,
                    1,
                ),
                RewriteData::ProvedLaw { law: _, added } => sat_add(*added, 1),
                RewriteData::Identity => 1,
            }
        } else {
            1
        };
        if width > G2_NODE_CAP - size {
            let mut values: Vec<i64> = Vec::new();
            values.push(sat_add(size, width) as i64);
            return Err(
                GraphRefusal::Failed {
                    rule: GraphRule::InputBounds,
                    cause: CAUSE_TOO_MANY_NODES,
                    node: Some(NodeIx(b as u64)),
                    values,
                },
            );
        }
        size += width;
        let law_index = if b < cert.len() {
            law_indices_found[b]
        } else {
            None
        };
        proof {
            if b < cert@.len() {
                assert(law_index_ok(g1.laws@, cert@, law_indices_found@, g1.laws@.len(), b as int));
            }
        }
        let (expansion, ln, n1) = match whole_expansion(g1, cert, st.as_slice(), b, law_index) {
            Ok(p) => p,
            Err(e) => {
                return Err(e);
            },
        };
        count = sat_add(count, n1);
        // The slice subs past the base expansion, against the cap.
        let there = expansion.kept_len();
        let more = there.saturating_sub(width);
        if more > G2_NODE_CAP - size {
            let mut values: Vec<i64> = Vec::new();
            values.push(sat_add(size, more) as i64);
            return Err(
                GraphRefusal::Failed {
                    rule: GraphRule::InputBounds,
                    cause: CAUSE_TOO_MANY_NODES,
                    node: Some(NodeIx(b as u64)),
                    values,
                },
            );
        }
        size += more;
        count = sat_add(count, sat_add(expansion.len(), 1));
        expansions.push(ExpansionNodes { subs: expansion });
        lens.push(ExpansionLens { subs: ln });
        b += 1;
    }
    let ns = NodesData { expansions };
    let t = LensData { expansion_lens: lens };
    proof {
        assert(expansions_ok(g, c, nl as nat, ns, t)) by {
            reveal(expansions_ok);
        }
        lemma_expansions_derive(*g1, c, ns, t);
    }
    *steps = sat_add(*steps, count);
    Ok((ns, t))
}

} // verus!
