//! **The expansions of law-rewritten bases** (`derive_parts` appends the slices to each).
//! `build_law_expansion` gives a law-rewritten base's expansion from the law table: the law
//! application's nodes at subs `0..=rewrite_sub_count`, and their lengths from its length rules.
//! Refusals: `derive_parts`' causes.
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use crate::derive_parts::*;
use crate::derived::*;
use coral_graph_ir::parts::*;
use coral_graph_ir::data::*;
use coral_graph_ir::ids::*;
#[cfg(verus_keep_ghost)]
use crate::law_indices::*;
use coral_graph_ir::refusal::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- Expansions by a law
// A law-rewritten base's own expansion is the law application's nodes, taken as given (core
// `expand_base`), at subs `0..=rewrite_sub_count`; its slices come after it, as for every base
// (`append_slices`). Lengths: the reference graph's at sub 0, the law's length rule at an internal
// node, the reference graph's elsewhere (core `added_len`).
pub(crate) fn copy_input(x: &InputData) -> (r: InputData)
    ensures
        r.den() == x.den(),
{
    InputData {
        source: NodeIdData { base: NodeIx(x.source.base.0), sub: x.source.sub },
        edge: x.edge,
        lo: x.lo,
        hi: x.hi,
        pick: x.pick,
    }
}

/// A copy of node data (same denotation).
pub(crate) fn copy_node(x: &NodeData) -> (r: NodeData)
    ensures
        r.den() == x.den(),
{
    let mut ins: Vec<InputData> = Vec::new();
    let mut i: usize = 0;
    while i < x.inputs.len()
        invariant
            i <= x.inputs@.len(),
            ins@.len() == i,
            forall|j: int| 0 <= j < i ==> (#[trigger] ins@[j]).den() == x.inputs@[j].den(),
        decreases x.inputs@.len() - i,
    {
        ins.push(copy_input(&x.inputs[i]));
        i += 1;
    }
    let r = NodeData { op: x.op, inputs: ins };
    assert(r.den().inputs =~= x.den().inputs);
    r
}

/// The law's nodes at base `b`, by sub below `width`: `expansion[j]` is `imap_of(nodes)` at
/// `(b, j)`.
pub(crate) fn build_law_nodes(u: &LawUseData, b: u64, width: u64) -> (r: Result<
    Vec<Option<NodeData>>,
    GraphRefusal,
>)
    ensures
        r matches Ok(expansion) ==> {
            let m = u.den().0;
            &&& expansion@.len() == width
            &&& forall|j: int|
                0 <= j < width ==> {
                    &&& ((#[trigger] expansion@[j]) is Some <==> m.contains_key(
                        nid(b as nat, j as nat),
                    ))
                    &&& (expansion@[j] matches Some(x) ==> x.den() == m[nid(b as nat, j as nat)])
                }
            &&& forall|k: GraphNodeId| #[trigger] m.contains_key(k) ==> k.base == b && k.sub < width
        },
{
    let ghost s = u.nodes@.map_values(|p: (NodeIdData, NodeData)| (p.0.den(), p.1.den()));
    let mut expansion: Vec<Option<NodeData>> = Vec::new();
    let mut j: u64 = 0;
    while j < width
        invariant
            j <= width,
            expansion@.len() == j,
            forall|i: int| 0 <= i < j ==> (#[trigger] expansion@[i]) is None,
        decreases width - j,
    {
        expansion.push(None);
        j += 1;
    }
    let mut k: usize = 0;
    while k < u.nodes.len()
        invariant
            k <= u.nodes@.len(),
            s == u.nodes@.map_values(|p: (NodeIdData, NodeData)| (p.0.den(), p.1.den())),
            expansion@.len() == width,
            forall|i: int| 0 <= i < k ==> (#[trigger] s[i]).0.base == b && s[i].0.sub < width,
            forall|i: int|
                0 <= i < width ==> {
                    &&& ((#[trigger] expansion@[i]) is Some <==> find(
                        s,
                        nid(b as nat, i as nat),
                        k as nat,
                    ) is Some)
                    &&& (expansion@[i] matches Some(x) ==> Some(x.den()) == find(
                        s,
                        nid(b as nat, i as nat),
                        k as nat,
                    ))
                },
        decreases u.nodes@.len() - k,
    {
        let (id, node) = (&u.nodes[k].0, &u.nodes[k].1);
        assert(s[k as int] == (id.den(), node.den()));
        if id.base.0 != b || id.sub >= width {
            return Err(fail(GraphRule::Admissible, CAUSE_LAW_NODE_SUB, b));
        }
        let ghost r0 = expansion@;
        assert(expansion@.len() == expansion.len());
        let x = copy_node(node);
        expansion.set(id.sub as usize, Some(x));
        proof {
            assert forall|i: int| 0 <= i < width implies {
                &&& ((#[trigger] expansion@[i]) is Some <==> find(
                    s,
                    nid(b as nat, i as nat),
                    (k + 1) as nat,
                ) is Some)
                &&& (expansion@[i] matches Some(y) ==> Some(y.den()) == find(
                    s,
                    nid(b as nat, i as nat),
                    (k + 1) as nat,
                ))
            } by {
                if i == id.sub as int {
                    assert(s[k as int].0 == nid(b as nat, i as nat));
                } else {
                    assert(s[k as int].0 != nid(b as nat, i as nat));
                    assert(expansion@[i] == r0[i]);
                }
            }
        }
        k += 1;
    }
    proof {
        let m = u.den().0;
        assert(m == imap_of(s));
        assert forall|kk: GraphNodeId| #[trigger] m.contains_key(kk) implies kk.base == b && kk.sub
            < width by {
            lemma_find(s, kk, s.len());
        }
    }
    Ok(expansion)
}

/// One length rule's value: `konst + coeff * lens(of)` (the reference graph's length of `of`, the
/// same at every step), when it fits.
pub(crate) fn eval_len_rule(g: &GraphData, rule: &LenRuleData, b: u64) -> (r: Result<
    u64,
    GraphRefusal,
>)
    ensures
        r matches Ok(v) ==> v as nat == rule.den().konst + rule.den().coeff * (g.den().lens)(
            ValueId { step: StepId(0), node: rule.den().of },
        ),
{
    let of_len: u64 = if rule.of.base.0 < g.lens.len() as u64 {
        g.lens[rule.of.base.0 as usize]
    } else {
        0
    };
    proof {
        lemma_g_lens(*g, ValueId { step: StepId(0), node: rule.den().of });
        assert((g.den().lens)(ValueId { step: StepId(0), node: rule.den().of }) == of_len as nat);
        vstd::arithmetic::mul::lemma_mul_upper_bound(
            rule.coeff as int,
            u64::MAX as int,
            of_len as int,
            u64::MAX as int,
        );
        assert((u64::MAX as int) * (u64::MAX as int) <= u128::MAX);
    }
    let pr = (rule.coeff as u128) * (of_len as u128);
    let kk = rule.konst as u128;
    if pr > u128::MAX - kk {
        return Err(fail(GraphRule::InputBounds, CAUSE_LEN_FITS, b));
    }
    let v = pr + kk;
    if v > u64::MAX as u128 {
        return Err(fail(GraphRule::InputBounds, CAUSE_LEN_FITS, b));
    }
    Ok(v as u64)
}

/// The law's lengths at base `b`: `lens[0]` is the reference graph's `full`; `lens[j]` for `j >= 1`
/// the length rule's `konst + coeff * lens(of)` where `imap_of(lens)` has `(b, j)`, else `full`.
pub(crate) fn build_law_lens(g: &GraphData, u: &LawUseData, b: u64, full: u64, width: u64) -> (r:
    Result<Vec<u64>, GraphRefusal>)
    requires
        width >= 1,
    ensures
        r matches Ok(ls) ==> {
            let rules = u.den().1;
            &&& ls@.len() == width
            &&& ls@[0] == full
            &&& forall|j: int|
                1 <= j < width ==> (#[trigger] ls@[j]) as nat == if rules.contains_key(
                    nid(b as nat, j as nat),
                ) {
                    rules[nid(b as nat, j as nat)].konst + rules[nid(b as nat, j as nat)].coeff * (
                    g.den().lens)(
                        ValueId { step: StepId(0), node: rules[nid(b as nat, j as nat)].of },
                    )
                } else {
                    full as nat
                }
        },
{
    let ghost s = u.lens@.map_values(|p: (NodeIdData, LenRuleData)| (p.0.den(), p.1.den()));
    let mut ls: Vec<u64> = Vec::new();
    let mut j: u64 = 0;
    while j < width
        invariant
            j <= width,
            ls@.len() == j,
            forall|i: int| 0 <= i < j ==> (#[trigger] ls@[i]) == full,
        decreases width - j,
    {
        ls.push(full);
        j += 1;
    }
    let mut k: usize = 0;
    while k < u.lens.len()
        invariant
            k <= u.lens@.len(),
            s == u.lens@.map_values(|p: (NodeIdData, LenRuleData)| (p.0.den(), p.1.den())),
            ls@.len() == width,
            ls@[0] == full,
            forall|i: int|
                1 <= i < width ==> (#[trigger] ls@[i]) as nat == match find(
                    s,
                    nid(b as nat, i as nat),
                    k as nat,
                ) {
                    Some(rule) => rule.konst + rule.coeff * (g.den().lens)(
                        ValueId { step: StepId(0), node: rule.of },
                    ),
                    None => full as nat,
                },
        decreases u.lens@.len() - k,
    {
        let (id, rule) = (&u.lens[k].0, &u.lens[k].1);
        assert(s[k as int] == (id.den(), rule.den()));
        let ghost l0 = ls@;
        if id.base.0 == b && 1 <= id.sub && id.sub < width {
            let v = match eval_len_rule(g, rule, b) {
                Ok(v) => v,
                Err(e) => {
                    return Err(e);
                },
            };
            assert(ls@.len() == ls.len());
            ls.set(id.sub as usize, v);
        } else if id.base.0 == b && id.sub == 0 {
            // A length rule at the law's own node (sub 0) is not the core's (laws_wf lists rules at
            // subs >= 1 only).
            return Err(fail(GraphRule::Admissible, CAUSE_LAW_RULE_SUB0, b));
        }
        proof {
            assert forall|i: int| 1 <= i < width implies (#[trigger] ls@[i]) as nat == match find(
                s,
                nid(b as nat, i as nat),
                (k + 1) as nat,
            ) {
                Some(rule2) => rule2.konst + rule2.coeff * (g.den().lens)(
                    ValueId { step: StepId(0), node: rule2.of },
                ),
                None => full as nat,
            } by {
                if s[k as int].0 == nid(b as nat, i as nat) {
                    assert(i == id.sub as int);
                } else {
                    assert(ls@[i] == l0[i]);
                }
            }
        }
        k += 1;
    }
    proof {
        let rules = u.den().1;
        assert(rules == imap_of(s));
    }
    Ok(ls)
}

/// **The own expansion of a law-rewritten reference-graph node `b`**: the law application's nodes
/// and their lengths, before the slices.
pub(crate) fn build_law_expansion(
    g: &GraphData,
    c: &[RewriteData],
    b: usize,
    found: Option<usize>,
) -> (r: Result<(Vec<Option<NodeData>>, Vec<u64>), GraphRefusal>)
    requires
        c@[b as int] matches RewriteData::ProvedLaw { law, .. } && law_found(
            g.laws@,
            law,
            b as u64,
            g.laws@.len(),
            found,
        ),
        b < g.nodes@.len(),
        b < c@.len(),
        admissible_data(g.den(), cert_den(c@)),
    ensures
        r matches Ok((expansion, lens)) ==> expansion@.len() == rewrite_sub_count(
            cert_den(c@),
            nid(b as nat, 0),
        ) + 1 && expansion_ok(
            g.den(),
            cert_den(c@),
            b as nat,
            expansion@,
            lens@,
            0,
            expansion@.len() as nat,
        ),
{
    let ghost (g1, cert) = (g.den(), cert_den(c@));
    let ghost n = nid(b as nat, 0);
    let (law, added) = match &c[b] {
        RewriteData::ProvedLaw { law, added } => (*law, *added),
        _ => vstd::pervasive::unreached(),
    };
    let h = match found {
        Some(h) => h,
        None => return Err(fail(GraphRule::Admissible, CAUSE_NO_LAW, b as u64)),
    };
    if added == u64::MAX {
        return Err(fail(GraphRule::Admissible, CAUSE_LAW_NODE_SUB, b as u64));
    }
    let width = added + 1;
    let u = &g.laws[h];
    let full: u64 = if b < g.lens.len() {
        g.lens[b]
    } else {
        0
    };
    let expansion = match build_law_nodes(u, b as u64, width) {
        Ok(r) => r,
        Err(e) => {
            return Err(e);
        },
    };
    let lens = match build_law_lens(g, u, b as u64, full, width) {
        Ok(l) => l,
        Err(e) => {
            return Err(e);
        },
    };
    proof {
        assert(n == reference_node_id(b as u64));
        lemma_g_lens(*g, ValueId { step: StepId(0), node: n });
        assert(full as nat == (g1.lens)(ValueId { step: StepId(0), node: n }));
        assert(g.nodes@.len() == g.nodes.len());
        lemma_law_expansion(*g, c@, b as nat, (law, added), u.den(), (expansion@, lens@), full);
    }
    Ok((expansion, lens))
}

/// The built law expansion meets the expansion contract.
pub(crate) proof fn lemma_law_expansion(
    g: GraphData,
    c: Seq<RewriteData>,
    b: nat,
    at: (u64, u64),
    ud: (IMap<GraphNodeId, GraphNode>, IMap<GraphNodeId, LenRule>),
    rl: (Seq<Option<NodeData>>, Seq<u64>),
    full: u64,
)
    requires
        b < g.nodes@.len(),
        g.nodes@.len() <= usize::MAX,
        b < c.len(),
        admissible_data(g.den(), cert_den(c)),
        c[b as int] == (RewriteData::ProvedLaw { law: at.0, added: at.1 }),
        find(law_tab(g.laws@), (LawId(at.0 as nat), nid(b, 0)), g.laws@.len()) == Some(ud),
        full as nat == (g.den().lens)(ValueId { step: StepId(0), node: nid(b, 0) }),
        rl.0.len() == at.1 + 1 && rl.1.len() == at.1 + 1,
        rl.1[0] == full,
        forall|j: int|
            0 <= j < at.1 + 1 ==> {
                &&& ((#[trigger] rl.0[j]) is Some <==> ud.0.contains_key(nid(b, j as nat)))
                &&& (rl.0[j] matches Some(x) ==> x.den() == ud.0[nid(b, j as nat)])
            },
        forall|j: int|
            1 <= j < at.1 + 1 ==> (#[trigger] rl.1[j]) as nat == if ud.1.contains_key(
                nid(b, j as nat),
            ) {
                ud.1[nid(b, j as nat)].konst + ud.1[nid(b, j as nat)].coeff * (g.den().lens)(
                    ValueId { step: StepId(0), node: ud.1[nid(b, j as nat)].of },
                )
            } else {
                full as nat
            },
    ensures
        rl.0.len() == rewrite_sub_count(cert_den(c), nid(b, 0)) + 1,
        expansion_ok(g.den(), cert_den(c), b, rl.0, rl.1, 0, rl.0.len() as nat),
{
    reveal(expansion_ok);
    reveal(GraphData::den);
    reveal(RewriteData::den);
    reveal(admissible_data);
    reveal(rewrite_ok);
    reveal(laws_wf);
    reveal(is_slice_node);
    reveal(derive);
    reveal(added_len);
    let (expansion, lens) = rl;
    let (law, added) = at;
    let (g1, cert, n) = (g.den(), cert_den(c), nid(b, 0));
    assert(b <= u64::MAX);
    assert(cert.rewrites.contains_key(n) && cert.rewrites[n] == c[b as int].den());
    lemma_rewrite_of_data(c, b);
    assert(rewrite_of(cert, n) == (Rewrite::ProvedLaw {
        law: LawId(law as nat),
        added: added as nat,
    }));
    lemma_law_apply_reference_graph(g, LawId(law as nat), n);
    assert((g1.laws.apply)(LawId(law as nat), g1.nodes, n) == Some(ud));
    assert(rewrite_ok(g1, n, cert.rewrites[n]));
    assert(laws_wf(g1, n, added as nat, Some(ud)));
    reveal(expand);
    reveal(expand_base);
    reveal(expand_len);
    assert forall|j: nat| #![trigger expansion[j as int]] 0 <= j < expansion.len() implies {
        &&& (expansion[j as int] is Some <==> expand(g1, cert, nid(b, 0)).contains_key(nid(b, j)))
        &&& expansion[j as int] matches Some(x) ==> x.den() == expand(g1, cert, nid(b, 0))[nid(
            b,
            j,
        )]
        &&& forall|s: StepId| #[trigger]
            (derive(g1, cert).lens)(ValueId { step: s, node: nid(b, j) }) == lens[j as int] as nat
    } by {
        let m = nid(b, j);
        assert(!is_slice_node(g1, cert, n, m));
        assert forall|s: StepId| #[trigger]
            (derive(g1, cert).lens)(ValueId { step: s, node: m }) == lens[j as int] as nat by {
            assert(base_id(m) == n);
            assert((g1.lens)(ValueId { step: s, node: n }) == full as nat);
            if j > 0 && ud.1.contains_key(m) {
                let of = ud.1[m].of;
                assert((g1.lens)(ValueId { step: s, node: of }) == (g1.lens)(
                    ValueId { step: StepId(0), node: of },
                ));
            }
        }
    }
}

} // verus!
