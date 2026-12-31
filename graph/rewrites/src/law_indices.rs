//! **The law table, looked up**: for each node whose rewrite is a law, the use in the table that
//! the core's lookup finds. What the use says of the law is not looked at here.
use coral_graph_ir::data::*;
use coral_graph_ir::steps::count;
use coral_spec::model::graph::*;
use vstd::prelude::*;

verus! {

/// `index` is what the core's lookup finds for `(law, n)` among the table's first `m` uses.
// verus-lint: allow(no-new-open-spec): the core lookup's answer, unfolded by the graph check that reads the table
pub open spec fn law_found(
    laws: Seq<LawUseData>,
    law: u64,
    n: u64,
    m: nat,
    index: Option<usize>,
) -> bool {
    let f = find(law_tab(laws), (LawId(law as nat), reference_node_id(n)), m);
    match index {
        Some(h) => h < laws.len() && f == Some(laws[h as int].den()),
        None => f is None,
    }
}

/// Where node `b`'s use stands, if its rewrite is a law.
// verus-lint: allow(no-new-open-spec): law_found at one node, unfolded by the graph check that reads the table
pub open spec fn law_index_ok(
    laws: Seq<LawUseData>,
    c: Seq<RewriteData>,
    indices: Seq<Option<usize>>,
    m: nat,
    b: int,
) -> bool {
    c[b] matches RewriteData::ProvedLaw { law, .. } ==> law_found(
        laws,
        law,
        b as u64,
        m,
        indices[b],
    )
}

/// Use `h`, noted for its node if the node's rewrite names its law. A later use replaces an earlier
/// one, as in the core.
fn note_use(laws: &[LawUseData], c: &[RewriteData], indices: &mut Vec<Option<usize>>, h: usize)
    requires
        h < laws@.len(),
        c@.len() <= u64::MAX,
        old(indices)@.len() == c@.len(),
        forall|b: int|
            0 <= b < c@.len() ==> #[trigger] law_index_ok(laws@, c@, old(indices)@, h as nat, b),
    ensures
        final(indices)@.len() == c@.len(),
        forall|b: int|
            0 <= b < c@.len() ==> #[trigger] law_index_ok(
                laws@,
                c@,
                final(indices)@,
                (h + 1) as nat,
                b,
            ),
{
    let e = &laws[h];
    let ghost was = indices@;
    let mut hit = false;
    if e.node < c.len() as u64 {
        if let RewriteData::ProvedLaw { law, .. } = &c[e.node as usize] {
            hit = *law == e.law;
        }
    }
    if hit {
        indices.set(e.node as usize, Some(h));
    }
    proof {
        let t = law_tab(laws@);
        assert(t[h as int] == (e.key(), e.den()));
        assert forall|b: int| 0 <= b < c@.len() implies #[trigger] law_index_ok(
            laws@,
            c@,
            indices@,
            (h + 1) as nat,
            b,
        ) by {
            assert(law_index_ok(laws@, c@, was, h as nat, b));
            if let RewriteData::ProvedLaw { law, .. } = c@[b] {
                let k = (LawId(law as nat), reference_node_id(b as u64));
                assert(e.key() == k <==> e.law == law && e.node == b);
                assert(find(t, k, (h + 1) as nat) == if t[h as int].0 == k {
                    Some(t[h as int].1)
                } else {
                    find(t, k, h as nat)
                });
            }
        }
    }
}

/// **Where the table has every law rewrite of the certificate**, in one pass over the table.
pub fn law_indices(laws: &[LawUseData], c: &[RewriteData], steps: &mut u64) -> (indices: Vec<
    Option<usize>,
>)
    ensures
        indices@.len() == c@.len(),
        forall|b: int|
            0 <= b < c@.len() ==> #[trigger] law_index_ok(laws@, c@, indices@, laws@.len(), b),
{
    let n: usize = c.len();
    let mut indices: Vec<Option<usize>> = Vec::new();
    while indices.len() < n
        invariant
            indices@.len() <= n,
            forall|b: int| 0 <= b < indices@.len() ==> #[trigger] indices@[b] is None,
        decreases n - indices@.len(),
    {
        count(steps, 1);
        indices.push(None);
    }
    let mut h: usize = 0;
    while h < laws.len()
        invariant
            h <= laws@.len(),
            n == c@.len(),
            indices@.len() == n,
            forall|b: int|
                0 <= b < c@.len() ==> #[trigger] law_index_ok(laws@, c@, indices@, h as nat, b),
        decreases laws@.len() - h,
    {
        count(steps, 1);
        let ghost m = (h + 1) as nat;
        note_use(laws, c, &mut indices, h);
        h += 1;
        assert(h as nat == m);
    }
    indices
}

} // verus!
