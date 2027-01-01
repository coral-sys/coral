//! **The port that an operand reads** (`lemma_operand_port`). It is part of the proof of
//! `lemma_operand_exact` in [`super`], in a lemma of its own so that its cost does not depend on
//! the proof around it.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        reason = "a proof-only file: plain cargo erases what reads them"
    )
)]
use super::*;

verus! {

/// The port `p` that operand `at.2` of body node `at.1` reads has, at item `at.0`, exactly the
/// members of the graph input's window (`exact_at`), whatever its reach is.
pub(super) proof fn lemma_operand_port(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    at: (int, int, int),
    p: int,
)
    requires
        given(x, rec, n),
        0 <= at.0 < x.items(),
        0 <= at.1 < x.contract.body.len(),
        0 <= at.2 < x.contract.body[at.1].args.len(),
        x.contract.body[at.1].args[at.2] matches Operand::Input(q) && q == p,
    ensures
        x.step(at.0) matches Some(s) && exact_at(
            x,
            at.0,
            p,
            s,
            x.world.operator_graph.nodes[x.binding.body_nodes[at.1]].inputs[at.2],
        ),
{
    reveal(operand_follows);
    let (i, bi, a) = at;
    assert(x.step(i) is Some);
    let s = x.step(i)->Some_0;
    let gi = x.world.operator_graph.nodes[x.binding.body_nodes[bi]].inputs[a];
    lemma_graph_ok(x.world.operator_graph, x.contract, x.binding);
    assert(operand_follows(x.world.operator_graph, x.contract, x.binding, bi, a));
    lemma_ports_named(x, rec, n, i, p);
    let r = lemma_keyed(x, n, record_kind(rec.kind), p);
    assert(reaches(n, r, gi.window)) by {
        reveal(read_with);
    }
    assert(looks_back(gi) ==> earlier_step_edge(
        session_edges(rec.step_schema),
        record_kind(rec.kind),
        x.binding.inputs[p].group,
    ) == Some(gi.window.edge)) by {
        reveal(unit_reads);
    }
    reveal(earlier_step_edge);
    assert(members_defined(x.memory, x.args, x.contract.inputs[p], i));
    lemma_kind_of_port(x, rec, n, i, p, r);
    assert(!by_its_rows(x, n, p)) by {
        reveal(by_its_rows);
    }
    match r {
        PortReach::Same if by_its_place(x, p) => lemma_place_exact(x, rec, n, i, p, gi),
        PortReach::Same => {
            let k = lemma_item_key(x, i);
            lemma_same_exact(x, i, p, k, gi);
        },
        PortReach::Load => {
            lemma_load_named(x, rec, n);
            lemma_load_exact(x, i, p, s, gi);
        },
        PortReach::Chain { .. } | PortReach::Window { .. } | PortReach::Earlier => lemma_kept_exact(
            x,
            rec,
            n,
            i,
            p,
            gi,
            r,
        ),
        PortReach::Feed => {
            lemma_feed_known(x, rec, n, i, p);
            lemma_feed_exact(x, rec.step_schema, i, p, s, gi);
        },
        PortReach::Back if of_tokens(rec.kind) => {
            lemma_back_known(x, rec, n, i, p);
            lemma_carried_exact(x, rec.step_schema, i, p, s, gi);
        },
        // An operand that reads a port by itself never has these two (`reaches`).
        PortReach::Piece | PortReach::BeforeRecord { .. } => {},
        PortReach::Group { .. } => lemma_group_exact(x, rec, n, at, p, gi, r),
        PortReach::Alone { .. } => lemma_alone_exact(x, rec, n, i, p, gi, r),
        PortReach::Value { .. } => {
            value_ports_proof::lemma_value_exact(x, rec, n, i, p, s, gi, r);
        },
        _ => lemma_earlier_step_exact(x, rec, n, i, p, gi),
    }
}

} // verus!
