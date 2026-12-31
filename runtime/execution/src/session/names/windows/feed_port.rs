//! **A port that reads kept outputs** (`lemma_feed_served`): the key of its member, and that the
//! stage of the member's step serves the read. From what the record says of this port alone, so
//! that its cost does not depend on all that a unit is given.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        reason = "a proof-only file: plain cargo erases what reads them"
    )
)]
use super::*;

verus! {

/// The form of a port that reads kept outputs, from its key alone.
pub(super) proof fn lemma_feed_form(x: NamedUnit, n: KeyParts, p: int)
    requires
        keyed(x, n, p, PortReach::Feed),
    ensures
        is_const(x.binding.inputs[p].group, -4) && token_word(x.binding.inputs[p].index)
            && x.binding.inputs[p].pin.get() is None,
{
}

/// A port that reads kept outputs and has a member reads the entry of the step before the item's.
proof fn lemma_feed_entry(x: NamedUnit, g: StepSchema, p: int, i: int, j: int, s: StepId) -> (r: (
    int,
    StepId,
))
    requires
        feed_at(x, g, p, i),
        x.step(i) == Some(s) && 0 <= j < count_of(x, p, i),
    ensures
        entry_named(x, p, i, r.0, r.1) && fed_by(x.world.step_graph, g, s) == Some(r.1),
{
    let q = fed_by(x.world.step_graph, g, s)->Some_0;
    let e = choose|e: int| #[trigger] entry_named(x, p, i, e, q);
    (e, q)
}

/// The key of a member that a port has of the kept outputs, and that its step serves such a read:
/// from what the record says of this port alone.
pub(super) proof fn lemma_feed_served(
    x: NamedUnit,
    rec: InvocationWithGraph,
    stages: Seq<StageUses>,
    l: LinksV,
    at: (int, int, int),
) -> (k: ItemKey)
    requires
        feed_at(x, rec.step_schema, at.1, at.0),
        x.step(at.0) is Some && 0 <= at.2 < count_of(x, at.1, at.0),
        is_const(x.binding.inputs[at.1].group, -4) && token_word(x.binding.inputs[at.1].index)
            && x.binding.inputs[at.1].pin.get() is None,
        links_ok(x.world.operator_graph, l) && steps_follow(x.world.step_graph, l),
        session_edges(rec.step_schema) == key_edges(l),
        rec.kind is Tokens && feeds_served(rec.kind, l, stages),
    ensures
        member_key(x, at.1, at.0, at.2, k),
        k.group == -4 && serves(x.world, stages, x.names[k], Use::Feed),
{
    let (i, p, j) = at;
    let s = x.step(i)->Some_0;
    let (e, q) = lemma_feed_entry(x, rec.step_schema, p, i, j, s);
    lemma_feed_member(x, p, i, j, e, q);
    lemma_fed_stage(x, rec, stages, l, s, q);
    ItemKey { group: -4, index: e }
}

} // verus!
