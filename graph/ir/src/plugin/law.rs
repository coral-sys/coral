//! Rewrite laws and lists of them. A [`LawSpec`] checks one use of a law or of a partition that the
//! graph lists and proves that the rewrite it states is exact. The use's op numbers mean what the
//! op table and the op list say (`operator_semantics_of`).
use crate::data::{LawUseData, NodeData, PartUseData, RegisteredSpec};
#[cfg(verus_keep_ghost)]
use crate::plugin::list::ids_distinct;
use crate::plugin::list::{Cons, IdList, Named};
#[cfg(verus_keep_ghost)]
use crate::plugin::op::attr_words;
use crate::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::{
    law_entry_ok, partition_defined, partition_exact, partition_zero, parts_cover,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{OperatorSemantics, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
use vstd::prelude::*;

verus! {

/// What the op table means over the op list `O`: op `n` is registered spec `n`, and a spec is the
/// list entry with its id, at its words. An op outside the table, or whose id no entry has, has no
/// value and no acceptable result.
// verus-lint: allow(no-new-open-spec): what a plugin's checked specs mean; plugins and the checks read it as stated
#[verifier::opaque]
pub open spec fn operator_semantics_of<O: OpList>(ops: Seq<RegisteredSpec>) -> OperatorSemantics {
    OperatorSemantics {
        rel: |op: OpId, ins: Seq<Seq<Tensor>>, out: Tensor|
            op.0 < ops.len() && O::rel_at(
                O::index_of(ops[op.0 as int].id@) as int,
                attr_words(ops[op.0 as int].attributes@),
                ins,
                out,
            ),
        exact: |op: OpId, ins: Seq<Seq<Tensor>>|
            if op.0 < ops.len() {
                O::exact_at(
                    O::index_of(ops[op.0 as int].id@) as int,
                    attr_words(ops[op.0 as int].attributes@),
                    ins,
                )
            } else {
                None
            },
    }
}

/// The use's partition is exact under `p`, wherever its parts cover the axis.
// verus-lint: allow(no-new-open-spec): what a plugin's checked specs mean; plugins and the checks read it as stated
pub open spec fn part_use_ok(p: OperatorSemantics, u: PartUseData) -> bool {
    let (op, axis, extent, parts) = u.key();
    parts_cover(extent, parts) ==> {
        &&& partition_exact(p, op, u.den())
        &&& partition_defined(p, op, u.den())
        &&& partition_zero(p, u.den(), axis, extent, parts)
    }
}

/// The use's rewrite of the node `node` is exact under `p`.
// verus-lint: allow(no-new-open-spec): what a plugin's checked specs mean; plugins and the checks read it as stated
pub open spec fn rewrite_use_ok(p: OperatorSemantics, u: LawUseData, node: NodeData) -> bool {
    law_entry_ok(p, u.key().1, node.den(), u.den().0)
}

/// One rewrite law over the op list `O`. A law names the ops it relates by their positions in `O`
/// (`At`), so it may relate ops of crates that do not know each other. `binds` is the use's words
/// in the policy table: the numbers of the ops the law relates, in the law's own order.
pub trait LawSpec<O: OpList>: Named {
    /// This law justifies a use of the partition table. The error is a fixed phrase that names what
    /// failed; a law that splits nothing refuses every use.
    fn check_part(ops: &[RegisteredSpec], binds: &[u64], u: &PartUseData) -> (r: Result<
        (),
        &'static str,
    >)
        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(ops@), *u),
    ;

    /// This law justifies a use of the rewrite table, for the graph node it rewrites. A law that
    /// only splits refuses every use.
    fn check_rewrite(ops: &[RegisteredSpec], binds: &[u64], u: &LawUseData, node: &NodeData) -> (r:
        Result<(), &'static str>)
        ensures
            r is Ok && ids_distinct::<O>() ==> rewrite_use_ok(
                operator_semantics_of::<O>(ops@),
                *u,
                *node,
            ),
    ;
}

/// The laws a root links: `()` and `Cons<A, T>`.
pub trait LawList<O: OpList>: IdList {
    /// Entry `i`'s `check_part`.
    fn check_part_at(i: usize, ops: &[RegisteredSpec], binds: &[u64], u: &PartUseData) -> (r:
        Result<(), &'static str>)
        requires
            i < Self::len(),
        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(ops@), *u),
    ;

    /// Entry `i`'s `check_rewrite`.
    fn check_rewrite_at(
        i: usize,
        ops: &[RegisteredSpec],
        binds: &[u64],
        u: &LawUseData,
        node: &NodeData,
    ) -> (r: Result<(), &'static str>)
        requires
            i < Self::len(),
        ensures
            r is Ok && ids_distinct::<O>() ==> rewrite_use_ok(
                operator_semantics_of::<O>(ops@),
                *u,
                *node,
            ),
    ;
}

impl<O: OpList> LawList<O> for () {
    fn check_part_at(i: usize, ops: &[RegisteredSpec], binds: &[u64], u: &PartUseData) -> (r:
        Result<(), &'static str>) {
        Err("no law is linked")
    }

    fn check_rewrite_at(
        i: usize,
        ops: &[RegisteredSpec],
        binds: &[u64],
        u: &LawUseData,
        node: &NodeData,
    ) -> (r: Result<(), &'static str>) {
        Err("no law is linked")
    }
}

impl<O: OpList, A: LawSpec<O>, T: LawList<O>> LawList<O> for Cons<A, T> {
    fn check_part_at(i: usize, ops: &[RegisteredSpec], binds: &[u64], u: &PartUseData) -> (r:
        Result<(), &'static str>) {
        if i == 0 {
            A::check_part(ops, binds, u)
        } else {
            T::check_part_at(i - 1, ops, binds, u)
        }
    }

    fn check_rewrite_at(
        i: usize,
        ops: &[RegisteredSpec],
        binds: &[u64],
        u: &LawUseData,
        node: &NodeData,
    ) -> (r: Result<(), &'static str>) {
        if i == 0 {
            A::check_rewrite(ops, binds, u, node)
        } else {
            T::check_rewrite_at(i - 1, ops, binds, u, node)
        }
    }
}

} // verus!
