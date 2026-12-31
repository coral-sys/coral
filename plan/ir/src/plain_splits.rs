//! **Does a deployment only split, copy and join?** (`check_plain_splits`): read off its tables,
//! whether its rewrite of the model is one of `coral_spec::serving::by_model::plain_splits`. It is
//! asked for one optional corollary, the sentence by the model, and by nobody else: no start asks
//! it, and a deployment outside the corollary is served, and right by the release claim, as every
//! other. So a new way to compute a model never has to be added here to be served.
use coral_graph_ir::data::{AxisData, OpListData, PartUseData, RewriteData, RegisteredSpec};
use crate::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::{GraphData, opt_ops, parts_den};
use crate::model::ModelData;
#[cfg(verus_keep_ghost)]
use crate::model::model_matches;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::specs::lemma_partition_use;
use coral_graph_ir::plugin::op::{OpClass, OpList};
use coral_graph_ir::plugin::text::same_text;
#[cfg(verus_keep_ghost)]
use crate::served_rewrite::{lemma_names_joined, library_of, model_of, names_in, rewriting_of};
use coral_spec::model::eval::{CodecEnv, Tensor};
use coral_spec::model::graph::GraphNodeId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
use coral_spec::serving::by_model::SplitForm;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::by_model::{
    may_compute, accepts_exact_only_at, parts_added, parts_its_own, plain_at, plain_split,
    plain_splits, slices_accept_exact_only,
};
use vstd::prelude::*;

verus! {

/// **The form that a caller asks for** (`coral_spec::serving::by_model::SplitForm`), as words.
#[derive(Clone, Copy, Debug)]
pub struct AskedForm<'a> {
    /// The most parts of a split.
    pub most: u64,
    /// The ids of the operators that may add parts.
    pub sums: &'a [&'a str],
    /// Where a part may be another operator than the split one: the model's id, and then the
    /// part's.
    pub stands_for: &'a [(&'a str, &'a str)],
}

impl<'a> AskedForm<'a> {
    /// What it asks.
    #[verifier::opaque]
    pub open spec fn form(self) -> SplitForm {
        SplitForm {
            most: self.most as nat,
            sums: ISet::new(
                |id: Seq<char>|
                    exists|i: int| 0 <= i < self.sums@.len() && #[trigger] self.sums@[i]@ == id,
            ),
            stands_for: ISet::new(
                |p: (Seq<char>, Seq<char>)|
                    exists|i: int|
                        0 <= i < self.stands_for@.len() && (#[trigger] self.stands_for@[i]).0@
                            == p.0 && self.stands_for@[i].1@ == p.1,
            ),
        }
    }
}

/// Every split of the table is plain, and no node has a law of its own.
#[verifier::opaque]
pub open spec fn tables_plain<O: OpList>(d: DeploymentData, form: SplitForm) -> bool {
    &&& forall|i: int|
        0 <= i < d.reference_graph.parts@.len() ==> use_plain::<O>(
            d.policy.ops@,
            form,
            #[trigger] d.reference_graph.parts@[i],
        )
    &&& forall|n: int| 0 <= n < d.cert@.len() ==> !(#[trigger] d.cert@[n] is ProvedLaw)
}

/// Row `u` of the table is a plain split.
// verus-lint: allow(no-new-open-spec): one row of `tables_plain`
pub open spec fn use_plain<O: OpList>(
    ops: Seq<RegisteredSpec>,
    form: SplitForm,
    u: PartUseData,
) -> bool {
    plain_split(library_of::<O>(), names_in(ops), form, OpId(u.op as nat), u.axis.den(), u.den())
}

/// Whether operator `o` of the table accepts the exact result alone.
fn moves<O: OpList>(ops: &[RegisteredSpec], o: u64) -> (r: bool)
    requires
        O::len() <= usize::MAX,
    ensures
        r ==> accepts_exact_only_at(library_of::<O>(), names_in(ops@), OpId(o as nat)),
{
    if o >= ops.len() as u64 {
        return false;
    }
    let spec = &ops[o as usize];
    match O::find(spec.id.as_str()) {
        Some(j) => matches!(O::class_at_exec(j, spec.attributes.as_slice()), Some(OpClass::Exact)),
        None => false,
    }
}

/// Whether each operator of the list accepts the exact result alone (`moves`).
fn all_move<O: OpList>(ops: &[RegisteredSpec], list: &OpListData) -> (r: bool)
    requires
        O::len() <= usize::MAX,
    ensures
        r ==> forall|k: int|
            0 <= k < list.ops@.len() ==> accepts_exact_only_at(
                library_of::<O>(),
                names_in(ops@),
                OpId(#[trigger] list.ops@[k] as nat),
            ),
{
    let mut k: usize = 0;
    while k < list.ops.len()
        invariant
            k <= list.ops@.len(),
            O::len() <= usize::MAX,
            forall|j: int|
                0 <= j < k ==> accepts_exact_only_at(
                    library_of::<O>(),
                    names_in(ops@),
                    OpId(#[trigger] list.ops@[j] as nat),
                ),
        decreases list.ops.len() - k,
    {
        if !moves::<O>(ops, list.ops[k]) {
            return false;
        }
        k += 1;
    }
    true
}

/// Whether every operator that slices an input of the row accepts the exact result alone (`moves`).
fn slices_all_move<O: OpList>(ops: &[RegisteredSpec], u: &PartUseData) -> (r: bool)
    requires
        O::len() <= usize::MAX,
    ensures
        r ==> slices_accept_exact_only(library_of::<O>(), names_in(ops@), u.den()),
{
    let mut i: usize = 0;
    while i < u.in_slices.len()
        invariant
            i <= u.in_slices@.len(),
            O::len() <= usize::MAX,
            forall|j: int, k: int|
                0 <= j < i && u.in_slices@[j] is Some && 0 <= k < u.in_slices@[j]->0.ops@.len()
                    ==> accepts_exact_only_at(
                    library_of::<O>(),
                    names_in(ops@),
                    OpId(#[trigger] u.in_slices@[j]->0.ops@[k] as nat),
                ),
        decreases u.in_slices.len() - i,
    {
        if let Some(list) = &u.in_slices[i] {
            if !all_move::<O>(ops, list) {
                return false;
            }
        }
        i += 1;
    }
    proof {
        reveal(slices_accept_exact_only);
        let po = u.den();
        assert forall|j: int, k: int|
            0 <= j < po.in_slices.len() && po.in_slices[j] is Some && 0 <= k
                < po.in_slices[j]->0.len() implies accepts_exact_only_at(
            library_of::<O>(),
            names_in(ops@),
            #[trigger] po.in_slices[j]->0[k],
        ) by {
            assert(po.in_slices[j] == opt_ops(u.in_slices@[j]));
            assert(po.in_slices[j]->0[k] == OpId(u.in_slices@[j]->0.ops@[k] as nat));
        }
    }
    true
}

/// Whether operator `part` is `op` by its id, or stands for it.
fn computes(ops: &[RegisteredSpec], asked: &AskedForm<'_>, op: u64, part: u64) -> (r: bool)
    ensures
        r ==> may_compute(names_in(ops@), asked.form(), OpId(op as nat), OpId(part as nat)),
{
    let n = ops.len() as u64;
    if op >= n || part >= n {
        return false;
    }
    let (of, by) = (ops[op as usize].id.as_str(), ops[part as usize].id.as_str());
    if same_text(by, of) {
        return true;
    }
    let mut i: usize = 0;
    while i < asked.stands_for.len()
        invariant
            i <= asked.stands_for@.len(),
            n == ops@.len() && op < n && part < n,
            of@ == ops@[op as int].id@ && by@ == ops@[part as int].id@,
        decreases asked.stands_for.len() - i,
    {
        if same_text(asked.stands_for[i].0, of) && same_text(asked.stands_for[i].1, by) {
            proof {
                reveal(AskedForm::form);
                assert(asked.stands_for@[i as int].0@ == names_in(ops@)[op as int].id
                    && asked.stands_for@[i as int].1@ == names_in(ops@)[part as int].id);
            }
            return true;
        }
        i += 1;
    }
    false
}

/// Whether the operator of each part of the row is the split one by its id, or stands for it
/// (`computes`).
fn all_its_own(ops: &[RegisteredSpec], asked: &AskedForm<'_>, u: &PartUseData) -> (r: bool)
    ensures
        r ==> parts_its_own(names_in(ops@), asked.form(), OpId(u.op as nat), u.den()),
{
    let mut k: usize = 0;
    while k < u.ops.len()
        invariant
            k <= u.ops@.len(),
            forall|j: int|
                0 <= j < k ==> may_compute(
                    names_in(ops@),
                    asked.form(),
                    OpId(u.op as nat),
                    OpId(#[trigger] u.ops@[j] as nat),
                ),
        decreases u.ops.len() - k,
    {
        if !computes(ops, asked, u.op, u.ops[k]) {
            return false;
        }
        k += 1;
    }
    proof {
        reveal(parts_its_own);
        let po = u.den();
        assert forall|j: int| 0 <= j < po.parts.len() implies may_compute(
            names_in(ops@),
            asked.form(),
            OpId(u.op as nat),
            #[trigger] po.parts[j],
        ) by {
            assert(po.parts[j] == OpId(u.ops@[j] as nat));
        }
    }
    true
}

/// Whether one of the asked sums adds the parts of the row.
fn adds_parts(ops: &[RegisteredSpec], asked: &AskedForm<'_>, u: &PartUseData) -> (r: bool)
    ensures
        r ==> parts_added(names_in(ops@), asked.form().sums, u.axis.den(), u.den()),
{
    let n = ops.len() as u64;
    if matches!(u.axis, AxisData::Output) || u.ops.len() < 2 || u.combine >= n {
        return false;
    }
    let mut i: usize = 0;
    while i < asked.sums.len()
        invariant
            i <= asked.sums@.len(),
            n == ops@.len() && u.combine < n,
            u.ops@.len() >= 2 && !(u.axis is Output),
        decreases asked.sums.len() - i,
    {
        if same_text(asked.sums[i], ops[u.combine as usize].id.as_str()) {
            proof {
                reveal(parts_added);
                reveal(AskedForm::form);
                assert(asked.sums@[i as int]@ == names_in(ops@)[u.combine as int].id);
            }
            return true;
        }
        i += 1;
    }
    false
}

/// **Why a deployment is outside the corollary**: what in its tables is more than a split, a copy
/// or a join. It is no error: such a deployment is right by the release claim, and served as every
/// other.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OutsideCorollary {
    /// This node of the model has nodes of a law's own in its place.
    OwnLaw {
        /// The node.
        node: usize,
    },
    /// This row of the table of splits has more parts than were asked for.
    MoreParts {
        /// The row.
        partition: usize,
    },
    /// A part of this row is computed by another operator than the split one, and none that was
    /// asked to stand for it.
    OtherOperator {
        /// The row.
        partition: usize,
    },
    /// A part of this row reads an input that an operator computed for it, and did not only cut.
    ComputedSlice {
        /// The row.
        partition: usize,
    },
    /// The parts of this row are put together by an operator that computes, and is none of those
    /// that were named as sums.
    ComputedJoin {
        /// The row.
        partition: usize,
    },
    /// More operators are linked than a machine word counts.
    TooManyOperators,
}

/// Whether the tables only split, copy and join as `asked` says. `Ok` is a proof. An `Err` names
/// what is outside, and is no fault of the deployment.
pub fn check_plain_splits<O: OpList>(d: &DeploymentData, asked: &AskedForm<'_>) -> (r: Result<
    (),
    OutsideCorollary,
>)
    ensures
        r is Ok ==> tables_plain::<O>(*d, asked.form()),
{
    if O::len_exec().is_none() {
        return Err(OutsideCorollary::TooManyOperators);
    }
    let mut node: usize = 0;
    while node < d.cert.len()
        invariant
            node <= d.cert@.len(),
            forall|j: int| 0 <= j < node ==> !(#[trigger] d.cert@[j] is ProvedLaw),
        decreases d.cert.len() - node,
    {
        if matches!(d.cert[node], RewriteData::ProvedLaw { .. }) {
            return Err(OutsideCorollary::OwnLaw { node });
        }
        node += 1;
    }
    let (ops, partitions) = (d.policy.ops.as_slice(), &d.reference_graph.parts);
    let mut row: usize = 0;
    while row < partitions.len()
        invariant
            row <= partitions@.len(),
            O::len() <= usize::MAX,
            ops@ == d.policy.ops@,
            forall|j: int|
                0 <= j < row ==> use_plain::<O>(ops@, asked.form(), #[trigger] partitions@[j]),
        decreases partitions.len() - row,
    {
        let u = &partitions[row];
        if u.ops.len() as u64 > asked.most {
            return Err(OutsideCorollary::MoreParts { partition: row });
        }
        if !slices_all_move::<O>(ops, u) {
            return Err(OutsideCorollary::ComputedSlice { partition: row });
        }
        if !all_its_own(ops, asked, u) {
            return Err(OutsideCorollary::OtherOperator { partition: row });
        }
        if !moves::<O>(ops, u.combine) && !adds_parts(ops, asked, u) {
            return Err(OutsideCorollary::ComputedJoin { partition: row });
        }
        assert(use_plain::<O>(ops@, asked.form(), *u)) by {
            reveal(AskedForm::form);
        }
        row += 1;
    }
    proof {
        reveal(tables_plain);
    }
    Ok(())
}

/// **Then the served rewrite is one of the plain ones.**
pub proof fn lemma_plain_splits<O: OpList>(
    m: ModelData,
    d: DeploymentData,
    form: SplitForm,
    weights: IMap<GraphNodeId, Tensor>,
    codecs: CodecEnv,
)
    requires
        model_matches(m, d),
        tables_plain::<O>(d, form),
    ensures
        plain_splits(model_of(m, weights, codecs), library_of::<O>(), form).contains(
            rewriting_of(m, d),
        ),
{
    let (own, lib, x, g) = (
        model_of(m, weights, codecs),
        library_of::<O>(),
        rewriting_of(m, d),
        d.reference_graph,
    );
    lemma_names_joined(m, d);
    assert(own.names + x.added == names_in(d.policy.ops@));
    reveal(tables_plain);
    assert forall|n: GraphNodeId| #[trigger] x.cert.rewrites.contains_key(n) implies plain_at(
        own,
        lib,
        form,
        x,
        n,
    ) by {
        reveal(plain_at);
        reveal(RewriteData::den);
        let rw = d.cert@[n.base as int];
        assert(x.cert.rewrites[n] == rw.den());
        let op = own.graph.nodes[n].op;
        if let RewriteData::Partition { axis, extent, parts } = rw {
            let ps = parts_den(parts@);
            assert(x.laws.partition == g.den().laws.partition);
            if (x.laws.partition)(op, axis.den(), extent as nat, ps) is Some {
                assert(g.den().laws == coral_graph_ir::data::laws_den(g.laws@, g.parts@, g.nodes@))
                    by {
                    reveal(GraphData::den);
                }
                let i = lemma_partition_use(g, op, axis.den(), extent as nat, ps);
                assert(use_plain::<O>(d.policy.ops@, form, g.parts@[i]));
                assert(g.parts@[i].key().0 == op && g.parts@[i].key().1 == axis.den());
            }
        }
    }
    reveal(plain_splits);
}

} // verus!
