//! What the numbers of a graph name, checked: the operators' registered specs against the linked
//! operators, and each use in the graph's two law tables against the law that is said to justify
//! it. The specs alone are read; a deployment's policy table has them beside its codecs and decode
//! rules (`PolicyData::graph_specs` in `plan/ir`), and a graph without a plan brings its own.
use crate::data::*;
use crate::plugin::law::LawList;
#[cfg(verus_keep_ghost)]
use crate::plugin::law::{part_use_ok, operator_semantics_of, rewrite_use_ok};
#[cfg(verus_keep_ghost)]
use crate::plugin::list::ids_distinct;
use crate::plugin::list::{repeated_id, IdList};
use crate::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use crate::plugin::op::{attr_words, members_have, one_each};
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;

verus! {

/// The registered specs that say what the numbers of a graph mean: `ops[i]` is op `i`, `laws[i]`
/// the law that justifies use `i` of `GraphData::laws`, and `parts[i]` the one for use `i` of
/// `GraphData::parts`.
#[derive(Clone, Copy)]
pub struct GraphSpecs<'a> {
    /// One spec per op id.
    pub ops: &'a [RegisteredSpec],
    /// One spec per use of a law.
    pub laws: &'a [RegisteredSpec],
    /// One spec per use of a partition.
    pub parts: &'a [RegisteredSpec],
}

/// The kind of a registered spec, or of a linked plugin.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SpecKind {
    /// An op family.
    Op,
    /// A number format.
    Codec,
    /// A law that justifies a use of a rewrite.
    Law,
    /// A law that justifies a use of a partition.
    Partition,
    /// The decode rule.
    Decode,
}

/// Why a library refused a policy table.
#[derive(Clone, PartialEq, Eq, Debug)]
#[verifier::allow(autoderive_clone_without_spec)]
pub enum LibraryRefusal {
    /// The root linked more plugins of this kind than a machine word counts.
    TooManyPlugins(SpecKind),
    /// The root linked two plugins of this kind with one id, whether or not a spec uses it.
    RepeatedId(SpecKind, String),
    /// The list does not have one spec for each thing of this kind that the graph names.
    SpecCount {
        /// The kind.
        kind: SpecKind,
        /// How many specs the list has.
        specs: usize,
        /// How many the graph names.
        named: usize,
    },
    /// No linked plugin of this kind has the spec's id.
    UnknownId(SpecKind, usize, String),
    /// The plugin refuses the spec's words.
    WordsRefused(SpecKind, usize, String),
    /// The op's kind is not the one the graph lists.
    OpKindDiffers(usize, String),
    /// Two uses of a table have one key.
    RepeatedKey(SpecKind, usize, usize),
    /// The node of the law's use is not in the graph.
    NoSuchNode(usize),
    /// The law does not justify the use, for this cause.
    LawRefused(SpecKind, usize, String, &'static str),
    /// The deployment lists no decode rule.
    NoDecodeRule,
    /// The decode spec's words do not fit the deployment, for this cause.
    DecodeMismatch(usize, String, &'static str),
}

// ---------------------------------------------------------------- What the specs mean
/// Every exact result of `op` on inputs whose members have the lengths `lens` has length `n`.
// verus-lint: allow(no-new-open-spec): what a plugin's checked specs mean; plugins and the checks read it as stated
#[verifier::opaque]
pub open spec fn exact_len_is(p: OperatorSemantics, op: OpId, lens: Seq<u64>, n: nat) -> bool {
    forall|ins: Seq<Seq<Tensor>>|
        #![trigger (p.exact)(op, ins)]
        members_have(ins, lens) && (p.exact)(op, ins) is Some ==> (p.exact)(op, ins)->0.len() == n
}

/// Some input of the lengths `lens`, one member per input, has a result of length `n` under the
/// policy: its exact value, or, where there is none, a result the relation accepts (a random draw).
// verus-lint: allow(no-new-open-spec): out_len's ensures, which libraries prove and check_exact_lens reads
#[verifier::opaque]
pub open spec fn exact_defined(p: OperatorSemantics, op: OpId, lens: Seq<u64>, n: nat) -> bool {
    exists|ins: Seq<Seq<Tensor>>| #[trigger]
        one_each(ins, lens) && {
            ||| (p.exact)(op, ins) matches Some(t) && t.len() == n
            ||| (p.exact)(op, ins) is None && exists|t: Tensor| #[trigger]
                (p.rel)(op, ins, t) && t.len() == n
        }
}

/// Op spec `i` names a linked family, its words are well formed, and its kind is the graph's.
// verus-lint: allow(no-new-open-spec): what a plugin's checked specs mean; plugins and the checks read it as stated
pub open spec fn op_spec_ok<O: OpList>(ops: Seq<RegisteredSpec>, g: GraphData, i: int) -> bool {
    let spec = ops[i];
    &&& O::index_of(spec.id@) < O::len()
    &&& O::wf_at(O::index_of(spec.id@) as int, attr_words(spec.attributes@))
    &&& O::kind_at(O::index_of(spec.id@) as int, attr_words(spec.attributes@)) == g.kinds@[i].den()
}

/// Every op of the graph `g` has its spec in `ops`.
// verus-lint: allow(no-new-open-spec): what a plugin's checked specs mean; plugins and the checks read it as stated
#[verifier::opaque]
pub open spec fn op_specs_ok<O: OpList>(ops: Seq<RegisteredSpec>, g: GraphData) -> bool {
    &&& ops.len() == g.kinds@.len()
    &&& forall|i: int| 0 <= i < ops.len() ==> #[trigger] op_spec_ok::<O>(ops, g, i)
}

/// Law use `i` is exact for the graph node it names.
// verus-lint: allow(no-new-open-spec): what a plugin's checked specs mean; plugins and the checks read it as stated
pub open spec fn rewrite_use_exact(p: OperatorSemantics, g: GraphData, i: int) -> bool {
    let u = g.laws@[i];
    u.node < g.nodes@.len() && rewrite_use_ok(p, u, g.nodes@[u.node as int])
}

// ---------------------------------------------------------------- What checked uses give
/// The partition table answers with one of its uses.
pub proof fn lemma_partition_use(
    g: GraphData,
    op: OpId,
    a: PartitionAxis,
    n: nat,
    parts: Seq<ISet<nat>>,
) -> (i: int)
    requires
        (laws_den(g.laws@, g.parts@, g.nodes@).partition)(op, a, n, parts) is Some,
    ensures
        0 <= i < g.parts@.len(),
        g.parts@[i].key() == (op, a, n, parts),
        (laws_den(g.laws@, g.parts@, g.nodes@).partition)(op, a, n, parts) == Some(
            g.parts@[i].den(),
        ),
{
    reveal(laws_den);
    let q = g.parts@.map_values(|p: PartUseData| (p.key(), p.den()));
    let k = (op, a, n, parts);
    lemma_find(q, k, q.len());
    let v = find(q, k, q.len())->Some_0;
    let i = choose|i: int| 0 <= i < q.len() && #[trigger] q[i] == (k, v);
    assert(q[i] == (g.parts@[i].key(), g.parts@[i].den()));
    i
}

/// The rewrite table answers with one of its uses, and only for the node that use was made for.
pub proof fn lemma_rewrite_use(
    g: GraphData,
    l: LawId,
    h: IMap<GraphNodeId, GraphNode>,
    n: GraphNodeId,
) -> (i: int)
    requires
        (laws_den(g.laws@, g.parts@, g.nodes@).apply)(l, h, n) is Some,
    ensures
        0 <= i < g.laws@.len(),
        g.laws@[i].key() == (l, n),
        g.laws@[i].node < g.nodes@.len(),
        h[n] == g.nodes@[g.laws@[i].node as int].den(),
        (laws_den(g.laws@, g.parts@, g.nodes@).apply)(l, h, n) == Some(g.laws@[i].den()),
{
    reveal(laws_den);
    let t = law_tab(g.laws@);
    lemma_find(t, (l, n), t.len());
    let v = find(t, (l, n), t.len())->Some_0;
    let i = choose|i: int| 0 <= i < t.len() && #[trigger] t[i] == ((l, n), v);
    assert(t[i] == (g.laws@[i].key(), g.laws@[i].den()));
    i
}

/// Every checked op accepts its own exact result.
pub proof fn lemma_exact_in_rel<O: OpList>(ops: Seq<RegisteredSpec>, g: GraphData)
    requires
        op_specs_ok::<O>(ops, g),
    ensures
        exact_in_rel(operator_semantics_of::<O>(ops)),
{
    reveal(exact_in_rel);
    reveal(operator_semantics_of);
    reveal(op_specs_ok);
    let p = operator_semantics_of::<O>(ops);
    assert forall|op: OpId, ins: Seq<Seq<Tensor>>, out: Tensor|
        #![trigger (p.rel)(op, ins, out)]
        (p.exact)(op, ins) == Some(out) implies (p.rel)(op, ins, out) by {
        let spec = ops[op.0 as int];
        assert(op_spec_ok::<O>(ops, g, op.0 as int));
        O::lemma_exact_rel_at(O::index_of(spec.id@) as int, attr_words(spec.attributes@), ins, out);
    }
}

/// A table whose every use is exact is a sound environment.
pub proof fn lemma_uses_sound(p: OperatorSemantics, g: GraphData)
    requires
        exact_in_rel(p),
        forall|i: int| 0 <= i < g.parts@.len() ==> part_use_ok(p, #[trigger] g.parts@[i]),
        forall|i: int| 0 <= i < g.laws@.len() ==> #[trigger] rewrite_use_exact(p, g, i),
    ensures
        policy_ok(p, laws_den(g.laws@, g.parts@, g.nodes@)),
{
    reveal(operator_semantics_of);
    reveal(law_env_ok);
    reveal(partition_law_ok);
    let laws = laws_den(g.laws@, g.parts@, g.nodes@);
    assert forall|op: OpId, a: PartitionAxis, n: nat, parts: Seq<ISet<nat>>|
        #![trigger (laws.partition)(op, a, n, parts)]
        (laws.partition)(op, a, n, parts) is Some && parts_cover(n, parts) implies {
        &&& partition_exact(p, op, (laws.partition)(op, a, n, parts)->Some_0)
        &&& partition_defined(p, op, (laws.partition)(op, a, n, parts)->Some_0)
        &&& partition_zero(p, (laws.partition)(op, a, n, parts)->Some_0, a, n, parts)
    } by {
        let i = lemma_partition_use(g, op, a, n, parts);
        assert(part_use_ok(p, g.parts@[i]));
    }
    assert forall|l: LawId, h: IMap<GraphNodeId, GraphNode>, n: GraphNodeId|
        #![trigger (laws.apply)(l, h, n)]
        (laws.apply)(l, h, n) is Some implies law_entry_ok(
        p,
        n,
        h[n],
        (laws.apply)(l, h, n)->Some_0.0,
    ) by {
        let i = lemma_rewrite_use(g, l, h, n);
        assert(rewrite_use_exact(p, g, i));
    }
}

/// The witness of an op's `out_len_at` is a witness under the policy its spec gives.
proof fn lemma_defined_op<O: OpList>(
    ops: Seq<RegisteredSpec>,
    op: nat,
    j: int,
    w: Seq<nat>,
    lens: Seq<u64>,
    k: u64,
)
    requires
        op < ops.len(),
        j == O::index_of(ops[op as int].id@),
        w == attr_words(ops[op as int].attributes@),
        exists|ins: Seq<Seq<Tensor>>| #[trigger]
            one_each(ins, lens) && {
                ||| O::exact_at(j, w, ins) matches Some(t) && t.len() == k
                ||| O::exact_at(j, w, ins) is None && O::kind_at(j, w) is Discrete && exists|
                    t: Tensor,
                | #[trigger]
                    O::rel_at(j, w, ins, t) && t.len() == k
            },
    ensures
        exact_defined(operator_semantics_of::<O>(ops), OpId(op), lens, k as nat),
{
    reveal(exact_defined);
    reveal(operator_semantics_of);
    let ins = choose|ins: Seq<Seq<Tensor>>| #[trigger]
        one_each(ins, lens) && {
            ||| O::exact_at(j, w, ins) matches Some(t) && t.len() == k
            ||| O::exact_at(j, w, ins) is None && O::kind_at(j, w) is Discrete && exists|t: Tensor|
             #[trigger]
                O::rel_at(j, w, ins, t) && t.len() == k
        };
    let p = operator_semantics_of::<O>(ops);
    assert((p.exact)(OpId(op), ins) == O::exact_at(j, w, ins));
    if O::exact_at(j, w, ins) is None {
        let t = choose|t: Tensor| #[trigger] O::rel_at(j, w, ins, t) && t.len() == k;
        assert((p.rel)(OpId(op), ins, t));
    }
    assert(one_each(ins, lens));
}

/// The length of every exact result of op `op` on inputs whose members have the lengths `lens`, by
/// the rule of the linked op that the spec `ops[op]` names; `None` when no rule is known. It says
/// so under the meaning that `O` gives the specs (`operator_semantics_of`), which is the one that a
/// checked deployment has.
pub fn out_len<O: OpList>(ops: &[RegisteredSpec], op: u64, lens: &[u64]) -> (n: Option<u64>)
    ensures
        n matches Some(k) ==> exact_len_is(
            operator_semantics_of::<O>(ops@),
            OpId(op as nat),
            lens@,
            k as nat,
        ),
        n matches Some(k) ==> exact_defined(
            operator_semantics_of::<O>(ops@),
            OpId(op as nat),
            lens@,
            k as nat,
        ),
{
    proof {
        reveal(operator_semantics_of);
        reveal(members_have);
    }
    if op >= ops.len() as u64 {
        return None;
    }
    O::len_exec()?;
    let spec = &ops[op as usize];
    let j = O::find(spec.id.as_str())?;
    let n = O::out_len_at(j, spec.attributes.as_slice(), lens);
    proof {
        reveal(exact_len_is);
        let p = operator_semantics_of::<O>(ops@);
        assert forall|ins: Seq<Seq<Tensor>>| #[trigger]
            (p.exact)(OpId(op as nat), ins) == O::exact_at(
                j as int,
                attr_words(spec.attributes@),
                ins,
            ) by {}
        if let Some(k) = n {
            lemma_defined_op::<O>(
                ops@,
                op as nat,
                j as int,
                attr_words(spec.attributes@),
                lens@,
                k,
            );
        }
    }
    n
}

// ---------------------------------------------------------------- The checks
/// No two linked plugins of one kind have one id.
pub fn check_ids<L: IdList>(kind: SpecKind) -> (r: Result<(), LibraryRefusal>)
    ensures
        r is Ok ==> ids_distinct::<L>() && L::len() <= usize::MAX,
{
    proof {
        reveal(ids_distinct);
    }
    match L::len_exec() {
        None => Err(LibraryRefusal::TooManyPlugins(kind)),
        Some(n) => match repeated_id::<L>(n) {
            Some(j) => Err(LibraryRefusal::RepeatedId(kind, L::id_at_exec(j).to_owned())),
            None => Ok(()),
        },
    }
}

/// The list entry a spec names.
pub fn entry_of<L: IdList>(kind: SpecKind, i: usize, spec: &RegisteredSpec) -> (r: Result<
    usize,
    LibraryRefusal,
>)
    requires
        L::len() <= usize::MAX,
    ensures
        r matches Ok(j) ==> j == L::index_of(spec.id@) && j < L::len(),
{
    match L::find(spec.id.as_str()) {
        Some(j) => Ok(j),
        None => Err(LibraryRefusal::UnknownId(kind, i, spec.id.clone())),
    }
}

/// The two kinds are one.
fn same_kind(a: &OpKind, b: &OpKindData) -> (r: bool)
    ensures
        r == (*a == b.den()),
{
    matches!(
        (a, b),
        (OpKind::ClientInput, OpKindData::ClientInput)
        | (OpKind::Weight, OpKindData::Weight)
        | (OpKind::Continuous, OpKindData::Continuous)
        | (OpKind::Discrete, OpKindData::Discrete)
    )
}

/// A graph that names `named` numbers needs as many specs.
fn check_count(kind: SpecKind, specs: usize, named: usize) -> (r: Result<(), LibraryRefusal>)
    ensures
        r is Ok ==> specs == named,
{
    if specs == named {
        Ok(())
    } else {
        Err(LibraryRefusal::SpecCount { kind, specs, named })
    }
}

/// Every op spec is well formed and has the graph's kind.
pub fn check_ops<O: OpList>(ops: &[RegisteredSpec], g: &GraphData) -> (r: Result<
    (),
    LibraryRefusal,
>)
    requires
        O::len() <= usize::MAX,
    ensures
        r is Ok ==> op_specs_ok::<O>(ops@, *g),
{
    proof {
        reveal(op_specs_ok);
    }
    check_count(SpecKind::Op, ops.len(), g.kinds.len())?;
    let mut i: usize = 0;
    while i < ops.len()
        invariant
            i <= ops@.len(),
            ops@.len() == g.kinds@.len(),
            O::len() <= usize::MAX,
            forall|k: int| 0 <= k < i ==> #[trigger] op_spec_ok::<O>(ops@, *g, k),
        decreases ops.len() - i,
    {
        let spec = &ops[i];
        let j = entry_of::<O>(SpecKind::Op, i, spec)?;
        match O::check_at(j, spec.attributes.as_slice()) {
            None => return Err(LibraryRefusal::WordsRefused(SpecKind::Op, i, spec.id.clone())),
            Some(kind) => if !same_kind(&kind, &g.kinds[i]) {
                return Err(LibraryRefusal::OpKindDiffers(i, spec.id.clone()));
            },
        }
        assert(op_spec_ok::<O>(ops@, *g, i as int));
        i += 1;
    }
    Ok(())
}

/// Two uses of partitions have one key: the same op, axis, extent and intervals.
fn same_partition(a: &PartUseData, b: &PartUseData) -> bool {
    let axis =
        matches!(
        (&a.axis, &b.axis),
        (AxisData::Output, AxisData::Output)
        | (AxisData::Reduction, AxisData::Reduction)
        | (AxisData::Expert, AxisData::Expert)
    );
    if !axis || a.op != b.op || a.extent != b.extent || a.parts.len() != b.parts.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.parts.len()
        invariant
            a.parts@.len() == b.parts@.len(),
        decreases a.parts.len() - i,
    {
        let x = &a.parts[i].ranges;
        let y = &b.parts[i].ranges;
        if x.len() != y.len() {
            return false;
        }
        let mut k: usize = 0;
        while k < x.len()
            invariant
                x@.len() == y@.len(),
            decreases x.len() - k,
        {
            if x[k].0 != y[k].0 || x[k].1 != y[k].1 {
                return false;
            }
            k += 1;
        }
        i += 1;
    }
    true
}

/// The first use of a partition before `i` with use `i`'s key. A repeated key would leave it open
/// which use a partition of the certificate means.
fn earlier_partition(g: &GraphData, i: usize) -> Option<usize>
    requires
        i < g.parts@.len(),
{
    let mut k: usize = 0;
    while k < i
        invariant
            i < g.parts@.len(),
        decreases i - k,
    {
        if same_partition(&g.parts[k], &g.parts[i]) {
            return Some(k);
        }
        k += 1;
    }
    None
}

/// The first use of a law before `i` for use `i`'s law and node.
fn earlier_law(g: &GraphData, i: usize) -> Option<usize>
    requires
        i < g.laws@.len(),
{
    let mut k: usize = 0;
    while k < i
        invariant
            i < g.laws@.len(),
        decreases i - k,
    {
        if g.laws[k].law == g.laws[i].law && g.laws[k].node == g.laws[i].node {
            return Some(k);
        }
        k += 1;
    }
    None
}

/// Every use of a partition passes the law its spec names.
pub fn check_parts<O: OpList, L: LawList<O>>(t: &GraphSpecs, g: &GraphData) -> (r: Result<
    (),
    LibraryRefusal,
>)
    requires
        ids_distinct::<O>(),
        L::len() <= usize::MAX,
    ensures
        r is Ok ==> forall|i: int|
            0 <= i < g.parts@.len() ==> part_use_ok(
                operator_semantics_of::<O>(t.ops@),
                #[trigger] g.parts@[i],
            ),
{
    check_count(SpecKind::Partition, t.parts.len(), g.parts.len())?;
    let mut i: usize = 0;
    while i < g.parts.len()
        invariant
            i <= g.parts@.len(),
            t.parts@.len() == g.parts@.len(),
            ids_distinct::<O>(),
            L::len() <= usize::MAX,
            forall|k: int|
                0 <= k < i ==> part_use_ok(
                    operator_semantics_of::<O>(t.ops@),
                    #[trigger] g.parts@[k],
                ),
        decreases g.parts.len() - i,
    {
        let spec = &t.parts[i];
        if let Some(k) = earlier_partition(g, i) {
            return Err(LibraryRefusal::RepeatedKey(SpecKind::Partition, k, i));
        }
        let j = entry_of::<L>(SpecKind::Partition, i, spec)?;
        if let Err(cause) = L::check_part_at(j, t.ops, spec.attributes.as_slice(), &g.parts[i]) {
            return Err(LibraryRefusal::LawRefused(SpecKind::Partition, i, spec.id.clone(), cause));
        }
        i += 1;
    }
    Ok(())
}

/// Every use of a law passes the law its spec names, for the graph node it rewrites.
pub fn check_laws<O: OpList, L: LawList<O>>(t: &GraphSpecs, g: &GraphData) -> (r: Result<
    (),
    LibraryRefusal,
>)
    requires
        ids_distinct::<O>(),
        L::len() <= usize::MAX,
    ensures
        r is Ok ==> forall|i: int|
            0 <= i < g.laws@.len() ==> #[trigger] rewrite_use_exact(
                operator_semantics_of::<O>(t.ops@),
                *g,
                i,
            ),
{
    check_count(SpecKind::Law, t.laws.len(), g.laws.len())?;
    let mut i: usize = 0;
    while i < g.laws.len()
        invariant
            i <= g.laws@.len(),
            t.laws@.len() == g.laws@.len(),
            ids_distinct::<O>(),
            L::len() <= usize::MAX,
            forall|k: int|
                0 <= k < i ==> #[trigger] rewrite_use_exact(
                    operator_semantics_of::<O>(t.ops@),
                    *g,
                    k,
                ),
        decreases g.laws.len() - i,
    {
        let spec = &t.laws[i];
        let u = &g.laws[i];
        if u.node >= g.nodes.len() as u64 {
            return Err(LibraryRefusal::NoSuchNode(i));
        }
        if let Some(k) = earlier_law(g, i) {
            return Err(LibraryRefusal::RepeatedKey(SpecKind::Law, k, i));
        }
        let j = entry_of::<L>(SpecKind::Law, i, spec)?;
        if let Err(cause) = L::check_rewrite_at(
            j,
            t.ops,
            spec.attributes.as_slice(),
            u,
            &g.nodes[u.node as usize],
        ) {
            return Err(LibraryRefusal::LawRefused(SpecKind::Law, i, spec.id.clone(), cause));
        }
        assert(rewrite_use_exact(operator_semantics_of::<O>(t.ops@), *g, i as int));
        i += 1;
    }
    Ok(())
}

/// **The specs `t` and the graph `g` fit**: every op spec names a linked family that takes its
/// words and has the kind that `g` lists, and every use of a partition and of a law in `g` is one
/// that its law in `t` justifies. It asks nothing of a rewrite. To check a rewritten graph take
/// `check_rewrites` (coral-graph-verifier), which calls this and checks the certificate too.
pub fn check_graph_specs<O: OpList, L: LawList<O>>(t: &GraphSpecs, g: &GraphData) -> (r: Result<
    (),
    LibraryRefusal,
>)
    ensures
        r is Ok ==> {
            &&& ids_distinct::<O>() && ids_distinct::<L>()
            &&& op_specs_ok::<O>(t.ops@, *g)
            &&& policy_ok(operator_semantics_of::<O>(t.ops@), g.den().laws)
        },
{
    check_ids::<O>(SpecKind::Op)?;
    check_ids::<L>(SpecKind::Law)?;
    check_ops::<O>(t.ops, g)?;
    check_parts::<O, L>(t, g)?;
    check_laws::<O, L>(t, g)?;
    proof {
        reveal(GraphData::den);
        lemma_exact_in_rel::<O>(t.ops@, *g);
        lemma_uses_sound(operator_semantics_of::<O>(t.ops@), *g);
    }
    Ok(())
}

} // verus!
