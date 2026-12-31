//! What a root linked, as one [`Library`]: the lists of ops, laws, codecs and decode rules. It
//! gives the numbers of a deployment their meaning (`env_of`) and checks the policy table once
//! ([`Library::check`]). There is one implementation, [`Plugins`], proved here for every choice of
//! lists, so a root proves nothing.
use crate::data::*;
use coral_graph_ir::data::*;
use coral_spec::model::value::{CodecIx, WordKindData};
use crate::plugin::codec::{CodecList, NumberFormat};
use crate::plugin::decode::DecodeList;
use coral_graph_ir::plugin::law::LawList;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::operator_semantics_of;
use crate::derived_links::{check_output_kept, check_output_unsliced, check_words_kept};
use crate::plugin::links::check_links;
#[cfg(verus_keep_ghost)]
use crate::plugin::links::links_ok;
#[cfg(verus_keep_ghost)]
use crate::derived_links::{
    lemma_links_view_at_bases, links_at_bases, output_kept, output_unsliced, words_kept,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::specs::{
    lemma_exact_in_rel, lemma_rewrite_use, lemma_partition_use, lemma_uses_sound, op_specs_ok,
};
use coral_graph_ir::plugin::specs::{
    check_ids, check_laws, check_ops, check_parts, entry_of, LibraryRefusal, SpecKind,
};
use crate::refusal::Refusal;
use coral_spec::execution::plan_verifier::*;
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{decode_word, same_shape, word_width, WordKind};
use core::marker::PhantomData;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the tables mean
/// What the codec table means over the list `C`: codec `n` is row `n`. A codec outside it decodes
/// nothing.
// verus-lint: allow(no-new-open-spec): what a plugin's checked rows mean; plugins and the checks read it as stated
#[verifier::opaque]
pub open spec fn codecs_of<C: CodecList>(specs: Seq<RegisteredSpec>) -> CodecEnv {
    CodecEnv {
        decode: |c: CodecId, lane: int, cells: Seq<Seq<u8>>|
            if c.0 < specs.len() {
                C::decode_at(
                    C::index_of(specs[c.0 as int].id@) as int,
                    attr_words(specs[c.0 as int].attributes@),
                    lane,
                    cells,
                )
            } else {
                Scalar::NonFinite
            },
        float: ISet::new(
            |c: CodecId|
                c.0 < specs.len() && C::format_at(
                    C::index_of(specs[c.0 as int].id@) as int,
                    attr_words(specs[c.0 as int].attributes@),
                ) matches Some(NumberFormat::Float { .. }),
        ),
    }
}

/// The environment a deployment's own tables have over the lists `O` and `C`. It depends on nothing
/// else.
// verus-lint: allow(no-new-open-spec): what a plugin's checked rows mean; plugins and the checks read it as stated
pub open spec fn env_of<O: OpList, C: CodecList>(d: DeploymentData) -> SemanticsEnv {
    SemanticsEnv {
        policy: operator_semantics_of::<O>(d.policy.ops@),
        laws: laws_den(d.reference_graph.laws@, d.reference_graph.parts@, d.reference_graph.nodes@),
        codecs: codecs_of::<C>(d.policy.codecs@),
    }
}

/// Every op of the deployment's graph has its row.
// verus-lint: allow(no-new-open-spec): what a plugin's checked rows mean; plugins and the checks read it as stated
pub open spec fn ops_ok<O: OpList>(d: DeploymentData) -> bool {
    op_specs_ok::<O>(d.policy.ops@, d.reference_graph)
}

/// Codec row `i` names a linked format and its words are well formed.
// verus-lint: allow(no-new-open-spec): what a plugin's checked rows mean; plugins and the checks read it as stated
pub open spec fn codec_spec_ok<C: CodecList>(d: DeploymentData, i: int) -> bool {
    let spec = d.policy.codecs@[i];
    C::index_of(spec.id@) < C::len() && C::wf_at(
        C::index_of(spec.id@) as int,
        attr_words(spec.attributes@),
    )
}

/// Every codec row names a linked format and has well-formed words (`codec_spec_ok`).
// verus-lint: allow(no-new-open-spec): what a plugin's checked rows mean; plugins and the checks read it as stated
#[verifier::opaque]
pub open spec fn codecs_ok<C: CodecList>(d: DeploymentData) -> bool {
    forall|i: int| 0 <= i < d.policy.codecs@.len() ==> #[trigger] codec_spec_ok::<C>(d, i)
}

/// Decode row `i` names a linked rule whose place fits the graph and whose words fit the
/// deployment.
// verus-lint: allow(no-new-open-spec): what a plugin's checked rows mean; plugins and the checks read it as stated
pub open spec fn decode_spec_ok<O: OpList, D: DecodeList<O>>(d: DeploymentData, i: int) -> bool {
    let spec = d.policy.decode@[i];
    &&& D::index_of(spec.id@) < D::len()
    &&& D::links_at(D::index_of(spec.id@) as int, attr_words(spec.attributes@)) matches Some(l)
        && links_ok(d.reference_graph.den(), l) && output_kept(d, l) && links_at_bases(l)
        && output_unsliced(d.reference_graph.den(), cert_den(d.cert@), l) && words_kept(
        d.reference_graph.den(),
        cert_den(d.cert@),
        l,
    )
    &&& D::matches_at(D::index_of(spec.id@) as int, attr_words(spec.attributes@), d)
}

/// There is a decode rule to serve, and every decode row fits. A request names one of them.
// verus-lint: allow(no-new-open-spec): what a plugin's checked rows mean; plugins and the checks read it as stated
#[verifier::opaque]
pub open spec fn decode_ok<O: OpList, D: DecodeList<O>>(d: DeploymentData) -> bool {
    &&& d.policy.decode@.len() > 0
    &&& forall|i: int| 0 <= i < d.policy.decode@.len() ==> #[trigger] decode_spec_ok::<O, D>(d, i)
}

/// Outside the listed rows the environment answers nothing: there is no fallback.
// verus-lint: allow(no-new-open-spec): what a plugin's checked rows mean; plugins and the checks read it as stated
#[verifier::opaque]
pub open spec fn env_closed(pe: SemanticsEnv, d: DeploymentData) -> bool {
    &&& forall|op: OpId, ins: Seq<Seq<Tensor>>|
        op.0 >= d.policy.ops@.len() ==> #[trigger] (pe.policy.exact)(op, ins) is None
    &&& forall|op: OpId, ins: Seq<Seq<Tensor>>, t: Tensor|
        op.0 >= d.policy.ops@.len() ==> !#[trigger] (pe.policy.rel)(op, ins, t)
    &&& forall|op: OpId, a: PartitionAxis, n: nat, parts: Seq<ISet<nat>>| #[trigger]
        (pe.laws.partition)(op, a, n, parts) is Some ==> exists|i: int|
            0 <= i < d.reference_graph.parts@.len() && (
            #[trigger] d.reference_graph.parts@[i]).key() == (op, a, n, parts)
    &&& forall|l: LawId, g: IMap<GraphNodeId, GraphNode>, n: GraphNodeId| #[trigger]
        (pe.laws.apply)(l, g, n) is Some ==> exists|i: int|
            0 <= i < d.reference_graph.laws@.len() && (#[trigger] d.reference_graph.laws@[i]).key()
                == (l, n)
}

// ---------------------------------------------------------------- Checked rows give a sound
// environment
/// Every checked format that counts as float reads cells of one shape both as a number and as none.
proof fn lemma_float_formats<C: CodecList>(d: DeploymentData)
    requires
        codecs_ok::<C>(d),
    ensures
        coral_spec::model::eval::codecs_ok(codecs_of::<C>(d.policy.codecs@)),
{
    reveal(coral_spec::model::eval::codecs_ok);
    reveal(float_format);
    reveal(same_shape);
    reveal(codecs_of);
    reveal(codecs_ok);
    let cx = codecs_of::<C>(d.policy.codecs@);
    assert forall|c: CodecId| #[trigger] cx.float.contains(c) implies float_format(cx, c) by {
        let spec = d.policy.codecs@[c.0 as int];
        assert(codec_spec_ok::<C>(d, c.0 as int));
        let (i, w) = (C::index_of(spec.id@) as int, attr_words(spec.attributes@));
        let (bad, good) = C::lemma_float_at(i, w);
        assert(good.len() == good.map_values(|b: Seq<u8>| b.len()).len());
        assert(bad.len() == bad.map_values(|b: Seq<u8>| b.len()).len());
        assert forall|k: int| 0 <= k < good.len() implies (#[trigger] good[k]).len()
            == bad[k].len() by {
            assert(good.map_values(|b: Seq<u8>| b.len())[k] == bad.map_values(
                |b: Seq<u8>| b.len(),
            )[k]);
        }
        assert((cx.decode)(c, 0, good) is Finite && (cx.decode)(c, 0, bad) is NonFinite);
    }
}

/// A deployment's environment is closed, whatever its tables hold.
pub proof fn lemma_env_closed<O: OpList, C: CodecList>(d: DeploymentData)
    ensures
        env_closed(env_of::<O, C>(d), d),
{
    reveal(env_closed);
    reveal(operator_semantics_of);
    reveal(codecs_of);
    let pe = env_of::<O, C>(d);
    assert forall|op: OpId, a: PartitionAxis, n: nat, parts: Seq<ISet<nat>>| #[trigger]
        (pe.laws.partition)(op, a, n, parts) is Some implies exists|i: int|
        0 <= i < d.reference_graph.parts@.len() && (#[trigger] d.reference_graph.parts@[i]).key()
            == (op, a, n, parts) by {
        let i = lemma_partition_use(d.reference_graph, op, a, n, parts);
    }
    assert forall|l: LawId, g: IMap<GraphNodeId, GraphNode>, n: GraphNodeId| #[trigger]
        (pe.laws.apply)(l, g, n) is Some implies exists|i: int|
        0 <= i < d.reference_graph.laws@.len() && (#[trigger] d.reference_graph.laws@[i]).key() == (
            l,
            n,
        ) by {
        let i = lemma_rewrite_use(d.reference_graph, l, g, n);
    }
}

/// The format of codec spec `n`; `None` for a row that is not there or names no linked format.
// verus-lint: allow(no-new-open-spec): what a plugin's checked rows mean; plugins and the checks read it as stated
pub open spec fn format_of<C: CodecList>(d: DeploymentData, n: CodecIx) -> Option<NumberFormat> {
    if n.0 < d.policy.codecs@.len() {
        let spec = d.policy.codecs@[n.0 as int];
        C::format_at(C::index_of(spec.id@) as int, attr_words(spec.attributes@))
    } else {
        None
    }
}

/// The environment's floating-point codecs are the rows whose format is a floating-point one, and
/// an integer row decodes one cell as the core decodes that word.
pub proof fn lemma_format_of<O: OpList, C: CodecList>(d: DeploymentData, n: CodecIx)
    ensures
        env_of::<O, C>(d).codecs.float.contains(CodecId(n.0 as nat)) <==> format_of::<C>(
            d,
            n,
        ) matches Some(NumberFormat::Float { .. }),
        format_of::<C>(d, n) matches Some(NumberFormat::Word(k)) ==> forall|b: Seq<u8>|
            b.len() == word_width(k.den()) ==> #[trigger] (env_of::<O, C>(d).codecs.decode)(
                CodecId(n.0 as nat),
                0,
                seq![b],
            ) == Scalar::Finite(decode_word(k.den(), b) as real),
{
    reveal(codecs_of);
    if let Some(NumberFormat::Word(k)) = format_of::<C>(d, n) {
        let spec = d.policy.codecs@[n.0 as int];
        let i = C::index_of(spec.id@) as int;
        C::lemma_word_at(i, attr_words(spec.attributes@));
        assert forall|b: Seq<u8>| b.len() == word_width(k.den()) implies #[trigger] (env_of::<O, C>(
            d,
        ).codecs.decode)(CodecId(n.0 as nat), 0, seq![b]) == Scalar::Finite(
            decode_word(k.den(), b) as real,
        ) by {
            assert((env_of::<O, C>(d).codecs.decode)(CodecId(n.0 as nat), 0, seq![b])
                == C::decode_at(i, attr_words(spec.attributes@), 0, seq![b]));
        }
    }
}

/// `format_of`, executable. It needs no checked table, so a tester may ask for any row. A codec
/// list whose length does not fit a machine word gets `None`.
pub fn format_of_exec<C: CodecList>(d: &DeploymentData, n: CodecIx) -> (f: Option<NumberFormat>)
    ensures
        f is Some ==> f == format_of::<C>(*d, n),
{
    if n.0 >= d.policy.codecs.len() as u64 {
        return None;
    }
    C::len_exec()?;
    let spec = &d.policy.codecs[n.0 as usize];
    match C::find(spec.id.as_str()) {
        Some(i) => C::format_at_exec(i, spec.attributes.as_slice()),
        None => None,
    }
}

/// What a codec decodes, as its plugin declares it: the row a check over views reads.
pub struct FormatData {
    /// The integer word it decodes, or `None` for a floating-point number.
    pub word: Option<WordKindData>,
    /// The bytes of each cell one element is decoded from.
    pub cells: Vec<u64>,
}

/// Codec `c` decodes one word of kind `k` as the core does.
// verus-lint: allow(no-new-open-spec): what a plugin's checked rows mean; plugins and the checks read it as stated
#[verifier::opaque]
pub open spec fn decodes_word(cx: CodecEnv, c: CodecId, k: WordKind) -> bool {
    forall|b: Seq<u8>|
        b.len() == word_width(k) ==> #[trigger] (cx.decode)(c, 0, seq![b]) == Scalar::Finite(
            decode_word(k, b) as real,
        )
}

/// Codec `c` reads, at lane 0, cells of the widths `w` both as a number that is not finite and as a
/// finite one.
// verus-lint: allow(no-new-open-spec): what a plugin's checked rows mean; plugins and the checks read it as stated
#[verifier::opaque]
pub open spec fn float_cells(cx: CodecEnv, c: CodecId, w: Seq<u64>) -> bool {
    exists|a: Seq<Seq<u8>>, b: Seq<Seq<u8>>|
        #![trigger (cx.decode)(c, 0, a), (cx.decode)(c, 0, b)]
        a.map_values(|x: Seq<u8>| x.len()) == attr_words(w) && b.map_values(|x: Seq<u8>| x.len())
            == attr_words(w) && (cx.decode)(c, 0, a) is NonFinite && (cx.decode)(c, 0, b) is Finite
}

/// Row `f` describes codec `c`: an integer word is one cell of the word's width, decoded as the
/// core decodes the word; a floating-point number is one of the environment's float codecs, with
/// cells it reads as such (`float_cells`).
// verus-lint: allow(no-new-open-spec): what a plugin's checked rows mean; plugins and the checks read it as stated
pub open spec fn format_ok(cx: CodecEnv, c: CodecId, f: FormatData) -> bool {
    match f.word {
        Some(k) => attr_words(f.cells@) == seq![word_width(k.den())] && decodes_word(
            cx,
            c,
            k.den(),
        ),
        None => cx.float.contains(c) && float_cells(cx, c, f.cells@),
    }
}

/// The list describes the codecs it covers, row by row.
// verus-lint: allow(no-new-open-spec): what a plugin's checked rows mean; plugins and the checks read it as stated
#[verifier::opaque]
pub open spec fn formats_ok(cx: CodecEnv, fs: Seq<FormatData>) -> bool {
    forall|c: int| 0 <= c < fs.len() ==> #[trigger] format_ok(cx, CodecId(c as nat), fs[c])
}

/// The format of every codec spec, in order; `None` when a row names no linked format or its plugin
/// refuses its words.
pub fn formats<O: OpList, C: CodecList>(d: &DeploymentData) -> (fs: Option<Vec<FormatData>>)
    requires
        C::len() <= usize::MAX,
    ensures
        fs matches Some(v) ==> v@.len() == d.policy.codecs@.len() && formats_ok(
            env_of::<O, C>(*d).codecs,
            v@,
        ),
{
    let ghost cx = env_of::<O, C>(*d).codecs;
    let mut v: Vec<FormatData> = Vec::new();
    let mut i: usize = 0;
    while i < d.policy.codecs.len()
        invariant
            i <= d.policy.codecs@.len(),
            v@.len() == i,
            C::len() <= usize::MAX,
            cx == env_of::<O, C>(*d).codecs,
            forall|c: int| 0 <= c < i ==> #[trigger] format_ok(cx, CodecId(c as nat), v@[c]),
        decreases d.policy.codecs.len() - i,
    {
        let spec = &d.policy.codecs[i];
        let j = C::find(spec.id.as_str())?;
        if !C::check_at(j, spec.attributes.as_slice()) {
            return None;
        }
        let word = match C::format_at_exec(j, spec.attributes.as_slice()) {
            Some(NumberFormat::Word(k)) => Some(k),
            Some(NumberFormat::Float { .. }) => None,
            None => return None,
        };
        let cells = C::cells_at_exec(j, spec.attributes.as_slice());
        let f = FormatData { word, cells };
        proof {
            reveal(codecs_of);
            let w = attr_words(spec.attributes@);
            let c = CodecId(i as nat);
            assert(i as u64 == i);
            lemma_format_of::<O, C>(*d, CodecIx(i as u64));
            assert(C::index_of(spec.id@) == j);
            match word {
                Some(k) => {
                    C::lemma_word_at(j as int, w);
                    reveal(decodes_word);
                },
                None => {
                    let at = C::lemma_float_at(j as int, w);
                    assert((cx.decode)(c, 0, at.0) == C::decode_at(j as int, w, 0, at.0));
                    assert((cx.decode)(c, 0, at.1) == C::decode_at(j as int, w, 0, at.1));
                    reveal(float_cells);
                },
            }
            assert(format_ok(cx, c, f));
        }
        let ghost before = v@;
        v.push(f);
        assert forall|c: int| 0 <= c < v@.len() implies #[trigger] format_ok(
            cx,
            CodecId(c as nat),
            v@[c],
        ) by {
            if c < i {
                assert(v@[c] == before[c]);
            }
        }
        i += 1;
    }
    proof {
        reveal(formats_ok);
    }
    Some(v)
}

// ---------------------------------------------------------------- The checks
/// Every codec spec is well formed.
fn check_codecs<C: CodecList>(d: &DeploymentData) -> (r: Result<(), LibraryRefusal>)
    requires
        C::len() <= usize::MAX,
    ensures
        r is Ok ==> codecs_ok::<C>(*d),
{
    proof {
        reveal(codecs_ok);
    }
    let mut i: usize = 0;
    while i < d.policy.codecs.len()
        invariant
            i <= d.policy.codecs@.len(),
            C::len() <= usize::MAX,
            forall|k: int| 0 <= k < i ==> #[trigger] codec_spec_ok::<C>(*d, k),
        decreases d.policy.codecs.len() - i,
    {
        let spec = &d.policy.codecs[i];
        let j = entry_of::<C>(SpecKind::Codec, i, spec)?;
        if !C::check_at(j, spec.attributes.as_slice()) {
            return Err(LibraryRefusal::WordsRefused(SpecKind::Codec, i, spec.id.clone()));
        }
        assert(codec_spec_ok::<C>(*d, i as int));
        i += 1;
    }
    Ok(())
}

/// There is a decode rule, and every decode row's rule accepts the deployment.
fn check_decode<O: OpList, D: DecodeList<O>>(d: &DeploymentData) -> (r: Result<(), LibraryRefusal>)
    requires
        D::len() <= usize::MAX,
    ensures
        r is Ok ==> decode_ok::<O, D>(*d),
{
    proof {
        reveal(decode_ok);
    }
    if d.policy.decode.is_empty() {
        return Err(LibraryRefusal::NoDecodeRule);
    }
    // The output checks count their work; the library check reports none.

    let mut steps: u64 = 0;
    let mut i: usize = 0;
    while i < d.policy.decode.len()
        invariant
            i <= d.policy.decode@.len(),
            D::len() <= usize::MAX,
            forall|k: int| 0 <= k < i ==> #[trigger] decode_spec_ok::<O, D>(*d, k),
        decreases d.policy.decode.len() - i,
    {
        let spec = &d.policy.decode[i];
        let j = entry_of::<D>(SpecKind::Decode, i, spec)?;
        let place = match D::links_at_exec(j, spec.attributes.as_slice()) {
            Some(l) => {
                proof {
                    lemma_links_view_at_bases(l);
                }
                match check_links(&d.reference_graph, &l) {
                    Ok(()) => match check_output_kept(d, &l) {
                        Ok(()) => match check_output_unsliced(d, &l, &mut steps) {
                            Ok(()) => match check_words_kept(d, &l) {
                                Ok(()) => Ok(()),
                                Err(cause) => Err(cause),
                            },
                            Err(cause) => Err(cause),
                        },
                        Err(cause) => Err(cause),
                    },
                    Err(cause) => Err(cause),
                }
            },
            None => Err("no decode rule is linked"),
        };
        if let Err(cause) = place {
            return Err(LibraryRefusal::DecodeMismatch(i, spec.id.clone(), cause));
        }
        if let Err(cause) = D::check_matches_deployment_at(j, spec.attributes.as_slice(), d) {
            return Err(LibraryRefusal::DecodeMismatch(i, spec.id.clone(), cause));
        }
        assert(decode_spec_ok::<O, D>(*d, i as int));
        i += 1;
    }
    Ok(())
}

// ---------------------------------------------------------------- The library
/// The plugins a deployment is checked against.
pub trait Library {
    /// The op families.
    type Ops: OpList;

    /// The rewrite laws.
    type Laws: LawList<Self::Ops>;

    /// The number formats.
    type Codecs: CodecList;

    /// The decode rules.
    type Decodes: DecodeList<Self::Ops>;

    /// The policy environment that the linked plugins give to the deployment's own tables.
    spec fn env(d: DeploymentData) -> SemanticsEnv;

    /// The format of every codec spec, in order; `None` when a row names no linked format, its
    /// plugin refuses its words, or too many plugins are linked.
    fn formats(d: &DeploymentData) -> (fs: Option<Vec<FormatData>>)
        ensures
            fs matches Some(v) ==> v@.len() == d.policy.codecs@.len() && formats_ok(
                Self::env(*d).codecs,
                v@,
            ),
    ;

    /// Every row of the data's policy table names a linked plugin that accepts it, each list has
    /// the length of what it names, and the environment they give is sound. A refusal about a row
    /// says which row.
    fn check(d: &DeploymentData) -> (r: Result<(), Refusal>)
        ensures
            r is Ok ==> {
                &&& policy_env_ok(Self::env(*d))
                &&& Self::env(*d) == env_of::<Self::Ops, Self::Codecs>(*d)
                &&& ids_distinct::<Self::Ops>() && ids_distinct::<Self::Laws>() && ids_distinct::<
                    Self::Codecs,
                >() && ids_distinct::<Self::Decodes>()
                &&& ops_ok::<Self::Ops>(*d) && codecs_ok::<Self::Codecs>(*d)
                &&& decode_ok::<Self::Ops, Self::Decodes>(*d)
            },
    ;
}

/// The library of four lists. `S` lists the kinds of state that a deployment keeps between records
/// (coral-plan-dataflow, `stores`): nothing here reads it, and without one a deployment keeps none.
/// `K` names the kernels of its target
/// ([`KernelDeclarations`](super::kernels::KernelDeclarations)); without them it opens no plan that
/// has one.
pub struct Plugins<O, L, C, D, S = (), K = super::kernels::NoKernels>(
    PhantomData<(O, L, C, D, S, K)>,
);

/// `Library::check`, with the refusal's own type.
fn check_tables<O: OpList, L: LawList<O>, C: CodecList, D: DecodeList<O>>(d: &DeploymentData) -> (r:
    Result<(), LibraryRefusal>)
    ensures
        r is Ok ==> {
            &&& policy_env_ok(env_of::<O, C>(*d))
            &&& ids_distinct::<O>() && ids_distinct::<L>() && ids_distinct::<C>() && ids_distinct::<
                D,
            >()
            &&& ops_ok::<O>(*d) && codecs_ok::<C>(*d)
            &&& decode_ok::<O, D>(*d)
        },
{
    check_ids::<O>(SpecKind::Op)?;
    check_ids::<L>(SpecKind::Law)?;
    check_ids::<C>(SpecKind::Codec)?;
    check_ids::<D>(SpecKind::Decode)?;
    check_ops::<O>(d.policy.ops.as_slice(), &d.reference_graph)?;
    check_codecs::<C>(d)?;
    let rows = d.policy.graph_specs();
    check_parts::<O, L>(&rows, &d.reference_graph)?;
    check_laws::<O, L>(&rows, &d.reference_graph)?;
    check_decode::<O, D>(d)?;
    proof {
        lemma_exact_in_rel::<O>(d.policy.ops@, d.reference_graph);
        lemma_float_formats::<C>(*d);
        lemma_uses_sound(operator_semantics_of::<O>(d.policy.ops@), d.reference_graph);
    }
    Ok(())
}

impl<O: OpList, L: LawList<O>, C: CodecList, D: DecodeList<O>, S, K> Library for Plugins<
    O,
    L,
    C,
    D,
    S,
    K,
> {
    type Ops = O;

    type Laws = L;

    type Codecs = C;

    type Decodes = D;

    open spec fn env(d: DeploymentData) -> SemanticsEnv {
        env_of::<O, C>(d)
    }

    fn formats(d: &DeploymentData) -> (fs: Option<Vec<FormatData>>) {
        match C::len_exec() {
            Some(_) => formats::<O, C>(d),
            None => None,
        }
    }

    fn check(d: &DeploymentData) -> (r: Result<(), Refusal>) {
        match check_tables::<O, L, C, D>(d) {
            Ok(()) => Ok(()),
            Err(e) => Err(Refusal::Library(e)),
        }
    }
}

} // verus!
