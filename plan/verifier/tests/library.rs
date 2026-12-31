//! `Library::check` over the four lists, and `verify_plan`'s call to it: one accepted table, and
//! one negative control per refusal, each asserting the whole refusal. `TooManyPlugins` has no
//! control: it needs a list longer than a machine word counts. The plugins here are executable
//! stand-ins (plain cargo erases their spec items).
#![allow(
    clippy::result_large_err,
    reason = "the tests compare whole refusals, as verify_plan returns them"
)]
use coral_graph_ir::list;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::derived_links::{
    check_words_kept, CAUSE_OUTPUT_READER_NONCANONICAL, CAUSE_OUTPUT_REWRITTEN,
    CAUSE_OUTPUT_SLICED, CAUSE_WORD_READER_REWRITTEN,
};
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::plugin::codec::{CodecSpec, NumberFormat, Finite};
use coral_plan_ir::plugin::decode::{DecodeList, DecodeSpec};
use coral_graph_ir::plugin::law::{LawList, LawSpec};
use coral_graph_ir::plugin::specs::{LibraryRefusal, SpecKind};
use coral_plan_ir::plugin::links::{FeedLink, Links};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpList, OpSpec, PortBound};
use coral_plan_ir::plugin::{Library, Plugins};
use coral_plan_ir::refusal::*;
use coral_plan_verifier::verify::verify_plan;
use coral_spec::model::graph::OpKind;

mod common;
use common::model_of;
use coral_spec::model::value::WordKindData;

/// A client input; no words.
struct Leaf;
/// Element-wise over inputs of one length; no words.
struct Add;
/// Like `Add`, under `Add`'s id.
struct AddTwin;
/// A 32-bit unsigned word; no words.
struct Word;
/// Justifies every row whose words are `[0]`.
struct Law;
/// The decode rule of the graph below; refuses the deployment when its words are `[1]`.
struct Rule1;

impl Named for Leaf {
    fn id_exec() -> &'static str {
        "t/leaf"
    }
}
impl Named for Add {
    fn id_exec() -> &'static str {
        "t/add"
    }
}
impl Named for AddTwin {
    fn id_exec() -> &'static str {
        "t/add"
    }
}
impl Named for Word {
    fn id_exec() -> &'static str {
        "t/u32"
    }
}
impl Named for Law {
    fn id_exec() -> &'static str {
        "t/law"
    }
}
impl Named for Rule1 {
    fn id_exec() -> &'static str {
        "t/rule"
    }
}

fn op_check(w: &[u64], kind: OpKind) -> Option<OpKind> {
    if w.is_empty() {
        Some(kind)
    } else {
        None
    }
}

fn same_lens(lens: &[u64]) -> Option<u64> {
    match lens {
        [first, rest @ ..] if rest.iter().all(|l| l == first) => Some(*first),
        _ => None,
    }
}

impl OpSpec for Leaf {
    fn ports_exec() -> (Vec<PortBound>, Option<PortBound>) {
        (vec![], Some(PortBound::Unlimited))
    }

    fn class_exec(_w: &[u64]) -> Option<OpClass> {
        Some(OpClass::Exact)
    }

    fn meaning_exec() -> [u8; 32] {
        [1; 32]
    }
    fn out_len(_w: &[u64], _lens: &[u64]) -> Option<u64> {
        None
    }
    fn check(w: &[u64]) -> Option<OpKind> {
        op_check(w, OpKind::ClientInput)
    }
}
impl OpSpec for Add {
    fn ports_exec() -> (Vec<PortBound>, Option<PortBound>) {
        (vec![], Some(PortBound::Unlimited))
    }

    fn class_exec(_w: &[u64]) -> Option<OpClass> {
        Some(OpClass::Rounded)
    }

    fn meaning_exec() -> [u8; 32] {
        [2; 32]
    }
    fn out_len(_w: &[u64], lens: &[u64]) -> Option<u64> {
        same_lens(lens)
    }
    fn check(w: &[u64]) -> Option<OpKind> {
        op_check(w, OpKind::Continuous)
    }
}
impl OpSpec for AddTwin {
    fn ports_exec() -> (Vec<PortBound>, Option<PortBound>) {
        (vec![], Some(PortBound::Unlimited))
    }

    fn class_exec(_w: &[u64]) -> Option<OpClass> {
        Some(OpClass::Rounded)
    }

    fn meaning_exec() -> [u8; 32] {
        [3; 32]
    }
    fn out_len(_w: &[u64], lens: &[u64]) -> Option<u64> {
        same_lens(lens)
    }
    fn check(w: &[u64]) -> Option<OpKind> {
        op_check(w, OpKind::Continuous)
    }
}

impl CodecSpec for Word {
    fn meaning_exec() -> [u8; 32] {
        [4; 32]
    }
    fn format_exec(_w: &[u64]) -> NumberFormat {
        NumberFormat::Word(WordKindData::U32)
    }
    fn cells_exec(_w: &[u64]) -> Vec<u64> {
        vec![4]
    }
    fn check(w: &[u64]) -> bool {
        w.is_empty()
    }
    fn loaded_exec(w: &[u64]) -> Vec<u64> {
        w.to_vec()
    }

    fn loaded_scales(_w: &[u64], _bytes: &[u8]) -> Option<Vec<u8>> {
        None
    }

    fn all_finite(_w: &[u64], bytes: &[u8]) -> Finite {
        if bytes.len().is_multiple_of(4) {
            Finite::Yes
        } else {
            Finite::No
        }
    }
}

type Ops = list![Leaf, Add];

impl LawSpec<Ops> for Law {
    fn check_part(
        _ops: &[RegisteredSpec],
        binds: &[u64],
        _u: &PartUseData,
    ) -> Result<(), &'static str> {
        if binds == [0] {
            Ok(())
        } else {
            Err("the law refuses the partition")
        }
    }
    fn check_rewrite(
        _ops: &[RegisteredSpec],
        binds: &[u64],
        _u: &LawUseData,
        _node: &NodeData,
    ) -> Result<(), &'static str> {
        if binds == [0] {
            Ok(())
        } else {
            Err("the law refuses the rewrite")
        }
    }
}

impl<O: OpList> DecodeSpec<O> for Rule1 {
    fn of_words(_w: &[u64]) -> Option<Self> {
        Some(Rule1)
    }
    fn links_exec(w: &[u64]) -> Links {
        let feeds = w == [3];
        Links {
            across: 0,
            within: 0,
            kept: vec![],
            input_edge: 0,
            input_node: NodeIx(0),
            input_first: true,
            input_stage: 0,
            first_stage: 0,
            stage: 0,
            fed: true,
            feed: if feeds {
                Some(FeedLink {
                    edge: 5,
                    join: NodeIx(1),
                    from: NodeIx(2),
                })
            } else {
                None
            },
            output: NodeIx(if feeds { 2 } else { 1 }),
            leaves: vec![],
            load_edge: 1,
            load_stage: 1,
            aux_input_kinds: vec![],
        }
    }
    fn check_matches_deployment(w: &[u64], _d: &DeploymentData) -> Result<(), &'static str> {
        if w == [1] {
            Err("the rule refuses the deployment")
        } else {
            Ok(())
        }
    }
}

type Lib = Plugins<Ops, list![Law], list![Word], list![Rule1]>;

fn row(id: &str, words: &[u64]) -> RegisteredSpec {
    RegisteredSpec {
        id: id.into(),
        attributes: words.to_vec(),
    }
}

fn now(base: u64) -> InputData {
    InputData {
        source: NodeIdData {
            base: NodeIx(base),
            sub: 0,
        },
        edge: 0,
        lo: 0,
        hi: Some(1),
        pick: PickData::Each,
    }
}

fn part() -> PartUseData {
    PartUseData {
        op: 1,
        axis: AxisData::Output,
        extent: 1,
        parts: vec![],
        ops: vec![],
        combine: 1,
        in_axes: vec![],
        in_slices: vec![],
        out_slices: None,
    }
}

/// Node 0 takes in a row (the rule's input leaf), node 1 adds it to itself and is the output; one
/// stage, fed.
fn graph() -> GraphData {
    GraphData {
        nodes: vec![
            NodeData {
                op: 0,
                inputs: vec![],
            },
            NodeData {
                op: 1,
                inputs: vec![now(0), now(0)],
            },
        ],
        kinds: vec![OpKindData::ClientInput, OpKindData::Continuous],
        laws: vec![],
        parts: vec![],
        stages: vec![
            StageData {
                nodes: vec![0, 1],
                outputs: vec![1],
            },
            StageData {
                nodes: vec![],
                outputs: vec![],
            },
        ],
        lens: vec![4, 4],
        padding: PaddingSpecData {
            pad: None,
            padded: vec![],
        },
    }
}

fn deployment() -> DeploymentData {
    DeploymentData {
        policy: PolicyData {
            ops: vec![row("t/leaf", &[]), row("t/add", &[])],
            codecs: vec![row("t/u32", &[])],
            decode: vec![row("t/rule", &[])],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![],
        reference_graph: graph(),
        cert: vec![],
        contracts: vec![],
        plans: vec![],
    }
}

fn refusal<L: Library>(d: &DeploymentData) -> Result<(), Refusal> {
    <L as Library>::check(d)
}

fn refused(e: LibraryRefusal) -> Result<(), Refusal> {
    Err(Refusal::Library(e))
}

#[test]
fn a_deployment_with_an_accepted_table_passes() {
    let d = deployment();
    assert_eq!(refusal::<Lib>(&d), Ok(()));
    let formats = <Lib as Library>::formats(&d).expect("formats");
    assert_eq!(formats.len(), 1);
    assert_eq!(formats[0].cells, vec![4]);
    let model = model_of(deployment());
    assert_eq!(verify_plan::<Lib>(&model, &d).map(|_| ()), Ok(()));
}

#[test]
fn a_repeated_id_is_refused_by_kind() {
    type Twins = Plugins<list![Leaf, Add, AddTwin], (), list![Word], list![Rule1]>;
    assert_eq!(
        refusal::<Twins>(&deployment()),
        refused(LibraryRefusal::RepeatedId(SpecKind::Op, "t/add".into()))
    );
    type Laws = Plugins<Ops, list![Law, Law], list![Word], list![Rule1]>;
    assert_eq!(
        refusal::<Laws>(&deployment()),
        refused(LibraryRefusal::RepeatedId(SpecKind::Law, "t/law".into()))
    );
    type Codecs = Plugins<Ops, list![Law], list![Word, Word], list![Rule1]>;
    assert_eq!(
        refusal::<Codecs>(&deployment()),
        refused(LibraryRefusal::RepeatedId(SpecKind::Codec, "t/u32".into()))
    );
    type Rules = Plugins<Ops, list![Law], list![Word], list![Rule1, Rule1]>;
    assert_eq!(
        refusal::<Rules>(&deployment()),
        refused(LibraryRefusal::RepeatedId(
            SpecKind::Decode,
            "t/rule".into()
        ))
    );
}

#[test]
fn an_op_row_count_that_differs_from_the_graph_is_refused() {
    let mut d = deployment();
    d.policy.ops.pop();
    assert_eq!(
        refusal::<Lib>(&d),
        refused(LibraryRefusal::SpecCount {
            kind: SpecKind::Op,
            specs: 1,
            named: 2
        })
    );
}

#[test]
fn unknown_ids_are_refused_by_row() {
    let mut d = deployment();
    d.policy.ops[1].id = "nobody/op".into();
    assert_eq!(
        refusal::<Lib>(&d),
        refused(LibraryRefusal::UnknownId(
            SpecKind::Op,
            1,
            "nobody/op".into()
        ))
    );
    let mut d = deployment();
    d.policy.codecs[0].id = "nobody/codec".into();
    assert_eq!(
        refusal::<Lib>(&d),
        refused(LibraryRefusal::UnknownId(
            SpecKind::Codec,
            0,
            "nobody/codec".into()
        ))
    );
}

#[test]
fn refused_words_are_refused_by_row() {
    let mut d = deployment();
    d.policy.ops[1].attributes = vec![7];
    assert_eq!(
        refusal::<Lib>(&d),
        refused(LibraryRefusal::WordsRefused(
            SpecKind::Op,
            1,
            "t/add".into()
        ))
    );
    let mut d = deployment();
    d.policy.codecs[0].attributes = vec![7];
    assert_eq!(
        refusal::<Lib>(&d),
        refused(LibraryRefusal::WordsRefused(
            SpecKind::Codec,
            0,
            "t/u32".into()
        ))
    );
}

#[test]
fn an_op_of_another_kind_than_the_graph_lists_is_refused() {
    let mut d = deployment();
    d.reference_graph.kinds[1] = OpKindData::Discrete;
    assert_eq!(
        refusal::<Lib>(&d),
        refused(LibraryRefusal::OpKindDiffers(1, "t/add".into()))
    );
}

#[test]
fn two_partition_rows_with_one_key_are_refused() {
    let mut d = deployment();
    d.reference_graph.parts = vec![part(), part()];
    d.policy.parts = vec![row("t/law", &[0]), row("t/law", &[0])];
    assert_eq!(
        refusal::<Lib>(&d),
        refused(LibraryRefusal::RepeatedKey(SpecKind::Partition, 0, 1))
    );
}

#[test]
fn a_rewrite_of_a_node_not_in_the_graph_is_refused() {
    let mut d = deployment();
    d.reference_graph.laws = vec![LawUseData {
        law: 0,
        node: 9,
        nodes: vec![],
        lens: vec![],
    }];
    d.policy.laws = vec![row("t/law", &[0])];
    assert_eq!(refusal::<Lib>(&d), refused(LibraryRefusal::NoSuchNode(0)));
}

#[test]
fn a_row_the_law_does_not_justify_is_refused_with_its_cause() {
    let mut d = deployment();
    d.reference_graph.laws = vec![LawUseData {
        law: 0,
        node: 1,
        nodes: vec![],
        lens: vec![],
    }];
    d.policy.laws = vec![row("t/law", &[1])];
    let e = LibraryRefusal::LawRefused(
        SpecKind::Law,
        0,
        "t/law".into(),
        "the law refuses the rewrite",
    );
    assert_eq!(refusal::<Lib>(&d), refused(e));
    let mut d = deployment();
    d.reference_graph.parts = vec![part()];
    d.policy.parts = vec![row("t/law", &[1])];
    let e = LibraryRefusal::LawRefused(
        SpecKind::Partition,
        0,
        "t/law".into(),
        "the law refuses the partition",
    );
    assert_eq!(refusal::<Lib>(&d), refused(e));
}

#[test]
fn a_deployment_with_no_decode_rule_is_refused() {
    let mut d = deployment();
    d.policy.decode.clear();
    assert_eq!(refusal::<Lib>(&d), refused(LibraryRefusal::NoDecodeRule));
}

/// Control: a certificate that replicates the rule's output node (node 1) is refused by name;
/// keeping it passes.
#[test]
fn a_rewritten_output_node_is_refused() {
    let mut d = deployment();
    d.cert = vec![
        RewriteData::Identity,
        RewriteData::Replicate {
            copies: 1,
            uses: vec![],
        },
    ];
    let e = LibraryRefusal::DecodeMismatch(0, "t/rule".into(), CAUSE_OUTPUT_REWRITTEN);
    assert_eq!(refusal::<Lib>(&d), refused(e));
    let mut d = deployment();
    d.cert = vec![RewriteData::Identity, RewriteData::Identity];
    assert_eq!(refusal::<Lib>(&d), Ok(()));
}

/// `deployment()` with a rule that has a feed edge: node 1 joins a step's words (it reads the input
/// leaf, and the output of the step before over edge 5), and node 2, the output, reads node 1. The
/// certificate rewrites node 1 as `join`.
fn feeding(join: RewriteData) -> DeploymentData {
    let mut d = deployment();
    let back = InputData {
        edge: 5,
        lo: 1,
        hi: Some(2),
        ..now(2)
    };
    d.reference_graph.nodes = vec![
        NodeData {
            op: 0,
            inputs: vec![],
        },
        NodeData {
            op: 1,
            inputs: vec![now(0), back],
        },
        NodeData {
            op: 1,
            inputs: vec![now(1), now(1)],
        },
    ];
    d.reference_graph.lens = vec![4; 3];
    d.reference_graph.stages[0] = StageData {
        nodes: vec![0, 1, 2],
        outputs: vec![2],
    };
    d.cert = vec![RewriteData::Identity, join, RewriteData::Identity];
    d.policy.decode = vec![row("t/rule", &[3])];
    d
}

/// A plan with a feed edge is accepted: with the joining node kept, and with a copy of it for a
/// second GPU, which node 2 reads there.
#[test]
fn a_joining_node_may_be_copied_to_another_rank() {
    let use_of = |input| UseData {
        consumer: NodeIdData {
            base: NodeIx(2),
            sub: 0,
        },
        input,
        copy: 0,
    };
    let copy = RewriteData::Replicate {
        copies: 1,
        uses: vec![use_of(0), use_of(1)],
    };
    for join in [RewriteData::Identity, copy] {
        let d = feeding(join);
        let model = model_of(d.clone());
        assert_eq!(verify_plan::<Lib>(&model, &d).map(|_| ()), Ok(()));
    }
}

/// Control: under a rule with a feed edge, a certificate that splits the joining node into parts,
/// or rewrites it by a law, is refused by name. Under a rule without that edge the check asks
/// nothing of it.
#[test]
fn a_rewritten_word_reader_is_refused() {
    let parts = vec![IntervalsData {
        ranges: vec![(0, 4)],
    }];
    let split = || RewriteData::Partition {
        axis: AxisData::Output,
        extent: 4,
        parts: parts.clone(),
    };
    let e = || {
        refused(LibraryRefusal::DecodeMismatch(
            0,
            "t/rule".into(),
            CAUSE_WORD_READER_REWRITTEN,
        ))
    };
    assert_eq!(refusal::<Lib>(&feeding(split())), e());
    assert_eq!(
        refusal::<Lib>(&feeding(RewriteData::ProvedLaw { law: 0, added: 0 })),
        e()
    );
    assert_eq!(
        check_words_kept(
            &feeding(split()),
            &<Rule1 as DecodeSpec<Ops>>::links_exec(&[])
        ),
        Ok(())
    );
}

/// `deployment()` with node 2 = add(output, output) in the rule's stage, split along its output
/// into halves of 0..2; `sliced` says whether its first input (the output) is read through slices.
fn a_partition_reading_the_output(sliced: bool) -> DeploymentData {
    let mut d = deployment();
    d.reference_graph.nodes.push(NodeData {
        op: 1,
        inputs: vec![now(1), now(1)],
    });
    d.reference_graph.lens.push(4);
    d.reference_graph.stages[0].nodes.push(2);
    let halves = || {
        vec![
            IntervalsData {
                ranges: vec![(0, 1)],
            },
            IntervalsData {
                ranges: vec![(1, 2)],
            },
        ]
    };
    let ops = || OpListData { ops: vec![1, 1] };
    d.reference_graph.parts = vec![PartUseData {
        op: 1,
        axis: AxisData::Output,
        extent: 2,
        parts: halves(),
        ops: vec![1, 1],
        combine: 1,
        in_axes: vec![if sliced { Some(AxisData::Output) } else { None }, None],
        in_slices: vec![if sliced { Some(ops()) } else { None }, None],
        out_slices: Some(ops()),
    }];
    d.policy.parts = vec![row("t/law", &[0])];
    d.cert = vec![
        RewriteData::Identity,
        RewriteData::Identity,
        RewriteData::Partition {
            axis: AxisData::Output,
            extent: 2,
            parts: halves(),
        },
    ];
    d
}

/// Control: a partition that reads the rule's output through slices is refused by name; reading it
/// whole passes.
#[test]
fn a_partition_that_slices_the_output_is_refused() {
    let e = LibraryRefusal::DecodeMismatch(0, "t/rule".into(), CAUSE_OUTPUT_SLICED);
    assert_eq!(
        refusal::<Lib>(&a_partition_reading_the_output(true)),
        refused(e)
    );
    assert_eq!(
        refusal::<Lib>(&a_partition_reading_the_output(false)),
        Ok(())
    );
}

/// Control: a partition that reads the rule's output, written in no canonical form (one part of two
/// intervals), is refused by name: its operators cannot be looked up, so the slices cannot be
/// judged.
#[test]
fn a_noncanonical_partition_of_an_output_reader_is_refused() {
    let mut d = a_partition_reading_the_output(false);
    let parts = vec![IntervalsData {
        ranges: vec![(0, 1), (1, 2)],
    }];
    d.cert[2] = RewriteData::Partition {
        axis: AxisData::Output,
        extent: 2,
        parts,
    };
    let e = LibraryRefusal::DecodeMismatch(0, "t/rule".into(), CAUSE_OUTPUT_READER_NONCANONICAL);
    assert_eq!(refusal::<Lib>(&d), refused(e));
}

#[test]
fn a_rule_that_does_not_fit_is_refused_with_its_cause() {
    let mut d = deployment();
    d.policy.decode[0].attributes = vec![1];
    let e = LibraryRefusal::DecodeMismatch(0, "t/rule".into(), "the rule refuses the deployment");
    assert_eq!(refusal::<Lib>(&d), refused(e));
    let mut d = deployment();
    d.reference_graph.stages[0].outputs = vec![0];
    let e = LibraryRefusal::DecodeMismatch(
        0,
        "t/rule".into(),
        "a step whose output is delivered does not emit the rule's output node alone",
    );
    assert_eq!(refusal::<Lib>(&d), refused(e));
}

#[test]
fn an_empty_list_refuses_every_row() {
    // `Library::check` asks a list only for an entry it has, so nothing else reaches these.
    let none = <() as DecodeList<Ops>>::check_matches_deployment_at(0, &[], &deployment());
    assert_eq!(none, Err("no decode rule is linked"));
    assert_eq!(
        <() as LawList<Ops>>::check_part_at(0, &[], &[], &part()),
        Err("no law is linked")
    );
    let rewrite = LawUseData {
        law: 0,
        node: 1,
        nodes: vec![],
        lens: vec![],
    };
    let node = NodeData {
        op: 1,
        inputs: vec![],
    };
    assert_eq!(
        <() as LawList<Ops>>::check_rewrite_at(0, &[], &[], &rewrite, &node),
        Err("no law is linked")
    );
}
