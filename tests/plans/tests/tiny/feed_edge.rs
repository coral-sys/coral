//! The smallest token model with a feed edge: a `coral/feed-word` node joins the token in the input
//! leaf and the sample of the step before, and the table reads that node. The plan verifier accepts
//! the graph under the served token rule, with the joining node kept or copied to other GPUs, and
//! refuses each changed one by name.
use coral_decode_rules::token::sample_one::SampleOne;
use coral_runtime_execution::session::control::StepInputForm;
use coral_runtime_execution::session::opened_rule::{
    check_filler, open_rule, EntryFact, FillerRefusal, RuleRefusal,
};
use coral_format_tensor::numeric::{F32, I32, I64, U32};
use coral_op_dense::copy::Lookup;
use coral_op_dense::feed_token::FeedToken;
use coral_op_dense::leaf::{ClientWord, Weight};
use coral_op_dense::sample::Sample;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::NodeIx;
use coral_spec::model::value::{CodecIx, TensorCodec, WordKindData};
use coral_graph_ir::{list, operators};
use coral_plan_ir::model::ModelData;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_graph_ir::plugin::specs::LibraryRefusal;
use coral_plan_dataflow::std_stores::StdPlugins;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_verifier::verify::verify_plan;
use coral_test_plans::tiny::embed;

operators! {
    type Operators = [Sample, FeedToken, ClientWord, Weight, Lookup];
    struct Held;
}
type Token = SampleOne<Operators, Held>;
type Linked = StdPlugins<Operators, (), list![F32, I32, I64, U32], list![Token]>;

const VOCAB: u64 = 4;
/// The feed edge: 0 is the chain's and 1 the load step's.
const FEED: u64 = 2;

fn read(base: u64, edge: u64, lo: u64) -> InputData {
    InputData {
        source: NodeIdData {
            base: NodeIx(base),
            sub: 0,
        },
        edge,
        lo,
        hi: Some(lo + 1),
        pick: PickData::Each,
    }
}

/// The model with the joining node, that node's number, and the number of the node that reads it.
fn model() -> (ModelData, u64, u64) {
    let mut m = model_of(embed::model(VOCAB).expect("model").data);
    let words = m.decode[0].attributes.clone();
    let (token, sample) = (words[3], words[8]);
    let join = m.graph.nodes.len() as u64;
    let is_reader = |n: &NodeData| n.inputs.iter().any(|i| i.source.base.0 == token);
    let reader = m
        .graph
        .nodes
        .iter()
        .position(is_reader)
        .expect("the table reads the word");
    m.graph.nodes[reader]
        .inputs
        .iter_mut()
        .filter(|i| i.source.base.0 == token)
        .for_each(|i| *i = read(join, 0, 0));
    let op = m.graph.kinds.len() as u64;
    m.graph.nodes.push(NodeData {
        op,
        inputs: vec![read(token, 0, 0), read(sample, FEED, 1)],
    });
    m.graph.kinds.push(OpKindData::Continuous);
    m.graph.lens.push(1);
    m.ops.push(RegisteredSpec {
        id: "coral/feed-word".into(),
        attributes: vec![VOCAB],
    });
    m.graph.stages[words[6] as usize].nodes.push(join);
    let row = &mut m.decode[0].attributes;
    (row[13], row[14], row[15]) = (1, FEED, join);
    (m, join, reader as u64)
}

/// A deployment of `m` without plans, whose certificate rewrites node `n` as `rewrite` and keeps
/// the others.
fn deployment(m: &ModelData, n: u64, rewrite: RewriteData) -> DeploymentData {
    let codecs = embed::model(VOCAB).expect("model").codecs;
    let codecs = codecs
        .into_iter()
        .map(|c| RegisteredSpec {
            id: c.id,
            attributes: c.attributes,
        })
        .collect();
    let mut cert: Vec<RewriteData> = m
        .graph
        .nodes
        .iter()
        .map(|_| RewriteData::Identity)
        .collect();
    cert[n as usize] = rewrite;
    DeploymentData {
        policy: PolicyData {
            ops: m.ops.clone(),
            codecs,
            decode: m.decode.clone(),
            laws: vec![],
            parts: vec![],
        },
        devices: vec![],
        reference_graph: m.graph.clone(),
        cert,
        contracts: vec![],
        plans: vec![],
    }
}

/// `copies` copies of the joining node, of which its reader reads the last.
fn copied(copies: u64, reader: u64) -> RewriteData {
    let consumer = NodeIdData {
        base: NodeIx(reader),
        sub: 0,
    };
    RewriteData::Replicate {
        copies,
        uses: vec![UseData {
            consumer,
            input: 0,
            copy: copies - 1,
        }],
    }
}

/// Why the plan verifier refuses `d`, if it does.
fn refusal(m: &ModelData, d: &DeploymentData) -> Option<Refusal> {
    verify_plan::<Linked>(m, d).err()
}

#[test]
fn the_joining_node_is_kept_or_copied_to_other_gpus() {
    let (m, join, reader) = model();
    for rewrite in [RewriteData::Identity, copied(1, reader), copied(2, reader)] {
        assert_eq!(refusal(&m, &deployment(&m, join, rewrite)), None);
    }
}

/// Control: a lookup in the joining node's place, which reads two inputs as well, is refused by the
/// rule.
#[test]
fn a_lookup_does_not_join_the_tokens() {
    let (mut m, join, _) = model();
    *m.ops.last_mut().expect("the join's op") = RegisteredSpec {
        id: "coral/lookup".into(),
        attributes: vec![1, 1, 1],
    };
    let cause = "the rule's joining node is not a coral/feed-word op";
    let e = LibraryRefusal::DecodeMismatch(0, "coral/sample-one".into(), cause);
    assert_eq!(
        refusal(&m, &deployment(&m, join, RewriteData::Identity)),
        Some(Refusal::Library(e))
    );
}

/// Control: an op that the graph marks discrete is not copied, neither the sampler nor a joining
/// node so marked; and `coral/feed-word` is not such an op.
#[test]
fn a_discrete_op_is_not_copied() {
    let cause = |d: &DeploymentData, m: &ModelData| match refusal(m, d) {
        Some(Refusal::Failed {
            rule: Rule::Admissible,
            cause,
            ..
        }) => cause,
        other => panic!("{other:?}"),
    };
    let discrete = "copied node's operation is not continuous";
    let (mut m, join, reader) = model();
    let sample = m.decode[0].attributes[8];
    // The joining node reads the sample, at its second input.
    let consumer = NodeIdData {
        base: NodeIx(join),
        sub: 0,
    };
    let uses = vec![UseData {
        consumer,
        input: 1,
        copy: 0,
    }];
    assert_eq!(
        cause(
            &deployment(&m, sample, RewriteData::Replicate { copies: 1, uses }),
            &m
        ),
        discrete
    );
    let op = m.graph.kinds.len() - 1;
    m.graph.kinds[op] = OpKindData::Discrete;
    assert_eq!(
        cause(&deployment(&m, join, copied(1, reader)), &m),
        discrete
    );
    let e = LibraryRefusal::OpKindDiffers(op, "coral/feed-word".into());
    assert_eq!(
        refusal(&m, &deployment(&m, join, RewriteData::Identity)),
        Some(Refusal::Library(e))
    );
}

/// The plan verifier accepts the plan and the session opens its rule, with the edge and without.
#[test]
fn a_rule_with_a_feed_edge_is_opened() {
    let (m, join, _) = model();
    let mut d = deployment(&m, join, RewriteData::Identity);
    let opened = |d: &DeploymentData| open_rule::<Linked, Token, _>(d).map(|(_, row)| row.0);
    assert_eq!(refusal(&m, &d), None);
    assert_eq!(opened(&d), Ok(0));
    d.policy.decode[0].attributes[13] = 0;
    assert_eq!(opened(&d), Ok(0));
}

/// Control: under a rule without a feed edge, an entry fact about an output kept for the next
/// record (key group -4) has no source, though no unit reads it. It is refused by its plan and
/// place, in the first plan and in the last.
#[test]
fn an_unread_fact_about_a_kept_output_is_refused() {
    let opened = |d: &DeploymentData| open_rule::<Linked, Token, _>(d).map(|(_, row)| row.0);
    let plans = || embed::deployment().expect("plans").data;
    let d = plans();
    assert_eq!(opened(&d), Ok(0));
    for plan in [0, d.plans.len() - 1] {
        let mut d = plans();
        let mut kept = d
            .plans
            .iter()
            .flat_map(|p| &p.exit)
            .find(|a| matches!(a, AssertData::Stores { .. }))
            .expect("a fact")
            .clone();
        let AssertData::Stores { target, .. } = &mut kept else {
            panic!("a stored fact")
        };
        target.group = AffineData {
            linear: LinearData {
                constant: -4,
                terms: vec![],
                stride_terms: vec![],
            },
            words: vec![],
        };
        let fact = d.plans[plan].entry.len();
        d.plans[plan].entry.push(kept);
        assert_eq!(
            opened(&d),
            Err(RuleRefusal::LastPick(EntryFact { plan, fact }))
        );
    }
}

/// What the token rule over 4 tokens answers to `filler`, for rows of one word of format `codecs`
/// and a leaf of format `leaf`.
fn filler(filler: [u8; 4], codecs: TensorCodec, leaf: TensorCodec) -> Result<(), FillerRefusal> {
    let (m, ..) = model();
    let rule = <Token as DecodeSpec<Operators>>::of_words(&m.decode[0].attributes)
        .expect("the rule's words");
    check_filler::<Operators, Token>(
        &rule,
        &filler,
        &StepInputForm {
            codec: codecs,
            shape: vec![],
            width: 4,
        },
        leaf,
    )
}

const U32_WORDS: TensorCodec = TensorCodec::Int(WordKindData::U32);
const I32_WORDS: TensorCodec = TensorCodec::Int(WordKindData::I32);

/// `i32::MAX` is one number in both formats of the served plans, `u32` rows and an `i32` leaf, and
/// no token.
#[test]
fn the_largest_i32_is_a_filler() {
    assert_eq!(filler(i32::MAX.to_le_bytes(), U32_WORDS, I32_WORDS), Ok(()));
    // The first number past the vocabulary is none of its tokens either.
    assert_eq!(filler(4u32.to_le_bytes(), U32_WORDS, I32_WORDS), Ok(()));
}

/// Control: a filler that is a token could be taken for a token the host fed.
#[test]
fn a_filler_that_is_a_token_is_refused() {
    for token in [0u32, 3] {
        assert_eq!(
            filler(token.to_le_bytes(), U32_WORDS, I32_WORDS),
            Err(FillerRefusal::Word)
        );
    }
}

/// Control: four bytes of ones are 4294967295 in the rows and -1 in the leaf, so the graph and the
/// staged leaf would differ.
#[test]
fn a_filler_that_is_two_numbers_is_refused() {
    assert_eq!(
        filler([255; 4], U32_WORDS, I32_WORDS),
        Err(FillerRefusal::Codecs)
    );
    assert_eq!(
        filler([255; 4], I32_WORDS, I32_WORDS),
        Ok(()),
        "one format reads it as one number, -1"
    );
    // A format that does not read the four bytes as one word, and one that reads no words.
    assert_eq!(
        filler([0; 4], U32_WORDS, TensorCodec::Int(WordKindData::U8)),
        Err(FillerRefusal::Codecs)
    );
    assert_eq!(
        filler([0; 4], TensorCodec::Table(CodecIx(0)), I32_WORDS),
        Err(FillerRefusal::Codecs)
    );
}

/// Control: a filler of another length than a row.
#[test]
fn a_filler_that_is_no_row_is_refused() {
    let (m, ..) = model();
    let rule = <Token as DecodeSpec<Operators>>::of_words(&m.decode[0].attributes)
        .expect("the rule's words");
    let row = StepInputForm {
        codec: U32_WORDS,
        shape: vec![],
        width: 4,
    };
    for bytes in [&[255u8, 255, 255][..], &[255; 8]] {
        assert_eq!(
            check_filler::<Operators, Token>(&rule, bytes, &row, I32_WORDS),
            Err(FillerRefusal::Width)
        );
    }
}
